// Native WebCrypto E2EE primitives matching src/praxis/mobile/crypto.py byte-for-byte.
// P-256 ECDSA (IEEE P1363 64B sig) + Ephemeral P-256 ECDH + HKDF-SHA256 + AES-256-GCM.

const DB_NAME = "praxis-e2ee-store";
const DB_STORE = "kv";
const TEXT_ENC = new TextEncoder();
const TEXT_DEC = new TextDecoder();

export function b64uEncode(bytes) {
  let bin = "";
  const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  for (let i = 0; i < arr.length; i += 1) {
    bin += String.fromCharCode(arr[i]);
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

export function b64uDecode(text) {
  const cleaned = String(text || "").trim().replace(/-/g, "+").replace(/_/g, "/");
  const pad = "=".repeat((4 - (cleaned.length % 4)) % 4);
  const bin = atob(cleaned + pad);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

function concatBytes(...parts) {
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

export function randomBytes(n) {
  const buf = new Uint8Array(n);
  crypto.getRandomValues(buf);
  return buf;
}

export function randomHex(bytesLen) {
  return Array.from(randomBytes(bytesLen))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      req.result.createObjectStore(DB_STORE);
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export async function idbGet(key) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DB_STORE, "readonly");
    const req = tx.objectStore(DB_STORE).get(key);
    req.onsuccess = () => resolve(req.result ?? null);
    req.onerror = () => reject(req.error);
  });
}

export async function idbSet(key, val) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DB_STORE, "readwrite");
    tx.objectStore(DB_STORE).put(val, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function idbClearAll() {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(DB_STORE, "readwrite");
    tx.objectStore(DB_STORE).clear();
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}

export async function getOrCreateIdentity() {
  const existing = await idbGet("device_identity");
  if (existing && existing.deviceId && existing.privateKey && existing.publicKeyRawB64) {
    return existing;
  }
  // Non-extractable private key stays inside browser crypto storage!
  const pair = await crypto.subtle.generateKey(
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["sign", "verify"]
  );
  const rawPub = new Uint8Array(await crypto.subtle.exportKey("raw", pair.publicKey));
  const identity = {
    deviceId: `dev_${randomHex(8)}`,
    privateKey: pair.privateKey,
    publicKeyRawB64: b64uEncode(rawPub),
  };
  await idbSet("device_identity", identity);
  return identity;
}

export async function signP1363(privateKey, dataBytes) {
  const sig = await crypto.subtle.sign(
    { name: "ECDSA", hash: "SHA-256" },
    privateKey,
    dataBytes
  );
  return new Uint8Array(sig);
}

export async function verifyP1363(pubRawBytes, sig64Bytes, dataBytes) {
  const pubKey = await crypto.subtle.importKey(
    "raw",
    pubRawBytes,
    { name: "ECDSA", namedCurve: "P-256" },
    false,
    ["verify"]
  );
  const ok = await crypto.subtle.verify(
    { name: "ECDSA", hash: "SHA-256" },
    pubKey,
    sig64Bytes,
    dataBytes
  );
  if (!ok) {
    throw new Error("Host ECDSA signature verification failed (possible MITM).");
  }
}

export async function computePairProof(pairToken, hostId, deviceId, devicePubRaw) {
  const hmacKey = await crypto.subtle.importKey(
    "raw",
    TEXT_ENC.encode(pairToken),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"]
  );
  const msg = concatBytes(
    TEXT_ENC.encode(`praxis-pair-proof-v1|${hostId}|${deviceId}|`),
    devicePubRaw
  );
  const mac = await crypto.subtle.sign("HMAC", hmacKey, msg);
  return new Uint8Array(mac);
}

export function pairReqTranscript(hostId, deviceId, devicePubRaw, pairProof) {
  return concatBytes(
    TEXT_ENC.encode(`praxis-pair-v2|${hostId}|${deviceId}|`),
    devicePubRaw,
    TEXT_ENC.encode("|"),
    pairProof
  );
}

export function pairAckTranscript(hostId, deviceId, channelId, devicePubRaw, pairProof) {
  return concatBytes(
    TEXT_ENC.encode(`praxis-pair-ack-v2|${hostId}|${deviceId}|${channelId}|`),
    devicePubRaw,
    TEXT_ENC.encode("|"),
    pairProof
  );
}

export function handshakeC2hTranscript(hostId, deviceId, cEphPubRaw, cNonce, tsMs) {
  return concatBytes(
    TEXT_ENC.encode(`praxis-hs-c2h-v2|${hostId}|${deviceId}|${tsMs}|`),
    cEphPubRaw,
    TEXT_ENC.encode("|"),
    cNonce
  );
}

export function handshakeH2cTranscript(
  hostId,
  deviceId,
  cEphPubRaw,
  hEphPubRaw,
  cNonce,
  hNonce,
  tsMs
) {
  return concatBytes(
    TEXT_ENC.encode(`praxis-hs-h2c-v2|${hostId}|${deviceId}|${tsMs}|`),
    cEphPubRaw,
    TEXT_ENC.encode("|"),
    hEphPubRaw,
    TEXT_ENC.encode("|"),
    cNonce,
    TEXT_ENC.encode("|"),
    hNonce
  );
}

export async function generateEphemeralEcdh() {
  const pair = await crypto.subtle.generateKey(
    { name: "ECDH", namedCurve: "P-256" },
    false,
    ["deriveBits"]
  );
  const pubRaw = new Uint8Array(await crypto.subtle.exportKey("raw", pair.publicKey));
  return { privateKey: pair.privateKey, pubRaw };
}

export async function deriveSessionKeys(myEphPriv, peerEphPubRaw, cNonce, hNonce) {
  const peerPub = await crypto.subtle.importKey(
    "raw",
    peerEphPubRaw,
    { name: "ECDH", namedCurve: "P-256" },
    false,
    []
  );
  const sharedBits = await crypto.subtle.deriveBits(
    { name: "ECDH", public: peerPub },
    myEphPriv,
    256
  );
  const ikm = await crypto.subtle.importKey("raw", sharedBits, "HKDF", false, ["deriveKey"]);
  const salt = concatBytes(cNonce, hNonce);

  const kC2h = await crypto.subtle.deriveKey(
    { name: "HKDF", hash: "SHA-256", salt, info: TEXT_ENC.encode("praxis-e2ee-v1-c2h") },
    ikm,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt"]
  );
  const kH2c = await crypto.subtle.deriveKey(
    { name: "HKDF", hash: "SHA-256", salt, info: TEXT_ENC.encode("praxis-e2ee-v1-h2c") },
    ikm,
    { name: "AES-GCM", length: 256 },
    false,
    ["decrypt"]
  );
  return { kC2h, kH2c };
}

function buildNonce(prefix4, seq) {
  const buf = new Uint8Array(12);
  buf.set(prefix4, 0);
  const dv = new DataView(buf.buffer);
  dv.setBigUint64(4, BigInt(seq), false);
  return buf;
}

export class E2EEClientSession {
  constructor(hostId, deviceId, kC2h, kH2c) {
    this.hostId = hostId;
    this.deviceId = deviceId;
    this.kC2h = kC2h;
    this.kH2c = kH2c;
    this.sendSeq = 0;
    this.lastRecvSeq = 0;
  }

  async encryptJson(obj) {
    this.sendSeq += 1;
    const seq = this.sendSeq;
    const nonce = buildNonce(TEXT_ENC.encode("C2H\0"), seq);
    const aad = TEXT_ENC.encode(`${this.hostId}|${this.deviceId}|c2h|${seq}`);
    const pt = TEXT_ENC.encode(JSON.stringify(obj));
    const ct = new Uint8Array(
      await crypto.subtle.encrypt({ name: "AES-GCM", iv: nonce, additionalData: aad }, this.kC2h, pt)
    );
    return { kind: "enc", seq, ct: b64uEncode(ct) };
  }

  async decryptJson(seq, ctB64) {
    if (!Number.isInteger(seq) || seq <= this.lastRecvSeq) {
      throw new Error(`Replay or out-of-order frame rejected (seq=${seq})`);
    }
    const nonce = buildNonce(TEXT_ENC.encode("H2C\0"), seq);
    const aad = TEXT_ENC.encode(`${this.hostId}|${this.deviceId}|h2c|${seq}`);
    const ct = b64uDecode(ctB64);
    const pt = await crypto.subtle.decrypt(
      { name: "AES-GCM", iv: nonce, additionalData: aad },
      this.kH2c,
      ct
    );
    this.lastRecvSeq = seq;
    return JSON.parse(TEXT_DEC.decode(pt));
  }
}
