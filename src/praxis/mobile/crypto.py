"""WebCrypto-interoperable E2EE primitives (P-256 ECDSA + ECDH + HKDF-SHA256 + AES-256-GCM).

Exact wire compatibility with Android Chrome / Edge / Firefox / Safari native `crypto.subtle`:
- Public keys: base64url (no padding) of raw uncompressed 65-byte SEC1 point (`0x04 || X || Y`).
- Signatures: base64url (no padding) of raw 64-byte IEEE P1363 `(r || s)` ECDSA-P256-SHA256.
- Session keys: Ephemeral P-256 ECDH -> HKDF-SHA256(salt=c_nonce||h_nonce, info=dir_label) -> 32B.
- Record encryption: AES-256-GCM with 12-byte directional nonce (`DIR\\x00 || seq_u64be`)
  and explicit AAD binding `host_id|device_id|direction|seq`, strictly enforcing monotonic `seq`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from typing import Literal

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import (
    decode_dss_signature,
    encode_dss_signature,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from praxis.errors import PraxisError

Direction = Literal["c2h", "h2c"]

_DIR_PREFIX: dict[Direction, bytes] = {
    "c2h": b"C2H\x00",
    "h2c": b"H2C\x00",
}
_INFO_C2H = b"praxis-e2ee-v1-c2h"
_INFO_H2C = b"praxis-e2ee-v1-h2c"


class E2EECryptoError(PraxisError):
    """Raised on any signature, handshake, replay, or AEAD tag verification failure."""


def b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64u_decode(text: str) -> bytes:
    cleaned = text.strip()
    pad = "=" * ((4 - len(cleaned) % 4) % 4)
    try:
        return base64.urlsafe_b64decode(cleaned + pad)
    except Exception as exc:
        raise E2EECryptoError(f"Invalid base64url payload: {exc}") from exc


def generate_p256_keypair() -> tuple[ec.EllipticCurvePrivateKey, bytes]:
    """Generate a P-256 keypair and return `(private_key, raw_65B_uncompressed_public_key)`."""
    priv = ec.generate_private_key(ec.SECP256R1())
    pub_raw = priv.public_key().public_bytes(
        serialization.Encoding.X962,
        serialization.PublicFormat.UncompressedPoint,
    )
    return priv, pub_raw


def private_key_to_pem(priv: ec.EllipticCurvePrivateKey) -> str:
    return priv.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")


def private_key_from_pem(pem: str) -> ec.EllipticCurvePrivateKey:
    loaded = serialization.load_pem_private_key(pem.encode("ascii"), password=None)
    if not isinstance(loaded, ec.EllipticCurvePrivateKey):
        raise E2EECryptoError("Expected P-256 EllipticCurvePrivateKey.")
    return loaded


def public_key_from_raw(raw_pub: bytes) -> ec.EllipticCurvePublicKey:
    if len(raw_pub) != 65 or raw_pub[0] != 0x04:
        raise E2EECryptoError("Expected 65-byte uncompressed P-256 public key.")
    try:
        return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), raw_pub)
    except Exception as exc:
        raise E2EECryptoError(f"Invalid P-256 public key point: {exc}") from exc


def sign_p1363(priv: ec.EllipticCurvePrivateKey, data: bytes) -> bytes:
    """Sign `data` with ECDSA-P256-SHA256 and return 64-byte IEEE P1363 `(r || s)`."""
    der_sig = priv.sign(data, ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der_sig)
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def verify_p1363(pub_raw: bytes, signature_64: bytes, data: bytes) -> None:
    """Verify 64-byte IEEE P1363 ECDSA-P256-SHA256 signature (raises E2EECryptoError on fail)."""
    if len(signature_64) != 64:
        raise E2EECryptoError("Expected 64-byte P-256 P1363 signature.")
    pub = public_key_from_raw(pub_raw)
    r = int.from_bytes(signature_64[:32], "big")
    s = int.from_bytes(signature_64[32:], "big")
    der_sig = encode_dss_signature(r, s)
    try:
        pub.verify(der_sig, data, ec.ECDSA(hashes.SHA256()))
    except InvalidSignature as exc:
        raise E2EECryptoError("ECDSA signature verification failed.") from exc


def compute_pair_proof(
    pair_token: str,
    host_id: str,
    device_id: str,
    device_pub_raw: bytes,
) -> bytes:
    """Compute HMAC-SHA256 pairing proof so `pair_token` NEVER crosses the untrusted Relay."""
    msg = (
        f"praxis-pair-proof-v1|{host_id}|{device_id}|".encode()
        + device_pub_raw
    )
    return hmac.new(pair_token.encode("utf-8"), msg, hashlib.sha256).digest()


def compute_relay_client_token(
    relay_host_token: str,
    host_id: str,
    device_id: str,
) -> str:
    """Derive zero-state per-device Relay registration token (H4 anti-spoofing)."""
    msg = f"praxis-relay-client-v1|{host_id}|{device_id}".encode()
    return hmac.new(relay_host_token.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def pair_req_transcript(
    host_id: str,
    device_id: str,
    device_pub_raw: bytes,
    pair_proof: bytes,
) -> bytes:
    return (
        f"praxis-pair-v2|{host_id}|{device_id}|".encode()
        + device_pub_raw
        + b"|"
        + pair_proof
    )


def pair_ack_transcript(
    host_id: str,
    device_id: str,
    channel_id: str,
    device_pub_raw: bytes,
    pair_proof: bytes,
) -> bytes:
    return (
        f"praxis-pair-ack-v2|{host_id}|{device_id}|{channel_id}|".encode()
        + device_pub_raw
        + b"|"
        + pair_proof
    )


def handshake_c2h_transcript(
    host_id: str,
    device_id: str,
    c_eph_pub: bytes,
    c_nonce: bytes,
    ts_ms: int,
) -> bytes:
    return (
        f"praxis-hs-c2h-v2|{host_id}|{device_id}|{ts_ms}|".encode()
        + c_eph_pub
        + b"|"
        + c_nonce
    )


def handshake_h2c_transcript(
    host_id: str,
    device_id: str,
    c_eph_pub: bytes,
    h_eph_pub: bytes,
    c_nonce: bytes,
    h_nonce: bytes,
    ts_ms: int,
) -> bytes:
    return (
        f"praxis-hs-h2c-v2|{host_id}|{device_id}|{ts_ms}|".encode()
        + c_eph_pub
        + b"|"
        + h_eph_pub
        + b"|"
        + c_nonce
        + b"|"
        + h_nonce
    )


def derive_session_keys(
    *,
    my_eph_priv: ec.EllipticCurvePrivateKey,
    peer_eph_pub_raw: bytes,
    c_nonce: bytes,
    h_nonce: bytes,
) -> tuple[bytes, bytes]:
    """Derive directional 32-byte AES-256-GCM keys `(k_c2h, k_h2c)` via ECDH + HKDF-SHA256."""
    if len(c_nonce) < 16 or len(h_nonce) < 16:
        raise E2EECryptoError("Handshake nonces must be >= 16 bytes.")
    peer_pub = public_key_from_raw(peer_eph_pub_raw)
    shared_secret = my_eph_priv.exchange(ec.ECDH(), peer_pub)
    salt = c_nonce + h_nonce
    k_c2h = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=_INFO_C2H,
    ).derive(shared_secret)
    k_h2c = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=_INFO_H2C,
    ).derive(shared_secret)
    return k_c2h, k_h2c


@dataclass
class E2EESessionCipher:
    """Stateful AEAD session cipher enforcing strict monotonic sequence numbers (anti-replay)."""

    host_id: str
    device_id: str
    role: Literal["host", "client"]
    k_c2h: bytes
    k_h2c: bytes
    send_seq: int = 0
    last_recv_seq: int = 0

    def _send_dir(self) -> Direction:
        return "h2c" if self.role == "host" else "c2h"

    def _recv_dir(self) -> Direction:
        return "c2h" if self.role == "host" else "h2c"

    def _key_for(self, direction: Direction) -> bytes:
        return self.k_c2h if direction == "c2h" else self.k_h2c

    def _nonce(self, direction: Direction, seq: int) -> bytes:
        if seq <= 0 or seq >= (1 << 63):
            raise E2EECryptoError(f"Invalid E2EE sequence number: {seq}")
        return _DIR_PREFIX[direction] + seq.to_bytes(8, "big")

    def _aad(self, direction: Direction, seq: int) -> bytes:
        return f"{self.host_id}|{self.device_id}|{direction}|{seq}".encode()

    def encrypt_bytes(self, plaintext: bytes) -> tuple[int, str]:
        self.send_seq += 1
        seq = self.send_seq
        direction = self._send_dir()
        ct = AESGCM(self._key_for(direction)).encrypt(
            self._nonce(direction, seq),
            plaintext,
            self._aad(direction, seq),
        )
        return seq, b64u_encode(ct)

    def decrypt_bytes(self, seq: int, ct_b64: str) -> bytes:
        if seq <= self.last_recv_seq:
            raise E2EECryptoError(
                f"Replay or out-of-order E2EE frame rejected (seq={seq} <= {self.last_recv_seq})."
            )
        direction = self._recv_dir()
        ct = b64u_decode(ct_b64)
        try:
            pt = AESGCM(self._key_for(direction)).decrypt(
                self._nonce(direction, seq),
                ct,
                self._aad(direction, seq),
            )
        except InvalidTag as exc:
            raise E2EECryptoError("AES-256-GCM authentication tag verification failed.") from exc
        self.last_recv_seq = seq
        return pt


def generate_nonce_16() -> bytes:
    return secrets.token_bytes(16)
