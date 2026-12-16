//! Praxis Zero-Knowledge Stateless Ciphertext Relay + Embedded E2EE PWA Server.
//!
//! Security invariants:
//! - Never parses, inspects, logs, or persists application plaintext.
//! - Enforces first-message registration within 5s (never accepts secrets in URL query params).
//! - Validates `Origin` header on browser WebSocket upgrades when `ALLOWED_ORIGINS` is set.
//! - Fail-closed `RELAY_HOST_TOKEN` (constant-time comparison) unless `ALLOW_INSECURE_OPEN_RELAY=1`.
//! - Zero-state per-device HMAC `client_token` verification (H4): unauthenticated clients cannot
//!   hijack an online device slot or inject `hello`/`enc` frames; pairing sockets are isolated and
//!   restricted strictly to `pair_req`/`pair_ack`.
//! - Strictly bounded connections/rooms/clients + read idle timeout + connection-ID-scoped cleanup.

use std::collections::{HashMap, HashSet};
use std::env;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, RwLock};
use tracing::{error, info, warn};

const MAX_WS_FRAME_BYTES: usize = 1024 * 1024; // 1 MiB
const REGISTER_TIMEOUT_SECS: u64 = 5;
const READ_IDLE_TIMEOUT_SECS: u64 = 120;
const PING_INTERVAL_SECS: u64 = 30;
const CLIENT_CHANNEL_BOUND: usize = 128;
const MAX_CONNECTIONS: usize = 128;
const MAX_ROOMS: usize = 32;
const MAX_CLIENTS_PER_ROOM: usize = 16;
const MAX_PAIRING_PER_ROOM: usize = 4;

// Embedded zero-dependency E2EE PWA assets (single-binary deployment!)
const PWA_INDEX_HTML: &str = include_str!("../../pwa/index.html");
const PWA_STYLES_CSS: &str = include_str!("../../pwa/styles.css");
const PWA_CRYPTO_JS: &str = include_str!("../../pwa/crypto.js");
const PWA_APP_JS: &str = include_str!("../../pwa/app.js");
const PWA_MANIFEST: &str = include_str!("../../pwa/manifest.webmanifest");
const PWA_SW_JS: &str = include_str!("../../pwa/sw.js");
const PWA_ICON_SVG: &str = include_str!("../../pwa/icon.svg");

#[derive(Clone)]
struct AppState {
    rooms: Arc<RwLock<HashMap<String, Room>>>,
    host_token: Option<String>,
    allowed_origins: Arc<HashSet<String>>,
    next_conn_id: Arc<AtomicU64>,
    active_conns: Arc<AtomicUsize>,
}

struct ConnGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClientRole {
    Host,
    AuthedClient,
    PairingClient,
}

struct Room {
    host: Option<(u64, mpsc::Sender<String>)>,
    clients: HashMap<String, (u64, mpsc::Sender<String>)>,
    pairing_clients: HashMap<String, (u64, mpsc::Sender<String>)>,
}

impl Room {
    fn new() -> Self {
        Self {
            host: None,
            clients: HashMap::new(),
            pairing_clients: HashMap::new(),
        }
    }

    fn cleanup_host(&mut self, conn_id: u64) -> bool {
        if let Some((stored_id, _)) = &self.host {
            if *stored_id == conn_id {
                self.host = None;
                return true;
            }
        }
        false
    }

    fn cleanup_client(&mut self, device_id: &str, conn_id: u64) -> bool {
        if let Some((stored_id, _)) = self.clients.get(device_id) {
            if *stored_id == conn_id {
                self.clients.remove(device_id);
                return true;
            }
        }
        false
    }

    fn cleanup_pairing(&mut self, device_id: &str, conn_id: u64) -> bool {
        if let Some((stored_id, _)) = self.pairing_clients.get(device_id) {
            if *stored_id == conn_id {
                self.pairing_clients.remove(device_id);
                return true;
            }
        }
        false
    }

    fn is_empty(&self) -> bool {
        self.host.is_none() && self.clients.is_empty() && self.pairing_clients.is_empty()
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum InboundMsg {
    Register {
        role: String,
        host_id: String,
        #[serde(default)]
        device_id: Option<String>,
        #[serde(default)]
        host_token: Option<String>,
        #[serde(default)]
        client_token: Option<String>,
        #[serde(default)]
        pairing: bool,
    },
    Relay {
        to: String,
        payload: serde_json::Value,
    },
    Ping,
}

#[derive(Serialize)]
struct OutboundRelay {
    #[serde(rename = "type")]
    msg_type: &'static str,
    from: String,
    payload: serde_json::Value,
}

fn ct_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// Pure zero-dependency FIPS 180-4 SHA-256 + RFC 2104 HMAC-SHA256 for zero-state client_token (H4)
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut buf = Vec::with_capacity(data.len() + 72);
    buf.extend_from_slice(data);
    buf.push(0x80);
    while (buf.len() % 64) != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in buf.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hmac_sha256_hex(key: &[u8], msg: &[u8]) -> String {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let digest = sha256(key);
        key_block[..32].copy_from_slice(&digest);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }
    let mut inner = Vec::with_capacity(64 + msg.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(msg);
    let inner_hash = sha256(&inner);

    let mut outer = Vec::with_capacity(96);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&inner_hash);
    let mac = sha256(&outer);

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut hex_out = String::with_capacity(64);
    for b in mac {
        hex_out.push(HEX[(b >> 4) as usize] as char);
        hex_out.push(HEX[(b & 0x0f) as usize] as char);
    }
    hex_out
}

fn expected_client_token(host_token: &str, host_id: &str, device_id: &str) -> String {
    let msg = format!("praxis-relay-client-v1|{}|{}", host_id, device_id);
    hmac_sha256_hex(host_token.as_bytes(), msg.as_bytes())
}

fn valid_id(s: &str) -> bool {
    let len = s.len();
    (4..=64).contains(&len)
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn apply_security_headers(mut resp: Response, content_type: &'static str) -> Response {
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    h.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(
            "default-src 'self'; script-src 'self'; style-src 'self'; \
             connect-src 'self' wss: ws:; img-src 'self' blob: data:; \
             object-src 'none'; base-uri 'none'; frame-ancestors 'none'; \
             form-action 'self'; require-trusted-types-for 'script'; \
             trusted-types praxis-sw",
        ),
    );
    h.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    h.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    h.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("strict-origin-when-cross-origin"),
    );
    h.insert(
        header::HeaderName::from_static("cross-origin-opener-policy"),
        HeaderValue::from_static("same-origin-allow-popups"),
    );
    h.insert(
        header::HeaderName::from_static("cross-origin-resource-policy"),
        HeaderValue::from_static("same-origin"),
    );
    h.insert(
        header::HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("geolocation=()"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp
}

async fn serve_index() -> Response {
    apply_security_headers(PWA_INDEX_HTML.into_response(), "text/html; charset=utf-8")
}
async fn serve_styles() -> Response {
    apply_security_headers(PWA_STYLES_CSS.into_response(), "text/css; charset=utf-8")
}
async fn serve_crypto() -> Response {
    apply_security_headers(
        PWA_CRYPTO_JS.into_response(),
        "application/javascript; charset=utf-8",
    )
}
async fn serve_app() -> Response {
    apply_security_headers(
        PWA_APP_JS.into_response(),
        "application/javascript; charset=utf-8",
    )
}
async fn serve_manifest() -> Response {
    apply_security_headers(
        PWA_MANIFEST.into_response(),
        "application/manifest+json; charset=utf-8",
    )
}
async fn serve_sw() -> Response {
    apply_security_headers(
        PWA_SW_JS.into_response(),
        "application/javascript; charset=utf-8",
    )
}
async fn serve_icon() -> Response {
    apply_security_headers(PWA_ICON_SVG.into_response(), "image/svg+xml")
}
async fn healthz() -> &'static str {
    "ok"
}

fn try_acquire_conn(counter: &Arc<AtomicUsize>) -> Option<ConnGuard> {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        if cur >= MAX_CONNECTIONS {
            return None;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => {
                return Some(ConnGuard {
                    counter: Arc::clone(counter),
                })
            }
            Err(actual) => cur = actual,
        }
    }
}

async fn ws_upgrade(
    ws: WebSocketUpgrade,
    headers: HeaderMap,
    State(state): State<AppState>,
) -> Response {
    if !state.allowed_origins.is_empty() {
        if let Some(origin_val) = headers.get(header::ORIGIN) {
            let origin_str = origin_val.to_str().unwrap_or("").trim();
            if !state.allowed_origins.contains(origin_str) {
                warn!("Rejected WebSocket upgrade from disallowed Origin: {}", origin_str);
                return StatusCode::FORBIDDEN.into_response();
            }
        }
    }
    let Some(guard) = try_acquire_conn(&state.active_conns) else {
        warn!("Rejected WebSocket upgrade: MAX_CONNECTIONS ({}) reached", MAX_CONNECTIONS);
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let conn_id = state.next_conn_id.fetch_add(1, Ordering::Relaxed) + 1;
    ws.max_message_size(MAX_WS_FRAME_BYTES)
        .max_frame_size(MAX_WS_FRAME_BYTES)
        .on_upgrade(move |socket| handle_socket(socket, state, conn_id, guard))
}

async fn reject_and_close(
    ws_tx: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    err_msg: &str,
) {
    let err_json = serde_json::json!({
        "type": "error",
        "error": err_msg,
    })
    .to_string();
    let _ = ws_tx.send(Message::Text(err_json.into())).await;
    let _ = ws_tx.close().await;
}

async fn handle_socket(socket: WebSocket, state: AppState, conn_id: u64, _guard: ConnGuard) {
    let (mut ws_tx, mut ws_rx) = socket.split();

    let first_msg = tokio::time::timeout(
        Duration::from_secs(REGISTER_TIMEOUT_SECS),
        ws_rx.next(),
    )
    .await;

    let raw_reg = match first_msg {
        Ok(Some(Ok(Message::Text(txt)))) => txt,
        _ => {
            let _ = ws_tx.close().await;
            return;
        }
    };

    let (client_role, host_id, device_id) = match serde_json::from_str::<InboundMsg>(&raw_reg) {
        Ok(InboundMsg::Register {
            role,
            host_id,
            device_id,
            host_token,
            client_token,
            pairing,
        }) => {
            if !valid_id(&host_id) {
                reject_and_close(&mut ws_tx, "Invalid host_id.").await;
                return;
            }
            if role == "host" {
                if let Some(expected) = &state.host_token {
                    let provided = host_token.as_deref().unwrap_or("");
                    if !ct_eq(expected, provided) {
                        warn!("Rejected host registration with invalid host_token");
                        reject_and_close(&mut ws_tx, "Invalid host_token.").await;
                        return;
                    }
                }
                (ClientRole::Host, host_id, String::new())
            } else if role == "client" {
                let did = device_id.unwrap_or_default();
                if !valid_id(&did) {
                    reject_and_close(&mut ws_tx, "Invalid device_id.").await;
                    return;
                }
                if let Some(expected_host_tok) = &state.host_token {
                    if pairing {
                        (ClientRole::PairingClient, host_id, did)
                    } else {
                        let expected_ct = expected_client_token(expected_host_tok, &host_id, &did);
                        let provided_ct = client_token.as_deref().unwrap_or("");
                        if !ct_eq(&expected_ct, provided_ct) {
                            warn!(
                                "Rejected unauthenticated client registration for {} -> {}",
                                did, host_id
                            );
                            reject_and_close(&mut ws_tx, "Invalid client_token.").await;
                            return;
                        }
                        (ClientRole::AuthedClient, host_id, did)
                    }
                } else {
                    // Open local dev mode (ALLOW_INSECURE_OPEN_RELAY=1)
                    let r = if pairing {
                        ClientRole::PairingClient
                    } else {
                        ClientRole::AuthedClient
                    };
                    (r, host_id, did)
                }
            } else {
                reject_and_close(&mut ws_tx, "Invalid role.").await;
                return;
            }
        }
        _ => {
            reject_and_close(&mut ws_tx, "Invalid registration frame.").await;
            return;
        }
    };

    let (tx, mut rx) = mpsc::channel::<String>(CLIENT_CHANNEL_BOUND);

    // Register in room with strict isolation between authenticated clients and pairing sockets (H4)
    let reg_result: Result<(), &'static str> = {
        let mut rooms = state.rooms.write().await;
        match client_role {
            ClientRole::Host => {
                if !rooms.contains_key(&host_id) && rooms.len() >= MAX_ROOMS {
                    Err("Relay room capacity exceeded.")
                } else {
                    let room = rooms.entry(host_id.clone()).or_insert_with(Room::new);
                    room.host = Some((conn_id, tx.clone()));
                    let _ = tx.try_send(r#"{"type":"registered","role":"host"}"#.to_string());
                    let presence = r#"{"type":"presence","host_online":true}"#.to_string();
                    for (_, client_tx) in room.clients.values() {
                        let _ = client_tx.try_send(presence.clone());
                    }
                    info!("Host registered: {} (conn={})", host_id, conn_id);
                    Ok(())
                }
            }
            ClientRole::AuthedClient => match rooms.get_mut(&host_id) {
                Some(room) if room.host.is_some() => {
                    if !room.clients.contains_key(&device_id)
                        && room.clients.len() >= MAX_CLIENTS_PER_ROOM
                    {
                        Err("Too many clients connected to host.")
                    } else {
                        room.clients.insert(device_id.clone(), (conn_id, tx.clone()));
                        let reg_reply = serde_json::json!({
                            "type": "registered",
                            "role": "client",
                            "host_online": true,
                        })
                        .to_string();
                        let _ = tx.try_send(reg_reply);
                        info!(
                            "Authed client registered: {} -> {} (conn={})",
                            device_id, host_id, conn_id
                        );
                        Ok(())
                    }
                }
                _ => Err("Host is offline."),
            },
            ClientRole::PairingClient => match rooms.get_mut(&host_id) {
                Some(room) if room.host.is_some() => {
                    if room.clients.contains_key(&device_id) {
                        // Never allow an unauthenticated pairing socket to hijack an active device!
                        Err("Device ID is already active.")
                    } else if !room.pairing_clients.contains_key(&device_id)
                        && room.pairing_clients.len() >= MAX_PAIRING_PER_ROOM
                    {
                        Err("Too many concurrent pairing attempts.")
                    } else {
                        room.pairing_clients
                            .insert(device_id.clone(), (conn_id, tx.clone()));
                        let reg_reply = serde_json::json!({
                            "type": "registered",
                            "role": "client",
                            "pairing": true,
                            "host_online": true,
                        })
                        .to_string();
                        let _ = tx.try_send(reg_reply);
                        info!(
                            "Pairing socket registered: {} -> {} (conn={})",
                            device_id, host_id, conn_id
                        );
                        Ok(())
                    }
                }
                _ => Err("Host is offline."),
            },
        }
    };

    if let Err(err_msg) = reg_result {
        reject_and_close(&mut ws_tx, err_msg).await;
        return;
    }

    let writer_task = tokio::spawn(async move {
        let mut ping_tick = tokio::time::interval(Duration::from_secs(PING_INTERVAL_SECS));
        ping_tick.tick().await;
        loop {
            tokio::select! {
                maybe_msg = rx.recv() => {
                    match maybe_msg {
                        Some(msg) => {
                            if ws_tx.send(Message::Text(msg.into())).await.is_err() {
                                break;
                            }
                        }
                        None => break,
                    }
                }
                _ = ping_tick.tick() => {
                    if ws_tx.send(Message::Ping(Vec::new().into())).await.is_err() {
                        break;
                    }
                }
            }
        }
        let _ = ws_tx.close().await;
    });

    loop {
        let next_frame = tokio::time::timeout(
            Duration::from_secs(READ_IDLE_TIMEOUT_SECS),
            ws_rx.next(),
        )
        .await;
        let frame = match next_frame {
            Ok(Some(Ok(f))) => f,
            _ => break,
        };
        let text = match frame {
            Message::Text(t) => t,
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) => continue,
            _ => continue,
        };
        if text.len() > MAX_WS_FRAME_BYTES {
            break;
        }
        match serde_json::from_str::<InboundMsg>(&text) {
            Ok(InboundMsg::Ping) => {
                let _ = tx.try_send(r#"{"type":"pong"}"#.to_string());
            }
            Ok(InboundMsg::Relay { to, payload }) => {
                let rooms = state.rooms.read().await;
                if let Some(room) = rooms.get(&host_id) {
                    match client_role {
                        ClientRole::Host => {
                            let kind = payload.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                            let target = room.clients.get(&to).or_else(|| {
                                if kind == "pair_ack" {
                                    room.pairing_clients.get(&to)
                                } else {
                                    None
                                }
                            });
                            if let Some((_, c_tx)) = target {
                                let out = serde_json::to_string(&OutboundRelay {
                                    msg_type: "relay",
                                    from: "host".to_string(),
                                    payload,
                                })
                                .unwrap_or_default();
                                let _ = c_tx.try_send(out);
                            }
                        }
                        ClientRole::AuthedClient => {
                            if to == "host" {
                                if let Some((_, h_tx)) = &room.host {
                                    let out = serde_json::to_string(&OutboundRelay {
                                        msg_type: "relay",
                                        from: device_id.clone(),
                                        payload,
                                    })
                                    .unwrap_or_default();
                                    let _ = h_tx.try_send(out);
                                }
                            }
                        }
                        ClientRole::PairingClient => {
                            // H4: Unauthenticated pairing sockets may ONLY forward `pair_req`!
                            let kind = payload.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                            if to == "host" && kind == "pair_req" {
                                if let Some((_, h_tx)) = &room.host {
                                    let out = serde_json::to_string(&OutboundRelay {
                                        msg_type: "relay",
                                        from: device_id.clone(),
                                        payload,
                                    })
                                    .unwrap_or_default();
                                    let _ = h_tx.try_send(out);
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Connection-ID-scoped cleanup on disconnect (H2 / H4 / H5)
    {
        let mut rooms = state.rooms.write().await;
        if let Some(room) = rooms.get_mut(&host_id) {
            match client_role {
                ClientRole::Host => {
                    if room.cleanup_host(conn_id) {
                        let offline_notice =
                            r#"{"type":"presence","host_online":false}"#.to_string();
                        for (_, client_tx) in room.clients.values() {
                            let _ = client_tx.try_send(offline_notice.clone());
                        }
                        info!("Host disconnected: {} (conn={})", host_id, conn_id);
                    }
                }
                ClientRole::AuthedClient => {
                    if room.cleanup_client(&device_id, conn_id) {
                        if let Some((_, h_tx)) = &room.host {
                            let disc = serde_json::json!({
                                "type": "client_disconnected",
                                "device_id": device_id,
                            })
                            .to_string();
                            let _ = h_tx.try_send(disc);
                        }
                        info!(
                            "Authed client disconnected: {} -> {} (conn={})",
                            device_id, host_id, conn_id
                        );
                    }
                }
                ClientRole::PairingClient => {
                    room.cleanup_pairing(&device_id, conn_id);
                }
            }
            if room.is_empty() {
                rooms.remove(&host_id);
            }
        }
    }

    writer_task.abort();
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            env::var("RUST_LOG").unwrap_or_else(|_| "praxis_relay=info".to_string()),
        )
        .init();

    let bind_addr: SocketAddr = env::var("RELAY_BIND")
        .unwrap_or_else(|_| "127.0.0.1:8787".to_string())
        .parse()
        .expect("Invalid RELAY_BIND socket address");

    let host_token = env::var("RELAY_HOST_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let allow_insecure_open = env::var("ALLOW_INSECURE_OPEN_RELAY")
        .map(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if host_token.is_none() {
        if !allow_insecure_open {
            error!(
                "Refusing to start without RELAY_HOST_TOKEN. Set RELAY_HOST_TOKEN (or \
                 ALLOW_INSECURE_OPEN_RELAY=1 for local dev only)."
            );
            std::process::exit(2);
        }
        warn!("ALLOW_INSECURE_OPEN_RELAY=1 active; running WITHOUT host registration token!");
    }

    let allowed_origins: HashSet<String> = env::var("ALLOWED_ORIGINS")
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let state = AppState {
        rooms: Arc::new(RwLock::new(HashMap::new())),
        host_token,
        allowed_origins: Arc::new(allowed_origins),
        next_conn_id: Arc::new(AtomicU64::new(0)),
        active_conns: Arc::new(AtomicUsize::new(0)),
    };

    let app = Router::new()
        .route("/", get(serve_index))
        .route("/styles.css", get(serve_styles))
        .route("/crypto.js", get(serve_crypto))
        .route("/app.js", get(serve_app))
        .route("/manifest.webmanifest", get(serve_manifest))
        .route("/sw.js", get(serve_sw))
        .route("/icon.svg", get(serve_icon))
        .route("/healthz", get(healthz))
        .route("/ws", get(ws_upgrade))
        .with_state(state);

    info!("praxis-relay listening on {}", bind_addr);
    let listener = tokio::net::TcpListener::bind(bind_addr)
        .await
        .expect("Failed to bind RELAY_BIND");
    axum::serve(listener, app)
        .await
        .expect("Relay server exited unexpectedly");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hmac_sha256_rfc4231_vectors() {
        // RFC 4231 Test Case 2: Key = "Jefe", Data = "what do ya want for nothing?"
        let mac = hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            mac,
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // Key > 64 bytes (RFC 4231 Test Case 6)
        let long_key = vec![0xaa; 131];
        let mac6 = hmac_sha256_hex(
            &long_key,
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        );
        assert_eq!(
            mac6,
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn test_ct_eq_and_valid_id() {
        assert!(ct_eq("secret-token-123", "secret-token-123"));
        assert!(!ct_eq("secret-token-123", "secret-token-124"));
        assert!(!ct_eq("short", "longer"));

        assert!(valid_id("host_abc-01.test"));
        assert!(!valid_id("ab"));
        assert!(!valid_id("bad/id"));
        assert!(!valid_id("bad space"));
    }

    #[test]
    fn test_room_conn_id_scoped_cleanup() {
        let mut room = Room::new();
        let (tx1, _rx1) = mpsc::channel(4);
        let (tx2, _rx2) = mpsc::channel(4);

        room.host = Some((10, tx1.clone()));
        room.host = Some((20, tx2.clone()));
        assert!(!room.cleanup_host(10));
        assert!(room.host.is_some());
        assert!(room.cleanup_host(20));
        assert!(room.host.is_none());

        room.clients.insert("dev_1".to_string(), (30, tx1.clone()));
        room.clients.insert("dev_1".to_string(), (40, tx2));
        assert!(!room.cleanup_client("dev_1", 30));
        assert!(room.clients.contains_key("dev_1"));
        assert!(room.cleanup_client("dev_1", 40));

        room.pairing_clients.insert("dev_pair".to_string(), (50, tx1));
        assert!(!room.is_empty());
        assert!(room.cleanup_pairing("dev_pair", 50));
        assert!(room.is_empty());
    }

    #[test]
    fn test_security_headers_present() {
        let resp = apply_security_headers("ok".into_response(), "text/html; charset=utf-8");
        let h = resp.headers();
        let csp = h
            .get(header::CONTENT_SECURITY_POLICY)
            .unwrap()
            .to_str()
            .unwrap();
        assert!(csp.contains("require-trusted-types-for 'script'"));
        assert!(csp.contains("trusted-types praxis-sw"));
        assert_eq!(h.get(header::X_FRAME_OPTIONS).unwrap(), "DENY");
        assert_eq!(h.get(header::X_CONTENT_TYPE_OPTIONS).unwrap(), "nosniff");
        assert_eq!(h.get(header::CACHE_CONTROL).unwrap(), "no-cache");
    }
}
