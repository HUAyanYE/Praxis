"""Host-side E2EE Mobile Gateway bridging stateless Rust Relay (WSS) <-> local PraxisDaemon."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import re
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import websockets
from websockets.asyncio.client import ClientConnection

from praxis.config import (
    PraxisConfig,
    blobs_dir_for,
    mobile_dir_for,
)
from praxis.errors import ConfigError, PraxisError
from praxis.mobile.crypto import (
    E2EECryptoError,
    E2EESessionCipher,
    b64u_decode,
    b64u_encode,
    compute_relay_client_token,
    derive_session_keys,
    generate_nonce_16,
    generate_p256_keypair,
    handshake_c2h_transcript,
    handshake_h2c_transcript,
    pair_ack_transcript,
    pair_req_transcript,
    private_key_from_pem,
    sign_p1363,
    verify_p1363,
)
from praxis.mobile.store import MobileDeviceStore
from praxis.runtime.client import DaemonClient
from praxis.schemas.channel import (
    ChannelInboundEnvelope,
    ChannelMeta,
    ControlActionEvent,
    DecisionResponseEvent,
    UserMessageEvent,
    WorkerRelayInputEvent,
)
from praxis.schemas.mobile import (
    EncryptedEnvelopePayload,
    HandshakeAckPayload,
    HandshakeHelloPayload,
    MobileClientPlaintext,
    MobileHostPlaintext,
    PairAckPayload,
    PairedDevice,
    PairRequestPayload,
)
from praxis.schemas.signal import AttachmentRef
from praxis.storage.blobs import BlobStore
from praxis.storage.path_guard import safe_resolve_under

logger = logging.getLogger("praxis.mobile.gateway")

MAX_RELAY_WS_MESSAGE_BYTES = 1024 * 1024  # 1 MiB per WS frame
_SAFE_SUFFIX_RE = re.compile(r"^\.[a-zA-Z0-9]{1,12}$")
_MAX_IN_FLIGHT_PER_SESSION = 16
_UPLOAD_TTL_SEC = 300.0
_HELLO_SKEW_MS = 300_000
_MAX_SEEN_HELLO_NONCES = 4096


@dataclass
class _PendingUpload:
    filename: str
    mime_type: str
    total_chunks: int
    chunks: dict[int, bytes] = field(default_factory=dict[int, bytes])
    total_bytes: int = 0
    created_at: float = field(default_factory=time.monotonic)


@dataclass
class _ActiveMobileSession:
    device: PairedDevice
    cipher: E2EESessionCipher
    daemon_client: DaemonClient
    meta: ChannelMeta
    hello_ts_ms: int = 0
    bad_aead_count: int = 0
    active_chat_req_id: str | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    uploads: dict[str, _PendingUpload] = field(default_factory=dict[str, _PendingUpload])
    in_flight: dict[str, asyncio.Task[None]] = field(
        default_factory=dict[str, asyncio.Task[None]]
    )


class MobileE2EEGateway:
    """Outbound WSS client to stateless Rust Relay; decrypts locally and forwards to Daemon."""

    def __init__(
        self,
        *,
        home: Path,
        config: PraxisConfig,
        relay_url: str,
        relay_host_token: str | None = None,
        daemon_role_token: str | None = None,
    ) -> None:
        self.home = home.expanduser().resolve()
        self.config = config
        self.relay_url = relay_url.strip()
        if not self.relay_url.lower().startswith(("wss://", "ws://")):
            raise ConfigError(f"relay_url must start with wss:// or ws://, got {self.relay_url!r}")
        self.relay_host_token = (relay_host_token or "").strip()
        self._daemon_role_token = daemon_role_token
        self.store = MobileDeviceStore(mobile_dir_for(self.home))
        self.blob_store = BlobStore(blobs_dir_for(self.home))
        self.host_identity = self.store.ensure_host_identity(now=self._now())
        self._host_priv = private_key_from_pem(self.host_identity.private_key_pem)
        self._sessions: dict[str, _ActiveMobileSession] = {}
        self._seen_hello_nonces: dict[bytes, float] = {}
        self._device_hs_locks: dict[str, asyncio.Lock] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self._stop_event = asyncio.Event()
        self._ws: ClientConnection | None = None
        self._ws_send_lock = asyncio.Lock()

    def _now(self) -> datetime:
        return datetime.now(self.config.timezone.zoneinfo())

    def request_stop(self) -> None:
        self._stop_event.set()

    async def _send_relay_json(self, payload: dict[str, Any]) -> None:
        ws = self._ws
        if ws is None:
            return
        raw = json.dumps(payload, ensure_ascii=False)
        async with self._ws_send_lock:
            await ws.send(raw)

    async def _send_to_device(self, device_id: str, inner_payload: dict[str, Any]) -> None:
        await self._send_relay_json(
            {
                "type": "relay",
                "to": device_id,
                "payload": inner_payload,
            }
        )

    async def _send_encrypted(
        self,
        session: _ActiveMobileSession,
        msg: MobileHostPlaintext,
    ) -> None:
        pt = msg.model_dump_json().encode("utf-8")
        # C3: Serialize sequence allocation + AEAD encryption + WS transmission per session!
        async with session.send_lock:
            seq, ct_b64 = session.cipher.encrypt_bytes(pt)
            enc = EncryptedEnvelopePayload(seq=seq, ct=ct_b64)
            await self._send_to_device(session.device.device_id, enc.model_dump(mode="json"))

    async def _close_session(self, device_id: str) -> None:
        sess = self._sessions.pop(device_id, None)
        if sess is None:
            return
        for t in list(sess.in_flight.values()):
            t.cancel()
        if sess.in_flight:
            await asyncio.gather(*list(sess.in_flight.values()), return_exceptions=True)
        sess.in_flight.clear()
        with contextlib.suppress(Exception):
            await sess.daemon_client.close()

    def _spawn_device_handshake(self, sender_id: str, coro: Any) -> None:
        """Run pair_req / hello off the WS read loop, serialized per sender_id (M2)."""
        lock = self._device_hs_locks.setdefault(sender_id, asyncio.Lock())

        async def _runner() -> None:
            async with lock:
                await coro

        task = asyncio.create_task(_runner())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def handle_relay_message(self, raw_text: str) -> None:
        """Process one incoming JSON envelope from the stateless Rust Relay."""
        try:
            outer: dict[str, Any] = json.loads(raw_text)
        except json.JSONDecodeError:
            return
        msg_type = str(outer.get("type") or "")
        if msg_type in ("registered", "pong", "presence"):
            return
        if msg_type == "client_disconnected":
            dev_id = str(outer.get("device_id") or "").strip()
            if dev_id:
                await self._close_session(dev_id)
            return
        if msg_type != "relay":
            return

        sender_id = str(outer.get("from") or "").strip()
        payload = outer.get("payload")
        if not sender_id or not isinstance(payload, dict):
            return
        payload_d = cast(dict[str, Any], payload)
        kind = str(payload_d.get("kind") or "")

        if kind == "pair_req":
            self._spawn_device_handshake(sender_id, self._handle_pair_req(sender_id, payload_d))
        elif kind == "hello":
            self._spawn_device_handshake(sender_id, self._handle_hello(sender_id, payload_d))
        elif kind == "enc":
            await self._handle_encrypted(sender_id, payload_d)

    async def _handle_pair_req(self, sender_id: str, payload_d: dict[str, Any]) -> None:
        try:
            req = PairRequestPayload.model_validate(payload_d)
            if req.device_id != sender_id:
                raise E2EECryptoError("device_id mismatch with relay sender.")
            dev_pub_raw = b64u_decode(req.device_pub_b64)
            pair_proof = b64u_decode(req.pair_proof_b64)
            if len(pair_proof) != 32:
                raise E2EECryptoError("Invalid pairing proof length.")
            sig_64 = b64u_decode(req.sig_b64)
            transcript = pair_req_transcript(
                self.host_identity.host_id, req.device_id, dev_pub_raw, pair_proof
            )
            verify_p1363(dev_pub_raw, sig_64, transcript)
            device = self.store.consume_pairing_and_register(
                host_id=self.host_identity.host_id,
                pair_proof=pair_proof,
                device_id=req.device_id,
                device_name=req.device_name,
                device_pub_b64=req.device_pub_b64,
                now=self._now(),
            )
            ack_sig = sign_p1363(
                self._host_priv,
                pair_ack_transcript(
                    self.host_identity.host_id,
                    device.device_id,
                    device.channel_id,
                    dev_pub_raw,
                    pair_proof,
                ),
            )
            client_tok = (
                compute_relay_client_token(
                    self.relay_host_token,
                    self.host_identity.host_id,
                    device.device_id,
                )
                if self.relay_host_token
                else ""
            )
            ack = PairAckPayload(
                ok=True,
                device_id=device.device_id,
                channel_id=device.channel_id,
                host_id=self.host_identity.host_id,
                sig_b64=b64u_encode(ack_sig),
                relay_client_token=client_tok,
            )
            logger.info(
                "Paired mobile device %s (%s -> %s)",
                device.device_id,
                device.name,
                device.channel_id,
            )
            await self._send_to_device(sender_id, ack.model_dump(mode="json"))
        except Exception as exc:
            logger.warning("Mobile pairing rejected for %s: %s", sender_id, exc)
            ack_err = PairAckPayload(ok=False, error=str(exc)[:240])
            await self._send_to_device(sender_id, ack_err.model_dump(mode="json"))

    def _prune_hello_nonces(self, now_mono: float) -> None:
        cutoff = now_mono - 600.0
        if len(self._seen_hello_nonces) > _MAX_SEEN_HELLO_NONCES // 2:
            self._seen_hello_nonces = {
                k: ts for k, ts in self._seen_hello_nonces.items() if ts >= cutoff
            }
        while len(self._seen_hello_nonces) >= _MAX_SEEN_HELLO_NONCES:
            oldest_k = next(iter(self._seen_hello_nonces))
            self._seen_hello_nonces.pop(oldest_k, None)

    async def _handle_hello(self, sender_id: str, payload_d: dict[str, Any]) -> None:
        try:
            hello = HandshakeHelloPayload.model_validate(payload_d)
            if hello.device_id != sender_id:
                raise E2EECryptoError("Handshake device_id mismatch.")
            device = self.store.get_active_device(hello.device_id)
            if device is None:
                raise E2EECryptoError("Device is unknown or revoked. Re-pair from host.")

            # H4: Anti-replay timestamp + monotonic ts + nonce cache BEFORE touching active session!
            now_ms = int(time.time() * 1000)
            if abs(now_ms - hello.ts_ms) > _HELLO_SKEW_MS:
                raise E2EECryptoError("Handshake timestamp out of skew window.")
            existing = self._sessions.get(device.device_id)
            if existing is not None and hello.ts_ms < existing.hello_ts_ms:
                raise E2EECryptoError("Stale handshake timestamp rejected.")

            c_eph_raw = b64u_decode(hello.c_eph_pub_b64)
            c_nonce = b64u_decode(hello.c_nonce_b64)
            if len(c_nonce) < 16:
                raise E2EECryptoError("Handshake nonce too short.")
            if c_nonce in self._seen_hello_nonces:
                raise E2EECryptoError("Replayed handshake nonce rejected.")

            c_sig = b64u_decode(hello.sig_b64)
            dev_pub_raw = b64u_decode(device.public_key_raw_b64)
            verify_p1363(
                dev_pub_raw,
                c_sig,
                handshake_c2h_transcript(
                    self.host_identity.host_id,
                    device.device_id,
                    c_eph_raw,
                    c_nonce,
                    hello.ts_ms,
                ),
            )
            now_mono = time.monotonic()
            self._prune_hello_nonces(now_mono)
            self._seen_hello_nonces[c_nonce] = now_mono

            h_eph_priv, h_eph_raw = generate_p256_keypair()
            h_nonce = generate_nonce_16()
            k_c2h, k_h2c = derive_session_keys(
                my_eph_priv=h_eph_priv,
                peer_eph_pub_raw=c_eph_raw,
                c_nonce=c_nonce,
                h_nonce=h_nonce,
            )
            h_sig = sign_p1363(
                self._host_priv,
                handshake_h2c_transcript(
                    self.host_identity.host_id,
                    device.device_id,
                    c_eph_raw,
                    h_eph_raw,
                    c_nonce,
                    h_nonce,
                    hello.ts_ms,
                ),
            )

            # Establish dedicated IPC client to local PraxisDaemon locked to remote_e2ee_owned!
            await self._close_session(device.device_id)
            daemon_client = await DaemonClient.connect(
                self.home,
                timeout_sec=3.0,
                role="mobile_e2ee",
                role_token=self._daemon_role_token,
            )
            meta = ChannelMeta(
                channel_id=device.channel_id,
                security_tier="remote_e2ee_owned",
                owner_verified=True,
                supports_streaming=True,
                supports_local_tty=False,
                remote_allow_host_cmd=device.allow_high_risk_approval,
                sender_id=device.device_id,
            )
            try:
                status_snap, state_snap = await daemon_client.subscribe(meta)
            except Exception:
                await daemon_client.close()
                raise

            cipher = E2EESessionCipher(
                host_id=self.host_identity.host_id,
                device_id=device.device_id,
                role="host",
                k_c2h=k_c2h,
                k_h2c=k_h2c,
            )
            session = _ActiveMobileSession(
                device=device,
                cipher=cipher,
                daemon_client=daemon_client,
                meta=meta,
                hello_ts_ms=hello.ts_ms,
            )
            self._sessions[device.device_id] = session
            self.store.touch_last_seen(device.device_id, now=self._now())

            ack = HandshakeAckPayload(
                ok=True,
                h_eph_pub_b64=b64u_encode(h_eph_raw),
                h_nonce_b64=b64u_encode(h_nonce),
                channel_id=device.channel_id,
                sig_b64=b64u_encode(h_sig),
            )
            await self._send_to_device(sender_id, ack.model_dump(mode="json"))

            # Immediately push initial encrypted status + recent history + queued handoff events
            await self._send_encrypted(
                session,
                MobileHostPlaintext(
                    op="status",
                    status=status_snap,
                    client_state=state_snap,
                ),
            )
            with contextlib.suppress(Exception):
                h_items, h_digest = await daemon_client.get_history(max_messages=40)
                if h_items or h_digest is not None:
                    await self._send_encrypted(
                        session,
                        MobileHostPlaintext(
                            op="history_sync",
                            history_items=h_items,
                            latest_digest=h_digest,
                            client_state=daemon_client.last_client_state,
                        ),
                    )
            queued = daemon_client.drain_pushed_events()
            if queued:
                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(
                        op="push_events",
                        events=queued,
                        client_state=daemon_client.last_client_state,
                    ),
                )
            logger.info("E2EE session established for %s (%s)", device.device_id, device.channel_id)
        except Exception as exc:
            logger.warning("E2EE handshake failed for %s: %s", sender_id, exc)
            ack_err = HandshakeAckPayload(ok=False, error=str(exc)[:240])
            await self._send_to_device(sender_id, ack_err.model_dump(mode="json"))

    async def _handle_encrypted(self, sender_id: str, payload_d: dict[str, Any]) -> None:
        session = self._sessions.get(sender_id)
        if session is None:
            err_ack = HandshakeAckPayload(
                ok=False, error="No active E2EE session; re-handshake."
            )
            await self._send_to_device(sender_id, err_ack.model_dump(mode="json"))
            return

        # Re-check revocation on every request so `praxis device revoke` takes effect immediately!
        if self.store.get_active_device(sender_id) is None:
            await self._send_encrypted(
                session,
                MobileHostPlaintext(op="error", error="Device has been revoked by host."),
            )
            await self._close_session(sender_id)
            return

        # H7 + H4: Separate AEAD decrypt from schema validation; tolerate transient bad frames
        try:
            enc = EncryptedEnvelopePayload.model_validate(payload_d)
            pt_bytes = session.cipher.decrypt_bytes(enc.seq, enc.ct)
            session.bad_aead_count = 0
        except Exception as exc:
            session.bad_aead_count += 1
            logger.warning(
                "Dropping invalid/tampered E2EE frame from %s (%d/5): %s",
                sender_id,
                session.bad_aead_count,
                exc,
            )
            if session.bad_aead_count >= 5:
                await self._close_session(sender_id)
            return

        try:
            msg = MobileClientPlaintext.model_validate_json(pt_bytes.decode("utf-8"))
        except Exception as exc:
            await self._send_encrypted(
                session,
                MobileHostPlaintext(op="error", error=f"Invalid request payload: {exc}"[:300]),
            )
            return

        if msg.op == "cancel_req":
            target_id = (msg.target_req_id or "").strip()
            t = session.in_flight.get(target_id)
            if t is not None and not t.done():
                t.cancel()
            await session.daemon_client.cancel_request(target_id)
            await self._send_encrypted(session, MobileHostPlaintext(req_id=msg.req_id, op="pong"))
            return

        # M1: Reject duplicate active req_id and cap concurrent in-flight requests per session
        if msg.req_id in session.in_flight:
            await self._send_encrypted(
                session,
                MobileHostPlaintext(
                    req_id=msg.req_id,
                    op="error",
                    error=f"Duplicate in-flight req_id: {msg.req_id}",
                ),
            )
            return
        if len(session.in_flight) >= _MAX_IN_FLIGHT_PER_SESSION:
            await self._send_encrypted(
                session,
                MobileHostPlaintext(
                    req_id=msg.req_id,
                    op="error",
                    error="Too many concurrent requests in flight.",
                ),
            )
            return

        # Full-duplex Barge-in Steering: a new chat message immediately preempts an active stream!
        if msg.op == "chat" and session.active_chat_req_id:
            prev_id = session.active_chat_req_id
            prev_t = session.in_flight.get(prev_id)
            if prev_t is not None and not prev_t.done():
                prev_t.cancel()
                await session.daemon_client.cancel_request(prev_id)

        task = asyncio.create_task(self._dispatch_plaintext(session, msg))
        session.in_flight[msg.req_id] = task
        if msg.op == "chat":
            session.active_chat_req_id = msg.req_id

        def _cleanup_in_flight(_t: asyncio.Task[None], rid: str = msg.req_id) -> None:
            session.in_flight.pop(rid, None)
            if session.active_chat_req_id == rid:
                session.active_chat_req_id = None

        task.add_done_callback(_cleanup_in_flight)

    async def _dispatch_plaintext(
        self,
        session: _ActiveMobileSession,
        msg: MobileClientPlaintext,
    ) -> None:
        try:
            if msg.op == "ping":
                await self._send_encrypted(
                    session, MobileHostPlaintext(req_id=msg.req_id, op="pong")
                )
                return

            if msg.op == "status":
                st = await session.daemon_client.status()
                cs = await session.daemon_client.get_state(session.meta.channel_id)
                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(
                        req_id=msg.req_id,
                        op="status",
                        status=st,
                        client_state=cs,
                    ),
                )
                return

            if msg.op == "history":
                h_items, h_digest = await session.daemon_client.get_history(max_messages=40)
                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(
                        req_id=msg.req_id,
                        op="history_sync",
                        history_items=h_items,
                        latest_digest=h_digest,
                        client_state=session.daemon_client.last_client_state,
                    ),
                )
                return

            if msg.op == "upload_chunk":
                await self._handle_upload_chunk(session, msg)
                return

            if msg.op == "control":
                if msg.action is None:
                    raise ConfigError("control op requires action.")
                events = await session.daemon_client.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=session.meta,
                        event=ControlActionEvent(action=msg.action, args=msg.args),
                    ),
                    req_id=msg.req_id,
                )
                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(
                        req_id=msg.req_id,
                        op="outbound_events",
                        events=events,
                        client_state=session.daemon_client.last_client_state,
                    ),
                )
                return

            if msg.op == "decision":
                if not msg.target_kind or not msg.target_id or not msg.choice:
                    raise ConfigError("decision op requires target_kind, target_id, and choice.")
                events = await session.daemon_client.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=session.meta,
                        event=DecisionResponseEvent(
                            target_kind=msg.target_kind,
                            target_id=msg.target_id,
                            choice=msg.choice,
                            note=msg.note,
                        ),
                    ),
                    req_id=msg.req_id,
                )
                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(
                        req_id=msg.req_id,
                        op="outbound_events",
                        events=events,
                        client_state=session.daemon_client.last_client_state,
                    ),
                )
                return

            if msg.op == "worker_relay":
                if not msg.task_id:
                    raise ConfigError("worker_relay op requires task_id.")
                self._validate_remote_attachments(msg.attachments)
                events = await session.daemon_client.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=session.meta,
                        event=WorkerRelayInputEvent(
                            task_id=msg.task_id,
                            action=msg.relay_action,
                            text=msg.text,
                            attachments=list(msg.attachments),
                        ),
                    ),
                    req_id=msg.req_id,
                )
                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(
                        req_id=msg.req_id,
                        op="outbound_events",
                        events=events,
                        client_state=session.daemon_client.last_client_state,
                    ),
                )
                return

            if msg.op == "chat":
                self._validate_remote_attachments(msg.attachments)

                # M1: Focused worker followups run in background without blocking _envelope_lock!
                cur_state = session.daemon_client.last_client_state
                if cur_state.active_target.startswith("worker:"):
                    events = await session.daemon_client.submit_background_relay(
                        ChannelInboundEnvelope(
                            meta=session.meta,
                            event=UserMessageEvent(
                                text=msg.text, attachments=list(msg.attachments)
                            ),
                        )
                    )
                    await self._send_encrypted(
                        session,
                        MobileHostPlaintext(
                            req_id=msg.req_id,
                            op="outbound_events",
                            events=events,
                            client_state=session.daemon_client.last_client_state,
                        ),
                    )
                    return

                loop = asyncio.get_running_loop()
                stream_q: asyncio.Queue[MobileHostPlaintext | None] = asyncio.Queue()

                async def _pump() -> None:
                    # 0ms first-token flush + 30ms micro-batching for rapid SSE deltas
                    sent_first_text = False
                    pending_item: MobileHostPlaintext | None = None
                    while True:
                        item = pending_item if pending_item is not None else await stream_q.get()
                        pending_item = None
                        if item is None:
                            break
                        if item.op == "text_delta" and not sent_first_text:
                            sent_first_text = True
                            with contextlib.suppress(Exception):
                                await self._send_encrypted(session, item)
                            continue
                        if item.op in ("text_delta", "reasoning_delta"):
                            parts = [item.delta]
                            total_len = len(item.delta)
                            deadline = loop.time() + 0.03
                            while total_len < 128:
                                rem = deadline - loop.time()
                                if rem <= 0:
                                    break
                                try:
                                    nxt = await asyncio.wait_for(stream_q.get(), timeout=rem)
                                except TimeoutError:
                                    break
                                if nxt is None:
                                    pending_item = None
                                    # Flush coalesced delta first, then exit cleanly
                                    merged = MobileHostPlaintext(
                                        req_id=item.req_id,
                                        op=item.op,
                                        delta="".join(parts),
                                    )
                                    with contextlib.suppress(Exception):
                                        await self._send_encrypted(session, merged)
                                    return
                                if nxt.op == item.op:
                                    parts.append(nxt.delta)
                                    total_len += len(nxt.delta)
                                else:
                                    pending_item = nxt
                                    break
                            merged = MobileHostPlaintext(
                                req_id=item.req_id,
                                op=item.op,
                                delta="".join(parts),
                            )
                            with contextlib.suppress(Exception):
                                await self._send_encrypted(session, merged)
                            continue
                        with contextlib.suppress(Exception):
                            await self._send_encrypted(session, item)

                pump_task = loop.create_task(_pump())

                def _on_text(delta: str) -> None:
                    if delta:
                        stream_q.put_nowait(
                            MobileHostPlaintext(req_id=msg.req_id, op="text_delta", delta=delta)
                        )

                def _on_reasoning(delta: str) -> None:
                    if delta:
                        stream_q.put_nowait(
                            MobileHostPlaintext(
                                req_id=msg.req_id, op="reasoning_delta", delta=delta
                            )
                        )

                def _on_tool(name: str, args_json: str) -> None:
                    stream_q.put_nowait(
                        MobileHostPlaintext(
                            req_id=msg.req_id,
                            op="tool_call",
                            tool_name=name,
                            tool_args_json=args_json,
                        )
                    )

                cancelled = False
                try:
                    events = await session.daemon_client.handle_envelope(
                        ChannelInboundEnvelope(
                            meta=session.meta,
                            event=UserMessageEvent(
                                text=msg.text, attachments=list(msg.attachments)
                            ),
                        ),
                        on_text_delta=_on_text,
                        on_reasoning_delta=_on_reasoning,
                        on_tool_call=_on_tool,
                        req_id=msg.req_id,
                    )
                except asyncio.CancelledError:
                    cancelled = True
                    raise
                finally:
                    if cancelled:
                        pump_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await pump_task
                    else:
                        stream_q.put_nowait(None)
                        try:
                            await asyncio.wait_for(pump_task, timeout=1.0)
                        except (TimeoutError, asyncio.CancelledError, Exception):
                            pump_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await pump_task

                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(
                        req_id=msg.req_id,
                        op="outbound_events",
                        events=events,
                        client_state=session.daemon_client.last_client_state,
                    ),
                )
                return

            await self._send_encrypted(
                session,
                MobileHostPlaintext(
                    req_id=msg.req_id, op="error", error=f"Unsupported op: {msg.op!r}"
                ),
            )
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self._send_encrypted(
                    session,
                    MobileHostPlaintext(req_id=msg.req_id, op="error", error="Request cancelled."),
                )
            raise
        except (PraxisError, ValueError) as exc:
            await self._send_encrypted(
                session, MobileHostPlaintext(req_id=msg.req_id, op="error", error=str(exc))
            )
        except Exception as exc:
            logger.exception("Mobile gateway dispatch error (%s)", msg.op)
            await self._send_encrypted(
                session,
                MobileHostPlaintext(
                    req_id=msg.req_id,
                    op="error",
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )

    def _evict_stale_uploads(self, session: _ActiveMobileSession) -> None:
        cutoff = time.monotonic() - _UPLOAD_TTL_SEC
        stale = [uid for uid, u in session.uploads.items() if u.created_at < cutoff]
        for uid in stale:
            session.uploads.pop(uid, None)

    async def _handle_upload_chunk(
        self,
        session: _ActiveMobileSession,
        msg: MobileClientPlaintext,
    ) -> None:
        self._evict_stale_uploads(session)
        uid = (msg.upload_id or "").strip() or uuid.uuid4().hex[:12]
        if len(session.uploads) >= 8 and uid not in session.uploads:
            raise ConfigError("Too many concurrent uploads in progress.")
        chunk_bytes = base64.b64decode(msg.chunk_b64, validate=True)
        up = session.uploads.get(uid)
        if up is None:
            safe_name = Path(msg.filename or "upload.bin").name[:160] or "upload.bin"
            up = _PendingUpload(
                filename=safe_name,
                mime_type=(msg.mime_type or "application/octet-stream")[:120],
                total_chunks=msg.total_chunks,
            )
            session.uploads[uid] = up
        if msg.chunk_index >= up.total_chunks:
            raise ConfigError("chunk_index out of range.")
        if msg.chunk_index not in up.chunks:
            up.total_bytes += len(chunk_bytes)
            if up.total_bytes > self.config.mobile.max_upload_bytes:
                session.uploads.pop(uid, None)
                raise ConfigError(
                    f"Upload exceeds limit ({self.config.mobile.max_upload_bytes} bytes)."
                )
            up.chunks[msg.chunk_index] = chunk_bytes

        if len(up.chunks) < up.total_chunks:
            await self._send_encrypted(
                session,
                MobileHostPlaintext(req_id=msg.req_id, op="upload_ack", upload_id=uid),
            )
            return

        # Reassemble and store atomically via BlobStore off the event loop (M3)
        session.uploads.pop(uid, None)
        full_data = b"".join(up.chunks[i] for i in range(up.total_chunks))
        raw_suffix = Path(up.filename).suffix.lower()
        suffix = raw_suffix if _SAFE_SUFFIX_RE.match(raw_suffix) else ".bin"
        now = self._now()

        def _store_sync() -> AttachmentRef:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_fp:
                tmp_fp.write(full_data)
                tmp_path = Path(tmp_fp.name)
            try:
                ref = self.blob_store.store_file(
                    tmp_path,
                    now=now,
                    mime_type=up.mime_type,
                )
                return ref.model_copy(update={"filename": up.filename})
            finally:
                with contextlib.suppress(OSError):
                    tmp_path.unlink()

        ref = await asyncio.to_thread(_store_sync)

        await self._send_encrypted(
            session,
            MobileHostPlaintext(
                req_id=msg.req_id,
                op="upload_ack",
                upload_id=uid,
                attachment=ref,
            ),
        )

    async def _push_pump_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.sleep(0.35)
            except asyncio.CancelledError:
                break
            for dev_id, sess in list(self._sessions.items()):
                self._evict_stale_uploads(sess)
                # H3: Immediately cut off revoked devices even for passive outbound push_events!
                if self.store.get_active_device(dev_id) is None:
                    with contextlib.suppress(Exception):
                        await self._send_encrypted(
                            sess,
                            MobileHostPlaintext(
                                op="error", error="Device has been revoked by host."
                            ),
                        )
                    await self._close_session(dev_id)
                    continue
                if not sess.daemon_client.connected:
                    await self._close_session(dev_id)
                    continue
                pushed = sess.daemon_client.drain_pushed_events()
                if pushed:
                    with contextlib.suppress(Exception):
                        await self._send_encrypted(
                            sess,
                            MobileHostPlaintext(
                                op="push_events",
                                events=pushed,
                                client_state=sess.daemon_client.last_client_state,
                            ),
                        )

    def _validate_remote_attachments(self, attachments: list[AttachmentRef]) -> None:
        """Ensure remote mobile attachments only reference existing blobs inside BlobStore."""
        for att in attachments:
            if att.kind == "url":
                continue
            rel = (att.local_path or "").strip()
            if not rel or Path(rel).is_absolute():
                raise ConfigError("Invalid remote attachment path.")
            try:
                resolved, _ = safe_resolve_under(self.blob_store.blobs_dir, rel)
            except Exception as exc:
                raise ConfigError("Attachment escapes BlobStore root.") from exc
            if not resolved.is_file():
                raise ConfigError(f"Referenced attachment blob not found: {rel!r}")

    async def run_forever(self) -> None:
        """Maintain persistent outbound WSS link to stateless Rust Relay with backoff."""
        backoff = 1.0
        push_task = asyncio.create_task(self._push_pump_loop())
        try:
            while not self._stop_event.is_set():
                try:
                    # Connect directly to self-hosted Relay (proxy=None prevents crashes when
                    # Windows toggles a local SOCKS5 system proxy without python-socks).
                    async with websockets.connect(
                        self.relay_url,
                        max_size=MAX_RELAY_WS_MESSAGE_BYTES,
                        ping_interval=25,
                        ping_timeout=15,
                        proxy=None,
                    ) as ws:
                        self._ws = ws
                        backoff = 1.0
                        reg_msg: dict[str, Any] = {
                            "type": "register",
                            "role": "host",
                            "host_id": self.host_identity.host_id,
                        }
                        if self.relay_host_token:
                            reg_msg["host_token"] = self.relay_host_token
                        await self._send_relay_json(reg_msg)
                        logger.info(
                            "Connected to E2EE relay %s as %s",
                            self.relay_url,
                            self.host_identity.host_id,
                        )
                        async for raw in ws:
                            if self._stop_event.is_set():
                                break
                            if isinstance(raw, str):
                                await self.handle_relay_message(raw)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    logger.warning("Relay connection error (%s); retrying in %.1fs", exc, backoff)
                finally:
                    self._ws = None
                    for dev_id in list(self._sessions.keys()):
                        await self._close_session(dev_id)

                if not self._stop_event.is_set():
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                    except TimeoutError:
                        backoff = min(backoff * 2.0, 30.0)
        finally:
            push_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await push_task
            for bg in list(self._bg_tasks):
                bg.cancel()
            if self._bg_tasks:
                await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)
            self._bg_tasks.clear()
            for dev_id in list(self._sessions.keys()):
                await self._close_session(dev_id)
