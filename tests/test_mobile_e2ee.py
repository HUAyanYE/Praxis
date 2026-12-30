"""End-to-end tests for Praxis E2EE Mobile Gateway, Crypto, Device Store, and Relay protocol."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import sys
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
import websockets
from typer.testing import CliRunner

from praxis.channels.router import ChannelRouter
from praxis.chat import ChatEngine
from praxis.cli import app
from praxis.config import (
    PraxisConfig,
    blobs_dir_for,
    config_path_for,
    mobile_dir_for,
    render_default_config_toml,
)
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.mobile import (
    E2EECryptoError,
    E2EESessionCipher,
    MobileDeviceStore,
    MobileE2EEGateway,
    b64u_decode,
    b64u_encode,
    compute_pair_proof,
    compute_relay_client_token,
    derive_session_keys,
    generate_nonce_16,
    generate_p256_keypair,
    handshake_c2h_transcript,
    handshake_h2c_transcript,
    pair_ack_transcript,
    pair_req_transcript,
    sign_p1363,
    verify_p1363,
)
from praxis.runtime import PraxisDaemon, load_runtime_descriptor
from praxis.schemas.mobile import MobileClientPlaintext, MobileHostPlaintext
from praxis.storage.blobs import BlobStore
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader


class _FakeMobileLLM:
    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        temperature: float = 0.0,
    ) -> LLMResult[Any]:
        _ = (system_prompt, user_prompt, temperature)
        return LLMResult(
            parsed=response_model.model_validate({}),
            raw_text="{}",
            usage=LLMUsage(prompt_tokens=1, completion_tokens=1, latency_ms=1),
        )

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        _ = (messages, tools, temperature)
        if on_reasoning_delta is not None:
            on_reasoning_delta("e2ee thought")
        if on_text_delta is not None:
            on_text_delta("Encrypted ")
            on_text_delta("reply!")
        return ChatTurnResult(
            content="Encrypted reply!",
            usage=LLMUsage(prompt_tokens=8, completion_tokens=4, latency_ms=3),
        )


def test_p256_e2ee_crypto_sign_ecdh_and_anti_replay() -> None:
    _h_priv, h_pub = generate_p256_keypair()
    c_priv, c_pub = generate_p256_keypair()

    # ECDSA P1363 64-byte sign & verify
    msg = b"praxis-e2ee-test-payload"
    sig = sign_p1363(c_priv, msg)
    assert len(sig) == 64
    verify_p1363(c_pub, sig, msg)
    with pytest.raises(E2EECryptoError):
        verify_p1363(h_pub, sig, msg)

    # Ephemeral ECDH + HKDF-SHA256 session keys match on both ends
    h_eph_priv, h_eph_pub = generate_p256_keypair()
    c_eph_priv, c_eph_pub = generate_p256_keypair()
    c_nonce = generate_nonce_16()
    h_nonce = generate_nonce_16()

    k_c2h_client, k_h2c_client = derive_session_keys(
        my_eph_priv=c_eph_priv,
        peer_eph_pub_raw=h_eph_pub,
        c_nonce=c_nonce,
        h_nonce=h_nonce,
    )
    k_c2h_host, k_h2c_host = derive_session_keys(
        my_eph_priv=h_eph_priv,
        peer_eph_pub_raw=c_eph_pub,
        c_nonce=c_nonce,
        h_nonce=h_nonce,
    )
    assert k_c2h_client == k_c2h_host
    assert k_h2c_client == k_h2c_host
    assert k_c2h_client != k_h2c_client

    client_sess = E2EESessionCipher(
        host_id="host_1", device_id="dev_1", role="client", k_c2h=k_c2h_client, k_h2c=k_h2c_client
    )
    host_sess = E2EESessionCipher(
        host_id="host_1", device_id="dev_1", role="host", k_c2h=k_c2h_host, k_h2c=k_h2c_host
    )

    seq, ct = client_sess.encrypt_bytes(b'{"hello":"secret"}')
    assert seq == 1
    assert host_sess.decrypt_bytes(seq, ct) == b'{"hello":"secret"}'

    # Replay MUST fail
    with pytest.raises(E2EECryptoError, match="Replay"):
        host_sess.decrypt_bytes(seq, ct)

    # Tampered ciphertext MUST fail AEAD tag check
    seq2, ct2 = client_sess.encrypt_bytes(b"hello2")
    raw_ct2 = bytearray(b64u_decode(ct2))
    raw_ct2[0] ^= 0xFF
    with pytest.raises(E2EECryptoError, match="tag"):
        host_sess.decrypt_bytes(seq2, b64u_encode(bytes(raw_ct2)))


def test_mobile_device_store_pairing_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    for d in (home, wiki_dir, log_dir):
        d.mkdir()
    config_path_for(home).write_text(
        render_default_config_toml(wiki_dir, log_dir), encoding="utf-8"
    )
    monkeypatch.setenv("PRAXIS_HOME", str(home))

    runner = CliRunner()
    r_pair = runner.invoke(
        app,
        ["device", "pair", "--relay", "wss://praxis.example.com/ws", "--name", "pixel9"],
    )
    assert r_pair.exit_code == 0, r_pair.output
    assert "https://praxis.example.com/#pair=" in r_pair.output

    store = MobileDeviceStore(mobile_dir_for(home))
    now = datetime.now().astimezone()
    offer = store.create_pairing_offer(
        relay_url="wss://praxis.example.com/ws",
        now=now,
        device_name_hint="pixel9",
    )
    _, dev_pub = generate_p256_keypair()
    _, attacker_pub = generate_p256_keypair()
    proof = compute_pair_proof(offer.pair_token, offer.host_id, "dev_pixel9_01", dev_pub)

    # C1: Untrusted relay substituting its own pubkey with intercepted pair_proof MUST fail!
    with pytest.raises(Exception, match="Invalid pairing proof"):
        store.consume_pairing_and_register(
            host_id=offer.host_id,
            pair_proof=proof,
            device_id="dev_pixel9_01",
            device_name="evil",
            device_pub_b64=b64u_encode(attacker_pub),
            now=now,
        )

    dev = store.consume_pairing_and_register(
        host_id=offer.host_id,
        pair_proof=proof,
        device_id="dev_pixel9_01",
        device_name="pixel9",
        device_pub_b64=b64u_encode(dev_pub),
        now=now,
    )
    assert dev.channel_id == "mobile_pixel9"
    assert store.get_active_device("dev_pixel9_01") is not None

    # One-time token reuse MUST fail
    with pytest.raises(Exception, match="already used"):
        store.consume_pairing_and_register(
            host_id=offer.host_id,
            pair_proof=proof,
            device_id="dev_other_02",
            device_name="other",
            device_pub_b64=b64u_encode(dev_pub),
            now=now,
        )

    r_list = runner.invoke(app, ["device", "list"], env={"COLUMNS": "140"})
    assert r_list.exit_code == 0, r_list.output
    assert "dev_pixel9_01" in r_list.output

    r_rev = runner.invoke(app, ["device", "revoke", "dev_pixel9"])
    assert r_rev.exit_code == 0, r_rev.output
    assert store.get_active_device("dev_pixel9_01") is None


@pytest.mark.asyncio
async def test_mobile_e2ee_gateway_full_flow_over_live_ws_relay(tmp_path: Path) -> None:
    """Full E2E: Python E2EE Gateway + in-memory WS Relay + simulated Android WebCrypto client."""
    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    for d in (home, wiki_dir, log_dir):
        d.mkdir()

    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    fake_llm = _FakeMobileLLM()
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=IndexDB(log_dir),
        wiki_reader=WikiReader(wiki_dir),
        state_store=state_store,
        llm_client=fake_llm,
        projector=Projector(cfg, log_store, state_store, fake_llm),
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(blobs_dir_for(home)), home=home)
    unique = uuid.uuid4().hex[:10]
    ipc_addr = (
        rf"\\.\pipe\praxis-m7-{unique}"
        if sys.platform == "win32"
        else str(tmp_path / f"m7-{unique}.sock")
    )
    daemon = PraxisDaemon(
        home=home,
        config=cfg,
        router=crouter,
        scheduler_enabled=False,
        ipc_address=ipc_addr,
    )

    # Minimal zero-knowledge WS relay simulating praxis-relay (verifies NO plaintext ever crosses!)
    seen_relay_wires: list[str] = []
    host_ws_ref: dict[str, Any] = {}
    client_ws_ref: dict[str, Any] = {}

    async def _relay_handler(ws: Any) -> None:
        reg = json.loads(await ws.recv())
        role = reg["role"]
        if role == "host":
            assert reg.get("host_token") == "secret-relay-token"
            host_ws_ref["ws"] = ws
            await ws.send(json.dumps({"type": "registered", "role": "host"}))
            async for raw in ws:
                seen_relay_wires.append(str(raw))
                data = json.loads(raw)
                if data.get("type") == "relay":
                    cws = client_ws_ref.get(data["to"])
                    if cws is not None:
                        await cws.send(
                            json.dumps(
                                {"type": "relay", "from": "host", "payload": data["payload"]}
                            )
                        )
        else:
            did = reg["device_id"]
            client_ws_ref[did] = ws
            await ws.send(
                json.dumps(
                    {"type": "registered", "role": "client", "host_online": "ws" in host_ws_ref}
                )
            )
            async for raw in ws:
                seen_relay_wires.append(str(raw))
                data = json.loads(raw)
                if data.get("type") == "relay" and data.get("to") == "host":
                    hws = host_ws_ref.get("ws")
                    if hws is not None:
                        await hws.send(
                            json.dumps(
                                {"type": "relay", "from": did, "payload": data["payload"]}
                            )
                        )

    serve_task = asyncio.create_task(daemon.serve())
    gw: MobileE2EEGateway | None = None
    gw_task: asyncio.Task[None] | None = None
    try:
        for _ in range(40):
            if load_runtime_descriptor(home) is not None:
                break
            await asyncio.sleep(0.05)

        async with websockets.serve(_relay_handler, "127.0.0.1", 0) as ws_srv:
            port = ws_srv.sockets[0].getsockname()[1]
            relay_url = f"ws://127.0.0.1:{port}/ws"

            gw = MobileE2EEGateway(
                home=home,
                config=cfg,
                relay_url=relay_url,
                relay_host_token="secret-relay-token",
            )
            offer = gw.store.create_pairing_offer(
                relay_url=relay_url, now=datetime.now(tz), device_name_hint="android"
            )
            gw_task = asyncio.create_task(gw.run_forever())
            for _ in range(40):
                if "ws" in host_ws_ref:
                    break
                await asyncio.sleep(0.05)

            # Simulated Android client connects, pairs, handshakes, uploads attachment, chats!
            dev_priv, dev_pub = generate_p256_keypair()
            dev_id = "dev_android_e2e"
            async with websockets.connect(relay_url) as cws:
                await cws.send(
                    json.dumps(
                        {
                            "type": "register",
                            "role": "client",
                            "host_id": offer.host_id,
                            "device_id": dev_id,
                        }
                    )
                )
                reg_ack = json.loads(await cws.recv())
                assert reg_ack["host_online"] is True

                # 1. Pair using HMAC proof (C1: pair_token NEVER crosses the relay!)
                pair_proof = compute_pair_proof(offer.pair_token, offer.host_id, dev_id, dev_pub)
                p_sig = sign_p1363(
                    dev_priv,
                    pair_req_transcript(offer.host_id, dev_id, dev_pub, pair_proof),
                )
                await cws.send(
                    json.dumps(
                        {
                            "type": "relay",
                            "to": "host",
                            "payload": {
                                "kind": "pair_req",
                                "device_id": dev_id,
                                "device_name": "android",
                                "device_pub_b64": b64u_encode(dev_pub),
                                "pair_proof_b64": b64u_encode(pair_proof),
                                "sig_b64": b64u_encode(p_sig),
                            },
                        }
                    )
                )
                p_resp = json.loads(await cws.recv())["payload"]
                assert p_resp["ok"] is True
                assert p_resp["relay_client_token"] == compute_relay_client_token(
                    "secret-relay-token", offer.host_id, dev_id
                )
                verify_p1363(
                    b64u_decode(offer.host_pub_b64),
                    b64u_decode(p_resp["sig_b64"]),
                    pair_ack_transcript(
                        offer.host_id, dev_id, p_resp["channel_id"], dev_pub, pair_proof
                    ),
                )

                # 2. Ephemeral E2EE Handshake with fresh ts_ms (H4)
                c_eph_priv, c_eph_pub = generate_p256_keypair()
                c_nonce = generate_nonce_16()
                ts_ms = int(time.time() * 1000)
                h_sig = sign_p1363(
                    dev_priv,
                    handshake_c2h_transcript(offer.host_id, dev_id, c_eph_pub, c_nonce, ts_ms),
                )
                hello_wire = json.dumps(
                    {
                        "type": "relay",
                        "to": "host",
                        "payload": {
                            "kind": "hello",
                            "device_id": dev_id,
                            "c_eph_pub_b64": b64u_encode(c_eph_pub),
                            "c_nonce_b64": b64u_encode(c_nonce),
                            "ts_ms": ts_ms,
                            "sig_b64": b64u_encode(h_sig),
                        },
                    }
                )
                await cws.send(hello_wire)
                h_ack = json.loads(await cws.recv())["payload"]
                assert h_ack["ok"] is True
                h_eph_pub = b64u_decode(h_ack["h_eph_pub_b64"])
                h_nonce = b64u_decode(h_ack["h_nonce_b64"])
                verify_p1363(
                    b64u_decode(offer.host_pub_b64),
                    b64u_decode(h_ack["sig_b64"]),
                    handshake_h2c_transcript(
                        offer.host_id, dev_id, c_eph_pub, h_eph_pub, c_nonce, h_nonce, ts_ms
                    ),
                )
                k_c2h, k_h2c = derive_session_keys(
                    my_eph_priv=c_eph_priv,
                    peer_eph_pub_raw=h_eph_pub,
                    c_nonce=c_nonce,
                    h_nonce=h_nonce,
                )
                cipher = E2EESessionCipher(
                    host_id=offer.host_id,
                    device_id=dev_id,
                    role="client",
                    k_c2h=k_c2h,
                    k_h2c=k_h2c,
                )

                async def _recv_plain() -> MobileHostPlaintext:
                    outer = json.loads(await cws.recv())
                    enc = outer["payload"]
                    pt = cipher.decrypt_bytes(enc["seq"], enc["ct"])
                    return MobileHostPlaintext.model_validate_json(pt.decode("utf-8"))

                async def _send_plain(msg: MobileClientPlaintext) -> None:
                    seq, ct = cipher.encrypt_bytes(msg.model_dump_json().encode("utf-8"))
                    await cws.send(
                        json.dumps(
                            {
                                "type": "relay",
                                "to": "host",
                                "payload": {"kind": "enc", "seq": seq, "ct": ct},
                            }
                        )
                    )

                # Receive initial encrypted status push
                init_status = await _recv_plain()
                assert init_status.op == "status"

                # 3. Upload a file chunk over E2EE -> stored in BlobStore
                await _send_plain(
                    MobileClientPlaintext(
                        req_id="up1",
                        op="upload_chunk",
                        upload_id="u_01",
                        filename="note.txt",
                        mime_type="text/plain",
                        chunk_index=0,
                        total_chunks=1,
                        chunk_b64=base64.b64encode(b"super-private-mobile-note").decode("ascii"),
                    )
                )
                up_ack = await _recv_plain()
                assert up_ack.op == "upload_ack"
                assert up_ack.attachment is not None
                assert up_ack.attachment.filename == "note.txt"

                # 4. Send E2EE chat turn with secret phrase and verify streaming deltas!
                await _send_plain(
                    MobileClientPlaintext(
                        req_id="chat1",
                        op="chat",
                        text="TOP_SECRET_MOBILE_PROMPT_9911",
                        attachments=[up_ack.attachment],
                    )
                )
                deltas: list[str] = []
                got_final = False
                while not got_final:
                    m = await asyncio.wait_for(_recv_plain(), timeout=10.0)
                    assert m.op != "error", f"Unexpected mobile error: {m.error}"
                    if m.op == "text_delta":
                        deltas.append(m.delta)
                    elif m.op == "outbound_events":
                        got_final = True
                assert "".join(deltas) == "Encrypted reply!"

                # 4b. Request encrypted history_sync and confirm live turns are restored!
                await _send_plain(MobileClientPlaintext(req_id="hist1", op="history"))
                h_msg = await asyncio.wait_for(_recv_plain(), timeout=5.0)
                assert h_msg.op == "history_sync"
                assert any(
                    item.role == "user" and "TOP_SECRET_MOBILE_PROMPT_9911" in item.content
                    for item in h_msg.history_items
                )
                assert any(
                    item.role == "assistant" and item.content == "Encrypted reply!"
                    for item in h_msg.history_items
                )

                # 5. H4 regression: Replaying captured hello is rejected & leaves session alive!
                await cws.send(hello_wire)
                replay_ack = json.loads(await asyncio.wait_for(cws.recv(), timeout=5.0))["payload"]
                assert replay_ack["kind"] == "hello_ack"
                assert replay_ack["ok"] is False

                # 6. H7 regression: Invalid plaintext schema returns error WITHOUT killing session!
                bad_seq, bad_ct = cipher.encrypt_bytes(b'{"req_id":"bad","op":"nonexistent_op"}')
                await cws.send(
                    json.dumps(
                        {
                            "type": "relay",
                            "to": "host",
                            "payload": {"kind": "enc", "seq": bad_seq, "ct": bad_ct},
                        }
                    )
                )
                err_msg = await asyncio.wait_for(_recv_plain(), timeout=5.0)
                assert err_msg.op == "error"

                # Session stays alive -> extensionless PNG upload preserves mime!
                await _send_plain(
                    MobileClientPlaintext(
                        req_id="up_img",
                        op="upload_chunk",
                        upload_id="u_img",
                        filename="camera_shot",
                        mime_type="image/png",
                        chunk_index=0,
                        total_chunks=1,
                        chunk_b64=base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii"),
                    )
                )
                img_ack = await asyncio.wait_for(_recv_plain(), timeout=5.0)
                assert img_ack.op == "upload_ack"
                assert img_ack.attachment is not None
                assert img_ack.attachment.kind == "image"
                assert img_ack.attachment.mime_type == "image/png"

                # Zero-knowledge invariant: Relay NEVER saw plaintext OR raw pair_token!
                wire_blob = "\n".join(seen_relay_wires)
                assert offer.pair_token not in wire_blob
                assert "TOP_SECRET_MOBILE_PROMPT_9911" not in wire_blob
                assert "Encrypted reply!" not in wire_blob
                assert "super-private-mobile-note" not in wire_blob

                # 7. H3 regression: Revoking device cuts off session immediately on next pump tick!
                gw.store.revoke_device(dev_id)
                rev_msg = await asyncio.wait_for(_recv_plain(), timeout=5.0)
                assert rev_msg.op == "error"
                assert "revoked" in (rev_msg.error or "").lower()
    finally:
        if gw is not None:
            gw.request_stop()
        if gw_task is not None:
            gw_task.cancel()
            await asyncio.gather(gw_task, return_exceptions=True)
        daemon.request_shutdown(force=True)
        await asyncio.wait_for(serve_task, timeout=5.0)


@pytest.mark.asyncio
async def test_remote_e2ee_owned_blocks_high_risk_host_cmd_by_default(tmp_path: Path) -> None:
    """C2 regression: remote_e2ee_owned blocks host_cmd approval when opt-in is False."""
    from praxis.gatekeeper.approvals import ApprovalQueue
    from praxis.schemas.approval import HostCmdActionPayload
    from praxis.schemas.channel import (
        ChannelInboundEnvelope,
        ChannelMeta,
        DecisionResponseEvent,
        DigestNoticeEvent,
    )

    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    for d in (home, wiki_dir, log_dir):
        d.mkdir()

    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    now = datetime.now(tz)
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    q = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )
    ticket = q.enqueue(
        action_payload=HostCmdActionPayload(
            script_name="test_echo",
            resolved_argv=["echo", "hi"],
            cwd=str(tmp_path),
        ),
        preview="Run host command",
        reason="test host cmd",
        tainted=False,
        now=now,
    )

    fake_llm = _FakeMobileLLM()
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=WikiReader(wiki_dir),
        state_store=state_store,
        llm_client=fake_llm,
        projector=Projector(cfg, log_store, state_store, fake_llm),
        approval_queue=q,
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(blobs_dir_for(home)), home=home)
    meta = ChannelMeta(
        channel_id="mobile_pixel9",
        security_tier="remote_e2ee_owned",
        owner_verified=True,
        supports_streaming=True,
        supports_local_tty=False,
        remote_allow_host_cmd=False,
    )
    events = await crouter.handle_envelope(
        ChannelInboundEnvelope(
            meta=meta,
            event=DecisionResponseEvent(
                target_kind="approval",
                target_id=ticket.approval_id,
                choice="approve",
            ),
        )
    )
    assert any(
        isinstance(ev, DigestNoticeEvent) and "Blocked" in ev.title for ev in events
    ), events
    assert q.get(ticket.approval_id).status == "pending"


@pytest.mark.asyncio
async def test_daemon_idle_auto_flush_and_history_sync_digest(tmp_path: Path) -> None:
    """Idle/cross-day auto-flush settles epoch_digest silently & exposes it via history_sync."""
    from datetime import timedelta

    from praxis.runtime import DaemonClient

    class _DigestLLM(_FakeMobileLLM):
        async def complete_json(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            response_model: type[Any],
            temperature: float = 0.0,
        ) -> LLMResult[Any]:
            _ = (system_prompt, user_prompt, temperature)
            fields = getattr(response_model, "model_fields", {})
            if "summary" in fields:
                payload: dict[str, Any] = {
                    "summary": "讨论了移动端自动归档与历史同步。",
                    "decisions": ["启用空闲30分钟自动归档"],
                }
            else:
                payload = {}
            return LLMResult(
                parsed=response_model.model_validate(payload),
                raw_text=json.dumps(payload, ensure_ascii=False),
                usage=LLMUsage(prompt_tokens=4, completion_tokens=4, latency_ms=2),
            )

    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    for d in (home, wiki_dir, log_dir):
        d.mkdir()

    cfg = PraxisConfig.model_validate(
        {
            "paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)},
            "runtime": {"idle_flush_minutes": 30},
        }
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    llm = _DigestLLM()
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=IndexDB(log_dir),
        wiki_reader=WikiReader(wiki_dir),
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(blobs_dir_for(home)), home=home)
    unique = uuid.uuid4().hex[:10]
    ipc_addr = (
        rf"\\.\pipe\praxis-idle-{unique}"
        if sys.platform == "win32"
        else str(tmp_path / f"idle-{unique}.sock")
    )
    daemon = PraxisDaemon(
        home=home,
        config=cfg,
        router=crouter,
        scheduler_enabled=False,
        ipc_address=ipc_addr,
    )
    serve_task = asyncio.create_task(daemon.serve())
    try:
        for _ in range(40):
            if load_runtime_descriptor(home) is not None:
                break
            await asyncio.sleep(0.05)

        # Simulate a mobile conversation turn
        await engine.send_user_message("记住这个手机端想法：自动沉淀不加按钮")
        assert engine.user_turns_in_epoch == 1
        assert engine.last_turn_at is not None

        # Not idle yet -> must NOT flush prematurely
        assert await daemon.maybe_auto_flush_idle() is False
        assert engine.user_turns_in_epoch == 1

        # Simulate 31 minutes of idle -> auto-flush settles digest & preserves overlap!
        engine.last_turn_at = engine.now() - timedelta(minutes=31)
        assert await daemon.maybe_auto_flush_idle() is True
        assert engine.user_turns_in_epoch == 0
        assert engine.last_turn_at is None

        # Attached client fetches history -> sees BOTH archived digest banner AND overlap turns!
        client = await DaemonClient.connect(home, role="local")
        try:
            items, digest = await client.get_history(max_messages=20)
            assert digest is not None
            assert "移动端自动归档" in digest.summary
            assert any("自动沉淀不加按钮" in it.content for it in items)
        finally:
            await client.close()
    finally:
        daemon.request_shutdown(force=True)
        await asyncio.wait_for(serve_task, timeout=5.0)


@pytest.mark.asyncio
async def test_chat_engine_parallel_tools_and_barge_in_cancellation(tmp_path: Path) -> None:
    """ChatEngine runs multi-tool turns concurrently and preserves partial reply on barge-in."""
    from praxis.llm.client import ToolCall

    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    wiki_dir.mkdir()
    log_dir.mkdir()
    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    state_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill-queue.json")

    class _ParallelAndBargeInLLM(_FakeMobileLLM):
        def __init__(self) -> None:
            self.turn_no = 0
            self.gate = asyncio.Event()
            self.started_turn2 = asyncio.Event()

        async def chat_turn(
            self,
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float = 0.3,
            on_text_delta: Any = None,
            on_reasoning_delta: Any = None,
        ) -> ChatTurnResult:
            _ = (tools, temperature, on_reasoning_delta)
            self.turn_no += 1
            if self.turn_no == 1:
                return ChatTurnResult(
                    content="",
                    tool_calls=[
                        ToolCall(id="tc_a", name="read_wiki", arguments_json='{"path":"a.md"}'),
                        ToolCall(id="tc_b", name="read_wiki", arguments_json='{"path":"b.md"}'),
                    ],
                    usage=LLMUsage(prompt_tokens=10, completion_tokens=5, latency_ms=2),
                )
            if self.turn_no == 2:
                return ChatTurnResult(
                    content="parallel_done",
                    tool_calls=[],
                    usage=LLMUsage(prompt_tokens=12, completion_tokens=6, latency_ms=2),
                )
            if self.turn_no == 3:
                if on_text_delta is not None:
                    on_text_delta("前半句回复")
                self.started_turn2.set()
                await self.gate.wait()
                return ChatTurnResult(content="never", tool_calls=[], usage=LLMUsage())
            # Turn 4: verify interrupted assistant message is preserved in history
            assert any("[已由用户打断]" in str(m.get("content", "")) for m in messages)
            return ChatTurnResult(
                content="steered_ok",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=15, completion_tokens=4, latency_ms=2),
            )

    llm = _ParallelAndBargeInLLM()
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=IndexDB(log_dir),
        wiki_reader=WikiReader(wiki_dir),
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
    )

    # 1. Verify two tool calls execute concurrently using a 2-party barrier
    arrived = 0
    both_entered = asyncio.Event()

    async def _fake_exec_tool(name: str, args_json: str) -> str:
        nonlocal arrived
        arrived += 1
        if arrived >= 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        return f"ok:{name}:{args_json}"

    engine._execute_tool = _fake_exec_tool  # type: ignore[method-assign]
    r_par = await engine.send_user_message("同时查两个文档")
    assert r_par == "parallel_done"
    assert arrived == 2

    # 2. Verify mid-stream CancelledError preserves partial text + [已由用户打断]
    seen_deltas: list[str] = []
    t_cancel = asyncio.create_task(
        engine.send_user_message("讲个长故事", on_text_delta=seen_deltas.append)
    )
    await asyncio.wait_for(llm.started_turn2.wait(), timeout=2.0)
    t_cancel.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_cancel

    assert seen_deltas == ["前半句回复"]
    assert engine.messages[-1]["role"] == "assistant"
    assert "前半句回复" in str(engine.messages[-1]["content"])
    assert "[已由用户打断]" in str(engine.messages[-1]["content"])

    # Follow-up steering turn sees clean alternating history including interrupted turn
    r_steer = await engine.send_user_message("算了换个话题")
    assert r_steer == "steered_ok"


@pytest.mark.asyncio
async def test_mobile_gateway_barge_in_steering_and_micro_batching(tmp_path: Path) -> None:
    """New mobile chat op preempts active stream immediately and micro-batches rapid deltas."""
    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    for d in (home, wiki_dir, log_dir):
        d.mkdir()

    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")

    first_started = asyncio.Event()

    class _BargeInMobileLLM(_FakeMobileLLM):
        async def chat_turn(
            self,
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float = 0.3,
            on_text_delta: Any = None,
            on_reasoning_delta: Any = None,
        ) -> ChatTurnResult:
            _ = (tools, temperature, on_reasoning_delta)
            last_user = str(messages[-1].get("content", ""))
            if "slow_first" in last_user:
                if on_text_delta is not None:
                    on_text_delta("慢速开头...")
                first_started.set()
                await asyncio.sleep(30.0)
                return ChatTurnResult(content="慢速开头...", tool_calls=[], usage=LLMUsage())
            # Emit many rapid 1-char deltas to exercise 0ms first-token + 30ms micro-batching
            reply = "转向成功：全双工流式响应完整到达！"
            if on_text_delta is not None:
                for ch in reply:
                    on_text_delta(ch)
            return ChatTurnResult(
                content=reply,
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=10, completion_tokens=10, latency_ms=2),
            )

    llm = _BargeInMobileLLM()
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=IndexDB(log_dir),
        wiki_reader=WikiReader(wiki_dir),
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(blobs_dir_for(home)), home=home)
    unique = uuid.uuid4().hex[:10]
    ipc_addr = (
        rf"\\.\pipe\praxis-barge-{unique}"
        if sys.platform == "win32"
        else str(tmp_path / f"barge-{unique}.sock")
    )
    daemon = PraxisDaemon(
        home=home,
        config=cfg,
        router=crouter,
        scheduler_enabled=False,
        ipc_address=ipc_addr,
    )

    host_ws_ref: dict[str, Any] = {}
    client_ws_ref: dict[str, Any] = {}

    async def _relay_handler(ws: Any) -> None:
        reg = json.loads(await ws.recv())
        if reg["role"] == "host":
            host_ws_ref["ws"] = ws
            await ws.send(json.dumps({"type": "registered", "role": "host"}))
            async for raw in ws:
                data = json.loads(raw)
                if data.get("type") == "relay":
                    cws = client_ws_ref.get(data["to"])
                    if cws is not None:
                        await cws.send(
                            json.dumps(
                                {"type": "relay", "from": "host", "payload": data["payload"]}
                            )
                        )
        else:
            did = reg["device_id"]
            client_ws_ref[did] = ws
            await ws.send(
                json.dumps(
                    {"type": "registered", "role": "client", "host_online": "ws" in host_ws_ref}
                )
            )
            async for raw in ws:
                data = json.loads(raw)
                if data.get("type") == "relay" and data.get("to") == "host":
                    hws = host_ws_ref.get("ws")
                    if hws is not None:
                        await hws.send(
                            json.dumps(
                                {"type": "relay", "from": did, "payload": data["payload"]}
                            )
                        )

    serve_task = asyncio.create_task(daemon.serve())
    gw: MobileE2EEGateway | None = None
    gw_task: asyncio.Task[None] | None = None
    try:
        for _ in range(40):
            if load_runtime_descriptor(home) is not None:
                break
            await asyncio.sleep(0.05)

        async with websockets.serve(_relay_handler, "127.0.0.1", 0) as ws_srv:
            port = ws_srv.sockets[0].getsockname()[1]
            relay_url = f"ws://127.0.0.1:{port}/ws"
            gw = MobileE2EEGateway(
                home=home,
                config=cfg,
                relay_url=relay_url,
                relay_host_token="tok",
            )
            offer = gw.store.create_pairing_offer(
                relay_url=relay_url, now=datetime.now(tz), device_name_hint="barge"
            )
            gw_task = asyncio.create_task(gw.run_forever())
            for _ in range(40):
                if "ws" in host_ws_ref:
                    break
                await asyncio.sleep(0.05)

            dev_priv, dev_pub = generate_p256_keypair()
            dev_id = "dev_barge_test"
            async with websockets.connect(relay_url) as cws:
                await cws.send(
                    json.dumps(
                        {
                            "type": "register",
                            "role": "client",
                            "host_id": offer.host_id,
                            "device_id": dev_id,
                        }
                    )
                )
                assert json.loads(await cws.recv())["host_online"] is True

                # Pair
                proof = compute_pair_proof(offer.pair_token, offer.host_id, dev_id, dev_pub)
                p_sig = sign_p1363(
                    dev_priv, pair_req_transcript(offer.host_id, dev_id, dev_pub, proof)
                )
                await cws.send(
                    json.dumps(
                        {
                            "type": "relay",
                            "to": "host",
                            "payload": {
                                "kind": "pair_req",
                                "pair_proof_b64": b64u_encode(proof),
                                "device_id": dev_id,
                                "device_name": "barge",
                                "device_pub_b64": b64u_encode(dev_pub),
                                "sig_b64": b64u_encode(p_sig),
                            },
                        }
                    )
                )
                assert json.loads(await cws.recv())["payload"]["ok"] is True

                # Handshake
                c_eph_priv, c_eph_pub = generate_p256_keypair()
                c_nonce = generate_nonce_16()
                ts_ms = int(time.time() * 1000)
                h_sig = sign_p1363(
                    dev_priv,
                    handshake_c2h_transcript(offer.host_id, dev_id, c_eph_pub, c_nonce, ts_ms),
                )
                await cws.send(
                    json.dumps(
                        {
                            "type": "relay",
                            "to": "host",
                            "payload": {
                                "kind": "hello",
                                "device_id": dev_id,
                                "c_eph_pub_b64": b64u_encode(c_eph_pub),
                                "c_nonce_b64": b64u_encode(c_nonce),
                                "ts_ms": ts_ms,
                                "sig_b64": b64u_encode(h_sig),
                            },
                        }
                    )
                )
                hack = json.loads(await cws.recv())["payload"]
                assert hack["ok"] is True
                k_c2h, k_h2c = derive_session_keys(
                    my_eph_priv=c_eph_priv,
                    peer_eph_pub_raw=b64u_decode(hack["h_eph_pub_b64"]),
                    c_nonce=c_nonce,
                    h_nonce=b64u_decode(hack["h_nonce_b64"]),
                )
                cipher = E2EESessionCipher(
                    host_id=offer.host_id,
                    device_id=dev_id,
                    role="client",
                    k_c2h=k_c2h,
                    k_h2c=k_h2c,
                )

                async def _send_enc(obj: dict[str, Any]) -> None:
                    seq, ct = cipher.encrypt_bytes(json.dumps(obj).encode("utf-8"))
                    await cws.send(
                        json.dumps(
                            {
                                "type": "relay",
                                "to": "host",
                                "payload": {"kind": "enc", "seq": seq, "ct": ct},
                            }
                        )
                    )

                async def _recv_enc() -> dict[str, Any]:
                    raw = json.loads(await asyncio.wait_for(cws.recv(), timeout=5.0))
                    p = raw["payload"]
                    pt = cipher.decrypt_bytes(int(p["seq"]), str(p["ct"]))
                    return json.loads(pt.decode("utf-8"))

                # Drain initial status pushed on handshake (history is empty)
                init_msg = await _recv_enc()
                assert init_msg["op"] == "status"

                # Start slow Turn 1
                await _send_enc({"req_id": "req_1", "op": "chat", "text": "slow_first"})
                await asyncio.wait_for(first_started.wait(), timeout=3.0)

                # Immediately barge in with Turn 2 (no explicit cancel_req needed!)
                await _send_enc({"req_id": "req_2", "op": "chat", "text": "steer_second"})

                req2_deltas: list[str] = []
                req2_final: dict[str, Any] | None = None
                for _ in range(40):
                    m = await _recv_enc()
                    if m.get("req_id") == "req_2" and m.get("op") == "text_delta":
                        req2_deltas.append(str(m.get("delta", "")))
                    elif m.get("req_id") == "req_2" and m.get("op") == "outbound_events":
                        req2_final = m
                        break

                assert req2_final is not None
                # First token flushed immediately + remaining micro-batched -> full exact text!
                assert "".join(req2_deltas) == "转向成功：全双工流式响应完整到达！"
                assert len(req2_deltas) < len("转向成功：全双工流式响应完整到达！")
    finally:
        if gw is not None:
            gw.request_stop()
        if gw_task is not None:
            gw_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await gw_task
        daemon.request_shutdown(force=True)
        await asyncio.wait_for(serve_task, timeout=5.0)

