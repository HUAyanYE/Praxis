"""End-to-end tests for Praxis E2EE Mobile Gateway, Crypto, Device Store, and Relay protocol."""

from __future__ import annotations

import asyncio
import base64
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
    ipc_addr = (
        rf"\\.\pipe\praxis-m7-{uuid.uuid4().hex[:10]}"
        if sys.platform == "win32"
        else str(tmp_path / "m7.sock")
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
