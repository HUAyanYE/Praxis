"""End-to-end tests for Praxis Kernel Daemon (Plan B C/S zero-port Named Pipe / AF_UNIX IPC)."""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from praxis.channels.router import ChannelRouter
from praxis.chat import ChatEngine
from praxis.cli import app
from praxis.config import (
    PraxisConfig,
    config_path_for,
    models_path_for,
    render_default_config_toml,
    runtime_descriptor_path_for,
)
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.models import ModelRegistryStore, ModelRouter, SecretResolver
from praxis.runtime import (
    AsyncIpcServer,
    DaemonClient,
    IpcDisconnectedError,
    PraxisDaemon,
    connect_ipc,
    default_ipc_endpoint,
    generate_auth_token,
    inspect_daemon_status,
    is_process_alive,
    load_runtime_descriptor,
    stop_running_daemon,
)
from praxis.schemas.channel import (
    AssistantReplyEvent,
    ChannelInboundEnvelope,
    ChannelMeta,
    ControlActionEvent,
    DigestNoticeEvent,
    UserMessageEvent,
)
from praxis.schemas.model import ModelProfile, ModelsRegistryConfig
from praxis.schemas.runtime import IpcFrame, IpcRequest
from praxis.storage.blobs import BlobStore
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader


class _StreamingFakeLLM:
    def __init__(self, reply: str = "Hello from daemon!") -> None:
        self.reply = reply
        self.calls = 0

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
            usage=LLMUsage(prompt_tokens=5, completion_tokens=5, latency_ms=2),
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
        self.calls += 1
        if on_reasoning_delta is not None:
            on_reasoning_delta("thinking...")
        if on_text_delta is not None:
            for chunk in (self.reply[:6], self.reply[6:]):
                if chunk:
                    on_text_delta(chunk)
        return ChatTurnResult(
            content=self.reply,
            usage=LLMUsage(prompt_tokens=10, completion_tokens=6, latency_ms=5),
        )


def _unique_ipc_address(tmp_path: Path) -> tuple[str, Any]:
    if sys.platform == "win32":
        return rf"\\.\pipe\praxis-test-{uuid.uuid4().hex[:12]}", "AF_PIPE"
    return str(tmp_path / f"rt-{uuid.uuid4().hex[:8]}.sock"), "AF_UNIX"


@pytest.mark.asyncio
async def test_ipc_transport_auth_and_duplex(tmp_path: Path) -> None:
    addr, family = _unique_ipc_address(tmp_path)
    token = generate_auth_token()

    async def _echo_handler(conn: Any) -> None:
        req = await conn.recv_model(IpcRequest)
        await conn.send_model(IpcFrame(req_id=req.req_id, kind="ok", detail=f"echo:{req.kind}"))

    server = AsyncIpcServer(
        address=addr,
        family=family,
        auth_token=token,
        on_client=_echo_handler,
    )
    server.start(asyncio.get_running_loop())
    try:
        # Wrong auth token MUST be rejected by HMAC handshake
        wrong_token = generate_auth_token()
        with pytest.raises(IpcDisconnectedError):
            await connect_ipc(address=addr, family=family, auth_token=wrong_token, timeout_sec=1.5)

        # Valid auth token succeeds with JSON bytes only
        conn = await connect_ipc(address=addr, family=family, auth_token=token, timeout_sec=2.0)
        try:
            await conn.send_model(IpcRequest(req_id="r1", kind="ping"))
            resp = await conn.recv_model(IpcFrame)
            assert resp.req_id == "r1"
            assert resp.kind == "ok"
            assert resp.detail == "echo:ping"
        finally:
            conn.close()
    finally:
        await server.stop()


@pytest.mark.asyncio
async def test_daemon_streaming_persistence_broadcast_and_remote_guard(tmp_path: Path) -> None:
    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    home.mkdir()
    wiki_dir.mkdir()
    log_dir.mkdir()

    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")

    mstore = ModelRegistryStore(models_path_for(home))
    mreg = ModelsRegistryConfig(
        active="local",
        profiles={
            "local": ModelProfile(provider="ollama", model="qwen2.5:14b"),
            "cloud": ModelProfile(
                provider="openai_compat",
                model="gpt-4.1-mini",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
            ),
        },
    )
    mstore.save(mreg)
    mrouter = ModelRouter(
        registry=mreg,
        store=mstore,
        secret_resolver=SecretResolver(home / ".env"),
    )
    fake_llm = _StreamingFakeLLM("Hello from live daemon!")
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=fake_llm,
        projector=Projector(cfg, log_store, state_store, fake_llm),
        model_router=mrouter,
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(home / "blobs"), home=home)
    ipc_addr, _ = _unique_ipc_address(tmp_path)
    daemon = PraxisDaemon(
        home=home,
        config=cfg,
        router=crouter,
        scheduler_enabled=False,
        ipc_address=ipc_addr,
    )
    serve_task = asyncio.create_task(daemon.serve())
    try:
        # Wait until runtime.json is published
        for _ in range(40):
            if load_runtime_descriptor(home) is not None:
                break
            await asyncio.sleep(0.05)
        assert load_runtime_descriptor(home) is not None

        meta = ChannelMeta(
            channel_id="pc_cli",
            security_tier="local_trusted",
            owner_verified=True,
        )

        # Client 1 connects, streams a turn, switches model, then disconnects
        c1 = await DaemonClient.connect(home)
        st, _ = await c1.subscribe(meta)
        assert st.running is True
        assert st.connected_clients == 1

        deltas: list[str] = []
        reasonings: list[str] = []
        events = await c1.handle_envelope(
            ChannelInboundEnvelope(meta=meta, event=UserMessageEvent(text="hi daemon")),
            on_text_delta=deltas.append,
            on_reasoning_delta=reasonings.append,
        )
        assert "".join(deltas) == "Hello from live daemon!"
        assert reasonings == ["thinking..."]
        assert any(isinstance(e, AssistantReplyEvent) for e in events)

        # Remote-relayed switch_model STILL blocked inside daemon!
        remote_meta = ChannelMeta(
            channel_id="mobile",
            security_tier="remote_relayed",
            owner_verified=True,
        )
        denied = await c1.handle_envelope(
            ChannelInboundEnvelope(
                meta=remote_meta,
                event=ControlActionEvent(action="switch_model", args={"profile": "cloud"}),
            )
        )
        assert isinstance(denied[0], DigestNoticeEvent)
        assert "Denied" in denied[0].title
        assert mrouter.registry.active == "local"

        # Local-trusted switch_model succeeds and persists
        await c1.handle_envelope(
            ChannelInboundEnvelope(
                meta=meta,
                event=ControlActionEvent(action="switch_model", args={"profile": "cloud"}),
            )
        )
        await c1.close()

        # Client 2 attaches after Client 1 closed -> daemon preserved state & conversation!
        c2 = await DaemonClient.connect(home)
        st2, _ = await c2.subscribe(meta)
        assert "cloud" in st2.active_model
        assert engine.user_turns_in_epoch == 1

        # Server unsolicited push reaches subscribed Client 2
        await daemon.broadcast_events(
            [DigestNoticeEvent(title="Proactive Ping", items=["New signal arrived"])]
        )
        await asyncio.sleep(0.1)
        pushed = c2.drain_pushed_events()
        assert len(pushed) == 1
        assert isinstance(pushed[0], DigestNoticeEvent)
        assert pushed[0].title == "Proactive Ping"

        # Graceful shutdown via IPC
        await c2.request_shutdown(force=False)
        await c2.close()
        await asyncio.wait_for(serve_task, timeout=5.0)
        assert not runtime_descriptor_path_for(home).exists()
    finally:
        if not serve_task.done():
            daemon.request_shutdown(force=True)
            await asyncio.wait_for(serve_task, timeout=5.0)


def test_cli_start_status_logs_stop_real_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "praxis_home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    home.mkdir()
    wiki_dir.mkdir()
    log_dir.mkdir()
    config_path_for(home).write_text(
        render_default_config_toml(wiki_dir, log_dir), encoding="utf-8"
    )
    monkeypatch.setenv("PRAXIS_HOME", str(home))

    runner = CliRunner()
    try:
        # 1. Start detached real background daemon process
        r_start = runner.invoke(app, ["start", "--no-scheduler"])
        assert r_start.exit_code == 0, r_start.output
        assert "started" in r_start.output.lower()

        desc = load_runtime_descriptor(home)
        assert desc is not None
        assert is_process_alive(desc.pid)
        expected_addr, expected_fam = default_ipc_endpoint(home)
        assert desc.ipc_address == expected_addr
        assert desc.ipc_family == expected_fam

        # 2. Duplicate start MUST be refused
        r_dup = runner.invoke(app, ["start", "--no-scheduler"])
        assert r_dup.exit_code == 2
        assert "already running" in r_dup.output.lower()

        # 3. `praxis status --json` reports live running daemon
        r_stat = runner.invoke(app, ["status", "--json"])
        assert r_stat.exit_code == 0, r_stat.output
        stat_data = json.loads(r_stat.output)
        assert stat_data["daemon"]["running"] is True
        assert stat_data["daemon"]["pid"] == desc.pid

        # 4. `praxis logs` shows daemon startup entry
        r_logs = runner.invoke(app, ["logs", "-n", "20"])
        assert r_logs.exit_code == 0, r_logs.output
        assert "Praxis daemon started" in r_logs.output

        # 5. `praxis stop` gracefully terminates daemon and cleans runtime.json
        r_stop = runner.invoke(app, ["stop"])
        assert r_stop.exit_code == 0, r_stop.output
        assert "stopped cleanly" in r_stop.output.lower()
        assert not runtime_descriptor_path_for(home).exists()

        post = asyncio.run(inspect_daemon_status(home))
        assert post.running is False
    finally:
        # Safety net: never leave a leaked subprocess if an assertion fails
        asyncio.run(stop_running_daemon(home, force=True, timeout_sec=3.0))


@pytest.mark.asyncio
async def test_audit_b1_rollback_h2_tier_clamping_and_h3_epoch_flush(tmp_path: Path) -> None:
    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    home.mkdir()
    wiki_dir.mkdir()
    log_dir.mkdir()

    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")

    class _FlakyLLM(_StreamingFakeLLM):
        def __init__(self) -> None:
            super().__init__("Recovered OK")
            self.fail_next = True

        async def chat_turn(
            self,
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float = 0.3,
            on_text_delta: Callable[[str], None] | None = None,
            on_reasoning_delta: Callable[[str], None] | None = None,
        ) -> ChatTurnResult:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("transient LLM outage")
            return await super().chat_turn(
                messages=messages,
                tools=tools,
                temperature=temperature,
                on_text_delta=on_text_delta,
                on_reasoning_delta=on_reasoning_delta,
            )

    flaky_llm = _FlakyLLM()
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=flaky_llm,
        projector=Projector(cfg, log_store, state_store, flaky_llm),
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(home / "blobs"), home=home)
    ipc_addr, _ = _unique_ipc_address(tmp_path)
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

        # H2: Connection subscribed as remote_relayed CANNOT call shutdown or escalate tier!
        remote_client = await DaemonClient.connect(home)
        await remote_client.subscribe(
            ChannelMeta(
                channel_id="mobile_bridge",
                security_tier="remote_relayed",
                owner_verified=False,
            )
        )
        with pytest.raises(Exception, match="remote_relayed"):
            await remote_client.request_shutdown(force=False)
        await remote_client.close()

        # B1: Failed LLM turn MUST roll back engine.messages & user_turns_in_epoch cleanly
        local_meta = ChannelMeta(
            channel_id="pc_cli",
            security_tier="local_trusted",
            owner_verified=True,
        )
        c = await DaemonClient.connect(home)
        await c.subscribe(local_meta)
        before_len = len(engine.messages)
        with pytest.raises(Exception, match="transient LLM outage"):
            await c.handle_envelope(
                ChannelInboundEnvelope(
                    meta=local_meta,
                    event=UserMessageEvent(text="will fail"),
                )
            )
        assert len(engine.messages) == before_len
        assert engine.user_turns_in_epoch == 0

        # Subsequent turn succeeds cleanly, then graceful shutdown flushes the Epoch (H3)!
        ok_events = await c.handle_envelope(
            ChannelInboundEnvelope(
                meta=local_meta,
                event=UserMessageEvent(text="will succeed"),
            )
        )
        assert any(isinstance(e, AssistantReplyEvent) for e in ok_events)
        assert engine.user_turns_in_epoch == 1

        await c.request_shutdown(force=False)
        await c.close()
        await asyncio.wait_for(serve_task, timeout=5.0)
        # H3: After graceful shutdown, epoch was flushed (0 orphaned active drafts left!)
        assert engine.list_orphaned_drafts() == []
    finally:
        if not serve_task.done():
            daemon.request_shutdown(force=True)
            await asyncio.wait_for(serve_task, timeout=5.0)


def test_h4_pid_recycle_protection() -> None:
    import os

    from praxis.runtime.transport import get_process_create_time, terminate_process

    my_pid = os.getpid()
    ct = get_process_create_time(my_pid)
    if ct is not None:
        assert is_process_alive(my_pid, expected_create_time=ct) is True
        # Mismatched creation time (simulating recycled PID) -> treated as NOT alive
        assert is_process_alive(my_pid, expected_create_time=ct + 999_999) is False
        assert terminate_process(my_pid, expected_create_time=ct + 999_999) is False


@pytest.mark.skipif(sys.platform == "win32", reason="os.fork is POSIX-only")
def test_is_process_alive_rejects_zombie_children() -> None:
    import contextlib
    import os
    import time

    assert is_process_alive(os.getpid()) is True

    child = os.fork()
    if child == 0:
        os._exit(0)
    try:
        # The child exits immediately but stays a zombie until reaped; poll briefly
        # so the assertion cannot race the child's exit scheduling.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and is_process_alive(child):
            time.sleep(0.01)
        assert is_process_alive(child) is False
    finally:
        # On the /proc-less waitpid path the zombie may already have been reaped.
        with contextlib.suppress(OSError):
            os.waitpid(child, 0)


@pytest.mark.asyncio
async def test_handoff_transfers_focus_bg_task_and_sanitizes_for_mobile(tmp_path: Path) -> None:
    import subprocess

    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    repo_dir = tmp_path / "repo"
    wt_root = tmp_path / "worktrees"
    for d in (home, wiki_dir, log_dir, repo_dir, wt_root):
        d.mkdir()

    # Initialize a tiny real git repo + praxis worktree so handoff resolves a real worker target
    subprocess.run(["git", "-C", str(repo_dir), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "t@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Test"],
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("hi\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    tid = "01JHANDOFF0000000000000001"
    wt_path = wt_root / tid
    subprocess.run(
        ["git", "-C", str(repo_dir), "worktree", "add", "-b", f"praxis/{tid}", str(wt_path)],
        check=True,
        capture_output=True,
    )

    cfg = PraxisConfig.model_validate(
        {
            "paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)},
            "workers": {"worktrees_root": str(wt_root)},
        }
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz, deny_patterns=cfg.guard.deny_patterns)
    log_store.ensure_dirs()
    # Write a transcript containing a secret to verify remote sanitization on handoff!
    (log_store.transcripts_dir / f"{tid}.md").write_text(
        "Worker ran check with sk-secret-token-1234567890abcdef and passed.\n",
        encoding="utf-8",
    )

    fake_llm = _StreamingFakeLLM("ok")
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=IndexDB(log_dir),
        wiki_reader=WikiReader(wiki_dir),
        state_store=state_store,
        llm_client=fake_llm,
        projector=Projector(cfg, log_store, state_store, fake_llm),
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(home / "blobs"), home=home)
    ipc_addr, _ = _unique_ipc_address(tmp_path)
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

        pc_meta = ChannelMeta(
            channel_id="pc_cli",
            security_tier="local_trusted",
            owner_verified=True,
        )
        pc = await DaemonClient.connect(home)
        await pc.subscribe(pc_meta)

        # PC focuses worker and simulates an in-flight background worker task
        await pc.handle_envelope(
            ChannelInboundEnvelope(
                meta=pc_meta,
                event=ControlActionEvent(action="switch_target", args={"target": tid}),
            )
        )
        gate = asyncio.Event()

        async def _fake_bg() -> list[Any]:
            await gate.wait()
            return []

        bg_task = asyncio.create_task(_fake_bg())
        crouter._bg_tasks[tid] = ("pc_cli", bg_task)  # pyright: ignore[reportPrivateUsage]

        # PC initiates handoff to mobile_bridge with --release
        res = await pc.handle_envelope(
            ChannelInboundEnvelope(
                meta=pc_meta,
                event=ControlActionEvent(
                    action="handoff",
                    args={"to_channel": "mobile_bridge", "release": True},
                ),
            )
        )
        assert isinstance(res[0], DigestNoticeEvent)
        assert "Session Handed Off" in res[0].title
        assert crouter.get_active_target("mobile_bridge") == f"worker:{tid}"
        assert crouter.get_active_target("pc_cli") == "main"
        # In-flight task ownership transferred from pc_cli -> mobile_bridge!
        assert crouter._bg_tasks[tid][0] == "mobile_bridge"  # pyright: ignore[reportPrivateUsage]

        gate.set()
        await bg_task
        await pc.close()

        # Mobile attaches later as remote_relayed and IMMEDIATELY receives sanitized handoff card!
        mobile = await DaemonClient.connect(home)
        mobile_meta = ChannelMeta(
            channel_id="mobile_bridge",
            security_tier="remote_relayed",
            owner_verified=True,
        )
        _, mobile_state = await mobile.subscribe(mobile_meta)
        assert mobile_state.active_target == f"worker:{tid}"
        await asyncio.sleep(0.1)
        pushed = mobile.drain_pushed_events()
        assert len(pushed) >= 1
        assert isinstance(pushed[0], DigestNoticeEvent)
        assert "Session Handoff" in pushed[0].title
        combined_text = "\n".join(pushed[0].items)
        assert "sk-secret-token-1234567890abcdef" not in combined_text
        assert "[REDACTED]" in combined_text

        await mobile.close()
        daemon.request_shutdown(force=False)
        await asyncio.wait_for(serve_task, timeout=5.0)
    finally:
        if not serve_task.done():
            daemon.request_shutdown(force=True)
            await asyncio.wait_for(serve_task, timeout=5.0)


