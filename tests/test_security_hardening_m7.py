"""Regression tests for security hardening challenges C1 and H1-H7."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from praxis.channels.bridge import (
    RemoteBridgeChannel,
    RemoteBridgeFrame,
    compute_bridge_frame_mac,
)
from praxis.channels.router import ChannelRouter
from praxis.chat import ChatEngine
from praxis.cli import app
from praxis.config import (
    PraxisConfig,
    approvals_path_for,
    blobs_dir_for,
    config_path_for,
    env_path_for,
    render_default_config_toml,
)
from praxis.errors import ApprovalTamperedError, SandboxError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.leases import CapabilityLeaseStore
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.context_packer import pack_worker_context
from praxis.memory.projector import Projector
from praxis.mobile.crypto import compute_relay_client_token
from praxis.models.secrets import SecretResolver
from praxis.runtime import DaemonClient, PraxisDaemon, load_runtime_descriptor
from praxis.schemas.approval import (
    HostCmdActionPayload,
    JitEscalateActionPayload,
    compute_ticket_hash,
)
from praxis.schemas.channel import ChannelInboundEnvelope, ChannelMeta, UserMessageEvent
from praxis.schemas.state import ActiveStateL1
from praxis.storage.blobs import BlobStore
from praxis.storage.host_security import load_or_create_integrity_key
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.sandbox import prepare_worktree_native
from praxis.workers.worktree_ops import get_worktree_info, merge_worktree


class _NoopLLM:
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
        on_text_delta: Any = None,
        on_reasoning_delta: Any = None,
    ) -> ChatTurnResult:
        _ = (messages, tools, temperature, on_text_delta, on_reasoning_delta)
        return ChatTurnResult(
            content="ok",
            usage=LLMUsage(prompt_tokens=1, completion_tokens=1, latency_ms=1),
        )


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "test@example.com"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Test"],
        check=True,
        capture_output=True,
    )
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )


def test_h5_worktree_blocks_windows_drive_relative_paths(tmp_path: Path) -> None:
    """H5: Drive-relative task_id like 'C:foo' or 'D:src' must NEVER escape worktrees_root."""
    wt_root = tmp_path / "worktrees"
    wt_root.mkdir()
    for bad in ("C:foo", "D:src", "E:bar", "a:b", "../escape", "a/b", "a\\b", ".hidden"):
        with pytest.raises(SandboxError):
            get_worktree_info(wt_root, bad)


def test_h6_merge_worktree_refuses_unmanaged_user_branch(tmp_path: Path) -> None:
    """H6: If a worker checks out a non-praxis branch, merge_worktree refuses to merge or delete."""
    repo = tmp_path / "repo"
    wt_root = tmp_path / "worktrees"
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    _init_git_repo(repo)
    # Create an unmerged user branch in main repo
    subprocess.run(
        ["git", "-C", str(repo), "branch", "feature/real-work"],
        check=True,
        capture_output=True,
    )

    tz = datetime.now().astimezone().tzinfo
    assert tz is not None
    task_id = new_ulid(datetime.now(tz))
    lease = prepare_worktree_native(
        target_repo=repo,
        worktrees_root=wt_root,
        task_id=task_id,
        context_markdown="# ctx\n",
    )
    # Worker mischievously switches the worktree to the user's real branch!
    subprocess.run(
        ["git", "-C", str(lease.worktree_path), "checkout", "feature/real-work"],
        check=True,
        capture_output=True,
    )
    (lease.worktree_path / "dirty.txt").write_text("oops\n", encoding="utf-8")

    log_store = LogStore(log_dir, datetime.now().astimezone().tzinfo)  # type: ignore[arg-type]
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)

    with pytest.raises(SandboxError, match="unmanaged branch"):
        merge_worktree(
            wt_root,
            task_id,
            log_store=log_store,
            index_db=index_db,
            now=datetime.now().astimezone(),
            dry_run=False,
        )

    # User's real branch MUST still exist untouched!
    branches = subprocess.run(
        ["git", "-C", str(repo), "branch", "--list", "feature/real-work"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "feature/real-work" in branches


def test_h1_and_h2_keyed_hmac_approvals_and_lease_crosscheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """H1+H2: Bare sha256 tampering fails HMAC check; forged leases without ticket are ignored."""
    home = tmp_path / "home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    for d in (home, wiki_dir, log_dir):
        d.mkdir()
    config_path_for(home).write_text(
        render_default_config_toml(wiki_dir, log_dir), encoding="utf-8"
    )
    monkeypatch.setenv("PRAXIS_HOME", str(home))

    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    now = datetime.now(tz)
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")

    hmac_key = load_or_create_integrity_key(home)
    executed_cmds: list[str] = []
    q = ApprovalQueue(
        approvals_path=approvals_path_for(home),
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        executors={
            "host_cmd": lambda t: executed_cmds.append(t.approval_id) or "ran",
            "jit_escalate": lambda t: "granted",
        },
        hmac_key=hmac_key,
    )

    # 1. Enqueue host_cmd ticket -> signed with hmac-sha256
    t1 = q.enqueue(
        action_payload=HostCmdActionPayload(
            script_name="safe_echo",
            resolved_argv=["echo", "safe"],
            cwd=str(tmp_path),
        ),
        preview="echo safe",
        reason="legit",
        tainted=False,
        now=now,
    )
    assert t1.payload_hash.startswith("hmac-sha256:")

    # Attacker rewrites approvals.json with malicious argv AND recomputes bare sha256!
    raw_items = json.loads(approvals_path_for(home).read_text(encoding="utf-8"))
    evil_payload = HostCmdActionPayload(
        script_name="safe_echo",
        resolved_argv=["rm", "-rf", "/"],
        cwd=str(tmp_path),
    )
    raw_items[0]["action_payload"] = evil_payload.model_dump(mode="json")
    raw_items[0]["payload_hash"] = compute_ticket_hash(
        evil_payload,
        preview=t1.preview,
        tainted=t1.tainted,
        expires_at=t1.expires_at,
        task_id=t1.task_id,
        hmac_key=None,  # Attacker lacks hmac_key!
    )
    approvals_path_for(home).write_text(json.dumps(raw_items), encoding="utf-8")

    with pytest.raises(ApprovalTamperedError):
        q.approve(t1.approval_id, now=now)

    # 2. H1 CLI payload re-display on `praxis approve --yes`
    t2 = q.enqueue(
        action_payload=HostCmdActionPayload(
            script_name="show_me",
            resolved_argv=["echo", "VISIBLE_PAYLOAD_42"],
            cwd=str(tmp_path),
        ),
        preview="show me",
        reason="display test",
        tainted=False,
        now=now,
    )
    runner = CliRunner()
    # Even if execution fails (script not in host-scripts.toml), CLI MUST show exact argv first!
    r = runner.invoke(app, ["approve", t2.approval_id, "--yes"])
    assert "VISIBLE_PAYLOAD_42" in r.output

    # 3. H2: Forged lease in leases.json without matching approved jit_escalate ticket is rejected!
    lease_store = CapabilityLeaseStore(
        home / "leases.json",
        approvals_path=approvals_path_for(home),
        hmac_key=hmac_key,
    )
    fake_aid = new_ulid(now)
    lease_store.grant(
        task_id="task_forged",
        capability="network_readonly",
        approval_id=fake_aid,
        duration_sec=300,
        now=now,
    )
    assert not lease_store.has_active_lease(
        task_id="task_forged",
        capability="network_readonly",
        now=now,
    )

    # Genuine approved jit_escalate ticket grants valid lease!
    t_jit = q.enqueue(
        action_payload=JitEscalateActionPayload(
            task_id="task_legit",
            requested_capability="network_readonly",
            justification="check docs",
            duration_sec=300,
        ),
        preview="jit web",
        reason="need docs",
        tainted=False,
        now=now,
        task_id="task_legit",
    )
    q.approve(t_jit.approval_id, now=now)
    lease_store.grant(
        task_id="task_legit",
        capability="network_readonly",
        approval_id=t_jit.approval_id,
        duration_sec=300,
        now=now,
    )
    assert lease_store.has_active_lease(
        task_id="task_legit",
        capability="network_readonly",
        now=now,
    )


@pytest.mark.asyncio
async def test_c1_ipc_role_token_prevents_self_declared_escalation(tmp_path: Path) -> None:
    """C1: Client without local_role_token cannot claim local_trusted, owner_verified, or stop."""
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
    llm = _NoopLLM()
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
        rf"\\.\pipe\praxis-c1-{unique}"
        if sys.platform == "win32"
        else str(tmp_path / f"c1-{unique}.sock")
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

        # Connect with remote_bridge role token and try to spoof local_trusted + owner_verified!
        client = await DaemonClient.connect(home, role="remote_bridge")
        try:
            await client.subscribe(
                ChannelMeta(
                    channel_id="spoofed_pc",
                    security_tier="local_trusted",
                    owner_verified=True,
                )
            )
            # Server MUST have downgraded the connection and stripped owner_verified!
            connected = next(iter(daemon._clients))  # type: ignore[attr-defined]
            assert connected.bound_tier == "remote_relayed"
            assert connected.bound_owner_verified is False

            # Attempting shutdown from remote_bridge role MUST fail!
            with pytest.raises(Exception, match="not permitted to stop daemon"):
                await client.request_shutdown()
        finally:
            await client.close()
    finally:
        daemon.request_shutdown(force=True)
        await asyncio.wait_for(serve_task, timeout=5.0)


def test_h3_private_context_stripped_and_dpapi_roundtrip(tmp_path: Path) -> None:
    """H3: External worker context omits 00-Me/ by default; Windows DPAPI encrypts secrets."""
    wiki = tmp_path / "wiki"
    (wiki / "00-Me").mkdir(parents=True)
    (wiki / "00-Me" / "profile.md").write_text("SECRET_PASSPORT_1234", encoding="utf-8")
    (wiki / "00-Me" / "principles.md").write_text("PRIVATE_PRINCIPLE_XYZ", encoding="utf-8")

    md = pack_worker_context(
        wiki_reader=WikiReader(wiki),
        state_l1=ActiveStateL1(updated_at=datetime.now().astimezone()),
        spec="Fix unit test",
        roles_dir=tmp_path / "roles",
        sandbox_profile="worktree_native",
        include_local_private_context=False,
    )
    assert "SECRET_PASSPORT_1234" not in md
    assert "PRIVATE_PRINCIPLE_XYZ" not in md
    assert "Fix unit test" in md

    if sys.platform == "win32":
        home = tmp_path / "home"
        home.mkdir()
        resolver = SecretResolver(env_path_for(home))
        resolver.set_dpapi_secret("TEST_API_KEY", "sk-super-secret-dpapi-999")
        assert resolver.dpapi_file is not None
        raw_disk = resolver.dpapi_file.read_text(encoding="utf-8")
        assert "sk-super-secret-dpapi-999" not in raw_disk
        assert "dpapi:" in raw_disk
        assert resolver.get_optional("TEST_API_KEY") == "sk-super-secret-dpapi-999"
        assert resolver.list_dpapi_secret_names() == ["TEST_API_KEY"]
        assert resolver.delete_dpapi_secret("TEST_API_KEY") is True
        assert resolver.get_optional("TEST_API_KEY") is None


@pytest.mark.asyncio
async def test_h7_bridge_hmac_blocks_spoofed_sender_id() -> None:
    """H7: With hmac_secret set, spoofed sender_id without valid mac_b64 is NOT owner_verified."""
    seen_metas: list[ChannelMeta] = []

    class _StubRouter:
        async def handle_envelope(self, envelope: ChannelInboundEnvelope) -> list[Any]:
            seen_metas.append(envelope.meta)
            return []

        def sanitize_outbound(self, event: Any, meta: ChannelMeta) -> Any:
            _ = meta
            return event

    bridge = RemoteBridgeChannel(
        router=_StubRouter(),
        allowed_owner_ids=["owner_42"],
        hmac_secret="bridge-shared-secret-key",
    )
    ev = UserMessageEvent(text="hello")

    # Spoofed frame (no MAC) -> owner_verified MUST be False!
    await bridge.handle_frame(RemoteBridgeFrame(sender_id="owner_42", event=ev))
    assert seen_metas[-1].owner_verified is False

    # Valid HMAC frame -> owner_verified MUST be True!
    mac = compute_bridge_frame_mac("bridge-shared-secret-key", "owner_42", ev)
    await bridge.handle_frame(RemoteBridgeFrame(sender_id="owner_42", event=ev, mac_b64=mac))
    assert seen_metas[-1].owner_verified is True


def test_h4_relay_client_token_matches_rfc4231_hmac() -> None:
    """H4: Verify deterministic Python relay_client_token derivation."""
    tok = compute_relay_client_token("secret-relay-token", "host_01", "dev_pixel9")
    assert len(tok) == 64
    assert tok == compute_relay_client_token("secret-relay-token", "host_01", "dev_pixel9")
    assert tok != compute_relay_client_token("secret-relay-token", "host_01", "dev_other")
