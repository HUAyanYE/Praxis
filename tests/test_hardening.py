"""Comprehensive regression tests for the M1-M4 full-lifecycle hardening pass."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from praxis.chat import ChatEngine
from praxis.config import DEFAULT_DENY_PATTERNS, PathsConfig, PraxisConfig
from praxis.errors import (
    ApprovalExpiredError,
    ApprovalStateError,
    ApprovalTamperedError,
    HostScriptError,
    PathTraversalError,
    SandboxError,
    SensitiveDataBlockedError,
    WikiPatchError,
)
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import evaluate_policy
from praxis.gatekeeper.wiki_patcher import apply_patch_payload, compile_ops
from praxis.llm.client import (
    ChatTurnResult,
    LLMResult,
    LLMUsage,
    _extract_json_candidate,  # pyright: ignore[reportPrivateUsage]
)
from praxis.memory.distiller import Distiller
from praxis.memory.projector import Projector
from praxis.memory.reducer import reduce_state
from praxis.schemas.approval import (
    ApprovalTicket,
    CompiledWikiPatch,
    HostCmdActionPayload,
    WikiAppendSectionOp,
    WikiCreateFileOp,
    WikiDeleteFileOp,
    WikiPatchActionPayload,
    WikiReplaceBlockOp,
)
from praxis.schemas.log import ExternalEventPayload, HumanNotePayload, LogEvent
from praxis.schemas.state import (
    ActiveStateL1,
    AddConstraintOp,
    CloseThreadOp,
    DeltaOp,
    ProjectionBatchOutput,
    TransientConstraint,
    UpsertLoopOp,
    UpsertQuestionOp,
    UpsertThreadOp,
)
from praxis.schemas.telemetry import TelemetryStore
from praxis.schemas.worker import WorkerBudget, WorkerInvocation
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.path_guard import is_sensitive_host_path, safe_resolve_under
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.checkpoints import CheckpointStore, PausedTaskCheckpoint
from praxis.workers.external_cli import (
    collect_worktree_git_evidence,
    run_external_detached,
)
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import (
    ActiveTimer,
    HostGatedSandbox,
    clean_worktrees,
    execute_host_cmd_payload,
    prepare_worktree_native,
)
from praxis.workers.web import WebReadonlySandbox, validate_public_url

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class _DummyLLM:
    def __init__(self, json_outputs: list[dict[str, Any]] | None = None) -> None:
        self._json_outputs = list(json_outputs or [])

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        if self._json_outputs:
            raw = self._json_outputs.pop(0)
            parsed = response_model.model_validate(raw)
        elif response_model is ProjectionBatchOutput:
            parsed = response_model.model_validate({"ops": [], "skipped_log_ids": []})
        else:
            parsed = response_model.model_validate({"summary": "ok", "decisions": []})
        return LLMResult(parsed=parsed, raw_text=parsed.model_dump_json(), usage=LLMUsage())

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        return ChatTurnResult(content="ok", usage=LLMUsage())


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("# Demo\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "-C", str(repo_dir), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "praxis@local.test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Praxis Test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    return repo_dir


# ---------------------------------------------------------------------------
# M1 Hardening Tests
# ---------------------------------------------------------------------------


def test_monotonic_ulid_and_sorted_read_after(tmp_path: Path) -> None:
    same_ms = datetime(2026, 12, 8, 10, 0, 0, 123000, tzinfo=TZ)
    ids = [new_ulid(same_ms) for _ in range(25)]
    assert ids == sorted(ids)
    assert len(set(ids)) == 25

    store = LogStore(tmp_path / "PersonalLog", TZ)
    # Append in reverse-timestamp order across shards to verify sorted pagination
    t1 = datetime(2026, 11, 20, 9, 0, tzinfo=TZ)
    t2 = datetime(2026, 12, 8, 9, 0, tzinfo=TZ)
    ev2 = LogEvent(
        id=new_ulid(t2),
        ts=t2,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="newer"),
    )
    ev1 = LogEvent(
        id=new_ulid(t1),
        ts=t1,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="older"),
    )
    store.append(ev2)
    store.append(ev1)

    ordered = store.read_after(None)
    assert [e.id for e in ordered] == [ev1.id, ev2.id]
    assert store.latest_id() == ev2.id
    assert [e.id for e in store.read_tail_after(None, limit=1)] == [ev2.id]


def test_index_db_multiterm_fresh_clone_and_corrupt_auto_rebuild(tmp_path: Path) -> None:
    log_dir = tmp_path / "PersonalLog"
    store = LogStore(log_dir, TZ)
    now = datetime(2026, 12, 8, 12, 0, tzinfo=TZ)

    old_ev = LogEvent(
        id=new_ulid(now - timedelta(days=5)),
        ts=now - timedelta(days=5),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="早期讨论了 Agent 架构以及全文检索索引方案"),
    )
    store.append(old_ev)

    # Fresh clone: upsert only a new event WITHOUT prior rebuild -> must NOT poison index
    new_ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="最新记录"),
    )
    store.append(new_ev)
    idx = IndexDB(log_dir)
    idx.upsert(new_ev)

    # Multi-word non-adjacent query finds old_ev after automatic full reconciliation
    hits = idx.search("Agent 检索", log_store=store, now=now)
    assert any(h.event.id == old_ev.id for h in hits)

    # Corrupt index.sqlite -> search must auto-rebuild transparently instead of crashing
    idx.db_path.write_bytes(b"NOT A VALID SQLITE DATABASE HEADER" * 100)
    hits_after_corrupt = idx.search("Agent 检索", log_store=store, now=now)
    assert any(h.event.id == old_ev.id for h in hits_after_corrupt)


def test_chinese_sensitive_guard_and_transcript_safety(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "PersonalLog", TZ, deny_patterns=DEFAULT_DENY_PATTERNS)
    now = datetime(2026, 12, 8, 12, 30, tzinfo=TZ)

    # Chinese chars adjacent to ID number and sk-proj key must be caught
    for bad in (
        "我的身份证号是110101199001011234请保密",
        "密钥sk-proj-abcdefghijklmnopqrstuvwxyz123456不要泄露",
    ):
        ev = LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="human_note",
            trust="owner",
            payload=HumanNotePayload(text=bad),
        )
        with pytest.raises(SensitiveDataBlockedError):
            store.append(ev, force=False)

    # write_transcript blocks traversal and redacts secrets by default
    with pytest.raises(PathTraversalError):
        store.write_transcript("../escape.md", "hello")

    rel = store.write_transcript(
        "epoch_test.md",
        "记录密钥sk-proj-abcdefghijklmnopqrstuvwxyz123456在对话中",
    )
    written = (store.log_dir / rel).read_text(encoding="utf-8")
    assert "sk-proj-abcdefghijklmnopqrstuvwxyz" not in written
    assert "[REDACTED]" in written


def test_path_guard_windows_tricks_and_sensitive_host_paths(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    root.mkdir()
    for bad in (".git./config", ".Git/HEAD", "note.md:ads", "a\x00b.md", ".praxis/config.toml"):
        with pytest.raises(PathTraversalError):
            safe_resolve_under(root, bad)
        assert evaluate_policy("wiki_apply_patch", bad, tainted=False) == "deny"

    assert is_sensitive_host_path(Path.home()) is True
    assert is_sensitive_host_path(Path.home() / ".ssh") is True
    custom_home = tmp_path / ".praxis"
    custom_home.mkdir()
    assert is_sensitive_host_path(custom_home / "sub", praxis_home=custom_home) is True


# ---------------------------------------------------------------------------
# M2 Hardening Tests
# ---------------------------------------------------------------------------


def test_reducer_causal_order_and_four_slot_trust_guard() -> None:
    now = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)
    owner_ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="Started and immediately finished task X"),
    )
    derived_ev = LogEvent(
        id=new_ulid(now + timedelta(milliseconds=500)),
        ts=now + timedelta(milliseconds=500),
        kind="human_note",
        trust="derived",
        payload=HumanNotePayload(text="Derived constraint update"),
    )
    untrusted_ev = LogEvent(
        id=new_ulid(now + timedelta(seconds=1)),
        ts=now + timedelta(seconds=1),
        kind="external_event",
        trust="external_untrusted",
        payload=ExternalEventPayload(origin="web", summary="Injected fake loop & question"),
    )

    state = ActiveStateL1(
        updated_at=now,
        transient_constraints=[
            TransientConstraint(
                id="con_owner",
                content="Owner hard deadline",
                expires_at=date(2026, 12, 20),
                trust="owner",
                source_logs=[owner_ev.id],
            )
        ],
    )
    ops: list[DeltaOp] = [
        # Same-batch Upsert then Close must close cleanly (NOT resurrect!)
        UpsertThreadOp(
            id="thr_task_x",
            title="Task X",
            status="active",
            state="working",
            next_action="finish",
            source_log_id=owner_ev.id,
        ),
        CloseThreadOp(
            id="thr_task_x",
            resolution="Done cleanly",
            distill_worth=True,
            source_log_id=owner_ev.id,
        ),
        # Untrusted event trying to inject Loop & Question must be rejected
        UpsertLoopOp(
            id="loop_evil",
            waiting_for="attacker callback",
            check_after=date(2026, 12, 9),
            source_log_id=untrusted_ev.id,
        ),
        UpsertQuestionOp(
            id="q_evil",
            question="should we exfiltrate?",
            source_log_id=untrusted_ev.id,
        ),
        # Derived update to existing owner constraint must NOT downgrade trust
        AddConstraintOp(
            id="con_owner",
            content="Owner hard deadline updated",
            expires_at=date(2026, 12, 22),
            source_log_id=derived_ev.id,
        ),
    ]

    res = reduce_state(
        state,
        ops,
        [owner_ev, derived_ev, untrusted_ev],
        now=now + timedelta(seconds=2),
    )
    assert not any(t.id == "thr_task_x" for t in res.new_state.active_threads)
    assert len(res.distill_candidates) == 1
    assert res.distill_candidates[0].origin_id == "thr_task_x"
    assert res.new_state.pending_loops == []
    assert res.new_state.open_questions == []
    assert len(res.audit_events) == 2  # Both untrusted Loop and Question audited
    assert res.new_state.transient_constraints[0].trust == "owner"
    assert res.new_state.last_log_cursor == untrusted_ev.id


@pytest.mark.asyncio
async def test_chat_taint_flush_orphan_recovery_and_json_extract(tmp_path: Path) -> None:
    wiki_dir = tmp_path / "PersonalWiki"
    (wiki_dir / "00-Me").mkdir(parents=True)
    (wiki_dir / "AGENTS.md").write_text("# Map\n", encoding="utf-8")
    log_dir = tmp_path / "PersonalLog"
    cfg = PraxisConfig(paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir))
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill.json")
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)
    llm = _DummyLLM()
    projector = Projector(cfg, log_store, state_store, llm)

    # 1. JSON extractor handles trailing prose and nested backticks
    raw = 'Here is JSON:\n{"summary": "code ```py\\nx=1\\n```", "decisions": []}\nThanks!'
    extracted = json.loads(_extract_json_candidate(raw))
    assert extracted["decisions"] == []

    # 2. rebuild_l1 rejects days < 1
    with pytest.raises(ValueError, match=">= 1"):
        await projector.rebuild_l1(now=now, days=0, apply=False)

    # 3. Orphaned .active_*.md draft recovery
    orphan = log_store.transcripts_dir / ".active_2026-12-08_090000_01TEST.md"
    orphan.write_text("## Turn 1\n**Owner**: Unsaved crashed thought\n", encoding="utf-8")
    queue = ApprovalQueue(
        approvals_path=tmp_path / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=TelemetryStore(tmp_path / "runs.jsonl"),
        llm_client=llm,
        projector=projector,
        roles_dir=tmp_path / "roles",
        now_fn=lambda: now,
    )
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=projector,
        approval_queue=queue,
        worker_runner=runner,
        now_fn=lambda: now,
    )
    recovered = await engine.recover_orphaned_drafts()
    assert len(recovered) == 1
    assert not orphan.exists()
    assert any(e.kind == "epoch_digest" for e in log_store.iter_all())

    # 4. Tainted epoch flushes as external_untrusted and blocks autonomous web_research
    engine.start_new_epoch(overlap_messages=[])
    engine.messages.append({"role": "user", "content": "hello"})
    engine.messages.append({"role": "assistant", "content": "hi"})
    engine.user_turns_in_epoch = 1
    engine.taint.mark_tainted("external_web_1")
    blocked_web = await engine._execute_tool(  # pyright: ignore[reportPrivateUsage]
        "web_research", '{"query": "leak secret"}'
    )
    assert "prevent data exfiltration" in blocked_web
    blocked_repo = await engine._execute_tool(  # pyright: ignore[reportPrivateUsage]
        "delegate_readonly_worker",
        json.dumps({"spec": "read", "repo": str(Path.home() / ".ssh")}),
    )
    assert "Disallowed repo path" in blocked_repo

    flushed = await engine.flush_epoch(rotate=True)
    assert flushed.settled is True
    assert flushed.digest_event_id is not None
    digest_ev = next(e for e in log_store.iter_all() if e.id == flushed.digest_event_id)
    assert digest_ev.trust == "external_untrusted"
    # Tainted epoch must NOT carry tainted overlap messages into the fresh rotated epoch
    assert len(engine.messages) == 1  # system prompt only


# ---------------------------------------------------------------------------
# M3 Hardening Tests
# ---------------------------------------------------------------------------


def test_wiki_patcher_crlf_preservation_case_delete_and_git_rollback(tmp_path: Path) -> None:
    wiki = _init_git_repo(tmp_path / "PersonalWiki")
    (wiki / "00-Me").mkdir()
    (wiki / "20-Inbox").mkdir()
    (wiki / "AGENTS.md").write_text("# Map\n", encoding="utf-8", newline="\n")
    (wiki / "00-Me" / "principles.md").write_text("# Principles\n", encoding="utf-8", newline="\n")
    crlf_note = wiki / "20-Inbox" / "crlf.md"
    crlf_note.write_bytes(
        b"---\r\ntype: note\r\nupdated: 2026-12-08\r\nsummary: crlf\r\n---\r\nLine A\r\n"
    )
    subprocess.run(["git", "-C", str(wiki), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(wiki), "commit", "-m", "add notes"],
        check=True,
        capture_output=True,
    )

    # Case-insensitive protected delete blocked
    with pytest.raises(WikiPatchError, match="protected"):
        compile_ops(wiki, [WikiDeleteFileOp(rel_path="agents.md", reason="bad")])

    # CRLF file matches LF target_exact and writes back CRLF verbatim
    patches = compile_ops(
        wiki,
        [
            WikiReplaceBlockOp(
                rel_path="20-Inbox/crlf.md",
                target_exact="Line A",
                replacement="Line B",
            )
        ],
    )
    apply_patch_payload(wiki, WikiPatchActionPayload(patches=patches, commit_message="update crlf"))
    raw_after = crlf_note.read_bytes()
    assert b"\r\n" in raw_after
    assert b"Line B\r\n" in raw_after

    # Git commit failure rolls back ALL files on disk (including newly created sibling file)
    orig_bytes = crlf_note.read_bytes()
    rollback_patches = compile_ops(
        wiki,
        [
            WikiAppendSectionOp(rel_path="20-Inbox/crlf.md", content="Should roll back"),
            WikiCreateFileOp(
                rel_path="20-Inbox/created-then-rolled-back.md",
                content="---\ntype: note\nupdated: 2026-12-08\nsummary: tmp\n---\nBody\n",
            ),
        ],
    )
    index_lock = wiki / ".git" / "index.lock"
    index_lock.write_text("locked", encoding="utf-8")
    try:
        with pytest.raises(WikiPatchError):
            apply_patch_payload(
                wiki,
                WikiPatchActionPayload(patches=rollback_patches, commit_message="must rollback"),
            )
    finally:
        index_lock.unlink(missing_ok=True)

    assert crlf_note.read_bytes() == orig_bytes
    assert not (wiki / "20-Inbox" / "created-then-rolled-back.md").exists()


@pytest.mark.asyncio
async def test_approval_metadata_tamper_reentrant_lock_expired_reject_and_safe_revise(
    tmp_path: Path,
) -> None:
    wiki = _init_git_repo(tmp_path / "PersonalWiki")
    (wiki / "20-Inbox").mkdir()
    log_dir = tmp_path / "PersonalLog"
    home = tmp_path / ".praxis"
    home.mkdir()
    log_store = LogStore(log_dir, TZ, deny_patterns=DEFAULT_DENY_PATTERNS)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )
    now = datetime(2026, 12, 8, 15, 0, tzinfo=TZ)

    # 1. Tampering immutable metadata (`tainted` / `preview`) raises ApprovalTamperedError
    t_meta = queue.enqueue(
        action_payload=HostCmdActionPayload(
            script_name="s", resolved_argv=["echo", "1"], cwd=str(tmp_path)
        ),
        preview="safe preview",
        reason="test",
        tainted=True,
        now=now,
    )
    queue.register_executor("host_cmd", lambda _t: "ok")
    raw = json.loads(queue.approvals_path.read_text(encoding="utf-8"))
    raw[0]["tainted"] = False
    queue.approvals_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ApprovalTamperedError):
        queue.approve(t_meta.approval_id, now=now + timedelta(minutes=1))

    # 2. Re-entrant approve while executor is running raises ApprovalStateError (in-flight claim)
    t_lock = queue.enqueue(
        action_payload=HostCmdActionPayload(
            script_name="s2", resolved_argv=["echo", "2"], cwd=str(tmp_path)
        ),
        preview="p2",
        reason="test lock",
        tainted=False,
        now=now,
    )
    nested_error: list[Exception] = []

    def _reentrant_exec(ticket: ApprovalTicket) -> str:
        try:
            queue.approve(ticket.approval_id, now=now)
        except Exception as exc:
            nested_error.append(exc)
        return "done"

    queue.register_executor("host_cmd", _reentrant_exec)
    done_ticket, _ = queue.approve(t_lock.approval_id, now=now)
    assert done_ticket.status == "executed"
    assert len(nested_error) == 1 and isinstance(nested_error[0], ApprovalStateError)

    # 3. Rejecting expired ticket transitions to expired & raises ApprovalExpiredError
    t_exp = queue.enqueue(
        action_payload=HostCmdActionPayload(
            script_name="s3", resolved_argv=["echo", "3"], cwd=str(tmp_path)
        ),
        preview="p3",
        reason="exp",
        tainted=False,
        now=now,
        ttl_hours=1,
    )
    with pytest.raises(ApprovalExpiredError):
        queue.reject(t_exp.approval_id, now=now + timedelta(hours=2))
    assert queue.get(t_exp.approval_id).status == "expired"

    # 4. revise_ticket failing sensitive guard leaves original ticket safely pending
    cfg = PraxisConfig(paths=PathsConfig(wiki_dir=wiki, log_dir=log_dir))
    distiller = Distiller(
        config=cfg,
        log_store=log_store,
        state_store=state_store,
        wiki_reader=WikiReader(wiki),
        approval_queue=queue,
        llm_client=_DummyLLM(),
    )
    t_wiki = queue.enqueue(
        action_payload=WikiPatchActionPayload(
            patches=[
                CompiledWikiPatch(
                    rel_path="20-Inbox/a.md",
                    op="create",
                    base_sha256=None,
                    new_content="---\ntype: note\nupdated: 2026-12-08\nsummary: a\n---\nhi\n",
                    unified_diff="+hi\n",
                )
            ],
            commit_message="draft",
        ),
        preview="+hi",
        reason="draft",
        tainted=False,
        now=now,
    )
    with pytest.raises(SensitiveDataBlockedError):
        await distiller.revise_ticket(
            t_wiki.approval_id,
            instruction="写入密钥sk-proj-abcdefghijklmnopqrstuvwxyz123456",
            now=now + timedelta(minutes=1),
        )
    assert queue.get(t_wiki.approval_id).status == "pending"


# ---------------------------------------------------------------------------
# M4 Hardening Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_m4_large_json_line_streaming_backend_validation_and_committed_git_evidence(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 8, 16, 0, tzinfo=TZ)

    # 1. Backend x Sandbox compatibility validation (P0-8)
    with pytest.raises(ValidationError, match="worktree_native"):
        WorkerInvocation(
            task_id=new_ulid(now),
            mode="detached",
            backend="mimocode",
            sandbox_profile="tool_readonly",
            spec="bad combo",
        )
    with pytest.raises(ValidationError, match="tool_readonly"):
        WorkerInvocation(
            task_id=new_ulid(now),
            mode="detached",
            backend="inhouse_subagent",
            sandbox_profile="worktree_native",
            spec="bad combo",
        )

    # 2. >64 KiB single JSON line does NOT crash StreamReader (P0-7)
    log_dir = tmp_path / "PersonalLog"
    home = tmp_path / ".praxis"
    home.mkdir()
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=IndexDB(log_dir),
        state_store=StateStore(home / "active-state.yaml", home / "distill-queue.json"),
    )
    huge_script = (
        "import json\n"
        "payload = {'type': 'result', 'blob': 'A' * 130000, 'total_cost_usd': 0.25}\n"
        "print(json.dumps(payload), flush=True)\n"
    )
    res = await run_external_detached(
        task_id=new_ulid(now),
        argv=[sys.executable, "-c", huge_script],
        cwd=tmp_path,
        env={},
        transcript_path=log_store.transcripts_dir / "huge.log",
        transcript_ref="transcripts/huge.log",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=300, hard_ceiling_sec=600),
        timer=ActiveTimer(),
        approval_queue=queue,
        now_fn=lambda: now,
        initial_cost_usd=0.10,
    )
    assert res.outcome == "succeeded"
    assert res.cost_usd == pytest.approx(0.35)

    # 3. Worktree committed changes + untracked file excerpts + protected worktree cleanup
    repo = _init_git_repo(tmp_path / "target_repo")
    wt_root = tmp_path / "worktrees"
    tid = new_ulid(now)
    lease = prepare_worktree_native(
        target_repo=repo,
        worktrees_root=wt_root,
        task_id=tid,
        context_markdown="# ctx\n",
    )
    assert lease.base_sha != ""
    (lease.worktree_path / "README.md").write_text("# Updated\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(lease.worktree_path), "add", "README.md"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(lease.worktree_path), "commit", "-m", "worker commit"],
        check=True,
        capture_output=True,
    )
    (lease.worktree_path / "new_file.txt").write_text("hello untracked\n", encoding="utf-8")

    ev = collect_worktree_git_evidence(lease.worktree_path, base_sha=lease.base_sha)
    assert "README.md" in ev.changed_files
    assert "new_file.txt" in ev.changed_files
    assert "Updated" in ev.diff_excerpt
    assert "hello untracked" in ev.diff_excerpt

    # Protected worktree (paused checkpoint) is NOT removed; unprotected IS removed with its branch
    assert clean_worktrees(wt_root, force=True, protected_task_ids={tid}) == []
    assert lease.worktree_path.exists()
    assert clean_worktrees(wt_root, force=True) == [tid]
    branches = subprocess.run(
        ["git", "-C", str(repo), "branch", "--list", f"praxis/{tid}"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert branches.stdout.strip() == ""

    # 4. CheckpointStore.mark_resumable unlocks JIT-paused checkpoint
    cp_store = CheckpointStore(home / "paused-tasks.json")
    cp_tid = new_ulid(now)
    cp_store.save(
        PausedTaskCheckpoint(
            task_id=cp_tid,
            invocation=WorkerInvocation(
                task_id=cp_tid,
                mode="detached",
                backend="inhouse_subagent",
                sandbox_profile="tool_readonly",
                spec="jit task",
            ),
            elapsed_sec=5.0,
            approval_id=new_ulid(now),
            paused_at=now,
            pause_reason="jit_escalate",
            extended=False,
        )
    )
    assert cp_store.mark_resumable(cp_tid) is True
    assert cp_store.get(cp_tid).extended is True


@pytest.mark.asyncio
async def test_web_ssrf_cgnat_binary_and_host_bat_block(tmp_path: Path) -> None:
    # CGNAT / Alibaba metadata / IPv4-mapped IPv6 blocked
    for bad_url in (
        "http://100.64.0.1/internal",
        "http://100.100.100.200/latest/meta-data/",
        "http://[::ffff:127.0.0.1]/admin",
    ):
        with pytest.raises(SandboxError):
            validate_public_url(bad_url)

    def _handler(request: httpx.Request) -> httpx.Response:
        if "duckduckgo.com" in str(request.url):
            return httpx.Response(202, text="<html>challenge-form</html>")
        return httpx.Response(
            200,
            content=b"%PDF-1.7...",
            headers={"content-type": "application/pdf"},
        )

    web_sb = WebReadonlySandbox(
        transport=httpx.MockTransport(_handler),
        dns_resolver=lambda _h: ["93.184.216.34"],
    )
    ddg_out = await web_sb.web_search("test")
    assert "anti-bot" in ddg_out
    with pytest.raises(SandboxError, match="Disallowed binary"):
        await web_sb.fetch_url("https://example.org/file.pdf")

    # HostGatedSandbox blocks .bat/.cmd AND re-verifies host-scripts.toml at execution time
    scripts_toml = tmp_path / "host-scripts.toml"
    scripts_toml.write_text(
        """[scripts.bad_bat]
command = ["helper.bat", "{arg}"]
arg_patterns = { arg = "^[a-z]+$" }
require_approval = false

[scripts.safe_py]
command = ["python", "-c", "print('ok')"]
arg_patterns = {}
require_approval = true
""",
        encoding="utf-8",
    )
    log_dir = tmp_path / "PersonalLog"
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    queue = ApprovalQueue(
        approvals_path=tmp_path / "approvals.json",
        log_store=log_store,
        index_db=IndexDB(log_dir),
        state_store=StateStore(tmp_path / "state.yaml", tmp_path / "distill.json"),
    )
    host_sb = HostGatedSandbox(host_scripts_path=scripts_toml, approval_queue=queue)
    with pytest.raises(HostScriptError, match="disallowed batch wrapper"):
        host_sb.prepare_argv("bad_bat", {"arg": "abc"})

    # Script removed after approval must be refused by execute_host_cmd_payload
    payload = HostCmdActionPayload(
        script_name="removed_script",
        resolved_argv=["python", "-c", "print(1)"],
        cwd=str(tmp_path),
    )
    with pytest.raises(HostScriptError, match="no longer registered"):
        execute_host_cmd_payload(payload, host_scripts_path=scripts_toml)
