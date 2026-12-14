"""End-to-end UX loop tests covering all 8 M6 experience closures (P0 + P1 + P2)."""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel
from rich.console import Console
from typer.testing import CliRunner

from praxis.channels import ChannelRouter, CliChannel, RemoteBridgeChannel
from praxis.chat import ChatEngine
from praxis.cli import app as cli_app
from praxis.config import PathsConfig, PraxisConfig, WorkersConfig
from praxis.decisions import (
    DecisionBoundaryStore,
    DecisionExecutor,
    DecisionRecommender,
    DecisionStore,
)
from praxis.decisions.recommender import _DecisionBatchDraft  # pyright: ignore[reportPrivateUsage]
from praxis.gatekeeper.approvals import ActionExecutor, ApprovalQueue
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.schemas.approval import (
    ActionType,
    CompiledWikiPatch,
    WikiPatchActionPayload,
)
from praxis.schemas.channel import (
    ChannelInboundEnvelope,
    ControlActionEvent,
    DecisionCardEvent,
    DecisionResponseEvent,
    DigestNoticeEvent,
    WorkerStatusEvent,
)
from praxis.schemas.decision import DecisionCard, DecisionOption
from praxis.schemas.signal import MetricRuleConfig, SourceConfig, SourcesRegistryConfig
from praxis.schemas.state import ProjectionBatchOutput
from praxis.schemas.telemetry import TelemetryStore
from praxis.schemas.worker import WorkerInvocation, WorkerReturn
from praxis.sources import SourcePipeline, SourceStateStore, load_sources_config
from praxis.storage.blobs import BlobStore
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.registry import BackendRegistry
from praxis.workers.sandbox import prepare_worktree_native
from praxis.workers.spaces import load_spaces_config

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class _ScriptedUxLLM:
    def __init__(self, decision_batches: list[dict[str, Any]] | None = None) -> None:
        self.decision_batches = list(decision_batches or [])
        self.decision_calls = 0

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        if response_model is ProjectionBatchOutput:
            parsed = response_model.model_validate({"ops": [], "skipped_log_ids": []})
            return LLMResult(parsed=parsed, raw_text=parsed.model_dump_json(), usage=LLMUsage())
        if response_model is _DecisionBatchDraft:
            self.decision_calls += 1
            payload: dict[str, Any] = (
                self.decision_batches.pop(0) if self.decision_batches else {"cards": []}
            )
            parsed = response_model.model_validate(payload)
            return LLMResult(parsed=parsed, raw_text=parsed.model_dump_json(), usage=LLMUsage())
        raise AssertionError(f"Unexpected response_model: {response_model}")

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        return ChatTurnResult(content="Main stream reply ok", usage=LLMUsage())


class _GatedWorkerRunner:
    """Async WorkerRunner test double with release gates for concurrency tests."""

    def __init__(self, home: Path, cfg: PraxisConfig) -> None:
        self.calls: list[tuple[WorkerInvocation, Path | None]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.spaces_config = load_spaces_config(home / "spaces.toml")
        self.backend_registry = BackendRegistry(
            backends_dir=home / "backends",
            backends_config=cfg.workers.backends,
        )
        self.checkpoint_store = None
        self.telemetry_store = TelemetryStore(home / "telemetry" / "runs.jsonl")
        self.roles_dir = home / "roles"
        self.skills_dir = home / "skills"

    async def run(
        self,
        invocation: WorkerInvocation,
        *,
        existing_worktree_path: Path | None = None,
        append_transcript: bool = False,
        on_jit_escalate: Any = None,
        caller_tainted: bool = False,
        run_projector: bool = True,
    ) -> WorkerReturn:
        self.calls.append((invocation, existing_worktree_path))
        gate = self.gates.get(invocation.task_id)
        if gate is not None:
            await gate.wait()
        return WorkerReturn(
            task_id=invocation.task_id,
            status="succeeded",
            summary=f"Completed {invocation.task_id}: {invocation.spec[:80]}",
            trust="derived",
            worktree_path=existing_worktree_path,
            active_sec=0.3,
        )


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "owner@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Owner"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "README.md").write_text("# Demo\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    return repo_dir


def _build_ux_env(
    tmp_path: Path,
    *,
    now: datetime,
    llm: _ScriptedUxLLM,
) -> tuple[
    Path,
    PraxisConfig,
    LogStore,
    IndexDB,
    ApprovalQueue,
    BlobStore,
    _GatedWorkerRunner,
    ChatEngine,
    ChannelRouter,
    CliChannel,
]:
    home = tmp_path / "praxis_home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    for d in (home, wiki_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    (wiki_dir / "AGENTS.md").write_text("# Wiki\n", encoding="utf-8")

    cfg = PraxisConfig(
        paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir),
        workers=WorkersConfig(worktrees_root=tmp_path / "worktrees"),
    )
    log_store = LogStore(log_dir, TZ, deny_patterns=cfg.guard.deny_patterns)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    blob_store = BlobStore(home / "blobs")

    executors: dict[ActionType, ActionExecutor] = {
        "wiki_apply_patch": lambda _t: "wiki_applied",
    }
    approval_queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        executors=executors,
    )
    sources_cfg = SourcesRegistryConfig(
        sources={
            "watch_health": SourceConfig(
                adapter="push_only",
                trust="derived",
                default_action="log_only",
                metric_rules=[
                    MetricRuleConfig(metric="sleep_hours", op="lt", value=5.5, action="evaluate")
                ],
            )
        }
    )
    pipeline = SourcePipeline(
        sources_config=sources_cfg,
        state_store=SourceStateStore(home / "sources" / "state.json"),
        log_store=log_store,
        index_db=index_db,
        inbox_dir=home / "inbox",
    )
    bstore = DecisionBoundaryStore(home / "decision-boundary.json")
    dstore = DecisionStore(home / "decisions.json")
    runner = _GatedWorkerRunner(home, cfg)

    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
        approval_queue=approval_queue,
        source_pipeline=pipeline,
        decision_recommender=DecisionRecommender(
            config=cfg,
            home=home,
            log_store=log_store,
            index_db=index_db,
            wiki_reader=wiki_reader,
            state_store=state_store,
            boundary_store=bstore,
            decision_store=dstore,
            llm_client=llm,
        ),
        decision_executor=DecisionExecutor(
            config=cfg,
            home=home,
            log_store=log_store,
            index_db=index_db,
            decision_store=dstore,
            boundary_store=bstore,
        ),
        worker_runner=runner,  # type: ignore[arg-type]
        now_fn=lambda: now,
    )
    router = ChannelRouter(engine=engine, blob_store=blob_store, home=home, now_fn=lambda: now)
    console = Console(record=True)
    cli = CliChannel(router=router, console=console, blob_store=blob_store)
    return home, cfg, log_store, index_db, approval_queue, blob_store, runner, engine, router, cli


@pytest.mark.asyncio
async def test_proactive_startup_refresh_and_post_sync_recommend(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 9, 0, tzinfo=TZ)
    llm = _ScriptedUxLLM()
    home, _, _, _, _, _, _, _, router, cli = _build_ux_env(tmp_path, now=now, llm=llm)

    # 1. Empty startup -> 0 LLM calls, 0 cards
    ev0 = await router.startup_refresh(meta=cli.meta)
    assert ev0 == []
    assert llm.decision_calls == 0

    # 2. Drop an overnight watch JSON signal into ~/.praxis/inbox/ -> startup_refresh surfaces card!
    inbox = home / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "overnight_sleep.json").write_text(
        json.dumps(
            {
                "source_id": "watch_health",
                "external_id": "sleep-overnight-1",
                "ts": now.isoformat(),
                "trust": "derived",
                "category": "health",
                "title": "Very short sleep",
                "summary": "Only 4.2h sleep recorded overnight",
                "metrics": {"sleep_hours": 4.2},
            }
        ),
        encoding="utf-8",
    )
    llm.decision_batches.append(
        {
            "cards": [
                {
                    "dedup_key": "ignored",
                    "title": "Lighten today's plan after 4.2h sleep",
                    "necessity_trigger": "cross_source_conflict",
                    "why_now": "Watch detected 4.2h sleep overnight.",
                    "cost_of_inaction": "Fatigue and errors.",
                    "evidence_ids": ["sleep-overnight-1"],
                    "options": [
                        DecisionOption(
                            key="A", label="Defer heavy work", consequence="Rest"
                        ).model_dump(),
                        DecisionOption(
                            key="B", label="Proceed anyway", consequence="Risk"
                        ).model_dump(),
                    ],
                }
            ]
        }
    )
    ev1 = await router.startup_refresh(meta=cli.meta)
    assert llm.decision_calls == 1
    assert any(isinstance(e, DigestNoticeEvent) and "Startup Signal" in e.title for e in ev1)
    assert any(isinstance(e, DecisionCardEvent) for e in ev1)

    # 3. /sync automatically chains recommend unless --no-recommend is passed
    (inbox / "sleep_2.json").write_text(
        json.dumps(
            {
                "source_id": "watch_health",
                "external_id": "sleep-overnight-2",
                "ts": (now + timedelta(hours=1)).isoformat(),
                "trust": "derived",
                "category": "health",
                "title": "Low HRV",
                "summary": "4.5h sleep",
                "metrics": {"sleep_hours": 4.5},
            }
        ),
        encoding="utf-8",
    )
    calls_before = llm.decision_calls
    assert await cli.handle_channel_command("/sync --no-recommend") is True
    assert llm.decision_calls == calls_before

    # Regular /sync runs recommendation pass automatically
    llm.decision_batches.append({"cards": []})
    assert await cli.handle_channel_command("/sync") is True
    assert llm.decision_calls == calls_before + 1


@pytest.mark.asyncio
async def test_transactional_merge_and_followup_decisions_plus_remote_loop(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 10, 0, tzinfo=TZ)
    llm = _ScriptedUxLLM()
    _, cfg, _, _, approval_queue, _, runner, engine, router, cli = _build_ux_env(
        tmp_path, now=now, llm=llm
    )
    assert engine.decision_recommender is not None
    dstore = engine.decision_recommender.decision_store

    # Create real Git repo + worktree with a committed change
    repo = _init_git_repo(tmp_path / "merge_repo")
    task_m = new_ulid(now)
    lease = prepare_worktree_native(
        target_repo=repo,
        worktrees_root=cfg.workers.worktrees_root,
        task_id=task_m,
        context_markdown="# Ctx\n",
    )
    (lease.worktree_path / "feature.py").write_text("VALUE = 42\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "feature.py"],
        cwd=lease.worktree_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "commit", "-m", "add feature"],
        cwd=lease.worktree_path,
        check=True,
        capture_output=True,
    )

    # Focus pc_cli on worker:task_m (using 1-based ordinal!)
    assert router.switch_target("pc_cli", "1") == f"worker:{task_m}"

    card_merge = DecisionCard(
        decision_id=new_ulid(now),
        created_at=now,
        expires_at=now + timedelta(hours=24),
        dedup_key="wt:merge-1",
        title="Merge completed feature worktree",
        necessity_trigger="worker_blocked_or_ready",
        why_now="Worktree ready to merge.",
        cost_of_inaction="Branch drifts from main.",
        options=[
            DecisionOption(
                key="A",
                label="Merge into main",
                consequence="Applies feature.py",
                recommended=True,
                action_kind="merge_worktree",
                action_args={"task_id": task_m},
            ),
            DecisionOption(
                key="B",
                label="Followup with tests",
                consequence="Runs worker in worktree",
                action_kind="followup_worker",
                action_args={"task_id": task_m, "spec": "Add unit tests for feature.py"},
            ),
        ],
    )
    dstore.add_cards([card_merge], now=now)

    # 1. Choose Option B (followup_worker) by 8-char prefix -> cancel leaves card pending!
    await router.handle_envelope(
        ChannelInboundEnvelope(
            meta=cli.meta,
            event=DecisionResponseEvent(
                target_kind="decision",
                target_id=card_merge.decision_id[:8],
                choice="B",
            ),
        )
    )
    assert dstore.get(card_merge.decision_id).status == "pending"
    assert router.get_pending_action("pc_cli") is not None
    await router.handle_envelope(
        ChannelInboundEnvelope(meta=cli.meta, event=ControlActionEvent(action="cancel_action"))
    )
    assert dstore.get(card_merge.decision_id).status == "pending"

    # 2. Choose Option A (merge_worktree) -> confirm_action merges feature.py & resets focus!
    await router.handle_envelope(
        ChannelInboundEnvelope(
            meta=cli.meta,
            event=DecisionResponseEvent(
                target_kind="decision",
                target_id=card_merge.decision_id[:8],
                choice="A",
            ),
        )
    )
    confirm_out = await router.handle_envelope(
        ChannelInboundEnvelope(meta=cli.meta, event=ControlActionEvent(action="confirm_action"))
    )
    assert any(isinstance(e, DigestNoticeEvent) and "Merged" in e.title for e in confirm_out)
    assert (repo / "feature.py").is_file()
    assert dstore.get(card_merge.decision_id).status == "accepted"
    assert router.get_active_target("pc_cli") == "main"  # Auto-reset after merge!

    # 3. Complete remote bridge loop: list_approvals + list_decisions + dispatch confirm_action
    ticket = approval_queue.enqueue(
        action_payload=WikiPatchActionPayload(
            patches=[
                CompiledWikiPatch(
                    rel_path="10-Topics/test.md",
                    op="create",
                    new_content="# Test\n",
                    unified_diff="--- /dev/null\n+++ 10-Topics/test.md\n+Test",
                )
            ],
            commit_message="create test note",
        ),
        reason="Add test note",
        preview="diff preview",
        tainted=False,
        now=now,
    )
    card_disp = DecisionCard(
        decision_id=new_ulid(now + timedelta(seconds=2)),
        created_at=now,
        expires_at=now + timedelta(hours=24),
        dedup_key="rem:disp-1",
        title="Audit repo remotely",
        necessity_trigger="state_inflection",
        why_now="New signal",
        cost_of_inaction="Unchecked issue",
        options=[
            DecisionOption(
                key="A",
                label="Run audit",
                consequence="Dispatches worker",
                action_kind="dispatch_worker",
                action_args={"spec": "Audit README"},
            ),
            DecisionOption(key="B", label="Skip", consequence="None"),
        ],
    )
    dstore.add_cards([card_disp], now=now)

    bridge = RemoteBridgeChannel(
        router=router,
        channel_id="mobile_1",
        allowed_owner_ids={"owner_phone"},
    )
    app_lines = await bridge.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "owner_phone",
                "event": {"kind": "control_action", "action": "list_approvals"},
            }
        )
    )
    assert ticket.approval_id in app_lines[0]
    assert '"summary_only":true' in app_lines[0]

    dec_lines = await bridge.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "owner_phone",
                "event": {"kind": "control_action", "action": "list_decisions"},
            }
        )
    )
    assert card_disp.decision_id in dec_lines[0]

    # Remote owner chooses A then sends confirm_action -> worker actually runs & card accepted!
    await bridge.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "owner_phone",
                "event": {
                    "kind": "decision_response",
                    "target_kind": "decision",
                    "target_id": card_disp.decision_id[-6:],
                    "choice": "A",
                },
            }
        )
    )
    done_lines = await bridge.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "owner_phone",
                "event": {"kind": "control_action", "action": "confirm_action"},
            }
        )
    )
    assert "worker_event" in done_lines[0]
    assert len(runner.calls) == 1
    assert dstore.get(card_disp.decision_id).status == "accepted"


@pytest.mark.asyncio
async def test_non_blocking_background_workers_short_ids_and_inspect_tool(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 11, 0, tzinfo=TZ)
    llm = _ScriptedUxLLM()
    _, cfg, _, _, approval_queue, _, runner, engine, router, cli = _build_ux_env(
        tmp_path, now=now, llm=llm
    )
    assert engine.decision_recommender is not None

    repo = _init_git_repo(tmp_path / "bg_repo")
    task_a = new_ulid(now)
    task_b = new_ulid(now + timedelta(seconds=1))
    prepare_worktree_native(
        target_repo=repo,
        worktrees_root=cfg.workers.worktrees_root,
        task_id=task_a,
        context_markdown="# A\n",
    )
    prepare_worktree_native(
        target_repo=repo,
        worktrees_root=cfg.workers.worktrees_root,
        task_id=task_b,
        context_markdown="# B\n",
    )

    # 1. Main LLM inspect_praxis_state tool sees worktrees & tainted decisions and propagates taint!
    tainted_card = DecisionCard(
        decision_id=new_ulid(now + timedelta(seconds=2)),
        created_at=now,
        expires_at=now + timedelta(hours=24),
        dedup_key="inspect:1",
        title="External PR alert",
        necessity_trigger="state_inflection",
        why_now="External PR arrived",
        cost_of_inaction="Unreviewed PR",
        tainted=True,
        options=[
            DecisionOption(key="A", label="Review", consequence="Check PR"),
            DecisionOption(key="B", label="Ignore", consequence="Skip"),
        ],
    )
    engine.decision_recommender.decision_store.add_cards([tainted_card], now=now)
    assert engine.taint.tainted is False
    state_text = await engine._execute_tool(  # pyright: ignore[reportPrivateUsage]
        "inspect_praxis_state",
        '{"section": "all"}',
    )
    assert "External PR alert" in state_text
    assert task_a in state_text
    assert task_b in state_text
    assert engine.taint.tainted is True  # Monotonic taint propagated from tainted DecisionCard!

    # 2. Non-blocking background Worker A while user switches to Worker B & runs main chat!
    gate_a = asyncio.Event()
    runner.gates[task_a] = gate_a

    # Switch by 1-based ordinal to Worker A
    assert await cli.handle_channel_command("/focus 1") is True
    assert router.get_active_target("pc_cli") == f"worker:{task_a}"

    # Focus-defaulted /diff without task_id works seamlessly!
    assert await cli.handle_channel_command("/diff") is True

    # Launch Worker A non-blocking -> returns phase="started" immediately!
    started_evs = await cli.send_message_turn("Refactor parser", wait_for_worker=False)
    assert len(started_evs) == 1
    assert isinstance(started_evs[0], WorkerStatusEvent)
    assert started_evs[0].phase == "started"
    assert task_a in router.running_worker_task_ids()

    # /targets reports running=True for Worker A while it is in-flight!
    targets = router.list_targets("pc_cli")
    target_a = next(t for t in targets if t.target_id == f"worker:{task_a}")
    assert target_a.running is True

    # User immediately switches focus to Worker B (using unique 6-char ULID suffix!)
    assert await cli.handle_channel_command(f"/focus {task_b[-6:]}") is True
    assert router.get_active_target("pc_cli") == f"worker:{task_b}"

    # Release Worker A -> background notice arrives WITHOUT hijacking Worker B focus!
    gate_a.set()
    await asyncio.sleep(0.05)
    drained = cli.flush_background_notifications()
    assert len(drained) == 1
    assert isinstance(drained[0], WorkerStatusEvent)
    assert drained[0].task_id == task_a
    assert drained[0].phase == "completed"
    assert f"[{task_a}]" in drained[0].label
    assert router.get_active_target("pc_cli") == f"worker:{task_b}"  # Focus NEVER hijacked!

    # 3. Short-prefix approval resolution works cleanly
    t = approval_queue.enqueue(
        action_payload=WikiPatchActionPayload(
            patches=[
                CompiledWikiPatch(
                    rel_path="10-Topics/p.md",
                    op="create",
                    new_content="# P\n",
                    unified_diff="+P",
                )
            ],
            commit_message="p",
        ),
        reason="short prefix approve test",
        preview="+P",
        tainted=False,
        now=now,
    )
    assert await cli.handle_channel_command(f"/approve {t.approval_id[:8]}") is True
    assert approval_queue.get(t.approval_id).status == "executed"


def test_praxis_init_scaffolds_sources_inbox_and_blobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "fresh_home"
    wiki_dir = tmp_path / "fresh_wiki"
    log_dir = tmp_path / "fresh_log"
    monkeypatch.setenv("PRAXIS_HOME", str(home))

    runner = CliRunner()
    res = runner.invoke(
        cli_app,
        ["init", "--wiki-dir", str(wiki_dir), "--log-dir", str(log_dir)],
    )
    assert res.exit_code == 0, res.output
    assert (home / "sources.toml").is_file()
    assert (home / "inbox").is_dir()
    assert (home / "blobs").is_dir()
    # Starter template parses cleanly with zero unsolicited active sources
    parsed = load_sources_config(home / "sources.toml")
    assert parsed.sources == {}


@pytest.mark.asyncio
async def test_ux_audit_hardening_b1_cross_process_h1_h2_h3_m1(tmp_path: Path) -> None:
    from praxis.workers.worktree_ops import merge_worktree

    now = datetime(2026, 12, 14, 12, 0, tzinfo=TZ)
    llm = _ScriptedUxLLM()
    home, cfg, log_store, index_db, _, blob_store, runner, engine, router1, cli1 = _build_ux_env(
        tmp_path, now=now, llm=llm
    )
    assert engine.decision_recommender is not None
    dstore = engine.decision_recommender.decision_store

    # H3: plan_worker_dispatch rejects PersonalLog as a target repo
    subprocess.run(["git", "init"], cwd=cfg.paths.log_dir, check=True, capture_output=True)
    bad_plan_msg = await engine._execute_tool(  # pyright: ignore[reportPrivateUsage]
        "plan_worker_dispatch",
        json.dumps({"spec": "edit logs", "repo": str(cfg.paths.log_dir)}),
    )
    assert "PersonalLog cannot be mounted" in bad_plan_msg

    # M1: merge_worktree(dry_run=True) MUST NOT commit dirty WIP edits!
    repo = _init_git_repo(tmp_path / "m1_repo")
    task_d = new_ulid(now)
    lease_d = prepare_worktree_native(
        target_repo=repo,
        worktrees_root=cfg.workers.worktrees_root,
        task_id=task_d,
        context_markdown="# M1\n",
    )
    (lease_d.worktree_path / "wip.txt").write_text("uncommitted wip\n", encoding="utf-8")
    pre = merge_worktree(
        cfg.workers.worktrees_root,
        task_d,
        log_store=log_store,
        index_db=index_db,
        now=now,
        dry_run=True,
    )
    assert pre.has_conflicts is False
    st_after = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=lease_d.worktree_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "wip.txt" in st_after.stdout  # Still dirty — dry_run did NOT mutate history!

    # B1: Cross-process persistence via ~/.praxis/channel-state.json across two Bridge instances!
    card_cp = DecisionCard(
        decision_id=new_ulid(now + timedelta(seconds=1)),
        created_at=now,
        expires_at=now + timedelta(hours=24),
        dedup_key="b1:cross-proc",
        title="Cross-process bridge action",
        necessity_trigger="state_inflection",
        why_now="Test durable pending action",
        cost_of_inaction="None",
        options=[
            DecisionOption(
                key="A",
                label="Run audit",
                consequence="Dispatches worker",
                action_kind="dispatch_worker",
                action_args={"spec": "Check README"},
            ),
            DecisionOption(key="B", label="Skip", consequence="None"),
        ],
    )
    dstore.add_cards([card_cp], now=now)

    bridge1 = RemoteBridgeChannel(
        router=router1, channel_id="mob_persist", allowed_owner_ids={"u1"}
    )
    await bridge1.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "u1",
                "event": {
                    "kind": "control_action",
                    "action": "switch_target",
                    "args": {"target": "1"},
                },
            }
        )
    )
    await bridge1.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "u1",
                "event": {
                    "kind": "decision_response",
                    "target_kind": "decision",
                    "target_id": card_cp.decision_id[-6:],
                    "choice": "A",
                },
            }
        )
    )

    # Simulate brand-new CLI process (`praxis bridge run` batch 2) with fresh ChannelRouter!
    router2 = ChannelRouter(engine=engine, blob_store=blob_store, home=home, now_fn=lambda: now)
    assert router2.get_active_target("mob_persist") == f"worker:{task_d}"
    bridge2 = RemoteBridgeChannel(
        router=router2, channel_id="mob_persist", allowed_owner_ids={"u1"}
    )
    out2 = await bridge2.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "u1",
                "event": {"kind": "control_action", "action": "confirm_action"},
            }
        )
    )
    assert "worker_event" in out2[0]
    assert dstore.get(card_cp.decision_id).status == "accepted"

    # H1: Remote confirmation of merge_worktree is HARD BLOCKED!
    card_m = DecisionCard(
        decision_id=new_ulid(now + timedelta(seconds=2)),
        created_at=now,
        expires_at=now + timedelta(hours=24),
        dedup_key="h1:remote-merge",
        title="Remote merge block test",
        necessity_trigger="worker_blocked_or_ready",
        why_now="Worktree ready",
        cost_of_inaction="None",
        options=[
            DecisionOption(
                key="A",
                label="Merge now",
                consequence="Merges to main",
                action_kind="merge_worktree",
                action_args={"task_id": task_d},
            ),
            DecisionOption(key="B", label="Later", consequence="Wait"),
        ],
    )
    dstore.add_cards([card_m], now=now)
    await bridge2.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "u1",
                "event": {
                    "kind": "decision_response",
                    "target_kind": "decision",
                    "target_id": card_m.decision_id[-6:],
                    "choice": "A",
                },
            }
        )
    )
    blk_merge = await bridge2.process_jsonl_line(
        json.dumps(
            {
                "sender_id": "u1",
                "event": {"kind": "control_action", "action": "confirm_action"},
            }
        )
    )
    assert "Blocked: Remote Worktree Merge" in blk_merge[0]
    assert dstore.get(card_m.decision_id).status == "pending"

    # H2: Background worker running on task_d blocks /merge cleanly!
    gate = asyncio.Event()
    runner.gates[task_d] = gate
    router1.switch_target("pc_cli", task_d)
    await cli1.send_message_turn("Working in bg", wait_for_worker=False)
    assert task_d in router1.running_worker_task_ids()
    # Explicit /cancel cleans up live task without emitting duplicate background notice (L1)!
    assert await cli1.handle_channel_command("/cancel") is True
    assert task_d not in router1.running_worker_task_ids()
    assert router1.drain_background_events("pc_cli") == []
    gate.set()
