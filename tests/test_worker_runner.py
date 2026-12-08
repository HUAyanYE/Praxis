"""Tests for ActiveTimer, dual-mode WorkerRunner, Exit Hook, and bottlenecks (cases #19 - #22)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import BaseModel

from praxis.chat import ChatEngine
from praxis.config import (
    ExternalBackendConfig,
    LLMConfig,
    LLMProviderConfig,
    PathsConfig,
    PraxisConfig,
    WorkersConfig,
)
from praxis.errors import WorkerError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.leases import CapabilityLeaseStore
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage, ToolCall
from praxis.memory.projector import Projector
from praxis.schemas.approval import (
    ApprovalTicket,
    BudgetExtendActionPayload,
    JitEscalateActionPayload,
)
from praxis.schemas.log import LogEvent, WorkerOutcomePayload
from praxis.schemas.state import ProjectionBatchOutput, UpsertThreadOp
from praxis.schemas.telemetry import RunMetric, TelemetryStore
from praxis.schemas.worker import WorkerBudget, WorkerInvocation
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.bottlenecks import analyze_bottlenecks
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.external_cli import parse_external_cli_cost_usd
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import ActiveTimer
from praxis.workers.web import WebReadonlySandbox

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.t = initial

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class FakeWorkerLLM:
    def __init__(
        self,
        *,
        chat_turns: list[ChatTurnResult] | None = None,
        json_responses: list[dict[str, Any]] | None = None,
        on_chat_turn: Callable[[], None] | None = None,
    ) -> None:
        self._chat_turns = list(chat_turns or [])
        self._json_responses = list(json_responses or [])
        self._on_chat_turn = on_chat_turn

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        if self._json_responses:
            raw = self._json_responses.pop(0)
            parsed = response_model.model_validate(raw)
        elif response_model is ProjectionBatchOutput:
            parsed = response_model.model_validate({"ops": [], "skipped_log_ids": []})
        else:
            parsed = response_model.model_validate(
                {"summary": "Synthesized exit hook summary", "artifacts": ["app.py"]}
            )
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
        if self._on_chat_turn is not None:
            self._on_chat_turn()
        if self._chat_turns:
            return self._chat_turns.pop(0)
        return ChatTurnResult(content="Audit complete: found 1 edge case.", usage=LLMUsage())


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "app.py").write_text("x = 1\n", encoding="utf-8")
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


def _build_env(
    tmp_path: Path,
    *,
    backends: dict[str, ExternalBackendConfig] | None = None,
) -> tuple[
    PraxisConfig,
    LogStore,
    IndexDB,
    WikiReader,
    StateStore,
    ApprovalQueue,
    TelemetryStore,
    Path,
]:
    wiki_dir = tmp_path / "PersonalWiki"
    (wiki_dir / "00-Me").mkdir(parents=True)
    (wiki_dir / "AGENTS.md").write_text("# Map\n", encoding="utf-8")
    (wiki_dir / "00-Me" / "principles.md").write_text("# Principles\n", encoding="utf-8")
    log_dir = tmp_path / "PersonalLog"
    home = tmp_path / ".praxis"
    home.mkdir(parents=True)

    workers_cfg = WorkersConfig(
        worktrees_root=home / "worktrees",
        zero_progress_checks=3,
        zero_progress_interval_sec=1,
        backends=backends or {},
    )
    cfg = PraxisConfig(
        paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir),
        workers=workers_cfg,
    )
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )
    telemetry_store = TelemetryStore(home / "telemetry" / "runs.jsonl")
    roles_dir = home / "roles"
    return cfg, log_store, index_db, wiki_reader, state_store, queue, telemetry_store, roles_dir


def test_active_timer_excludes_suspended_approval_wait() -> None:
    clock = FakeClock(1000.0)
    timer = ActiveTimer(clock=clock)

    timer.start()
    clock.advance(42.5)
    timer.pause()

    # Wait 600 seconds for human approval -> must NOT count toward active_sec
    clock.advance(600.0)
    assert timer.elapsed() == pytest.approx(42.5)

    timer.resume()
    clock.advance(17.5)
    timer.pause()
    assert timer.elapsed() == pytest.approx(60.0)


@pytest.mark.asyncio
async def test_detached_zero_progress_loop_abort_and_soft_pause_resume(tmp_path: Path) -> None:
    # 1. Detached subprocess looping with identical output and no file changes -> aborted_loop
    loop_script = (
        "import time, sys\n"
        "for _ in range(30):\n"
        "    print('stuck...', flush=True)\n"
        "    time.sleep(0.05)\n"
    )
    backends = {
        "py_looper": ExternalBackendConfig(
            executable=sys.executable,
            detached_args=["-c", loop_script],
            interactive_args=["-c", "print('ok')"],
            env_keys=[],
        )
    }
    cfg, log_store, index_db, wiki_reader, state_store, queue, telemetry, roles_dir = _build_env(
        tmp_path, backends=backends
    )
    repo = _init_git_repo(tmp_path / "loop_repo")
    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    llm = FakeWorkerLLM()
    projector = Projector(cfg, log_store, state_store, llm)
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry,
        llm_client=llm,
        projector=projector,
        roles_dir=roles_dir,
        now_fn=lambda: now,
    )

    loop_inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        backend="py_looper",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Simulate stuck worker",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=300, hard_ceiling_sec=600),
    )
    loop_ret = await runner.run(
        loop_inv,
        zero_progress_interval_sec=0.05,
        poll_interval_sec=0.02,
        run_projector=False,
    )
    assert loop_ret.status == "aborted_loop"
    assert loop_ret.worktree_path is not None and loop_ret.worktree_path.is_dir()
    assert loop_ret.transcript_ref is not None
    assert (log_store.log_dir / loop_ret.transcript_ref).is_file()

    # 2. In-house sub-agent hitting soft_pause -> BudgetExtend approved -> resumes cleanly
    clock = FakeClock(500.0)
    queue.register_executor(
        "budget_extend",
        lambda t: f"extended +{t.action_payload.add_soft_sec}s"  # type: ignore[union-attr]
        if isinstance(t.action_payload, BudgetExtendActionPayload)
        else "invalid",
    )

    # First turn takes 35s (>= soft_pause_sec=30), triggers tool call -> next round pauses
    def _tick() -> None:
        clock.advance(35.0)

    pause_llm = FakeWorkerLLM(
        chat_turns=[
            ChatTurnResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="read_wiki",
                        arguments_json='{"rel_path":"AGENTS.md"}',
                    )
                ],
                usage=LLMUsage(),
            ),
            ChatTurnResult(content="Completed after budget extension.", usage=LLMUsage()),
        ],
        on_chat_turn=_tick,
    )
    pause_runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry,
        llm_client=pause_llm,
        projector=projector,
        roles_dir=roles_dir,
        now_fn=lambda: now + timedelta(minutes=1),
        clock_fn=clock,
    )

    approved_tickets: list[str] = []

    async def _approve_after_wait(ticket: ApprovalTicket) -> int | None:
        # Simulate 500s of human thinking while paused (must NOT count in active_sec)
        clock.advance(500.0)
        queue.approve(ticket.approval_id, now=now + timedelta(minutes=10))
        approved_tickets.append(ticket.approval_id)
        assert isinstance(ticket.action_payload, BudgetExtendActionPayload)
        return ticket.action_payload.add_soft_sec

    inhouse_inv = WorkerInvocation(
        task_id=new_ulid(now + timedelta(seconds=10)),
        mode="detached",
        role_profile="roles/red-team.md",
        backend="inhouse_subagent",
        sandbox_profile="tool_readonly",
        spec="Audit architecture",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=30, hard_ceiling_sec=300),
    )
    resumed_ret = await pause_runner.run(
        inhouse_inv,
        on_soft_pause=_approve_after_wait,
        run_projector=False,
    )
    assert resumed_ret.status == "succeeded"
    assert len(approved_tickets) == 1
    # Active time is 35s + 35s = 70s, NOT 570s (500s approval wait excluded)
    assert resumed_ret.active_sec == pytest.approx(70.0)
    metrics = telemetry.read_range(now - timedelta(hours=1), now + timedelta(hours=1))
    inhouse_metric = next(m for m in metrics if m.task_id == inhouse_inv.task_id)
    assert inhouse_metric.outcome == "paused_resumed"


@pytest.mark.asyncio
async def test_interactive_attached_exit_hook_splits_trust_writes_telemetry_and_projects_l1(
    tmp_path: Path,
) -> None:
    backends = {
        "claude": ExternalBackendConfig(
            executable="claude",
            detached_args=["-p", "{prompt}"],
            interactive_args=["{prompt}"],
            env_keys=[],
        )
    }
    cfg, log_store, index_db, wiki_reader, state_store, queue, telemetry, roles_dir = _build_env(
        tmp_path, backends=backends
    )
    repo = _init_git_repo(tmp_path / "praxis_demo")
    now = datetime(2026, 12, 8, 11, 0, tzinfo=TZ)

    def _fake_foreground_cli(
        argv: list[str],
        *,
        cwd: str,
        env: dict[str, str],
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        # Simulate user + external CLI editing app.py inside the isolated worktree
        wt_app = Path(cwd) / "app.py"
        wt_app.write_text("x = 42  # fixed by interactive session\n", encoding="utf-8")
        return subprocess.CompletedProcess(args=argv, returncode=0)

    class _ProjectingFakeLLM(FakeWorkerLLM):
        async def complete_json(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            response_model: type[T],
            temperature: float = 0.0,
        ) -> LLMResult[T]:
            if response_model is ProjectionBatchOutput:
                # Extract first ULID from user_prompt to produce a valid UpsertThreadOp
                events = log_store.read_after(None)
                owner_ev = next(e for e in events if e.kind == "human_note")
                out = ProjectionBatchOutput(
                    ops=[
                        UpsertThreadOp(
                            id="thr_demo_fix",
                            title="Demo app fix",
                            status="active",
                            state="Updated x=42 in isolated worktree",
                            next_action="Merge praxis branch into master",
                            source_log_id=owner_ev.id,
                        )
                    ]
                )
                parsed = response_model.model_validate(out.model_dump())
                return LLMResult(parsed=parsed, raw_text=parsed.model_dump_json(), usage=LLMUsage())
            return await super().complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                temperature=temperature,
            )

    llm = _ProjectingFakeLLM(
        json_responses=[{"summary": "Updated app.py x=42 in worktree.", "artifacts": ["app.py"]}]
    )
    projector = Projector(cfg, log_store, state_store, llm)
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry,
        llm_client=llm,
        projector=projector,
        roles_dir=roles_dir,
        now_fn=lambda: now,
        interactive_runner=_fake_foreground_cli,
    )

    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="interactive_attached",
        backend="claude",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Fix x value in app.py",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=300, hard_ceiling_sec=3600),
    )
    ret = await runner.run(
        inv,
        owner_note_provider=lambda: "Confirmed x=42 solves overflow.",
        run_projector=True,
    )
    assert ret.status == "succeeded"
    # Main repo stayed untouched (worktree isolation!)
    assert (repo / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    # Verify leading-space git status (" M app.py") did NOT chop first char to "pp.py"
    assert ret.artifacts == ["app.py"]

    # PersonalLog split owner human_note vs derived worker_outcome
    all_events = list(log_store.iter_all())
    owner_notes = [e for e in all_events if e.kind == "human_note" and e.trust == "owner"]
    worker_outcomes = [e for e in all_events if e.kind == "worker_outcome"]
    assert len(owner_notes) == 1
    assert "Confirmed x=42 solves overflow." in owner_notes[0].model_dump_json()
    assert len(worker_outcomes) == 1
    assert isinstance(worker_outcomes[0].payload, WorkerOutcomePayload)
    assert worker_outcomes[0].payload.repo == "praxis_demo"
    assert worker_outcomes[0].payload.artifacts == ["app.py"]

    # Telemetry written independently
    metrics = telemetry.read_range(now - timedelta(minutes=5), now + timedelta(minutes=5))
    assert len(metrics) == 1
    assert metrics[0].task_id == inv.task_id
    assert metrics[0].outcome == "succeeded"

    # L1 automatically updated by Projector
    l1 = state_store.load_state(now=now)
    assert any(t.id == "thr_demo_fix" for t in l1.active_threads)


def test_analyze_bottlenecks_identifies_top3_s_overruns_and_aborted_loops(tmp_path: Path) -> None:
    log_dir = tmp_path / "PersonalLog"
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    telemetry = TelemetryStore(tmp_path / "runs.jsonl")
    now = datetime(2026, 12, 8, 12, 0, tzinfo=TZ)

    rows = [
        ("S", 420.0, 0.40, "succeeded", "Small task took way longer than expected"),
        ("M", 950.0, 2.50, "succeeded", "Large refactor"),
        ("L", 1800.0, 4.10, "aborted_loop", "Stuck in failing test loop"),
        ("S", 120.0, 0.15, "succeeded", "Quick fix"),
    ]
    ids: list[str] = []
    for idx, (tier, sec, cost, outcome, summary) in enumerate(rows):
        ts = now - timedelta(hours=idx + 1)
        tid = new_ulid(ts)
        ids.append(tid)
        telemetry.append(
            RunMetric(
                task_id=tid,
                ts=ts,
                backend="claude",
                model="claude",
                est_tier=tier,  # type: ignore[arg-type]
                active_sec=sec,
                cost_usd=cost,
                outcome=outcome,  # type: ignore[arg-type]
            )
        )
        log_store.append(
            LogEvent(
                id=new_ulid(ts),
                ts=ts,
                kind="worker_outcome",
                trust="external_untrusted",
                payload=WorkerOutcomePayload(
                    task_id=tid,
                    backend="claude",
                    status="aborted_loop" if outcome == "aborted_loop" else "succeeded",
                    summary=summary,
                ),
            )
        )

    report = analyze_bottlenecks(
        telemetry_store=telemetry,
        log_store=log_store,
        now=now,
        days=7,
        small_soft_pause_sec=300,
        top_n=3,
    )
    assert report.total_runs == 4
    assert [e.task_id for e in report.top_by_active_sec] == [ids[2], ids[1], ids[0]]
    assert [e.task_id for e in report.top_by_cost_usd] == [ids[2], ids[1], ids[0]]
    assert len(report.small_tier_overruns) == 1
    assert report.small_tier_overruns[0].task_id == ids[0]
    assert "way longer" in report.small_tier_overruns[0].summary
    assert len(report.aborted_loops) == 1
    assert report.aborted_loops[0].task_id == ids[2]
    assert "failing test loop" in report.aborted_loops[0].summary


@pytest.mark.asyncio
async def test_jit_escalation_lease_lifecycle_and_cost_ceiling(tmp_path: Path) -> None:
    cfg_base, log_store, index_db, wiki_reader, state_store, queue, telemetry, roles_dir = (
        _build_env(tmp_path)
    )
    cfg = cfg_base.model_copy(
        update={
            "llm": LLMConfig(
                default=LLMProviderConfig(
                    input_cost_per_1m_usd=10.0,
                    output_cost_per_1m_usd=20.0,
                )
            )
        }
    )
    lease_store = CapabilityLeaseStore(tmp_path / ".praxis" / "leases.json")
    now = datetime(2026, 12, 8, 13, 0, tzinfo=TZ)

    def _exec_jit(ticket: ApprovalTicket) -> str:
        assert isinstance(ticket.action_payload, JitEscalateActionPayload)
        lease = lease_store.grant(
            task_id=ticket.action_payload.task_id,
            capability=ticket.action_payload.requested_capability,
            approval_id=ticket.approval_id,
            duration_sec=ticket.action_payload.duration_sec,
            now=now,
        )
        return f"lease={lease.lease_id}"

    queue.register_executor("jit_escalate", _exec_jit)

    def _mock_web(_req: httpx.Request) -> httpx.Response:
        html = (
            '<html><body><a class="result__a" href="https://example.org/doc">Doc</a>'
            '<a class="result__snippet">Verified fact</a></body></html>'
        )
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    web_sb = WebReadonlySandbox(
        transport=httpx.MockTransport(_mock_web),
        dns_resolver=lambda _h: ["93.184.216.34"],
    )

    clock = FakeClock(200.0)
    # Turn 1: tries web_search BEFORE escalation (must fail) -> Turn 2: calls request_capability
    # -> Turn 3: calls web_search AFTER lease granted -> Turn 4: finishes
    jit_llm = FakeWorkerLLM(
        chat_turns=[
            ChatTurnResult(
                content="",
                tool_calls=[
                    ToolCall(id="t1", name="web_search", arguments_json='{"query":"test"}')
                ],
                usage=LLMUsage(prompt_tokens=1000, completion_tokens=500),
            ),
            ChatTurnResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="t2",
                        name="request_capability",
                        arguments_json=(
                            '{"capability":"network_readonly",'
                            '"justification":"Need doc check","duration_sec":120}'
                        ),
                    )
                ],
                usage=LLMUsage(prompt_tokens=1000, completion_tokens=500),
            ),
            ChatTurnResult(
                content="",
                tool_calls=[
                    ToolCall(id="t3", name="web_search", arguments_json='{"query":"test"}')
                ],
                usage=LLMUsage(prompt_tokens=1000, completion_tokens=500),
            ),
            ChatTurnResult(
                content="Found verified fact from https://example.org/doc",
                usage=LLMUsage(prompt_tokens=1000, completion_tokens=500),
            ),
        ],
        on_chat_turn=lambda: clock.advance(2.0),
    )
    projector = Projector(cfg, log_store, state_store, jit_llm)
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry,
        llm_client=jit_llm,
        projector=projector,
        roles_dir=roles_dir,
        lease_store=lease_store,
        web_sandbox=web_sb,
        now_fn=lambda: now,
        clock_fn=clock,
    )

    async def _approve_jit(ticket: ApprovalTicket) -> bool:
        clock.advance(120.0)  # Human wait excluded from active_sec
        queue.approve(ticket.approval_id, now=now)
        return True

    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        role_profile="roles/red-team.md",
        backend="inhouse_subagent",
        sandbox_profile="tool_readonly",
        spec="Verify doc",
        budget=WorkerBudget(
            est_tier="S",
            soft_pause_sec=300,
            hard_ceiling_usd=5.0,
            hard_ceiling_sec=600,
        ),
    )
    ret = await runner.run(inv, on_jit_escalate=_approve_jit, run_projector=False)
    assert ret.status == "succeeded"
    assert ret.trust == "external_untrusted"  # Tainted once network_readonly used
    assert ret.active_sec == pytest.approx(8.0)  # 4 turns * 2s; 120s approval wait excluded
    assert ret.cost_usd == pytest.approx(0.08)  # 4 * (1000*10 + 500*20) / 1e6
    # Lease revoked immediately upon worker exit
    assert not lease_store.has_active_lease(
        task_id=inv.task_id, capability="network_readonly", now=now
    )

    # Also verify external CLI JSON cost parsing (Claude total_cost_usd + MiMo/OpenCode step_finish)
    assert parse_external_cli_cost_usd('{"type":"result","total_cost_usd":1.37}\n') == 1.37
    mimo_jsonl = (
        '{"type":"step_finish","part":{"type":"step-finish","cost":0.004312}}\n'
        '{"type":"step_finish","part":{"type":"step-finish","cost":0.000130}}\n'
    )
    assert parse_external_cli_cost_usd(mimo_jsonl) == pytest.approx(0.004442)


@pytest.mark.asyncio
async def test_detached_soft_pause_checkpoint_approve_and_resume_same_worktree(
    tmp_path: Path,
) -> None:
    # Step 1 script sleeps until paused; Step 2 (resumed) writes marker file and exits 0
    script = (
        "import pathlib, time\n"
        "p = pathlib.Path('step.txt')\n"
        "if p.exists():\n"
        "    p.write_text('resumed_done\\n', encoding='utf-8')\n"
        "    print('{\"total_cost_usd\": 0.42}', flush=True)\n"
        "else:\n"
        "    p.write_text('checkpoint_1\\n', encoding='utf-8')\n"
        "    for _ in range(40):\n"
        "        time.sleep(0.05)\n"
    )
    backends = {
        "py_stepper": ExternalBackendConfig(
            executable=sys.executable,
            detached_args=["-c", script],
            interactive_args=["-c", "print('ok')"],
            env_keys=[],
        )
    }
    cfg, log_store, index_db, wiki_reader, state_store, queue, telemetry, roles_dir = _build_env(
        tmp_path, backends=backends
    )
    cp_store = CheckpointStore(tmp_path / ".praxis" / "paused-tasks.json")
    now = datetime(2026, 12, 8, 14, 0, tzinfo=TZ)

    def _exec_extend(ticket: ApprovalTicket) -> str:
        assert isinstance(ticket.action_payload, BudgetExtendActionPayload)
        cp_store.apply_budget_extension(
            ticket.action_payload.task_id,
            add_soft_sec=ticket.action_payload.add_soft_sec,
            new_hard_ceiling_usd=ticket.action_payload.new_hard_ceiling_usd,
        )
        return "extended"

    queue.register_executor("budget_extend", _exec_extend)

    repo = _init_git_repo(tmp_path / "resume_repo")
    clock = FakeClock(1000.0)
    # Advance clock quickly on every call so first run hits soft_pause_sec=30 almost immediately
    tick_counter = [0]

    def _advancing_clock() -> float:
        tick_counter[0] += 1
        if tick_counter[0] <= 6:
            clock.advance(10.0)
        else:
            clock.advance(0.1)
        return clock.t

    llm = FakeWorkerLLM()
    projector = Projector(cfg, log_store, state_store, llm)
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry,
        llm_client=llm,
        projector=projector,
        roles_dir=roles_dir,
        checkpoint_store=cp_store,
        now_fn=lambda: now,
        clock_fn=_advancing_clock,
    )

    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        backend="py_stepper",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Multi-step edit",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=30, hard_ceiling_sec=600),
    )
    paused_ret = await runner.run(
        inv,
        zero_progress_interval_sec=999.0,
        poll_interval_sec=0.05,
        run_projector=False,
    )
    assert paused_ret.status == "paused"
    assert paused_ret.approval_id is not None
    assert paused_ret.worktree_path is not None

    # Resuming BEFORE approving budget_extend must fail
    with pytest.raises(WorkerError, match="awaiting budget_extend approval"):
        await runner.resume(inv.task_id, run_projector=False)

    # Approve budget_extend -> updates checkpoint -> resume reuses exact same worktree
    queue.approve(paused_ret.approval_id, now=now + timedelta(minutes=1))
    resumed_ret = await runner.resume(
        inv.task_id,
        zero_progress_interval_sec=999.0,
        poll_interval_sec=0.05,
        run_projector=False,
    )
    assert resumed_ret.status == "succeeded"
    assert resumed_ret.worktree_path is not None
    assert resumed_ret.worktree_path == paused_ret.worktree_path
    assert (resumed_ret.worktree_path / "step.txt").read_text(encoding="utf-8") == "resumed_done\n"
    assert resumed_ret.cost_usd == pytest.approx(0.42)
    metrics = telemetry.read_range(now - timedelta(hours=1), now + timedelta(hours=1))
    assert any(m.task_id == inv.task_id and m.outcome == "paused_resumed" for m in metrics)


@pytest.mark.asyncio
async def test_chat_engine_delegates_web_research_without_leaking_00me_and_marks_tainted(
    tmp_path: Path,
) -> None:
    cfg, log_store, index_db, wiki_reader, state_store, queue, telemetry, roles_dir = _build_env(
        tmp_path
    )
    (cfg.paths.wiki_dir / "00-Me" / "profile.md").write_text("PRIVATE_ID_9999", encoding="utf-8")
    now = datetime(2026, 12, 8, 15, 0, tzinfo=TZ)

    captured_worker_prompts: list[str] = []

    class _CapturingLLM(FakeWorkerLLM):
        async def chat_turn(
            self,
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float = 0.3,
            on_text_delta: Callable[[str], None] | None = None,
            on_reasoning_delta: Callable[[str], None] | None = None,
        ) -> ChatTurnResult:
            sys_msg = str(messages[0].get("content") or "")
            if "Web Researcher" in sys_msg:
                captured_worker_prompts.append(sys_msg)
                return ChatTurnResult(
                    content="UCAS 2025 score line is 310 (https://yz.ucas.ac.cn).",
                    usage=LLMUsage(),
                )
            return await super().chat_turn(messages=messages, tools=tools, temperature=temperature)

    llm = _CapturingLLM(
        chat_turns=[
            ChatTurnResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="w1",
                        name="web_research",
                        arguments_json='{"query": "UCAS 2025 automation score line"}',
                    )
                ],
                usage=LLMUsage(),
            ),
            ChatTurnResult(content="Based on UCAS site, score line is 310.", usage=LLMUsage()),
        ]
    )
    projector = Projector(cfg, log_store, state_store, llm)
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry,
        llm_client=llm,
        projector=projector,
        roles_dir=roles_dir,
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
    assert not engine.taint.tainted
    reply = await engine.send_user_message("查一下国科大2025复试线")
    assert "310" in reply
    assert engine.taint.tainted is True
    assert len(captured_worker_prompts) == 1
    assert "PRIVATE_ID_9999" not in captured_worker_prompts[0]
