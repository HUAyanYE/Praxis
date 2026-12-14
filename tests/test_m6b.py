"""Tests for M6b: Proactive DecisionRecommender, Dynamic DecisionBoundary & Executor."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel
from rich.console import Console

from praxis.chat import ChatEngine, handle_chat_worker_command, print_startup_banner
from praxis.config import PathsConfig, PraxisConfig, WorkersConfig
from praxis.decisions import (
    DecisionBoundaryStore,
    DecisionExecutor,
    DecisionRecommender,
    DecisionStore,
)
from praxis.decisions.recommender import _DecisionBatchDraft  # pyright: ignore[reportPrivateUsage]
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.schemas.decision import DecisionOption
from praxis.schemas.signal import MetricRuleConfig, Signal, SourceConfig, SourcesRegistryConfig
from praxis.schemas.state import ActiveThread, ProjectionBatchOutput
from praxis.sources import SourcePipeline, SourceStateStore
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class _ScriptedDecisionLLM:
    def __init__(self, batches: list[dict[str, Any]]) -> None:
        self._batches = list(batches)
        self.calls: list[str] = []

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        self.calls.append(user_prompt)
        if response_model is ProjectionBatchOutput:
            parsed = response_model.model_validate({"ops": [], "skipped_log_ids": []})
        elif response_model is _DecisionBatchDraft:
            if not self._batches:
                parsed = response_model.model_validate({"cards": []})
            else:
                parsed = response_model.model_validate(self._batches.pop(0))
        else:
            raise AssertionError(f"Unexpected response_model: {response_model}")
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


def _make_m6b_runtime(
    tmp_path: Path,
    *,
    llm: _ScriptedDecisionLLM,
) -> tuple[
    Path,
    PraxisConfig,
    LogStore,
    IndexDB,
    WikiReader,
    StateStore,
    SourcePipeline,
    DecisionBoundaryStore,
    DecisionStore,
    DecisionRecommender,
    DecisionExecutor,
]:
    home = tmp_path / "praxis_home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    home.mkdir(parents=True, exist_ok=True)
    wiki_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (wiki_dir / "AGENTS.md").write_text("# Wiki\n", encoding="utf-8")
    (wiki_dir / "00-Me").mkdir(parents=True, exist_ok=True)
    (wiki_dir / "00-Me" / "principles.md").write_text(
        "# Principles\nProtect deep work and health.\n", encoding="utf-8"
    )

    cfg = PraxisConfig(
        paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir),
        workers=WorkersConfig(worktrees_root=tmp_path / "worktrees"),
    )
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")

    sources_cfg = SourcesRegistryConfig(
        sources={
            "watch_health": SourceConfig(
                adapter="push_only",
                trust="derived",
                default_action="log_only",
                metric_rules=[
                    MetricRuleConfig(metric="sleep_hours", op="lt", value=5.5, action="evaluate")
                ],
            ),
            "github_notifs": SourceConfig(
                adapter="push_only",
                trust="external_untrusted",
                default_action="evaluate",
            ),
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
    recommender = DecisionRecommender(
        config=cfg,
        home=home,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        boundary_store=bstore,
        decision_store=dstore,
        llm_client=llm,
    )
    executor = DecisionExecutor(
        config=cfg,
        home=home,
        log_store=log_store,
        index_db=index_db,
        decision_store=dstore,
        boundary_store=bstore,
    )
    return (
        home,
        cfg,
        log_store,
        index_db,
        wiki_reader,
        state_store,
        pipeline,
        bstore,
        dstore,
        recommender,
        executor,
    )


@pytest.mark.asyncio
async def test_zero_llm_fast_exit_and_focus_mode_firewall(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 9, 0, tzinfo=TZ)
    llm = _ScriptedDecisionLLM([])
    _, _, _, _, _, _, pipeline, bstore, _, recommender, _ = _make_m6b_runtime(tmp_path, llm=llm)

    # 1. No signals, no stalled tasks -> 0 LLM calls
    res0 = await recommender.recommend(now=now)
    assert res0.llm_invoked is False
    assert res0.cards_created == []
    assert len(llm.calls) == 0

    # 2. Ingest a non-urgent evaluate signal while focus_mode is ON -> 0 LLM, cursor preserved!
    bstore.set_focus_mode(True, now=now, duration_minutes=60)
    ing = pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="sleep-1",
            ts=now + timedelta(minutes=1),
            trust="derived",
            category="health",
            title="Low sleep",
            summary="Only 4.7h sleep",
            metrics={"sleep_hours": 4.7},
        ),
        now=now + timedelta(minutes=1),
        from_push=True,
    )
    assert ing.action == "evaluate"

    res_focus = await recommender.recommend(now=now + timedelta(minutes=2))
    assert res_focus.llm_invoked is False
    assert "Focus mode active" in (res_focus.skipped_reason or "")
    assert bstore.load().last_evaluated_event_id is None  # Deferred, NOT lost!


@pytest.mark.asyncio
async def test_cross_source_recommend_taint_dispatch_and_auto_mute(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 10, 0, tzinfo=TZ)
    llm = _ScriptedDecisionLLM([])
    (
        _,
        cfg,
        log_store,
        index_db,
        wiki_reader,
        state_store,
        pipeline,
        bstore,
        dstore,
        recommender,
        executor,
    ) = _make_m6b_runtime(tmp_path, llm=llm)

    # Seed L1 active thread to verify cross-source synthesis
    l1 = state_store.load_state(now=now)
    l1 = l1.model_copy(
        update={
            "active_threads": [
                ActiveThread(
                    id="thr_m6_arch",
                    title="Praxis M6 Architecture",
                    status="active",
                    state="Building Source and Decision planes",
                    next_action="Implement Source and Decision planes",
                    last_touched=date(2026, 12, 14),
                    source_logs=[new_ulid(now)],
                )
            ]
        }
    )
    state_store.save_state(l1)

    # Ingest 1 derived health signal + 1 external_untrusted GitHub signal
    ing_watch = pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="sleep-low-1",
            ts=now,
            trust="derived",
            category="health",
            title="Poor recovery",
            summary="4.4h sleep two nights in a row",
            metrics={"sleep_hours": 4.4},
        ),
        now=now,
        from_push=True,
    )
    ing_gh = pipeline.ingest_signal(
        Signal(
            source_id="github_notifs",
            external_id="gh-issue-99",
            ts=now + timedelta(minutes=1),
            trust="external_untrusted",
            category="repo_activity",
            title="Critical crash report on main",
            summary="User reported crash in IndexDB migration",
            tags=["bug"],
        ),
        now=now + timedelta(minutes=1),
        from_push=True,
    )
    assert ing_watch.event_id and ing_gh.event_id

    # B1: Recommender isolates clean_group and untrusted_group into SEPARATE LLM calls!
    # Pass 1: clean_group (watch_health derived signal)
    llm._batches.append(  # pyright: ignore[reportPrivateUsage]
        {
            "cards": [
                {
                    "dedup_key": "llm-invented-key-ignored",
                    "title": "Rebalance today's workload after 4.4h sleep",
                    "necessity_trigger": "cross_source_conflict",
                    "why_now": "Watch shows 4.4h sleep while heavy M6 refactor is active.",
                    "cost_of_inaction": "High error rate and burnout.",
                    "urgency": "normal",
                    "evidence_ids": [ing_watch.event_id],
                    "options": [
                        DecisionOption(
                            key="A",
                            label="Focus on low-risk tests only",
                            consequence="Preserves recovery.",
                            recommended=True,
                            action_kind="update_l1",
                        ).model_dump(),
                        DecisionOption(
                            key="B",
                            label="Continue as planned",
                            consequence="Higher fatigue risk.",
                            action_kind="manual_only",
                        ).model_dump(),
                    ],
                },
                {
                    "dedup_key": "fake:ungrounded",
                    "title": "Hallucinated card",
                    "necessity_trigger": "deadline_window",
                    "why_now": "Fake.",
                    "cost_of_inaction": "None.",
                    "evidence_ids": ["01FAKE00000000000000000000"],
                    "options": [
                        DecisionOption(
                            key="A", label="Do X", consequence="X"
                        ).model_dump(),
                        DecisionOption(
                            key="B", label="Do Y", consequence="Y"
                        ).model_dump(),
                    ],
                },
            ]
        }
    )
    # Pass 2: untrusted_group (github_notifs external_untrusted signal)
    llm._batches.append(  # pyright: ignore[reportPrivateUsage]
        {
            "cards": [
                {
                    "dedup_key": "llm-invented-gh-key",
                    "title": "Investigate reported IndexDB crash",
                    "necessity_trigger": "state_inflection",
                    "why_now": "External issue hits active M6 branch.",
                    "cost_of_inaction": "Broken migration blocks next release.",
                    "urgency": "normal",
                    "evidence_ids": [ing_gh.event_id, "01HALLUCINATED000000000000"],
                    "options": [
                        DecisionOption(
                            key="A",
                            label="Dispatch isolated auditor",
                            consequence="Spawns read-only audit worker.",
                            recommended=True,
                            action_kind="dispatch_worker",
                            action_args={"spec": "Audit IndexDB schema v2 migration"},
                        ).model_dump(),
                        DecisionOption(
                            key="B",
                            label="Defer until tomorrow",
                            consequence="24h cooldown.",
                            action_kind="defer",
                        ).model_dump(),
                    ],
                },
            ]
        }
    )

    rec = await recommender.recommend(now=now + timedelta(minutes=2))
    assert rec.llm_invoked is True
    assert len(llm.calls) == 2  # Isolated clean pass + untrusted pass!
    assert ing_gh.event_id not in llm.calls[0]  # Untrusted text NEVER enters clean pass!
    assert len(rec.cards_created) == 2  # Hallucinated 3rd card dropped!
    assert len(rec.warnings) == 1

    by_dk = {c.dedup_key: c for c in rec.cards_created}
    gh_card = by_dk["sig:github_notifs:gh-issue-99"]
    health_card = by_dk["sig:watch_health:sleep-low-1"]
    assert gh_card.tainted is True  # External GitHub signal propagated taint!
    assert gh_card.evidence_ids == [ing_gh.event_id]  # Hallucinated ID stripped!
    assert health_card.tainted is False

    # H1: commit_dispatch=False prepares DispatchPlan WITHOUT mutating card to accepted yet!
    exec_preview = executor.respond(
        gh_card.decision_id,
        "A",
        now=now + timedelta(minutes=3),
        commit_dispatch=False,
    )
    assert exec_preview.outcome == "plan_ready"
    assert exec_preview.dispatch_plan is not None
    assert dstore.get(gh_card.decision_id).status == "pending"

    # Committing after owner confirmation marks accepted & logs WAL
    exec_committed = executor.commit_accepted(
        gh_card.decision_id,
        "A",
        now=now + timedelta(minutes=3, seconds=10),
    )
    assert exec_committed.outcome == "executed"
    assert dstore.get(gh_card.decision_id).status == "accepted"

    # Dismissing health_card twice consecutively auto-mutes `watch_health:health`!
    exec_d1 = executor.respond(health_card.decision_id, "dismiss", now=now + timedelta(minutes=4))
    assert exec_d1.outcome == "dismissed"
    assert exec_d1.auto_muted_keys == []

    # Second health signal -> second card -> 2nd consecutive dismissal triggers auto-mute!
    ing_watch2 = pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="sleep-low-2",
            ts=now + timedelta(hours=24),
            trust="derived",
            category="health",
            title="Another short sleep",
            summary="4.8h sleep",
            metrics={"sleep_hours": 4.8},
        ),
        now=now + timedelta(hours=24),
        from_push=True,
    )
    assert ing_watch2.event_id
    llm._batches.append(  # pyright: ignore[reportPrivateUsage]
        {
            "cards": [
                {
                    "dedup_key": "health:low-sleep-2",
                    "title": "Short sleep again",
                    "necessity_trigger": "cross_source_conflict",
                    "why_now": "4.8h sleep.",
                    "cost_of_inaction": "Fatigue.",
                    "evidence_ids": [ing_watch2.event_id],
                    "options": [
                        DecisionOption(key="A", label="Rest", consequence="Rest").model_dump(),
                        DecisionOption(key="B", label="Push", consequence="Tired").model_dump(),
                    ],
                }
            ]
        }
    )
    rec2 = await recommender.recommend(now=now + timedelta(hours=24, minutes=1))
    assert len(rec2.cards_created) == 1
    exec_d2 = executor.respond(
        rec2.cards_created[0].decision_id,
        "dismiss",
        now=now + timedelta(hours=24, minutes=2),
    )
    assert exec_d2.outcome == "muted"
    assert "watch_health:health" in exec_d2.auto_muted_keys
    assert bstore.is_pattern_muted("watch_health:health", now=now + timedelta(hours=25))

    # Third health signal while muted -> 0 LLM calls!
    pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="sleep-low-3",
            ts=now + timedelta(hours=48),
            trust="derived",
            category="health",
            title="Short sleep 3",
            summary="4.9h sleep",
            metrics={"sleep_hours": 4.9},
        ),
        now=now + timedelta(hours=48),
        from_push=True,
    )
    calls_before = len(llm.calls)
    rec3 = await recommender.recommend(now=now + timedelta(hours=48, minutes=1))
    assert rec3.llm_invoked is False
    assert len(llm.calls) == calls_before

    # Unmute restores eligibility & chat commands work cleanly
    bstore.unmute("watch_health:health", now=now + timedelta(hours=49))
    assert not bstore.is_pattern_muted("watch_health:health", now=now + timedelta(hours=49))

    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
        decision_recommender=recommender,
        decision_executor=executor,
        now_fn=lambda: now + timedelta(hours=49),
    )
    console = Console(record=True)
    print_startup_banner(engine, console)
    assert await handle_chat_worker_command(engine, console, "/dnd on 30") is True
    assert bstore.is_focus_active(now=now + timedelta(hours=49, minutes=5)) is True
    assert await handle_chat_worker_command(engine, console, "/dnd off") is True
    assert bstore.is_focus_active(now=now + timedelta(hours=49, minutes=6)) is False


@pytest.mark.asyncio
async def test_m6b_security_hardening_b2_h2_m1_and_expiry(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from praxis.decisions.executor import DecisionStateError
    from praxis.schemas.decision import DecisionCard

    # M1: Markup-injection option key is rejected at schema validation
    with pytest.raises(ValidationError):
        DecisionOption(key="A][red", label="Bad", consequence="Bad")

    now = datetime(2026, 12, 14, 12, 0, tzinfo=TZ)
    llm = _ScriptedDecisionLLM([])
    _, _, _, _, _, state_store, _, bstore, dstore, recommender, executor = _make_m6b_runtime(
        tmp_path, llm=llm
    )

    # B2: Sensitive host path / non-git repo in dispatch_worker option is hard-rejected!
    bad_card = DecisionCard(
        decision_id=new_ulid(now),
        created_at=now,
        expires_at=now + timedelta(hours=24),
        title="Injected repo path test",
        necessity_trigger="state_inflection",
        why_now="Test B2",
        cost_of_inaction="None",
        dedup_key="test:b2",
        tainted=True,
        options=[
            DecisionOption(
                key="A",
                label="Touch home ssh",
                consequence="Should fail",
                action_kind="dispatch_worker",
                action_args={"spec": "read secrets", "repo": str(Path.home() / ".ssh")},
            ),
            DecisionOption(key="B", label="Ignore", consequence="Safe"),
        ],
    )
    dstore.add_cards([bad_card], now=now)
    with pytest.raises(ValueError, match="Blocked sensitive host directory"):
        executor.respond(bad_card.decision_id, "A", now=now + timedelta(minutes=1))
    assert dstore.get(bad_card.decision_id).status == "pending"

    # Expired card transitions to expired and raises DecisionStateError
    with pytest.raises(DecisionStateError, match="expired"):
        executor.respond(bad_card.decision_id, "B", now=now + timedelta(hours=25))
    assert dstore.get(bad_card.decision_id).status == "expired"

    # H2: Stale L1 thread dismissed once -> 24h cooldown blocks immediate re-trigger (0 LLM!)
    l1 = state_store.load_state(now=now)
    l1 = l1.model_copy(
        update={
            "active_threads": [
                ActiveThread(
                    id="thr_stale_1",
                    title="Stale Project",
                    status="blocked",
                    state="Waiting",
                    next_action="Unblock",
                    last_touched=date(2026, 11, 20),
                    source_logs=[new_ulid(now)],
                )
            ]
        }
    )
    state_store.save_state(l1)
    llm._batches.append(  # pyright: ignore[reportPrivateUsage]
        {
            "cards": [
                {
                    "dedup_key": "ignored-by-kernel",
                    "title": "Unblock stale project",
                    "necessity_trigger": "deadline_window",
                    "why_now": "Untouched for 13 days.",
                    "cost_of_inaction": "Project rots.",
                    "evidence_ids": ["thr_stale_1"],
                    "options": [
                        DecisionOption(key="A", label="Revive", consequence="Work").model_dump(),
                        DecisionOption(key="B", label="Archive", consequence="Close").model_dump(),
                    ],
                }
            ]
        }
    )
    r1 = await recommender.recommend(now=now)
    assert len(r1.cards_created) == 1
    assert r1.cards_created[0].dedup_key == "l1:thr_stale_1"
    executor.respond(r1.cards_created[0].decision_id, "dismiss", now=now + timedelta(minutes=1))

    # Immediate re-run 5 minutes later -> cooldown filters it out with 0 LLM calls!
    calls_before = len(llm.calls)
    r2 = await recommender.recommend(now=now + timedelta(minutes=5))
    assert r2.llm_invoked is False
    assert len(llm.calls) == calls_before
    assert bstore.unmute("nonexistent:pattern", now=now) is False
