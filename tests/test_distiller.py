"""Tests for two-stage L2 -> L3 Distiller, belief conflicts, directory splitting, and taint."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel
from rich.console import Console

from praxis.chat import (
    ChatEngine,
    handle_chat_approval_command,
    handle_chat_distill_command,
    handle_unknown_slash_command,
    print_startup_banner,
)
from praxis.config import PathsConfig, PraxisConfig
from praxis.gatekeeper.approvals import ActionExecutor, ApprovalQueue
from praxis.gatekeeper.wiki_patcher import apply_patch_payload
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.distiller import (
    BeliefConflict,
    Distiller,
    DistillStageAOutput,
    DistillStageBOutput,
)
from praxis.memory.projector import Projector
from praxis.schemas.approval import (
    ActionType,
    ApprovalTicket,
    WikiAppendSectionOp,
    WikiCreateFileOp,
    WikiPatchActionPayload,
    WikiReplaceBlockOp,
)
from praxis.schemas.log import ExternalEventPayload, HumanNotePayload, LogEvent
from praxis.schemas.state import DistillCandidate
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class SequenceFakeLLM:
    """Offline fake LLMClientProtocol returning a queued sequence of structured outputs."""

    def __init__(self, responses: list[BaseModel]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        self.calls.append((response_model.__name__, user_prompt))
        item = self._responses.pop(0)
        parsed = response_model.model_validate(item.model_dump())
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


def _setup_env(
    tmp_path: Path,
) -> tuple[PraxisConfig, LogStore, IndexDB, WikiReader, StateStore, ApprovalQueue]:
    wiki_dir = tmp_path / "PersonalWiki"
    log_dir = tmp_path / "PersonalLog"
    home = tmp_path / ".praxis"
    home.mkdir(parents=True)
    (wiki_dir / "00-Me").mkdir(parents=True)
    (wiki_dir / "10-Topics" / "agent").mkdir(parents=True)
    (wiki_dir / "20-Inbox").mkdir(parents=True)

    (wiki_dir / "AGENTS.md").write_text("# Map\n- 10-Topics/agent/_index.md\n", encoding="utf-8")
    (wiki_dir / "00-Me" / "profile.md").write_text("# Profile\nEngineer\n", encoding="utf-8")
    (wiki_dir / "00-Me" / "principles.md").write_text(
        "---\ntype: principles\nupdated: 2026-12-07\nsummary: Core\n---\n\n"
        "- Prefer simple deterministic mechanisms.\n",
        encoding="utf-8",
    )
    (wiki_dir / "10-Topics" / "agent" / "_index.md").write_text(
        "---\ntype: topic-index\nupdated: 2026-12-07\nsummary: Agent\n---\n\n"
        "Old claim: LLM should emit raw line-numbered diffs.\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "-C", str(wiki_dir), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(wiki_dir), "config", "user.email", "praxis@local.test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(wiki_dir), "config", "user.name", "Praxis Test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "-C", str(wiki_dir), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(wiki_dir), "commit", "-m", "init wiki"],
        check=True,
        capture_output=True,
    )

    cfg = PraxisConfig(paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir))
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")

    def _exec_wiki(ticket: ApprovalTicket) -> str:
        assert isinstance(ticket.action_payload, WikiPatchActionPayload)
        return apply_patch_payload(wiki_dir, ticket.action_payload)

    executors: dict[ActionType, ActionExecutor] = {"wiki_apply_patch": _exec_wiki}
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        executors=executors,
    )
    return cfg, log_store, index_db, wiki_reader, state_store, queue


@pytest.mark.asyncio
async def test_distill_two_stage_splits_tickets_validates_conflicts_and_consumes_queue(
    tmp_path: Path,
) -> None:
    cfg, log_store, index_db, wiki_reader, state_store, queue = _setup_env(tmp_path)
    now = datetime(2026, 12, 7, 14, 0, tzinfo=TZ)

    ev = LogEvent(
        id=new_ulid(now - timedelta(hours=1)),
        ts=now - timedelta(hours=1),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(
            text="Structured edit ops compiled with difflib beat raw LLM diffs."
        ),
    )
    log_store.append(ev)
    index_db.upsert(ev)

    cand = DistillCandidate(
        candidate_id=new_ulid(now - timedelta(minutes=30)),
        created_at=now - timedelta(minutes=30),
        origin_kind="closed_thread",
        origin_id="thr_patcher",
        title_or_question="Wiki Patcher Design",
        resolution="Use 4 edit ops + difflib + base_sha256 optimistic lock.",
        source_logs=[ev.id],
    )
    state_store.append_distill_candidates([cand])

    stage_a = DistillStageAOutput(
        wiki_paths_to_read=[
            "10-Topics/agent/_index.md",
            "00-Me/principles.md",
            "10-Topics/nonexistent/ghost.md",  # must be filtered out safely
        ],
        focus_summary="Update agent patcher design and principles.",
    )
    stage_b = DistillStageBOutput(
        wiki_edits=[
            WikiReplaceBlockOp(
                rel_path="10-Topics/agent/_index.md",
                target_exact="Old claim: LLM should emit raw line-numbered diffs.",
                replacement=(
                    "Verified: LLM emits 4 edit ops compiled deterministically via difflib."
                ),
            ),
            WikiAppendSectionOp(
                rel_path="00-Me/principles.md",
                content="- Never trust LLM-generated line numbers in diffs.",
            ),
        ],
        belief_conflicts=[
            BeliefConflict(
                wiki_rel_path="10-Topics/agent/_index.md",
                old_claim_excerpt="LLM should emit raw line-numbered diffs.",
                new_evidence_log_id=ev.id,
                conflict_explanation="Raw LLM diffs frequently fail context/hunk alignment.",
                suggested_direction="Replace with structured edit ops + difflib.",
            ),
            BeliefConflict(
                wiki_rel_path="10-Topics/agent/_index.md",
                old_claim_excerpt="Hallucinated claim",
                new_evidence_log_id="01ZZZZZZZZZZZZZZZZZZZZZZZZ",  # NOT in input batch
                conflict_explanation="Should be dropped by deterministic validator.",
                suggested_direction="Drop me",
            ),
        ],
        commit_message="chore(distill): patcher lessons",
    )

    llm = SequenceFakeLLM([stage_a, stage_b])
    distiller = Distiller(
        config=cfg,
        log_store=log_store,
        state_store=state_store,
        wiki_reader=wiki_reader,
        approval_queue=queue,
        llm_client=llm,
    )

    orig_topic = (cfg.paths.wiki_dir / "10-Topics" / "agent" / "_index.md").read_text(
        encoding="utf-8"
    )
    orig_principles = (cfg.paths.wiki_dir / "00-Me" / "principles.md").read_text(encoding="utf-8")

    res = await distiller.run_distill(now=now, days=7)

    # 1. Never directly mutates PersonalWiki
    assert (cfg.paths.wiki_dir / "10-Topics" / "agent" / "_index.md").read_text(
        encoding="utf-8"
    ) == orig_topic
    assert (cfg.paths.wiki_dir / "00-Me" / "principles.md").read_text(
        encoding="utf-8"
    ) == orig_principles

    # 2. Only existing Stage A files were read
    assert res.wiki_files_read == ["10-Topics/agent/_index.md", "00-Me/principles.md"]
    assert not res.tainted

    # 3. Hallucinated belief conflict dropped; real one kept
    assert len(res.belief_conflicts) == 1
    assert res.belief_conflicts[0].new_evidence_log_id == ev.id
    assert any("Hallucinated" in w or "hallucinated" in w for w in res.warnings)

    # 4. Split by directory: 00-Me vs 10-Topics/agent (2 separate tickets)
    assert len(res.tickets_created) == 2
    by_reason = {t.reason: t for t in res.tickets_created}
    topic_ticket = next(t for r, t in by_reason.items() if "10-Topics/agent" in r)
    me_ticket = next(t for r, t in by_reason.items() if "00-Me" in r)
    assert not topic_ticket.tainted
    assert not me_ticket.tainted

    # Distill candidate is NOT consumed yet before approval
    assert len(state_store.load_unconsumed_distill_candidates()) == 1

    # 5. Approve ONLY 10-Topics/agent ticket -> leaves 00-Me ticket pending
    executed_ticket, detail = queue.approve(
        topic_ticket.approval_id, now=now + timedelta(minutes=1)
    )
    assert executed_ticket.status == "executed"
    assert detail.startswith("git:")
    assert "4 edit ops" in (cfg.paths.wiki_dir / "10-Topics" / "agent" / "_index.md").read_text(
        encoding="utf-8"
    )
    assert (cfg.paths.wiki_dir / "00-Me" / "principles.md").read_text(
        encoding="utf-8"
    ) == orig_principles
    assert queue.get(me_ticket.approval_id).status == "pending"

    # 6. Candidate marked consumed after approval execution
    assert state_store.load_unconsumed_distill_candidates() == []
    all_cands = state_store.load_distill_queue()
    assert len(all_cands) == 1
    assert all_cands[0].consumed is True


@pytest.mark.asyncio
async def test_distill_taint_propagation_and_single_repair_and_chat_commands(
    tmp_path: Path,
) -> None:
    cfg, log_store, index_db, wiki_reader, state_store, queue = _setup_env(tmp_path)
    now = datetime(2026, 12, 7, 15, 0, tzinfo=TZ)

    # Untrusted external event enters PersonalLog
    untrusted_ev = LogEvent(
        id=new_ulid(now - timedelta(minutes=20)),
        ts=now - timedelta(minutes=20),
        kind="external_event",
        trust="external_untrusted",
        payload=ExternalEventPayload(
            origin="github_issue",
            summary="Someone suggested adding prompt injection guardrails.",
        ),
    )
    log_store.append(untrusted_ev)
    index_db.upsert(untrusted_ev)

    stage_a = DistillStageAOutput(
        wiki_paths_to_read=["10-Topics/agent/_index.md"],
        focus_summary="Evaluate external issue note.",
    )
    # First Stage B attempt has wrong target_exact -> triggers 1x auto-repair
    bad_stage_b = DistillStageBOutput(
        wiki_edits=[
            WikiReplaceBlockOp(
                rel_path="10-Topics/agent/_index.md",
                target_exact="THIS TEXT DOES NOT EXIST",
                replacement="Fixed",
            )
        ],
    )
    repaired_stage_b = DistillStageBOutput(
        wiki_edits=[
            WikiAppendSectionOp(
                rel_path="10-Topics/agent/_index.md",
                content="## External Note\nGuardrails must be deterministic.",
            )
        ],
    )

    llm = SequenceFakeLLM([stage_a, bad_stage_b, repaired_stage_b])
    distiller = Distiller(
        config=cfg,
        log_store=log_store,
        state_store=state_store,
        wiki_reader=wiki_reader,
        approval_queue=queue,
        llm_client=llm,
    )

    res = await distiller.run_distill(now=now, days=7)
    assert res.tainted is True
    assert len(res.tickets_created) == 1
    assert res.tickets_created[0].tainted is True
    assert "[TAINTED" in res.tickets_created[0].preview
    assert len(llm.calls) == 3  # Stage A + failed Stage B + 1x repair

    # Exercise in-chat approval commands (/approvals and /approve)
    projector = Projector(cfg, log_store, state_store, llm)
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=projector,
        approval_queue=queue,
        now_fn=lambda: now + timedelta(minutes=5),
    )
    buf_console = Console(record=True)
    tid = res.tickets_created[0].approval_id
    print_startup_banner(engine, buf_console)
    banner_out = buf_console.export_text()
    assert "待审票据: 1 张" in banner_out
    assert "TAINTED" in banner_out
    assert tid in banner_out

    assert handle_chat_approval_command(engine, buf_console, "/approvals")
    assert tid in buf_console.export_text()

    assert handle_chat_approval_command(engine, buf_console, f"/approve {tid}")
    assert queue.get(tid).status == "executed"

    # Unknown slash commands are intercepted locally and never forwarded to LLM
    assert handle_unknown_slash_command(buf_console, "/nonexistent_cmd") is True
    assert "未发送给 LLM" in buf_console.export_text()
    assert handle_unknown_slash_command(buf_console, "normal text") is False


@pytest.mark.asyncio
async def test_in_chat_distill_slash_command_enqueues_real_ticket(tmp_path: Path) -> None:
    cfg, log_store, index_db, wiki_reader, state_store, queue = _setup_env(tmp_path)
    now = datetime(2026, 12, 7, 16, 0, tzinfo=TZ)

    ev = LogEvent(
        id=new_ulid(now - timedelta(minutes=10)),
        ts=now - timedelta(minutes=10),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="Unverified single-shot method should incubate in 20-Inbox."),
    )
    log_store.append(ev)
    index_db.upsert(ev)

    stage_a = DistillStageAOutput(wiki_paths_to_read=[], focus_summary="Incubate in inbox")
    stage_b = DistillStageBOutput(
        wiki_edits=[
            WikiAppendSectionOp(
                rel_path="10-Topics/agent/_index.md",
                content="## Incubate Rule\nUnverified methods start in 20-Inbox/.",
            )
        ]
    )
    llm = SequenceFakeLLM([stage_a, stage_b])
    distiller = Distiller(
        config=cfg,
        log_store=log_store,
        state_store=state_store,
        wiki_reader=wiki_reader,
        approval_queue=queue,
        llm_client=llm,
    )
    projector = Projector(cfg, log_store, state_store, llm)
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=projector,
        approval_queue=queue,
        distiller=distiller,
        now_fn=lambda: now,
    )
    buf_console = Console(record=True)
    handled = await handle_chat_distill_command(engine, buf_console, "/distill 7")
    assert handled is True
    pending = queue.list_pending(now=now)
    assert len(pending) == 1
    assert "tickets=1" in buf_console.export_text()


@pytest.mark.asyncio
async def test_interactive_revise_supersedes_old_ticket_preserves_taint_and_enqueues_new(
    tmp_path: Path,
) -> None:
    cfg, log_store, index_db, wiki_reader, state_store, queue = _setup_env(tmp_path)
    now = datetime(2026, 12, 7, 17, 0, tzinfo=TZ)

    ev = LogEvent(
        id=new_ulid(now - timedelta(minutes=15)),
        ts=now - timedelta(minutes=15),
        kind="external_event",
        trust="external_untrusted",
        payload=ExternalEventPayload(origin="web", summary="Draft sprint framework idea."),
    )
    log_store.append(ev)
    index_db.upsert(ev)

    cand = DistillCandidate(
        candidate_id=new_ulid(now - timedelta(minutes=10)),
        created_at=now - timedelta(minutes=10),
        origin_kind="closed_thread",
        origin_id="thr_sprint",
        title_or_question="Sprint allocation",
        resolution="Drafted 3-step heuristic.",
        source_logs=[ev.id],
    )
    state_store.append_distill_candidates([cand])

    stage_a = DistillStageAOutput(wiki_paths_to_read=[], focus_summary="Sprint method")
    initial_b = DistillStageBOutput(
        wiki_edits=[
            WikiCreateFileOp(
                rel_path="10-Topics/execution/M-sprint.md",
                content=(
                    "---\ntype: method\nupdated: 2026-12-07\nsummary: Premature topic\n---\n"
                    "# Sprint\nPremature 10-Topics draft.\n"
                ),
            )
        ]
    )
    revised_b = DistillStageBOutput(
        wiki_edits=[
            WikiCreateFileOp(
                rel_path="20-Inbox/sprint-method.md",
                content=(
                    "---\ntype: inbox\nupdated: 2026-12-07\n"
                    "summary: Incubating sprint method\n---\n"
                    "# Sprint Method (Incubating)\nDowngraded to 20-Inbox per owner.\n"
                ),
            )
        ],
        commit_message="chore(inbox): incubate sprint method",
    )

    llm = SequenceFakeLLM([stage_a, initial_b, revised_b])
    distiller = Distiller(
        config=cfg,
        log_store=log_store,
        state_store=state_store,
        wiki_reader=wiki_reader,
        approval_queue=queue,
        llm_client=llm,
    )

    init_res = await distiller.run_distill(now=now, days=7)
    assert len(init_res.tickets_created) == 1
    old_id = init_res.tickets_created[0].approval_id
    assert init_res.tickets_created[0].tainted is True

    # Now interactively revise via chat command `/revise <id> <instruction>`
    projector = Projector(cfg, log_store, state_store, llm)
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=projector,
        approval_queue=queue,
        distiller=distiller,
        now_fn=lambda: now + timedelta(minutes=2),
    )
    buf_console = Console(record=True)
    handled = await handle_chat_distill_command(
        engine,
        buf_console,
        f"/revise {old_id} 别建 10-Topics，降级放进 20-Inbox 孵化",
    )
    assert handled is True

    # Old ticket superseded/rejected and owner feedback logged to PersonalLog
    assert queue.get(old_id).status == "rejected"
    assert any(
        e.kind == "human_note"
        and e.trust == "owner"
        and "降级放进 20-Inbox" in e.model_dump_json()
        for e in log_store.iter_all()
    )

    # New pending ticket targets 20-Inbox, preserves taint monotonically, and keeps candidate IDs
    pending = queue.list_pending(now=now + timedelta(minutes=3))
    assert len(pending) == 1
    new_ticket = pending[0]
    assert new_ticket.approval_id != old_id
    assert new_ticket.tainted is True
    assert isinstance(new_ticket.action_payload, WikiPatchActionPayload)
    assert new_ticket.action_payload.patches[0].rel_path == "20-Inbox/sprint-method.md"
    assert new_ticket.action_payload.distill_candidate_ids == [cand.candidate_id]

    # Approving revised ticket writes 20-Inbox file and marks original distill candidate consumed
    executed, _ = queue.approve(new_ticket.approval_id, now=now + timedelta(minutes=4))
    assert executed.status == "executed"
    assert (cfg.paths.wiki_dir / "20-Inbox" / "sprint-method.md").is_file()
    assert not (cfg.paths.wiki_dir / "10-Topics" / "execution").exists()
    assert state_store.load_unconsumed_distill_candidates() == []
