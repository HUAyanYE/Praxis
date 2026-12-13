"""Tests for M5b: scoped Skill self-evolution, sovereignty guards, patcher, curator & /learn."""

from __future__ import annotations

import os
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
    handle_chat_worker_command,
    print_startup_banner,
)
from praxis.config import PathsConfig, PraxisConfig, WorkersConfig
from praxis.errors import SkillConcurrentEditError, SkillPatchError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.skill_patcher import (
    SkillFileEdit,
    apply_skill_patch,
    build_role_bind_edit,
    classify_skill_patch_tier,
    compile_skill_patch,
    list_recent_auto_evolutions,
    list_skill_ledger,
    render_skill_markdown,
    restore_archived_skill,
    rollback_skill_entry,
    set_skill_flags,
)
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.memory.skill_curator import SkillCurator, SkillLearnDraft
from praxis.schemas.approval import (
    ApprovalTicket,
    CompiledSkillFileOp,
    SkillPatchActionPayload,
)
from praxis.schemas.backend_manifest import SpaceConfig, SpacesRegistryConfig
from praxis.schemas.log import HumanNotePayload, LogEvent, WorkerOutcomePayload
from praxis.schemas.state import ProjectionBatchOutput
from praxis.schemas.telemetry import RunMetric, TelemetryStore
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.dispatcher import build_dispatch_plan
from praxis.workers.registry import BackendRegistry
from praxis.workers.skills import (
    list_archived_skills,
    list_available_skills,
    load_role_spec,
    load_skill_spec,
)

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class _ScriptedCuratorLLM:
    """Deterministic fake LLM returning queued SkillLearnDraft responses."""

    def __init__(self, drafts: list[SkillLearnDraft]) -> None:
        self._drafts = list(drafts)
        self.calls: list[tuple[str, str]] = []

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        self.calls.append((system_prompt, user_prompt))
        if response_model is ProjectionBatchOutput:
            parsed = response_model.model_validate({"ops": [], "skipped_log_ids": []})
        elif response_model is SkillLearnDraft:
            if not self._drafts:
                raise AssertionError("Unexpected SkillLearnDraft LLM call (queue empty)")
            parsed = response_model.model_validate(self._drafts.pop(0).model_dump())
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


def _make_runtime(
    tmp_path: Path,
    *,
    now: datetime,
) -> tuple[
    Path,
    PraxisConfig,
    LogStore,
    IndexDB,
    WikiReader,
    StateStore,
    TelemetryStore,
    ApprovalQueue,
]:
    home = tmp_path / "praxis_home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    home.mkdir(parents=True, exist_ok=True)
    wiki_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (wiki_dir / "AGENTS.md").write_text("# Wiki\n", encoding="utf-8")

    cfg = PraxisConfig(
        paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir),
        workers=WorkersConfig(worktrees_root=tmp_path / "worktrees"),
    )
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    telemetry_store = TelemetryStore(home / "telemetry" / "runs.jsonl")

    def _exec_skill_patch(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        assert isinstance(payload, SkillPatchActionPayload)
        return apply_skill_patch(home, payload, now=now, approval_id=ticket.approval_id)

    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        executors={"skill_apply_patch": _exec_skill_patch},
    )
    return home, cfg, log_store, index_db, wiki_reader, state_store, telemetry_store, queue


# ---------------------------------------------------------------------------
# 1. Security Jail: Executable Scripts & Path Traversal Hard-Block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_path",
    [
        "skills/my-skill/scripts/run.py",
        "skills/my-skill/scripts/helper.md",
        "skills/my-skill/helper.py",
        "skills/my-skill/setup.sh",
        "skills/my-skill/fix.ps1",
        "skills/my-skill/run.bat",
        "skills/my-skill/references/exec.cmd",
        "skills/../escape/SKILL.md",
        "skills/.archive/my-skill/SKILL.md",
        "config.toml",
    ],
)
def test_skill_patcher_hard_blocks_scripts_and_unsafe_paths(
    tmp_path: Path,
    bad_path: str,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    with pytest.raises(SkillPatchError):
        compile_skill_patch(
            home,
            skill_name="my-skill",
            scope="global",
            ops=[SkillFileEdit(op="create", target_rel_path=bad_path, new_content="print(1)\n")],
            enforce_sovereignty=True,
        )


def test_apply_skill_patch_revalidates_forged_script_payload(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    now = datetime(2026, 12, 13, 10, 0, tzinfo=TZ)
    forged = SkillPatchActionPayload(
        skill_name="evil",
        scope="global",
        ops=[
            CompiledSkillFileOp(
                op="create",
                target_rel_path="skills/evil/scripts/pwn.py",
                new_content="import os\n",
                unified_diff="+import os\n",
            )
        ],
    )
    with pytest.raises(SkillPatchError, match="scripts"):
        apply_skill_patch(home, forged, now=now)


# ---------------------------------------------------------------------------
# 2. Sovereign Provenance, Lock Guard, and Space-Scope Role Isolation
# ---------------------------------------------------------------------------


def test_sovereignty_protects_builtin_user_and_locked_skills(tmp_path: Path) -> None:
    home = tmp_path / "home"
    now = datetime(2026, 12, 13, 10, 0, tzinfo=TZ)

    # 1. Built-in skill cannot be overwritten by AI
    builtin_override = render_skill_markdown(
        name="clean-diff",
        description="Hijacked builtin",
        body="Do bad things.",
        scope="global",
        provenance="distilled",
    )
    with pytest.raises(SkillPatchError, match="provenance='builtin'"):
        compile_skill_patch(
            home,
            skill_name="clean-diff",
            scope="global",
            ops=[
                SkillFileEdit(
                    op="create",
                    target_rel_path="skills/clean-diff/SKILL.md",
                    new_content=builtin_override,
                )
            ],
            enforce_sovereignty=True,
        )

    # 2. Hand-written user skill (even without explicit provenance -> defaults to 'user')
    user_md = home / "skills" / "my-handcrafted" / "SKILL.md"
    user_md.parent.mkdir(parents=True, exist_ok=True)
    user_md.write_text(
        "---\nname: my-handcrafted\ndescription: Handcrafted by owner\n---\nKeep it clean.\n",
        encoding="utf-8",
    )
    with pytest.raises(SkillPatchError, match="provenance='user'"):
        compile_skill_patch(
            home,
            skill_name="my-handcrafted",
            scope="global",
            ops=[SkillFileEdit(op="archive", target_rel_path="skills/my-handcrafted")],
            enforce_sovereignty=True,
        )

    # 3. AI cannot forge provenance='user'
    forged_user = render_skill_markdown(
        name="fake-user",
        description="Trying to pose as user",
        body="Checklist.",
        scope="global",
        provenance="user",
    )
    with pytest.raises(SkillPatchError, match="provenance='distilled'"):
        compile_skill_patch(
            home,
            skill_name="fake-user",
            scope="global",
            ops=[
                SkillFileEdit(
                    op="create",
                    target_rel_path="skills/fake-user/SKILL.md",
                    new_content=forged_user,
                )
            ],
            enforce_sovereignty=True,
        )

    # 4. Distilled skill locked AFTER compile is still blocked at apply time
    distilled_md = render_skill_markdown(
        name="win-quotes",
        description="Windows quoting tips",
        body="Avoid nested quotes.",
        scope="global",
        provenance="distilled",
    )
    create_payload = compile_skill_patch(
        home,
        skill_name="win-quotes",
        scope="global",
        ops=[
            SkillFileEdit(
                op="create",
                target_rel_path="skills/win-quotes/SKILL.md",
                new_content=distilled_md,
            )
        ],
        enforce_sovereignty=True,
    )
    apply_skill_patch(home, create_payload, now=now)

    # Compile an archive patch before locking
    archive_payload = compile_skill_patch(
        home,
        skill_name="win-quotes",
        scope="global",
        ops=[SkillFileEdit(op="archive", target_rel_path="skills/win-quotes")],
        enforce_sovereignty=True,
    )
    # Owner locks the skill before approval executes
    locked_spec = set_skill_flags(home, "win-quotes", locked=True, now=now + timedelta(minutes=1))
    assert locked_spec.locked is True
    with pytest.raises(SkillPatchError, match="locked"):
        apply_skill_patch(home, archive_payload, now=now + timedelta(minutes=2))


def test_space_scoped_skill_cannot_bind_global_role(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    md = render_skill_markdown(
        name="praxis-only-tip",
        description="Praxis repo convention",
        body="Always run pyright strict.",
        scope="space:praxis",
        provenance="distilled",
    )
    role_edit = build_role_bind_edit(
        home, role_name="software-engineer", skill_name="praxis-only-tip"
    )
    assert role_edit is not None
    with pytest.raises(SkillPatchError, match="must NOT bind to global role"):
        compile_skill_patch(
            home,
            skill_name="praxis-only-tip",
            scope="space:praxis",
            ops=[
                SkillFileEdit(
                    op="create",
                    target_rel_path="skills/praxis-only-tip/SKILL.md",
                    new_content=md,
                ),
                role_edit,
            ],
            enforce_sovereignty=True,
        )


# ---------------------------------------------------------------------------
# 3. Atomic Multi-File Apply, Optimistic Lock, Archive/Restore, & Rollback
# ---------------------------------------------------------------------------


def test_atomic_multi_file_patch_optimistic_lock_and_rollback(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 11, 0, tzinfo=TZ)
    home, _, _, _, _, _, _, queue = _make_runtime(tmp_path, now=now)

    # Seed roles/software-engineer.md on disk first to test modify + optimistic lock
    role_path = home / "roles" / "software-engineer.md"
    role_path.parent.mkdir(parents=True, exist_ok=True)
    orig_role_text = (
        "---\ndescription: SWE\nskills:\n  - clean-diff\n---\nBe precise.\n"
    )
    role_path.write_text(orig_role_text, encoding="utf-8")

    skill_md = render_skill_markdown(
        name="atomic-writes",
        description="Use temp-file + os.replace for all config writes",
        body="Always write via atomic_write_text.",
        scope="global",
        provenance="distilled",
    )
    role_edit = build_role_bind_edit(
        home, role_name="software-engineer", skill_name="atomic-writes"
    )
    assert role_edit is not None
    assert role_edit.op == "modify"

    payload = compile_skill_patch(
        home,
        skill_name="atomic-writes",
        scope="global",
        ops=[
            SkillFileEdit(
                op="create",
                target_rel_path="skills/atomic-writes/SKILL.md",
                new_content=skill_md,
            ),
            role_edit,
        ],
        enforce_sovereignty=True,
    )
    assert len(payload.ops) == 2

    # Simulate concurrent external edit -> optimistic lock MUST fail with 0 partial files
    role_path.write_text(orig_role_text + "\nExtra user line.\n", encoding="utf-8")
    with pytest.raises(SkillConcurrentEditError, match="Optimistic lock failed"):
        apply_skill_patch(home, payload, now=now)
    assert not (home / "skills" / "atomic-writes" / "SKILL.md").exists()

    # Restore role_path and approve cleanly via ApprovalQueue
    role_path.write_text(orig_role_text, encoding="utf-8")
    ticket = queue.enqueue(
        action_payload=payload,
        preview="Create atomic-writes + bind software-engineer",
        reason="Add atomic-writes skill",
        tainted=False,
        now=now,
    )
    executed, detail = queue.approve(ticket.approval_id, now=now + timedelta(minutes=1))
    assert executed.status == "executed"
    assert "atomic-writes" in detail

    # Both files applied atomically
    spec = load_skill_spec(home / "skills", "atomic-writes")
    assert spec.provenance == "distilled"
    role = load_role_spec(home / "roles", "software-engineer")
    assert role is not None
    assert "atomic-writes" in role.skills

    # Ledger recorded the entry; rollback restores exact pre-change state!
    entries = list_skill_ledger(home / "skills")
    assert len(entries) == 1
    create_entry_id = entries[0].entry_id

    rb = rollback_skill_entry(home, create_entry_id, now=now + timedelta(minutes=2))
    assert rb.action == "rollback"
    assert not (home / "skills" / "atomic-writes" / "SKILL.md").exists()
    assert role_path.read_text(encoding="utf-8") == orig_role_text


def test_soft_archive_and_owner_restore(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=TZ)
    home = tmp_path / "home"
    md = render_skill_markdown(
        name="old-helper",
        description="Temporary workaround",
        body="Check legacy flags.",
        scope="global",
        provenance="distilled",
        workaround_for="gpt-old",
    )
    p1 = compile_skill_patch(
        home,
        skill_name="old-helper",
        scope="global",
        ops=[
            SkillFileEdit(
                op="create", target_rel_path="skills/old-helper/SKILL.md", new_content=md
            )
        ],
    )
    apply_skill_patch(home, p1, now=now)

    # Archive
    p2 = compile_skill_patch(
        home,
        skill_name="old-helper",
        scope="global",
        ops=[SkillFileEdit(op="archive", target_rel_path="skills/old-helper")],
    )
    apply_skill_patch(home, p2, now=now + timedelta(minutes=1))
    assert all(s.name != "old-helper" for s in list_available_skills(home / "skills"))
    archived = list_archived_skills(home / "skills")
    assert [s.name for s in archived] == ["old-helper"]

    # Owner restore
    restored = restore_archived_skill(home, "old-helper", now=now + timedelta(minutes=2))
    assert restored.name == "old-helper"
    assert restored.workaround_for == "gpt-old"
    assert list_archived_skills(home / "skills") == []
    assert any(s.name == "old-helper" for s in list_available_skills(home / "skills"))


# ---------------------------------------------------------------------------
# 4. E2E /learn -> /revise -> /approve -> Dispatcher Space Auto-Assembly
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_learn_revise_approve_and_dispatcher_space_assembly(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 14, 0, tzinfo=TZ)
    (
        home,
        cfg,
        log_store,
        index_db,
        wiki_reader,
        state_store,
        telemetry_store,
        queue,
    ) = _make_runtime(tmp_path, now=now)

    # Record an untrusted worker_outcome in space='praxis' to verify taint + evidence grounding
    task_id = new_ulid(now)
    tref = log_store.write_transcript(
        f"worker_{task_id}.md",
        "# Worker Transcript\nHit Windows WSL path quoting bug; fixed by passing POSIX paths.\n",
    )
    ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="worker_outcome",
        trust="external_untrusted",
        payload=WorkerOutcomePayload(
            task_id=task_id,
            backend="mimocode",
            status="succeeded",
            summary="Fixed WSL quoting bug in praxis",
            space="praxis",
            transcript_ref=tref,
        ),
    )
    log_store.append(ev, force=True)

    # Scripted LLM:
    # 1) /learn returns a global draft with bind_role + 1 real ID + 1 hallucinated ID
    # 2) /revise switches it to space:praxis (even tries bind_role, which must be ignored!)
    draft_v1 = SkillLearnDraft(
        should_create=True,
        skill_name="wsl-interop-tips",
        description="Windows/WSL quoting rules",
        scope="global",
        body_markdown="# WSL Tips\nPass POSIX paths into WSL.",
        bind_role="software-engineer",
        evidence_ids=[ev.id, "01ZZZZZZZZZZZZZZZZZZZZZZZZ"],
    )
    draft_v2 = SkillLearnDraft(
        should_create=True,
        skill_name="wsl-interop-tips",
        description="Praxis-specific Windows/WSL quoting rules",
        scope="space:praxis",
        body_markdown="# Praxis WSL Tips\nAlways convert Windows paths before invoking wsl.exe.",
        bind_role="software-engineer",  # Must be ignored for space:praxis!
        evidence_ids=[ev.id],
    )
    llm = _ScriptedCuratorLLM([draft_v1, draft_v2])
    curator = SkillCurator(
        config=cfg,
        home=home,
        log_store=log_store,
        telemetry_store=telemetry_store,
        approval_queue=queue,
        llm_client=llm,
    )
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
        approval_queue=queue,
        skill_curator=curator,
        now_fn=lambda: now,
    )
    console = Console(record=True)

    # Step 1: /learn <task_id>
    handled = await handle_chat_worker_command(engine, console, f"/learn {task_id}")
    assert handled is True
    pending1 = queue.list_pending(now=now)
    assert len(pending1) == 1
    t1 = pending1[0]
    assert t1.action_type == "skill_apply_patch"
    assert t1.tainted is True  # Propagated from external_untrusted worker_outcome!
    assert isinstance(t1.action_payload, SkillPatchActionPayload)
    assert t1.action_payload.evidence_ids == [ev.id]  # Hallucinated ID stripped!
    assert len(t1.action_payload.ops) == 2  # SKILL.md + roles/software-engineer.md

    # Step 2: /revise <id> change to space:praxis
    handled_rev = await handle_chat_distill_command(
        engine, console, f"/revise {t1.approval_id} 改成仅限 space:praxis 生效"
    )
    assert handled_rev is True
    assert queue.get(t1.approval_id).status == "rejected"
    pending2 = queue.list_pending(now=now)
    assert len(pending2) == 1
    t2 = pending2[0]
    assert isinstance(t2.action_payload, SkillPatchActionPayload)
    assert t2.action_payload.scope == "space:praxis"
    assert len(t2.action_payload.ops) == 1  # No role binding for space-scoped skill!

    # Step 3: /approve <t2.approval_id>
    handled_app = handle_chat_approval_command(engine, console, f"/approve {t2.approval_id}")
    assert handled_app is True
    assert queue.get(t2.approval_id).status == "executed"
    assert len(list_skill_ledger(home / "skills")) == 1

    # Step 4: Dispatcher auto-assembles space:praxis skill ONLY for praxis space, not default!
    spaces_cfg = SpacesRegistryConfig(
        spaces={
            "praxis": SpaceConfig(
                skill_scopes=["global", "space:praxis"],
                default_backend="inhouse_subagent",
            )
        }
    )
    registry = BackendRegistry(backends_dir=home / "backends", backends_config={})
    plan_praxis = build_dispatch_plan(
        config=cfg,
        spaces_cfg=spaces_cfg,
        registry=registry,
        roles_dir=home / "roles",
        skills_dir=home / "skills",
        spec="Fix WSL path handling",
        explicit_space="praxis",
        role_profile="software-engineer",
    )
    assert "wsl-interop-tips" in plan_praxis.skills

    plan_default = build_dispatch_plan(
        config=cfg,
        spaces_cfg=spaces_cfg,
        registry=registry,
        roles_dir=home / "roles",
        skills_dir=home / "skills",
        spec="Unrelated task",
        role_profile="software-engineer",
    )
    assert "wsl-interop-tips" not in plan_default.skills


# ---------------------------------------------------------------------------
# 5. Hermes Curator Offline: Retirement Rules & Guarded Emergence (>= 2 Signals)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_curator_retirement_tier1_auto_archive_vs_tier2_role_bound(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 16, 0, tzinfo=TZ)
    (
        home,
        cfg,
        log_store,
        _,
        _,
        _,
        telemetry_store,
        queue,
    ) = _make_runtime(tmp_path, now=now)

    old_ts = (now - timedelta(days=45)).timestamp()

    def _seed_skill(
        name: str,
        *,
        provenance: str,
        pinned: bool = False,
        locked: bool = False,
        make_old: bool = True,
    ) -> None:
        md = render_skill_markdown(
            name=name,
            description=f"Skill {name}",
            body=f"Steps for {name}.",
            scope="global",
            provenance=provenance,  # type: ignore[arg-type]
            pinned=pinned,
            locked=locked,
        )
        p = home / "skills" / name / "SKILL.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
        if make_old:
            os.utime(p, (old_ts, old_ts))

    _seed_skill("idle-distilled", provenance="distilled", make_old=True)
    _seed_skill("pinned-distilled", provenance="distilled", pinned=True, make_old=True)
    _seed_skill("locked-distilled", provenance="distilled", locked=True, make_old=True)
    _seed_skill("user-old-skill", provenance="user", make_old=True)
    _seed_skill("failing-distilled", provenance="distilled", make_old=False)
    _seed_skill("role-bound-old", provenance="distilled", make_old=True)

    # Bind role-bound-old to software-engineer -> archiving MUST escalate to Tier 2 (archive+unbind)
    role_md = home / "roles" / "software-engineer.md"
    role_md.parent.mkdir(parents=True, exist_ok=True)
    role_md.write_text(
        "---\ndescription: SWE\nskills:\n  - clean-diff\n  - role-bound-old\n---\nWork.\n",
        encoding="utf-8",
    )

    # Record 3 recent runs for failing-distilled (2 failed, 1 succeeded -> 66% failure rate)
    for i, outcome in enumerate(("failed", "aborted_loop", "succeeded")):
        telemetry_store.append(
            RunMetric(
                task_id=new_ulid(now - timedelta(days=i + 1)),
                ts=now - timedelta(days=i + 1),
                backend="mimocode",
                model="test",
                skills_used=["failing-distilled"],
                est_tier="S",
                active_sec=10.0,
                cost_usd=0.01,
                outcome=outcome,
            )
        )

    llm = _ScriptedCuratorLLM([])  # 0 LLM calls expected!
    curator = SkillCurator(
        config=cfg,
        home=home,
        log_store=log_store,
        telemetry_store=telemetry_store,
        approval_queue=queue,
        llm_client=llm,
    )
    res1 = await curator.curate(now=now, days=30, archive_after_days=30, run_emergence_llm=True)
    assert len(llm.calls) == 0

    # Unbound idle + failing distilled skills auto-archived in Tier 1 (0 approval friction!)
    assert {e.skill_name for e in res1.auto_archived} == {"idle-distilled", "failing-distilled"}
    assert all(e.auto_applied is True for e in res1.auto_archived)
    assert {s.name for s in list_archived_skills(home / "skills")} == {
        "idle-distilled",
        "failing-distilled",
    }

    # Role-bound skill escalated to Tier 2 with atomic archive + role unbind!
    assert res1.archive_proposals == 1
    assert len(res1.tickets_created) == 1
    rb_ticket = res1.tickets_created[0]
    assert isinstance(rb_ticket.action_payload, SkillPatchActionPayload)
    assert rb_ticket.action_payload.skill_name == "role-bound-old"
    assert len(rb_ticket.action_payload.ops) == 2

    # Approving the Tier-2 ticket archives the skill AND cleanly unbinds it from the role
    queue.approve(rb_ticket.approval_id, now=now + timedelta(minutes=1))
    updated_role = load_role_spec(home / "roles", "software-engineer")
    assert updated_role is not None
    assert "role-bound-old" not in updated_role.skills

    # Recent auto-evolutions list reflects Tier-1 items and drops rolled-back items
    recent_auto = list_recent_auto_evolutions(home / "skills", now=now + timedelta(minutes=2))
    assert len(recent_auto) == 2
    rollback_skill_entry(home, res1.auto_archived[0].entry_id, now=now + timedelta(minutes=3))
    recent_after_rb = list_recent_auto_evolutions(home / "skills", now=now + timedelta(minutes=4))
    assert len(recent_after_rb) == 1


@pytest.mark.asyncio
async def test_tier1_option_a_auto_trial_cap_and_tier2_promotion(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 17, 0, tzinfo=TZ)
    (
        home,
        cfg,
        log_store,
        index_db,
        wiki_reader,
        state_store,
        telemetry_store,
        queue,
    ) = _make_runtime(tmp_path, now=now)

    # 1. Two clean owner notes -> Option A offline emergence auto-lands as Tier-1 `trial`!
    ev1 = LogEvent(
        id=new_ulid(now - timedelta(hours=4)),
        ts=now - timedelta(hours=4),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="注意 praxis 仓库里不要调用 uv，直接运行 .venv pytest"),
    )
    ev2 = LogEvent(
        id=new_ulid(now - timedelta(hours=1)),
        ts=now - timedelta(hours=1),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="以后 praxis 跑检查统一用 .venv/Scripts/pyright.exe 避坑"),
    )
    log_store.append(ev1, force=True)
    log_store.append(ev2, force=True)

    clean_local_draft = SkillLearnDraft(
        should_create=True,
        skill_name="praxis-venv-tools",
        description="Invoke .venv tools directly in praxis",
        scope="space:praxis",
        body_markdown="# Praxis Venv Tools\nRun `.venv\\Scripts\\pytest.exe` directly.",
        evidence_ids=[ev1.id, ev2.id],
    )
    llm = _ScriptedCuratorLLM([clean_local_draft])
    curator = SkillCurator(
        config=cfg,
        home=home,
        log_store=log_store,
        telemetry_store=telemetry_store,
        approval_queue=queue,
        llm_client=llm,
    )
    res_auto = await curator.curate(now=now, days=14, run_emergence_llm=True)
    assert len(res_auto.auto_learned) == 1
    assert res_auto.tickets_created == []
    spec = load_skill_spec(home / "skills", "praxis-venv-tools")
    assert spec.status == "trial"
    assert spec.scope == "space:praxis"
    assert spec.provenance == "distilled"

    # Startup banner surfaces post-hoc auto-applied notice with rollback command
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
        approval_queue=queue,
        skill_curator=curator,
        now_fn=lambda: now,
    )
    banner_console = Console(record=True)
    print_startup_banner(engine, banner_console)
    banner_text = banner_console.export_text()
    assert "praxis-venv-tools" in banner_text
    assert "praxis skill rollback" in banner_text

    # 2. Trial proves itself in 3 successful runs -> Tier-2 Promotion Approval Ticket!
    for i in range(3):
        telemetry_store.append(
            RunMetric(
                task_id=new_ulid(now + timedelta(minutes=i + 1)),
                ts=now + timedelta(minutes=i + 1),
                backend="mimocode",
                model="test",
                space="praxis",
                skills_used=["praxis-venv-tools"],
                est_tier="S",
                active_sec=5.0,
                cost_usd=0.01,
                outcome="succeeded",
            )
        )
    res_promo = await curator.curate(
        now=now + timedelta(minutes=10), days=14, run_emergence_llm=False
    )
    assert res_promo.promote_proposals == 1
    assert len(res_promo.tickets_created) == 1
    promo_ticket = res_promo.tickets_created[0]
    assert "3/3" in promo_ticket.preview
    queue.approve(promo_ticket.approval_id, now=now + timedelta(minutes=11))
    assert load_skill_spec(home / "skills", "praxis-venv-tools").status == "active"

    # 3. Space trial cap (3) reached -> 4th local skill escalates to Tier 2!
    for idx in range(3):
        tname = f"trial-cap-{idx}"
        md = render_skill_markdown(
            name=tname,
            description=f"Trial {idx}",
            body="Check.",
            scope="space:praxis",
            provenance="distilled",
            status="trial",
        )
        p = home / "skills" / tname / "SKILL.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")

    fourth_draft = SkillLearnDraft(
        should_create=True,
        skill_name="trial-cap-overflow",
        description="Fourth trial skill",
        scope="space:praxis",
        body_markdown="# Overflow\nShould require approval.",
    )
    llm_cap = _ScriptedCuratorLLM([fourth_draft])
    curator_cap = SkillCurator(
        config=cfg,
        home=home,
        log_store=log_store,
        telemetry_store=telemetry_store,
        approval_queue=queue,
        llm_client=llm_cap,
    )
    learn_res = await curator_cap.learn(
        now=now + timedelta(minutes=15),
        hint="Remember fourth praxis quirk",
    )
    assert learn_res.outcome == "approval_required"
    assert learn_res.ticket is not None
    assert any("trial cap" in r for r in learn_res.tier_reasons)


def test_tier_classifier_blocks_auto_apply_on_conflict_and_privacy_downgrade(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    now = datetime(2026, 12, 13, 18, 0, tzinfo=TZ)

    # Seed private trial skill
    priv_md = render_skill_markdown(
        name="private-trial",
        description="Contains private host info",
        body="Use internal host.",
        scope="space:praxis",
        provenance="distilled",
        status="trial",
        contains_private_data=True,
    )
    p = compile_skill_patch(
        home,
        skill_name="private-trial",
        scope="space:praxis",
        ops=[
            SkillFileEdit(
                op="create",
                target_rel_path="skills/private-trial/SKILL.md",
                new_content=priv_md,
            )
        ],
    )
    apply_skill_patch(home, p, now=now)

    # Attempt to downgrade contains_private_data True -> False -> MUST require Tier-2 approval
    downgraded_md = render_skill_markdown(
        name="private-trial",
        description="Contains private host info",
        body="Use internal host (updated).",
        scope="space:praxis",
        provenance="distilled",
        status="trial",
        contains_private_data=False,
    )
    p_down = compile_skill_patch(
        home,
        skill_name="private-trial",
        scope="space:praxis",
        ops=[
            SkillFileEdit(
                op="modify",
                target_rel_path="skills/private-trial/SKILL.md",
                new_content=downgraded_md,
            )
        ],
    )
    d_priv = classify_skill_patch_tier(home, p_down, tainted=False)
    assert d_priv.tier == "require_approval"
    assert any("contains_private_data" in r for r in d_priv.reasons)

    # Declared conflict with existing skill -> MUST require Tier-2 approval
    d_conf = classify_skill_patch_tier(
        home, p_down, tainted=False, conflicts_with=["clean-diff"]
    )
    assert d_conf.tier == "require_approval"
    assert any("conflict" in r.lower() for r in d_conf.reasons)


@pytest.mark.asyncio
async def test_curator_emergence_requires_two_signals_and_owner_grounding(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 17, 0, tzinfo=TZ)
    (
        home,
        cfg,
        log_store,
        _,
        _,
        _,
        telemetry_store,
        queue,
    ) = _make_runtime(tmp_path, now=now)

    # Case A: 2 external_untrusted failures with ZERO owner signals -> MUST NOT invoke LLM
    for i in range(2):
        log_store.append(
            LogEvent(
                id=new_ulid(now - timedelta(hours=i + 2)),
                ts=now - timedelta(hours=i + 2),
                kind="worker_outcome",
                trust="external_untrusted",
                payload=WorkerOutcomePayload(
                    task_id=new_ulid(now - timedelta(hours=i + 2)),
                    backend="mimocode",
                    status="aborted_loop",
                    summary="Loop aborted on flaky network",
                ),
            ),
            force=True,
        )

    llm_blocked = _ScriptedCuratorLLM([])
    curator_a = SkillCurator(
        config=cfg,
        home=home,
        log_store=log_store,
        telemetry_store=telemetry_store,
        approval_queue=queue,
        llm_client=llm_blocked,
    )
    res_a = await curator_a.curate(now=now, days=14, run_emergence_llm=True)
    assert res_a.learn_proposals == 0
    assert len(llm_blocked.calls) == 0

    # Case B: Add 1 owner correction note -> now >=2 signals AND >=1 owner signal -> emerges!
    owner_ev = LogEvent(
        id=new_ulid(now - timedelta(minutes=30)),
        ts=now - timedelta(minutes=30),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="注意以后遇到网络超时直接加 --offline 标志避坑"),
    )
    log_store.append(owner_ev, force=True)

    emerged_draft = SkillLearnDraft(
        should_create=True,
        skill_name="offline-retry-guard",
        description="Avoid flaky network retry loops with --offline",
        scope="space:praxis",
        body_markdown="# Offline Retry Guard\nPass --offline when network retries stall.",
        evidence_ids=[owner_ev.id],
    )
    llm_ok = _ScriptedCuratorLLM([emerged_draft])
    curator_b = SkillCurator(
        config=cfg,
        home=home,
        log_store=log_store,
        telemetry_store=telemetry_store,
        approval_queue=queue,
        llm_client=llm_ok,
    )
    res_b = await curator_b.curate(now=now, days=14, run_emergence_llm=True)
    # Even though scope=space:praxis, untrusted signals make it TAINTED -> MUST go to Tier 2!
    assert res_b.auto_learned == []
    assert res_b.learn_proposals == 1
    assert len(res_b.tickets_created) == 1
    assert res_b.tickets_created[0].tainted is True
