"""Hermes-inspired 3-tier Skill Curator: autonomous Tier 1 + approval-gated Tier 2."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from praxis.config import PraxisConfig
from praxis.errors import ApprovalStateError, PathTraversalError, SkillPatchError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext
from praxis.gatekeeper.skill_patcher import (
    SkillFileEdit,
    SkillLedgerEntry,
    apply_skill_patch_entry,
    build_role_bind_edit,
    build_role_unbind_edit,
    classify_skill_patch_tier,
    compile_skill_patch,
    find_roles_binding_skill,
    format_skill_patch_preview,
    normalize_skill_name,
    render_skill_markdown,
    validate_skill_scope,
)
from praxis.llm.client import LLMClientProtocol
from praxis.schemas.approval import ApprovalTicket, SkillPatchActionPayload
from praxis.schemas.log import (
    HumanNotePayload,
    LogEvent,
    SystemAuditPayload,
    WorkerOutcomePayload,
    extract_searchable_text,
)
from praxis.schemas.telemetry import TelemetryStore
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.path_guard import safe_resolve_under
from praxis.workers.skills import (
    SkillLifecycle,
    list_available_roles,
    list_available_skills,
    load_skill_spec,
)
from praxis.workers.worktree_ops import diff_worktree

LEARN_SYSTEM_PROMPT = """你是 Praxis 的分域 Skill 提炼器（Hermes Curator 架构）。
你的任务是从给定的任务过程、对话记录或纠偏反馈中，提炼出一个高复用的声明式操作清单（Skill）。

核心铁律：
1. **声明式纯 Markdown**：只编写操作步骤、检查清单、边界条件与反模式，
   严禁生成任何可执行脚本或代码文件。
2. **分域隔离（极重要）**：
   - 若该经验仅适用于特定项目/仓库/领域，必须设 `scope: "space:<name>"` 且
     **`bind_role: null`**（绝不污染通用全局角色，Dispatcher 会按 space 自动装配）。
   - 仅当经验跨项目普遍适用时，才设 `scope: "global"`，并可选指定 `bind_role`
     （如 `"software-engineer"` 或 `"code-auditor"`）。
3. **主权、冲突与隐私**：
   - 若内容包含个人隐私/内部账号/私有环境路径，必须标注 `contains_private_data: true`。
   - 严禁试图覆盖已有 `builtin` 或 `user` 手写技能（如撞名请起更具体的新名称）。
   - 若新规则与已有 Skill 存在潜在冲突或覆盖关系，必须在 `conflicts_with` 中列出技能名。
4. **真实证据链**：`evidence_ids` 只能填写本次输入中真实出现的 26 位 ULID，严禁编造。
5. **宁缺毋滥**：若无值得长期复用的规程或避坑清单，返回 `should_create: false`
   并写明 `skip_reason`。"""

CURATE_EMERGE_SYSTEM_PROMPT = """你是 Praxis 的离线 Skill 涌现分析器（Hermes Curator）。
你会收到最近一段时间内**重复出现（>= 2 次）**的纠偏反馈或熔断失败记录，以及当前已有的 Skill 列表。

核心铁律：
1. 仅当信号确实指向同一个可复用的系统性操作坑/偏好规程，且尚未被已有 Skill 覆盖时，
   才返回 `should_create: true`。
2. 遵循分域隔离：项目专属经验用 `scope: "space:<name>"` 且 `bind_role: null`；
   通用经验用 `scope: "global"`。
3. 若与现有技能存在冲突或重叠，必须在 `conflicts_with` 中显式列出。
4. 绝不覆盖已有 `builtin` / `user` 技能，绝不生成可执行脚本，
   `evidence_ids` 仅限输入中真实存在的 ULID。"""

SKILL_REVISE_SYSTEM_PROMPT = """你是 Praxis 的 Skill 审批草稿修订器。
用户（owner）审查了一张待审批的 `skill_apply_patch` 草稿，并给出了明确的修改批注。

核心铁律：
1. 严格执行用户批注（修改标题/名称、改 scope、删改步骤、调整 bind_role 或放弃创建）。
2. 若用户要求放弃该技能，返回 `should_create: false` 并填写 `skip_reason`。
3. 若 `scope` 为 `space:<name>`，`bind_role` 必须为 `null`（避免污染通用全局角色）。
4. 保持精炼、可执行、声明式纯 Markdown，绝不生成脚本。"""

_OWNER_FRICTION_CUES = (
    "[approval rejected",
    "注意",
    "以后",
    "下次",
    "不要",
    "避坑",
    "改为",
    "prefer",
    "always",
    "never",
    "avoid",
    "workaround",
)


class SkillLearnDraft(BaseModel):
    """Structured LLM output for /learn, /revise, and offline emergence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    should_create: bool = True
    skill_name: str = Field(default="", max_length=64)
    description: str = Field(default="", max_length=240)
    scope: str = Field(default="global", max_length=80)
    contains_private_data: bool = False
    workaround_for: str | None = Field(default=None, max_length=120)
    body_markdown: str = Field(default="", max_length=16_000)
    bind_role: str | None = Field(default=None, max_length=64)
    conflicts_with: list[str] = Field(default_factory=list[str])
    evidence_ids: list[str] = Field(default_factory=list[str])
    skip_reason: str | None = Field(default=None, max_length=400)


class LearnResult(BaseModel):
    """Outcome of `/learn` or `praxis skill learn` under 3-tier governance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: Literal["auto_applied", "approval_required", "skipped"]
    skill_name: str | None = None
    scope: str | None = None
    status: SkillLifecycle | None = None
    ticket: ApprovalTicket | None = None
    ledger_entry: SkillLedgerEntry | None = None
    tier_reasons: list[str] = Field(default_factory=list[str])
    summary: str = ""


class CurateResult(BaseModel):
    """Summary returned by offline `SkillCurator.curate()`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tickets_created: list[ApprovalTicket] = Field(default_factory=list[ApprovalTicket])
    auto_archived: list[SkillLedgerEntry] = Field(default_factory=list[SkillLedgerEntry])
    auto_learned: list[SkillLedgerEntry] = Field(default_factory=list[SkillLedgerEntry])
    archive_proposals: int = 0
    learn_proposals: int = 0
    promote_proposals: int = 0
    warnings: list[str] = Field(default_factory=list[str])
    summary: str = ""


def _summarize_event_for_brief(ev: LogEvent) -> str:
    date_str = ev.ts.strftime("%Y-%m-%d")
    snippet = " ".join(extract_searchable_text(ev).split())[:140]
    return f"{date_str} [{ev.kind}/{ev.trust}] {snippet}"


class SkillCurator:
    """3-tier Skill Curator: autonomous reversible Tier 1 + approval-gated Tier 2."""

    def __init__(
        self,
        *,
        config: PraxisConfig,
        home: Path,
        log_store: LogStore,
        telemetry_store: TelemetryStore,
        approval_queue: ApprovalQueue,
        llm_client: LLMClientProtocol,
    ) -> None:
        self.config = config
        self.home = home.expanduser().resolve()
        self.skills_dir = self.home / "skills"
        self.roles_dir = self.home / "roles"
        self.log_store = log_store
        self.telemetry_store = telemetry_store
        self.approval_queue = approval_queue
        self.llm_client = llm_client

    def _audit_auto_action(
        self,
        *,
        now: datetime,
        action: str,
        detail: str,
        related_ids: list[str],
    ) -> None:
        ev = LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="system_audit",
            trust="derived",
            payload=SystemAuditPayload(
                action=action,
                detail=detail[:4000],
                related_ids=related_ids,
            ),
        )
        self.log_store.append(ev, force=True)

    def _pending_skill_ops(self, *, now: datetime) -> set[tuple[str, str]]:
        pending = self.approval_queue.list_pending(now=now)
        seen: set[tuple[str, str]] = set()
        for t in pending:
            if isinstance(t.action_payload, SkillPatchActionPayload) and t.action_payload.ops:
                seen.add((t.action_payload.skill_name.lower(), t.action_payload.ops[0].op))
        return seen

    def _catalog_context_block(self) -> str:
        skills = list_available_skills(self.skills_dir)
        roles = list_available_roles(self.roles_dir)
        lines = ["## [Existing Skills]"]
        for s in skills:
            flags: list[str] = [s.status]
            if s.pinned:
                flags.append("pinned")
            if s.locked:
                flags.append("locked")
            lines.append(
                f"- `{s.name}` [provenance={s.provenance}, scope={s.scope}, "
                f"flags={','.join(flags)}]: {s.description}"
            )
        lines.append("\n## [Existing Roles]")
        for r in roles:
            lines.append(f"- `{r.name}` (skills={list(r.skills)}): {r.description}")
        return "\n".join(lines)

    def _route_draft(
        self,
        draft: SkillLearnDraft,
        *,
        evidence_by_id: dict[str, LogEvent],
        tainted: bool,
        now: datetime,
        task_id: str | None,
        reason_prefix: str,
        allow_auto_apply: bool,
        warnings: list[str] | None = None,
    ) -> LearnResult:
        norm_name = normalize_skill_name(draft.skill_name)
        norm_scope = validate_skill_scope(draft.scope)
        valid_ids = set(evidence_by_id.keys())
        verified_ev = [eid for eid in draft.evidence_ids if eid in valid_ids]
        if not verified_ev and valid_ids:
            verified_ev = sorted(valid_ids)[:5]

        skill_md_path = self.skills_dir / norm_name / "SKILL.md"
        primary_op = "modify" if skill_md_path.is_file() else "create"
        existing_spec = (
            load_skill_spec(self.skills_dir, norm_name) if skill_md_path.is_file() else None
        )

        # Tier-1 local autonomous landing always uses `status: trial`
        is_trial_candidate = (
            allow_auto_apply
            and not tainted
            and norm_scope.startswith("space:")
            and not draft.conflicts_with
            and (existing_spec is None or existing_spec.status == "trial")
        )
        target_status: SkillLifecycle = "trial" if is_trial_candidate else "active"

        skill_md_content = render_skill_markdown(
            name=norm_name,
            description=draft.description,
            body=draft.body_markdown,
            scope=norm_scope,
            provenance="distilled",
            status=target_status,
            contains_private_data=draft.contains_private_data,
            pinned=False,
            locked=False,
            workaround_for=draft.workaround_for,
            evidence_refs=verified_ev,
        )
        edits: list[SkillFileEdit] = [
            SkillFileEdit(
                op=primary_op,
                target_rel_path=f"skills/{norm_name}/SKILL.md",
                new_content=skill_md_content,
            )
        ]

        if draft.bind_role and draft.bind_role.strip():
            if norm_scope == "global":
                role_edit = build_role_bind_edit(
                    self.home,
                    role_name=draft.bind_role.strip(),
                    skill_name=norm_name,
                )
                if role_edit is not None:
                    edits.append(role_edit)
            elif warnings is not None:
                warnings.append(
                    f"Ignored bind_role={draft.bind_role!r} for space-scoped skill "
                    f"{norm_name!r} ({norm_scope}); Dispatcher auto-mounts space skills."
                )

        payload = compile_skill_patch(
            self.home,
            skill_name=norm_name,
            scope=norm_scope,
            ops=edits,
            evidence_ids=verified_ev,
            enforce_sovereignty=True,
        )
        decision = classify_skill_patch_tier(
            self.home,
            payload,
            tainted=tainted,
            conflicts_with=draft.conflicts_with,
        )

        if allow_auto_apply and decision.tier == "auto_apply":
            entry = apply_skill_patch_entry(
                self.home,
                payload,
                now=now,
                approval_id=None,
                auto_applied=True,
                note=f"{reason_prefix} ({norm_scope}, trial): {draft.description[:180]}",
            )
            self._audit_auto_action(
                now=now,
                action="skill_auto_applied",
                detail=(
                    f"Auto-applied trial skill {norm_name} ({norm_scope}) "
                    f"ledger={entry.entry_id}: {draft.description[:200]}"
                ),
                related_ids=[entry.entry_id, *verified_ev],
            )
            return LearnResult(
                outcome="auto_applied",
                skill_name=norm_name,
                scope=norm_scope,
                status=target_status,
                ledger_entry=entry,
                tier_reasons=list(decision.reasons),
                summary=(
                    f"Auto-applied local trial skill {norm_name!r} ({norm_scope}, "
                    f"ledger={entry.entry_id}). Rollback anytime via "
                    f"`praxis skill rollback {entry.entry_id}`."
                ),
            )

        ev_summaries = [
            _summarize_event_for_brief(evidence_by_id[eid])
            for eid in verified_ev
            if eid in evidence_by_id
        ]
        preview = format_skill_patch_preview(
            payload,
            tainted=tainted,
            tier_reasons=decision.reasons,
            evidence_summaries=ev_summaries,
        )
        reason = f"{reason_prefix}: {norm_name} ({norm_scope}, {len(payload.ops)} op(s))"
        ticket = self.approval_queue.enqueue(
            action_payload=payload,
            preview=preview,
            reason=reason[:300],
            tainted=tainted,
            now=now,
            task_id=task_id,
        )
        return LearnResult(
            outcome="approval_required",
            skill_name=norm_name,
            scope=norm_scope,
            status=target_status,
            ticket=ticket,
            tier_reasons=list(decision.reasons),
            summary=(
                f"Enqueued Tier-2 approval {ticket.approval_id} for {norm_name!r} ({norm_scope})."
            ),
        )

    def _safe_read_transcript(self, rel_ref: str, *, max_chars: int = 12_000) -> str | None:
        try:
            resolved, _ = safe_resolve_under(self.log_store.log_dir, rel_ref)
        except PathTraversalError:
            return None
        if not resolved.is_file():
            return None
        return resolved.read_text(encoding="utf-8-sig", errors="replace")[:max_chars]

    async def learn(
        self,
        *,
        now: datetime,
        task_id: str | None = None,
        hint: str | None = None,
        transcript_text: str | None = None,
        caller_tainted: bool = False,
    ) -> LearnResult:
        """Synthesize a scoped Skill: Tier 1 auto-lands local clean trial; Tier 2 queues."""
        taint = TaintContext()
        if caller_tainted:
            taint.mark_tainted("caller_session")

        evidence_by_id: dict[str, LogEvent] = {}
        prompt_sections: list[str] = [self._catalog_context_block()]
        inferred_space: str | None = None

        if task_id and task_id.strip():
            tid = task_id.strip()
            matched_events: list[LogEvent] = []
            transcript_refs: list[str] = []
            for ev in self.log_store.iter_all():
                p = ev.payload
                hit = False
                if isinstance(p, WorkerOutcomePayload) and p.task_id == tid:
                    hit = True
                    if p.space:
                        inferred_space = p.space
                    if p.transcript_ref:
                        transcript_refs.append(p.transcript_ref)
                elif (isinstance(p, SystemAuditPayload) and tid in p.related_ids) or (
                    isinstance(p, HumanNotePayload) and tid in p.text
                ):
                    hit = True
                if hit:
                    matched_events.append(ev)
                    evidence_by_id[ev.id] = ev
                    taint.observe_trust(ev.trust, ev.id)

            if not matched_events and not (hint and hint.strip()):
                raise SkillPatchError(f"No PersonalLog evidence found for task_id {tid!r}.")

            if matched_events:
                ev_lines = [f"## [Task Evidence for {tid}]"]
                for ev in matched_events:
                    ev_lines.append(
                        f"- [{ev.id} | {ev.kind} | trust={ev.trust}] "
                        f"{extract_searchable_text(ev)[:2000]}"
                    )
                prompt_sections.append("\n".join(ev_lines))

            for tref in transcript_refs[:2]:
                body = self._safe_read_transcript(tref)
                if body:
                    prompt_sections.append(f"## [Worker Transcript: {tref}]\n{body}")

            with contextlib.suppress(Exception):
                wt_diff = diff_worktree(self.config.workers.worktrees_root, tid, max_chars=8_000)
                if wt_diff and "No changes in worktree" not in wt_diff:
                    prompt_sections.append(f"## [Worktree Git Diff]\n{wt_diff}")

            if inferred_space:
                prompt_sections.append(
                    f"## [Detected Space Hint]\nThis task ran in space `{inferred_space}` "
                    f"(prefer `scope: \"space:{inferred_space}\"` if project-specific)."
                )
        else:
            has_source = False
            if transcript_text and transcript_text.strip():
                has_source = True
                prompt_sections.append(
                    f"## [Current Conversation Transcript]\n{transcript_text.strip()[:14_000]}"
                )
            recent = self.log_store.read_range(since=now - timedelta(days=3), until=now)
            relevant_recent = [
                ev
                for ev in recent[-15:]
                if ev.kind in ("human_note", "worker_outcome", "epoch_digest")
            ]
            if relevant_recent:
                has_source = True
                rec_lines = ["## [Recent PersonalLog Context (Last 3d)]"]
                for ev in relevant_recent:
                    evidence_by_id[ev.id] = ev
                    taint.observe_trust(ev.trust, ev.id)
                    rec_lines.append(
                        f"- [{ev.id} | {ev.kind} | trust={ev.trust}] "
                        f"{extract_searchable_text(ev)[:1000]}"
                    )
                prompt_sections.append("\n".join(rec_lines))
            if not has_source and not (hint and hint.strip()):
                raise SkillPatchError(
                    "Nothing to learn from: no task_id, active conversation, recent logs, or hint."
                )

        if hint and hint.strip():
            prompt_sections.append(f"## [Owner Hint (trust=owner)]\n{hint.strip()}")

        res = await self.llm_client.complete_json(
            system_prompt=LEARN_SYSTEM_PROMPT,
            user_prompt="\n\n".join(prompt_sections),
            response_model=SkillLearnDraft,
            temperature=0.0,
        )
        draft = res.parsed
        if not draft.should_create or not draft.skill_name.strip():
            return LearnResult(
                outcome="skipped",
                summary=draft.skip_reason or "No reusable skill pattern detected.",
            )

        return self._route_draft(
            draft,
            evidence_by_id=evidence_by_id,
            tainted=taint.tainted,
            now=now,
            task_id=task_id.strip() if task_id and task_id.strip() else None,
            reason_prefix="Learned skill",
            allow_auto_apply=True,
        )

    async def revise_ticket(
        self,
        approval_id: str,
        *,
        instruction: str,
        now: datetime,
    ) -> ApprovalTicket | None:
        """Revise a pending `skill_apply_patch` ticket per owner feedback and emit new ticket."""
        clean_instruction = instruction.strip()
        if not clean_instruction:
            raise ValueError("Revision instruction must not be empty.")

        orig_ticket = self.approval_queue.verify_pending_unmodified(approval_id, now=now)
        orig_payload = orig_ticket.action_payload
        if not isinstance(orig_payload, SkillPatchActionPayload):
            raise ApprovalStateError(
                f"Approval {approval_id!r} is {orig_ticket.action_type!r}, not 'skill_apply_patch'."
            )

        draft_lines = [
            self._catalog_context_block(),
            f"## [Original Skill Patch Ticket {orig_ticket.approval_id}]",
            f"Skill: {orig_payload.skill_name} | Scope: {orig_payload.scope}",
            f"Evidence IDs: {orig_payload.evidence_ids}",
        ]
        for op in orig_payload.ops:
            draft_lines.append(f"\n### Op: {op.op} {op.target_rel_path}")
            draft_lines.append((op.new_content or op.unified_diff).rstrip())
        draft_lines.append(
            f"\n## [Owner Revision Instruction (Authoritative, trust=owner)]\n{clean_instruction}"
        )

        res = await self.llm_client.complete_json(
            system_prompt=SKILL_REVISE_SYSTEM_PROMPT,
            user_prompt="\n\n".join(draft_lines),
            response_model=SkillLearnDraft,
            temperature=0.0,
        )
        draft = res.parsed
        if not draft.should_create or not draft.skill_name.strip():
            self.approval_queue.reject(
                approval_id,
                reason=f"[Revised -> Dropped] {clean_instruction}",
                now=now,
            )
            return None

        # Resolve existing evidence IDs from LogStore for readable preview
        ev_id_set = set(orig_payload.evidence_ids)
        evidence_by_id: dict[str, LogEvent] = {}
        if ev_id_set:
            for ev in self.log_store.iter_all():
                if ev.id in ev_id_set:
                    evidence_by_id[ev.id] = ev
                    if len(evidence_by_id) == len(ev_id_set):
                        break

        # Revisions ALWAYS emit a new ApprovalTicket for explicit owner sign-off
        routed = self._route_draft(
            draft,
            evidence_by_id=evidence_by_id,
            tainted=orig_ticket.tainted,
            now=now,
            task_id=orig_ticket.task_id,
            reason_prefix=f"Revised from {approval_id}",
            allow_auto_apply=False,
        )
        assert routed.ticket is not None
        self.approval_queue.reject(
            approval_id,
            reason=f"[Revised] {clean_instruction}",
            now=now,
        )
        return routed.ticket

    async def curate(
        self,
        *,
        now: datetime,
        days: int = 30,
        archive_after_days: int = 30,
        run_emergence_llm: bool = True,
    ) -> CurateResult:
        """Offline 3-tier Curator: Tier-1 auto soft-archive & local trial + Tier-2 promotions."""
        tickets_created: list[ApprovalTicket] = []
        auto_archived: list[SkillLedgerEntry] = []
        auto_learned: list[SkillLedgerEntry] = []
        warnings: list[str] = []
        archive_proposals = 0
        learn_proposals = 0
        promote_proposals = 0
        pending_ops = self._pending_skill_ops(now=now)

        telemetry_since = now - timedelta(days=max(days, archive_after_days, 365))
        all_metrics = self.telemetry_store.read_range(since=telemetry_since, until=now)
        tz = now.tzinfo or UTC

        # Phase 1: Deterministic retirement & trial promotion scan (0 LLM cost, distilled ONLY)
        for spec in list_available_skills(self.skills_dir):
            if spec.provenance != "distilled" or spec.locked or spec.source_dir is None:
                continue

            matching = [m for m in all_metrics if spec.name in m.skills_used]
            total_runs = len(matching)
            failed_runs = sum(1 for m in matching if m.outcome in ("failed", "aborted_loop"))
            succeeded_runs = sum(
                1 for m in matching if m.outcome in ("succeeded", "paused_resumed")
            )
            last_used = max((m.ts for m in matching), default=None)

            # 1a. Check deterministic retirement triggers
            archive_reason: str | None = None
            if total_runs >= 3 and (failed_runs / total_runs) >= 0.60:
                archive_reason = (
                    f"High failure rate ({failed_runs}/{total_runs} failed/aborted runs)"
                )
            elif not spec.pinned:
                if last_used is not None:
                    last_active = last_used
                else:
                    skill_md = spec.source_dir / "SKILL.md"
                    mtime = skill_md.stat().st_mtime if skill_md.is_file() else now.timestamp()
                    last_active = datetime.fromtimestamp(mtime, tz=tz)
                idle_days = (now - last_active).total_seconds() / 86400.0
                if idle_days >= archive_after_days:
                    archive_reason = f"Idle for {int(idle_days)}d (>= {archive_after_days}d)"

            if archive_reason is not None:
                bound_roles = find_roles_binding_skill(self.home, spec.name)
                edits: list[SkillFileEdit] = [
                    SkillFileEdit(op="archive", target_rel_path=f"skills/{spec.name}")
                ]
                for role_name in bound_roles:
                    unbind = build_role_unbind_edit(
                        self.home, role_name=role_name, skill_name=spec.name
                    )
                    if unbind is not None:
                        edits.append(unbind)
                try:
                    payload = compile_skill_patch(
                        self.home,
                        skill_name=spec.name,
                        scope=spec.scope,
                        ops=edits,
                        enforce_sovereignty=True,
                    )
                    decision = classify_skill_patch_tier(self.home, payload, tainted=False)
                    if decision.tier == "auto_apply":
                        entry = apply_skill_patch_entry(
                            self.home,
                            payload,
                            now=now,
                            approval_id=None,
                            auto_applied=True,
                            note=archive_reason,
                        )
                        self._audit_auto_action(
                            now=now,
                            action="skill_auto_archived",
                            detail=(
                                f"Auto soft-archived {spec.name} ({spec.scope}) "
                                f"ledger={entry.entry_id}: {archive_reason}"
                            ),
                            related_ids=[entry.entry_id],
                        )
                        auto_archived.append(entry)
                    elif (spec.name.lower(), "archive") not in pending_ops:
                        preview = format_skill_patch_preview(
                            payload,
                            tainted=False,
                            tier_reasons=decision.reasons,
                        )
                        ticket = self.approval_queue.enqueue(
                            action_payload=payload,
                            preview=f"Archive Reason: {archive_reason}\n\n{preview}",
                            reason=f"Curator archive+unbind {spec.name}: {archive_reason}"[:300],
                            tainted=False,
                            now=now,
                        )
                        tickets_created.append(ticket)
                        archive_proposals += 1
                        pending_ops.add((spec.name.lower(), "archive"))
                except SkillPatchError as exc:
                    warnings.append(f"Skipped archive for {spec.name!r}: {exc}")
                continue

            # 1b. Trial promotion proposal (Tier 2 ONLY — requires proven telemetry)
            if (
                spec.status == "trial"
                and total_runs >= 3
                and (succeeded_runs / total_runs) >= 0.80
                and (spec.name.lower(), "modify") not in pending_ops
            ):
                try:
                    promoted_md = render_skill_markdown(
                        name=spec.name,
                        description=spec.description,
                        body=spec.body,
                        scope=spec.scope,
                        provenance="distilled",
                        status="active",
                        contains_private_data=spec.contains_private_data,
                        pinned=spec.pinned,
                        locked=spec.locked,
                        workaround_for=spec.workaround_for,
                        evidence_refs=spec.evidence_refs,
                    )
                    payload = compile_skill_patch(
                        self.home,
                        skill_name=spec.name,
                        scope=spec.scope,
                        ops=[
                            SkillFileEdit(
                                op="modify",
                                target_rel_path=f"skills/{spec.name}/SKILL.md",
                                new_content=promoted_md,
                            )
                        ],
                        evidence_ids=spec.evidence_refs,
                        enforce_sovereignty=True,
                    )
                    decision = classify_skill_patch_tier(self.home, payload, tainted=False)
                    rate_pct = int(round((succeeded_runs / total_runs) * 100))
                    promo_note = (
                        f"Trial proven in {total_runs} runs ({succeeded_runs}/{total_runs} "
                        f"succeeded, {rate_pct}%) — promote from trial to active"
                    )
                    preview = format_skill_patch_preview(
                        payload,
                        tainted=False,
                        tier_reasons=decision.reasons,
                    )
                    promo_reason = (
                        f"Promote trial skill {spec.name}: "
                        f"{rate_pct}% ({succeeded_runs}/{total_runs})"
                    )
                    ticket = self.approval_queue.enqueue(
                        action_payload=payload,
                        preview=f"Promotion Evidence: {promo_note}\n\n{preview}",
                        reason=promo_reason[:300],
                        tainted=False,
                        now=now,
                    )
                    tickets_created.append(ticket)
                    promote_proposals += 1
                    pending_ops.add((spec.name.lower(), "modify"))
                except SkillPatchError as exc:
                    warnings.append(f"Skipped promotion proposal for {spec.name!r}: {exc}")

        # Phase 2: Guarded offline emergence (>=2 recurring signals AND >=1 owner-grounded signal)
        if run_emergence_llm:
            recent_events = self.log_store.read_range(
                since=now - timedelta(days=max(1, days)),
                until=now,
            )
            owner_signals: list[LogEvent] = []
            untrusted_signals: list[LogEvent] = []
            for ev in recent_events:
                p = ev.payload
                if isinstance(p, HumanNotePayload):
                    low = p.text.lower()
                    if any(cue in low for cue in _OWNER_FRICTION_CUES):
                        owner_signals.append(ev)
                elif isinstance(p, WorkerOutcomePayload) and p.status in (
                    "failed",
                    "aborted_loop",
                ):
                    if ev.trust == "external_untrusted":
                        untrusted_signals.append(ev)
                    else:
                        owner_signals.append(ev)

            total_signals = len(owner_signals) + len(untrusted_signals)
            if total_signals >= 2 and len(owner_signals) >= 1:
                combined = sorted(
                    [*owner_signals, *untrusted_signals],
                    key=lambda e: e.ts,
                )[-12:]
                taint = TaintContext()
                evidence_by_id: dict[str, LogEvent] = {}
                sig_lines = [
                    self._catalog_context_block(),
                    f"## [Recurring Friction / Failure Signals (last {days}d)]",
                ]
                for ev in combined:
                    evidence_by_id[ev.id] = ev
                    taint.observe_trust(ev.trust, ev.id)
                    sig_lines.append(
                        f"- [{ev.id} | {ev.ts.isoformat(timespec='seconds')} | {ev.kind} | "
                        f"trust={ev.trust}] {extract_searchable_text(ev)[:1000]}"
                    )
                try:
                    res = await self.llm_client.complete_json(
                        system_prompt=CURATE_EMERGE_SYSTEM_PROMPT,
                        user_prompt="\n\n".join(sig_lines),
                        response_model=SkillLearnDraft,
                        temperature=0.0,
                    )
                    draft = res.parsed
                    if draft.should_create and draft.skill_name.strip():
                        cand_name = normalize_skill_name(draft.skill_name)
                        if (cand_name, "create") not in pending_ops and (
                            cand_name,
                            "modify",
                        ) not in pending_ops:
                            routed = self._route_draft(
                                draft,
                                evidence_by_id=evidence_by_id,
                                tainted=taint.tainted,
                                now=now,
                                task_id=None,
                                reason_prefix="Curator emerged skill",
                                allow_auto_apply=True,
                                warnings=warnings,
                            )
                            if routed.outcome == "auto_applied" and routed.ledger_entry is not None:
                                auto_learned.append(routed.ledger_entry)
                            elif routed.ticket is not None:
                                tickets_created.append(routed.ticket)
                                learn_proposals += 1
                except Exception as exc:
                    warnings.append(f"Curator emergence skipped: {exc}")

        summary = (
            f"Curated skills: auto_archived={len(auto_archived)}, "
            f"auto_learned={len(auto_learned)}, "
            f"approval_tickets={len(tickets_created)} "
            f"(archive={archive_proposals}, learn={learn_proposals}, promote={promote_proposals}), "
            f"warnings={len(warnings)}"
        )
        return CurateResult(
            tickets_created=tickets_created,
            auto_archived=auto_archived,
            auto_learned=auto_learned,
            archive_proposals=archive_proposals,
            learn_proposals=learn_proposals,
            promote_proposals=promote_proposals,
            warnings=warnings,
            summary=summary,
        )
