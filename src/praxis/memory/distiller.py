"""Two-stage L2 -> L3 offline sleep distiller with belief conflict detection."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from praxis.config import PraxisConfig
from praxis.errors import ApprovalStateError, PathTraversalError, WikiPatchError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext, evaluate_policy
from praxis.gatekeeper.wiki_patcher import compile_ops, safe_wiki_path
from praxis.llm.client import LLMClientProtocol
from praxis.schemas.approval import (
    ApprovalTicket,
    CompiledWikiPatch,
    WikiEditOp,
    WikiPatchActionPayload,
)
from praxis.schemas.log import LogEvent, extract_searchable_text
from praxis.schemas.state import DistillCandidate
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader

STAGE_A_SYSTEM_PROMPT = """你是 Praxis 的 L2 → L3 知识蒸馏路由器（Stage A：粗筛定位）。
你会收到：
1. PersonalWiki 的常驻地图与核心文件（AGENTS.md、00-Me/profile.md、00-Me/principles.md）
2. PersonalWiki 当前已存在的全部 Markdown 相对路径列表
3. 待消费的蒸馏候选（distill-queue）与最近一段时间的 PersonalLog 事件流水

任务：
- 判断哪些已有 Wiki 文件需要进入 Stage B 精读，以便更新、修订或检测旧观点冲突。
- 只从“已存在的文件路径列表”中挑选，严禁编造不存在的路径。
- 最多选择 {max_files} 篇最相关的文件；如果近期日志没有任何值得沉淀进长期知识库的内容，返回空列表。
- 输出严格符合 JSON Schema。"""

STAGE_B_SYSTEM_PROMPT = """你是 Praxis 的 L2 → L3 知识蒸馏引擎（Stage B：精读提纯 + 信念冲突检测）。

核心纪律（必须严格遵循 00-Me/principles.md 深度红线）：
1. **反浅薄与正交边界**：严禁把流水账复述成要点清单。写入 10-Topics/ 的内容必须深入
   核心矛盾、失效机理、代价权衡与适用边界；涉及用户个人底线或长期认知的变更单独改 00-Me/。
   具体日程表、短期进度/估分、个人待办（如查分/请假）属于 L1/Log 时间切片，严禁写入 Wiki。
2. **反过早抽象与目录膨胀（极重要）**：
   - 未经真实实践验证的单次方法推演、假设或零碎灵感，必须先落入 `20-Inbox/` 孵化；
   - 严禁仅凭单次对话就在 `10-Topics/` 下新建一级主题目录；已有主题优先就地深化修订。
3. **结构化编辑原语（绝不写行号 diff）**：
   - `create_file`：仅限 `10-Topics/<topic>/*.md` 或 `20-Inbox/*.md`，
     顶部必须含 3 行 YAML Frontmatter（`type`、`updated`、`summary`）。
   - `replace_block`：`target_exact` 必须逐字精确拷贝原文中**唯一出现 1 次**的片段（含换行与标点）。
   - `append_section`：向已有文件末尾追加段落或索引行。
   - `delete_file`：严禁删除 `AGENTS.md` 或 `00-Me/*`。
4. **信念冲突检测（belief_conflicts）**：
   - 若新日志事实直接推翻或与已有 Wiki 观点矛盾，记录在 `belief_conflicts` 中，
     并优先用 `replace_block` 就地修订旧观点，而非只在文末 `append_section` 堆砌矛盾内容。
   - `new_evidence_log_id` 必须是本次输入日志中真实存在的 26 位 ULID，严禁编造！
5. **宁缺毋滥**：如果没有高价值长期沉淀内容，返回空 `wiki_edits`
   并填写 `nothing_to_distill_reason`。"""

REVISE_SYSTEM_PROMPT = """你是 Praxis 的 L2 → L3 蒸馏草稿修订器。
用户（owner）刚刚审查了一张待审批的 PersonalWiki 补丁草稿，并给出了明确的修改批注。

任务与红线：
1. **严格执行用户的批注要求**（例如降级改落 `20-Inbox/`、删改段落、修正逻辑矛盾、改文件名等），
   彻底吸收改写摩擦，产出可直接签字放行的最终草稿。
2. **结构化编辑原语（绝不写行号 diff）**：
   - `create_file`：仅限 `10-Topics/<topic>/*.md` 或 `20-Inbox/*.md`，
     顶部必须含 3 行 YAML Frontmatter（`type`、`updated`、`summary`）。
   - `replace_block`：`target_exact` 必须逐字精确拷贝磁盘现有原文中**唯一出现 1 次**的片段。
   - `append_section`：向已有文件末尾追加段落或表格行。
   - `delete_file`：严禁删除 `AGENTS.md` 或 `00-Me/*`。
3. 遵循 `00-Me/principles.md` 深度红线：消除自相矛盾与废话，保留锋利判断与适用边界。
4. 如果用户批注意味着本次无需写入任何 Wiki 文件，返回空 `wiki_edits`
   并填写 `nothing_to_distill_reason`。"""


class BeliefConflict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wiki_rel_path: str = Field(min_length=1, max_length=260)
    old_claim_excerpt: str = Field(min_length=1, max_length=600)
    new_evidence_log_id: str = Field(min_length=1, max_length=64)
    conflict_explanation: str = Field(min_length=1, max_length=800)
    suggested_direction: str = Field(min_length=1, max_length=400)


class DistillStageAOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wiki_paths_to_read: list[str] = Field(default_factory=list[str], max_length=32)
    focus_summary: str = Field(default="", max_length=1000)


class DistillStageBOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wiki_edits: list[WikiEditOp] = Field(default_factory=list[WikiEditOp])
    belief_conflicts: list[BeliefConflict] = Field(default_factory=list[BeliefConflict])
    commit_message: str = Field(
        default="chore(distill): update knowledge from recent logs",
        min_length=1,
        max_length=160,
    )
    nothing_to_distill_reason: str | None = None


class DistillResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    events_scanned: int = 0
    candidates_scanned: int = 0
    wiki_files_read: list[str] = Field(default_factory=list[str])
    tickets_created: list[ApprovalTicket] = Field(default_factory=list[ApprovalTicket])
    belief_conflicts: list[BeliefConflict] = Field(default_factory=list[BeliefConflict])
    tainted: bool = False
    warnings: list[str] = Field(default_factory=list[str])
    nothing_to_distill_reason: str | None = None


def ticket_group_key(rel_path: str) -> str:
    """Group Wiki edits by top-level governance boundary for fine-grained approval."""
    normalized = rel_path.replace("\\", "/").strip()
    parts = [p for p in normalized.split("/") if p and p != "."]
    if not parts:
        return "other"
    first_lower = parts[0].lower()
    if len(parts) == 1 and first_lower == "agents.md":
        return "AGENTS.md"
    if first_lower == "00-me":
        return "00-Me"
    if first_lower == "20-inbox":
        return "20-Inbox"
    if first_lower == "10-topics":
        if len(parts) >= 2:
            return f"10-Topics/{parts[1]}"
        return "10-Topics"
    return parts[0]


def _format_inputs_for_prompt(
    candidates: list[DistillCandidate],
    events: list[LogEvent],
) -> str:
    lines: list[str] = []
    if candidates:
        lines.append("### Unconsumed Distill Candidates (distill-queue.json)")
        for c in candidates:
            logs_str = ", ".join(c.source_logs)
            lines.append(
                f"- [{c.candidate_id} | {c.origin_kind}:{c.origin_id}] "
                f"{c.title_or_question} => {c.resolution} (source_logs: {logs_str})"
            )
    if events:
        lines.append("\n### Recent PersonalLog Events")
        for ev in events:
            ts_str = ev.ts.isoformat(timespec="seconds")
            body = extract_searchable_text(ev).replace("\n", " ")
            lines.append(f"- [{ev.id} | {ts_str} | {ev.kind} | trust={ev.trust}] {body}")
    return "\n".join(lines)


def _format_preview(
    group: str,
    diffs: list[str],
    conflicts: list[BeliefConflict],
    tainted: bool,
) -> str:
    parts: list[str] = []
    if tainted:
        parts.append("[TAINTED INPUT: Contains external_untrusted evidence — verify carefully]")
    parts.append(f"Target Group: {group}")
    if conflicts:
        parts.append("\nBelief Conflicts Detected:")
        for c in conflicts:
            parts.append(
                f"  - {c.wiki_rel_path} (evidence={c.new_evidence_log_id}): "
                f"{c.conflict_explanation} -> {c.suggested_direction}"
            )
    parts.append("\nUnified Diff:")
    parts.extend(d.rstrip() for d in diffs if d.strip())
    return "\n".join(parts)


class Distiller:
    """Two-stage offline L2 -> L3 distiller that ONLY enqueues hash-locked ApprovalTickets."""

    def __init__(
        self,
        *,
        config: PraxisConfig,
        log_store: LogStore,
        state_store: StateStore,
        wiki_reader: WikiReader,
        approval_queue: ApprovalQueue,
        llm_client: LLMClientProtocol,
    ) -> None:
        self.config = config
        self.log_store = log_store
        self.state_store = state_store
        self.wiki_reader = wiki_reader
        self.approval_queue = approval_queue
        self.llm_client = llm_client

    def _collect_taint_and_valid_ids(
        self,
        candidates: list[DistillCandidate],
        events: list[LogEvent],
        warnings: list[str] | None = None,
    ) -> tuple[TaintContext, set[str]]:
        taint = TaintContext()
        event_by_id: dict[str, LogEvent] = {}
        for ev in events:
            event_by_id[ev.id] = ev
            taint.observe_trust(ev.trust, ev.id)

        valid_ids = set(event_by_id.keys())
        missing_candidate_log_ids: set[str] = set()
        for c in candidates:
            for lid in c.source_logs:
                if lid not in event_by_id:
                    missing_candidate_log_ids.add(lid)

        if missing_candidate_log_ids:
            for ev in self.log_store.iter_all():
                if ev.id in missing_candidate_log_ids:
                    taint.observe_trust(ev.trust, ev.id)
                    valid_ids.add(ev.id)
                    missing_candidate_log_ids.discard(ev.id)
                    if not missing_candidate_log_ids:
                        break

        # Fail closed: unverified candidate source_logs cannot be treated as clean or valid
        for unverified_id in sorted(missing_candidate_log_ids):
            taint.mark_tainted(f"unverified_candidate_log:{unverified_id}")
            if warnings is not None:
                warnings.append(
                    f"Candidate referenced missing log ID {unverified_id!r}; marked run tainted."
                )

        return taint, valid_ids

    async def _compile_with_single_repair(
        self,
        *,
        system_prompt: str,
        stage_b_user_prompt: str,
        initial: DistillStageBOutput,
        warnings: list[str],
    ) -> DistillStageBOutput:
        if not initial.wiki_edits:
            return initial
        try:
            compile_ops(self.config.paths.wiki_dir, initial.wiki_edits)
            return initial
        except (WikiPatchError, PathTraversalError) as exc:
            warnings.append(f"Initial patch compile failed ({exc}); requesting 1x LLM repair.")
            repair_prompt = (
                f"{stage_b_user_prompt}\n\n"
                "### PREVIOUS OUTPUT FAILED DETERMINISTIC PATCH COMPILATION\n"
                f"Error: {exc}\n"
                "Please fix ONLY the failing edit(s) (ensure exact verbatim target_exact "
                "and valid 3-field frontmatter for create_file) and return the complete JSON."
            )
            repaired = await self.llm_client.complete_json(
                system_prompt=system_prompt,
                user_prompt=repair_prompt,
                response_model=DistillStageBOutput,
                temperature=0.0,
            )
            return repaired.parsed

    async def run_distill(
        self,
        *,
        now: datetime,
        days: int | None = None,
    ) -> DistillResult:
        lookback = days if days is not None else self.config.distiller.lookback_days
        if lookback < 1:
            raise ValueError(f"distill lookback days must be >= 1, got {lookback}.")
        max_files = self.config.distiller.max_wiki_files_per_run

        candidates = self.state_store.load_unconsumed_distill_candidates()
        since = now - timedelta(days=lookback)
        events = self.log_store.read_range(since, now, skip_system_audit=True)

        if not candidates and not events:
            return DistillResult(
                nothing_to_distill_reason="No recent logs or unconsumed distill candidates."
            )

        warnings: list[str] = []
        taint, valid_log_ids = self._collect_taint_and_valid_ids(
            candidates, events, warnings=warnings
        )

        # --- Stage A: Coarse routing against resident files + available file catalog ---
        resident = self.wiki_reader.load_resident_files()
        available_files = self.wiki_reader.list_markdown_files()
        available_set = set(available_files)

        stage_a_parts: list[str] = []
        for rel, content in resident.items():
            if content.strip():
                stage_a_parts.append(f"## [Resident Wiki: {rel}]\n{content.strip()}")
        stage_a_parts.append(
            "## [All Existing PersonalWiki Markdown Files]\n"
            + ("\n".join(f"- {p}" for p in available_files) or "(none)")
        )
        inputs_block = _format_inputs_for_prompt(candidates, events)
        stage_a_parts.append(f"## [Inputs to Distill]\n{inputs_block}")

        stage_a_res = await self.llm_client.complete_json(
            system_prompt=STAGE_A_SYSTEM_PROMPT.format(max_files=max_files),
            user_prompt="\n\n".join(stage_a_parts),
            response_model=DistillStageAOutput,
            temperature=0.0,
        )

        selected_paths: list[str] = []
        for raw_path in stage_a_res.parsed.wiki_paths_to_read:
            norm = raw_path.replace("\\", "/").strip()
            if norm not in available_set:
                warnings.append(f"Stage A suggested nonexistent wiki path {norm!r}; ignored.")
                continue
            if norm not in selected_paths:
                selected_paths.append(norm)
            if len(selected_paths) >= max_files:
                break

        # --- Stage B: Deep reading + structured edit synthesis + belief conflict detection ---
        stage_b_parts: list[str] = [
            f"## [Stage A Focus]\n{stage_a_res.parsed.focus_summary or '(none)'}"
        ]
        if resident.get("00-Me/principles.md", "").strip():
            stage_b_parts.append(
                f"## [Core Principles (00-Me/principles.md)]\n"
                f"{resident['00-Me/principles.md'].strip()}"
            )
        if resident.get("AGENTS.md", "").strip():
            stage_b_parts.append(f"## [Wiki Map (AGENTS.md)]\n{resident['AGENTS.md'].strip()}")
        stage_b_parts.append(
            "## [All Existing PersonalWiki Markdown Files]\n"
            + ("\n".join(f"- {p}" for p in available_files) or "(none)")
        )
        stage_b_parts.append(f"## [Inputs to Distill]\n{inputs_block}")

        read_files: list[str] = []
        for rel in selected_paths:
            try:
                content = self.wiki_reader.read_file(rel)
            except (PathTraversalError, FileNotFoundError) as exc:
                warnings.append(f"Failed to read selected wiki file {rel!r}: {exc}")
                continue
            read_files.append(rel)
            stage_b_parts.append(f"## [Full Wiki File: {rel}]\n{content}")

        stage_b_prompt = "\n\n".join(stage_b_parts)
        stage_b_res = await self.llm_client.complete_json(
            system_prompt=STAGE_B_SYSTEM_PROMPT,
            user_prompt=stage_b_prompt,
            response_model=DistillStageBOutput,
            temperature=0.0,
        )
        stage_b_out = await self._compile_with_single_repair(
            system_prompt=STAGE_B_SYSTEM_PROMPT,
            stage_b_user_prompt=stage_b_prompt,
            initial=stage_b_res.parsed,
            warnings=warnings,
        )

        # Deterministic validation of BeliefConflict evidence IDs and target paths
        edit_targets = {op.rel_path.replace("\\", "/").strip() for op in stage_b_out.wiki_edits}
        verified_conflicts: list[BeliefConflict] = []
        for conflict in stage_b_out.belief_conflicts:
            if conflict.new_evidence_log_id not in valid_log_ids:
                warnings.append(
                    f"Dropped hallucinated belief_conflict evidence ID "
                    f"{conflict.new_evidence_log_id!r} for {conflict.wiki_rel_path!r}."
                )
                continue
            norm_conflict_path = conflict.wiki_rel_path.replace("\\", "/").strip()
            if norm_conflict_path not in available_set and norm_conflict_path not in edit_targets:
                warnings.append(
                    f"Dropped belief_conflict targeting nonexistent wiki path "
                    f"{conflict.wiki_rel_path!r}."
                )
                continue
            verified_conflicts.append(conflict)

        if not stage_b_out.wiki_edits:
            if candidates:
                self.state_store.mark_distill_candidates_consumed(
                    [c.candidate_id for c in candidates]
                )
                warnings.append(
                    f"Dismissed {len(candidates)} distill candidate(s) after Stage B proposed "
                    "no PersonalWiki edits."
                )
            return DistillResult(
                events_scanned=len(events),
                candidates_scanned=len(candidates),
                wiki_files_read=read_files,
                tickets_created=[],
                belief_conflicts=verified_conflicts,
                tainted=taint.tainted,
                warnings=warnings,
                nothing_to_distill_reason=(
                    stage_b_out.nothing_to_distill_reason
                    or "No PersonalWiki edits proposed."
                ),
            )

        # Resolve symlinks & group edits by canonical governance boundary
        grouped_ops: dict[str, list[tuple[str, WikiEditOp]]] = defaultdict(list)
        for op in stage_b_out.wiki_edits:
            try:
                norm_rel, _ = safe_wiki_path(self.config.paths.wiki_dir, op.rel_path)
            except PathTraversalError as exc:
                warnings.append(f"Policy denied unsafe wiki edit path {op.rel_path!r}: {exc}")
                continue
            grouped_ops[ticket_group_key(norm_rel)].append((norm_rel, op))

        # Build deduplication map of existing pending wiki_apply_patch target file sets
        pending_target_sets: dict[frozenset[str], str] = {}
        for existing_ticket in self.approval_queue.list_pending(now=now):
            if isinstance(existing_ticket.action_payload, WikiPatchActionPayload):
                target_set = frozenset(
                    p.rel_path.lower() for p in existing_ticket.action_payload.patches
                )
                pending_target_sets[target_set] = existing_ticket.approval_id

        candidate_ids = [c.candidate_id for c in candidates]
        source_log_list = sorted(valid_log_ids)
        tickets_created: list[ApprovalTicket] = []

        for group, group_entries in grouped_ops.items():
            # Evaluate deterministic policy on canonical resolved paths in the group
            denied_paths = [
                norm_rel
                for norm_rel, _ in group_entries
                if evaluate_policy(
                    "wiki_apply_patch",
                    norm_rel,
                    tainted=taint.tainted,
                    auto_allow_clean_inbox_write=self.config.gatekeeper.auto_allow_clean_inbox_write,
                )
                == "deny"
            ]
            if denied_paths:
                warnings.append(
                    f"Policy denied wiki_apply_patch for group {group!r}: {denied_paths}"
                )
                continue

            group_ops = [op for _, op in group_entries]
            try:
                compiled_patches = compile_ops(self.config.paths.wiki_dir, group_ops)
            except (WikiPatchError, PathTraversalError) as exc:
                warnings.append(f"Skipped group {group!r} due to patch compile error: {exc}")
                continue

            patch_target_set = frozenset(p.rel_path.lower() for p in compiled_patches)
            if patch_target_set in pending_target_sets:
                dup_id = pending_target_sets[patch_target_set]
                warnings.append(
                    f"Skipped duplicate pending wiki_apply_patch for group {group!r} "
                    f"(already pending as {dup_id})."
                )
                continue

            group_files = {p.rel_path for p in compiled_patches}
            group_conflicts = [
                c
                for c in verified_conflicts
                if c.wiki_rel_path.replace("\\", "/") in group_files
                or ticket_group_key(c.wiki_rel_path) == group
            ]

            commit_msg = f"{stage_b_out.commit_message} [{group}]"[:160]
            action_payload = WikiPatchActionPayload(
                patches=compiled_patches,
                commit_message=commit_msg,
                source_logs=source_log_list,
                distill_candidate_ids=candidate_ids,
            )
            preview = _format_preview(
                group=group,
                diffs=[p.unified_diff for p in compiled_patches],
                conflicts=group_conflicts,
                tainted=taint.tainted,
            )
            ticket = self.approval_queue.enqueue(
                action_payload=action_payload,
                preview=preview,
                reason=f"Distill L2->L3 update for {group} ({len(compiled_patches)} file(s))"[:300],
                tainted=taint.tainted,
                now=now,
            )
            pending_target_sets[patch_target_set] = ticket.approval_id
            tickets_created.append(ticket)

        return DistillResult(
            events_scanned=len(events),
            candidates_scanned=len(candidates),
            wiki_files_read=read_files,
            tickets_created=tickets_created,
            belief_conflicts=verified_conflicts,
            tainted=taint.tainted,
            warnings=warnings,
            nothing_to_distill_reason=None,
        )

    async def revise_ticket(
        self,
        approval_id: str,
        *,
        instruction: str,
        now: datetime,
    ) -> DistillResult:
        """Revise a pending wiki_apply_patch ticket using owner instruction and re-enqueue."""
        clean_instruction = instruction.strip()
        if not clean_instruction:
            raise ValueError("Revision instruction must not be empty.")
        # Fail fast if revision instruction violates sensitive-data guard (before LLM or mutations)
        self.log_store.check_text_guard(clean_instruction)

        orig_ticket = self.approval_queue.verify_pending_unmodified(approval_id, now=now)
        orig_payload = orig_ticket.action_payload
        if not isinstance(orig_payload, WikiPatchActionPayload):
            raise ApprovalStateError(
                "Only wiki_apply_patch tickets support interactive revision "
                f"(got {orig_ticket.action_type!r})."
            )

        resident = self.wiki_reader.load_resident_files()
        available_files = self.wiki_reader.list_markdown_files()
        available_set = set(available_files)
        warnings: list[str] = []
        read_files: list[str] = []
        loaded_disk_files: set[str] = set()

        prompt_parts: list[str] = []
        if resident.get("00-Me/principles.md", "").strip():
            prompt_parts.append(
                f"## [Core Principles (00-Me/principles.md)]\n"
                f"{resident['00-Me/principles.md'].strip()}"
            )
        if resident.get("AGENTS.md", "").strip():
            prompt_parts.append(f"## [Wiki Map (AGENTS.md)]\n{resident['AGENTS.md'].strip()}")
        prompt_parts.append(
            "## [All Existing PersonalWiki Markdown Files]\n"
            + ("\n".join(f"- {p}" for p in available_files) or "(none)")
        )

        # Include current disk contents of any existing files touched by the original draft
        for patch in orig_payload.patches:
            if patch.op in ("modify", "delete") and patch.rel_path not in loaded_disk_files:
                try:
                    disk_text = self.wiki_reader.read_file(patch.rel_path)
                    read_files.append(patch.rel_path)
                    loaded_disk_files.add(patch.rel_path)
                    prompt_parts.append(
                        f"## [Current Disk Wiki File: {patch.rel_path}]\n{disk_text}"
                    )
                except (PathTraversalError, FileNotFoundError) as exc:
                    warnings.append(f"Could not read existing file {patch.rel_path!r}: {exc}")

        # Also load any existing file explicitly referenced in owner's cross-file instruction
        lower_inst = clean_instruction.lower()
        for rel in available_files:
            if rel in loaded_disk_files:
                continue
            if rel.lower() in lower_inst and len(loaded_disk_files) < 8:
                try:
                    disk_text = self.wiki_reader.read_file(rel)
                    read_files.append(rel)
                    loaded_disk_files.add(rel)
                    prompt_parts.append(f"## [Referenced Disk Wiki File: {rel}]\n{disk_text}")
                except (PathTraversalError, FileNotFoundError):
                    pass

        draft_lines: list[str] = [
            f"## [Original Draft Ticket {orig_ticket.approval_id}]",
            f"Reason: {orig_ticket.reason}",
        ]
        for patch in orig_payload.patches:
            draft_lines.append(f"\n### Patch: {patch.op} {patch.rel_path}")
            if patch.new_content is not None:
                draft_lines.append(patch.new_content.rstrip())
            else:
                draft_lines.append(patch.unified_diff.rstrip())
        prompt_parts.append("\n".join(draft_lines))
        prompt_parts.append(
            f"## [Owner Revision Instruction (Authoritative, trust=owner)]\n{clean_instruction}"
        )

        user_prompt = "\n\n".join(prompt_parts)
        res = await self.llm_client.complete_json(
            system_prompt=REVISE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=DistillStageBOutput,
            temperature=0.0,
        )
        revised_out = await self._compile_with_single_repair(
            system_prompt=REVISE_SYSTEM_PROMPT,
            stage_b_user_prompt=user_prompt,
            initial=res.parsed,
            warnings=warnings,
        )

        valid_log_ids = set(orig_payload.source_logs)
        revised_targets = {op.rel_path.replace("\\", "/").strip() for op in revised_out.wiki_edits}
        verified_conflicts = [
            c
            for c in revised_out.belief_conflicts
            if c.new_evidence_log_id in valid_log_ids
            and (
                c.wiki_rel_path.replace("\\", "/").strip() in available_set
                or c.wiki_rel_path.replace("\\", "/").strip() in revised_targets
            )
        ]

        if not revised_out.wiki_edits:
            self.approval_queue.reject(
                approval_id,
                reason=f"[Revised -> Dropped] {clean_instruction}",
                now=now,
            )
            return DistillResult(
                wiki_files_read=read_files,
                tickets_created=[],
                belief_conflicts=verified_conflicts,
                tainted=orig_ticket.tainted,
                warnings=warnings,
                nothing_to_distill_reason=(
                    revised_out.nothing_to_distill_reason
                    or "Revised draft dropped all Wiki edits per owner instruction."
                ),
            )

        grouped_ops: dict[str, list[tuple[str, WikiEditOp]]] = defaultdict(list)
        for op in revised_out.wiki_edits:
            norm_rel, _ = safe_wiki_path(self.config.paths.wiki_dir, op.rel_path)
            grouped_ops[ticket_group_key(norm_rel)].append((norm_rel, op))

        # Compile ALL groups BEFORE enqueuing or superseding so errors leave original untouched
        prepared: list[tuple[str, list[CompiledWikiPatch], list[BeliefConflict]]] = []
        for group, group_entries in grouped_ops.items():
            denied_paths = [
                norm_rel
                for norm_rel, _ in group_entries
                if evaluate_policy(
                    "wiki_apply_patch",
                    norm_rel,
                    tainted=orig_ticket.tainted,
                    auto_allow_clean_inbox_write=self.config.gatekeeper.auto_allow_clean_inbox_write,
                )
                == "deny"
            ]
            if denied_paths:
                warnings.append(
                    f"Policy denied revised wiki_apply_patch for group {group!r}: {denied_paths}"
                )
                continue
            compiled_patches = compile_ops(
                self.config.paths.wiki_dir, [op for _, op in group_entries]
            )
            group_files = {p.rel_path for p in compiled_patches}
            group_conflicts = [
                c
                for c in verified_conflicts
                if c.wiki_rel_path.replace("\\", "/") in group_files
                or ticket_group_key(c.wiki_rel_path) == group
            ]
            prepared.append((group, compiled_patches, group_conflicts))

        if not prepared:
            raise WikiPatchError("Revised draft produced no policy-permitted compilable patches.")

        # Enqueue ALL replacement tickets FIRST so failures never destroy the original ticket,
        # and so rejecting the original ticket preserves shared distill_candidate_ids.
        tickets_created: list[ApprovalTicket] = []
        for group, compiled_patches, group_conflicts in prepared:
            commit_msg = f"{revised_out.commit_message} [{group}]"[:160]
            action_payload = WikiPatchActionPayload(
                patches=compiled_patches,
                commit_message=commit_msg,
                source_logs=list(orig_payload.source_logs),
                distill_candidate_ids=list(orig_payload.distill_candidate_ids),
            )
            preview = _format_preview(
                group=group,
                diffs=[p.unified_diff for p in compiled_patches],
                conflicts=group_conflicts,
                tainted=orig_ticket.tainted,
            )
            ticket = self.approval_queue.enqueue(
                action_payload=action_payload,
                preview=preview,
                reason=(
                    f"Revised from {approval_id} for {group} ({len(compiled_patches)} file(s))"
                )[:300],
                tainted=orig_ticket.tainted,
                now=now,
            )
            tickets_created.append(ticket)

        # Now safely supersede original ticket and log owner revision feedback
        self.approval_queue.reject(
            approval_id,
            reason=f"[Revised] {clean_instruction}",
            now=now,
        )

        return DistillResult(
            wiki_files_read=read_files,
            tickets_created=tickets_created,
            belief_conflicts=verified_conflicts,
            tainted=orig_ticket.tainted,
            warnings=warnings,
            nothing_to_distill_reason=None,
        )
