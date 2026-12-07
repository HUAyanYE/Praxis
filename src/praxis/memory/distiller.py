"""Two-stage L2 -> L3 offline sleep distiller with belief conflict detection."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from praxis.config import PraxisConfig
from praxis.errors import PathTraversalError, WikiPatchError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext, evaluate_policy
from praxis.gatekeeper.wiki_patcher import compile_ops
from praxis.llm.client import LLMClientProtocol
from praxis.schemas.approval import (
    ApprovalTicket,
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
    parts = [p for p in normalized.split("/") if p]
    if not parts:
        return "other"
    if normalized == "AGENTS.md":
        return "AGENTS.md"
    if parts[0] == "00-Me":
        return "00-Me"
    if parts[0] == "20-Inbox":
        return "20-Inbox"
    if parts[0] == "10-Topics":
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
                valid_ids.add(lid)
                if lid not in event_by_id:
                    missing_candidate_log_ids.add(lid)

        if missing_candidate_log_ids:
            for ev in self.log_store.iter_all():
                if ev.id in missing_candidate_log_ids:
                    taint.observe_trust(ev.trust, ev.id)
                    missing_candidate_log_ids.discard(ev.id)
                    if not missing_candidate_log_ids:
                        break

        return taint, valid_ids

    async def _compile_with_single_repair(
        self,
        *,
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
            warnings.append(f"Stage B initial compile failed ({exc}); requesting 1x LLM repair.")
            repair_prompt = (
                f"{stage_b_user_prompt}\n\n"
                "### PREVIOUS OUTPUT FAILED DETERMINISTIC PATCH COMPILATION\n"
                f"Error: {exc}\n"
                "Please fix ONLY the failing edit(s) (ensure exact verbatim target_exact "
                "and valid 3-field frontmatter for create_file) and return the complete JSON."
            )
            repaired = await self.llm_client.complete_json(
                system_prompt=STAGE_B_SYSTEM_PROMPT,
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
        max_files = self.config.distiller.max_wiki_files_per_run

        candidates = self.state_store.load_unconsumed_distill_candidates()
        since = now - timedelta(days=lookback)
        events = self.log_store.read_range(since, now, skip_system_audit=True)

        if not candidates and not events:
            return DistillResult(
                nothing_to_distill_reason="No recent logs or unconsumed distill candidates."
            )

        taint, valid_log_ids = self._collect_taint_and_valid_ids(candidates, events)
        warnings: list[str] = []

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
            stage_b_user_prompt=stage_b_prompt,
            initial=stage_b_res.parsed,
            warnings=warnings,
        )

        # Deterministic validation of BeliefConflict evidence IDs
        verified_conflicts: list[BeliefConflict] = []
        for conflict in stage_b_out.belief_conflicts:
            if conflict.new_evidence_log_id not in valid_log_ids:
                warnings.append(
                    f"Dropped hallucinated belief_conflict evidence ID "
                    f"{conflict.new_evidence_log_id!r} for {conflict.wiki_rel_path!r}."
                )
                continue
            verified_conflicts.append(conflict)

        if not stage_b_out.wiki_edits:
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

        # Group edits by target governance directory so user can approve/reject granularly
        grouped_ops: dict[str, list[WikiEditOp]] = defaultdict(list)
        for op in stage_b_out.wiki_edits:
            grouped_ops[ticket_group_key(op.rel_path)].append(op)

        candidate_ids = [c.candidate_id for c in candidates]
        source_log_list = sorted(valid_log_ids)
        tickets_created: list[ApprovalTicket] = []

        for group, group_ops in grouped_ops.items():
            # Evaluate deterministic policy on every target in the group
            denied_paths = [
                op.rel_path
                for op in group_ops
                if evaluate_policy(
                    "wiki_apply_patch",
                    op.rel_path,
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

            try:
                compiled_patches = compile_ops(self.config.paths.wiki_dir, group_ops)
            except (WikiPatchError, PathTraversalError) as exc:
                warnings.append(f"Skipped group {group!r} due to patch compile error: {exc}")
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
                reason=f"Distill L2->L3 update for {group} ({len(compiled_patches)} file(s))",
                tainted=taint.tainted,
                now=now,
            )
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
