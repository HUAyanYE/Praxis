"""Native-async Log -> L1 incremental projector and slow-track full replay calibrator."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from praxis.config import PraxisConfig
from praxis.errors import ConfigError
from praxis.llm.client import LLMClientProtocol
from praxis.memory.reducer import (
    TYPO_REJECTION_REASONS,
    ReduceResult,
    reduce_state,
)
from praxis.models.router import RoleBoundLLMClient
from praxis.schemas.log import LogEvent, SystemAuditPayload, extract_searchable_text
from praxis.schemas.state import ActiveStateL1, ProjectionBatchOutput
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore, dump_state_yaml

PROJECTOR_SYSTEM_PROMPT = """你是 Praxis 的 L1 状态投影提取器。
给定「当前 L1 状态」和「本批新增 Log 事件」，你只能输出一组严格合法的增量操作原语（ops）
以及无需改变状态的日志 ID（skipped_log_ids）。

铁律：
1. 只提取真实改变当下态势的事件；普通闲聊或无状态跃迁的记录一律放入 skipped_log_ids。
2. 实体对齐铁律：如果新事件涉及 L1 中已存在的事务，必须严格复用已有 id
   （如 thr_xxx / loop_xxx / con_xxx / q_xxx）更新，严禁为同一件事另起新 id。
3. 槽位边界正交：
   - active_threads：球在自己手里的推进中/卡点主线（status 只能为 active 或 blocked）；
     需要用户本人下一步补充信息或执行的动作，直接写在 next_action 中，不要拆成 pending_loops。
   - pending_loops：仅限等待外部他人、第三方机构或后台异步系统回调的挂起项。
   - transient_constraints：仅限用户近期有时效边界的现实约束（精力、日程、考试红线等）；
     严禁将系统本身常驻的协作规则（如只读权限、反迎合、修改 00-Me 需确认）重复抽入此槽。
   - open_questions：纯认知层面的未决问题。
4. 每一条 op 的 source_log_id 必须一字不差地原样复制本批输入中对应的 26 位 ULID，绝不编造。"""


class ProjectRunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    batches_processed: int = 0
    events_consumed: int = 0
    applied_ops: int = 0
    rejected_ops: int = 0
    skipped_events: int = 0
    new_distill_candidates: int = 0
    warnings: list[str] = Field(default_factory=list)
    final_cursor: str | None = None


class StateDiffItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot: str
    item_id: str
    change: str  # added | removed | modified
    detail: str


class RebuildSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    events_replayed: int
    diffs: list[StateDiffItem]
    rebuilt_state: ActiveStateL1
    applied: bool


def _format_batch_prompt(state: ActiveStateL1, batch_events: list[LogEvent]) -> str:
    l1_yaml = dump_state_yaml(state).strip()
    lines = [
        "### 当前 L1 状态 (ActiveStateL1)",
        f"```yaml\n{l1_yaml}\n```",
        "",
        "### 本批新增 Log 事件",
    ]
    for ev in batch_events:
        ts_str = ev.ts.isoformat(timespec="seconds")
        body = extract_searchable_text(ev).replace("\n", " / ")
        lines.append(f"- [{ev.id} | {ts_str} | {ev.trust} | {ev.kind}] {body}")
    return "\n".join(lines)


def compute_state_diff(old: ActiveStateL1, new: ActiveStateL1) -> list[StateDiffItem]:
    """Compute human-readable slot-by-slot diff between old and rebuilt L1 states."""
    diffs: list[StateDiffItem] = []

    def _diff_slot(slot_name: str, old_map: dict[str, str], new_map: dict[str, str]) -> None:
        for item_id in sorted(set(old_map) | set(new_map)):
            if item_id not in old_map:
                diffs.append(
                    StateDiffItem(
                        slot=slot_name,
                        item_id=item_id,
                        change="added",
                        detail=new_map[item_id],
                    )
                )
            elif item_id not in new_map:
                diffs.append(
                    StateDiffItem(
                        slot=slot_name,
                        item_id=item_id,
                        change="removed",
                        detail=old_map[item_id],
                    )
                )
            elif old_map[item_id] != new_map[item_id]:
                diffs.append(
                    StateDiffItem(
                        slot=slot_name,
                        item_id=item_id,
                        change="modified",
                        detail=f"{old_map[item_id]}  ==>  {new_map[item_id]}",
                    )
                )

    _diff_slot(
        "active_threads",
        {
            t.id: (
                f"[{t.status}|locked={t.owner_locked}] {t.title}: {t.state} | next={t.next_action}"
            )
            for t in old.active_threads
        },
        {
            t.id: (
                f"[{t.status}|locked={t.owner_locked}] {t.title}: {t.state} | next={t.next_action}"
            )
            for t in new.active_threads
        },
    )
    _diff_slot(
        "pending_loops",
        {lp.id: f"{lp.waiting_for} (check {lp.check_after})" for lp in old.pending_loops},
        {lp.id: f"{lp.waiting_for} (check {lp.check_after})" for lp in new.pending_loops},
    )
    _diff_slot(
        "transient_constraints",
        {c.id: f"{c.content} (exp {c.expires_at})" for c in old.transient_constraints},
        {c.id: f"{c.content} (exp {c.expires_at})" for c in new.transient_constraints},
    )
    _diff_slot(
        "open_questions",
        {q.id: q.question for q in old.open_questions},
        {q.id: q.question for q in new.open_questions},
    )
    return diffs


class Projector:
    """Async incremental projector + slow-track replay calibrator."""

    def __init__(
        self,
        config: PraxisConfig,
        log_store: LogStore,
        state_store: StateStore,
        llm_client: LLMClientProtocol,
    ) -> None:
        self.config = config
        self.log_store = log_store
        self.state_store = state_store
        self.llm_client = llm_client
        self._lock = asyncio.Lock()

    async def _project_single_batch(
        self,
        state: ActiveStateL1,
        batch_events: list[LogEvent],
        *,
        now: datetime,
    ) -> tuple[ReduceResult, int]:
        user_prompt = _format_batch_prompt(state, batch_events)
        llm_res = await self.llm_client.complete_json(
            system_prompt=PROJECTOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ProjectionBatchOutput,
            temperature=0.0,
        )
        reduce_res = reduce_state(
            state,
            llm_res.parsed.ops,
            batch_events,
            now=now,
            stale_days=self.config.l1.stale_days,
            warn_char_budget=self.config.l1.warn_char_budget,
            max_source_logs_per_item=self.config.l1.max_source_logs_per_item,
        )

        # Tiered rejection handling: retry ONCE in-place ONLY for typo/hallucinated ID errors.
        typo_rejections = [
            r for r in reduce_res.rejected_ops if r.reason in TYPO_REJECTION_REASONS
        ]
        if typo_rejections:
            feedback_lines = [
                f"- op={r.op.op}, id={getattr(r.op, 'id', '')}, "
                f"source_log_id={r.op.source_log_id}, reason={r.reason}"
                for r in typo_rejections
            ]
            retry_prompt = (
                f"{user_prompt}\n\n"
                "### 上一次输出存在以下 ID 核对错误，"
                "请严格从上方原始输入中核对并重新输出完整合法的 JSON：\n"
                + "\n".join(feedback_lines)
            )
            llm_res = await self.llm_client.complete_json(
                system_prompt=PROJECTOR_SYSTEM_PROMPT,
                user_prompt=retry_prompt,
                response_model=ProjectionBatchOutput,
                temperature=0.0,
            )
            reduce_res = reduce_state(
                state,
                llm_res.parsed.ops,
                batch_events,
                now=now,
                stale_days=self.config.l1.stale_days,
                warn_char_budget=self.config.l1.warn_char_budget,
                max_source_logs_per_item=self.config.l1.max_source_logs_per_item,
            )
            still_typo = [
                r for r in reduce_res.rejected_ops if r.reason in TYPO_REJECTION_REASONS
            ]
            if still_typo:
                extra_warns = [
                    f"Op skipped after retry ({r.reason}): {r.op.op} source={r.op.source_log_id}"
                    for r in still_typo
                ]
                reduce_res = reduce_res.model_copy(
                    update={"warnings": [*reduce_res.warnings, *extra_warns]}
                )

        return reduce_res, len(llm_res.parsed.skipped_log_ids)

    async def project_incremental(
        self,
        *,
        now: datetime,
        dry_run: bool = False,
        max_batches: int = 5,
    ) -> ProjectRunSummary:
        async with self._lock:
            return await self._project_incremental_locked(
                now=now,
                dry_run=dry_run,
                max_batches=max_batches,
            )

    def _effective_batch_max_chars(self) -> int:
        if isinstance(self.llm_client, RoleBoundLLMClient):
            _, prof = self.llm_client.active_profile()
            return self.config.batch_max_chars(prof.context_window_tokens)
        return self.config.batch_max_chars()

    async def _project_incremental_locked(
        self,
        *,
        now: datetime,
        dry_run: bool = False,
        max_batches: int = 5,
    ) -> ProjectRunSummary:
        state = self.state_store.load_state(now=now)
        max_chars = self._effective_batch_max_chars()
        limit = self.config.projector.batch_max_events

        batches = 0
        total_events = 0
        total_applied = 0
        total_rejected = 0
        total_skipped = 0
        total_candidates = 0
        all_warnings: list[str] = []

        for _ in range(max_batches):
            batch_events = self.log_store.read_after(
                state.last_log_cursor,
                limit=limit,
                max_chars=max_chars,
                skip_system_audit=True,
            )
            if not batch_events:
                break

            reduce_res, skipped_count = await self._project_single_batch(
                state, batch_events, now=now
            )
            state = reduce_res.new_state
            batches += 1
            total_events += len(batch_events)
            total_applied += len(reduce_res.applied_ops)
            total_rejected += len(reduce_res.rejected_ops)
            total_skipped += skipped_count
            total_candidates += len(reduce_res.distill_candidates)
            all_warnings.extend(reduce_res.warnings)

            if not dry_run:
                # Write side-effect outputs BEFORE advancing cursor in active-state.yaml
                self.state_store.append_distill_candidates(reduce_res.distill_candidates)
                for audit_ev in reduce_res.audit_events:
                    self.log_store.append(audit_ev, force=True)
                self.state_store.save_state(state)

        return ProjectRunSummary(
            batches_processed=batches,
            events_consumed=total_events,
            applied_ops=total_applied,
            rejected_ops=total_rejected,
            skipped_events=total_skipped,
            new_distill_candidates=total_candidates,
            warnings=all_warnings,
            final_cursor=state.last_log_cursor,
        )

    async def rebuild_l1(
        self,
        *,
        now: datetime,
        days: int = 14,
        apply: bool = False,
    ) -> RebuildSummary:
        if days < 1:
            raise ValueError("rebuild_l1 `days` must be >= 1.")
        try:
            old_state = self.state_store.load_state(now=now)
        except ConfigError:
            # Allow `rebuild-l1 --apply` to recover cleanly from a corrupted active-state.yaml
            old_state = ActiveStateL1(updated_at=now)
        today = now.date()
        # Preserve ALL unclosed pending_loops (including overdue ones) and unexpired constraints
        preserved_loops = list(old_state.pending_loops)
        preserved_constraints = [
            c for c in old_state.transient_constraints if c.expires_at >= today
        ]
        seed_state = ActiveStateL1(
            updated_at=now,
            pending_loops=preserved_loops,
            transient_constraints=preserved_constraints,
        )

        since = now - timedelta(days=days)
        events = self.log_store.read_range(since=since, until=now, skip_system_audit=True)
        max_events = self.config.projector.batch_max_events
        max_chars = self._effective_batch_max_chars()

        current = seed_state
        idx = 0
        while idx < len(events):
            chunk: list[LogEvent] = []
            chunk_chars = 0
            while idx < len(events) and len(chunk) < max_events:
                ev = events[idx]
                ev_chars = len(extract_searchable_text(ev)) + 120
                if chunk and chunk_chars + ev_chars > max_chars:
                    break
                chunk.append(ev)
                chunk_chars += ev_chars
                idx += 1
            reduce_res, _ = await self._project_single_batch(current, chunk, now=now)
            current = reduce_res.new_state

        replayed_max_id = max((e.id for e in events), default=None)
        cursor_candidate = replayed_max_id or old_state.last_log_cursor
        if cursor_candidate is not None:
            current = current.model_copy(
                update={"last_log_cursor": cursor_candidate, "updated_at": now}
            )

        diffs = compute_state_diff(old_state, current)
        if apply:
            self.state_store.save_state(current)
            audit_ev = LogEvent(
                id=new_ulid(now),
                ts=now,
                kind="system_audit",
                trust="derived",
                payload=SystemAuditPayload(
                    action="rebuild_l1",
                    detail=f"Rebuilt L1 from last {days} days ({len(events)} events, "
                    f"{len(diffs)} diffs).",
                ),
            )
            self.log_store.append(audit_ev, force=True)

        return RebuildSummary(
            events_replayed=len(events),
            diffs=diffs,
            rebuilt_state=current,
            applied=apply,
        )
