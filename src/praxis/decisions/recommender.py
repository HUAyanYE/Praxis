"""Proactive DecisionRecommender implementing the Necessary x Useful dual funnel (M6b)."""

from __future__ import annotations

import contextlib
import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from praxis.config import PraxisConfig
from praxis.decisions.boundary import DecisionBoundaryStore, normalize_pattern_key
from praxis.decisions.store import DecisionStore
from praxis.llm.client import LLMClientProtocol
from praxis.schemas.decision import (
    DecisionCard,
    DecisionOption,
    DecisionUrgency,
    NecessityTrigger,
    RecommendResult,
)
from praxis.schemas.log import ExternalEventPayload, LogEvent
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.worktree_ops import list_worktrees

RECOMMEND_SYSTEM_PROMPT = """你是 Praxis 的主动决策推荐引擎（Necessary × Useful 双漏斗）。
你会收到前置降噪后的外部/本地信号、运行或滞留的 Worker 状态、L1 活跃黑板停滞事项，
以及用户的核心原则与历史决策边界偏好。

铁律（宁缺毋滥）：
1. **必要（Necessary）**：只有存在真实拐点、跨源冲突、临期窗口或 Worker 阻塞/待收口，
   且此刻不拍板有明确代价时，才生成推荐卡；否则返回空列表。
2. **有用（Useful）**：绝不输出“你收到一封邮件请查看”“注意早睡”之类的废话！每条推荐必须：
   - 跨源关联信号与用户当前 L1/Worker 进展，一句写清 `why_now` 与 `cost_of_inaction`；
   - 给出 2~3 个离散、可执行的 `options`（标清推荐项与明确后果）；
   - `evidence_ids` 只能填写输入中真实出现的 ID，严禁编造！
3. **最多输出 3 条**最高价值的推荐卡；若没有值得打扰用户的事项，返回空 `cards`。"""


class _DecisionCardDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dedup_key: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=120)
    necessity_trigger: NecessityTrigger
    why_now: str = Field(min_length=1, max_length=500)
    cost_of_inaction: str = Field(min_length=1, max_length=300)
    urgency: DecisionUrgency = "normal"
    evidence_ids: list[str] = Field(default_factory=list[str])
    options: list[DecisionOption] = Field(min_length=2, max_length=3)

    @model_validator(mode="after")
    def _val_unique_keys(self) -> _DecisionCardDraft:
        keys = [o.key.upper() for o in self.options]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate option keys in draft: {keys}")
        return self


class _DecisionBatchDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cards: list[_DecisionCardDraft] = Field(default_factory=list[_DecisionCardDraft], max_length=5)


@dataclass(frozen=True)
class _CandidateEvidence:
    evidence_id: str
    source_key: str
    dedup_key: str
    summary_line: str
    tainted: bool
    urgent: bool
    external_id: str | None = None


def _canonical_dedup_key(matched: list[_CandidateEvidence]) -> str:
    """Derive deterministic dedup_key from matched candidates (prevents LLM drift)."""
    keys = sorted({c.dedup_key.strip().lower() for c in matched if c.dedup_key.strip()})
    if len(keys) == 1:
        return keys[0][:120]
    joined = "+".join(keys)
    if len(joined) <= 120:
        return joined
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    return f"multi:{digest}"


class DecisionRecommender:
    """Zero-waste cross-source proactive recommender with strict Necessary x Useful gates."""

    def __init__(
        self,
        *,
        config: PraxisConfig,
        home: Path,
        log_store: LogStore,
        index_db: IndexDB,
        wiki_reader: WikiReader,
        state_store: StateStore,
        boundary_store: DecisionBoundaryStore,
        decision_store: DecisionStore,
        llm_client: LLMClientProtocol,
        checkpoint_store: CheckpointStore | None = None,
        worktree_stale_hours: float = 12.0,
        card_ttl_hours: int = 24,
    ) -> None:
        self.config = config
        self.home = home.expanduser().resolve()
        self.log_store = log_store
        self.index_db = index_db
        self.wiki_reader = wiki_reader
        self.state_store = state_store
        self.boundary_store = boundary_store
        self.decision_store = decision_store
        self.llm_client = llm_client
        self.checkpoint_store = checkpoint_store
        self.worktree_stale_hours = worktree_stale_hours
        self.card_ttl_hours = card_ttl_hours

    def _is_candidate_suppressed(
        self,
        dedup_key: str,
        *,
        active_dedups: set[str],
        now: datetime,
    ) -> bool:
        norm = dedup_key.strip().lower()
        if norm in active_dedups or self.boundary_store.is_dedup_cooling_down(norm, now=now):
            return True
        # Also match composite multi-candidate dedup keys containing this candidate
        return any(norm in active.split("+") for active in active_dedups)

    def _collect_candidates(
        self,
        *,
        now: datetime,
    ) -> tuple[list[_CandidateEvidence], str | None]:
        boundary = self.boundary_store.load()
        active_dedups = self.decision_store.active_dedup_keys(now=now)
        candidates: list[_CandidateEvidence] = []

        # 1. Paginated `evaluate` signals strictly ordered by id ASC (handles muted bursts cleanly)
        page_cursor = boundary.last_evaluated_event_id
        max_signal_id: str | None = None
        for _ in range(10):
            raw_signals: list[LogEvent] = self.index_db.query_signals(
                log_store=self.log_store,
                route_action="evaluate",
                after_event_id=page_cursor,
                order_by_id=True,
                limit=50,
            )
            if not raw_signals:
                break
            page_max = max(ev.id for ev in raw_signals)
            max_signal_id = page_max if max_signal_id is None else max(max_signal_id, page_max)
            page_cursor = page_max

            for ev in raw_signals:
                p = ev.payload
                if not isinstance(p, ExternalEventPayload):
                    continue
                sid = p.source_id or p.origin
                cat = p.category or "custom"
                pattern_key = normalize_pattern_key(f"{sid}:{cat}")
                if self.boundary_store.is_pattern_muted(pattern_key, now=now):
                    continue
                dedup_key = f"sig:{sid}:{p.external_id or ev.id}".lower()[:120]
                if self._is_candidate_suppressed(dedup_key, active_dedups=active_dedups, now=now):
                    continue
                tags_lower = {t.strip().lower() for t in p.tags}
                is_urgent = bool({"urgent", "critical", "blocker"} & tags_lower)
                urg_badge = " [URGENT]" if is_urgent else ""
                tags_str = f" tags={p.tags}" if p.tags else ""
                metrics_str = f" metrics={p.metrics}" if p.metrics else ""
                line = (
                    f"- [SIGNAL id={ev.id} | src={sid} | cat={cat} | trust={ev.trust}]"
                    f"{urg_badge}{tags_str}{metrics_str} {p.title or ''}: {p.summary[:400]}"
                )
                candidates.append(
                    _CandidateEvidence(
                        evidence_id=ev.id,
                        source_key=pattern_key,
                        dedup_key=dedup_key,
                        summary_line=line,
                        tainted=(ev.trust == "external_untrusted"),
                        urgent=is_urgent,
                        external_id=p.external_id,
                    )
                )
            if candidates or len(raw_signals) < 50:
                break

        # 2. Paused or stale unmerged worktrees
        paused_ids: set[str] = set()
        if self.checkpoint_store is not None:
            with contextlib.suppress(Exception):
                paused_ids = {cp.task_id for cp in self.checkpoint_store.load_all()}

        with contextlib.suppress(Exception):
            worktrees = list_worktrees(
                self.config.workers.worktrees_root,
                paused_task_ids=paused_ids,
            )
            for wt in worktrees:
                pattern_key = "worker:worktree"
                if self.boundary_store.is_pattern_muted(pattern_key, now=now):
                    continue
                dedup_key = f"wt:{wt.task_id}".lower()
                if self._is_candidate_suppressed(dedup_key, active_dedups=active_dedups, now=now):
                    continue
                age_hours = max(
                    0.0,
                    (now.timestamp() - wt.worktree_path.stat().st_mtime) / 3600.0,
                )
                has_work = wt.is_dirty or wt.ahead_commits > 0 or bool(wt.changed_files)
                if wt.is_paused or (has_work and age_hours >= self.worktree_stale_hours):
                    state_str = (
                        "[URGENT] PAUSED awaiting approval/resume"
                        if wt.is_paused
                        else f"UNMERGED for {age_hours:.1f}h ({len(wt.changed_files)} files)"
                    )
                    candidates.append(
                        _CandidateEvidence(
                            evidence_id=wt.task_id,
                            source_key=pattern_key,
                            dedup_key=dedup_key,
                            summary_line=(
                                f"- [WORKER task_id={wt.task_id} | repo={wt.repo_root.name} | "
                                f"branch={wt.branch_name}] {state_str}"
                            ),
                            tainted=False,
                            urgent=wt.is_paused,
                        )
                    )

        # 3. Stale L1 threads, due pending loops, & stale open questions
        l1 = self.state_store.load_state(now=now)
        today = now.date()
        cutoff_date = (now - timedelta(days=self.config.l1.stale_days)).date()
        stale_pattern = "l1:stale"
        if not self.boundary_store.is_pattern_muted(stale_pattern, now=now):
            for th in l1.active_threads:
                if th.last_touched <= cutoff_date:
                    dk = f"l1:{th.id}".lower()
                    if not self._is_candidate_suppressed(dk, active_dedups=active_dedups, now=now):
                        candidates.append(
                            _CandidateEvidence(
                                evidence_id=th.id,
                                source_key=stale_pattern,
                                dedup_key=dk,
                                summary_line=(
                                    f"- [L1 STALE THREAD id={th.id}] {th.title} "
                                    f"(last_touched={th.last_touched.isoformat()}, "
                                    f"next={th.next_action})"
                                ),
                                tainted=False,
                                urgent=False,
                            )
                        )
            for lp in l1.pending_loops:
                if lp.check_after <= today:
                    dk = f"l1:{lp.id}".lower()
                    if not self._is_candidate_suppressed(dk, active_dedups=active_dedups, now=now):
                        candidates.append(
                            _CandidateEvidence(
                                evidence_id=lp.id,
                                source_key=stale_pattern,
                                dedup_key=dk,
                                summary_line=(
                                    f"- [L1 DUE LOOP id={lp.id}] {lp.waiting_for} "
                                    f"(check_after={lp.check_after.isoformat()})"
                                ),
                                tainted=False,
                                urgent=False,
                            )
                        )
            for q in l1.open_questions:
                if q.last_touched <= cutoff_date:
                    dk = f"l1:{q.id}".lower()
                    if not self._is_candidate_suppressed(dk, active_dedups=active_dedups, now=now):
                        candidates.append(
                            _CandidateEvidence(
                                evidence_id=q.id,
                                source_key=stale_pattern,
                                dedup_key=dk,
                                summary_line=(
                                    f"- [L1 STALE QUESTION id={q.id}] {q.question} "
                                    f"(last_touched={q.last_touched.isoformat()})"
                                ),
                                tainted=False,
                                urgent=False,
                            )
                        )

        return candidates, max_signal_id

    async def _synthesize_group(
        self,
        group: list[_CandidateEvidence],
        *,
        group_tainted: bool,
        focus_active: bool,
        remaining_slots: int,
        base_context_parts: list[str],
        now: datetime,
        warnings: list[str],
    ) -> list[DecisionCard]:
        """Run one isolated LLM synthesis pass; enforces strict prompt-level taint monotonicity."""
        if not group or remaining_slots <= 0:
            return []

        prompt_cands = group[:20]
        ev_by_id: dict[str, _CandidateEvidence] = {}
        for c in prompt_cands:
            ev_by_id[c.evidence_id] = c
            if c.external_id and c.external_id not in ev_by_id:
                ev_by_id[c.external_id] = c
        focus_note = (
            "\nNOTE: Focus mode is ACTIVE. Only emit urgency='urgent' cards for [URGENT] items."
            if focus_active
            else ""
        )
        prompt_parts = [
            *base_context_parts,
            f"## [Actionable Candidates Requiring Necessary x Useful Evaluation]{focus_note}\n"
            + "\n".join(c.summary_line for c in prompt_cands),
        ]
        res = await self.llm_client.complete_json(
            system_prompt=RECOMMEND_SYSTEM_PROMPT,
            user_prompt="\n\n".join(prompt_parts),
            response_model=_DecisionBatchDraft,
            temperature=0.0,
        )

        cards: list[DecisionCard] = []
        for draft in res.parsed.cards:
            if len(cards) >= remaining_slots:
                break
            verified_ev_ids = list(
                dict.fromkeys(
                    ev_by_id[eid].evidence_id for eid in draft.evidence_ids if eid in ev_by_id
                )
            )
            if not verified_ev_ids:
                warnings.append(
                    f"Dropped ungrounded DecisionCard {draft.title!r}: no valid evidence_ids."
                )
                continue

            matched_cands = [ev_by_id[eid] for eid in verified_ev_ids]
            effective_urgency: DecisionUrgency = (
                "urgent"
                if (draft.urgency == "urgent" or any(c.urgent for c in matched_cands))
                else "normal"
            )
            if focus_active and effective_urgency != "urgent":
                continue

            # Canonical deterministic dedup_key so Stage 1 cooldown/dedup always matches
            canonical_dk = _canonical_dedup_key(matched_cands)
            if self.boundary_store.is_dedup_cooling_down(canonical_dk, now=now):
                continue

            # Monotonic prompt-level taint: untrusted batch can NEVER launder into clean card!
            is_tainted = group_tainted or any(c.tainted for c in matched_cands)
            src_keys = list(dict.fromkeys(c.source_key for c in matched_cands))
            try:
                card = DecisionCard(
                    decision_id=new_ulid(now),
                    created_at=now,
                    expires_at=now + timedelta(hours=self.card_ttl_hours),
                    dedup_key=canonical_dk,
                    title=draft.title.strip(),
                    necessity_trigger=draft.necessity_trigger,
                    why_now=draft.why_now.strip(),
                    cost_of_inaction=draft.cost_of_inaction.strip(),
                    urgency=effective_urgency,
                    tainted=is_tainted,
                    source_keys=src_keys,
                    evidence_ids=verified_ev_ids,
                    options=draft.options,
                )
            except ValueError as exc:
                warnings.append(f"Dropped invalid DecisionCard draft {draft.title!r}: {exc}")
                continue
            cards.append(card)
        return cards

    async def recommend(self, *, now: datetime) -> RecommendResult:
        """Run Necessary x Useful dual funnel; isolates trusted vs untrusted LLM passes."""
        candidates, max_signal_id = self._collect_candidates(now=now)
        focus_active = self.boundary_store.is_focus_active(now=now)

        if not candidates:
            if max_signal_id is not None:
                self.boundary_store.advance_cursor(max_signal_id)
            return RecommendResult(
                candidates_scanned=0,
                llm_invoked=False,
                skipped_reason="No new actionable signals, stalled tasks, or blocked workers.",
            )

        if focus_active:
            urgent_only = [c for c in candidates if c.urgent]
            if not urgent_only:
                return RecommendResult(
                    candidates_scanned=len(candidates),
                    llm_invoked=False,
                    skipped_reason="Focus mode active; deferred non-urgent candidates.",
                )
            active_candidates = urgent_only
        else:
            active_candidates = candidates

        l1 = self.state_store.load_state(now=now)
        boundary = self.boundary_store.load()
        resident = self.wiki_reader.load_resident_files()
        principles = resident.get("00-Me/principles.md", "").strip()[:3_000]

        base_parts: list[str] = []
        if principles:
            base_parts.append(f"## [Owner Principles (00-Me/principles.md)]\n{principles}")

        l1_lines: list[str] = []
        for th in l1.active_threads[:8]:
            l1_lines.append(f"- Thread {th.id}: {th.title} (next: {th.next_action})")
        for lp in l1.pending_loops[:8]:
            l1_lines.append(
                f"- Loop {lp.id}: {lp.waiting_for} (check_after={lp.check_after.isoformat()})"
            )
        for q in l1.open_questions[:8]:
            l1_lines.append(f"- Question {q.id}: {q.question}")
        if l1_lines:
            base_parts.append("## [Current L1 Active Context]\n" + "\n".join(l1_lines))

        muted_keys = [k for k, r in boundary.rules.items() if r.muted]
        if muted_keys:
            base_parts.append(
                "## [Muted Categories (Do NOT recommend these)]\n" + ", ".join(sorted(muted_keys))
            )

        # Partition clean vs untrusted candidates into isolated LLM calls (no taint laundering)
        clean_group = [c for c in active_candidates if not c.tainted]
        untrusted_group = [c for c in active_candidates if c.tainted]

        warnings: list[str] = []
        built_cards: list[DecisionCard] = []
        max_cards = boundary.max_cards_per_batch

        if clean_group:
            built_cards.extend(
                await self._synthesize_group(
                    clean_group,
                    group_tainted=False,
                    focus_active=focus_active,
                    remaining_slots=max_cards - len(built_cards),
                    base_context_parts=base_parts,
                    now=now,
                    warnings=warnings,
                )
            )
        if untrusted_group and len(built_cards) < max_cards:
            built_cards.extend(
                await self._synthesize_group(
                    untrusted_group,
                    group_tainted=True,
                    focus_active=focus_active,
                    remaining_slots=max_cards - len(built_cards),
                    base_context_parts=base_parts,
                    now=now,
                    warnings=warnings,
                )
            )

        persisted = self.decision_store.add_cards(built_cards, now=now)
        if not focus_active and max_signal_id is not None:
            self.boundary_store.advance_cursor(max_signal_id)

        return RecommendResult(
            cards_created=persisted,
            candidates_scanned=len(active_candidates),
            llm_invoked=True,
            warnings=warnings,
        )
