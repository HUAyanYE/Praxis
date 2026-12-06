"""Pure deterministic L1 state reducer enforcing all 5 architectural invariants."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from praxis.schemas.log import LogEvent, SystemAuditPayload
from praxis.schemas.state import (
    ActiveStateL1,
    ActiveThread,
    AddConstraintOp,
    CloseLoopOp,
    CloseThreadOp,
    DeltaOp,
    DistillCandidate,
    OpenQuestion,
    PendingLoop,
    RemoveConstraintOp,
    ResolveQuestionOp,
    TouchThreadOp,
    TransientConstraint,
    UpsertLoopOp,
    UpsertQuestionOp,
    UpsertThreadOp,
)
from praxis.storage.log_store import new_ulid
from praxis.storage.state_store import dump_state_yaml

TYPO_REJECTION_REASONS = frozenset({"invalid_source_log_id", "target_not_found"})
SECURITY_REJECTION_REASONS = frozenset({"untrusted_cannot_override_owner"})


class RejectedOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: DeltaOp
    reason: str


class ReduceResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    new_state: ActiveStateL1
    applied_ops: list[DeltaOp] = Field(default_factory=list[DeltaOp])
    rejected_ops: list[RejectedOp] = Field(default_factory=list[RejectedOp])
    distill_candidates: list[DistillCandidate] = Field(default_factory=list[DistillCandidate])
    audit_events: list[LogEvent] = Field(default_factory=list[LogEvent])
    warnings: list[str] = Field(default_factory=list[str])


def _merge_source_logs(existing: list[str], new_id: str, max_items: int) -> list[str]:
    merged = [x for x in existing if x != new_id]
    merged.append(new_id)
    if len(merged) > max_items:
        return merged[-max_items:]
    return merged


def _op_priority(op: DeltaOp) -> int:
    if isinstance(op, (CloseThreadOp, CloseLoopOp, RemoveConstraintOp, ResolveQuestionOp)):
        return 0
    return 1


def reduce_state(
    state: ActiveStateL1,
    ops: list[DeltaOp],
    batch_events: list[LogEvent],
    *,
    now: datetime,
    stale_days: int = 14,
    warn_char_budget: int = 6000,
    max_source_logs_per_item: int = 10,
) -> ReduceResult:
    """Pure deterministic state transition over L1 enforcing all 5 invariants."""
    event_map: dict[str, LogEvent] = {ev.id: ev for ev in batch_events}
    today = now.date()

    threads: dict[str, ActiveThread] = {t.id: t for t in state.active_threads}
    loops: dict[str, PendingLoop] = {lp.id: lp for lp in state.pending_loops}
    constraints: dict[str, TransientConstraint] = {
        c.id: c for c in state.transient_constraints
    }
    questions: dict[str, OpenQuestion] = {q.id: q for q in state.open_questions}

    applied: list[DeltaOp] = []
    rejected: list[RejectedOp] = []
    distill_candidates: list[DistillCandidate] = []
    audit_events: list[LogEvent] = []
    warnings: list[str] = []

    ordered_ops = sorted(ops, key=_op_priority)

    for op in ordered_ops:
        # Invariant 1: source_log_id must exist in current batch
        ev = event_map.get(op.source_log_id)
        if ev is None:
            rejected.append(RejectedOp(op=op, reason="invalid_source_log_id"))
            continue

        ev_date = ev.ts.astimezone(now.tzinfo).date() if now.tzinfo else ev.ts.date()
        is_untrusted = ev.trust == "external_untrusted"

        # Invariant 2 & 3: trust downgrade protection + field-level partial merge
        if isinstance(op, UpsertThreadOp):
            existing_t = threads.get(op.id)
            if is_untrusted and existing_t is not None and existing_t.owner_locked:
                rejected.append(RejectedOp(op=op, reason="untrusted_cannot_override_owner"))
                audit_events.append(
                    LogEvent(
                        id=new_ulid(now),
                        ts=now,
                        kind="system_audit",
                        trust="derived",
                        payload=SystemAuditPayload(
                            action="security_op_rejected",
                            detail=f"Blocked untrusted upsert on owner_locked thread {op.id}",
                            related_ids=[op.id, op.source_log_id],
                        ),
                    )
                )
                continue
            prev_logs = existing_t.source_logs if existing_t else []
            owner_locked = (existing_t.owner_locked if existing_t else False) or (
                ev.trust == "owner"
            )
            threads[op.id] = ActiveThread(
                id=op.id,
                title=op.title,
                status=op.status,
                state=op.state,
                next_action=op.next_action,
                last_touched=ev_date,
                owner_locked=owner_locked,
                source_logs=_merge_source_logs(
                    prev_logs, op.source_log_id, max_source_logs_per_item
                ),
            )
            applied.append(op)

        elif isinstance(op, CloseThreadOp):
            if is_untrusted:
                rejected.append(RejectedOp(op=op, reason="untrusted_cannot_override_owner"))
                audit_events.append(
                    LogEvent(
                        id=new_ulid(now),
                        ts=now,
                        kind="system_audit",
                        trust="derived",
                        payload=SystemAuditPayload(
                            action="security_op_rejected",
                            detail=f"Blocked untrusted close_thread on {op.id}",
                            related_ids=[op.id, op.source_log_id],
                        ),
                    )
                )
                continue
            existing_t = threads.get(op.id)
            if existing_t is None:
                rejected.append(RejectedOp(op=op, reason="target_not_found"))
                continue
            del threads[op.id]
            if op.distill_worth:
                full_logs = _merge_source_logs(
                    existing_t.source_logs, op.source_log_id, max_source_logs_per_item
                )
                distill_candidates.append(
                    DistillCandidate(
                        candidate_id=new_ulid(now),
                        created_at=now,
                        origin_kind="closed_thread",
                        origin_id=existing_t.id,
                        title_or_question=existing_t.title,
                        resolution=op.resolution,
                        source_logs=full_logs,
                    )
                )
            applied.append(op)

        elif isinstance(op, TouchThreadOp):
            existing_t = threads.get(op.id)
            if existing_t is None:
                rejected.append(RejectedOp(op=op, reason="target_not_found"))
                continue
            threads[op.id] = existing_t.model_copy(
                update={
                    "last_touched": max(existing_t.last_touched, ev_date),
                    "source_logs": _merge_source_logs(
                        existing_t.source_logs, op.source_log_id, max_source_logs_per_item
                    ),
                }
            )
            applied.append(op)

        elif isinstance(op, UpsertLoopOp):
            existing_l = loops.get(op.id)
            prev_logs = existing_l.source_logs if existing_l else []
            loops[op.id] = PendingLoop(
                id=op.id,
                waiting_for=op.waiting_for,
                check_after=op.check_after,
                source_logs=_merge_source_logs(
                    prev_logs, op.source_log_id, max_source_logs_per_item
                ),
            )
            applied.append(op)

        elif isinstance(op, CloseLoopOp):
            if op.id not in loops:
                rejected.append(RejectedOp(op=op, reason="target_not_found"))
                continue
            del loops[op.id]
            applied.append(op)

        elif isinstance(op, AddConstraintOp):
            existing_c = constraints.get(op.id)
            if is_untrusted and existing_c is not None and existing_c.trust == "owner":
                rejected.append(RejectedOp(op=op, reason="untrusted_cannot_override_owner"))
                audit_events.append(
                    LogEvent(
                        id=new_ulid(now),
                        ts=now,
                        kind="system_audit",
                        trust="derived",
                        payload=SystemAuditPayload(
                            action="security_op_rejected",
                            detail=f"Blocked untrusted overwrite on owner constraint {op.id}",
                            related_ids=[op.id, op.source_log_id],
                        ),
                    )
                )
                continue
            prev_logs = existing_c.source_logs if existing_c else []
            constraints[op.id] = TransientConstraint(
                id=op.id,
                content=op.content,
                expires_at=op.expires_at,
                trust=ev.trust,
                source_logs=_merge_source_logs(
                    prev_logs, op.source_log_id, max_source_logs_per_item
                ),
            )
            applied.append(op)

        elif isinstance(op, RemoveConstraintOp):
            if is_untrusted:
                rejected.append(RejectedOp(op=op, reason="untrusted_cannot_override_owner"))
                audit_events.append(
                    LogEvent(
                        id=new_ulid(now),
                        ts=now,
                        kind="system_audit",
                        trust="derived",
                        payload=SystemAuditPayload(
                            action="security_op_rejected",
                            detail=f"Blocked untrusted remove_constraint on {op.id}",
                            related_ids=[op.id, op.source_log_id],
                        ),
                    )
                )
                continue
            if op.id not in constraints:
                rejected.append(RejectedOp(op=op, reason="target_not_found"))
                continue
            del constraints[op.id]
            applied.append(op)

        elif isinstance(op, UpsertQuestionOp):
            existing_q = questions.get(op.id)
            prev_logs = existing_q.source_logs if existing_q else []
            questions[op.id] = OpenQuestion(
                id=op.id,
                question=op.question,
                last_touched=ev_date,
                source_logs=_merge_source_logs(
                    prev_logs, op.source_log_id, max_source_logs_per_item
                ),
            )
            applied.append(op)

        else:
            existing_q = questions.get(op.id)
            if existing_q is None:
                rejected.append(RejectedOp(op=op, reason="target_not_found"))
                continue
            del questions[op.id]
            if op.distill_worth:
                full_logs = _merge_source_logs(
                    existing_q.source_logs, op.source_log_id, max_source_logs_per_item
                )
                distill_candidates.append(
                    DistillCandidate(
                        candidate_id=new_ulid(now),
                        created_at=now,
                        origin_kind="resolved_question",
                        origin_id=existing_q.id,
                        title_or_question=existing_q.question,
                        resolution=op.answer_summary,
                        source_logs=full_logs,
                    )
                )
            applied.append(op)

    # Invariant 4: deterministic TTL GC & stale eviction + due pending_loops warning
    for cid in [k for k, c in constraints.items() if c.expires_at < today]:
        del constraints[cid]

    for tid in [k for k, t in threads.items() if (today - t.last_touched).days > stale_days]:
        evicted_t = threads.pop(tid)
        audit_events.append(
            LogEvent(
                id=new_ulid(now),
                ts=now,
                kind="system_audit",
                trust="derived",
                payload=SystemAuditPayload(
                    action="auto_evicted",
                    detail=f"Thread {evicted_t.id} ({evicted_t.title}) stale > {stale_days}d",
                    related_ids=[evicted_t.id],
                ),
            )
        )

    for qid in [k for k, q in questions.items() if (today - q.last_touched).days > stale_days]:
        evicted_q = questions.pop(qid)
        audit_events.append(
            LogEvent(
                id=new_ulid(now),
                ts=now,
                kind="system_audit",
                trust="derived",
                payload=SystemAuditPayload(
                    action="auto_evicted",
                    detail=f"Question {evicted_q.id} stale > {stale_days}d",
                    related_ids=[evicted_q.id],
                ),
            )
        )

    for lp in loops.values():
        if lp.check_after <= today:
            warnings.append(
                f"PendingLoop due for review: {lp.id} (check_after={lp.check_after}, "
                f"waiting_for={lp.waiting_for!r})"
            )

    # Invariant 5: atomic cursor advancement & non-blocking char budget warning
    new_cursor = batch_events[-1].id if batch_events else state.last_log_cursor
    new_state = ActiveStateL1(
        schema_version=1,
        updated_at=now,
        last_log_cursor=new_cursor,
        active_threads=sorted(threads.values(), key=lambda t: (t.last_touched, t.id), reverse=True),
        pending_loops=sorted(loops.values(), key=lambda lp: (lp.check_after, lp.id)),
        transient_constraints=sorted(
            constraints.values(), key=lambda c: (c.expires_at, c.id)
        ),
        open_questions=sorted(
            questions.values(), key=lambda q: (q.last_touched, q.id), reverse=True
        ),
    )

    serialized_len = len(dump_state_yaml(new_state))
    if serialized_len > warn_char_budget:
        warnings.append(
            f"L1 active-state.yaml length ({serialized_len} chars) exceeds "
            f"warn_char_budget ({warn_char_budget}); hot view folding will activate on load."
        )

    return ReduceResult(
        new_state=new_state,
        applied_ops=applied,
        rejected_ops=rejected,
        distill_candidates=distill_candidates,
        audit_events=audit_events,
        warnings=warnings,
    )
