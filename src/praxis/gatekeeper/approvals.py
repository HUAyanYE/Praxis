"""Hash-locked Approval Queue persisted atomically in ~/.praxis/approvals.json."""

from __future__ import annotations

import contextlib
import hmac
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

from praxis.errors import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ApprovalStateError,
    ApprovalTamperedError,
    UnsupportedApprovalActionError,
)
from praxis.schemas.approval import (
    ActionType,
    ApprovalPayload,
    ApprovalTicket,
    SkillPatchActionPayload,
    WikiPatchActionPayload,
    compute_ticket_hash,
)
from praxis.schemas.log import HumanNotePayload, LogEvent, SystemAuditPayload
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore

ActionExecutor = Callable[[ApprovalTicket], str]
RejectHook = Callable[[ApprovalTicket], None]


def _ticket_hash(ticket: ApprovalTicket, *, hmac_key: bytes | None = None) -> str:
    return compute_ticket_hash(
        ticket.action_payload,
        preview=ticket.preview,
        tainted=ticket.tainted,
        expires_at=ticket.expires_at,
        task_id=ticket.task_id,
        hmac_key=hmac_key,
    )


class ApprovalQueue:
    """Main-process deterministic approval queue with keyed-HMAC anti-TOCTOU verification."""

    def __init__(
        self,
        *,
        approvals_path: Path,
        log_store: LogStore,
        index_db: IndexDB,
        state_store: StateStore,
        default_ttl_hours: int = 12,
        executors: Mapping[ActionType, ActionExecutor] | None = None,
        reject_hooks: Mapping[ActionType, RejectHook] | None = None,
        hmac_key: bytes | None = None,
    ) -> None:
        self.approvals_path = approvals_path
        self.log_store = log_store
        self.index_db = index_db
        self.state_store = state_store
        self.default_ttl_hours = default_ttl_hours
        self._executors: dict[ActionType, ActionExecutor] = dict(executors or {})
        self._reject_hooks: dict[ActionType, RejectHook] = dict(reject_hooks or {})
        self.hmac_key = hmac_key

    def register_executor(self, action_type: ActionType, executor: ActionExecutor) -> None:
        self._executors[action_type] = executor

    def register_reject_hook(self, action_type: ActionType, hook: RejectHook) -> None:
        self._reject_hooks[action_type] = hook

    def load_all(self) -> list[ApprovalTicket]:
        if not self.approvals_path.exists():
            return []
        raw = self.approvals_path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return []
        items_obj: object = json.loads(raw)
        if not isinstance(items_obj, list):
            return []
        return [ApprovalTicket.model_validate(item) for item in cast(list[Any], items_obj)]

    def save_all(self, tickets: Sequence[ApprovalTicket]) -> None:
        serialized = json.dumps(
            [t.model_dump(mode="json") for t in tickets],
            ensure_ascii=False,
            indent=2,
        )
        atomic_write_text(self.approvals_path, serialized + "\n")

    def get(self, approval_id: str) -> ApprovalTicket:
        for ticket in self.load_all():
            if ticket.approval_id == approval_id:
                return ticket
        raise ApprovalNotFoundError(f"Approval ticket not found: {approval_id!r}")

    def list_pending(self, *, now: datetime | None = None) -> list[ApprovalTicket]:
        tickets = self.load_all()
        if now is None:
            return [t for t in tickets if t.status == "pending"]
        return [t for t in tickets if t.status == "pending" and now <= t.expires_at]

    def _safe_index_upsert(self, ev: LogEvent) -> None:
        # Disposable SQLite index failure must never block or corrupt committed mutations.
        with contextlib.suppress(Exception):
            self.index_db.upsert(ev)

    def _audit(self, *, now: datetime, action: str, detail: str, related_ids: list[str]) -> None:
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
        self._safe_index_upsert(ev)

    def enqueue(
        self,
        *,
        action_payload: ApprovalPayload,
        preview: str,
        reason: str,
        tainted: bool,
        now: datetime,
        task_id: str | None = None,
        ttl_hours: int | None = None,
    ) -> ApprovalTicket:
        ttl = ttl_hours if ttl_hours is not None else self.default_ttl_hours
        expires_at = now + timedelta(hours=ttl)
        ticket = ApprovalTicket(
            approval_id=new_ulid(now),
            task_id=task_id,
            created_at=now,
            expires_at=expires_at,
            action_type=action_payload.action_type,
            tainted=tainted,
            payload_hash=compute_ticket_hash(
                action_payload,
                preview=preview,
                tainted=tainted,
                expires_at=expires_at,
                task_id=task_id,
                hmac_key=self.hmac_key,
            ),
            preview=preview,
            reason=reason[:300],
            status="pending",
            action_payload=action_payload,
        )
        with file_lock(self.approvals_path):
            existing = self.load_all()
            existing.append(ticket)
            self.save_all(existing)
        self._audit(
            now=now,
            action="approval_enqueued",
            detail=f"{ticket.action_type} (tainted={tainted}): {ticket.reason}",
            related_ids=[ticket.approval_id],
        )
        return ticket

    def _replace_ticket(
        self,
        tickets: list[ApprovalTicket],
        idx: int,
        updated: ApprovalTicket,
    ) -> ApprovalTicket:
        tickets[idx] = updated
        self.save_all(tickets)
        return updated

    def approve(
        self,
        approval_id: str,
        *,
        now: datetime,
        note: str | None = None,
    ) -> tuple[ApprovalTicket, str]:
        """Verify ticket state, TTL, and SHA-256 integrity hash, then run deterministic executor."""
        # Phase 1: Atomically verify & claim the ticket ("approved" in-flight state) under file lock
        with file_lock(self.approvals_path):
            tickets = self.load_all()
            match_idx: int | None = None
            for idx, t in enumerate(tickets):
                if t.approval_id == approval_id:
                    match_idx = idx
                    break
            if match_idx is None:
                raise ApprovalNotFoundError(f"Approval ticket not found: {approval_id!r}")

            ticket = tickets[match_idx]
            if ticket.status != "pending":
                raise ApprovalStateError(
                    f"Approval {approval_id!r} cannot be approved from status {ticket.status!r}."
                )

            if now > ticket.expires_at:
                expired = ticket.model_copy(
                    update={
                        "status": "expired",
                        "decided_at": now,
                        "decision_note": "expired before approval",
                    }
                )
                self._replace_ticket(tickets, match_idx, expired)
                raise ApprovalExpiredError(
                    f"Approval {approval_id!r} expired at {ticket.expires_at.isoformat()}."
                )

            recomputed_hash = _ticket_hash(ticket, hmac_key=self.hmac_key)
            if not hmac.compare_digest(recomputed_hash, ticket.payload_hash):
                raise ApprovalTamperedError(
                    f"Payload hash mismatch for {approval_id!r}: "
                    f"expected {ticket.payload_hash}, computed {recomputed_hash}."
                )

            executor = self._executors.get(ticket.action_type)
            if executor is None:
                raise UnsupportedApprovalActionError(
                    f"No executor registered for action_type {ticket.action_type!r}."
                )

            claimed = ticket.model_copy(
                update={
                    "status": "approved",
                    "decided_at": now,
                    "decision_note": "executing",
                }
            )
            self._replace_ticket(tickets, match_idx, claimed)

        # Phase 2: Execute deterministically outside file lock so concurrent enqueues are not lost
        try:
            exec_detail = executor(ticket)
        except Exception as exc:
            with file_lock(self.approvals_path):
                fresh = self.load_all()
                for idx, t in enumerate(fresh):
                    if t.approval_id == approval_id:
                        failed = t.model_copy(
                            update={
                                "status": "failed",
                                "decided_at": now,
                                "decision_note": str(exc)[:300],
                            }
                        )
                        self._replace_ticket(fresh, idx, failed)
                        break
            self._audit(
                now=now,
                action="approval_failed",
                detail=f"{ticket.action_type} failed: {exc}",
                related_ids=[ticket.approval_id],
            )
            raise

        # Phase 3: Re-acquire lock, reload fresh queue, and finalize as executed
        executed = ticket.model_copy(
            update={
                "status": "executed",
                "decided_at": now,
                "decision_note": (note or exec_detail)[:300],
            }
        )
        with file_lock(self.approvals_path):
            fresh = self.load_all()
            updated = False
            for idx, t in enumerate(fresh):
                if t.approval_id == approval_id:
                    self._replace_ticket(fresh, idx, executed)
                    updated = True
                    break
            if not updated:
                fresh.append(executed)
                self.save_all(fresh)

        if (
            isinstance(ticket.action_payload, WikiPatchActionPayload)
            and ticket.action_payload.distill_candidate_ids
        ):
            self.state_store.mark_distill_candidates_consumed(
                ticket.action_payload.distill_candidate_ids
            )

        self._audit(
            now=now,
            action="approval_executed",
            detail=f"{ticket.action_type}: {exec_detail}",
            related_ids=[ticket.approval_id],
        )
        return executed, exec_detail

    def verify_pending_unmodified(self, approval_id: str, *, now: datetime) -> ApprovalTicket:
        """Verify ticket exists, is pending, unexpired, and passes SHA-256 anti-TOCTOU check."""
        with file_lock(self.approvals_path):
            tickets = self.load_all()
            match_idx: int | None = None
            for idx, t in enumerate(tickets):
                if t.approval_id == approval_id:
                    match_idx = idx
                    break
            if match_idx is None:
                raise ApprovalNotFoundError(f"Approval ticket not found: {approval_id!r}")

            ticket = tickets[match_idx]
            if ticket.status != "pending":
                raise ApprovalStateError(
                    f"Approval {approval_id!r} is not pending (status={ticket.status!r})."
                )
            if now > ticket.expires_at:
                expired = ticket.model_copy(
                    update={
                        "status": "expired",
                        "decided_at": now,
                        "decision_note": "expired",
                    }
                )
                self._replace_ticket(tickets, match_idx, expired)
                raise ApprovalExpiredError(
                    f"Approval {approval_id!r} expired at {ticket.expires_at.isoformat()}."
                )

            recomputed_hash = _ticket_hash(ticket, hmac_key=self.hmac_key)
            if not hmac.compare_digest(recomputed_hash, ticket.payload_hash):
                raise ApprovalTamperedError(
                    f"Payload hash mismatch for {approval_id!r}: "
                    f"expected {ticket.payload_hash}, computed {recomputed_hash}."
                )
            return ticket

    def reject(
        self,
        approval_id: str,
        *,
        now: datetime,
        reason: str | None = None,
    ) -> ApprovalTicket:
        """Mark ticket rejected; log owner-trusted human_note when reason is provided."""
        clean_reason = (reason or "").strip()
        orphaned_candidate_ids: list[str] = []
        note_text: str | None = None

        with file_lock(self.approvals_path):
            tickets = self.load_all()
            match_idx: int | None = None
            for idx, t in enumerate(tickets):
                if t.approval_id == approval_id:
                    match_idx = idx
                    break
            if match_idx is None:
                raise ApprovalNotFoundError(f"Approval ticket not found: {approval_id!r}")

            ticket = tickets[match_idx]
            if ticket.status != "pending":
                raise ApprovalStateError(
                    f"Approval {approval_id!r} cannot be rejected from status {ticket.status!r}."
                )

            if now > ticket.expires_at:
                expired = ticket.model_copy(
                    update={
                        "status": "expired",
                        "decided_at": now,
                        "decision_note": "expired before rejection",
                    }
                )
                self._replace_ticket(tickets, match_idx, expired)
                raise ApprovalExpiredError(
                    f"Approval {approval_id!r} expired at {ticket.expires_at.isoformat()}."
                )

            if clean_reason:
                target_ctx = ""
                if isinstance(ticket.action_payload, WikiPatchActionPayload):
                    paths = ", ".join(p.rel_path for p in ticket.action_payload.patches[:5])
                    target_ctx = f" [{paths}]"
                elif isinstance(ticket.action_payload, SkillPatchActionPayload):
                    target_ctx = (
                        f" [{ticket.action_payload.skill_name} ({ticket.action_payload.scope})]"
                    )
                note_text = (
                    f"[Approval Rejected {approval_id}] ({ticket.action_type}{target_ctx}) "
                    f"{clean_reason}"
                )
                # Validate sensitive-data guard BEFORE mutating ticket status so failures are safe
                self.log_store.check_text_guard(note_text)

            rejected = ticket.model_copy(
                update={
                    "status": "rejected",
                    "decided_at": now,
                    "decision_note": clean_reason[:300] if clean_reason else None,
                }
            )
            self._replace_ticket(tickets, match_idx, rejected)

            # Consume distill candidates ONLY if no other pending ticket still references them
            if (
                isinstance(ticket.action_payload, WikiPatchActionPayload)
                and ticket.action_payload.distill_candidate_ids
            ):
                still_referenced: set[str] = set()
                for other in tickets:
                    if (
                        other.approval_id != approval_id
                        and other.status == "pending"
                        and isinstance(other.action_payload, WikiPatchActionPayload)
                    ):
                        still_referenced.update(other.action_payload.distill_candidate_ids)
                orphaned_candidate_ids = [
                    cid
                    for cid in ticket.action_payload.distill_candidate_ids
                    if cid not in still_referenced
                ]

        if orphaned_candidate_ids:
            self.state_store.mark_distill_candidates_consumed(orphaned_candidate_ids)

        if note_text is not None:
            note_event = LogEvent(
                id=new_ulid(now),
                ts=now,
                kind="human_note",
                trust="owner",
                payload=HumanNotePayload(text=note_text),
            )
            self.log_store.append(note_event, force=False)
            self._safe_index_upsert(note_event)
        else:
            self._audit(
                now=now,
                action="approval_rejected",
                detail=f"{ticket.action_type} dismissed without note",
                related_ids=[approval_id],
            )

        reject_hook = self._reject_hooks.get(ticket.action_type)
        if reject_hook is not None:
            with contextlib.suppress(Exception):
                reject_hook(rejected)

        return rejected
