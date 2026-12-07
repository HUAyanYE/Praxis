"""Hash-locked Approval Queue persisted atomically in ~/.praxis/approvals.json."""

from __future__ import annotations

import hmac
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path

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
    WikiPatchActionPayload,
    compute_payload_hash,
)
from praxis.schemas.log import HumanNotePayload, LogEvent, SystemAuditPayload
from praxis.storage.atomic import atomic_write_text
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore

ActionExecutor = Callable[[ApprovalTicket], str]


class ApprovalQueue:
    """Main-process deterministic approval queue with SHA-256 anti-TOCTOU verification."""

    def __init__(
        self,
        *,
        approvals_path: Path,
        log_store: LogStore,
        index_db: IndexDB,
        state_store: StateStore,
        default_ttl_hours: int = 12,
        executors: Mapping[ActionType, ActionExecutor] | None = None,
    ) -> None:
        self.approvals_path = approvals_path
        self.log_store = log_store
        self.index_db = index_db
        self.state_store = state_store
        self.default_ttl_hours = default_ttl_hours
        self._executors: dict[ActionType, ActionExecutor] = dict(executors or {})

    def register_executor(self, action_type: ActionType, executor: ActionExecutor) -> None:
        self._executors[action_type] = executor

    def load_all(self) -> list[ApprovalTicket]:
        if not self.approvals_path.exists():
            return []
        raw = self.approvals_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        items = json.loads(raw)
        return [ApprovalTicket.model_validate(item) for item in items]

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
        self.index_db.upsert(ev)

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
        ticket = ApprovalTicket(
            approval_id=new_ulid(now),
            task_id=task_id,
            created_at=now,
            expires_at=now + timedelta(hours=ttl),
            action_type=action_payload.action_type,
            tainted=tainted,
            payload_hash=compute_payload_hash(action_payload),
            preview=preview,
            reason=reason,
            status="pending",
            action_payload=action_payload,
        )
        existing = self.load_all()
        existing.append(ticket)
        self.save_all(existing)
        self._audit(
            now=now,
            action="approval_enqueued",
            detail=f"{ticket.action_type} (tainted={tainted}): {reason}",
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
        """Verify ticket state, TTL, and SHA-256 payload hash, then run deterministic executor."""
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

        recomputed_hash = compute_payload_hash(ticket.action_payload)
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

        try:
            exec_detail = executor(ticket)
        except Exception as exc:
            failed = ticket.model_copy(
                update={
                    "status": "failed",
                    "decided_at": now,
                    "decision_note": str(exc)[:300],
                }
            )
            self._replace_ticket(tickets, match_idx, failed)
            self._audit(
                now=now,
                action="approval_failed",
                detail=f"{ticket.action_type} failed: {exc}",
                related_ids=[ticket.approval_id],
            )
            raise

        executed = ticket.model_copy(
            update={
                "status": "executed",
                "decided_at": now,
                "decision_note": note or exec_detail[:300],
            }
        )
        self._replace_ticket(tickets, match_idx, executed)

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

        recomputed_hash = compute_payload_hash(ticket.action_payload)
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

        rejected = ticket.model_copy(
            update={
                "status": "rejected",
                "decided_at": now,
                "decision_note": clean_reason[:300] if clean_reason else None,
            }
        )
        self._replace_ticket(tickets, match_idx, rejected)

        if clean_reason:
            note_event = LogEvent(
                id=new_ulid(now),
                ts=now,
                kind="human_note",
                trust="owner",
                payload=HumanNotePayload(
                    text=f"[Approval Rejected {approval_id}] ({ticket.action_type}) {clean_reason}"
                ),
            )
            self.log_store.append(note_event, force=False)
            self.index_db.upsert(note_event)
        else:
            self._audit(
                now=now,
                action="approval_rejected",
                detail=f"{ticket.action_type} dismissed without note",
                related_ids=[approval_id],
            )
        return rejected
