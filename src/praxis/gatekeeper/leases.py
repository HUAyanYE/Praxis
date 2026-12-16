"""Time-bounded JIT capability leases minted exclusively by approved jit_escalate tickets."""

from __future__ import annotations

import hmac
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from praxis.schemas.approval import (
    ApprovalTicket,
    JitEscalateActionPayload,
    compute_ticket_hash,
)
from praxis.schemas.log import ULID_RE
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.log_store import new_ulid

RequestedCapability = Literal[
    "network_readonly",
    "worktree_write",
    "host_script",
    "external_skill",
]


class CapabilityLease(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lease_id: str
    task_id: str
    capability: RequestedCapability
    target_skills: list[str] = Field(default_factory=list[str])
    approval_id: str
    granted_at: datetime
    expires_at: datetime
    revoked: bool = False

    @field_validator("lease_id", "approval_id")
    @classmethod
    def _val_ulid(cls, value: str) -> str:
        if not ULID_RE.match(value):
            raise ValueError(f"Invalid ULID: {value!r}")
        return value

    def is_active(self, now: datetime) -> bool:
        return (not self.revoked) and (now <= self.expires_at)


class CapabilityLeaseStore:
    """Atomic persistence for time-bounded JIT capability leases (~/.praxis/leases.json).

    When `approvals_path` is provided (H2), every lease consumption cross-checks `approvals.json`
    to confirm `approval_id` belongs to a genuine approved/executed `jit_escalate` ticket with a
    valid HMAC/hash matching `(task_id, capability, target_skills)`.
    """

    def __init__(
        self,
        leases_path: Path,
        *,
        approvals_path: Path | None = None,
        hmac_key: bytes | None = None,
    ) -> None:
        self.leases_path = leases_path
        self.approvals_path = approvals_path
        self.hmac_key = hmac_key

    def _load_verified_jit_tickets(self) -> dict[str, ApprovalTicket] | None:
        if self.approvals_path is None:
            return None
        if not self.approvals_path.exists():
            return {}
        try:
            raw = self.approvals_path.read_text(encoding="utf-8-sig").strip()
            if not raw:
                return {}
            items_obj: object = json.loads(raw)
            if not isinstance(items_obj, list):
                return {}
        except (OSError, ValueError):
            return {}
        verified: dict[str, ApprovalTicket] = {}
        for item in cast(list[Any], items_obj):
            try:
                ticket = ApprovalTicket.model_validate(item)
            except ValidationError:
                continue
            if ticket.action_type != "jit_escalate":
                continue
            if ticket.status not in ("approved", "executed"):
                continue
            if not isinstance(ticket.action_payload, JitEscalateActionPayload):
                continue
            expected_hash = compute_ticket_hash(
                ticket.action_payload,
                preview=ticket.preview,
                tainted=ticket.tainted,
                expires_at=ticket.expires_at,
                task_id=ticket.task_id,
                hmac_key=self.hmac_key,
            )
            if not hmac.compare_digest(expected_hash, ticket.payload_hash):
                continue
            verified[ticket.approval_id] = ticket
        return verified

    def _is_lease_backed_by_ticket(
        self,
        lease: CapabilityLease,
        verified_tickets: dict[str, ApprovalTicket] | None,
    ) -> bool:
        if verified_tickets is None:
            return True
        ticket = verified_tickets.get(lease.approval_id)
        if ticket is None or not isinstance(ticket.action_payload, JitEscalateActionPayload):
            return False
        payload = ticket.action_payload
        if payload.task_id != lease.task_id or payload.requested_capability != lease.capability:
            return False
        if lease.capability == "external_skill":
            allowed = set(payload.target_skills)
            if not lease.target_skills or not set(lease.target_skills).issubset(allowed):
                return False
        return True

    def load_all(self) -> list[CapabilityLease]:
        if not self.leases_path.exists():
            return []
        raw = self.leases_path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return []
        items_obj: object = json.loads(raw)
        if not isinstance(items_obj, list):
            return []
        return [CapabilityLease.model_validate(item) for item in cast(list[Any], items_obj)]

    def _save_all(self, leases: list[CapabilityLease]) -> None:
        serialized = json.dumps(
            [item.model_dump(mode="json") for item in leases],
            ensure_ascii=False,
            indent=2,
        )
        atomic_write_text(self.leases_path, serialized + "\n")

    def grant(
        self,
        *,
        task_id: str,
        capability: RequestedCapability,
        approval_id: str,
        duration_sec: int,
        now: datetime,
        target_skills: list[str] | None = None,
    ) -> CapabilityLease:
        lease = CapabilityLease(
            lease_id=new_ulid(now),
            task_id=task_id,
            capability=capability,
            target_skills=list(target_skills or []),
            approval_id=approval_id,
            granted_at=now,
            expires_at=now + timedelta(seconds=duration_sec),
            revoked=False,
        )
        with file_lock(self.leases_path):
            leases = self.load_all()
            leases.append(lease)
            self._save_all(leases)
        return lease

    def has_active_lease(
        self,
        *,
        task_id: str,
        capability: RequestedCapability,
        now: datetime,
    ) -> bool:
        verified = self._load_verified_jit_tickets()
        return any(
            lease.task_id == task_id
            and lease.capability == capability
            and lease.is_active(now)
            and self._is_lease_backed_by_ticket(lease, verified)
            for lease in self.load_all()
        )

    def get_active_external_skills(self, *, task_id: str, now: datetime) -> list[str]:
        """Return deduplicated list of external skills actively leased to `task_id`."""
        verified = self._load_verified_jit_tickets()
        skills: list[str] = []
        for lease in self.load_all():
            if (
                lease.task_id == task_id
                and lease.capability == "external_skill"
                and lease.is_active(now)
                and self._is_lease_backed_by_ticket(lease, verified)
            ):
                for skill in lease.target_skills:
                    if skill not in skills:
                        skills.append(skill)
        return skills

    def revoke_task_leases(self, task_id: str) -> int:
        with file_lock(self.leases_path):
            leases = self.load_all()
            updated: list[CapabilityLease] = []
            revoked_count = 0
            for lease in leases:
                if lease.task_id == task_id and not lease.revoked:
                    updated.append(lease.model_copy(update={"revoked": True}))
                    revoked_count += 1
                else:
                    updated.append(lease)
            if revoked_count > 0:
                self._save_all(updated)
            return revoked_count
