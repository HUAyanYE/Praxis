"""Proactive DecisionCard and Dynamic DecisionBoundary schemas (M6b)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from praxis.schemas.backend_manifest import DispatchPlan

_ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")
_SAFE_OPTION_KEY_RE = re.compile(r"^[A-Z0-9_-]{1,16}$")

NecessityTrigger = Literal[
    "state_inflection",
    "cross_source_conflict",
    "deadline_window",
    "worker_blocked_or_ready",
]
DecisionActionKind = Literal[
    "dispatch_worker",
    "merge_worktree",
    "followup_worker",
    "update_l1",
    "manual_only",
    "defer",
]
DecisionStatus = Literal["pending", "accepted", "deferred", "dismissed", "expired"]
DecisionUrgency = Literal["normal", "urgent"]


def _require_tz(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value


class DecisionOption(BaseModel):
    """Discrete actionable choice presented on a proactive DecisionCard."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=16)
    label: str = Field(min_length=1, max_length=120)
    consequence: str = Field(min_length=1, max_length=240)
    recommended: bool = False
    action_kind: DecisionActionKind = "manual_only"
    action_args: dict[str, Any] = Field(default_factory=dict[str, Any])

    @field_validator("key")
    @classmethod
    def _val_key(cls, value: str) -> str:
        clean = value.strip().upper()
        if (
            not _SAFE_OPTION_KEY_RE.match(clean)
            or clean in ("DEFER", "DISMISS", "MUTE")
        ):
            raise ValueError(
                f"Invalid or reserved DecisionOption.key {value!r}: expected [A-Z0-9_-]{{1,16}}."
            )
        return clean


class DecisionCard(BaseModel):
    """Actionable proactive recommendation passing the Necessary x Useful dual funnel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision_id: str
    created_at: datetime
    expires_at: datetime
    dedup_key: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=120)
    necessity_trigger: NecessityTrigger
    why_now: str = Field(min_length=1, max_length=500)
    cost_of_inaction: str = Field(min_length=1, max_length=300)
    urgency: DecisionUrgency = "normal"
    tainted: bool = False
    source_keys: list[str] = Field(default_factory=list[str])
    evidence_ids: list[str] = Field(default_factory=list[str])
    options: list[DecisionOption] = Field(min_length=2, max_length=3)
    status: DecisionStatus = "pending"
    chosen_option: str | None = None
    decided_at: datetime | None = None
    decision_note: str | None = None

    @field_validator("decision_id")
    @classmethod
    def _val_ulid(cls, value: str) -> str:
        if not _ULID_RE.match(value):
            raise ValueError(f"Invalid decision_id ULID: {value!r}")
        return value

    @field_validator("created_at")
    @classmethod
    def _val_created(cls, value: datetime) -> datetime:
        return _require_tz(value, "DecisionCard.created_at")

    @field_validator("expires_at")
    @classmethod
    def _val_expires(cls, value: datetime) -> datetime:
        return _require_tz(value, "DecisionCard.expires_at")

    @field_validator("decided_at")
    @classmethod
    def _val_decided(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz(value, "DecisionCard.decided_at")
        return None

    @model_validator(mode="after")
    def _val_card_invariants(self) -> DecisionCard:
        keys = [o.key.upper() for o in self.options]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate option keys in DecisionCard: {keys}")
        if self.expires_at <= self.created_at:
            raise ValueError("DecisionCard.expires_at must be strictly after created_at.")
        return self


class BoundaryRuleStat(BaseModel):
    """Per-(source_id:category) preference & auto-mute statistics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pattern_key: str = Field(min_length=1, max_length=120)
    accepted_count: int = Field(default=0, ge=0)
    dismissed_count: int = Field(default=0, ge=0)
    consecutive_dismissals: int = Field(default=0, ge=0)
    muted: bool = False
    muted_reason: str | None = Field(default=None, max_length=240)
    cooldown_until: datetime | None = None
    updated_at: datetime

    @field_validator("updated_at")
    @classmethod
    def _val_updated(cls, value: datetime) -> datetime:
        return _require_tz(value, "BoundaryRuleStat.updated_at")

    @field_validator("cooldown_until")
    @classmethod
    def _val_cooldown(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz(value, "BoundaryRuleStat.cooldown_until")
        return None


class DecisionBoundaryState(BaseModel):
    """Dynamic personal decision boundary persisted at ~/.praxis/decision-boundary.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    focus_mode: bool = False
    focus_until: datetime | None = None
    max_cards_per_batch: int = Field(default=3, ge=1, le=5)
    auto_mute_after_dismissals: int = Field(default=2, ge=1, le=10)
    last_evaluated_event_id: str | None = None
    dedup_cooldowns: dict[str, datetime] = Field(default_factory=dict[str, datetime])
    rules: dict[str, BoundaryRuleStat] = Field(default_factory=dict[str, BoundaryRuleStat])

    @field_validator("focus_until")
    @classmethod
    def _val_focus_until(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz(value, "DecisionBoundaryState.focus_until")
        return None

    @field_validator("last_evaluated_event_id")
    @classmethod
    def _val_last_event_id(cls, value: str | None) -> str | None:
        if value is not None and not _ULID_RE.match(value):
            raise ValueError(f"Invalid last_evaluated_event_id ULID: {value!r}")
        return value

    @field_validator("dedup_cooldowns")
    @classmethod
    def _val_dedup_cooldowns(cls, value: dict[str, datetime]) -> dict[str, datetime]:
        return {
            k.strip().lower(): _require_tz(v, f"dedup_cooldowns[{k!r}]")
            for k, v in value.items()
            if k.strip()
        }


class RecommendResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    cards_created: list[DecisionCard] = Field(default_factory=list[DecisionCard])
    candidates_scanned: int = 0
    llm_invoked: bool = False
    skipped_reason: str | None = None
    warnings: list[str] = Field(default_factory=list[str])


class DecisionExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    card: DecisionCard
    outcome: Literal["executed", "plan_ready", "deferred", "dismissed", "muted"]
    detail: str
    dispatch_plan: DispatchPlan | None = None
    merge_task_id: str | None = None
    merge_detail: str | None = None
    followup_task_id: str | None = None
    followup_spec: str | None = None
    needs_confirmation: bool = False
    auto_muted_keys: list[str] = Field(default_factory=list[str])
