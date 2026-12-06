"""L1 ActiveState, 9-op DeltaOp discriminated union, and DistillCandidate schemas."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from praxis.schemas.log import ULID_RE, TrustLevel

THREAD_ID_RE = re.compile(r"^thr_[a-z0-9_]{2,36}$")
LOOP_ID_RE = re.compile(r"^loop_[a-z0-9_]{2,36}$")
CONSTRAINT_ID_RE = re.compile(r"^con_[a-z0-9_]{2,36}$")
QUESTION_ID_RE = re.compile(r"^q_[a-z0-9_]{2,36}$")


def _check_pattern(pattern: re.Pattern[str], label: str, value: str) -> str:
    if not pattern.match(value):
        raise ValueError(f"Invalid {label}: {value!r} (expected {pattern.pattern})")
    return value


def _check_ulid_list(values: list[str]) -> list[str]:
    if not values:
        raise ValueError("source_logs must not be empty.")
    for item in values:
        if not ULID_RE.match(item):
            raise ValueError(f"Invalid ULID in source_logs: {item!r}")
    return values


class ActiveThread(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    title: str = Field(min_length=1, max_length=80)
    status: Literal["active", "blocked"]
    state: str = Field(min_length=1, max_length=280)
    next_action: str = Field(min_length=1, max_length=200)
    last_touched: date
    owner_locked: bool = False
    source_logs: list[str]

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(THREAD_ID_RE, "ActiveThread.id", value)

    @field_validator("source_logs")
    @classmethod
    def _val_logs(cls, value: list[str]) -> list[str]:
        return _check_ulid_list(value)


class PendingLoop(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    waiting_for: str = Field(min_length=1, max_length=200)
    check_after: date
    source_logs: list[str]

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(LOOP_ID_RE, "PendingLoop.id", value)

    @field_validator("source_logs")
    @classmethod
    def _val_logs(cls, value: list[str]) -> list[str]:
        return _check_ulid_list(value)


class TransientConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    content: str = Field(min_length=1, max_length=240)
    expires_at: date
    trust: TrustLevel
    source_logs: list[str]

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(CONSTRAINT_ID_RE, "TransientConstraint.id", value)

    @field_validator("source_logs")
    @classmethod
    def _val_logs(cls, value: list[str]) -> list[str]:
        return _check_ulid_list(value)


class OpenQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    question: str = Field(min_length=1, max_length=240)
    last_touched: date
    source_logs: list[str]

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(QUESTION_ID_RE, "OpenQuestion.id", value)

    @field_validator("source_logs")
    @classmethod
    def _val_logs(cls, value: list[str]) -> list[str]:
        return _check_ulid_list(value)


class ActiveStateL1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    updated_at: datetime
    last_log_cursor: str | None = None
    active_threads: list[ActiveThread] = Field(default_factory=list[ActiveThread])
    pending_loops: list[PendingLoop] = Field(default_factory=list[PendingLoop])
    transient_constraints: list[TransientConstraint] = Field(
        default_factory=list[TransientConstraint]
    )
    open_questions: list[OpenQuestion] = Field(default_factory=list[OpenQuestion])

    @field_validator("updated_at")
    @classmethod
    def _val_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("ActiveStateL1.updated_at must be timezone-aware.")
        return value

    @field_validator("last_log_cursor")
    @classmethod
    def _val_cursor(cls, value: str | None) -> str | None:
        if value is not None and not ULID_RE.match(value):
            raise ValueError(f"Invalid ULID cursor: {value!r}")
        return value


# --- 9 DeltaOp primitives (the ONLY legal mutations LLM can propose for L1) ---


class UpsertThreadOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["upsert_thread"] = "upsert_thread"
    id: str
    title: str = Field(min_length=1, max_length=80)
    status: Literal["active", "blocked"]
    state: str = Field(min_length=1, max_length=280)
    next_action: str = Field(min_length=1, max_length=200)
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(THREAD_ID_RE, "UpsertThreadOp.id", value)


class CloseThreadOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["close_thread"] = "close_thread"
    id: str
    resolution: str = Field(min_length=1, max_length=240)
    distill_worth: bool = False
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(THREAD_ID_RE, "CloseThreadOp.id", value)


class TouchThreadOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["touch_thread"] = "touch_thread"
    id: str
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(THREAD_ID_RE, "TouchThreadOp.id", value)


class UpsertLoopOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["upsert_loop"] = "upsert_loop"
    id: str
    waiting_for: str = Field(min_length=1, max_length=200)
    check_after: date
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(LOOP_ID_RE, "UpsertLoopOp.id", value)


class CloseLoopOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["close_loop"] = "close_loop"
    id: str
    resolution: str = Field(min_length=1, max_length=240)
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(LOOP_ID_RE, "CloseLoopOp.id", value)


class AddConstraintOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["add_constraint"] = "add_constraint"
    id: str
    content: str = Field(min_length=1, max_length=240)
    expires_at: date
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(CONSTRAINT_ID_RE, "AddConstraintOp.id", value)


class RemoveConstraintOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["remove_constraint"] = "remove_constraint"
    id: str
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(CONSTRAINT_ID_RE, "RemoveConstraintOp.id", value)


class UpsertQuestionOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["upsert_question"] = "upsert_question"
    id: str
    question: str = Field(min_length=1, max_length=240)
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(QUESTION_ID_RE, "UpsertQuestionOp.id", value)


class ResolveQuestionOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["resolve_question"] = "resolve_question"
    id: str
    answer_summary: str = Field(min_length=1, max_length=240)
    distill_worth: bool = False
    source_log_id: str

    @field_validator("id")
    @classmethod
    def _val_id(cls, value: str) -> str:
        return _check_pattern(QUESTION_ID_RE, "ResolveQuestionOp.id", value)


DeltaOp = Annotated[
    UpsertThreadOp
    | CloseThreadOp
    | TouchThreadOp
    | UpsertLoopOp
    | CloseLoopOp
    | AddConstraintOp
    | RemoveConstraintOp
    | UpsertQuestionOp
    | ResolveQuestionOp,
    Field(discriminator="op"),
]


class ProjectionBatchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    ops: list[DeltaOp] = Field(default_factory=list[DeltaOp])
    skipped_log_ids: list[str] = Field(default_factory=list[str])


class DistillCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str
    created_at: datetime
    origin_kind: Literal["closed_thread", "resolved_question"]
    origin_id: str
    title_or_question: str
    resolution: str
    source_logs: list[str]
    consumed: bool = False

    @field_validator("candidate_id")
    @classmethod
    def _val_cid(cls, value: str) -> str:
        if not ULID_RE.match(value):
            raise ValueError(f"Invalid candidate ULID: {value!r}")
        return value

    @field_validator("source_logs")
    @classmethod
    def _val_logs(cls, value: list[str]) -> list[str]:
        return _check_ulid_list(value)
