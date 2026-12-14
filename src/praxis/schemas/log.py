"""LogEvent schema and 5-kind discriminated union payloads (WAL source of truth)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from praxis.schemas.signal import AttachmentRef

ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")

TrustLevel = Literal["owner", "derived", "external_untrusted"]
EventKind = Literal[
    "human_note",
    "epoch_digest",
    "worker_outcome",
    "external_event",
    "system_audit",
]


class HumanNotePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["human_note"] = "human_note"
    text: str = Field(min_length=1, max_length=32_000)


class EpochDigestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["epoch_digest"] = "epoch_digest"
    summary: str = Field(min_length=1, max_length=16_000)
    decisions: list[str] = Field(default_factory=list)
    transcript_ref: str | None = None


class WorkerOutcomePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["worker_outcome"] = "worker_outcome"
    task_id: str = Field(min_length=1, max_length=64)
    backend: str = Field(min_length=1, max_length=64)
    status: Literal["succeeded", "failed", "aborted_loop", "detached_completed"]
    summary: str = Field(min_length=1, max_length=16_000)
    repo: str | None = None
    space: str | None = None
    artifacts: list[str] = Field(default_factory=list)
    transcript_ref: str | None = None


class ExternalEventPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["external_event"] = "external_event"
    origin: str = Field(min_length=1, max_length=120)
    summary: str = Field(min_length=1, max_length=16_000)
    url_or_ref: str | None = None
    # M6a optional lossless unified Signal fields (100% backward compatible with legacy WAL)
    source_id: str | None = None
    external_id: str | None = None
    category: str | None = None
    title: str | None = None
    tags: list[str] = Field(default_factory=list[str])
    metrics: dict[str, float] = Field(default_factory=dict[str, float])
    attachments: list[AttachmentRef] = Field(default_factory=list[AttachmentRef])
    route_action: Literal["log_only", "evaluate"] | None = None


class SystemAuditPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["system_audit"] = "system_audit"
    action: str = Field(min_length=1, max_length=80)
    detail: str = Field(min_length=1, max_length=4000)
    related_ids: list[str] = Field(default_factory=list)


LogPayload = Annotated[
    HumanNotePayload
    | EpochDigestPayload
    | WorkerOutcomePayload
    | ExternalEventPayload
    | SystemAuditPayload,
    Field(discriminator="kind"),
]


class LogEvent(BaseModel):
    """Immutable 5-field semantic event record stored in PersonalLog/events/YYYY-MM.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    ts: datetime
    kind: EventKind
    trust: TrustLevel
    payload: LogPayload

    @field_validator("id")
    @classmethod
    def _validate_ulid(cls, value: str) -> str:
        if not ULID_RE.match(value):
            raise ValueError(f"Invalid ULID format: {value!r}")
        return value

    @field_validator("ts")
    @classmethod
    def _validate_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("LogEvent.ts must be timezone-aware.")
        return value

    @model_validator(mode="after")
    def _validate_kind_matches_payload(self) -> LogEvent:
        if self.kind != self.payload.kind:
            raise ValueError(
                f"LogEvent.kind ({self.kind!r}) does not match payload.kind ({self.payload.kind!r})"
            )
        return self


def extract_searchable_text(event: LogEvent) -> str:
    """Extract clean plain text from a LogEvent payload for FTS5 indexing and guard checks."""
    p = event.payload
    if isinstance(p, HumanNotePayload):
        return p.text
    if isinstance(p, EpochDigestPayload):
        parts = [p.summary, *p.decisions]
        return "\n".join(part for part in parts if part)
    if isinstance(p, WorkerOutcomePayload):
        parts = [p.summary, f"task:{p.task_id}", f"backend:{p.backend}"]
        if p.repo:
            parts.append(f"repo:{p.repo}")
        if p.space:
            parts.append(f"space:{p.space}")
        parts.extend(p.artifacts)
        return "\n".join(part for part in parts if part)
    if isinstance(p, ExternalEventPayload):
        parts = [p.origin]
        if p.source_id:
            parts.append(f"source:{p.source_id}")
        if p.category:
            parts.append(f"category:{p.category}")
        if p.title:
            parts.append(p.title)
        parts.append(p.summary)
        if p.tags:
            parts.append(" ".join(p.tags))
        if p.url_or_ref:
            parts.append(p.url_or_ref)
        return "\n".join(part for part in parts if part)
    return f"{p.action}: {p.detail}"
