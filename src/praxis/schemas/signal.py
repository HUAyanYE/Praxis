"""Canonical Signal, AttachmentRef, and pluggable Source configuration schemas (M6a)."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ULID_RE = re.compile(r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")
_SAFE_SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
MAX_CURSOR_CHARS = 512


def sanitize_cursor(cursor: str | None) -> str | None:
    """Strip NUL/newlines/control chars and cap length to prevent env/prompt injection."""
    if cursor is None:
        return None
    cleaned = _CONTROL_CHARS_RE.sub("", cursor).strip()
    if not cleaned:
        return None
    return cleaned[:MAX_CURSOR_CHARS]

AttachmentKind = Literal["image", "audio", "video", "file", "url"]
SignalTrust = Literal["derived", "external_untrusted"]
SignalCategory = Literal[
    "repo_activity",
    "file_change",
    "message",
    "mail",
    "calendar",
    "health",
    "task_progress",
    "custom",
]
SignalRouteAction = Literal["drop", "log_only", "evaluate"]
MetricOp = Literal["lt", "le", "gt", "ge", "eq"]
SourceAdapterKind = Literal["local_git", "push_only", "command", "worker"]


def _require_tz(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value


def derive_signal_external_id(source_id: str, ts: datetime, title: str, summary: str) -> str:
    """Deterministically derive an idempotent external_id when a source omits one."""
    raw = f"{source_id}|{ts.isoformat()}|{title.strip()}|{summary.strip()}"
    return "auto:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class AttachmentRef(BaseModel):
    """Lightweight content-addressed reference to externalized media or URL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attachment_id: str
    kind: AttachmentKind
    mime_type: str = Field(default="application/octet-stream", max_length=120)
    size_bytes: int = Field(default=0, ge=0)
    sha256: str | None = None
    local_path: str | None = None
    url: str | None = Field(default=None, max_length=2_000)
    filename: str = Field(default="", max_length=200)
    caption: str = Field(default="", max_length=400)

    @field_validator("attachment_id")
    @classmethod
    def _val_ulid(cls, value: str) -> str:
        if not _ULID_RE.match(value):
            raise ValueError(f"Invalid attachment_id ULID: {value!r}")
        return value

    @model_validator(mode="after")
    def _val_kind_location(self) -> AttachmentRef:
        if self.kind == "url":
            if not self.url:
                raise ValueError("AttachmentRef with kind='url' requires an http(s):// url.")
            if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in self.url):
                raise ValueError("AttachmentRef url must not contain whitespace or control chars.")
            low = self.url.lower()
            if not (low.startswith("http://") or low.startswith("https://")):
                raise ValueError("AttachmentRef with kind='url' requires an http(s):// url.")
        else:
            if not self.local_path or not self.local_path.strip():
                raise ValueError(
                    f"AttachmentRef with kind={self.kind!r} requires a non-empty local_path."
                )
        return self


class Signal(BaseModel):
    """Unified read-only observation envelope emitted by any Source adapter or Push inbox."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(min_length=1, max_length=64)
    external_id: str = Field(min_length=1, max_length=200)
    ts: datetime
    trust: SignalTrust = "external_untrusted"
    category: SignalCategory = "custom"
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=8_000)
    url_or_ref: str | None = Field(default=None, max_length=500)
    tags: list[str] = Field(default_factory=list[str])
    attachments: list[AttachmentRef] = Field(default_factory=list[AttachmentRef])
    metrics: dict[str, float] = Field(default_factory=dict[str, float])
    raw_metadata: dict[str, str] = Field(default_factory=dict[str, str])

    @field_validator("source_id")
    @classmethod
    def _val_source_id(cls, value: str) -> str:
        norm = value.strip().lower()
        if not _SAFE_SOURCE_ID_RE.match(norm):
            raise ValueError(
                f"Invalid source_id {value!r}: expected lowercase [a-z0-9_-], max 64 chars."
            )
        return norm

    @field_validator("ts")
    @classmethod
    def _val_ts(cls, value: datetime) -> datetime:
        return _require_tz(value, "Signal.ts")

    @field_validator("metrics")
    @classmethod
    def _val_metrics(cls, value: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in value.items():
            if isinstance(v, bool) or not math.isfinite(float(v)):
                raise ValueError(f"Metric {k!r} must be a finite number (got {v!r}).")
            out[k] = float(v)
        return out


class MetricRuleConfig(BaseModel):
    """Zero-LLM numeric threshold rule for deterministic signal routing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str = Field(min_length=1, max_length=80)
    op: MetricOp
    value: float = Field(allow_inf_nan=False)
    action: SignalRouteAction = "evaluate"

    def matches(self, metrics: dict[str, float]) -> bool:
        if self.metric not in metrics:
            return False
        actual = float(metrics[self.metric])
        if self.op == "lt":
            return actual < self.value
        if self.op == "le":
            return actual <= self.value
        if self.op == "gt":
            return actual > self.value
        if self.op == "ge":
            return actual >= self.value
        return actual == self.value


class SourceConfig(BaseModel):
    """Static source declaration in ~/.praxis/sources.toml (trust override is authoritative)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter: SourceAdapterKind = "push_only"
    enabled: bool = True
    trust: SignalTrust = "external_untrusted"
    default_action: SignalRouteAction = "log_only"
    repo: Path | None = None
    command: list[str] = Field(default_factory=list[str])
    env_keys: list[str] = Field(default_factory=list[str])
    timeout_sec: float = Field(default=20.0, gt=0.0, le=300.0)
    sandbox_profile: Literal["tool_readonly", "web_readonly"] = "web_readonly"
    spec: str = Field(default="", max_length=2_000)
    normalize_unstructured: bool = False
    allow_categories: list[SignalCategory] = Field(default_factory=list[SignalCategory])
    deny_categories: list[SignalCategory] = Field(default_factory=list[SignalCategory])
    exclude_patterns: list[str] = Field(default_factory=list[str])
    include_evaluate_patterns: list[str] = Field(default_factory=list[str])
    metric_rules: list[MetricRuleConfig] = Field(default_factory=list[MetricRuleConfig])

    @field_validator("exclude_patterns", "include_evaluate_patterns")
    @classmethod
    def _val_regexes(cls, patterns: list[str]) -> list[str]:
        for pat in patterns:
            try:
                re.compile(pat)
            except re.error as exc:
                raise ValueError(f"Invalid regex pattern {pat!r} in sources.toml: {exc}") from exc
        return patterns


class SourcesRegistryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: dict[str, SourceConfig] = Field(default_factory=dict[str, SourceConfig])

    @field_validator("sources")
    @classmethod
    def _val_source_keys(cls, value: dict[str, SourceConfig]) -> dict[str, SourceConfig]:
        out: dict[str, SourceConfig] = {}
        for k, v in value.items():
            norm = k.strip().lower()
            if not _SAFE_SOURCE_ID_RE.match(norm):
                raise ValueError(f"Invalid source name {k!r} in sources.toml.")
            out[norm] = v
        return out


class SourceCursorState(BaseModel):
    """Persisted incremental cursor, bounded dedup LRU, and last error per source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cursor: str | None = None
    last_sync_at: datetime | None = None
    recent_dedup_keys: list[str] = Field(default_factory=list[str])
    last_error: str | None = None

    @field_validator("last_sync_at")
    @classmethod
    def _val_sync_ts(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz(value, "SourceCursorState.last_sync_at")
        return None


class SourcesState(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: dict[str, SourceCursorState] = Field(default_factory=dict[str, SourceCursorState])


class IngestResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    external_id: str
    action: Literal["duplicate", "drop", "log_only", "evaluate"]
    event_id: str | None = None


class SourceSyncSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    adapter: str
    fetched: int = 0
    evaluated: int = 0
    logged_only: int = 0
    dropped: int = 0
    duplicates: int = 0
    error: str | None = None


class SyncReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    inbox_processed: int = 0
    inbox_failed: int = 0
    source_summaries: list[SourceSyncSummary] = Field(default_factory=list[SourceSyncSummary])
    total_evaluated: int = 0
    total_logged_only: int = 0
    total_dropped: int = 0
    total_duplicates: int = 0
