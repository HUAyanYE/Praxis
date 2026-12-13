"""Isolated execution telemetry schema (stored in ~/.praxis/telemetry/runs.jsonl)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from praxis.schemas.log import ULID_RE
from praxis.schemas.worker import SizeTier
from praxis.storage.atomic import file_lock

RunMetricOutcome = Literal["succeeded", "paused_resumed", "aborted_loop", "failed"]


class RunMetric(BaseModel):
    """Execution telemetry row strictly isolated from PersonalLog."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    ts: datetime
    backend: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=120)
    role_profile: str | None = None
    space: str | None = None
    skills_used: list[str] = Field(default_factory=list[str])
    est_tier: SizeTier
    active_sec: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)
    outcome: RunMetricOutcome

    @field_validator("task_id")
    @classmethod
    def _val_ulid(cls, value: str) -> str:
        if not ULID_RE.match(value):
            raise ValueError(f"Invalid telemetry task_id ULID: {value!r}")
        return value

    @field_validator("ts")
    @classmethod
    def _val_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("RunMetric.ts must be timezone-aware.")
        return value


class TelemetryStore:
    """Append-only UTF-8 LF JSONL store for ~/.praxis/telemetry/runs.jsonl."""

    def __init__(self, runs_path: Path) -> None:
        self.runs_path = runs_path

    def append(self, metric: RunMetric) -> None:
        self.runs_path.parent.mkdir(parents=True, exist_ok=True)
        line = metric.model_dump_json() + "\n"
        with (
            file_lock(self.runs_path),
            self.runs_path.open("a", encoding="utf-8", newline="\n") as fh,
        ):
            fh.write(line)
            fh.flush()

    def read_range(self, since: datetime, until: datetime | None = None) -> list[RunMetric]:
        if not self.runs_path.exists():
            return []
        metrics: list[RunMetric] = []
        with self.runs_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
            for raw in fh:
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    metric = RunMetric.model_validate_json(stripped)
                except (ValueError, ValidationError):
                    continue
                if metric.ts < since:
                    continue
                if until is not None and metric.ts > until:
                    continue
                metrics.append(metric)
        return metrics
