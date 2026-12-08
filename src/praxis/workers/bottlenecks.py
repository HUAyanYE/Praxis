"""Pure deterministic weekly Top-N anomaly bottleneck analyzer (zero LLM cost)."""

from __future__ import annotations

from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field

from praxis.schemas.log import WorkerOutcomePayload
from praxis.schemas.telemetry import RunMetric, TelemetryStore
from praxis.storage.log_store import LogStore


class BottleneckEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    backend: str
    est_tier: str
    active_sec: float
    cost_usd: float
    outcome: str
    summary: str = ""


class BottleneckReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_runs: int = 0
    top_by_active_sec: list[BottleneckEntry] = Field(default_factory=list[BottleneckEntry])
    top_by_cost_usd: list[BottleneckEntry] = Field(default_factory=list[BottleneckEntry])
    small_tier_overruns: list[BottleneckEntry] = Field(default_factory=list[BottleneckEntry])
    aborted_loops: list[BottleneckEntry] = Field(default_factory=list[BottleneckEntry])


def _load_worker_summaries(log_store: LogStore, since: datetime) -> dict[str, str]:
    summaries: dict[str, str] = {}
    for ev in log_store.read_range(since, skip_system_audit=True):
        if isinstance(ev.payload, WorkerOutcomePayload):
            summaries[ev.payload.task_id] = ev.payload.summary.replace("\n", " ")[:180]
    return summaries


def _to_entry(metric: RunMetric, summaries: dict[str, str]) -> BottleneckEntry:
    return BottleneckEntry(
        task_id=metric.task_id,
        backend=metric.backend,
        est_tier=metric.est_tier,
        active_sec=metric.active_sec,
        cost_usd=metric.cost_usd,
        outcome=metric.outcome,
        summary=summaries.get(metric.task_id, ""),
    )


def analyze_bottlenecks(
    *,
    telemetry_store: TelemetryStore,
    log_store: LogStore,
    now: datetime,
    days: int = 7,
    small_soft_pause_sec: int = 300,
    top_n: int = 3,
) -> BottleneckReport:
    """Identify Top-N slowest/costliest runs, S-tier overruns, and aborted_loop anomalies."""
    since = now - timedelta(days=days)
    metrics = telemetry_store.read_range(since, now)
    if not metrics:
        return BottleneckReport()

    summaries = _load_worker_summaries(log_store, since)
    by_sec = sorted(metrics, key=lambda m: m.active_sec, reverse=True)[:top_n]
    by_cost = sorted(metrics, key=lambda m: m.cost_usd, reverse=True)[:top_n]
    s_overruns = [
        m for m in metrics if m.est_tier == "S" and m.active_sec > float(small_soft_pause_sec)
    ]
    loops = [m for m in metrics if m.outcome == "aborted_loop"]

    return BottleneckReport(
        total_runs=len(metrics),
        top_by_active_sec=[_to_entry(m, summaries) for m in by_sec],
        top_by_cost_usd=[_to_entry(m, summaries) for m in by_cost],
        small_tier_overruns=[_to_entry(m, summaries) for m in s_overruns],
        aborted_loops=[_to_entry(m, summaries) for m in loops],
    )
