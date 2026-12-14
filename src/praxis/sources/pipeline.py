"""Unified SourcePipeline: trust override, dedup, redaction, 0-LLM routing & WAL ingest."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from praxis.errors import ConfigError, LLMProjectionError
from praxis.llm.client import LLMClientProtocol
from praxis.schemas.log import ExternalEventPayload, LogEvent
from praxis.schemas.signal import (
    AttachmentRef,
    IngestResult,
    Signal,
    SignalCategory,
    SignalRouteAction,
    SourceConfig,
    SourcesRegistryConfig,
    SourceSyncSummary,
    SyncReport,
    derive_signal_external_id,
    sanitize_cursor,
)
from praxis.sources.base import SourceAdapter, SourceStateStore
from praxis.sources.command import CommandSourceAdapter, coerce_signal_item
from praxis.sources.local_git import LocalGitSourceAdapter
from praxis.sources.worker_source import WorkerSourceAdapter
from praxis.storage.atomic import file_lock
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.workers.runner import WorkerRunner

NORMALIZE_SIGNAL_PROMPT = """你是 Praxis 的信息源标准化归一器。
将输入的原始非结构化文本（如转发消息、邮件片段、网页剪贴或传感器文本）提炼成一条标准 Signal JSON：
- 严格保留事实，绝不编造；
- 选择最贴切的 `category`；
- 提取简洁的 `title` 与去噪 `summary`；
- 如文本包含可量化数值（如睡眠小时数、心率、未读数等），提取进 `metrics`。"""


class _NormalizedSignalDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    category: SignalCategory = "custom"
    title: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=8_000)
    tags: list[str] = Field(default_factory=list[str])
    metrics: dict[str, float] = Field(default_factory=dict[str, float])
    url_or_ref: str | None = Field(default=None, max_length=500)


class SignalNormalizer:
    """Optional thin LLM normalizer for raw unstructured Push drop-ins."""

    def __init__(self, llm_client: LLMClientProtocol) -> None:
        self.llm_client = llm_client

    async def normalize(
        self,
        raw_text: str,
        *,
        source_id: str,
        config: SourceConfig,
        now: datetime,
        attachments: Sequence[AttachmentRef] = (),
    ) -> Signal:
        res = await self.llm_client.complete_json(
            system_prompt=NORMALIZE_SIGNAL_PROMPT,
            user_prompt=f"Source: {source_id}\n\nRaw Content:\n{raw_text[:12_000]}",
            response_model=_NormalizedSignalDraft,
            temperature=0.0,
        )
        d = res.parsed
        ext_id = derive_signal_external_id(source_id, now, d.title, d.summary)
        return Signal(
            source_id=source_id,
            external_id=ext_id,
            ts=now,
            trust=config.trust,
            category=d.category,
            title=d.title[:200],
            summary=d.summary[:8_000],
            url_or_ref=d.url_or_ref[:500] if d.url_or_ref else None,
            tags=d.tags,
            attachments=list(attachments),
            metrics=d.metrics,
        )


def evaluate_signal_route(signal: Signal, config: SourceConfig) -> SignalRouteAction:
    """Zero-LLM deterministic pre-filter deciding drop / log_only / evaluate."""
    if config.deny_categories and signal.category in config.deny_categories:
        return "drop"
    if config.allow_categories and signal.category not in config.allow_categories:
        return "drop"

    haystack = "\n".join(
        [
            signal.title,
            signal.summary,
            *signal.tags,
            *signal.raw_metadata.values(),
        ]
    )
    for pat in config.exclude_patterns:
        if re.search(pat, haystack, re.IGNORECASE):
            return "drop"

    for rule in config.metric_rules:
        if rule.matches(signal.metrics):
            return rule.action

    for pat in config.include_evaluate_patterns:
        if re.search(pat, haystack, re.IGNORECASE):
            return "evaluate"

    return config.default_action


def _unique_archive_dest(dest_dir: Path, filename: str, now: datetime) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    p = Path(filename)
    return dest_dir / f"{p.stem}_{new_ulid(now)[:8]}{p.suffix}"


class SourcePipeline:
    """Single deterministic ingress gate for all Push and Pull Sources."""

    def __init__(
        self,
        *,
        sources_config: SourcesRegistryConfig,
        state_store: SourceStateStore,
        log_store: LogStore,
        index_db: IndexDB,
        inbox_dir: Path,
        worker_runner: WorkerRunner | None = None,
        llm_client: LLMClientProtocol | None = None,
        adapters: dict[str, SourceAdapter] | None = None,
    ) -> None:
        self.sources_config = sources_config
        self.state_store = state_store
        self.log_store = log_store
        self.index_db = index_db
        self.inbox_dir = inbox_dir.expanduser().resolve()
        self.normalizer = SignalNormalizer(llm_client) if llm_client is not None else None
        self._adapters: dict[str, SourceAdapter] = {
            "local_git": LocalGitSourceAdapter(),
            "command": CommandSourceAdapter(),
            "worker": WorkerSourceAdapter(worker_runner),
        }
        if adapters:
            self._adapters.update(adapters)

    def _resolve_source_cfg(self, source_id: str) -> SourceConfig:
        norm = source_id.strip().lower()
        return self.sources_config.sources.get(
            norm,
            SourceConfig(
                adapter="push_only",
                trust="external_untrusted",
                default_action="log_only",
            ),
        )

    def _validate_push_source(self, source_id: str) -> SourceConfig:
        """Prevent untrusted Push/Inbox drops from spoofing Pull-only or disabled sources."""
        norm = source_id.strip().lower()
        configured = self.sources_config.sources.get(norm)
        if configured is not None:
            if not configured.enabled:
                raise ConfigError(f"Push rejected: source {norm!r} is disabled.")
            if configured.adapter != "push_only":
                raise ConfigError(
                    f"Push rejected: source {norm!r} is configured as adapter="
                    f"{configured.adapter!r}, not 'push_only'."
                )
            return configured
        return SourceConfig(
            adapter="push_only",
            trust="external_untrusted",
            default_action="log_only",
        )

    def _redact_attachments(self, attachments: Sequence[AttachmentRef]) -> list[AttachmentRef]:
        redacted: list[AttachmentRef] = []
        for att in attachments:
            updates: dict[str, Any] = {
                "caption": self.log_store.redact_text(att.caption)[:400],
                "filename": self.log_store.redact_text(att.filename)[:200],
            }
            if att.url is not None:
                redacted_url = self.log_store.redact_text(att.url)[:2_000]
                if redacted_url.startswith(("http://", "https://")):
                    updates["url"] = redacted_url
            redacted.append(att.model_copy(update=updates))
        return redacted

    def ingest_signal(
        self,
        signal: Signal,
        *,
        now: datetime,
        from_push: bool = False,
    ) -> IngestResult:
        """Apply trust override, dedup, full redaction, 0-LLM routing, and WAL write."""
        cfg = (
            self._validate_push_source(signal.source_id)
            if from_push
            else self._resolve_source_cfg(signal.source_id)
        )
        if not cfg.enabled:
            return IngestResult(
                source_id=signal.source_id,
                external_id=signal.external_id,
                action="drop",
            )

        enforced_trust: Literal["derived", "external_untrusted"] = cfg.trust
        if cfg.adapter == "worker":
            enforced_trust = "external_untrusted"

        # Check duplicate BEFORE committing WAL, and persist dedup key ONLY AFTER success!
        if self.state_store.is_duplicate(signal.source_id, signal.external_id):
            return IngestResult(
                source_id=signal.source_id,
                external_id=signal.external_id,
                action="duplicate",
            )

        redacted_title = self.log_store.redact_text(signal.title)[:200]
        redacted_summary = self.log_store.redact_text(signal.summary)[:8_000]
        redacted_url = (
            self.log_store.redact_text(signal.url_or_ref)[:500]
            if signal.url_or_ref is not None
            else None
        )
        redacted_tags = [self.log_store.redact_text(t) for t in signal.tags]
        redacted_ext_id = self.log_store.redact_text(signal.external_id)[:200]
        redacted_atts = self._redact_attachments(signal.attachments)

        sanitized = signal.model_copy(
            update={
                "trust": enforced_trust,
                "title": redacted_title,
                "summary": redacted_summary,
                "url_or_ref": redacted_url,
                "tags": redacted_tags,
                "attachments": redacted_atts,
            }
        )
        route = evaluate_signal_route(sanitized, cfg)
        if route == "drop":
            self.state_store.record_seen(signal.source_id, signal.external_id)
            return IngestResult(
                source_id=sanitized.source_id,
                external_id=sanitized.external_id,
                action="drop",
            )

        ev = LogEvent(
            id=new_ulid(now),
            ts=sanitized.ts,
            kind="external_event",
            trust=enforced_trust,
            payload=ExternalEventPayload(
                origin=f"source:{sanitized.source_id}",
                summary=sanitized.summary,
                url_or_ref=sanitized.url_or_ref,
                source_id=sanitized.source_id,
                external_id=redacted_ext_id,
                category=sanitized.category,
                title=sanitized.title,
                tags=list(sanitized.tags),
                metrics=dict(sanitized.metrics),
                attachments=list(sanitized.attachments),
                route_action=route,
            ),
        )
        self.log_store.append(ev, force=True)
        self.state_store.record_seen(signal.source_id, signal.external_id)
        self.index_db.upsert(ev)
        return IngestResult(
            source_id=sanitized.source_id,
            external_id=sanitized.external_id,
            action=route,
            event_id=ev.id,
        )

    async def ingest_raw_text(
        self,
        raw_text: str,
        *,
        source_id: str,
        now: datetime,
        attachments: Sequence[AttachmentRef] = (),
        from_push: bool = True,
    ) -> IngestResult:
        """Ingest raw unstructured text (redacted BEFORE any LLM Normalizer call)."""
        cfg = (
            self._validate_push_source(source_id)
            if from_push
            else self._resolve_source_cfg(source_id)
        )
        safe_raw = self.log_store.redact_text(raw_text)
        if cfg.normalize_unstructured and self.normalizer is not None:
            sig = await self.normalizer.normalize(
                safe_raw,
                source_id=source_id,
                config=cfg,
                now=now,
                attachments=attachments,
            )
        else:
            clean = safe_raw.strip()
            first_line = (
                clean.splitlines()[0].strip()[:200] if clean else f"Signal from {source_id}"
            )
            sig = Signal(
                source_id=source_id,
                external_id=derive_signal_external_id(source_id, now, first_line, clean),
                ts=now,
                trust=cfg.trust,
                category="custom",
                title=first_line,
                summary=clean[:8_000] or first_line,
                attachments=list(attachments),
            )
        return self.ingest_signal(sig, now=now, from_push=from_push)

    def ingest_json_payload(
        self,
        raw_json_text: str,
        *,
        default_source_id: str,
        now: datetime,
        extra_attachments: Sequence[AttachmentRef] = (),
        enforce_source_id: bool = False,
    ) -> list[IngestResult]:
        """Atomically pre-validate all JSON object/array items before ingesting any (0 LLM)."""
        parsed: object = json.loads(raw_json_text)
        items: list[dict[str, Any]] = []
        if isinstance(parsed, dict):
            items.append(cast(dict[str, Any], parsed))
        elif isinstance(parsed, list):
            for elem in cast(list[object], parsed):
                if isinstance(elem, dict):
                    items.append(cast(dict[str, Any], elem))
                else:
                    raise ValueError("Signal JSON array elements must be JSON objects.")
        else:
            raise ValueError("Signal JSON must be an object or array of objects.")

        # Pass 1: Pre-validate ALL items before writing any to WAL
        prepared: list[Signal] = []
        extra_list = list(extra_attachments)
        for item in items:
            sid = (
                default_source_id.strip().lower()
                if enforce_source_id
                else str(item.get("source_id") or default_source_id).strip().lower()
            )
            cfg = self._validate_push_source(sid)
            sig = coerce_signal_item(
                item,
                source_id=sid,
                config=cfg,
                now=now,
                extra_attachments=extra_list,
            )
            prepared.append(sig)

        # Pass 2: Ingest all validated signals
        return [self.ingest_signal(sig, now=now, from_push=True) for sig in prepared]

    async def consume_inbox(self, *, now: datetime) -> tuple[int, int, list[IngestResult]]:
        """Consume dropped `.json`/`.txt`/`.md` files in `~/.praxis/inbox/` under file lock."""
        if not self.inbox_dir.is_dir():
            return 0, 0, []

        processed_dir = self.inbox_dir / ".processed"
        failed_dir = self.inbox_dir / ".failed"
        processed = 0
        failed = 0
        results: list[IngestResult] = []

        with file_lock(self.inbox_dir / ".inbox.lock"):
            files = sorted(
                [
                    p
                    for p in self.inbox_dir.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and p.suffix.lower() in (".json", ".txt", ".md")
                ],
                key=lambda p: p.stat().st_mtime,
            )
            for path in files:
                if not path.is_file():
                    continue
                try:
                    raw_text = path.read_text(encoding="utf-8-sig")
                    if path.suffix.lower() == ".json":
                        results.extend(
                            self.ingest_json_payload(
                                raw_text,
                                default_source_id="inbox",
                                now=now,
                            )
                        )
                    else:
                        sid = path.stem.split("__", 1)[0].lower() if "__" in path.stem else "inbox"
                        results.append(
                            await self.ingest_raw_text(
                                raw_text,
                                source_id=sid,
                                now=now,
                                from_push=True,
                            )
                        )

                    dest = _unique_archive_dest(processed_dir, path.name, now)
                    shutil.move(str(path), str(dest))
                    processed += 1
                except (ConfigError, LLMProjectionError):
                    # Transient offline / missing API key: keep valid file in inbox for next sync
                    failed += 1
                except Exception as exc:
                    if path.exists():
                        dest = _unique_archive_dest(failed_dir, path.name, now)
                        shutil.move(str(path), str(dest))
                        err_file = failed_dir / f"{dest.name}.error.txt"
                        err_file.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
                    failed += 1

        return processed, failed, results

    async def sync_source(self, source_id: str, *, now: datetime) -> SourceSyncSummary:
        """Pull a single configured source with full error isolation (preserves old cursor)."""
        norm = source_id.strip().lower()
        cfg = self.sources_config.sources.get(norm)
        if cfg is None:
            return SourceSyncSummary(
                source_id=norm,
                adapter="unknown",
                error=f"Source {norm!r} not configured in sources.toml",
            )
        if not cfg.enabled or cfg.adapter == "push_only":
            return SourceSyncSummary(source_id=norm, adapter=cfg.adapter)

        adapter = self._adapters.get(cfg.adapter)
        if adapter is None:
            err = f"No SourceAdapter registered for adapter={cfg.adapter!r}"
            self.state_store.record_sync_error(norm, error=err, now=now)
            return SourceSyncSummary(source_id=norm, adapter=cfg.adapter, error=err)

        prev_state = self.state_store.get_source_state(norm)
        try:
            pull_res = await adapter.pull(norm, cfg, prev_state.cursor, now=now)
            evaluated = 0
            logged_only = 0
            dropped = 0
            duplicates = 0
            for sig in pull_res.signals:
                # Enforce source_id binding so a buggy/malicious adapter cannot spoof another source
                bound_sig = (
                    sig if sig.source_id == norm else sig.model_copy(update={"source_id": norm})
                )
                res = self.ingest_signal(bound_sig, now=now, from_push=False)
                if res.action == "evaluate":
                    evaluated += 1
                elif res.action == "log_only":
                    logged_only += 1
                elif res.action == "drop":
                    dropped += 1
                else:
                    duplicates += 1

            self.state_store.record_sync_success(
                norm,
                next_cursor=sanitize_cursor(pull_res.next_cursor),
                now=now,
            )
            return SourceSyncSummary(
                source_id=norm,
                adapter=cfg.adapter,
                fetched=len(pull_res.signals),
                evaluated=evaluated,
                logged_only=logged_only,
                dropped=dropped,
                duplicates=duplicates,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            self.state_store.record_sync_error(norm, error=err_msg, now=now)
            return SourceSyncSummary(source_id=norm, adapter=cfg.adapter, error=err_msg)

    async def sync_all(
        self,
        *,
        now: datetime,
        source_id: str | None = None,
    ) -> SyncReport:
        """Consume Push inbox (when syncing all/inbox) and pull configured Sources cleanly."""
        inbox_ok = 0
        inbox_err = 0
        inbox_results: list[IngestResult] = []
        summaries: list[SourceSyncSummary] = []

        if source_id is None:
            inbox_ok, inbox_err, inbox_results = await self.consume_inbox(now=now)
            for sid in sorted(self.sources_config.sources.keys()):
                cfg = self.sources_config.sources[sid]
                if cfg.enabled and cfg.adapter != "push_only":
                    summaries.append(await self.sync_source(sid, now=now))
        elif source_id.strip().lower() == "inbox":
            inbox_ok, inbox_err, inbox_results = await self.consume_inbox(now=now)
        else:
            summaries.append(await self.sync_source(source_id, now=now))

        tot_eval = sum(1 for r in inbox_results if r.action == "evaluate") + sum(
            s.evaluated for s in summaries
        )
        tot_log = sum(1 for r in inbox_results if r.action == "log_only") + sum(
            s.logged_only for s in summaries
        )
        tot_drop = sum(1 for r in inbox_results if r.action == "drop") + sum(
            s.dropped for s in summaries
        )
        tot_dup = sum(1 for r in inbox_results if r.action == "duplicate") + sum(
            s.duplicates for s in summaries
        )
        return SyncReport(
            inbox_processed=inbox_ok,
            inbox_failed=inbox_err,
            source_summaries=summaries,
            total_evaluated=tot_eval,
            total_logged_only=tot_log,
            total_dropped=tot_drop,
            total_duplicates=tot_dup,
        )

    async def sync_fast_local(self, *, now: datetime) -> SyncReport:
        """Fast cold-start sync: consume ~/.praxis/inbox/ + enabled local_git sources only."""
        inbox_ok, inbox_err, inbox_results = await self.consume_inbox(now=now)
        summaries: list[SourceSyncSummary] = []
        for sid in sorted(self.sources_config.sources.keys()):
            cfg = self.sources_config.sources[sid]
            if cfg.enabled and cfg.adapter == "local_git":
                summaries.append(await self.sync_source(sid, now=now))
        return SyncReport(
            inbox_processed=inbox_ok,
            inbox_failed=inbox_err,
            source_summaries=summaries,
            total_evaluated=sum(1 for r in inbox_results if r.action == "evaluate")
            + sum(s.evaluated for s in summaries),
            total_logged_only=sum(1 for r in inbox_results if r.action == "log_only")
            + sum(s.logged_only for s in summaries),
            total_dropped=sum(1 for r in inbox_results if r.action == "drop")
            + sum(s.dropped for s in summaries),
            total_duplicates=sum(1 for r in inbox_results if r.action == "duplicate")
            + sum(s.duplicates for s in summaries),
        )


def render_default_sources_toml() -> str:
    """Render an annotated ~/.praxis/sources.toml starter template (all examples commented)."""
    return """# Praxis Pluggable Input Sources (~/.praxis/sources.toml)
# Every external/local source is normalized into a unified Signal before reaching Praxis.
# Uncomment and customize the adapters you need, then run `praxis sync` or `/sync`.
# You can also push JSON or raw text directly via `praxis ingest` or `~/.praxis/inbox/`.

# --- 1. Local Git Repository (0-LLM, state-transition dedup) ---
# [sources.my_repo]
# adapter = "local_git"
# enabled = true
# trust = "derived"
# repo = "D:/Projects/my-repo"
# default_action = "evaluate"

# --- 2. Push-Only Health / Watch Signals (0-LLM metric threshold pre-filter) ---
# [sources.watch_health]
# adapter = "push_only"
# enabled = true
# trust = "derived"
# default_action = "log_only"
# [[sources.watch_health.metric_rules]]
# metric = "sleep_hours"
# op = "lt"
# value = 5.5
# action = "evaluate"

# --- 3. Local Command Collector (shell=False, sanitized env, JSON/JSONL stdout) ---
# [sources.github_notifs]
# adapter = "command"
# enabled = true
# trust = "external_untrusted"
# command = ["gh", "api", "notifications"]
# env_keys = ["GH_TOKEN"]
# default_action = "evaluate"
# exclude_patterns = ["dependabot", "marketing"]

# --- 4. Worker Collector (reuses WorkerRunner for browser/MCP/AI scraping) ---
# [sources.daily_digest]
# adapter = "worker"
# enabled = true
# trust = "external_untrusted"
# backend = "inhouse_subagent"
# role_profile = "roles/web-researcher.md"
# sandbox_profile = "web_readonly"
# spec = "Check release notes for Python 3.13 and return JSON signals."
# default_action = "log_only"
"""
