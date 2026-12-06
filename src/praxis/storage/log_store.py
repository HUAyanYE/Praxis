"""Append-only monthly JSONL event log store (PersonalLog WAL)."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from ulid import ULID

from praxis.errors import CorruptedLogLineError, SensitiveDataBlockedError
from praxis.schemas.log import LogEvent, extract_searchable_text
from praxis.storage.atomic import atomic_write_text

SHARD_RE = re.compile(r"^\d{4}-\d{2}\.jsonl$")


def new_ulid(ts: datetime | None = None) -> str:
    """Generate a 26-character monotonic-timestamp ULID string."""
    if ts is None:
        return str(ULID())
    return str(ULID.from_datetime(ts))


class LogStore:
    """Append-only sharded JSONL event store (PersonalLog/events/YYYY-MM.jsonl)."""

    def __init__(
        self,
        log_dir: Path,
        tz: ZoneInfo,
        deny_patterns: list[str] | None = None,
    ) -> None:
        self.log_dir = log_dir
        self.events_dir = log_dir / "events"
        self.transcripts_dir = log_dir / "transcripts"
        self.journals_dir = log_dir / "journals"
        self.tz = tz
        self._deny_regexes: list[tuple[str, re.Pattern[str]]] = [
            (pat, re.compile(pat)) for pat in (deny_patterns or [])
        ]

    def ensure_dirs(self) -> None:
        self.events_dir.mkdir(parents=True, exist_ok=True)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        self.journals_dir.mkdir(parents=True, exist_ok=True)

    def _shard_path(self, ts: datetime) -> Path:
        month_key = ts.astimezone(self.tz).strftime("%Y-%m")
        return self.events_dir / f"{month_key}.jsonl"

    def _check_guard(self, event: LogEvent) -> None:
        if not self._deny_regexes:
            return
        text = extract_searchable_text(event)
        for raw_pat, compiled in self._deny_regexes:
            if compiled.search(text):
                raise SensitiveDataBlockedError(raw_pat)

    def append(self, event: LogEvent, *, force: bool = False) -> Path:
        """Validate guard patterns and append a single JSONL line."""
        if not force:
            self._check_guard(event)
        shard = self._shard_path(event.ts)
        shard.parent.mkdir(parents=True, exist_ok=True)
        line = event.model_dump_json() + "\n"
        with shard.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
            fh.flush()
        return shard

    def write_transcript(self, filename: str, markdown_content: str) -> str:
        """Persist raw verbatim conversation transcript and return relative POSIX path."""
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        target = self.transcripts_dir / filename
        atomic_write_text(target, markdown_content)
        return f"transcripts/{filename}"

    def _list_shards(self) -> list[Path]:
        if not self.events_dir.exists():
            return []
        shards = [
            p for p in self.events_dir.iterdir() if p.is_file() and SHARD_RE.match(p.name)
        ]
        shards.sort(key=lambda p: p.name)
        return shards

    def _iter_shard(self, shard: Path) -> Iterator[LogEvent]:
        with shard.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    yield LogEvent.model_validate_json(stripped)
                except (ValidationError, ValueError) as exc:
                    excerpt = stripped[:120]
                    raise CorruptedLogLineError(shard, line_no, excerpt, str(exc)) from exc

    def iter_all(self) -> Iterator[LogEvent]:
        for shard in self._list_shards():
            yield from self._iter_shard(shard)

    def _min_month_for_ulid(self, cursor: str) -> str:
        cursor_dt = ULID.from_str(cursor).datetime.astimezone(self.tz)
        buffered = cursor_dt - timedelta(days=35)
        return buffered.strftime("%Y-%m")

    def read_after(
        self,
        cursor: str | None,
        *,
        limit: int = 100,
        max_chars: int = 150_000,
        skip_system_audit: bool = False,
    ) -> list[LogEvent]:
        """Read events strictly after `cursor`, enforcing limit and char budget (>=1 item)."""
        shards = self._list_shards()
        if cursor is not None:
            min_month = self._min_month_for_ulid(cursor)
            shards = [s for s in shards if s.stem >= min_month]

        results: list[LogEvent] = []
        total_chars = 0
        for shard in shards:
            for event in self._iter_shard(shard):
                if cursor is not None and event.id <= cursor:
                    continue
                if skip_system_audit and event.kind == "system_audit":
                    continue
                ev_chars = len(extract_searchable_text(event)) + 120
                if results and (len(results) >= limit or total_chars + ev_chars > max_chars):
                    return results
                results.append(event)
                total_chars += ev_chars
                if len(results) >= limit:
                    return results
        return results

    def read_range(
        self,
        since: datetime,
        until: datetime | None = None,
        *,
        skip_system_audit: bool = False,
    ) -> list[LogEvent]:
        """Read all events with since <= ts <= until (ordered by shard/file order)."""
        since_local = since.astimezone(self.tz)
        min_month = (since_local - timedelta(days=35)).strftime("%Y-%m")
        shards = [s for s in self._list_shards() if s.stem >= min_month]

        results: list[LogEvent] = []
        for shard in shards:
            for event in self._iter_shard(shard):
                if skip_system_audit and event.kind == "system_audit":
                    continue
                if event.ts < since:
                    continue
                if until is not None and event.ts > until:
                    continue
                results.append(event)
        return results

    def latest_id(self) -> str | None:
        """Return the last event ID across all shards, or None if log is empty."""
        shards = self._list_shards()
        for shard in reversed(shards):
            last_event: LogEvent | None = None
            for ev in self._iter_shard(shard):
                last_event = ev
            if last_event is not None:
                return last_event.id
        return None

    def count_after(self, cursor: str | None, *, skip_system_audit: bool = True) -> int:
        shards = self._list_shards()
        if cursor is not None:
            min_month = self._min_month_for_ulid(cursor)
            shards = [s for s in shards if s.stem >= min_month]
        count = 0
        for shard in shards:
            for ev in self._iter_shard(shard):
                if cursor is not None and ev.id <= cursor:
                    continue
                if skip_system_audit and ev.kind == "system_audit":
                    continue
                count += 1
        return count
