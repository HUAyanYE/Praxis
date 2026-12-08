"""Append-only monthly JSONL event log store (PersonalLog WAL)."""

from __future__ import annotations

import os
import re
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from ulid import ULID

from praxis.errors import CorruptedLogLineError, SensitiveDataBlockedError
from praxis.schemas.log import LogEvent, extract_searchable_text
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.path_guard import safe_resolve_under

SHARD_RE = re.compile(r"^\d{4}-\d{2}\.jsonl$")

_ULID_LOCK = threading.Lock()
_LAST_ULID_BY_MS: dict[int, int] = {}
_MAX_ULID_80 = (1 << 80) - 1


def new_ulid(ts: datetime | None = None) -> str:
    """Generate a 26-character ULID that is strictly monotonic within each millisecond."""
    candidate = ULID() if ts is None else ULID.from_datetime(ts)
    ms = int(candidate.timestamp * 1000)
    cand_int = int(candidate)
    with _ULID_LOCK:
        prev = _LAST_ULID_BY_MS.get(ms)
        if prev is not None and cand_int <= prev:
            low80 = prev & _MAX_ULID_80
            if low80 < _MAX_ULID_80:
                cand_int = prev + 1
                candidate = ULID.from_int(cand_int)
        if len(_LAST_ULID_BY_MS) > 1024:
            _LAST_ULID_BY_MS.clear()
        _LAST_ULID_BY_MS[ms] = int(candidate)
    return str(candidate)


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

    def check_text_guard(self, text: str) -> None:
        """Raise SensitiveDataBlockedError if text matches any configured deny pattern."""
        for raw_pat, compiled in self._deny_regexes:
            if compiled.search(text):
                raise SensitiveDataBlockedError(raw_pat)

    def redact_text(self, text: str) -> str:
        """Replace matches of configured deny patterns with `[REDACTED]`."""
        redacted = text
        for _, compiled in self._deny_regexes:
            redacted = compiled.sub("[REDACTED]", redacted)
        return redacted

    def _check_guard(self, event: LogEvent) -> None:
        if not self._deny_regexes:
            return
        # Scan both extracted text and full JSON payload so no field can bypass guard
        raw = event.model_dump_json()
        for raw_pat, compiled in self._deny_regexes:
            if compiled.search(raw):
                raise SensitiveDataBlockedError(raw_pat)

    def append(self, event: LogEvent, *, force: bool = False) -> Path:
        """Validate guard patterns and append a single JSONL line under exclusive file lock."""
        if not force:
            self._check_guard(event)
        shard = self._shard_path(event.ts)
        shard.parent.mkdir(parents=True, exist_ok=True)
        line = event.model_dump_json() + "\n"
        with file_lock(shard):
            needs_leading_nl = False
            if shard.exists() and shard.stat().st_size > 0:
                with shard.open("rb") as rfh:
                    rfh.seek(-1, os.SEEK_END)
                    if rfh.read(1) != b"\n":
                        needs_leading_nl = True
            with shard.open("a", encoding="utf-8", newline="\n") as fh:
                if needs_leading_nl:
                    fh.write("\n")
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
        return shard

    def write_transcript(
        self,
        filename: str,
        markdown_content: str,
        *,
        redact_sensitive: bool = True,
    ) -> str:
        """Persist raw conversation transcript inside transcripts_dir with path & secret guards."""
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        target, rel_posix = safe_resolve_under(
            self.transcripts_dir,
            filename,
            require_single_segment=True,
        )
        safe_content = self.redact_text(markdown_content) if redact_sensitive else markdown_content
        atomic_write_text(target, safe_content)
        return f"transcripts/{rel_posix}"

    def _list_shards(self) -> list[Path]:
        if not self.events_dir.exists():
            return []
        shards = [
            p for p in self.events_dir.iterdir() if p.is_file() and SHARD_RE.match(p.name)
        ]
        shards.sort(key=lambda p: p.name)
        return shards

    def _iter_shard(self, shard: Path) -> Iterator[LogEvent]:
        line_no = 0
        try:
            with shard.open("r", encoding="utf-8-sig") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        yield LogEvent.model_validate_json(stripped)
                    except (ValidationError, ValueError) as exc:
                        excerpt = stripped[:120]
                        raise CorruptedLogLineError(shard, line_no, excerpt, str(exc)) from exc
        except UnicodeDecodeError as exc:
            raise CorruptedLogLineError(
                shard,
                max(1, line_no + 1),
                "<invalid UTF-8 bytes>",
                str(exc),
            ) from exc

    def iter_all(self) -> Iterator[LogEvent]:
        for shard in self._list_shards():
            yield from self._iter_shard(shard)

    def _collect_after_sorted(
        self,
        cursor: str | None,
        *,
        skip_system_audit: bool = False,
    ) -> list[LogEvent]:
        matched: list[LogEvent] = []
        for shard in self._list_shards():
            for event in self._iter_shard(shard):
                if cursor is not None and event.id <= cursor:
                    continue
                if skip_system_audit and event.kind == "system_audit":
                    continue
                matched.append(event)
        matched.sort(key=lambda e: e.id)
        return matched

    def read_after(
        self,
        cursor: str | None,
        *,
        limit: int = 100,
        max_chars: int = 150_000,
        skip_system_audit: bool = False,
    ) -> list[LogEvent]:
        """Read events strictly after `cursor` in strict ULID order with limit and char budget."""
        ordered = self._collect_after_sorted(cursor, skip_system_audit=skip_system_audit)
        results: list[LogEvent] = []
        total_chars = 0
        for event in ordered:
            ev_chars = len(extract_searchable_text(event)) + 120
            if results and (len(results) >= limit or total_chars + ev_chars > max_chars):
                return results
            results.append(event)
            total_chars += ev_chars
            if len(results) >= limit:
                return results
        return results

    def read_tail_after(
        self,
        cursor: str | None,
        *,
        limit: int = 5,
        skip_system_audit: bool = False,
    ) -> list[LogEvent]:
        """Return the most recent `limit` unprojected events after `cursor` in ULID order."""
        if limit <= 0:
            return []
        ordered = self._collect_after_sorted(cursor, skip_system_audit=skip_system_audit)
        return ordered[-limit:]

    def read_range(
        self,
        since: datetime,
        until: datetime | None = None,
        *,
        skip_system_audit: bool = False,
    ) -> list[LogEvent]:
        """Read all events with since <= ts <= until (strictly sorted by ts, id)."""
        if since.tzinfo is None or since.utcoffset() is None:
            raise ValueError("read_range `since` must be timezone-aware.")
        if until is not None and (until.tzinfo is None or until.utcoffset() is None):
            raise ValueError("read_range `until` must be timezone-aware.")

        results: list[LogEvent] = []
        for shard in self._list_shards():
            for event in self._iter_shard(shard):
                if skip_system_audit and event.kind == "system_audit":
                    continue
                if event.ts < since:
                    continue
                if until is not None and event.ts > until:
                    continue
                results.append(event)
        results.sort(key=lambda e: (e.ts, e.id))
        return results

    def latest_id(self) -> str | None:
        """Return the lexicographically maximum event ID across all shards, or None."""
        max_id: str | None = None
        for shard in self._list_shards():
            for ev in self._iter_shard(shard):
                if max_id is None or ev.id > max_id:
                    max_id = ev.id
        return max_id

    def count_after(self, cursor: str | None, *, skip_system_audit: bool = True) -> int:
        return len(self._collect_after_sorted(cursor, skip_system_audit=skip_system_audit))
