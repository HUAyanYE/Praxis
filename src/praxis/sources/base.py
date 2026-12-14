"""SourceAdapter ABC, sources.toml loader, and atomic SourceStateStore (M6a)."""

from __future__ import annotations

import hashlib
import json
import tomllib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from praxis.errors import ConfigError
from praxis.schemas.signal import (
    Signal,
    SourceConfig,
    SourceCursorState,
    SourcesRegistryConfig,
    SourcesState,
)
from praxis.storage.atomic import atomic_write_text, file_lock

MAX_DEDUP_KEYS_PER_SOURCE = 2_000


@dataclass(frozen=True)
class SourcePullResult:
    """Result returned by a Pull SourceAdapter."""

    signals: list[Signal] = field(default_factory=list[Signal])
    next_cursor: str | None = None


class SourceAdapter(ABC):
    """Pluggable read-only Source acquisition contract (sync/async compatible)."""

    @property
    @abstractmethod
    def adapter_name(self) -> str:
        """Stable identifier matching SourceConfig.adapter."""

    @abstractmethod
    async def pull(
        self,
        source_id: str,
        config: SourceConfig,
        cursor: str | None,
        *,
        now: datetime,
    ) -> SourcePullResult:
        """Fetch incremental Signals since `cursor` without mutating external systems."""


def load_sources_config(path: Path) -> SourcesRegistryConfig:
    """Load `~/.praxis/sources.toml` (missing file returns empty registry cleanly)."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        return SourcesRegistryConfig()
    try:
        raw = resolved.read_bytes().decode("utf-8-sig")
        data = tomllib.loads(raw)
        return SourcesRegistryConfig.model_validate(data)
    except Exception as exc:
        raise ConfigError(f"Failed to load sources config from {resolved}: {exc}") from exc


def dedup_fingerprint(source_id: str, external_id: str) -> str:
    """Compact deterministic hash key for bounded per-source deduplication."""
    raw = f"{source_id.strip().lower()}|{external_id.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class SourceStateStore:
    """Atomic, file-locked cursor and bounded LRU deduplication store per source."""

    def __init__(
        self,
        state_path: Path,
        *,
        max_dedup_keys: int = MAX_DEDUP_KEYS_PER_SOURCE,
    ) -> None:
        self.state_path = state_path.expanduser().resolve()
        self.max_dedup_keys = max(16, max_dedup_keys)

    def _load_unlocked(self) -> SourcesState:
        if not self.state_path.is_file():
            return SourcesState()
        raw = self.state_path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return SourcesState()
        return SourcesState.model_validate_json(raw)

    def _save_unlocked(self, state: SourcesState) -> None:
        serialized = json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2)
        atomic_write_text(self.state_path, serialized + "\n")

    def load_all(self) -> SourcesState:
        with file_lock(self.state_path):
            return self._load_unlocked()

    def get_source_state(self, source_id: str) -> SourceCursorState:
        st = self.load_all()
        return st.sources.get(source_id.strip().lower(), SourceCursorState())

    def is_duplicate(self, source_id: str, external_id: str) -> bool:
        fp = dedup_fingerprint(source_id, external_id)
        cur = self.get_source_state(source_id)
        return fp in cur.recent_dedup_keys

    def record_seen(self, source_id: str, external_id: str) -> bool:
        """Atomically check & mark `(source_id, external_id)` seen; returns True if newly added."""
        norm = source_id.strip().lower()
        fp = dedup_fingerprint(norm, external_id)
        with file_lock(self.state_path):
            state = self._load_unlocked()
            cur = state.sources.get(norm, SourceCursorState())
            if fp in cur.recent_dedup_keys:
                return False
            updated_keys = [*cur.recent_dedup_keys, fp][-self.max_dedup_keys :]
            updated_sources = dict(state.sources)
            updated_sources[norm] = cur.model_copy(update={"recent_dedup_keys": updated_keys})
            self._save_unlocked(SourcesState(sources=updated_sources))
            return True

    def record_sync_success(
        self,
        source_id: str,
        *,
        next_cursor: str | None,
        now: datetime,
    ) -> None:
        norm = source_id.strip().lower()
        with file_lock(self.state_path):
            state = self._load_unlocked()
            cur = state.sources.get(norm, SourceCursorState())
            updated_sources = dict(state.sources)
            updated_sources[norm] = cur.model_copy(
                update={
                    "cursor": next_cursor if next_cursor is not None else cur.cursor,
                    "last_sync_at": now,
                    "last_error": None,
                }
            )
            self._save_unlocked(SourcesState(sources=updated_sources))

    def record_sync_error(self, source_id: str, *, error: str, now: datetime) -> None:
        """Preserve previous cursor cleanly while recording the latest probe failure."""
        norm = source_id.strip().lower()
        with file_lock(self.state_path):
            state = self._load_unlocked()
            cur = state.sources.get(norm, SourceCursorState())
            updated_sources = dict(state.sources)
            updated_sources[norm] = cur.model_copy(
                update={
                    "last_sync_at": now,
                    "last_error": error[:600],
                }
            )
            self._save_unlocked(SourcesState(sources=updated_sources))
