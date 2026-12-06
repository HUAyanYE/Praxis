"""Derived SQLite + FTS5 (trigram) search index over PersonalLog JSONL shards."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from praxis.schemas.log import LogEvent, TrustLevel, extract_searchable_text
from praxis.storage.log_store import LogStore

TRUST_WEIGHTS: dict[str, float] = {
    "owner": 1.0,
    "derived": 0.8,
    "external_untrusted": 0.5,
}

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS events_meta (
    id TEXT PRIMARY KEY,
    ts_epoch REAL NOT NULL,
    kind TEXT NOT NULL,
    trust TEXT NOT NULL,
    searchable_text TEXT NOT NULL,
    raw_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_ts ON events_meta(ts_epoch DESC);
CREATE INDEX IF NOT EXISTS idx_events_trust ON events_meta(trust);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    id UNINDEXED,
    searchable_text,
    tokenize = 'trigram'
);
"""


class SearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event: LogEvent
    score: float


def _fts_quote(query: str) -> str:
    escaped = query.replace('"', '""')
    return f'"{escaped}"'


class IndexDB:
    """Disposable derived FTS5 index stored at PersonalLog/.cache/index.sqlite."""

    def __init__(self, log_dir: Path, half_life_days: float = 30.0) -> None:
        self.db_path = log_dir / ".cache" / "index.sqlite"
        self.half_life_days = half_life_days

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(SCHEMA_SQL)

    def upsert(self, event: LogEvent) -> None:
        """Incrementally insert or replace a single event in the derived index."""
        searchable = extract_searchable_text(event)
        raw_json = event.model_dump_json()
        ts_epoch = event.ts.timestamp()
        with self._connect() as conn:
            self._init_schema(conn)
            conn.execute("DELETE FROM events_fts WHERE id = ?", (event.id,))
            conn.execute(
                """
                INSERT OR REPLACE INTO events_meta
                    (id, ts_epoch, kind, trust, searchable_text, raw_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (event.id, ts_epoch, event.kind, event.trust, searchable, raw_json),
            )
            conn.execute(
                "INSERT INTO events_fts (id, searchable_text) VALUES (?, ?)",
                (event.id, searchable),
            )

    def rebuild(self, log_store: LogStore) -> int:
        """Drop and fully rebuild the derived SQLite index from JSONL shards."""
        if self.db_path.exists():
            self.db_path.unlink()
        # Clean leftover WAL/SHM files if present
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(self.db_path) + suffix)
            sidecar.unlink(missing_ok=True)

        count = 0
        with self._connect() as conn:
            self._init_schema(conn)
            meta_rows: list[tuple[str, float, str, str, str, str]] = []
            fts_rows: list[tuple[str, str]] = []
            for event in log_store.iter_all():
                searchable = extract_searchable_text(event)
                meta_rows.append(
                    (
                        event.id,
                        event.ts.timestamp(),
                        event.kind,
                        event.trust,
                        searchable,
                        event.model_dump_json(),
                    )
                )
                fts_rows.append((event.id, searchable))
                count += 1
            if meta_rows:
                conn.executemany(
                    """
                    INSERT INTO events_meta
                        (id, ts_epoch, kind, trust, searchable_text, raw_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    meta_rows,
                )
                conn.executemany(
                    "INSERT INTO events_fts (id, searchable_text) VALUES (?, ?)",
                    fts_rows,
                )
        return count

    def ensure_ready(self, log_store: LogStore) -> None:
        """Auto-rebuild if the disposable index is missing."""
        if not self.db_path.exists():
            self.rebuild(log_store)

    def search(
        self,
        query: str,
        *,
        log_store: LogStore,
        now: datetime,
        days: int | None = None,
        trust: TrustLevel | None = None,
        limit: int = 10,
    ) -> list[SearchHit]:
        """Full-text search with trigram FTS5 (LIKE fallback for 1-2 char queries) + time decay."""
        cleaned = query.strip()
        if not cleaned:
            return []
        self.ensure_ready(log_store)

        min_epoch: float | None = None
        if days is not None:
            min_epoch = (now - timedelta(days=days)).timestamp()

        candidates: list[tuple[str, float, str, float]] = []  # (raw_json, ts_epoch, trust, raw_rel)
        with self._connect() as conn:
            self._init_schema(conn)
            if len(cleaned) >= 3:
                sql = """
                    SELECT m.raw_json, m.ts_epoch, m.trust, bm25(events_fts) AS bm25_score
                    FROM events_fts
                    JOIN events_meta m ON m.id = events_fts.id
                    WHERE events_fts MATCH ?
                """
                params: list[object] = [_fts_quote(cleaned)]
                if min_epoch is not None:
                    sql += " AND m.ts_epoch >= ?"
                    params.append(min_epoch)
                if trust is not None:
                    sql += " AND m.trust = ?"
                    params.append(trust)
                sql += " LIMIT ?"
                params.append(max(limit * 10, 100))

                rows = conn.execute(sql, params).fetchall()
                for row in rows:
                    # SQLite bm25() is negative (more negative = stronger match)
                    bm25_abs = abs(float(row["bm25_score"]))
                    norm_bm25 = bm25_abs / (1.0 + bm25_abs) if bm25_abs > 0 else 0.5
                    candidates.append(
                        (str(row["raw_json"]), float(row["ts_epoch"]), str(row["trust"]), norm_bm25)
                    )
            else:
                sql = """
                    SELECT raw_json, ts_epoch, trust
                    FROM events_meta
                    WHERE searchable_text LIKE ?
                """
                params = [f"%{cleaned}%"]
                if min_epoch is not None:
                    sql += " AND ts_epoch >= ?"
                    params.append(min_epoch)
                if trust is not None:
                    sql += " AND trust = ?"
                    params.append(trust)
                sql += " ORDER BY ts_epoch DESC LIMIT ?"
                params.append(max(limit * 10, 100))

                rows = conn.execute(sql, params).fetchall()
                for row in rows:
                    candidates.append(
                        (str(row["raw_json"]), float(row["ts_epoch"]), str(row["trust"]), 0.5)
                    )

        now_epoch = now.timestamp()
        decay_lambda = math.log(2.0) / self.half_life_days
        scored: list[SearchHit] = []
        for raw_json, ts_epoch, ev_trust, norm_rel in candidates:
            delta_days = max(0.0, (now_epoch - ts_epoch) / 86400.0)
            decay = math.exp(-decay_lambda * delta_days)
            t_weight: float = TRUST_WEIGHTS.get(ev_trust, 0.5)
            final_score: float = norm_rel * decay * t_weight
            event = LogEvent.model_validate_json(raw_json)
            scored.append(SearchHit(event=event, score=round(final_score, 6)))

        scored.sort(key=lambda h: (h.score, h.event.id), reverse=True)
        return scored[:limit]
