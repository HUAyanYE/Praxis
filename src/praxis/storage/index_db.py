"""Derived SQLite + FTS5 (trigram) search index over PersonalLog JSONL shards."""

from __future__ import annotations

import contextlib
import math
import os
import sqlite3
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from praxis.schemas.log import LogEvent, TrustLevel, extract_searchable_text
from praxis.storage.atomic import file_lock
from praxis.storage.log_store import LogStore

TRUST_WEIGHTS: dict[str, float] = {
    "owner": 1.0,
    "derived": 0.8,
    "external_untrusted": 0.5,
}

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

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


def _fts_quote_token(token: str) -> str:
    escaped = token.replace('"', '""')
    return f'"{escaped}"'


def _escape_like(token: str) -> str:
    return token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class IndexDB:
    """Disposable derived FTS5 index stored at PersonalLog/.cache/index.sqlite."""

    def __init__(self, log_dir: Path, half_life_days: float = 30.0) -> None:
        self.db_path = log_dir / ".cache" / "index.sqlite"
        self.half_life_days = half_life_days

    @contextmanager
    def _connect(
        self,
        db_path: Path | None = None,
        *,
        readonly: bool = False,
    ) -> Generator[sqlite3.Connection]:
        target = db_path if db_path is not None else self.db_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if readonly:
            uri = f"{target.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        else:
            conn = sqlite3.connect(str(target), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000;")
        try:
            if readonly:
                yield conn
            else:
                with conn:
                    yield conn
        finally:
            conn.close()

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(SCHEMA_SQL)

    def _set_meta(self, conn: sqlite3.Connection, key: str, value: str) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO index_meta (key, value) VALUES (?, ?)",
            (key, value),
        )

    def _get_meta(self, conn: sqlite3.Connection, key: str) -> str | None:
        row = conn.execute("SELECT value FROM index_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else None

    def upsert(self, event: LogEvent) -> None:
        """Incrementally insert or replace a single event without poisoning fresh-clone rebuild."""
        searchable = extract_searchable_text(event)
        raw_json = event.model_dump_json()
        ts_epoch = event.ts.timestamp()
        with file_lock(self.db_path):
            existed = self.db_path.exists()
            try:
                with self._connect() as conn:
                    if not existed:
                        self._init_schema(conn)
                        # Mark as NOT full-rebuilt so search() reconciles any pre-existing shards
                        self._set_meta(conn, "full_built", "0")
                    else:
                        # Ensure index_meta exists for legacy DBs created before hardening
                        conn.execute(
                            "CREATE TABLE IF NOT EXISTS index_meta "
                            "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                        )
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
                    prev_latest = self._get_meta(conn, "latest_id") or ""
                    if event.id > prev_latest:
                        self._set_meta(conn, "latest_id", event.id)
            except sqlite3.DatabaseError:
                # Corrupted disposable cache; next ensure_ready() will rebuild cleanly
                return

    def rebuild(self, log_store: LogStore) -> int:
        """Atomically rebuild the derived SQLite index into a temp file and swap into place."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.db_path):
            fd, tmp_name = tempfile.mkstemp(
                prefix=".index.",
                suffix=".sqlite.tmp",
                dir=str(self.db_path.parent),
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                meta_rows: dict[str, tuple[str, float, str, str, str, str]] = {}
                max_id = ""
                for event in log_store.iter_all():
                    searchable = extract_searchable_text(event)
                    meta_rows[event.id] = (
                        event.id,
                        event.ts.timestamp(),
                        event.kind,
                        event.trust,
                        searchable,
                        event.model_dump_json(),
                    )
                    if event.id > max_id:
                        max_id = event.id

                with self._connect(tmp_path) as conn:
                    self._init_schema(conn)
                    if meta_rows:
                        rows = list(meta_rows.values())
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO events_meta
                                (id, ts_epoch, kind, trust, searchable_text, raw_json)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            rows,
                        )
                        conn.executemany(
                            "INSERT INTO events_fts (id, searchable_text) VALUES (?, ?)",
                            [(r[0], r[4]) for r in rows],
                        )
                    self._set_meta(conn, "full_built", "1")
                    self._set_meta(conn, "latest_id", max_id)
                    conn.commit()
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    conn.execute("PRAGMA journal_mode = DELETE;")

                for suffix in ("-wal", "-shm"):
                    with contextlib.suppress(OSError):
                        Path(str(tmp_path) + suffix).unlink(missing_ok=True)

                delay = 0.02
                for attempt in range(6):
                    try:
                        os.replace(tmp_path, self.db_path)
                        break
                    except PermissionError:
                        if attempt + 1 >= 6:
                            raise
                        time.sleep(delay)
                        delay = min(delay * 2.0, 0.25)

                for suffix in ("-wal", "-shm"):
                    with contextlib.suppress(OSError):
                        Path(str(self.db_path) + suffix).unlink(missing_ok=True)

                return len(meta_rows)
            except BaseException:
                for suffix in ("", "-wal", "-shm"):
                    with contextlib.suppress(OSError):
                        Path(str(tmp_path) + suffix).unlink(missing_ok=True)
                raise

    def ensure_ready(self, log_store: LogStore) -> None:
        """Auto-rebuild if the disposable index is missing, corrupted, or behind WAL."""
        if not self.db_path.exists():
            self.rebuild(log_store)
            return
        try:
            with self._connect(readonly=True) as conn:
                full_built = self._get_meta(conn, "full_built")
                indexed_latest = self._get_meta(conn, "latest_id") or ""
        except sqlite3.DatabaseError:
            self.rebuild(log_store)
            return

        wal_latest = log_store.latest_id() or ""
        if full_built != "1" or indexed_latest != wal_latest:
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
        """Full-text search with multi-term trigram FTS5 + escaped LIKE fallback + time decay."""
        cleaned = query.replace("\x00", "").strip()
        if not cleaned or limit <= 0:
            return []
        self.ensure_ready(log_store)

        min_epoch: float | None = None
        if days is not None:
            min_epoch = (now - timedelta(days=days)).timestamp()

        tokens = [tok for tok in cleaned.split() if tok]
        if not tokens:
            return []

        fts_tokens = [tok for tok in tokens if len(tok) >= 3]
        short_tokens = [tok for tok in tokens if len(tok) < 3]
        fetch_cap = max(limit * 10, 100)

        def _run_query() -> list[tuple[str, float, str, float]]:
            out: list[tuple[str, float, str, float]] = []
            with self._connect(readonly=True) as conn:
                if fts_tokens and not short_tokens:
                    fts_expr = " AND ".join(_fts_quote_token(t) for t in fts_tokens)
                    sql = """
                        SELECT m.raw_json, m.ts_epoch, m.trust, bm25(events_fts) AS bm25_score
                        FROM events_fts
                        JOIN events_meta m ON m.id = events_fts.id
                        WHERE events_fts MATCH ?
                    """
                    params: list[object] = [fts_expr]
                    if min_epoch is not None:
                        sql += " AND m.ts_epoch >= ?"
                        params.append(min_epoch)
                    if trust is not None:
                        sql += " AND m.trust = ?"
                        params.append(trust)
                    sql += " ORDER BY m.ts_epoch DESC LIMIT ?"
                    params.append(fetch_cap)

                    for row in conn.execute(sql, params).fetchall():
                        bm25_abs = abs(float(row["bm25_score"]))
                        norm_bm25 = bm25_abs / (1.0 + bm25_abs) if bm25_abs > 0 else 0.5
                        out.append(
                            (
                                str(row["raw_json"]),
                                float(row["ts_epoch"]),
                                str(row["trust"]),
                                norm_bm25,
                            )
                        )
                else:
                    clauses = ["searchable_text LIKE ? ESCAPE '\\'" for _ in tokens]
                    sql = f"""
                        SELECT raw_json, ts_epoch, trust
                        FROM events_meta
                        WHERE {' AND '.join(clauses)}
                    """
                    params = [f"%{_escape_like(t)}%" for t in tokens]
                    if min_epoch is not None:
                        sql += " AND ts_epoch >= ?"
                        params.append(min_epoch)
                    if trust is not None:
                        sql += " AND trust = ?"
                        params.append(trust)
                    sql += " ORDER BY ts_epoch DESC LIMIT ?"
                    params.append(fetch_cap)

                    for row in conn.execute(sql, params).fetchall():
                        out.append(
                            (
                                str(row["raw_json"]),
                                float(row["ts_epoch"]),
                                str(row["trust"]),
                                0.5,
                            )
                        )
            return out

        try:
            candidates = _run_query()
        except sqlite3.DatabaseError:
            self.rebuild(log_store)
            candidates = _run_query()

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
