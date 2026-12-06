"""Tests 4-7: LogStore sharding, UTF-8/LF encoding, guard blocking, corruption, cursor skipping."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from praxis.config import DEFAULT_DENY_PATTERNS
from praxis.errors import CorruptedLogLineError, SensitiveDataBlockedError
from praxis.schemas import HumanNotePayload, LogEvent
from praxis.storage.log_store import LogStore, new_ulid

TZ = ZoneInfo("Asia/Shanghai")


def _make_note(ts: datetime, text: str) -> LogEvent:
    return LogEvent(
        id=new_ulid(ts),
        ts=ts,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text=text),
    )


def test_monthly_sharding_and_utf8_lf_encoding(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "PersonalLog", TZ)
    ev_dec = _make_note(datetime(2026, 12, 7, 5, 0, tzinfo=TZ), "十二月记录")
    ev_jan = _make_note(datetime(2027, 1, 2, 10, 0, tzinfo=TZ), "一月记录")

    p1 = store.append(ev_dec)
    p2 = store.append(ev_jan)

    assert p1.name == "2026-12.jsonl"
    assert p2.name == "2027-01.jsonl"
    raw_bytes = p1.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw_bytes
    assert raw_bytes.endswith(b"\n")


def test_guard_blocks_secrets_and_allows_force(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "PersonalLog", TZ, deny_patterns=DEFAULT_DENY_PATTERNS)
    ts = datetime(2026, 12, 7, 5, 10, tzinfo=TZ)

    secret_ev = _make_note(ts, "my key is tp-abcdefghijklmnopqrstuv123456")
    with pytest.raises(SensitiveDataBlockedError):
        store.append(secret_ev)

    id_card_ev = _make_note(ts, "id=11010119980101123X")
    with pytest.raises(SensitiveDataBlockedError):
        store.append(id_card_ev)

    assert store.latest_id() is None

    # --force overrides
    store.append(secret_ev, force=True)
    assert store.latest_id() == secret_ev.id


def test_corrupted_last_line_raises_explicit_error(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "PersonalLog", TZ)
    ev = _make_note(datetime(2026, 12, 7, 5, 15, tzinfo=TZ), "valid line")
    shard = store.append(ev)
    with shard.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write("{truncated_json\n")

    with pytest.raises(CorruptedLogLineError) as exc_info:
        list(store.iter_all())
    assert exc_info.value.line_no == 2


def test_read_after_cursor_skips_old_and_returns_at_least_one_oversized(tmp_path: Path) -> None:
    store = LogStore(tmp_path / "PersonalLog", TZ)
    ev1 = _make_note(datetime(2026, 10, 1, 9, 0, tzinfo=TZ), "october")
    ev2 = _make_note(datetime(2026, 12, 7, 5, 0, tzinfo=TZ), "A" * 5000)
    ev3 = _make_note(datetime(2026, 12, 7, 5, 1, tzinfo=TZ), "small follow-up")
    store.append(ev1)
    store.append(ev2)
    store.append(ev3)

    # Tiny max_chars still yields at least 1 event (prevents cursor deadlock)
    batch1 = store.read_after(ev1.id, limit=10, max_chars=200)
    assert [e.id for e in batch1] == [ev2.id]

    batch2 = store.read_after(ev2.id, limit=10, max_chars=200)
    assert [e.id for e in batch2] == [ev3.id]

    batch3 = store.read_after(ev3.id, limit=10, max_chars=200)
    assert batch3 == []
