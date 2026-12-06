"""Tests 8-10: IndexDB trigram Chinese FTS5, short-word LIKE fallback, decay/trust, rebuild."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from praxis.schemas import ExternalEventPayload, HumanNotePayload, LogEvent
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid

TZ = ZoneInfo("Asia/Shanghai")


def test_chinese_trigram_and_short_like_fallback(tmp_path: Path) -> None:
    log_dir = tmp_path / "PersonalLog"
    store = LogStore(log_dir, TZ)
    idx = IndexDB(log_dir, half_life_days=30.0)
    now = datetime(2026, 12, 7, 6, 0, tzinfo=TZ)

    ev1 = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="今天排查邮储统一报表慢查询，发现缺少联合索引"),
    )
    ev2 = LogEvent(
        id=new_ulid(now + timedelta(seconds=1)),
        ts=now + timedelta(seconds=1),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="复习现代控制理论状态转移矩阵推导"),
    )
    store.append(ev1)
    store.append(ev2)
    idx.upsert(ev1)
    idx.upsert(ev2)

    hits_long = idx.search("报表慢查询", log_store=store, now=now)
    assert [h.event.id for h in hits_long] == [ev1.id]

    hits_short = idx.search("控制", log_store=store, now=now)
    assert [h.event.id for h in hits_short] == [ev2.id]


def test_time_decay_and_trust_weight_ranking(tmp_path: Path) -> None:
    log_dir = tmp_path / "PersonalLog"
    store = LogStore(log_dir, TZ)
    idx = IndexDB(log_dir, half_life_days=30.0)
    now = datetime(2026, 12, 7, 6, 0, tzinfo=TZ)

    old_owner = LogEvent(
        id=new_ulid(now - timedelta(days=90)),
        ts=now - timedelta(days=90),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="状态空间架构设计评审"),
    )
    recent_untrusted = LogEvent(
        id=new_ulid(now - timedelta(hours=1)),
        ts=now - timedelta(hours=1),
        kind="external_event",
        trust="external_untrusted",
        payload=ExternalEventPayload(origin="web", summary="状态空间架构设计评审"),
    )
    recent_owner = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="状态空间架构设计评审"),
    )
    for ev in (old_owner, recent_untrusted, recent_owner):
        store.append(ev)
        idx.upsert(ev)

    hits = idx.search("状态空间架构", log_store=store, now=now, days=120)
    assert [h.event.id for h in hits] == [recent_owner.id, recent_untrusted.id, old_owner.id]


def test_delete_sqlite_and_rebuild_restores_exact_results(tmp_path: Path) -> None:
    log_dir = tmp_path / "PersonalLog"
    store = LogStore(log_dir, TZ)
    idx = IndexDB(log_dir)
    now = datetime(2026, 12, 7, 6, 0, tzinfo=TZ)

    ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="Praxis 零过渡包袱架构原则"),
    )
    store.append(ev)
    idx.upsert(ev)

    assert idx.db_path.exists()
    idx.db_path.unlink()
    assert not idx.db_path.exists()

    # Auto-rebuild on search and explicit rebuild both restore identical hit
    rebuilt_count = idx.rebuild(store)
    assert rebuilt_count == 1
    hits = idx.search("零过渡包袱", log_store=store, now=now)
    assert [h.event.id for h in hits] == [ev.id]
