"""Tests 1-3: Pydantic v2 LogEvent, ActiveStateL1, and DeltaOp contract validation."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from praxis.schemas import (
    ActiveThread,
    EpochDigestPayload,
    ExternalEventPayload,
    HumanNotePayload,
    LogEvent,
    SystemAuditPayload,
    WorkerOutcomePayload,
)
from praxis.storage.log_store import new_ulid

TZ = ZoneInfo("Asia/Shanghai")


def test_five_payload_discriminated_union_valid() -> None:
    now = datetime(2026, 12, 7, 5, 30, tzinfo=TZ)
    events = [
        LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="human_note",
            trust="owner",
            payload=HumanNotePayload(text="开始实现 M1 契约"),
        ),
        LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="epoch_digest",
            trust="derived",
            payload=EpochDigestPayload(
                summary="完成 M1-M2 规格书定稿",
                decisions=["采用 MiMo API", "砍掉 scope 字段"],
                transcript_ref="transcripts/2026-12-07_01.md",
            ),
        ),
        LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="worker_outcome",
            trust="external_untrusted",
            payload=WorkerOutcomePayload(
                task_id="01JEX000000000000000000001",
                backend="external_coding_cli",
                status="succeeded",
                summary="修复了 SPI DMA 竞态条件",
                repo="esp32-spi",
                artifacts=["diff.patch"],
            ),
        ),
        LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="external_event",
            trust="external_untrusted",
            payload=ExternalEventPayload(
                origin="github",
                summary="PR #42 received review comments",
                url_or_ref="https://github.com/example/repo/pull/42",
            ),
        ),
        LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="system_audit",
            trust="derived",
            payload=SystemAuditPayload(
                action="auto_evicted",
                detail="Evicted stale thread",
                related_ids=["thr_old_task"],
            ),
        ),
    ]
    for ev in events:
        roundtrip = LogEvent.model_validate_json(ev.model_dump_json())
        assert roundtrip == ev


def test_invalid_ulid_naive_ts_bad_thread_id_and_extra_fields_rejected() -> None:
    now = datetime(2026, 12, 7, 5, 30, tzinfo=TZ)
    valid_id = new_ulid(now)

    with pytest.raises(ValidationError):
        LogEvent(
            id="not-a-valid-ulid",
            ts=now,
            kind="human_note",
            trust="owner",
            payload=HumanNotePayload(text="hi"),
        )

    with pytest.raises(ValidationError):
        LogEvent(
            id=valid_id,
            ts=datetime(2026, 12, 7, 5, 30),  # naive datetime
            kind="human_note",
            trust="owner",
            payload=HumanNotePayload(text="hi"),
        )

    with pytest.raises(ValidationError):
        ActiveThread(
            id="bad_prefix",
            title="Test",
            status="active",
            state="s",
            next_action="n",
            last_touched=date(2026, 12, 7),
            source_logs=[valid_id],
        )

    with pytest.raises(ValidationError):
        HumanNotePayload.model_validate({"kind": "human_note", "text": "ok", "extra_field": 1})


def test_human_note_empty_or_over_32000_chars_rejected() -> None:
    with pytest.raises(ValidationError):
        HumanNotePayload(text="")

    with pytest.raises(ValidationError):
        HumanNotePayload(text="x" * 32_001)

    ok = HumanNotePayload(text="x" * 32_000)
    assert len(ok.text) == 32_000
