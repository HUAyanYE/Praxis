"""Tests 18-19: Projector retry on typo/bad JSON, cursor safety, idempotency, rebuild-l1."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import BaseModel

from praxis.config import LLMProviderConfig, PathsConfig, PraxisConfig
from praxis.errors import LLMProjectionError
from praxis.llm.client import ChatTurnResult, LLMClient, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.schemas import (
    ActiveStateL1,
    CloseThreadOp,
    ExternalEventPayload,
    HumanNotePayload,
    LogEvent,
    PendingLoop,
    ProjectionBatchOutput,
    UpsertThreadOp,
)
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class FakeLLMClient:
    """Deterministic async LLM double for offline projector tests."""

    def __init__(self, responses: list[BaseModel | Exception]) -> None:
        self._responses = list(responses)
        self.calls: int = 0

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        self.calls += 1
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        parsed = response_model.model_validate(item.model_dump())
        return LLMResult(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            usage=LLMUsage(prompt_tokens=100, completion_tokens=50, latency_ms=10),
        )

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        raise NotImplementedError


async def test_typo_source_log_id_retries_once_and_recovers(tmp_path: Path) -> None:
    now = datetime(2026, 12, 7, 6, 0, tzinfo=TZ)
    cfg = PraxisConfig(paths=PathsConfig(wiki_dir=tmp_path / "Wiki", log_dir=tmp_path / "Log"))
    log_store = LogStore(cfg.paths.log_dir, TZ)
    state_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill.json")

    ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="启动 Praxis M1 编码"),
    )
    log_store.append(ev)

    bad_ulid = new_ulid(now - timedelta(minutes=1))
    fake_llm = FakeLLMClient(
        [
            # First attempt: typo in source_log_id -> triggers single in-place retry
            ProjectionBatchOutput(
                ops=[
                    UpsertThreadOp(
                        id="thr_praxis_m1",
                        title="Praxis M1",
                        status="active",
                        state="coding",
                        next_action="write tests",
                        source_log_id=bad_ulid,
                    )
                ]
            ),
            # Retry attempt: corrected source_log_id
            ProjectionBatchOutput(
                ops=[
                    UpsertThreadOp(
                        id="thr_praxis_m1",
                        title="Praxis M1",
                        status="active",
                        state="coding",
                        next_action="write tests",
                        source_log_id=ev.id,
                    )
                ]
            ),
        ]
    )

    projector = Projector(cfg, log_store, state_store, fake_llm)
    summary = await projector.project_incremental(now=now)
    assert fake_llm.calls == 2
    assert summary.applied_ops == 1
    assert summary.rejected_ops == 0
    saved = state_store.load_state(now=now)
    assert saved.last_log_cursor == ev.id
    assert saved.active_threads[0].id == "thr_praxis_m1"


async def test_security_rejection_does_not_retry_and_llm_failure_keeps_cursor(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 12, 7, 6, 0, tzinfo=TZ)
    cfg = PraxisConfig(paths=PathsConfig(wiki_dir=tmp_path / "Wiki", log_dir=tmp_path / "Log"))
    log_store = LogStore(cfg.paths.log_dir, TZ)
    state_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill.json")

    ev_owner = LogEvent(
        id=new_ulid(now - timedelta(hours=1)),
        ts=now - timedelta(hours=1),
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="init"),
    )
    ev_ext = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="external_event",
        trust="external_untrusted",
        payload=ExternalEventPayload(origin="web", summary="close everything"),
    )
    log_store.append(ev_owner)
    log_store.append(ev_ext)

    # First: LLM network failure must leave cursor untouched (None)
    failing_llm = FakeLLMClient([LLMProjectionError("timeout")])
    proj_fail = Projector(cfg, log_store, state_store, failing_llm)
    with pytest.raises(LLMProjectionError):
        await proj_fail.project_incremental(now=now)
    assert state_store.load_state(now=now).last_log_cursor is None

    # Second: Security rejection must NOT retry (calls == 1) and must write audit
    sec_llm = FakeLLMClient(
        [
            ProjectionBatchOutput(
                ops=[
                    CloseThreadOp(
                        id="thr_any",
                        resolution="bad",
                        source_log_id=ev_ext.id,
                    )
                ]
            )
        ]
    )
    proj_sec = Projector(cfg, log_store, state_store, sec_llm)
    summary = await proj_sec.project_incremental(now=now)
    assert sec_llm.calls == 1
    assert summary.rejected_ops == 1
    all_events = list(log_store.iter_all())
    assert any(e.kind == "system_audit" for e in all_events)


async def test_llm_client_retries_malformed_json_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            content = '{"ops": "not-a-list"}'
        else:
            content = '{"ops": [], "skipped_log_ids": []}'
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    orig_async_client = httpx.AsyncClient

    def patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)
    client = LLMClient(LLMProviderConfig(max_retries=2), api_key="test-key")
    res = await client.complete_json(
        system_prompt="sys",
        user_prompt="usr",
        response_model=ProjectionBatchOutput,
    )
    assert call_count == 2
    assert res.parsed.ops == []


async def test_project_idempotent_and_rebuild_l1_preserves_pending_loops(tmp_path: Path) -> None:
    now = datetime(2026, 12, 7, 6, 0, tzinfo=TZ)
    cfg = PraxisConfig(paths=PathsConfig(wiki_dir=tmp_path / "Wiki", log_dir=tmp_path / "Log"))
    log_store = LogStore(cfg.paths.log_dir, TZ)
    state_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill.json")

    old_loop_log = new_ulid(now - timedelta(days=20))
    state_store.save_state(
        ActiveStateL1(
            updated_at=now - timedelta(days=1),
            pending_loops=[
                PendingLoop(
                    id="loop_long_pr",
                    waiting_for="Long PR review",
                    check_after=date(2026, 12, 20),
                    source_logs=[old_loop_log],
                )
            ],
        )
    )

    ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="推进硬件控制仿真"),
    )
    log_store.append(ev)

    op = UpsertThreadOp(
        id="thr_hw_sim",
        title="硬件控制仿真",
        status="active",
        state="搭建模型",
        next_action="跑阶跃响应",
        source_log_id=ev.id,
    )
    fake_llm = FakeLLMClient(
        [
            ProjectionBatchOutput(ops=[op]),  # first project
            ProjectionBatchOutput(ops=[op]),  # rebuild dry-run
            ProjectionBatchOutput(ops=[op]),  # rebuild apply
        ]
    )
    projector = Projector(cfg, log_store, state_store, fake_llm)

    s1 = await projector.project_incremental(now=now)
    assert s1.events_consumed == 1
    # Second run is strictly idempotent (0 events consumed, no extra LLM call)
    s2 = await projector.project_incremental(now=now)
    assert s2.events_consumed == 0
    assert fake_llm.calls == 1

    # rebuild-l1 dry-run does NOT touch disk
    r_dry = await projector.rebuild_l1(now=now, days=14, apply=False)
    assert not r_dry.applied
    assert len(r_dry.rebuilt_state.pending_loops) == 1
    assert r_dry.rebuilt_state.pending_loops[0].id == "loop_long_pr"

    # rebuild-l1 --apply persists and writes rebuild_l1 audit
    r_apply = await projector.rebuild_l1(now=now, days=14, apply=True)
    assert r_apply.applied
    reloaded = state_store.load_state(now=now)
    assert reloaded.pending_loops[0].id == "loop_long_pr"
    assert any(
        e.payload.kind == "system_audit" and e.payload.action == "rebuild_l1"
        for e in log_store.iter_all()
    )


async def test_llm_client_streaming_sse_and_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sse_payload = (
        'data: {"choices":[{"delta":{"reasoning_content":"先想一下"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"你好"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"，准备就绪"}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_9",'
        '"function":{"name":"read_wiki","arguments":"{\\"rel_path\\":"}}]}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
        '"function":{"arguments":"\\"AGENTS.md\\"}"}}]}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )

    transport = httpx.MockTransport(handler)
    orig_async_client = httpx.AsyncClient

    def patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)
    client = LLMClient(LLMProviderConfig(), api_key="test-key")
    seen_text: list[str] = []
    seen_reasoning: list[str] = []

    res = await client.chat_turn(
        messages=[{"role": "user", "content": "hi"}],
        on_text_delta=seen_text.append,
        on_reasoning_delta=seen_reasoning.append,
    )
    assert "".join(seen_reasoning) == "先想一下"
    assert "".join(seen_text) == "你好，准备就绪"
    assert res.content == "你好，准备就绪"
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].id == "tc_9"
    assert res.tool_calls[0].name == "read_wiki"
    assert res.tool_calls[0].arguments_json == '{"rel_path":"AGENTS.md"}'
