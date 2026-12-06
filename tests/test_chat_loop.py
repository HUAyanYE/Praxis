"""Test 20: Interactive ChatEngine tool calls (read_wiki/search_log), /flush, /exit."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from praxis.chat import ChatEngine
from praxis.config import PathsConfig, PraxisConfig
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage, ToolCall
from praxis.memory.projector import Projector
from praxis.schemas import HumanNotePayload, LogEvent, ProjectionBatchOutput, UpsertThreadOp
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class ScriptedChatLLM:
    def __init__(
        self,
        chat_turns: list[ChatTurnResult],
        json_outputs: list[dict[str, Any]],
    ) -> None:
        self._chat_turns = list(chat_turns)
        self._json_outputs = list(json_outputs)

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        return self._chat_turns.pop(0)

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        raw = self._json_outputs.pop(0)
        # Allow placeholder __LATEST_ID__ injection from user_prompt if needed
        parsed = response_model.model_validate(raw)
        return LLMResult(
            parsed=parsed,
            raw_text=parsed.model_dump_json(),
            usage=LLMUsage(prompt_tokens=50, completion_tokens=20, latency_ms=5),
        )


async def test_chat_loop_readonly_tools_flush_exit_and_empty_exit(tmp_path: Path) -> None:
    now = datetime(2026, 12, 7, 6, 0, tzinfo=TZ)
    wiki_dir = tmp_path / "PersonalWiki"
    log_dir = tmp_path / "PersonalLog"
    (wiki_dir / "00-Me").mkdir(parents=True)
    (wiki_dir / "10-Topics" / "personal-agent").mkdir(parents=True)
    (wiki_dir / "AGENTS.md").write_text("# Map\n", encoding="utf-8")
    (wiki_dir / "00-Me" / "profile.md").write_text("# Profile\n", encoding="utf-8")
    (wiki_dir / "10-Topics" / "personal-agent" / "_index.md").write_text(
        "# Personal Agent Hub\n", encoding="utf-8"
    )

    cfg = PraxisConfig(paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir))
    log_store = LogStore(log_dir, TZ)
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill.json")

    seed_ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="human_note",
        trust="owner",
        payload=HumanNotePayload(text="昨天完成了 Praxis 架构蓝图"),
    )
    log_store.append(seed_ev)
    index_db.upsert(seed_ev)

    # Dynamic wrapper so projection references the real newly written epoch_digest ULID
    class DynamicProjectLLM(ScriptedChatLLM):
        async def complete_json(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            response_model: type[T],
            temperature: float = 0.0,
        ) -> LLMResult[T]:
            if response_model is ProjectionBatchOutput:
                latest = log_store.latest_id()
                assert latest is not None
                out = ProjectionBatchOutput(
                    ops=[
                        UpsertThreadOp(
                            id="thr_chat_test",
                            title="Chat Integration",
                            status="active",
                            state="verified",
                            next_action="ship M2",
                            source_log_id=latest,
                        )
                    ]
                )
                return LLMResult(
                    parsed=response_model.model_validate(out.model_dump()),
                    raw_text=out.model_dump_json(),
                    usage=LLMUsage(),
                )
            return await super().complete_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=response_model,
                temperature=temperature,
            )

    llm = DynamicProjectLLM(
        chat_turns=[
            ChatTurnResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc_1",
                        name="read_wiki",
                        arguments_json='{"rel_path": "10-Topics/personal-agent/_index.md"}',
                    ),
                    ToolCall(
                        id="tc_2",
                        name="search_log",
                        arguments_json='{"query": "架构蓝图"}',
                    ),
                ],
                usage=LLMUsage(),
            ),
            ChatTurnResult(
                content="已查核 Wiki 与历史流水，当前架构蓝图已就绪。",
                usage=LLMUsage(),
            ),
        ],
        json_outputs=[
            {
                "summary": "核对了 personal-agent 主题与历史架构蓝图记录",
                "decisions": ["确认进入 M2 验收"],
            }
        ],
    )

    projector = Projector(cfg, log_store, state_store, llm)
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=projector,
        now_fn=lambda: now,
    )

    # Empty exit writes zero junk logs
    empty_res = await engine.flush_epoch(rotate=False)
    assert not empty_res.settled
    assert len(list(log_store.iter_all())) == 1

    # Real turn with read_wiki + search_log tool calls
    reply = await engine.send_user_message("帮我核对一下 personal-agent 主题和昨天的架构蓝图")
    assert "架构蓝图" in reply
    assert engine.tool_calls_executed == ["read_wiki", "search_log"]
    # Crash-safe draft exists immediately on disk after turn
    drafts = list((log_dir / "transcripts").glob(".active_*.md"))
    assert len(drafts) == 1

    # /flush rotates epoch, persists transcript, removes draft, writes epoch_digest, updates L1
    flush_res = await engine.flush_epoch(rotate=True)
    assert flush_res.settled
    assert flush_res.transcript_ref is not None
    assert (log_dir / flush_res.transcript_ref).is_file()
    assert list((log_dir / "transcripts").glob(".active_*.md")) == []
    assert flush_res.digest_event_id is not None

    events = list(log_store.iter_all())
    assert any(e.kind == "epoch_digest" for e in events)
    state = state_store.load_state(now=now)
    assert any(t.id == "thr_chat_test" for t in state.active_threads)
    # Overlap tail preserved in rotated epoch
    assert len(engine.messages) == 3  # system + user + assistant
