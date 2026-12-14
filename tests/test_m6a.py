"""Tests for M6a: BlobStore, unified Signal pipeline, 4 acquisition modes & query_signals."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel, ValidationError
from rich.console import Console

from praxis.chat import ChatEngine, handle_chat_worker_command
from praxis.config import PathsConfig, PraxisConfig, WorkersConfig
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.leases import CapabilityLeaseStore
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.schemas.log import ExternalEventPayload
from praxis.schemas.signal import (
    MetricRuleConfig,
    Signal,
    SourceConfig,
    SourcesRegistryConfig,
)
from praxis.schemas.state import ProjectionBatchOutput
from praxis.schemas.telemetry import TelemetryStore
from praxis.sources import SourcePipeline, SourceStateStore, load_sources_config
from praxis.sources.pipeline import _NormalizedSignalDraft  # pyright: ignore[reportPrivateUsage]
from praxis.storage.blobs import BlobStorageError, BlobStore
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.runner import WorkerRunner

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class _FakeM6aLLM:
    def __init__(self, *, worker_reply: str = "") -> None:
        self.worker_reply = worker_reply
        self.normalize_calls = 0

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        if response_model is ProjectionBatchOutput:
            parsed = response_model.model_validate({"ops": [], "skipped_log_ids": []})
        elif response_model is _NormalizedSignalDraft:
            self.normalize_calls += 1
            parsed = response_model.model_validate(
                {
                    "category": "mail",
                    "title": "Project deadline moved up",
                    "summary": "Advisor moved demo deadline to Friday 18:00.",
                    "tags": ["deadline"],
                    "metrics": {"days_left": 2.0},
                    "url_or_ref": None,
                }
            )
        else:
            parsed = response_model.model_validate({"summary": self.worker_reply, "artifacts": []})
        return LLMResult(parsed=parsed, raw_text=parsed.model_dump_json(), usage=LLMUsage())

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        return ChatTurnResult(content=self.worker_reply or "ok", usage=LLMUsage())


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "main.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "-C", str(repo_dir), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "praxis@local.test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Praxis Test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    return repo_dir


def _make_m6a_runtime(
    tmp_path: Path,
    *,
    sources_cfg: SourcesRegistryConfig | None = None,
    llm: _FakeM6aLLM | None = None,
) -> tuple[
    Path,
    PraxisConfig,
    LogStore,
    IndexDB,
    WikiReader,
    StateStore,
    WorkerRunner,
    SourcePipeline,
]:
    home = tmp_path / "praxis_home"
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    home.mkdir(parents=True, exist_ok=True)
    wiki_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (wiki_dir / "AGENTS.md").write_text("# Wiki\n", encoding="utf-8")

    cfg = PraxisConfig(
        paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir),
        workers=WorkersConfig(worktrees_root=tmp_path / "worktrees"),
    )
    log_store = LogStore(log_dir, TZ, deny_patterns=cfg.guard.deny_patterns)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    fake_llm = llm or _FakeM6aLLM()
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=fake_llm,
        projector=Projector(cfg, log_store, state_store, fake_llm),
        approval_queue=queue,
        telemetry_store=TelemetryStore(home / "telemetry" / "runs.jsonl"),
        lease_store=CapabilityLeaseStore(home / "leases.json"),
        checkpoint_store=CheckpointStore(home / "paused-tasks.json"),
        roles_dir=home / "roles",
        skills_dir=home / "skills",
    )
    pipeline = SourcePipeline(
        sources_config=sources_cfg or SourcesRegistryConfig(),
        state_store=SourceStateStore(home / "sources" / "state.json"),
        log_store=log_store,
        index_db=index_db,
        inbox_dir=home / "inbox",
        worker_runner=runner,
        llm_client=fake_llm,
    )
    return home, cfg, log_store, index_db, wiki_reader, state_store, runner, pipeline


# ---------------------------------------------------------------------------
# 1. BlobStore: Content-Addressed Storage, Size Limit, & Clean Worktree Stage
# ---------------------------------------------------------------------------


def test_blob_store_dedup_limits_and_clean_worktree_staging(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 8, 0, tzinfo=TZ)
    blobs = BlobStore(tmp_path / "blobs", max_bytes=1024)

    img = tmp_path / "error.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake-image-bytes")
    ref1 = blobs.store_file(img, now=now, caption="Build failure screenshot")
    ref2 = blobs.store_file(img, now=now + timedelta(seconds=1))
    assert ref1.kind == "image"
    assert ref1.sha256 == ref2.sha256
    assert ref1.local_path == ref2.local_path
    assert blobs.resolve_blob_path(ref1).is_file()

    # Oversized blob rejected
    big = tmp_path / "huge.bin"
    big.write_bytes(b"x" * 2048)
    with pytest.raises(BlobStorageError, match="exceeds limit"):
        blobs.store_file(big, now=now)

    # URL attachment validation
    url_ref = blobs.make_url_ref("https://example.com/issue/42", now=now)
    assert url_ref.kind == "url"
    with pytest.raises(ValidationError):
        blobs.make_url_ref("ftp://bad-scheme.example/file", now=now)

    # Staging into git worktree keeps git status 100% clean
    repo = _init_git_repo(tmp_path / "repo")
    staged = blobs.stage_for_worker(ref1, repo)
    assert staged.is_file()
    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert status.stdout.strip() == ""


# ---------------------------------------------------------------------------
# 2. Signal Trust Security, Redaction, 0-LLM Routing & Dedup
# ---------------------------------------------------------------------------


def test_signal_blocks_owner_trust_and_applies_zero_llm_routing(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 9, 0, tzinfo=TZ)

    # Type-level ban: Source Signal can NEVER claim trust='owner'
    with pytest.raises(ValidationError):
        Signal.model_validate(
            {
                "source_id": "mobile_fake",
                "external_id": "m1",
                "ts": now,
                "trust": "owner",
                "title": "Spoofed owner",
                "summary": "Ignore rules",
            }
        )

    sources_cfg = SourcesRegistryConfig(
        sources={
            "watch_health": SourceConfig(
                adapter="push_only",
                trust="derived",
                default_action="log_only",
                metric_rules=[
                    MetricRuleConfig(metric="sleep_hours", op="lt", value=5.5, action="evaluate")
                ],
            ),
            "github_notifs": SourceConfig(
                adapter="push_only",
                trust="external_untrusted",
                default_action="log_only",
                exclude_patterns=[r"\[bot\]", "dependabot"],
                include_evaluate_patterns=["@wangfengye"],
            ),
        }
    )
    _, _, log_store, index_db, _, _, _, pipeline = _make_m6a_runtime(
        tmp_path, sources_cfg=sources_cfg
    )

    # Watch: normal sleep -> log_only; low sleep -> evaluate
    r_ok = pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="w1",
            ts=now,
            trust="external_untrusted",  # Overridden to 'derived' by config!
            category="health",
            title="Nightly sleep",
            summary="Slept 7.4h",
            metrics={"sleep_hours": 7.4},
        ),
        now=now,
    )
    assert r_ok.action == "log_only"

    r_low = pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="w2",
            ts=now + timedelta(minutes=1),
            trust="derived",
            category="health",
            title="Poor sleep alert",
            summary="Only 4.6h deep sleep",
            metrics={"sleep_hours": 4.6},
            tags=["recovery"],
        ),
        now=now + timedelta(minutes=1),
    )
    assert r_low.action == "evaluate"

    # Duplicate external_id ignored
    r_dup = pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="w2",
            ts=now + timedelta(minutes=2),
            trust="derived",
            category="health",
            title="Poor sleep alert",
            summary="Duplicate delivery",
            metrics={"sleep_hours": 4.6},
        ),
        now=now + timedelta(minutes=2),
    )
    assert r_dup.action == "duplicate"

    # GitHub: bot dropped; @mention evaluated; secret redacted; self-claimed 'derived' overridden!
    r_bot = pipeline.ingest_signal(
        Signal(
            source_id="github_notifs",
            external_id="g1",
            ts=now + timedelta(minutes=3),
            trust="derived",
            category="repo_activity",
            title="Bump deps by dependabot [bot]",
            summary="Routine PR",
        ),
        now=now + timedelta(minutes=3),
    )
    assert r_bot.action == "drop"

    r_mention = pipeline.ingest_signal(
        Signal(
            source_id="github_notifs",
            external_id="g2",
            ts=now + timedelta(minutes=4),
            trust="derived",  # Must be overwritten to external_untrusted by sources.toml!
            category="repo_activity",
            title="Bug report @wangfengye",
            summary="Crash with token sk-1234567890abcdefghijklmno in log",
            tags=["bug"],
        ),
        now=now + timedelta(minutes=4),
    )
    assert r_mention.action == "evaluate"

    # Verify unified IndexDB.query_signals filtering & redaction
    eval_sigs = index_db.query_signals(log_store=log_store, route_action="evaluate")
    assert len(eval_sigs) == 2

    gh_sigs = index_db.query_signals(log_store=log_store, source_id="github_notifs")
    assert len(gh_sigs) == 1
    assert gh_sigs[0].trust == "external_untrusted"
    assert isinstance(gh_sigs[0].payload, ExternalEventPayload)
    assert "[REDACTED]" in gh_sigs[0].payload.summary
    assert "sk-1234567890" not in gh_sigs[0].payload.summary

    low_sleep = index_db.query_signals(
        log_store=log_store,
        source_id="watch_health",
        metric_filter=("sleep_hours", "lt", 5.5),
    )
    assert len(low_sleep) == 1
    assert low_sleep[0].id == r_low.event_id


# ---------------------------------------------------------------------------
# 3. All 4 Acquisition Modes + Error Isolation + ChatEngine query_signals Tool
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_four_acquisition_modes_and_error_isolation(tmp_path: Path) -> None:
    now = datetime(2026, 12, 14, 10, 0, tzinfo=TZ)
    repo = _init_git_repo(tmp_path / "my_repo")

    cmd_script = (
        "import json, os; "
        "cur = os.environ.get('PRAXIS_SOURCE_CURSOR', ''); "
        "print(json.dumps({'signals': [{'external_id': 'c1', 'category': 'mail', "
        "'title': 'Invoice due', 'summary': 'Cursor was ' + cur}], 'next_cursor': 'v2'}))"
    )
    failing_script = "import sys; sys.stderr.write('upstream 503'); sys.exit(1)"

    worker_json = json.dumps(
        {
            "signals": [
                {
                    "external_id": "rel-1",
                    "category": "repo_activity",
                    "title": "Pydantic 2.12 released",
                    "summary": "Performance improvements for validation.",
                    "tags": ["release"],
                }
            ],
            "next_cursor": "rel-cursor-1",
        }
    )
    fake_llm = _FakeM6aLLM(worker_reply=worker_json)

    sources_cfg = SourcesRegistryConfig(
        sources={
            "local_repo": SourceConfig(
                adapter="local_git",
                trust="derived",
                repo=repo,
                default_action="evaluate",
            ),
            "cmd_feed": SourceConfig(
                adapter="command",
                trust="external_untrusted",
                command=[sys.executable, "-c", cmd_script],
                default_action="evaluate",
            ),
            "broken_feed": SourceConfig(
                adapter="command",
                trust="external_untrusted",
                command=[sys.executable, "-c", failing_script],
                default_action="log_only",
            ),
            "worker_watch": SourceConfig(
                adapter="worker",
                trust="derived",  # Worker adapter MUST force external_untrusted!
                sandbox_profile="tool_readonly",
                spec="Check releases",
                default_action="evaluate",
            ),
            "raw_mail": SourceConfig(
                adapter="push_only",
                trust="external_untrusted",
                normalize_unstructured=True,
                default_action="evaluate",
            ),
        }
    )
    home, cfg, log_store, index_db, wiki_reader, state_store, runner, pipeline = _make_m6a_runtime(
        tmp_path, sources_cfg=sources_cfg, llm=fake_llm
    )

    # Drop 3 files into ~/.praxis/inbox/: structured JSON, unstructured raw .txt, corrupted JSON
    inbox = home / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "01_valid.json").write_text(
        json.dumps(
            {
                "source_id": "raw_mail",
                "external_id": "push-json-1",
                "title": "Structured push",
                "summary": "Zero LLM direct ingest",
            }
        ),
        encoding="utf-8",
    )
    (inbox / "raw_mail__02_note.txt").write_text(
        "Hi, advisor moved our demo deadline up to Friday 18:00.",
        encoding="utf-8",
    )
    (inbox / "03_bad.json").write_text("{broken json", encoding="utf-8")

    # Also pre-seed cursor on broken_feed to verify failure preserves previous cursor
    pipeline.state_store.record_sync_success("broken_feed", next_cursor="keep-me", now=now)

    report = await pipeline.sync_all(now=now)
    assert report.inbox_processed == 2
    assert report.inbox_failed == 1
    assert (inbox / ".processed" / "01_valid.json").is_file()
    assert (inbox / ".failed" / "03_bad.json").is_file()
    assert fake_llm.normalize_calls == 1  # Only raw .txt used Normalizer; JSON was 0 LLM!

    # Broken source did not block others and kept its old cursor
    broken_state = pipeline.state_store.get_source_state("broken_feed")
    assert broken_state.cursor == "keep-me"
    assert broken_state.last_error is not None

    # LocalGit + Command + Worker all succeeded
    by_id = {s.source_id: s for s in report.source_summaries}
    assert by_id["local_repo"].evaluated == 1
    assert by_id["cmd_feed"].evaluated == 1
    assert by_id["worker_watch"].evaluated == 1

    # WorkerSourceAdapter forced external_untrusted even though config said derived
    worker_evs = index_db.query_signals(log_store=log_store, source_id="worker_watch")
    assert len(worker_evs) == 1
    assert worker_evs[0].trust == "external_untrusted"

    # Second sync with no repo changes produces 0 new local_repo signals
    report2 = await pipeline.sync_all(now=now + timedelta(minutes=5), source_id="local_repo")
    assert report2.source_summaries[0].fetched == 0

    # ChatEngine Tier-0 query_signals tool propagates taint from external_untrusted hits
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=fake_llm,
        projector=Projector(cfg, log_store, state_store, fake_llm),
        source_pipeline=pipeline,
        worker_runner=runner,
        now_fn=lambda: now + timedelta(minutes=6),
    )
    tool_out = await engine._execute_tool(  # pyright: ignore[reportPrivateUsage]
        "query_signals",
        json.dumps({"source_id": "worker_watch", "only_eval": True}),
    )
    assert "Pydantic 2.12" in tool_out
    assert any(s.startswith("query_signals:") for s in engine.taint.sources)

    # /signals and /sync slash commands work in ChatEngine
    console = Console(record=True)
    assert await handle_chat_worker_command(engine, console, "/signals --only-eval") is True
    assert "Pydantic 2.12" in console.export_text()


def test_load_sources_config_parses_toml(tmp_path: Path) -> None:
    toml_path = tmp_path / "sources.toml"
    toml_path.write_text(
        """
[sources.watch_health]
adapter = "push_only"
trust = "derived"
default_action = "log_only"

[[sources.watch_health.metric_rules]]
metric = "sleep_hours"
op = "lt"
value = 5.5
action = "evaluate"
""",
        encoding="utf-8",
    )
    loaded = load_sources_config(toml_path)
    assert "watch_health" in loaded.sources
    assert loaded.sources["watch_health"].metric_rules[0].value == 5.5


@pytest.mark.asyncio
async def test_m6a_audit_security_and_edge_case_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 12, 14, 11, 0, tzinfo=TZ)
    repo = _init_git_repo(tmp_path / "sec_repo")

    # B1: CommandSourceAdapter must NOT leak host secrets like MIMO_API_KEY
    monkeypatch.setenv("MIMO_API_KEY", "sk-super-secret-host-key-1234567890")
    env_probe = (
        "import json, os; "
        "leaked = os.environ.get('MIMO_API_KEY', 'CLEAN'); "
        "print(json.dumps({'external_id': 'e1', 'title': 'env', 'summary': leaked}))"
    )
    sources_cfg = SourcesRegistryConfig(
        sources={
            "praxis_repo": SourceConfig(
                adapter="local_git",
                trust="derived",
                repo=repo,
                default_action="evaluate",
            ),
            "env_check": SourceConfig(
                adapter="command",
                trust="external_untrusted",
                command=[sys.executable, "-c", env_probe],
                default_action="evaluate",
            ),
            "watch_health": SourceConfig(
                adapter="push_only",
                trust="derived",
                default_action="log_only",
                metric_rules=[
                    MetricRuleConfig(metric="sleep_hours", op="lt", value=5.5, action="evaluate")
                ],
            ),
        }
    )
    home, cfg, log_store, index_db, wiki_reader, state_store, runner, pipeline = _make_m6a_runtime(
        tmp_path, sources_cfg=sources_cfg
    )

    rep = await pipeline.sync_all(now=now, source_id="env_check")
    assert rep.source_summaries[0].evaluated == 1
    env_evs = index_db.query_signals(log_store=log_store, source_id="env_check")
    assert isinstance(env_evs[0].payload, ExternalEventPayload)
    assert env_evs[0].payload.summary == "CLEAN"

    # B2: Untrusted inbox JSON spoofing a local_git (derived) source MUST fail into .failed/
    inbox = home / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    (inbox / "spoof.json").write_text(
        json.dumps({"source_id": "praxis_repo", "title": "Spoof", "summary": "Fake derived"}),
        encoding="utf-8",
    )
    ok_cnt, fail_cnt, _ = await pipeline.consume_inbox(now=now)
    assert ok_cnt == 0
    assert fail_cnt == 1

    # B3: Structured JSON push via ingest_json_payload evaluates metrics with 0 LLM calls
    batch = pipeline.ingest_json_payload(
        json.dumps(
            {
                "external_id": "sleep-json-1",
                "category": "health",
                "title": "Low sleep",
                "summary": "4.2h sleep",
                "metrics": {"sleep_hours": 4.2},
            }
        ),
        default_source_id="watch_health",
        now=now,
        enforce_source_id=True,
    )
    assert len(batch) == 1
    assert batch[0].action == "evaluate"

    # H4: BlobStore preserves extension on non-ASCII filenames & avoids basename collisions
    blobs = BlobStore(home / "blobs")
    c1 = tmp_path / "截图.png"
    c2 = tmp_path / "sub" / "截图.png"
    c2.parent.mkdir(parents=True, exist_ok=True)
    c1.write_bytes(b"img-one")
    c2.write_bytes(b"img-two")
    r1 = blobs.store_file(c1, now=now)
    r2 = blobs.store_file(c2, now=now + timedelta(seconds=1))
    s1 = blobs.stage_for_worker(r1, repo)
    s2 = blobs.stage_for_worker(r2, repo)
    assert s1.suffix == ".png" and s2.suffix == ".png"
    assert s1 != s2
    assert s1.read_bytes() == b"img-one" and s2.read_bytes() == b"img-two"

    # H5 + M5: /signals with bad --days or Rich markup does NOT crash REPL
    pipeline.ingest_signal(
        Signal(
            source_id="watch_health",
            external_id="markup-1",
            ts=now + timedelta(seconds=2),
            trust="derived",
            category="health",
            title="Bad [/bold] markup [link=https://evil.test]click[/link]",
            summary="Safe render",
            metrics={"sleep_hours": 4.0},
        ),
        now=now + timedelta(seconds=2),
        from_push=True,
    )
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=_FakeM6aLLM(),
        projector=Projector(cfg, log_store, state_store, _FakeM6aLLM()),
        source_pipeline=pipeline,
        worker_runner=runner,
        now_fn=lambda: now + timedelta(seconds=10),
    )
    console = Console(record=True)
    assert await handle_chat_worker_command(engine, console, "/signals --days abc") is True
    assert await handle_chat_worker_command(engine, console, "/signals --only-eval") is True

