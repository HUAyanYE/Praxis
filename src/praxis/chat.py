"""Permanent interactive continuous-stream main console (M3 read + gated approval)."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.status import Status
from rich.table import Table

from praxis.config import PraxisConfig
from praxis.decisions import DecisionExecutor, DecisionRecommender
from praxis.errors import PathTraversalError, PraxisError, SensitiveDataBlockedError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext
from praxis.gatekeeper.skill_patcher import list_recent_auto_evolutions
from praxis.llm.client import LLMClientProtocol
from praxis.memory.context_packer import pack_main_epoch_prefix
from praxis.memory.distiller import Distiller, DistillResult
from praxis.memory.projector import Projector
from praxis.memory.skill_curator import SkillCurator
from praxis.models.router import ModelRouter
from praxis.schemas.approval import ApprovalTicket
from praxis.schemas.backend_manifest import DispatchPlan
from praxis.schemas.log import (
    ULID_RE,
    EpochDigestPayload,
    ExternalEventPayload,
    LogEvent,
    TrustLevel,
)
from praxis.schemas.worker import SizeTier, WorkerBudget, WorkerInvocation
from praxis.sources.pipeline import SourcePipeline
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.path_guard import validate_worker_repo_path
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.bottlenecks import analyze_bottlenecks
from praxis.workers.dispatcher import build_dispatch_plan, dispatch_plan_to_invocation
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import HostGatedSandbox
from praxis.workers.skills import list_available_roles, list_available_skills
from praxis.workers.spaces import render_spaces_summary
from praxis.workers.worktree_ops import (
    diff_worktree,
    get_worktree_info,
    list_worktrees,
    merge_worktree,
)

MAX_TOOL_ROUNDS_PER_TURN = 8
OVERLAP_TAIL_TURNS = 3

EPOCH_DIGEST_SYSTEM_PROMPT = """你是 Praxis 的物理上下文帧（Epoch）结算器。
请将以下一段对话浓缩为高保真、去废话的语义事实摘录（summary）和明确达成的关键决定列表（decisions）。
铁律：
1. 严禁编造对话中未出现的信息。
2. `decisions` 仅记录**用户明确拍板或已确认的事实/决定**；
   AI 单方面提出但用户尚未确认或批复的建议、草案、待定方案严禁写入 `decisions`
   （可在 `summary` 中标明「AI 提议但待用户确认」，防止后续蒸馏产生自激回声室）。"""


class _EpochDigestDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(min_length=1, max_length=16_000)
    decisions: list[str] = Field(default_factory=list)


READ_ONLY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_wiki",
            "description": (
                "按相对路径只读拉取 PersonalWiki 内的 Markdown 笔记"
                "（例如 10-Topics/personal-agent/_index.md）。严禁路径穿越。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {
                        "type": "string",
                        "description": "PersonalWiki 内的相对 .md 路径",
                    }
                },
                "required": ["rel_path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_log",
            "description": "在 PersonalLog 历史语义流水中执行全文检索（按相关性与时间衰减排序）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词"},
                    "days": {
                        "type": "integer",
                        "description": "检索最近多少天内的记录，默认 30",
                        "default": 30,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最多返回条数，默认 8",
                        "default": 8,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_signals",
            "description": (
                "按统一口径只读查询与过滤已采集整理入库的外部/本地结构化信号"
                "（支持按 source_id、category、only_eval、query、days 组合筛选）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string", "description": "可选：来源 ID"},
                    "category": {"type": "string", "description": "可选：类别（如 health/mail）"},
                    "only_eval": {
                        "type": "boolean",
                        "description": "可选：仅查看高优 evaluate 信号",
                        "default": False,
                    },
                    "query": {"type": "string", "description": "可选：全文关键词"},
                    "days": {
                        "type": "integer",
                        "description": "可选：最近天数，默认 7",
                        "default": 7,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "最多返回条数，默认 15",
                        "default": 15,
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_praxis_state",
            "description": (
                "只读查看当前实时的待拍板主动决策卡（DecisionCard 含选项与动作参数）、"
                "待审票据摘要、活跃 Worker worktree 列表与专注免打扰状态。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "section": {
                        "type": "string",
                        "enum": ["all", "decisions", "approvals", "worktrees"],
                        "description": "可选：只查看指定板块，默认 all",
                        "default": "all",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
]


WORKER_DELEGATION_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_research",
            "description": (
                "派发隔离只读公网调研子 Worker（roles/web-researcher.md，物理断本地隐私）"
                "查询公开事实。严禁在 query 中夹带用户个人隐私、成绩或 00-Me 信息。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "脱敏后的纯公网检索问题（例如：国科大自动化系 2024 2025 复试分数线）"
                        ),
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_readonly_worker",
            "description": (
                "派发隔离本地只读子 Worker（如 red-team 对抗评审或 code-auditor 仓库审计），"
                "将多步阅读噪音隔离在子内存中，只带回精炼结论。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "spec": {"type": "string", "description": "交给子 Worker 的明确任务与审视焦点"},
                    "role": {
                        "type": "string",
                        "description": (
                            "统一角色库中的角色名（如 red-team、code-auditor、software-engineer "
                            "或用户自定义角色），默认 red-team"
                        ),
                        "default": "red-team",
                    },
                    "skills": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：额外授权给该子 Worker 按需读取的 skill 名称列表",
                    },
                    "repo": {
                        "type": "string",
                        "description": "可选：只读挂载的目标本地仓库目录绝对路径",
                    },
                },
                "required": ["spec"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plan_worker_dispatch",
            "description": (
                "为重型编程/文档/外部生态任务无状态生成确定性 DispatchPlan（查 spaces.toml），"
                "交由主控交互层确定性渲染确认卡片并经用户 [y/N] 签字后才真正派发执行。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "spec": {"type": "string", "description": "交给 Worker 的完整任务规格"},
                    "space": {"type": "string", "description": "可选：命中的领域 space 名"},
                    "repo": {"type": "string", "description": "可选：目标 Git 仓库目录绝对路径"},
                    "backend": {"type": "string", "description": "可选：目标后端名（默认查表）"},
                    "role": {
                        "type": "string",
                        "description": "可选：角色名（默认 software-engineer）",
                    },
                    "requested_external_skills": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：如需申请策略外外部技能（将触发 jit_escalate 审批）",
                    },
                    "tier": {
                        "type": "string",
                        "enum": ["S", "M", "L"],
                        "default": "M",
                    },
                    "rationale": {"type": "string", "description": "简要派发理由"},
                },
                "required": ["spec"],
                "additionalProperties": False,
            },
        },
    },
]


class FlushResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    settled: bool
    transcript_ref: str | None = None
    digest_event_id: str | None = None
    projected_events: int = 0


class ChatEngine:
    """Testable async continuous-stream Epoch engine with Tier-0 read-only tools."""

    def __init__(
        self,
        *,
        config: PraxisConfig,
        log_store: LogStore,
        index_db: IndexDB,
        wiki_reader: WikiReader,
        state_store: StateStore,
        llm_client: LLMClientProtocol,
        projector: Projector,
        approval_queue: ApprovalQueue | None = None,
        distiller: Distiller | None = None,
        skill_curator: SkillCurator | None = None,
        source_pipeline: SourcePipeline | None = None,
        decision_recommender: DecisionRecommender | None = None,
        decision_executor: DecisionExecutor | None = None,
        worker_runner: WorkerRunner | None = None,
        host_sandbox: HostGatedSandbox | None = None,
        model_router: ModelRouter | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self.config = config
        self.log_store = log_store
        self.index_db = index_db
        self.wiki_reader = wiki_reader
        self.state_store = state_store
        self.llm_client = llm_client
        self.projector = projector
        self.approval_queue = approval_queue
        self.distiller = distiller
        self.skill_curator = skill_curator
        self.source_pipeline = source_pipeline
        self.decision_recommender = decision_recommender
        self.decision_executor = decision_executor
        self.worker_runner = worker_runner
        self.host_sandbox = host_sandbox
        self.model_router = model_router
        self._now_fn = now_fn or (lambda: datetime.now(self.config.timezone.zoneinfo()))
        self.messages: list[dict[str, Any]] = []
        self._epoch_new_turn_start_idx: int = 1
        self.user_turns_in_epoch: int = 0
        self.last_turn_at: datetime | None = None
        self.tool_calls_executed: list[str] = []
        self.taint = TaintContext()
        self._active_draft_path: Path | None = None
        self.pending_dispatch_plan: DispatchPlan | None = None
        self.start_new_epoch(overlap_messages=[])

    def now(self) -> datetime:
        return self._now_fn()

    def active_tools(self) -> list[dict[str, Any]]:
        if self.worker_runner is None:
            return list(READ_ONLY_TOOLS)
        return [*READ_ONLY_TOOLS, *WORKER_DELEGATION_TOOLS]

    def list_orphaned_drafts(self) -> list[Path]:
        """List crash-orphaned `.active_*.md` transcripts excluding the current epoch's draft."""
        if not self.log_store.transcripts_dir.exists():
            return []
        found = sorted(self.log_store.transcripts_dir.glob(".active_*.md"))
        if self._active_draft_path is not None:
            cur = self._active_draft_path.resolve()
            found = [p for p in found if p.resolve() != cur]
        return found

    async def recover_orphaned_drafts(self) -> list[str]:
        """Recover crash-orphaned `.active_*.md` drafts into PersonalLog transcripts + digests."""
        recovered: list[str] = []
        for draft in self.list_orphaned_drafts():
            body = draft.read_text(encoding="utf-8", errors="replace").strip()
            if not body:
                draft.unlink(missing_ok=True)
                continue
            now = self.now()
            ulid_str = new_ulid(now)
            date_str = now.astimezone(self.config.timezone.zoneinfo()).strftime("%Y-%m-%d")
            final_name = f"{date_str}_{ulid_str}_recovered.md"
            digest_res = await self.llm_client.complete_json(
                system_prompt=EPOCH_DIGEST_SYSTEM_PROMPT,
                user_prompt=body,
                response_model=_EpochDigestDraft,
                temperature=0.0,
            )
            transcript_ref = self.log_store.write_transcript(final_name, body)
            ev = LogEvent(
                id=ulid_str,
                ts=now,
                kind="epoch_digest",
                trust="derived",
                payload=EpochDigestPayload(
                    summary=f"[Recovered Crash Draft] {digest_res.parsed.summary}",
                    decisions=digest_res.parsed.decisions,
                    transcript_ref=transcript_ref,
                ),
            )
            self.log_store.append(ev, force=True)
            self.index_db.upsert(ev)
            draft.unlink(missing_ok=True)
            recovered.append(ev.id)
        if recovered:
            await self.projector.project_incremental(now=self.now(), dry_run=False)
        return recovered

    def start_new_epoch(self, *, overlap_messages: list[dict[str, Any]]) -> None:
        now = self.now()
        state = self.state_store.load_state(now=now)
        tail_logs = self.log_store.read_tail_after(
            state.last_log_cursor,
            limit=5,
            skip_system_audit=True,
        )
        capability_card = (
            self.worker_runner.backend_registry.render_capability_card()
            if self.worker_runner is not None
            else ""
        )
        spaces_summary = (
            render_spaces_summary(self.worker_runner.spaces_config)
            if self.worker_runner is not None
            else ""
        )
        prefix = pack_main_epoch_prefix(
            self.wiki_reader,
            state,
            tail_logs=tail_logs,
            warn_char_budget=self.config.l1.warn_char_budget,
            capability_card=capability_card,
            spaces_summary=spaces_summary,
        )
        self.messages = [{"role": "system", "content": prefix}, *overlap_messages]
        self._epoch_new_turn_start_idx = len(self.messages)
        self.user_turns_in_epoch = 0
        self.taint = TaintContext()
        for ev in tail_logs:
            self.taint.observe_trust(ev.trust, f"tail_log:{ev.id}")
        self._active_draft_path = None

    def _append_draft_turn(self, user_text: str, assistant_text: str) -> None:
        """Crash-safe per-turn append to transcripts/.active_<ulid>.md (0 LLM, <1ms)."""
        now = self.now()
        self.log_store.transcripts_dir.mkdir(parents=True, exist_ok=True)
        if self._active_draft_path is None:
            draft_id = new_ulid(now)
            self._active_draft_path = self.log_store.transcripts_dir / f".active_{draft_id}.md"
            header = f"# Praxis Transcript ({now.isoformat(timespec='seconds')})\n\n"
            with self._active_draft_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(header)
        safe_user = self.log_store.redact_text(user_text)
        safe_asst = self.log_store.redact_text(assistant_text)
        chunk = f"## USER\n{safe_user}\n\n## ASSISTANT\n{safe_asst}\n\n"
        with self._active_draft_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(chunk)
            fh.flush()

    def approx_epoch_chars(self) -> int:
        return sum(len(str(m.get("content") or "")) for m in self.messages)

    async def _execute_tool(self, name: str, arguments_json: str) -> str:
        self.tool_calls_executed.append(name)
        try:
            raw_parsed: object = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return f"[Tool Error] Invalid JSON arguments: {exc}"
        if not isinstance(raw_parsed, dict):
            return "[Tool Error] Tool arguments must be a JSON object."
        args = cast(dict[str, Any], raw_parsed)

        if name == "read_wiki":
            rel_path = str(args.get("rel_path") or "")
            try:
                return self.wiki_reader.read_file(rel_path)
            except (PathTraversalError, FileNotFoundError) as exc:
                return f"[Tool Error] {exc}"

        if name == "search_log":
            query = str(args.get("query") or "")
            try:
                days = int(args.get("days", 30) or 30)
                limit = int(args.get("limit", 8) or 8)
            except (TypeError, ValueError) as exc:
                return f"[Tool Error] Invalid days/limit parameter: {exc}"
            hits = self.index_db.search(
                query,
                log_store=self.log_store,
                now=self.now(),
                days=max(1, days),
                limit=max(1, min(50, limit)),
            )
            if not hits:
                return "No matching PersonalLog entries found."
            for h in hits:
                self.taint.observe_trust(h.event.trust, f"search_log:{h.event.id}")
            lines = [
                f"- [{h.event.id} | {h.event.ts.isoformat(timespec='seconds')} | "
                f"{h.event.trust} | score={h.score:.3f}] {h.event.model_dump_json()}"
                for h in hits
            ]
            return "\n".join(lines)

        if name == "query_signals":
            try:
                days = max(1, min(3650, int(args.get("days", 7) or 7)))
                limit = max(1, min(50, int(args.get("limit", 15) or 15)))
            except (TypeError, ValueError) as exc:
                return f"[Tool Error] Invalid days/limit parameter: {exc}"
            sid = str(args.get("source_id") or "").strip() or None
            cat = str(args.get("category") or "").strip() or None
            q_str = str(args.get("query") or "").strip() or None
            raw_eval = args.get("only_eval", False)
            only_eval = (
                raw_eval.strip().lower() in ("true", "1", "yes")
                if isinstance(raw_eval, str)
                else bool(raw_eval)
            )
            route_f: Literal["evaluate"] | None = "evaluate" if only_eval else None
            since_dt = self.now() - timedelta(days=days)
            events = self.index_db.query_signals(
                log_store=self.log_store,
                source_id=sid,
                category=cat,
                route_action=route_f,
                query=q_str,
                since=since_dt,
                limit=limit,
            )
            if not events:
                return "No matching normalized Signals found."
            out_lines: list[str] = []
            for ev in events:
                self.taint.observe_trust(ev.trust, f"query_signals:{ev.id}")
                p = ev.payload
                if isinstance(p, ExternalEventPayload):
                    m_str = f" metrics={p.metrics}" if p.metrics else ""
                    out_lines.append(
                        f"- [{ev.id} | {ev.ts.isoformat(timespec='seconds')} | "
                        f"src={p.source_id or p.origin} | cat={p.category or '-'} | "
                        f"route={p.route_action or '-'} | trust={ev.trust}]{m_str} "
                        f"{p.title or ''}: {p.summary}"
                    )
            return "\n".join(out_lines)

        if name == "inspect_praxis_state":
            section = str(args.get("section") or "all").strip().lower()
            now = self.now()
            redact = self.log_store.redact_text
            blocks: list[str] = []

            def _safe_args(raw: dict[str, Any]) -> dict[str, Any]:
                out_a: dict[str, Any] = {}
                for k, v in raw.items():
                    if isinstance(v, str) and k.lower() in ("repo", "target_repo", "cwd", "path"):
                        out_a[k] = f"<repo:{redact(Path(v).name or 'repo')}>"
                    elif isinstance(v, str):
                        out_a[k] = redact(v)[:200]
                    else:
                        out_a[k] = v
                return out_a

            if section in ("all", "decisions"):
                if self.decision_recommender is None:
                    blocks.append("## Pending Decisions\n(DecisionRecommender not attached)")
                else:
                    focus_on = self.decision_recommender.boundary_store.is_focus_active(now=now)
                    cards = self.decision_recommender.decision_store.list_pending(now=now)
                    d_lines = [
                        f"## Pending Decisions (count={len(cards)}, "
                        f"focus_mode={'ON' if focus_on else 'OFF'})"
                    ]
                    for card in cards[:10]:
                        if card.tainted:
                            self.taint.mark_tainted(f"inspect_decision:{card.decision_id}")
                        taint_str = "TAINTED" if card.tainted else "clean"
                        opts_desc = "; ".join(
                            f"[{o.key}{'*' if o.recommended else ''}] {redact(o.label)} "
                            f"(action={o.action_kind}, args={_safe_args(o.action_args)})"
                            for o in card.options
                        )
                        d_lines.append(
                            f"- {card.decision_id} [{taint_str} | {card.urgency} | "
                            f"{card.necessity_trigger}] {redact(card.title)}\n"
                            f"  why_now: {redact(card.why_now)}\n"
                            f"  cost_of_inaction: {redact(card.cost_of_inaction)}\n"
                            f"  options: {opts_desc}"
                        )
                    blocks.append("\n".join(d_lines))

            if section in ("all", "approvals"):
                if self.approval_queue is None:
                    blocks.append("## Pending Approvals\n(ApprovalQueue not attached)")
                else:
                    tickets = self.approval_queue.list_pending(now=now)
                    a_lines = [f"## Pending Approvals (count={len(tickets)})"]
                    for t in tickets[:10]:
                        if t.tainted:
                            self.taint.mark_tainted(f"inspect_approval:{t.approval_id}")
                        a_lines.append(
                            f"- {t.approval_id} [{t.action_type} | "
                            f"{'TAINTED' if t.tainted else 'clean'}] {redact(t.reason)}"
                        )
                    blocks.append("\n".join(a_lines))

            if section in ("all", "worktrees"):
                paused_ids: set[str] = (
                    {cp.task_id for cp in self.worker_runner.checkpoint_store.load_all()}
                    if (
                        self.worker_runner is not None
                        and self.worker_runner.checkpoint_store is not None
                    )
                    else set()
                )
                wts = list_worktrees(
                    self.config.workers.worktrees_root,
                    paused_task_ids=paused_ids,
                )
                w_lines = [f"## Active Worktrees (count={len(wts)})"]
                for idx, w in enumerate(wts, start=1):
                    w_lines.append(
                        f"- [{idx}] {w.task_id} branch={w.branch_name} "
                        f"repo={redact(w.repo_root.name)} files={len(w.changed_files)} "
                        f"dirty={w.is_dirty} paused={w.is_paused}"
                    )
                blocks.append("\n".join(w_lines))

            return "\n\n".join(blocks)

        if name == "web_research":
            if self.worker_runner is None:
                return "[Tool Error] WorkerRunner is not attached; web_research unavailable."
            if self.taint.tainted:
                return (
                    "[Tool Error] Current epoch is already tainted by external/untrusted content; "
                    "autonomous web_research is blocked to prevent data exfiltration. "
                    "Ask the user to run `/web <query>` explicitly if further search is needed."
                )
            query = str(args.get("query") or "").strip()
            if not query:
                return "[Tool Error] query must not be empty."
            try:
                self.log_store.check_text_guard(query)
            except SensitiveDataBlockedError as exc:
                return f"[Tool Error] Blocked sensitive data in web_research query: {exc}"
            now = self.now()
            inv = WorkerInvocation(
                task_id=new_ulid(now),
                mode="detached",
                role_profile="roles/web-researcher.md",
                backend="inhouse_subagent",
                sandbox_profile="web_readonly",
                spec=query,
                budget=WorkerBudget(
                    est_tier="S",
                    soft_pause_sec=self.config.workers.soft_pause_sec.S,
                    hard_ceiling_usd=self.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=self.config.workers.hard_ceiling_sec,
                ),
            )
            try:
                ret = await self.worker_runner.run(inv, run_projector=False)
            except PraxisError as exc:
                return f"[Tool Error] {exc}"
            self.taint.mark_tainted(f"web_research:{ret.task_id}")
            return (
                f"[Web Research | trust=external_untrusted | task={ret.task_id} | "
                f"active={ret.active_sec:.1f}s]\n{ret.summary}"
            )

        if name == "delegate_readonly_worker":
            if self.worker_runner is None:
                return "[Tool Error] WorkerRunner is not attached."
            spec = str(args.get("spec") or "").strip()
            if not spec:
                return "[Tool Error] spec must not be empty."
            role = str(args.get("role") or "red-team").strip()
            raw_skills: object = args.get("skills")
            extra_skills = (
                [str(s).strip() for s in cast(list[object], raw_skills) if str(s).strip()]
                if isinstance(raw_skills, list)
                else []
            )
            repo_raw = str(args.get("repo") or "").strip()
            repo_path: Path | None = None
            if repo_raw:
                try:
                    repo_path = validate_worker_repo_path(
                        Path(repo_raw),
                        wiki_dir=self.config.paths.wiki_dir,
                        log_dir=self.config.paths.log_dir,
                        praxis_home=self.state_store.state_path.parent,
                        worktrees_root=self.config.workers.worktrees_root,
                    )
                except ValueError as exc:
                    return f"[Tool Error] Disallowed repo path {repo_raw!r}: {exc}"
            now = self.now()
            inv = WorkerInvocation(
                task_id=new_ulid(now),
                mode="detached",
                role_profile=role,
                extra_skills=extra_skills,
                backend="inhouse_subagent",
                sandbox_profile="tool_readonly",
                target_repo=repo_path,
                spec=spec,
                budget=WorkerBudget(
                    est_tier="S",
                    soft_pause_sec=self.config.workers.soft_pause_sec.S,
                    hard_ceiling_usd=self.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=self.config.workers.hard_ceiling_sec,
                ),
            )
            try:
                ret = await self.worker_runner.run(inv, run_projector=False)
            except PraxisError as exc:
                return f"[Tool Error] {exc}"
            if ret.trust == "external_untrusted":
                self.taint.mark_tainted(f"worker:{ret.task_id}")
            return (
                f"[Sub-Worker ({role}) | trust={ret.trust} | task={ret.task_id} | "
                f"active={ret.active_sec:.1f}s]\n{ret.summary}"
            )

        if name == "plan_worker_dispatch":
            if self.worker_runner is None:
                return "[Tool Error] WorkerRunner is not attached."
            spec = str(args.get("spec") or "").strip()
            if not spec:
                return "[Tool Error] spec must not be empty."
            repo_raw = str(args.get("repo") or "").strip()
            repo_path: Path | None = None
            if repo_raw:
                try:
                    repo_path = validate_worker_repo_path(
                        Path(repo_raw),
                        wiki_dir=self.config.paths.wiki_dir,
                        log_dir=self.config.paths.log_dir,
                        praxis_home=self.state_store.state_path.parent,
                        worktrees_root=self.config.workers.worktrees_root,
                    )
                except ValueError as exc:
                    return f"[Tool Error] Disallowed repo path {repo_raw!r}: {exc}"
            raw_ext: object = args.get("requested_external_skills")
            req_ext = (
                [str(s).strip() for s in cast(list[object], raw_ext) if str(s).strip()]
                if isinstance(raw_ext, list)
                else []
            )
            tier_raw = str(args.get("tier") or "M").upper()
            tier_val: SizeTier = (
                "S" if tier_raw == "S" else ("L" if tier_raw == "L" else "M")
            )
            try:
                plan = build_dispatch_plan(
                    config=self.config,
                    spaces_cfg=self.worker_runner.spaces_config,
                    registry=self.worker_runner.backend_registry,
                    roles_dir=self.worker_runner.roles_dir,
                    skills_dir=self.worker_runner.skills_dir,
                    spec=spec,
                    nominated_space=str(args.get("space") or "").strip() or None,
                    repo=repo_path,
                    backend=str(args.get("backend") or "").strip() or None,
                    role_profile=str(args.get("role") or "").strip() or None,
                    requested_external_skills=req_ext,
                    est_tier=tier_val,
                    rationale=str(args.get("rationale") or "").strip(),
                )
            except (PraxisError, ValueError) as exc:
                return f"[Tool Error] {exc}"
            self.pending_dispatch_plan = plan
            return (
                "[DispatchPlan Prepared — Awaiting Deterministic Owner Confirmation]\n"
                f"space={plan.target_space or 'default'} backend={plan.backend} "
                f"role={plan.role_profile} repo={plan.target_repo} "
                f"skills={plan.skills} elevation={plan.elevation_required_skills}\n"
                "请向用户简要说明此派发方案；交互层将在本轮结束后直接弹出确定性 [y/N] 确认。"
            )

        return f"[Tool Error] Unknown tool: {name}"

    async def send_user_message(
        self,
        text: str,
        *,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
    ) -> str:
        """Process one user turn with streaming, parallel tools, and barge-in state preservation."""
        self.messages.append({"role": "user", "content": text})
        self.user_turns_in_epoch += 1
        self.last_turn_at = self.now()
        partial_chunks: list[str] = []

        def _capture_text(delta: str) -> None:
            if delta:
                partial_chunks.append(delta)
            if on_text_delta is not None:
                on_text_delta(delta)

        try:
            for _ in range(MAX_TOOL_ROUNDS_PER_TURN):
                partial_chunks.clear()
                turn = await self.llm_client.chat_turn(
                    messages=self.messages,
                    tools=self.active_tools(),
                    temperature=0.3,
                    on_text_delta=_capture_text if on_text_delta is not None else None,
                    on_reasoning_delta=on_reasoning_delta,
                )
                if not turn.tool_calls:
                    self.messages.append({"role": "assistant", "content": turn.content})
                    self._append_draft_turn(text, turn.content)
                    return turn.content

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": turn.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments_json},
                        }
                        for tc in turn.tool_calls
                    ],
                }
                self.messages.append(assistant_msg)
                for tc in turn.tool_calls:
                    if on_tool_call:
                        on_tool_call(tc.name, tc.arguments_json)

                if len(turn.tool_calls) > 1:
                    results = await asyncio.gather(
                        *[self._execute_tool(tc.name, tc.arguments_json) for tc in turn.tool_calls]
                    )
                else:
                    results = [
                        await self._execute_tool(
                            turn.tool_calls[0].name, turn.tool_calls[0].arguments_json
                        )
                    ]

                for tc, result_text in zip(turn.tool_calls, results, strict=True):
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_text,
                        }
                    )
        except asyncio.CancelledError:
            # Barge-in preservation: keep valid user/assistant alternation + partial streamed reply
            partial_text = "".join(partial_chunks).strip()
            interrupted_body = (
                f"{partial_text}\n\n[已由用户打断]" if partial_text else "[已由用户打断]"
            )
            # Strip any trailing assistant tool_calls frame that never got tool responses
            if self.messages and self.messages[-1].get("tool_calls"):
                self.messages.pop()
            self.messages.append({"role": "assistant", "content": interrupted_body})
            with contextlib.suppress(Exception):
                self._append_draft_turn(text, interrupted_body)
            raise

        fallback = "[Praxis] 工具调用达到单轮上限，已停止继续展开。请补充指令。"
        self.messages.append({"role": "assistant", "content": fallback})
        self._append_draft_turn(text, fallback)
        return fallback

    def render_epoch_transcript(self, now: datetime) -> str:
        """Render current uncommitted Epoch turns as Markdown (for /learn or flush)."""
        return self._render_transcript_md(now)

    def _render_transcript_md(self, now: datetime) -> str:
        lines = [f"# Praxis Transcript ({now.isoformat(timespec='seconds')})", ""]
        start_idx = max(1, self._epoch_new_turn_start_idx)
        for msg in self.messages[start_idx:]:
            role = str(msg.get("role", "unknown")).upper()
            content = str(msg.get("content") or "").strip()
            if not content:
                continue
            lines.append(f"## {role}")
            lines.append(content)
            lines.append("")
        return "\n".join(lines)

    def _extract_overlap_tail(self) -> list[dict[str, Any]]:
        clean_turns = [
            {"role": m["role"], "content": m["content"]}
            for m in self.messages[1:]
            if m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str)
            and m["content"].strip()
            and not m.get("tool_calls")
        ]
        return clean_turns[-(OVERLAP_TAIL_TURNS * 2) :]

    def recent_history_snapshot(
        self,
        *,
        max_messages: int = 40,
    ) -> tuple[
        list[tuple[Literal["user", "assistant"], str]],
        tuple[str, datetime, str, list[str]] | None,
    ]:
        """Return recent clean user/assistant turns plus latest archived epoch_digest summary."""
        items: list[tuple[Literal["user", "assistant"], str]] = []
        for m in self.messages[1:]:
            role = m.get("role")
            content = m.get("content")
            if (
                role in ("user", "assistant")
                and isinstance(content, str)
                and content.strip()
                and not m.get("tool_calls")
            ):
                typed_role: Literal["user", "assistant"] = (
                    "user" if role == "user" else "assistant"
                )
                items.append((typed_role, content[:16_000]))
        if max_messages > 0 and len(items) > max_messages:
            items = items[-max_messages:]

        latest_digest: tuple[str, datetime, str, list[str]] | None = None
        try:
            events_dir = self.log_store.events_dir
            if events_dir.exists():
                shards = sorted(
                    (
                        p
                        for p in events_dir.iterdir()
                        if p.is_file() and p.suffix == ".jsonl" and len(p.stem) == 7
                    ),
                    key=lambda p: p.name,
                    reverse=True,
                )[:2]
                for shard in shards:
                    lines = shard.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                    for raw_line in reversed(lines):
                        stripped = raw_line.strip()
                        if '"epoch_digest"' not in stripped:
                            continue
                        try:
                            ev = LogEvent.model_validate_json(stripped)
                        except Exception:
                            continue
                        if ev.kind == "epoch_digest" and isinstance(
                            ev.payload, EpochDigestPayload
                        ):
                            latest_digest = (
                                ev.id,
                                ev.ts,
                                ev.payload.summary,
                                list(ev.payload.decisions),
                            )
                            break
                    if latest_digest is not None:
                        break
        except Exception:
            latest_digest = None

        return items, latest_digest

    async def flush_epoch(self, *, rotate: bool) -> FlushResult:
        """Settle current Epoch safely: digest -> transcript+WAL -> cleanup draft -> project L1."""
        if self.user_turns_in_epoch == 0:
            return FlushResult(settled=False)

        now = self.now()
        ulid_str = new_ulid(now)
        date_str = now.astimezone(self.config.timezone.zoneinfo()).strftime("%Y-%m-%d")
        transcript_md = self._render_transcript_md(now)

        # 1. Generate digest BEFORE touching draft or WAL (crash/LLM error keeps draft intact)
        digest_res = await self.llm_client.complete_json(
            system_prompt=EPOCH_DIGEST_SYSTEM_PROMPT,
            user_prompt=transcript_md,
            response_model=_EpochDigestDraft,
            temperature=0.0,
        )

        # 2. Commit formal transcript + WAL event (preserve taint trust level!)
        final_name = f"{date_str}_{ulid_str}.md"
        transcript_ref = self.log_store.write_transcript(final_name, transcript_md)
        digest_trust: TrustLevel = "external_untrusted" if self.taint.tainted else "derived"
        digest_event = LogEvent(
            id=ulid_str,
            ts=now,
            kind="epoch_digest",
            trust=digest_trust,
            payload=EpochDigestPayload(
                summary=digest_res.parsed.summary,
                decisions=digest_res.parsed.decisions,
                transcript_ref=transcript_ref,
            ),
        )
        self.log_store.append(digest_event, force=True)
        self.index_db.upsert(digest_event)

        # 3. Mark epoch committed & remove crash draft BEFORE projection (prevents duplicate WAL)
        was_tainted = self.taint.tainted
        if self._active_draft_path is not None:
            self._active_draft_path.unlink(missing_ok=True)
            self._active_draft_path = None
        overlap = [] if (not rotate or was_tainted) else self._extract_overlap_tail()
        self.user_turns_in_epoch = 0
        self.last_turn_at = None
        self._epoch_new_turn_start_idx = len(self.messages)

        # 4. Run incremental projection (idempotent if retried later)
        proj_summary = await self.projector.project_incremental(now=now, dry_run=False)
        if rotate:
            self.start_new_epoch(overlap_messages=overlap)

        return FlushResult(
            settled=True,
            transcript_ref=transcript_ref,
            digest_event_id=digest_event.id,
            projected_events=proj_summary.events_consumed,
        )


def print_approvals_table(
    console: Console,
    tickets: Sequence[ApprovalTicket],
    *,
    now: datetime,
    title: str = "Pending Approvals",
) -> None:
    if not tickets:
        console.print("[dim]当前没有待审票据。[/dim]")
        return
    table = Table(title=title)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Action", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Taint", no_wrap=True)
    table.add_column("TTL", justify="right", no_wrap=True)
    table.add_column("Reason")
    for t in tickets:
        taint_badge = "[bold red]TAINTED[/bold red]" if t.tainted else "[green]clean[/green]"
        rem_sec = int((t.expires_at - now).total_seconds())
        if t.status != "pending":
            ttl_str = "-"
        elif rem_sec <= 0:
            ttl_str = "[red]expired[/red]"
        else:
            hours, rem = divmod(rem_sec, 3600)
            mins = rem // 60
            ttl_str = f"{hours}h{mins:02d}m"
        table.add_row(
            t.approval_id,
            t.action_type,
            t.status,
            taint_badge,
            ttl_str,
            escape_markup(t.reason),
        )
    console.print(table)


def print_ticket_detail(console: Console, ticket: ApprovalTicket) -> None:
    taint_label = "[bold red]TAINTED[/bold red]" if ticket.tainted else "[green]clean[/green]"
    header = (
        f"[bold]ID:[/bold] {ticket.approval_id}  |  "
        f"[bold]Action:[/bold] {ticket.action_type}  |  "
        f"[bold]Status:[/bold] {ticket.status}  |  "
        f"[bold]Taint:[/bold] {taint_label}\n"
        f"[bold]Expires:[/bold] {ticket.expires_at.isoformat(timespec='seconds')}  |  "
        f"[bold]Hash:[/bold] {ticket.payload_hash[:23]}...\n"
        f"[bold]Reason:[/bold] {escape_markup(ticket.reason)}"
    )
    console.print(Panel(header, title="Approval Ticket"))
    console.print(ticket.preview, markup=False)


def print_distill_result(console: Console, res: DistillResult, *, now: datetime) -> None:
    taint_str = "[bold red]TAINTED[/bold red]" if res.tainted else "[green]clean[/green]"
    console.print(
        f"events={res.events_scanned} candidates={res.candidates_scanned} "
        f"wiki_read={len(res.wiki_files_read)} tickets={len(res.tickets_created)} "
        f"conflicts={len(res.belief_conflicts)} taint={taint_str}"
    )
    if res.nothing_to_distill_reason:
        console.print(f"[dim]{res.nothing_to_distill_reason}[/dim]")
    if res.belief_conflicts:
        console.print("\n[bold yellow]Belief Conflicts Detected:[/bold yellow]")
        for c in res.belief_conflicts:
            console.print(
                f"  - [cyan]{c.wiki_rel_path}[/cyan] (log={c.new_evidence_log_id}): "
                f"{c.conflict_explanation} -> {c.suggested_direction}"
            )
    if res.tickets_created:
        print_approvals_table(
            console,
            res.tickets_created,
            now=now,
            title="Enqueued Distill Approvals",
        )
        console.print(
            "[dim]使用 `/approvals <id>` 看 Diff，"
            "`/revise <id> <批注>` 让 Agent 按意见重改，"
            "`/approve <id>` 放行落盘，`/reject <id> [理由]` 拒收。[/dim]"
        )
    for warn in res.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warn}")


def print_startup_banner(engine: ChatEngine, console: Console) -> None:
    """Print interactive welcome banner plus any pending approval tickets at startup."""
    pending: list[ApprovalTicket] = []
    if engine.approval_queue is not None:
        pending = engine.approval_queue.list_pending(now=engine.now())

    if pending:
        has_tainted = any(t.tainted for t in pending)
        taint_note = " [bold red](含 TAINTED)[/bold red]" if has_tainted else ""
        pending_line = (
            f"\n[bold yellow]待审票据: {len(pending)} 张[/bold yellow]{taint_note}"
            "（[bold]/approvals <id>[/bold] 看 Diff | "
            "[bold]/revise <id> <批注>[/bold] 批注重写 | "
            "[bold]/approve <id>[/bold] 放行 | "
            "[bold]/reject <id> [理由][/bold]）"
        )
    else:
        pending_line = "\n[dim]待审票据: 0[/dim]"

    focus_badge = ""
    if (
        engine.decision_recommender is not None
        and engine.decision_recommender.boundary_store.is_focus_active(now=engine.now())
    ):
        focus_badge = "  |  [bold magenta]专注免打扰 (DND ON)[/bold magenta]"

    model_badge = ""
    if engine.model_router is not None:
        model_label = escape_markup(engine.model_router.active_summary())
        model_badge = f"  |  [bold cyan]模型:[/bold cyan] {model_label}"

    console.print(
        Panel.fit(
            "Praxis 主交互流（审批门 + 双态 Worker + 隔离联网）已就绪\n"
            "记忆: [bold]/status[/bold] | [bold]/sync[/bold] | [bold]/signals[/bold] | "
            "[bold]/distill[/bold] | [bold]/learn [id][/bold] | "
            "[bold]/rebuild-l1[/bold] | [bold]/flush[/bold]\n"
            "决策: [bold]/decisions [run][/bold] | [bold]/choose <id> <选项>[/bold] | "
            "[bold]/dnd [on|off][/bold]\n"
            "通道: [bold]/targets[/bold] | [bold]/focus <序号|前缀|main>[/bold] | "
            "[bold]/attach-file <路径|URL>[/bold] | [bold]/cancel [id][/bold] | "
            "[bold]/model [名称|角色=名称][/bold]\n"
            "审批: [bold]/approvals[/bold] | [bold]/revise <id> <批注>[/bold] | "
            "[bold]/approve <id>[/bold] | [bold]/reject <id>[/bold]\n"
            "执行: [bold]/dispatch <任务>[/bold] | [bold]/web <query>[/bold] | "
            "[bold]/red-team <目标>[/bold] | [bold]/roles[/bold] | [bold]/skills[/bold] | "
            "[bold]/backends[/bold] | [bold]/spaces[/bold] | [bold]/worktrees[/bold] | "
            "[bold]/diff[/bold] | [bold]/followup[/bold] | [bold]/merge[/bold] | "
            "[bold]/resume <task>[/bold] | [bold]/host <script>[/bold] | [bold]/exit[/bold]"
            f"{pending_line}{focus_badge}{model_badge}",
            title="Praxis",
        )
    )
    if pending:
        print_approvals_table(console, pending, now=engine.now(), title="Pending Approvals")
    if engine.decision_recommender is not None:
        pending_decisions = engine.decision_recommender.decision_store.list_pending(
            now=engine.now()
        )
        if pending_decisions:
            console.print(
                "[bold magenta]主动决策推荐（有用 × 必要，输入 `/choose <id> <选项>` 拍板）:"
                "[/bold magenta]"
            )
            for card in pending_decisions[:3]:
                taint_tag = " [bold red][TAINTED][/bold red]" if card.tainted else ""
                opts_str = " | ".join(
                    f"[bold]{escape_markup(o.key)}[/bold]: {escape_markup(o.label)}"
                    + (" *" if o.recommended else "")
                    for o in card.options
                )
                console.print(
                    f"  - [cyan]{card.decision_id}[/cyan]{taint_tag} "
                    f"[bold]{escape_markup(card.title)}[/bold]\n"
                    f"    原因: {escape_markup(card.why_now)}\n"
                    f"    选项: {opts_str} | defer / dismiss / mute"
                )
    if engine.skill_curator is not None:
        recent_auto = list_recent_auto_evolutions(
            engine.skill_curator.skills_dir,
            now=engine.now(),
            days=7,
            limit=5,
        )
        if recent_auto:
            console.print("[bold cyan]近期自治技能演进（无需审批，随时可一键回滚）:[/bold cyan]")
            for entry in recent_auto:
                console.print(
                    f"  - [green][auto {entry.action}][/green] {escape_markup(entry.skill_name)} "
                    f"({escape_markup(entry.note)}) "
                    f"[dim]回滚: praxis skill rollback {entry.entry_id}[/dim]"
                )


KNOWN_SLASH_COMMANDS_HINT = (
    "/status, /sync [source], /signals [--source S] [--category C] [--only-eval] [--days N], "
    "/decisions [run], /choose <decision_id> <choice> [note], /dnd [on|off] [mins], "
    "/targets, /focus <idx|prefix|main>, /attach-file <path|url|clear>, /cancel [task_id], "
    "/model [name|role=name], "
    "/distill [days], /learn [task_id] [hint], /rebuild-l1 [days] [apply], "
    "/approvals [id], /revise <id> <instruction>, /approve <id>, /reject <id> [reason], "
    "/roles, /skills, /backends, /spaces, /dispatch <spec>, "
    "/worktrees, /diff <id>, /followup <id> <spec>, /merge <id>, "
    "/web <query>, /red-team <target>, "
    "/run <backend> <repo> [--role R] [--skill S] <spec>, "
    "/attach <backend> <repo> [--role R] [--skill S] [spec], /resume <task_id>, "
    "/host <script> [k=v ...], /flush, /help, /exit"
)


def parse_external_worker_chat_args(
    raw: str,
) -> tuple[str, str, str | None, list[str], str]:
    """Parse `<backend> <repo> [--role R] [--skill S] [spec...]` keeping Windows paths intact."""
    role: str | None = None
    skills: list[str] = []
    positional: list[str] = []
    rest = raw.strip()
    while rest:
        parts = rest.split(maxsplit=1)
        tok = parts[0]
        tail = parts[1].strip() if len(parts) > 1 else ""
        if tok == "--role":
            if not tail:
                raise ValueError("--role 需要指定角色名。")
            v_parts = tail.split(maxsplit=1)
            role = v_parts[0]
            rest = v_parts[1].strip() if len(v_parts) > 1 else ""
            continue
        if tok == "--skill":
            if not tail:
                raise ValueError("--skill 需要指定技能名。")
            v_parts = tail.split(maxsplit=1)
            skills.append(v_parts[0])
            rest = v_parts[1].strip() if len(v_parts) > 1 else ""
            continue
        if len(positional) < 2:
            positional.append(tok)
            rest = tail
            continue
        break
    if len(positional) < 2:
        raise ValueError("参数不足，需要 `<backend> <repo_path> [--role R] [--skill S] [spec]`。")
    return positional[0], positional[1], role, skills, rest


async def handle_chat_worker_command(
    engine: ChatEngine,
    console: Console,
    user_input: str,
) -> bool:
    """Handle M4 Worker, Role/Skill, Web Research, Host Script, and calibration slash commands."""
    cmd, _, arg_rest = user_input.partition(" ")
    arg_rest = arg_rest.strip()
    worker_cmds = frozenset(
        {
            "/rebuild-l1",
            "/learn",
            "/sync",
            "/signals",
            "/decisions",
            "/choose",
            "/dnd",
            "/roles",
            "/skills",
            "/backends",
            "/spaces",
            "/dispatch",
            "/worktrees",
            "/diff",
            "/followup",
            "/merge",
            "/web",
            "/red-team",
            "/run",
            "/attach",
            "/resume",
            "/host",
        }
    )
    if cmd not in worker_cmds:
        return False

    now = engine.now()

    if cmd == "/rebuild-l1":
        tokens = arg_rest.split()
        days = 14
        apply_flag = False
        for tok in tokens:
            if tok == "apply":
                apply_flag = True
            else:
                try:
                    days = int(tok)
                    if days < 1:
                        raise ValueError("days must be >= 1")
                except ValueError:
                    console.print("[yellow]用法: /rebuild-l1 [days>=1] [apply][/yellow]")
                    return True
        status = Status(f"[dim]正在重放近 {days} 天 PersonalLog 校准 L1...[/dim]", console=console)
        status.start()
        try:
            res = await engine.projector.rebuild_l1(now=now, days=days, apply=apply_flag)
        except Exception as exc:
            console.print(f"[red]校准失败: {exc}[/red]")
            return True
        finally:
            status.stop()
        console.print(
            f"Replayed {res.events_replayed} events ({days}d) | "
            f"diffs={len(res.diffs)} | applied={res.applied}"
        )
        for d in res.diffs:
            console.print(f"  [{d.change.upper()}] {d.slot}.{d.item_id}: {d.detail}")
        if not apply_flag and res.diffs:
            console.print("[dim]预览模式未写盘；确认无误请执行 `/rebuild-l1 apply`。[/dim]")
        return True

    if cmd == "/learn":
        if engine.skill_curator is None:
            console.print("[yellow]当前会话未挂载 SkillCurator。[/yellow]")
            return True
        tid: str | None = None
        hint_text: str | None = None
        if arg_rest:
            parts = arg_rest.split(maxsplit=1)
            if ULID_RE.match(parts[0]):
                tid = parts[0]
                hint_text = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
            else:
                hint_text = arg_rest
        transcript_md = (
            engine.render_epoch_transcript(now)
            if tid is None and engine.user_turns_in_epoch > 0
            else None
        )
        status = Status("[dim]正在提炼分域 Skill 并按三层策略分流...[/dim]", console=console)
        status.start()
        try:
            learn_res = await engine.skill_curator.learn(
                now=now,
                task_id=tid,
                hint=hint_text,
                transcript_text=transcript_md,
                caller_tainted=engine.taint.tainted,
            )
        except Exception as exc:
            console.print(f"[red]Skill 提炼失败 ({type(exc).__name__}): {exc}[/red]")
            return True
        finally:
            status.stop()
        if learn_res.outcome == "skipped":
            console.print(f"[dim]{learn_res.summary or '未提炼出值得沉淀的新 Skill。'}[/dim]")
            return True
        if learn_res.outcome == "auto_applied" and learn_res.ledger_entry is not None:
            console.print(
                f"[green]已自治落盘（Tier 1 局部试用态）:[/green] "
                f"{learn_res.skill_name} ({learn_res.scope})\n"
                f"[dim]{learn_res.summary}[/dim]"
            )
            return True
        assert learn_res.ticket is not None
        console.print(
            f"[yellow]已入队 Tier-2 Skill 审批票据:[/yellow] {learn_res.ticket.approval_id}"
        )
        print_ticket_detail(console, learn_res.ticket)
        console.print(
            f"[dim]执行 `/revise {learn_res.ticket.approval_id} <批注>` 修订，或 "
            f"`/approve {learn_res.ticket.approval_id}` 放行落盘。[/dim]"
        )
        return True

    if cmd == "/sync":
        if engine.source_pipeline is None:
            console.print("[yellow]当前会话未挂载 SourcePipeline。[/yellow]")
            return True
        target_sid = arg_rest.split()[0] if arg_rest else None
        status = Status("[dim]正在同步信息源并执行前置降噪...[/dim]", console=console)
        status.start()
        try:
            report = await engine.source_pipeline.sync_all(now=now, source_id=target_sid)
        except Exception as exc:
            console.print(f"[red]信息源同步失败: {exc}[/red]")
            return True
        finally:
            status.stop()
        console.print(
            f"[green]同步完成:[/green] inbox={report.inbox_processed} "
            f"(failed={report.inbox_failed}) | evaluate={report.total_evaluated} "
            f"log_only={report.total_logged_only} dropped={report.total_dropped} "
            f"dup={report.total_duplicates}"
        )
        for s in report.source_summaries:
            if s.error:
                console.print(
                    f"  [yellow]{escape_markup(s.source_id)} ({s.adapter}) error:[/yellow] "
                    f"{escape_markup(s.error)}"
                )
        return True

    if cmd == "/signals":
        tokens = arg_rest.split()
        sid_f: str | None = None
        cat_f: str | None = None
        only_eval = False
        days_f = 7
        q_tokens: list[str] = []
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--source":
                if idx + 1 >= len(tokens):
                    console.print("[yellow]用法: /signals --source <source_id>[/yellow]")
                    return True
                sid_f = tokens[idx + 1]
                idx += 2
            elif tok == "--category":
                if idx + 1 >= len(tokens):
                    console.print("[yellow]用法: /signals --category <category>[/yellow]")
                    return True
                cat_f = tokens[idx + 1]
                idx += 2
            elif tok == "--only-eval":
                only_eval = True
                idx += 1
            elif tok == "--days":
                if idx + 1 >= len(tokens):
                    console.print("[yellow]用法: /signals --days <1..3650>[/yellow]")
                    return True
                try:
                    days_f = max(1, min(3650, int(tokens[idx + 1])))
                except ValueError:
                    console.print(
                        f"[yellow]无效天数 {escape_markup(tokens[idx + 1])}，"
                        "用法: /signals --days <整数>[/yellow]"
                    )
                    return True
                idx += 2
            else:
                q_tokens.append(tok)
                idx += 1
        try:
            events = engine.index_db.query_signals(
                log_store=engine.log_store,
                source_id=sid_f,
                category=cat_f,
                route_action="evaluate" if only_eval else None,
                query=" ".join(q_tokens) or None,
                since=now - timedelta(days=days_f),
                limit=20,
            )
        except (PraxisError, ValueError, OSError) as exc:
            console.print(f"[red]信号查询失败: {escape_markup(str(exc))}[/red]")
            return True
        if not events:
            console.print("[dim]未命中任何统一信号。[/dim]")
            return True
        table = Table(title=f"Normalized Signals (last {days_f}d)")
        table.add_column("Time", no_wrap=True)
        table.add_column("Source", style="cyan", no_wrap=True)
        table.add_column("Route", style="yellow", no_wrap=True)
        table.add_column("Trust", no_wrap=True)
        table.add_column("Summary")
        for ev in events:
            p = ev.payload
            if isinstance(p, ExternalEventPayload):
                trust_short = "ext" if ev.trust == "external_untrusted" else ev.trust
                cat_safe = escape_markup(p.category or "-")
                text_safe = escape_markup((p.title or p.summary)[:90])
                table.add_row(
                    ev.ts.strftime("%m-%d %H:%M"),
                    escape_markup(p.source_id or p.origin),
                    p.route_action or "-",
                    trust_short,
                    f"[{cat_safe}] {text_safe}",
                )
        console.print(table)
        return True

    if cmd == "/decisions":
        if engine.decision_recommender is None:
            console.print("[yellow]当前会话未挂载 DecisionRecommender。[/yellow]")
            return True
        if arg_rest.strip().lower() in ("run", "refresh"):
            status = Status("[dim]正在执行跨源「必要 × 有用」决策推演...[/dim]", console=console)
            status.start()
            try:
                rec = await engine.decision_recommender.recommend(now=now)
            except Exception as exc:
                console.print(f"[red]决策推演失败: {escape_markup(str(exc))}[/red]")
                return True
            finally:
                status.stop()
            if rec.skipped_reason:
                console.print(f"[dim]{escape_markup(rec.skipped_reason)}[/dim]")
        pending_cards = engine.decision_recommender.decision_store.list_pending(now=now)
        if not pending_cards:
            console.print("[dim]当前没有需要你拍板的主动决策推荐。[/dim]")
            return True
        for card in pending_cards:
            taint_tag = " [bold red][TAINTED][/bold red]" if card.tainted else ""
            lines = [
                f"[bold]{escape_markup(card.title)}[/bold]{taint_tag} "
                f"({card.necessity_trigger}, urgency={card.urgency})",
                f"原因: {escape_markup(card.why_now)}",
                f"不作为代价: {escape_markup(card.cost_of_inaction)}",
                "选项:",
            ]
            for opt in card.options:
                rec_mark = " [green](推荐)[/green]" if opt.recommended else ""
                lines.append(
                    f"  \\[{escape_markup(opt.key)}]{rec_mark} {escape_markup(opt.label)} "
                    f"— {escape_markup(opt.consequence)}"
                )
            lines.append(
                f"[dim]拍板: `/choose {card.decision_id} <选项|defer|dismiss|mute> [备注]`[/dim]"
            )
            console.print(Panel("\n".join(lines), title=f"Decision {card.decision_id}"))
        return True

    if cmd == "/choose":
        if engine.decision_executor is None:
            console.print("[yellow]当前会话未挂载 DecisionExecutor。[/yellow]")
            return True
        parts = arg_rest.split(maxsplit=2)
        if len(parts) < 2:
            console.print(
                "[yellow]用法: /choose <decision_id> <A|B|defer|dismiss|mute> [note][/yellow]"
            )
            return True
        did, choice_tok = parts[0], parts[1]
        note_text = parts[2].strip() if len(parts) > 2 and parts[2].strip() else None
        try:
            exec_res = engine.decision_executor.respond(
                did,
                choice_tok,
                now=now,
                note=note_text,
                spaces_cfg=(
                    engine.worker_runner.spaces_config if engine.worker_runner is not None else None
                ),
                backend_registry=(
                    engine.worker_runner.backend_registry
                    if engine.worker_runner is not None
                    else None
                ),
                commit_dispatch=False,
            )
        except (PraxisError, ValueError) as exc:
            console.print(f"[red]决策执行失败: {escape_markup(str(exc))}[/red]")
            return True
        if exec_res.dispatch_plan is not None:

            async def _choose_jit_prompt(ticket: ApprovalTicket) -> bool:
                print_ticket_detail(console, ticket)
                try:
                    ans = console.input(
                        "[bold yellow]批准本次 JIT 临时提权? [y/N]: [/bold yellow]"
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    if engine.approval_queue is not None:
                        engine.approval_queue.reject(
                            ticket.approval_id, reason="Interrupted in chat", now=engine.now()
                        )
                    return False
                if ans.lower() not in ("y", "yes"):
                    if engine.approval_queue is not None:
                        engine.approval_queue.reject(
                            ticket.approval_id, reason="Denied in chat", now=engine.now()
                        )
                    return False
                if engine.approval_queue is None:
                    return False
                engine.approval_queue.approve(ticket.approval_id, now=engine.now())
                return True

            confirmed = await confirm_and_execute_dispatch_plan(
                engine,
                console,
                exec_res.dispatch_plan,
                on_jit_escalate=_choose_jit_prompt,
            )
            if confirmed:
                engine.decision_executor.commit_accepted(
                    did,
                    choice_tok,
                    now=engine.now(),
                    note=note_text,
                    detail=exec_res.detail,
                )
                if exec_res.card.tainted:
                    engine.taint.mark_tainted(f"decision:{exec_res.card.decision_id}")
            else:
                console.print("[dim]决策卡片仍保留为 pending，可随时重新 /choose。[/dim]")
            return True

        console.print(f"[green]{exec_res.outcome}:[/green] {escape_markup(exec_res.detail)}")
        if exec_res.outcome == "executed":
            if exec_res.card.tainted:
                engine.taint.mark_tainted(f"decision:{exec_res.card.decision_id}")
            chosen_key = (exec_res.card.chosen_option or "").upper()
            chosen_opt = next(
                (o for o in exec_res.card.options if o.key.upper() == chosen_key),
                None,
            )
            if chosen_opt is not None and chosen_opt.action_kind == "update_l1":
                try:
                    await engine.projector.project_incremental(now=now, dry_run=False)
                except Exception as exc:
                    console.print(
                        "[yellow]决策已记入 WAL，但实时 L1 投影跳过: "
                        f"{escape_markup(str(exc))}[/yellow]"
                    )
        return True

    if cmd == "/dnd":
        if engine.decision_recommender is None:
            console.print("[yellow]当前会话未挂载 DecisionBoundaryStore。[/yellow]")
            return True
        bstore = engine.decision_recommender.boundary_store
        toks = arg_rest.split()
        if not toks:
            active = bstore.is_focus_active(now=now)
            console.print(f"[cyan]专注免打扰模式 (focus_mode):[/cyan] {'ON' if active else 'OFF'}")
            return True
        flag = toks[0].lower()
        if flag not in ("on", "off"):
            console.print("[yellow]用法: /dnd [on|off] [minutes][/yellow]")
            return True
        mins: int | None = None
        if flag == "on" and len(toks) > 1:
            try:
                mins = max(1, min(1440, int(toks[1])))
            except ValueError:
                console.print("[yellow]分钟数必须为整数，例如 `/dnd on 90`[/yellow]")
                return True
        st = bstore.set_focus_mode(flag == "on", now=now, duration_minutes=mins)
        until_str = f" (至 {st.focus_until.strftime('%H:%M')})" if st.focus_until else ""
        console.print(
            f"[green]专注免打扰模式已{'开启' if st.focus_mode else '关闭'}[/green]{until_str}"
        )
        return True

    if cmd == "/host":
        if engine.host_sandbox is None:
            console.print("[yellow]当前会话未挂载 host_gated 沙箱。[/yellow]")
            return True
        tokens = arg_rest.split()
        if not tokens:
            console.print("[yellow]用法: /host <script_name> [key=value ...][/yellow]")
            return True
        script_name = tokens[0]
        kv_args: dict[str, str] = {}
        for tok in tokens[1:]:
            if "=" not in tok:
                console.print(f"[yellow]参数格式错误 {tok!r}，应为 key=value[/yellow]")
                return True
            k, v = tok.split("=", 1)
            kv_args[k] = v
        try:
            out = engine.host_sandbox.invoke(
                script_name=script_name,
                args=kv_args,
                cwd=Path.cwd(),
                taint=engine.taint,
                now=now,
            )
            if isinstance(out, ApprovalTicket):
                console.print(
                    f"[yellow]高危宿主机脚本已拦截入审批队列:[/yellow] {out.approval_id}\n"
                    f"[dim]{out.preview}[/dim]\n"
                    f"确认后执行 `/approve {out.approval_id}`。"
                )
            else:
                console.print(f"[green]执行完成:[/green] {out}")
        except (PraxisError, ValueError, OSError) as exc:
            console.print(f"[red]宿主机脚本调用失败: {exc}[/red]")
        return True

    runner = engine.worker_runner
    if runner is None:
        console.print("[yellow]当前会话未挂载 WorkerRunner。[/yellow]")
        return True

    active_status: list[Status | None] = [None]

    async def _interactive_jit_prompt(ticket: ApprovalTicket) -> bool:
        if active_status[0] is not None:
            active_status[0].stop()
        print_ticket_detail(console, ticket)
        try:
            ans = console.input("[bold yellow]批准本次 JIT 临时提权? [y/N]: [/bold yellow]").strip()
        except (EOFError, KeyboardInterrupt):
            if engine.approval_queue is not None:
                engine.approval_queue.reject(
                    ticket.approval_id, reason="Interrupted in chat", now=engine.now()
                )
            return False
        if ans.lower() not in ("y", "yes"):
            if engine.approval_queue is not None:
                engine.approval_queue.reject(
                    ticket.approval_id, reason="Denied in chat", now=engine.now()
                )
            return False
        if engine.approval_queue is None:
            return False
        engine.approval_queue.approve(ticket.approval_id, now=engine.now())
        if active_status[0] is not None:
            active_status[0].start()
        return True

    try:
        if cmd == "/roles":
            roles = list_available_roles(runner.roles_dir)
            table = Table(title="Unified Worker Roles")
            table.add_column("Role", style="bold cyan")
            table.add_column("Skills", style="green")
            table.add_column("Description")
            for r in roles:
                table.add_row(r.name, ", ".join(r.skills) or "-", r.description)
            console.print(table)
            return True

        if cmd == "/skills":
            skills = list_available_skills(runner.skills_dir)
            table = Table(title="Unified Worker Skills")
            table.add_column("Skill", style="bold cyan")
            table.add_column("Scope", style="green")
            table.add_column("Prov", style="dim")
            table.add_column("Flags", style="yellow")
            table.add_column("Description")
            for s in skills:
                flags: list[str] = []
                if s.status == "trial":
                    flags.append("trial")
                if s.pinned:
                    flags.append("pin")
                if s.locked:
                    flags.append("lock")
                if s.contains_private_data:
                    flags.append("priv")
                table.add_row(s.name, s.scope, s.provenance, ",".join(flags) or "-", s.description)
            console.print(table)
            return True

        if cmd == "/backends":
            table = Table(title="External Worker Backends")
            table.add_column("Backend", style="bold cyan")
            table.add_column("Adapter")
            table.add_column("Version")
            table.add_column("Enforcement")
            table.add_column("Skills", justify="right")
            for name, bcfg in sorted(engine.config.workers.backends.items()):
                m = runner.backend_registry.load_manifest(name)
                if m is None:
                    table.add_row(name, bcfg.adapter, "-", "[yellow]unregistered[/yellow]", "0")
                else:
                    table.add_row(
                        name,
                        m.adapter,
                        m.cli_version or "?",
                        m.enforcement_level,
                        str(len(m.skills)),
                    )
            console.print(table)
            return True

        if cmd == "/spaces":
            sc = runner.spaces_config
            table = Table(title="Domain Spaces (spaces.toml)")
            table.add_column("Space", style="bold cyan")
            table.add_column("Repo")
            table.add_column("Allow Tiers", style="green")
            table.add_column("Deny Globs", style="yellow")
            table.add_row(
                "[default]",
                "-",
                ", ".join(sc.default.worker_policy.allow_tiers) or "-",
                ", ".join(sc.default.worker_policy.deny_skills) or "-",
            )
            for sname, sp in sorted(sc.spaces.items()):
                table.add_row(
                    f"{sname} (archived)" if sp.archived else sname,
                    str(sp.repo) if sp.repo is not None else "-",
                    ", ".join(sp.worker_policy.allow_tiers) or "-",
                    ", ".join(sp.worker_policy.deny_skills) or "-",
                )
            console.print(table)
            return True

        if cmd == "/worktrees":
            paused: set[str] = (
                {cp.task_id for cp in runner.checkpoint_store.load_all()}
                if runner.checkpoint_store is not None
                else set()
            )
            items = list_worktrees(engine.config.workers.worktrees_root, paused_task_ids=paused)
            if not items:
                console.print("[dim]当前无活跃隔离 worktree。[/dim]")
                return True
            table = Table(title="Active Praxis Worktrees")
            table.add_column("Task ID", style="bold cyan", no_wrap=True)
            table.add_column("Branch")
            table.add_column("Files", justify="right")
            table.add_column("Repo")
            for w in items:
                table.add_row(w.task_id, w.branch_name, str(len(w.changed_files)), str(w.repo_root))
            console.print(table)
            return True

        if cmd == "/diff":
            if not arg_rest:
                console.print("[yellow]用法: /diff <task_id>[/yellow]")
                return True
            console.print(diff_worktree(engine.config.workers.worktrees_root, arg_rest.split()[0]))
            return True

        if cmd == "/followup":
            parts = arg_rest.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print("[yellow]用法: /followup <task_id> <补充修订要求>[/yellow]")
                return True
            tid, follow_spec = parts[0], parts[1].strip()
            info = get_worktree_info(engine.config.workers.worktrees_root, tid)
            backends = sorted(engine.config.workers.backends.keys())
            if not backends:
                console.print("[red]未配置任何外部 Worker 后端。[/red]")
                return True
            inv = WorkerInvocation(
                task_id=tid,
                mode="detached",
                backend=backends[0],
                sandbox_profile="worktree_native",
                target_repo=info.repo_root,
                spec=follow_spec,
                budget=WorkerBudget(
                    est_tier="M",
                    soft_pause_sec=engine.config.workers.soft_pause_sec.M,
                    hard_ceiling_usd=engine.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=engine.config.workers.hard_ceiling_sec,
                ),
            )
            status = Status(f"[dim]在原 worktree {tid} 上原地续改中...[/dim]", console=console)
            active_status[0] = status
            status.start()
            try:
                ret = await runner.run(
                    inv,
                    existing_worktree_path=info.worktree_path,
                    append_transcript=True,
                    on_jit_escalate=_interactive_jit_prompt,
                    caller_tainted=engine.taint.tainted,
                )
            finally:
                status.stop()
                active_status[0] = None
            engine.taint.mark_tainted(f"followup:{ret.task_id}")
            console.print(
                f"[green]原地续改完成[/green] task={ret.task_id} status={ret.status} "
                f"active={ret.active_sec:.1f}s\n{ret.summary}"
            )
            return True

        if cmd == "/merge":
            if not arg_rest:
                console.print("[yellow]用法: /merge <task_id>[/yellow]")
                return True
            tid = arg_rest.split()[0]
            pre = merge_worktree(
                engine.config.workers.worktrees_root,
                tid,
                log_store=engine.log_store,
                index_db=engine.index_db,
                now=now,
                dry_run=True,
            )
            if pre.has_conflicts:
                console.print(f"[bold red]检测到合入冲突（主仓库未改动）:[/bold red] {pre.detail}")
                return True
            if "No changes to merge" in pre.detail:
                console.print(f"[dim]{pre.detail}[/dim]")
                return True
            ans = console.input(
                f"[bold yellow]确认将 {pre.branch_name} 合入 {pre.repo_root}? [y/N]: [/bold yellow]"
            ).strip()
            if ans.lower() not in ("y", "yes"):
                console.print("[dim]已取消合入。[/dim]")
                return True
            merged = merge_worktree(
                engine.config.workers.worktrees_root,
                tid,
                log_store=engine.log_store,
                index_db=engine.index_db,
                now=now,
                dry_run=False,
            )
            console.print(f"[green]合入完成:[/green] {merged.detail}")
            return True

        if cmd == "/dispatch":
            if not arg_rest:
                console.print(
                    "[yellow]用法: /dispatch [--space S] [--repo R] [--backend B] "
                    "[--role ROLE] [--ext-skill SK] <任务说明>[/yellow]"
                )
                return True
            rest_d = arg_rest
            sp_opt: str | None = None
            rp_opt: Path | None = None
            bk_opt: str | None = None
            rl_opt: str | None = None
            ext_opts: list[str] = []
            while rest_d.startswith("--"):
                toks = rest_d.split(maxsplit=2)
                if len(toks) < 2:
                    break
                flag, val = toks[0], toks[1]
                tail_d = toks[2].strip() if len(toks) > 2 else ""
                if flag == "--space":
                    sp_opt = val
                elif flag == "--repo":
                    rp_opt = Path(val)
                elif flag == "--backend":
                    bk_opt = val
                elif flag == "--role":
                    rl_opt = val
                elif flag == "--ext-skill":
                    ext_opts.append(val)
                else:
                    break
                rest_d = tail_d
            plan = build_dispatch_plan(
                config=engine.config,
                spaces_cfg=runner.spaces_config,
                registry=runner.backend_registry,
                roles_dir=runner.roles_dir,
                skills_dir=runner.skills_dir,
                spec=rest_d,
                explicit_space=sp_opt,
                repo=rp_opt,
                backend=bk_opt,
                role_profile=rl_opt,
                requested_external_skills=ext_opts,
            )
            await confirm_and_execute_dispatch_plan(
                engine, console, plan, on_jit_escalate=_interactive_jit_prompt
            )
            return True

        if cmd == "/web":
            if not arg_rest:
                console.print("[yellow]用法: /web <检索问题>[/yellow]")
                return True
            inv = WorkerInvocation(
                task_id=new_ulid(now),
                mode="detached",
                role_profile="roles/web-researcher.md",
                backend="inhouse_subagent",
                sandbox_profile="web_readonly",
                spec=arg_rest,
                budget=WorkerBudget(
                    est_tier="S",
                    soft_pause_sec=engine.config.workers.soft_pause_sec.S,
                    hard_ceiling_usd=engine.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=engine.config.workers.hard_ceiling_sec,
                ),
            )
            status = Status("[dim]隔离公网调研子 Worker 检索中...[/dim]", console=console)
            active_status[0] = status
            status.start()
            try:
                ret = await runner.run(inv, run_projector=False)
            finally:
                status.stop()
                active_status[0] = None
            engine.taint.mark_tainted(f"web_research:{ret.task_id}")
            console.print(
                f"[bold cyan]Web Research ({ret.task_id}, {ret.active_sec:.1f}s, "
                f"trust={ret.trust}):[/bold cyan]\n{ret.summary}"
            )
            return True

        if cmd == "/red-team":
            if not arg_rest:
                console.print("[yellow]用法: /red-team <文件路径或待审方案>[/yellow]")
                return True
            maybe_file = Path(arg_rest)
            spec_text = (
                f"Red-team audit of `{maybe_file.name}`:\n\n"
                f"{maybe_file.read_text(encoding='utf-8', errors='replace')[:14_000]}"
                if maybe_file.is_file()
                else arg_rest
            )
            inv = WorkerInvocation(
                task_id=new_ulid(now),
                mode="detached",
                role_profile="roles/red-team.md",
                backend="inhouse_subagent",
                sandbox_profile="tool_readonly",
                spec=spec_text,
                budget=WorkerBudget(
                    est_tier="S",
                    soft_pause_sec=engine.config.workers.soft_pause_sec.S,
                    hard_ceiling_usd=engine.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=engine.config.workers.hard_ceiling_sec,
                ),
            )
            status = Status("[dim]独立红军评审子 Worker 运行中...[/dim]", console=console)
            active_status[0] = status
            status.start()
            try:
                ret = await runner.run(inv, on_jit_escalate=_interactive_jit_prompt)
            finally:
                status.stop()
                active_status[0] = None
            if ret.trust == "external_untrusted":
                engine.taint.mark_tainted(f"red_team:{ret.task_id}")
            console.print(
                f"[bold magenta]Red-Team Audit ({ret.task_id}, "
                f"{ret.active_sec:.1f}s):[/bold magenta]\n{ret.summary}"
            )
            return True

        if cmd == "/run":
            run_usage = (
                "[yellow]用法: /run <backend> <repo_path> "
                "[--role R] [--skill S] <spec>[/yellow]"
            )
            try:
                backend, repo_str, role_opt, extra_skills, spec = parse_external_worker_chat_args(
                    arg_rest
                )
            except ValueError:
                console.print(run_usage)
                return True
            if not spec:
                console.print(run_usage)
                return True
            inv = WorkerInvocation(
                task_id=new_ulid(now),
                mode="detached",
                role_profile=role_opt,
                extra_skills=extra_skills,
                backend=backend,
                sandbox_profile="worktree_native",
                target_repo=Path(repo_str),
                spec=spec,
                budget=WorkerBudget(
                    est_tier="M",
                    soft_pause_sec=engine.config.workers.soft_pause_sec.M,
                    hard_ceiling_usd=engine.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=engine.config.workers.hard_ceiling_sec,
                ),
            )
            ret = await runner.run(inv)
            if ret.trust == "external_untrusted":
                engine.taint.mark_tainted(f"run:{ret.task_id}")
            console.print(
                f"[bold]Task:[/bold] {ret.task_id} | [bold]Status:[/bold] {ret.status} | "
                f"[bold]Active:[/bold] {ret.active_sec:.1f}s"
            )
            if ret.approval_id:
                console.print(
                    f"[yellow]Paused pending approval:[/yellow] {ret.approval_id} "
                    f"(先 `/approve {ret.approval_id}` 再 `/resume {ret.task_id}`)"
                )
            console.print(ret.summary)
            return True

        if cmd == "/attach":
            try:
                backend, repo_str, role_opt, extra_skills, spec_raw = (
                    parse_external_worker_chat_args(arg_rest)
                )
            except ValueError:
                console.print(
                    "[yellow]用法: /attach <backend> <repo_path> "
                    "[--role R] [--skill S] [spec][/yellow]"
                )
                return True
            spec = spec_raw or "Interactive session"
            inv = WorkerInvocation(
                task_id=new_ulid(now),
                mode="interactive_attached",
                role_profile=role_opt,
                extra_skills=extra_skills,
                backend=backend,
                sandbox_profile="worktree_native",
                target_repo=Path(repo_str),
                spec=spec,
                budget=WorkerBudget(
                    est_tier="M",
                    soft_pause_sec=engine.config.workers.soft_pause_sec.M,
                    hard_ceiling_usd=engine.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=engine.config.workers.hard_ceiling_sec,
                ),
            )

            def _prompt_note() -> str:
                try:
                    return console.input(
                        "[bold cyan][Praxis Exit Hook] 一句话补充关键结论（回车跳过）: [/bold cyan]"
                    ).strip()
                except (EOFError, KeyboardInterrupt):
                    return ""

            ret = await runner.run(inv, owner_note_provider=_prompt_note)
            if ret.trust == "external_untrusted":
                engine.taint.mark_tainted(f"attach:{ret.task_id}")
            console.print(
                f"[green]Exit Hook 归流完成[/green] task={ret.task_id} status={ret.status} "
                f"active={ret.active_sec:.1f}s\n{ret.summary}"
            )
            return True

        if cmd == "/resume":
            if not arg_rest:
                console.print("[yellow]用法: /resume <task_id>[/yellow]")
                return True
            ret = await runner.resume(arg_rest, on_jit_escalate=_interactive_jit_prompt)
            if ret.trust == "external_untrusted":
                engine.taint.mark_tainted(f"resume:{ret.task_id}")
            if ret.status == "paused" and ret.approval_id:
                console.print(
                    f"[yellow]续跑再次触发暂停[/yellow] task={ret.task_id} "
                    f"approval_id={ret.approval_id} (请先 `/approve {ret.approval_id}`)\n"
                    f"{ret.summary}"
                )
            else:
                console.print(
                    f"[green]已续跑完成[/green] task={ret.task_id} status={ret.status} "
                    f"active={ret.active_sec:.1f}s\n{ret.summary}"
                )
            return True
    except (PraxisError, ValueError, OSError) as exc:
        console.print(f"[red]Worker 操作失败: {exc}[/red]")
        return True

    return False


async def handle_chat_distill_command(
    engine: ChatEngine,
    console: Console,
    user_input: str,
) -> bool:
    cmd, _, arg_rest = user_input.partition(" ")
    arg_rest = arg_rest.strip()
    if cmd not in ("/distill", "/revise"):
        return False

    if cmd == "/revise":
        parts = arg_rest.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            console.print("[yellow]用法: /revise <approval_id> <修改批注>[/yellow]")
            return True
        target_id, instruction = parts[0], parts[1].strip()
        now = engine.now()
        target_action_type: str | None = None
        if engine.approval_queue is not None:
            try:
                target_action_type = engine.approval_queue.get(target_id).action_type
            except Exception:
                target_action_type = None

        if target_action_type == "skill_apply_patch":
            if engine.skill_curator is None:
                console.print("[yellow]当前会话未挂载 SkillCurator，无法修订技能票据。[/yellow]")
                return True
            status = Status(
                "[dim]正在按你的批注修订 Skill 草稿并重算 Diff...[/dim]",
                console=console,
            )
            status.start()
            try:
                new_ticket = await engine.skill_curator.revise_ticket(
                    target_id,
                    instruction=instruction,
                    now=now,
                )
            except Exception as exc:
                console.print(f"[red]修订失败 ({type(exc).__name__}): {exc}[/red]")
                return True
            finally:
                status.stop()
            if new_ticket is None:
                console.print(
                    f"[yellow]已按批注放弃该 Skill 草稿[/yellow]（旧票据 {target_id} 已作废）"
                )
                return True
            console.print(
                f"[green]已按批注修订 Skill 草稿[/green]（旧票据 {target_id} 已作废并留档）"
            )
            print_ticket_detail(console, new_ticket)
            return True

        if engine.distiller is None:
            console.print("[yellow]当前会话未挂载蒸馏引擎。[/yellow]")
            return True

        status = Status("[dim]正在按你的批注修订草稿并重算 Diff...[/dim]", console=console)
        status.start()
        try:
            res = await engine.distiller.revise_ticket(
                target_id,
                instruction=instruction,
                now=now,
            )
        except Exception as exc:
            console.print(f"[red]修订失败 ({type(exc).__name__}): {exc}[/red]")
            return True
        finally:
            status.stop()
        console.print(f"[green]已按批注修订[/green]（旧票据 {target_id} 已作废并留档）")
        print_distill_result(console, res, now=now)
        for new_ticket in res.tickets_created:
            print_ticket_detail(console, new_ticket)
        return True

    if engine.distiller is None:
        console.print("[yellow]当前会话未挂载蒸馏引擎。[/yellow]")
        return True

    days: int | None = None
    if arg_rest:
        try:
            days = int(arg_rest)
            if days < 1:
                raise ValueError("days must be >= 1")
        except ValueError:
            console.print("[yellow]用法: /distill [days]（例如 /distill 或 /distill 14）[/yellow]")
            return True

    if engine.user_turns_in_epoch > 0:
        console.print(
            "[dim]提示：当前对话帧尚未 /flush，本次蒸馏仅扫描已落盘的 PersonalLog"
            "（如需纳入当前对话请先执行 /flush）。[/dim]"
        )

    now = engine.now()
    status = Status("[dim]正在执行两阶段 L2 → L3 蒸馏...[/dim]", console=console)
    status.start()
    try:
        res = await engine.distiller.run_distill(now=now, days=days)
    except Exception as exc:
        console.print(f"[red]蒸馏失败 ({type(exc).__name__}): {exc}[/red]")
        return True
    finally:
        status.stop()
    print_distill_result(console, res, now=now)
    if engine.worker_runner is not None:
        lookback = days if days is not None else engine.config.distiller.lookback_days
        report = analyze_bottlenecks(
            telemetry_store=engine.worker_runner.telemetry_store,
            log_store=engine.log_store,
            now=now,
            days=lookback,
            small_soft_pause_sec=engine.config.workers.soft_pause_sec.S,
        )
        if report.total_runs > 0:
            console.print(
                f"\n[bold cyan]Worker Bottlenecks ({lookback}d, runs={report.total_runs})"
                "[/bold cyan]"
            )
            for e in report.top_by_active_sec[:3]:
                console.print(
                    f"  - [slow] {e.task_id} [{e.backend}/{e.est_tier}] "
                    f"{e.active_sec:.1f}s \\${e.cost_usd:.4f} ({e.outcome})"
                )
            for e in report.top_by_cost_usd[:3]:
                if e.cost_usd > 0:
                    console.print(
                        f"  - [cost] {e.task_id} [{e.backend}/{e.est_tier}] "
                        f"\\${e.cost_usd:.4f} ({e.active_sec:.1f}s)"
                    )
    if engine.skill_curator is not None:
        lookback = days if days is not None else engine.config.distiller.lookback_days
        try:
            curate_res = await engine.skill_curator.curate(
                now=now,
                days=lookback,
                run_emergence_llm=True,
            )
            for entry in [*curate_res.auto_archived, *curate_res.auto_learned]:
                console.print(
                    f"[green][自治维护 {entry.action}][/green] {entry.skill_name} "
                    f"({entry.note}) [dim]回滚: praxis skill rollback {entry.entry_id}[/dim]"
                )
            if curate_res.tickets_created:
                print_approvals_table(
                    console,
                    curate_res.tickets_created,
                    now=now,
                    title="Skill Curator Tier-2 Proposals",
                )
        except Exception as exc:
            console.print(f"[yellow]Skill Curator 跳过: {exc}[/yellow]")
    return True


def handle_unknown_slash_command(console: Console, user_input: str) -> bool:
    """Intercept single-segment `/cmd` typos locally without blocking Unix file paths."""
    if not user_input.startswith("/"):
        return False
    cmd = user_input.split(maxsplit=1)[0]
    if "/" in cmd[1:]:
        # Multi-segment path like `/etc/hosts 怎么配置` is normal user text, not a slash command
        return False
    if cmd == "/help":
        console.print(f"[cyan]可用内置命令:[/cyan] {KNOWN_SLASH_COMMANDS_HINT}")
        return True
    console.print(
        f"[yellow]未知内置命令 {cmd!r}（已本地拦截，未发送给 LLM）。[/yellow]\n"
        f"[dim]可用命令: {KNOWN_SLASH_COMMANDS_HINT}[/dim]"
    )
    return True


def handle_chat_approval_command(
    engine: ChatEngine,
    console: Console,
    user_input: str,
) -> bool:
    cmd, _, arg_rest = user_input.partition(" ")
    arg_rest = arg_rest.strip()
    if cmd not in ("/approvals", "/approve", "/reject"):
        return False

    queue = engine.approval_queue
    if queue is None:
        console.print("[yellow]当前会话未挂载审批队列。[/yellow]")
        return True

    now = engine.now()
    try:
        if cmd == "/approvals":
            if not arg_rest:
                pending = queue.list_pending(now=now)
                print_approvals_table(console, pending, now=now)
                return True
            ticket = queue.get(arg_rest)
            print_ticket_detail(console, ticket)
            return True

        if cmd == "/approve":
            if not arg_rest:
                console.print("[yellow]用法: /approve <approval_id>[/yellow]")
                return True
            ticket, detail = queue.approve(arg_rest, now=now)
            console.print(
                f"[green]已批准并执行[/green] {ticket.approval_id} "
                f"({ticket.action_type}): {detail}"
            )
            return True

        if cmd == "/reject":
            if not arg_rest:
                console.print("[yellow]用法: /reject <approval_id> [reason][/yellow]")
                return True
            parts = arg_rest.split(maxsplit=1)
            target_id = parts[0]
            reason = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
            ticket = queue.reject(target_id, reason=reason, now=now)
            if reason:
                console.print(
                    f"[yellow]已驳回[/yellow] {ticket.approval_id}"
                    "（理由已按 owner 权重记入 PersonalLog）"
                )
            else:
                console.print(f"[yellow]已拒收丢弃[/yellow] {ticket.approval_id}")
            return True
    except (PraxisError, ValueError) as exc:
        console.print(f"[red]审批操作失败: {exc}[/red]")
        return True

    return False


async def confirm_and_execute_dispatch_plan(
    engine: ChatEngine,
    console: Console,
    plan: DispatchPlan,
    *,
    on_jit_escalate: Callable[[ApprovalTicket], Any] | None = None,
) -> bool:
    """Deterministic Python confirmation gate for DispatchPlan (never delegates params to LLM).

    Returns True when the owner confirmed and execution was invoked, False otherwise.
    """
    runner = engine.worker_runner
    if runner is None:
        console.print("[yellow]当前会话未挂载 WorkerRunner。[/yellow]")
        return False

    body_lines = [
        f"Space:    {escape_markup(plan.target_space or 'default (conservative fallback)')}",
        f"Backend:  {escape_markup(plan.backend)} ({plan.mode} / {plan.sandbox_profile})",
        f"Role:     {escape_markup(plan.role_profile)}",
        f"Repo:     {escape_markup(str(plan.target_repo)) if plan.target_repo else '(none)'}",
        f"Skills:   {escape_markup(', '.join(plan.skills)) or '(none)'}",
        f"AllowExt: {escape_markup(', '.join(plan.allowed_external_skills[:8])) or '(none)'}",
        f"Spec:     {escape_markup(plan.spec[:240])}",
    ]
    if plan.elevation_required_skills:
        body_lines.append(
            f"[bold yellow]Elevation Needed (jit_escalate):[/bold yellow] "
            f"{escape_markup(', '.join(plan.elevation_required_skills))}"
        )
    if plan.advisory_fail_closed_reason:
        body_lines.append(
            f"[bold red]Fail-Closed:[/bold red] {escape_markup(plan.advisory_fail_closed_reason)}"
        )
    if plan.tainted_web_capability or engine.taint.tainted:
        body_lines.append("[bold red][TAINTED][/bold red] 涉及公网/外部不可信输入")

    console.print(Panel("\n".join(body_lines), title="Deterministic DispatchPlan Confirmation"))
    try:
        ans = console.input("[bold yellow]确认执行此派发计划? [y/N]: [/bold yellow]").strip()
    except (EOFError, KeyboardInterrupt):
        console.print("[dim]已取消派发。[/dim]")
        return False
    if ans.lower() not in ("y", "yes"):
        console.print("[dim]已取消派发。[/dim]")
        return False

    now = engine.now()
    inv = dispatch_plan_to_invocation(plan, task_id=new_ulid(now), config=engine.config)
    status = Status(
        f"[dim]正在派发 Worker {escape_markup(plan.backend)} ({inv.task_id})...[/dim]",
        console=console,
    )
    status.start()
    try:
        ret = await runner.run(
            inv,
            on_jit_escalate=on_jit_escalate,
            caller_tainted=engine.taint.tainted,
        )
    finally:
        status.stop()

    if ret.trust == "external_untrusted":
        engine.taint.mark_tainted(f"dispatch:{ret.task_id}")
    if ret.status == "paused" and ret.approval_id:
        console.print(
            f"[yellow]派发已暂停等待提权审批:[/yellow] task={ret.task_id} "
            f"approval_id={ret.approval_id}\n"
            f"请执行 `/approve {ret.approval_id}` 后 `/resume {ret.task_id}`。\n"
            f"{escape_markup(ret.summary)}"
        )
    else:
        console.print(
            f"[bold]Task:[/bold] {ret.task_id} | [bold]Status:[/bold] {ret.status} | "
            f"[bold]Active:[/bold] {ret.active_sec:.1f}s\n{escape_markup(ret.summary)}"
        )
    return True
