"""Permanent interactive continuous-stream main console (M3 read + gated approval)."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.panel import Panel
from rich.status import Status
from rich.table import Table

from praxis.config import PraxisConfig
from praxis.errors import PathTraversalError, PraxisError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext
from praxis.llm.client import LLMClientProtocol
from praxis.memory.context_packer import pack_main_epoch_prefix
from praxis.memory.distiller import Distiller, DistillResult
from praxis.memory.projector import Projector
from praxis.schemas.approval import ApprovalTicket
from praxis.schemas.log import EpochDigestPayload, LogEvent
from praxis.schemas.worker import WorkerBudget, WorkerInvocation
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import HostGatedSandbox
from praxis.workers.skills import list_available_roles, list_available_skills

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
        worker_runner: WorkerRunner | None = None,
        host_sandbox: HostGatedSandbox | None = None,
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
        self.worker_runner = worker_runner
        self.host_sandbox = host_sandbox
        self._now_fn = now_fn or (lambda: datetime.now(self.config.timezone.zoneinfo()))
        self.messages: list[dict[str, Any]] = []
        self.user_turns_in_epoch: int = 0
        self.tool_calls_executed: list[str] = []
        self.taint = TaintContext()
        self._active_draft_path: Path | None = None
        self.start_new_epoch(overlap_messages=[])

    def now(self) -> datetime:
        return self._now_fn()

    def active_tools(self) -> list[dict[str, Any]]:
        if self.worker_runner is None:
            return list(READ_ONLY_TOOLS)
        return [*READ_ONLY_TOOLS, *WORKER_DELEGATION_TOOLS]

    def start_new_epoch(self, *, overlap_messages: list[dict[str, Any]]) -> None:
        now = self.now()
        state = self.state_store.load_state(now=now)
        tail_logs = self.log_store.read_after(
            state.last_log_cursor,
            limit=5,
            max_chars=16_000,
            skip_system_audit=True,
        )
        prefix = pack_main_epoch_prefix(
            self.wiki_reader,
            state,
            tail_logs=tail_logs,
            warn_char_budget=self.config.l1.warn_char_budget,
        )
        self.messages = [{"role": "system", "content": prefix}, *overlap_messages]
        self.user_turns_in_epoch = 0
        self.taint = TaintContext()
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
        chunk = f"## USER\n{user_text}\n\n## ASSISTANT\n{assistant_text}\n\n"
        with self._active_draft_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(chunk)
            fh.flush()

    def approx_epoch_chars(self) -> int:
        return sum(len(str(m.get("content") or "")) for m in self.messages)

    async def _execute_tool(self, name: str, arguments_json: str) -> str:
        self.tool_calls_executed.append(name)
        try:
            args: dict[str, Any] = json.loads(arguments_json) if arguments_json.strip() else {}
        except ValueError as exc:
            return f"[Tool Error] Invalid JSON arguments: {exc}"

        if name == "read_wiki":
            rel_path = str(args.get("rel_path") or "")
            try:
                return self.wiki_reader.read_file(rel_path)
            except (PathTraversalError, FileNotFoundError) as exc:
                return f"[Tool Error] {exc}"

        if name == "search_log":
            query = str(args.get("query") or "")
            days = int(args.get("days", 30) or 30)
            limit = int(args.get("limit", 8) or 8)
            hits = self.index_db.search(
                query,
                log_store=self.log_store,
                now=self.now(),
                days=days,
                limit=limit,
            )
            if not hits:
                return "No matching PersonalLog entries found."
            lines = [
                f"- [{h.event.id} | {h.event.ts.isoformat(timespec='seconds')} | "
                f"{h.event.trust} | score={h.score:.3f}] {h.event.model_dump_json()}"
                for h in hits
            ]
            return "\n".join(lines)

        if name == "web_research":
            if self.worker_runner is None:
                return "[Tool Error] WorkerRunner is not attached; web_research unavailable."
            query = str(args.get("query") or "").strip()
            if not query:
                return "[Tool Error] query must not be empty."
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
            ret = await self.worker_runner.run(inv, run_projector=False)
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
            repo_path = Path(repo_raw) if repo_raw else None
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

        return f"[Tool Error] Unknown tool: {name}"

    async def send_user_message(
        self,
        text: str,
        *,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
    ) -> str:
        """Process one user turn with optional streaming and read-only / worker delegation tools."""
        self.messages.append({"role": "user", "content": text})
        self.user_turns_in_epoch += 1

        for _ in range(MAX_TOOL_ROUNDS_PER_TURN):
            turn = await self.llm_client.chat_turn(
                messages=self.messages,
                tools=self.active_tools(),
                temperature=0.3,
                on_text_delta=on_text_delta,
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
                result_text = await self._execute_tool(tc.name, tc.arguments_json)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_text,
                    }
                )

        fallback = "[Praxis] 工具调用达到单轮上限，已停止继续展开。请补充指令。"
        self.messages.append({"role": "assistant", "content": fallback})
        self._append_draft_turn(text, fallback)
        return fallback

    def _render_transcript_md(self, now: datetime) -> str:
        lines = [f"# Praxis Transcript ({now.isoformat(timespec='seconds')})", ""]
        for msg in self.messages[1:]:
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

    async def flush_epoch(self, *, rotate: bool) -> FlushResult:
        """Settle current Epoch -> transcript + epoch_digest in Log + project into L1."""
        if self.user_turns_in_epoch == 0:
            return FlushResult(settled=False)

        now = self.now()
        ulid_str = new_ulid(now)
        date_str = now.astimezone(self.config.timezone.zoneinfo()).strftime("%Y-%m-%d")
        transcript_md = self._render_transcript_md(now)
        final_name = f"{date_str}_{ulid_str}.md"
        transcript_ref = self.log_store.write_transcript(final_name, transcript_md)
        if self._active_draft_path is not None:
            self._active_draft_path.unlink(missing_ok=True)
            self._active_draft_path = None

        digest_res = await self.llm_client.complete_json(
            system_prompt=EPOCH_DIGEST_SYSTEM_PROMPT,
            user_prompt=transcript_md,
            response_model=_EpochDigestDraft,
            temperature=0.0,
        )
        digest_event = LogEvent(
            id=ulid_str,
            ts=now,
            kind="epoch_digest",
            trust="derived",
            payload=EpochDigestPayload(
                summary=digest_res.parsed.summary,
                decisions=digest_res.parsed.decisions,
                transcript_ref=transcript_ref,
            ),
        )
        self.log_store.append(digest_event, force=True)
        self.index_db.upsert(digest_event)

        proj_summary = await self.projector.project_incremental(now=now, dry_run=False)
        overlap = self._extract_overlap_tail() if rotate else []
        if rotate:
            self.start_new_epoch(overlap_messages=overlap)
        else:
            self.user_turns_in_epoch = 0

        return FlushResult(
            settled=True,
            transcript_ref=transcript_ref,
            digest_event_id=digest_event.id,
            projected_events=proj_summary.events_consumed,
        )


async def _run_streaming_turn(
    engine: ChatEngine,
    console: Console,
    user_input: str,
) -> None:
    prev_len = len(engine.messages)
    prev_turns = engine.user_turns_in_epoch
    status: Status | None = Status("[dim]思考中...[/dim]", console=console)
    status.start()
    reasoning_chars = 0
    started_text = False

    def _stop_status() -> None:
        nonlocal status
        if status is not None:
            status.stop()
            status = None

    def _on_reasoning(delta: str) -> None:
        nonlocal reasoning_chars
        reasoning_chars += len(delta)
        if status is not None and not started_text:
            status.update(f"[dim]思考中 ({reasoning_chars} chars)...[/dim]")

    def _on_text(delta: str) -> None:
        nonlocal started_text
        if not started_text:
            _stop_status()
            console.print("[bold blue]Praxis >[/bold blue] ", end="")
            started_text = True
        sys.stdout.write(delta)
        sys.stdout.flush()

    def _on_tool(name: str, args_json: str) -> None:
        nonlocal status, started_text
        _stop_status()
        if started_text:
            sys.stdout.write("\n")
            sys.stdout.flush()
            started_text = False
        console.print(f"[dim]→ 只读查阅: {name}({args_json})[/dim]")
        status = Status("[dim]分析查阅结果...[/dim]", console=console)
        status.start()

    try:
        reply = await engine.send_user_message(
            user_input,
            on_text_delta=_on_text,
            on_reasoning_delta=_on_reasoning,
            on_tool_call=_on_tool,
        )
        _stop_status()
        if started_text:
            sys.stdout.write("\n\n")
            sys.stdout.flush()
        elif reply:
            console.print(f"[bold blue]Praxis >[/bold blue] {reply}\n")
    except Exception as exc:
        _stop_status()
        if started_text:
            sys.stdout.write("\n")
            sys.stdout.flush()
        # Roll back failed turn so the Epoch remains clean and interactive loop stays alive
        del engine.messages[prev_len:]
        engine.user_turns_in_epoch = prev_turns
        console.print(f"[red]请求失败 ({type(exc).__name__}): {exc}[/red]")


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
        table.add_row(t.approval_id, t.action_type, t.status, taint_badge, ttl_str, t.reason)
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
        f"[bold]Reason:[/bold] {ticket.reason}"
    )
    console.print(Panel(header, title="Approval Ticket"))
    console.print(ticket.preview)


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

    console.print(
        Panel.fit(
            "Praxis 主交互流（审批门 + 双态 Worker + 隔离联网）已就绪\n"
            "记忆: [bold]/status[/bold] | [bold]/distill[/bold] | [bold]/rebuild-l1[/bold] | "
            "[bold]/flush[/bold]\n"
            "审批: [bold]/approvals[/bold] | [bold]/revise <id> <批注>[/bold] | "
            "[bold]/approve <id>[/bold] | [bold]/reject <id>[/bold]\n"
            "执行: [bold]/web <query>[/bold] | [bold]/red-team <目标>[/bold] | "
            "[bold]/roles[/bold] | [bold]/skills[/bold] | "
            "[bold]/attach <backend> <repo>[/bold] | [bold]/run[/bold] | "
            "[bold]/resume <task>[/bold] | [bold]/host <script>[/bold] | [bold]/exit[/bold]"
            f"{pending_line}",
            title="Praxis",
        )
    )
    if pending:
        print_approvals_table(console, pending, now=engine.now(), title="Pending Approvals")


KNOWN_SLASH_COMMANDS_HINT = (
    "/status, /distill [days], /rebuild-l1 [days] [apply], "
    "/approvals [id], /revise <id> <instruction>, /approve <id>, /reject <id> [reason], "
    "/roles, /skills, /web <query>, /red-team <target>, "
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
    exact_cmds = ("/rebuild-l1", "/roles", "/skills")
    prefixes = ("/web ", "/red-team ", "/run ", "/attach ", "/resume ", "/host ", "/rebuild-l1 ")
    if not (user_input in exact_cmds or any(user_input.startswith(p) for p in prefixes)):
        return False

    now = engine.now()

    if user_input == "/rebuild-l1" or user_input.startswith("/rebuild-l1 "):
        tokens = user_input.split()[1:]
        days = 14
        apply_flag = False
        for tok in tokens:
            if tok == "apply":
                apply_flag = True
            else:
                try:
                    days = int(tok)
                except ValueError:
                    console.print("[yellow]用法: /rebuild-l1 [days] [apply][/yellow]")
                    return True
        status = Status(f"[dim]正在重放近 {days} 天 PersonalLog 校准 L1...[/dim]", console=console)
        status.start()
        try:
            res = await engine.projector.rebuild_l1(now=now, days=days, apply=apply_flag)
        except Exception as exc:
            status.stop()
            console.print(f"[red]校准失败: {exc}[/red]")
            return True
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

    if user_input.startswith("/host "):
        if engine.host_sandbox is None:
            console.print("[yellow]当前会话未挂载 host_gated 沙箱。[/yellow]")
            return True
        tokens = user_input[len("/host ") :].strip().split()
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
        except (PraxisError, ValueError) as exc:
            console.print(f"[red]宿主机脚本调用失败: {exc}[/red]")
        return True

    runner = engine.worker_runner
    if runner is None:
        console.print("[yellow]当前会话未挂载 WorkerRunner。[/yellow]")
        return True

    async def _interactive_jit_prompt(ticket: ApprovalTicket) -> bool:
        print_ticket_detail(console, ticket)
        try:
            ans = console.input("[bold yellow]批准本次 JIT 临时提权? [y/N]: [/bold yellow]").strip()
        except (EOFError, KeyboardInterrupt):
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

    try:
        if user_input == "/roles":
            roles = list_available_roles(runner.roles_dir)
            table = Table(title="Unified Worker Roles")
            table.add_column("Role", style="bold cyan")
            table.add_column("Skills", style="green")
            table.add_column("Description")
            for r in roles:
                table.add_row(r.name, ", ".join(r.skills) or "-", r.description)
            console.print(table)
            return True

        if user_input == "/skills":
            skills = list_available_skills(runner.skills_dir)
            table = Table(title="Unified Worker Skills")
            table.add_column("Skill", style="bold cyan")
            table.add_column("Private", style="yellow")
            table.add_column("Description")
            for s in skills:
                table.add_row(s.name, "yes" if s.contains_private_data else "no", s.description)
            console.print(table)
            return True

        if user_input.startswith("/web "):
            query = user_input[len("/web ") :].strip()
            if not query:
                console.print("[yellow]用法: /web <检索问题>[/yellow]")
                return True
            inv = WorkerInvocation(
                task_id=new_ulid(now),
                mode="detached",
                role_profile="roles/web-researcher.md",
                backend="inhouse_subagent",
                sandbox_profile="web_readonly",
                spec=query,
                budget=WorkerBudget(
                    est_tier="S",
                    soft_pause_sec=engine.config.workers.soft_pause_sec.S,
                    hard_ceiling_usd=engine.config.workers.hard_ceiling_usd,
                    hard_ceiling_sec=engine.config.workers.hard_ceiling_sec,
                ),
            )
            status = Status("[dim]隔离公网调研子 Worker 检索中...[/dim]", console=console)
            status.start()
            ret = await runner.run(inv, run_projector=False)
            status.stop()
            engine.taint.mark_tainted(f"web_research:{ret.task_id}")
            console.print(
                f"[bold cyan]Web Research ({ret.task_id}, {ret.active_sec:.1f}s, "
                f"trust={ret.trust}):[/bold cyan]\n{ret.summary}"
            )
            return True

        if user_input.startswith("/red-team "):
            target = user_input[len("/red-team ") :].strip()
            maybe_file = Path(target)
            spec_text = (
                f"Red-team audit of `{maybe_file.name}`:\n\n"
                f"{maybe_file.read_text(encoding='utf-8', errors='replace')[:14_000]}"
                if maybe_file.is_file()
                else target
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
            status.start()
            ret = await runner.run(inv, on_jit_escalate=_interactive_jit_prompt)
            status.stop()
            console.print(
                f"[bold magenta]Red-Team Audit ({ret.task_id}, "
                f"{ret.active_sec:.1f}s):[/bold magenta]\n{ret.summary}"
            )
            return True

        if user_input.startswith("/run "):
            run_usage = (
                "[yellow]用法: /run <backend> <repo_path> "
                "[--role R] [--skill S] <spec>[/yellow]"
            )
            try:
                backend, repo_str, role_opt, extra_skills, spec = parse_external_worker_chat_args(
                    user_input[len("/run ") :]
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

        if user_input.startswith("/attach "):
            try:
                backend, repo_str, role_opt, extra_skills, spec_raw = (
                    parse_external_worker_chat_args(user_input[len("/attach ") :])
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
            console.print(
                f"[green]Exit Hook 归流完成[/green] task={ret.task_id} status={ret.status} "
                f"active={ret.active_sec:.1f}s\n{ret.summary}"
            )
            return True

        if user_input.startswith("/resume "):
            task_id = user_input[len("/resume ") :].strip()
            if not task_id:
                console.print("[yellow]用法: /resume <task_id>[/yellow]")
                return True
            ret = await runner.resume(task_id, on_jit_escalate=_interactive_jit_prompt)
            console.print(
                f"[green]已续跑完成[/green] task={ret.task_id} status={ret.status} "
                f"active={ret.active_sec:.1f}s\n{ret.summary}"
            )
            return True
    except (PraxisError, ValueError) as exc:
        console.print(f"[red]Worker 操作失败: {exc}[/red]")
        return True

    return False


async def handle_chat_distill_command(
    engine: ChatEngine,
    console: Console,
    user_input: str,
) -> bool:
    if not (
        user_input == "/distill"
        or user_input.startswith("/distill ")
        or user_input.startswith("/revise ")
    ):
        return False

    if engine.distiller is None:
        console.print("[yellow]当前会话未挂载蒸馏引擎。[/yellow]")
        return True

    if user_input.startswith("/revise "):
        rest = user_input[len("/revise ") :].strip()
        parts = rest.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            console.print("[yellow]用法: /revise <approval_id> <修改批注>[/yellow]")
            return True
        target_id, instruction = parts[0], parts[1].strip()
        now = engine.now()
        status = Status("[dim]正在按你的批注修订草稿并重算 Diff...[/dim]", console=console)
        status.start()
        try:
            res = await engine.distiller.revise_ticket(
                target_id,
                instruction=instruction,
                now=now,
            )
        except Exception as exc:
            status.stop()
            console.print(f"[red]修订失败 ({type(exc).__name__}): {exc}[/red]")
            return True
        status.stop()
        console.print(f"[green]已按批注修订[/green]（旧票据 {target_id} 已作废并留档）")
        print_distill_result(console, res, now=now)
        for new_ticket in res.tickets_created:
            print_ticket_detail(console, new_ticket)
        return True

    arg = user_input[len("/distill") :].strip()
    days: int | None = None
    if arg:
        try:
            days = int(arg)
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
        status.stop()
        console.print(f"[red]蒸馏失败 ({type(exc).__name__}): {exc}[/red]")
        return True
    status.stop()
    print_distill_result(console, res, now=now)
    return True


def handle_unknown_slash_command(console: Console, user_input: str) -> bool:
    """Intercept unknown `/...` commands locally so LLM never roleplays system commands."""
    if not user_input.startswith("/"):
        return False
    if user_input == "/help":
        console.print(f"[cyan]可用内置命令:[/cyan] {KNOWN_SLASH_COMMANDS_HINT}")
        return True
    cmd = user_input.split(maxsplit=1)[0]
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
    if not (
        user_input == "/approvals"
        or user_input.startswith("/approvals ")
        or user_input.startswith("/approve ")
        or user_input.startswith("/reject ")
    ):
        return False

    queue = engine.approval_queue
    if queue is None:
        console.print("[yellow]当前会话未挂载审批队列。[/yellow]")
        return True

    now = engine.now()
    try:
        if user_input == "/approvals":
            pending = queue.list_pending(now=now)
            print_approvals_table(console, pending, now=now)
            return True

        if user_input.startswith("/approvals "):
            target_id = user_input[len("/approvals ") :].strip()
            ticket = queue.get(target_id)
            print_ticket_detail(console, ticket)
            return True

        if user_input.startswith("/approve "):
            target_id = user_input[len("/approve ") :].strip()
            if not target_id:
                console.print("[yellow]用法: /approve <approval_id>[/yellow]")
                return True
            ticket, detail = queue.approve(target_id, now=now)
            console.print(
                f"[green]已批准并执行[/green] {ticket.approval_id} "
                f"({ticket.action_type}): {detail}"
            )
            return True

        if user_input.startswith("/reject "):
            rest = user_input[len("/reject ") :].strip()
            if not rest:
                console.print("[yellow]用法: /reject <approval_id> [reason][/yellow]")
                return True
            parts = rest.split(maxsplit=1)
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


async def run_interactive_chat(engine: ChatEngine, console: Console) -> None:
    """Terminal REPL driver for `praxis` (no subcommand)."""
    print_startup_banner(engine, console)

    while True:
        try:
            user_input = console.input("[bold cyan]You > [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            user_input = "/exit"

        if not user_input:
            continue

        if await handle_chat_distill_command(engine, console, user_input):
            continue

        if await handle_chat_worker_command(engine, console, user_input):
            continue

        if handle_chat_approval_command(engine, console, user_input):
            continue

        if user_input == "/status":
            now = engine.now()
            state = engine.state_store.load_state(now=now)
            backlog = engine.log_store.count_after(state.last_log_cursor)
            console.print(
                f"[dim]Threads={len(state.active_threads)} | "
                f"Loops={len(state.pending_loops)} | "
                f"Constraints={len(state.transient_constraints)} | "
                f"Questions={len(state.open_questions)} | "
                f"Backlog={backlog} | EpochChars={engine.approx_epoch_chars()}[/dim]"
            )
            continue

        if user_input == "/flush":
            try:
                res = await engine.flush_epoch(rotate=True)
                if res.settled:
                    console.print(
                        f"[green]已切帧结算[/green] digest={res.digest_event_id} "
                        f"projected={res.projected_events} transcript={res.transcript_ref}"
                    )
                else:
                    console.print("[dim]当前帧无对话内容，无需结算。[/dim]")
            except PraxisError as exc:
                console.print(f"[red]切帧结算失败: {exc}[/red]")
            continue

        if user_input in ("/exit", "/quit"):
            if engine.user_turns_in_epoch > 0:
                console.print("[dim]正在结算当前帧并更新 L1...[/dim]")
                try:
                    res = await engine.flush_epoch(rotate=False)
                    if res.settled:
                        console.print(
                            f"[green]结算完成[/green] digest={res.digest_event_id} "
                            f"projected={res.projected_events}"
                        )
                except PraxisError as exc:
                    console.print(f"[red]退出结算失败（原始对话未覆盖旧 L1）: {exc}[/red]")
            break

        if handle_unknown_slash_command(console, user_input):
            continue

        await _run_streaming_turn(engine, console, user_input)
