"""Permanent interactive continuous-stream main console (M3 read + gated approval)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rich.console import Console
from rich.panel import Panel
from rich.status import Status
from rich.table import Table

from praxis.config import PraxisConfig
from praxis.errors import ApprovalStateError, PathTraversalError, PraxisError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.wiki_patcher import resolve_editor_argv
from praxis.llm.client import LLMClientProtocol
from praxis.memory.context_packer import pack_main_epoch_prefix
from praxis.memory.distiller import Distiller, DistillResult
from praxis.memory.projector import Projector
from praxis.schemas.approval import ApprovalTicket, WikiPatchActionPayload
from praxis.schemas.log import EpochDigestPayload, LogEvent
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader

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
        self._now_fn = now_fn or (lambda: datetime.now(self.config.timezone.zoneinfo()))
        self.messages: list[dict[str, Any]] = []
        self.user_turns_in_epoch: int = 0
        self.tool_calls_executed: list[str] = []
        self._active_draft_path: Path | None = None
        self.start_new_epoch(overlap_messages=[])

    def now(self) -> datetime:
        return self._now_fn()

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

    def _execute_readonly_tool(self, name: str, arguments_json: str) -> str:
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

        return f"[Tool Error] Unknown tool: {name}"

    async def send_user_message(
        self,
        text: str,
        *,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
    ) -> str:
        """Process one user turn with optional streaming and read-only tool calls."""
        self.messages.append({"role": "user", "content": text})
        self.user_turns_in_epoch += 1

        for _ in range(MAX_TOOL_ROUNDS_PER_TURN):
            turn = await self.llm_client.chat_turn(
                messages=self.messages,
                tools=READ_ONLY_TOOLS,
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
                result_text = self._execute_readonly_tool(tc.name, tc.arguments_json)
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


def edit_ticket_in_editor(
    queue: ApprovalQueue,
    approval_id: str,
    *,
    wiki_dir: Path,
    now: datetime,
    console: Console,
    configured_editor: str | None = None,
) -> ApprovalTicket | None:
    """Open drafted Markdown file(s) of a pending wiki_apply_patch ticket in user's editor."""
    ticket = queue.get(approval_id)
    if ticket.status != "pending":
        raise ApprovalStateError(
            f"Approval {approval_id!r} cannot be edited from status {ticket.status!r}."
        )
    payload = ticket.action_payload
    if not isinstance(payload, WikiPatchActionPayload):
        raise ApprovalStateError(
            f"Only wiki_apply_patch tickets can be edited (got {ticket.action_type!r})."
        )

    editable = [p for p in payload.patches if p.op in ("create", "modify") and p.new_content]
    if not editable:
        console.print("[yellow]该票据仅包含删除操作，无可编辑文稿。[/yellow]")
        return None

    editor_argv = resolve_editor_argv(configured_editor)
    edited_contents: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="praxis-edit-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, patch in enumerate(editable, start=1):
            assert patch.new_content is not None
            stage_file = tmp_root / patch.rel_path
            stage_file.parent.mkdir(parents=True, exist_ok=True)
            stage_file.write_text(patch.new_content, encoding="utf-8", newline="\n")

            if len(editable) > 1:
                console.print(
                    f"[cyan][{idx}/{len(editable)}][/cyan] 正在用 "
                    f"{' '.join(editor_argv)} 打开 {patch.rel_path}（保存并关闭窗口以继续）..."
                )
            else:
                console.print(
                    f"[dim]正在用 {' '.join(editor_argv)} 打开 {patch.rel_path}"
                    "（保存并关闭窗口后自动重算 Diff）...[/dim]"
                )
            proc = subprocess.run([*editor_argv, str(stage_file)], check=False)
            if proc.returncode != 0:
                raise PraxisError(
                    f"Editor exited with code {proc.returncode} while editing {patch.rel_path}."
                )
            updated_text = stage_file.read_text(encoding="utf-8")
            if updated_text != patch.new_content:
                edited_contents[patch.rel_path] = updated_text

    if not edited_contents:
        console.print("[dim]未检测到文稿改动，票据保持不变。[/dim]")
        return None

    updated_ticket = queue.update_wiki_patch_contents(
        approval_id,
        wiki_dir=wiki_dir,
        edited_contents=edited_contents,
        now=now,
    )
    console.print(f"[green]已更新票据草稿并重锁哈希[/green]: {updated_ticket.approval_id}")
    print_ticket_detail(console, updated_ticket)
    return updated_ticket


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
            "[dim]使用 `/approvals <id>` 或 `praxis approvals <id>` 查看 Diff，"
            "`/edit <id>` 改稿，`/approve <id>` 放行落盘。[/dim]"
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
            "（输入 [bold]/approvals <id>[/bold] 看 Diff，"
            "[bold]/edit <id>[/bold] 修改草稿，"
            "[bold]/approve <id>[/bold] 放行）"
        )
    else:
        pending_line = "\n[dim]待审票据: 0[/dim]"

    console.print(
        Panel.fit(
            "Praxis 主交互流（只读 + 审批门）已就绪\n"
            "指令: [bold]/status[/bold] L1  |  "
            "[bold]/distill [days][/bold] 蒸馏  |  "
            "[bold]/approvals[/bold] 队列  |  "
            "[bold]/edit <id>[/bold] 改稿  |  "
            "[bold]/approve <id>[/bold]  |  "
            "[bold]/reject <id> <理由>[/bold]  |  "
            "[bold]/flush[/bold] 切帧  |  "
            "[bold]/exit[/bold] 退出"
            f"{pending_line}",
            title="Praxis",
        )
    )
    if pending:
        print_approvals_table(console, pending, now=engine.now(), title="Pending Approvals")


KNOWN_SLASH_COMMANDS_HINT = (
    "/status, /distill [days], /approvals [id], /edit <id>, "
    "/approve <id>, /reject <id> <reason>, /flush, /help, /exit"
)


async def handle_chat_distill_command(
    engine: ChatEngine,
    console: Console,
    user_input: str,
) -> bool:
    if not (user_input == "/distill" or user_input.startswith("/distill ")):
        return False

    if engine.distiller is None:
        console.print("[yellow]当前会话未挂载蒸馏引擎。[/yellow]")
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
        or user_input.startswith("/edit ")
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

        if user_input.startswith("/edit "):
            target_id = user_input[len("/edit ") :].strip()
            if not target_id:
                console.print("[yellow]用法: /edit <approval_id>[/yellow]")
                return True
            edit_ticket_in_editor(
                queue,
                target_id,
                wiki_dir=engine.config.paths.wiki_dir,
                now=now,
                console=console,
                configured_editor=engine.config.gatekeeper.editor,
            )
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
            parts = rest.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                console.print("[yellow]用法: /reject <approval_id> <reason>[/yellow]")
                return True
            target_id, reason = parts[0], parts[1].strip()
            ticket = queue.reject(target_id, reason=reason, now=now)
            console.print(
                f"[yellow]已驳回[/yellow] {ticket.approval_id}"
                "（理由已按 owner 权重记入 PersonalLog）"
            )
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
