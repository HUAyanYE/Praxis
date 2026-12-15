"""Thin Rich terminal client attached to a running Praxis Kernel Daemon over zero-port IPC."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.status import Status

from praxis.chat import print_ticket_detail
from praxis.errors import PraxisError
from praxis.runtime.client import DaemonClient
from praxis.runtime.transport import IpcDisconnectedError
from praxis.schemas.approval import ApprovalTicket
from praxis.schemas.channel import (
    ApprovalCardEvent,
    AssistantReplyEvent,
    ChannelInboundEnvelope,
    ChannelMeta,
    ChannelOutboundEvent,
    ControlActionEvent,
    ControlActionKind,
    DecisionCardEvent,
    DecisionResponseEvent,
    DigestNoticeEvent,
    UserMessageEvent,
    WorkerRelayInputEvent,
    WorkerStatusEvent,
)
from praxis.schemas.runtime import DaemonStatusSnapshot, PendingActionSummary
from praxis.schemas.signal import AttachmentRef
from praxis.storage.blobs import BlobStore
from praxis.storage.log_store import new_ulid


def format_uptime(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m}m{s}s"
    if m:
        return f"{m}m{s}s"
    return f"{s}s"


def render_outbound_events(console: Console, events: Sequence[ChannelOutboundEvent]) -> None:
    """Render typed ChannelOutboundEvents identically to local CliChannel."""
    for ev in events:
        if isinstance(ev, AssistantReplyEvent):
            if ev.text:
                console.print(f"[bold blue]Praxis >[/bold blue] {escape_markup(ev.text)}\n")
        elif isinstance(ev, DigestNoticeEvent):
            body = "\n".join(f"  - {escape_markup(item)}" for item in ev.items)
            if body:
                console.print(Panel(body, title=escape_markup(ev.title), border_style="cyan"))
            else:
                console.print(f"[cyan]{escape_markup(ev.title)}[/cyan]")
        elif isinstance(ev, WorkerStatusEvent):
            style_map = {
                "completed": "green",
                "paused": "yellow",
                "started": "cyan",
                "progress": "cyan",
                "failed": "red",
                "cancelled": "yellow",
            }
            style = style_map.get(ev.phase, "cyan")
            extra = (
                f"\n[yellow]Paused pending approval: {escape_markup(ev.approval_id)}[/yellow]"
                if ev.approval_id
                else ""
            )
            console.print(
                Panel(
                    f"[{style}]phase={ev.phase}[/{style}]\n"
                    f"{escape_markup(ev.summary)}{extra}",
                    title=escape_markup(ev.label),
                )
            )
        elif isinstance(ev, ApprovalCardEvent):
            if ev.ticket is not None and not ev.summary_only:
                print_ticket_detail(console, ev.ticket)
            else:
                console.print(
                    Panel(
                        escape_markup(ev.preview_summary),
                        title=f"Approval {escape_markup(ev.approval_id)}",
                    )
                )
        else:
            card = ev.card
            taint = " [bold red][TAINTED][/bold red]" if card.tainted else ""
            lines = [
                f"[bold]{escape_markup(card.title)}[/bold]{taint} "
                f"({card.necessity_trigger}, urgency={card.urgency})",
                f"原因: {escape_markup(card.why_now)}",
                f"不作为代价: {escape_markup(card.cost_of_inaction)}",
                "选项:",
            ]
            for opt in card.options:
                star = " [green](推荐)[/green]" if opt.recommended else ""
                lines.append(
                    f"  \\[{escape_markup(opt.key)}]{star} {escape_markup(opt.label)} "
                    f"— {escape_markup(opt.consequence)}"
                )
            lines.append(
                f"[dim]拍板: `/choose {card.decision_id[-6:]} "
                "<选项|defer|dismiss|mute> [备注]`[/dim]"
            )
            console.print(Panel("\n".join(lines), title=f"Decision {card.decision_id}"))


def render_daemon_banner(
    console: Console,
    status: DaemonStatusSnapshot,
    *,
    active_target: str,
) -> None:
    sched = (
        f"ON ({status.sync_interval_sec}s)"
        if status.scheduler_enabled and status.sync_interval_sec > 0
        else "OFF"
    )
    last_sync = (
        status.last_sync_at.strftime("%H:%M:%S") if status.last_sync_at is not None else "-"
    )
    running_w = len(status.running_workers)
    lines = [
        f"[bold green]内核已连接[/bold green] pid={status.pid}  |  "
        f"运行时长: {format_uptime(status.uptime_sec)}  |  "
        f"在线客户端: {status.connected_clients}  |  后台任务: {running_w}",
        f"[bold cyan]模型:[/bold cyan] {escape_markup(status.active_model)}  |  "
        f"[bold]焦点:[/bold] {escape_markup(active_target)}  |  "
        f"[bold]调度:[/bold] {sched} (上次 sync: {last_sync})",
        f"[bold]待决卡片:[/bold] {status.pending_decisions}  |  "
        f"[bold]待审批:[/bold] {status.pending_approvals}  |  "
        f"[dim]IPC: {escape_markup(status.ipc_address)}[/dim]",
        "[dim]命令: `/model` `/status` `/daemon` `/targets` `/focus` `/handoff` `/decisions` "
        "`/choose` `/approvals` `/approve` `/reject` `/sync` `/dnd` `/rollback` `/attach` "
        "`/cancel` `/new` `/help` `/exit` (退出仅断开终端；关闭内核请用 `praxis stop`)[/dim]",
    ]
    console.print(Panel("\n".join(lines), title="Praxis — Attached to Kernel Daemon"))


class DaemonCliClient:
    """Thin local terminal client talking strictly to a running PraxisDaemon via IPC."""

    def __init__(
        self,
        *,
        client: DaemonClient,
        console: Console,
        blob_store: BlobStore,
        tz_now: Callable[[], datetime] | None = None,
        channel_id: str = "pc_cli",
        background_worker_relays: bool = True,
    ) -> None:
        self.client = client
        self.console = console
        self.blob_store = blob_store
        self._tz_now = tz_now
        self.background_worker_relays = background_worker_relays
        self.meta = ChannelMeta(
            channel_id=channel_id,
            security_tier="local_trusted",
            owner_verified=True,
            supports_streaming=True,
            supports_local_tty=True,
            remote_allow_host_cmd=True,
        )
        self.pending_attachments: list[AttachmentRef] = []
        self._active_status: Status | None = None

    def _stop_active_spinner(self) -> Status | None:
        st = self._active_status
        if st is not None:
            st.stop()
            self._active_status = None
        return st

    def flush_pushed_notifications(self) -> list[ChannelOutboundEvent]:
        events = self.client.drain_pushed_events()
        if events:
            render_outbound_events(self.console, events)
        return events

    async def _interactive_jit_prompt(self, ticket: ApprovalTicket) -> bool:
        # M6: Pause any active Rich Status spinner so it never corrupts the [y/N] input line!
        paused_spinner = self._stop_active_spinner()
        try:
            print_ticket_detail(self.console, ticket)
            try:
                ans = (
                    await asyncio.to_thread(
                        self.console.input,
                        "[bold yellow]批准本次 JIT 临时提权? [y/N]: [/bold yellow]",
                    )
                ).strip()
            except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
                return False
            return ans.lower() in ("y", "yes")
        finally:
            if paused_spinner is not None:
                paused_spinner.start()
                self._active_status = paused_spinner

    def _render_pending_action(self, pending: PendingActionSummary) -> None:
        lines = [escape_markup(line) for line in pending.lines]
        if pending.tainted:
            lines.append("[bold red][TAINTED][/bold red] 涉及公网/外部不可信输入")
        self.console.print(Panel("\n".join(lines), title=escape_markup(pending.title)))

    async def prompt_and_confirm_pending_action(self) -> list[ChannelOutboundEvent]:
        state = self.client.last_client_state
        pending = state.pending_action
        if pending is None:
            return []
        self._render_pending_action(pending)
        try:
            ans = (
                await asyncio.to_thread(
                    self.console.input,
                    "[bold yellow]确认执行此操作? [y/N]: [/bold yellow]",
                )
            ).strip()
        except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
            ans = ""

        confirmed = ans.lower() in ("y", "yes")
        action: ControlActionKind = "confirm_action" if confirmed else "cancel_action"
        action_args: dict[str, object] = (
            {"action_id": pending.action_id} if (confirmed and pending.action_id) else {}
        )
        if confirmed:
            self._active_status = Status(
                "[dim]正在内核中执行已确认操作...[/dim]", console=self.console
            )
            self._active_status.start()
        try:
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action=action, args=action_args),
                ),
                on_jit_escalate=self._interactive_jit_prompt,
            )
        finally:
            self._stop_active_spinner()
        render_outbound_events(self.console, events)
        return events

    async def handle_slash_command(self, user_input: str) -> tuple[bool, bool]:
        """Handle slash command. Returns `(handled, should_exit_repl)`."""
        stripped = user_input.strip()
        if not stripped.startswith("/"):
            return False, False
        cmd, _, arg_rest = stripped.partition(" ")
        # M1: Let Unix paths like `/etc/hosts` pass through as normal chat messages!
        if "/" in cmd[1:]:
            return False, False
        arg_rest = arg_rest.strip()

        if cmd in ("/exit", "/quit"):
            return True, True

        if cmd == "/help":
            self.console.print(
                Panel(
                    "\n".join(
                        [
                            "`/daemon` / `/stop-daemon` — 查看或关闭后台常驻内核",
                            "`/model [profile | role=profile|default]` — 查看或实时热切换模型",
                            "`/status` — 查看内核 L1 / 焦点 / 专注模式状态",
                            "`/targets` / `/focus <序号|前后缀|main>` — 切换主会话或Worker焦点",
                            "`/handoff <channel> [target] [--release]` — 转接会话/Worker到另一端",
                            "`/decisions [run]` / `/choose <id> <选项|defer|dismiss|mute>` — 拍板",
                            "`/approvals [id]` / `/approve <id>` / `/reject <id>` — 审批票据",
                            "`/sync [source] [--no-recommend]` / `/recommend` — 同步信号源与推荐",
                            "`/dnd on|off [分钟]` (`/focus-mode`) — 专注免打扰防火墙",
                            "`/rollback <ledger_id>` — 回滚自动进化的 Skill 快照",
                            "`/attach <路径|URL|clear>` (`/attach-file`) — 附加多模态文件或链接",
                            "`/cancel [task_id]` / `/new` (`/flush`) / `/exit` — 取消、结转或断开",
                        ]
                    ),
                    title="Praxis Attached Client Commands",
                )
            )
            return True, False

        if cmd == "/daemon":
            st = await self.client.status()
            render_daemon_banner(
                self.console,
                st,
                active_target=self.client.last_client_state.active_target,
            )
            return True, False

        if cmd == "/stop-daemon":
            detail = await self.client.request_shutdown(force=(arg_rest == "--force"))
            self.console.print(f"[yellow]{escape_markup(detail)}[/yellow]")
            return True, True

        if cmd in ("/attach", "/attach-file"):
            if not arg_rest:
                self.console.print(
                    f"[cyan]待发送附件:[/cyan] {len(self.pending_attachments)} 个 "
                    "（用法: `/attach <路径或URL>` 或 `/attach clear`）"
                )
                return True, False
            if arg_rest.lower() == "clear":
                self.pending_attachments.clear()
                self.console.print("[dim]已清空待发送附件。[/dim]")
                return True, False
            now = self._tz_now() if self._tz_now is not None else datetime.now().astimezone()
            if arg_rest.lower().startswith(("http://", "https://")):
                self.pending_attachments.append(
                    AttachmentRef(
                        attachment_id=new_ulid(now),
                        kind="url",
                        url=arg_rest,
                        filename=arg_rest[:160],
                    )
                )
                self.console.print(f"[green]已附加链接:[/green] {escape_markup(arg_rest)}")
                return True, False
            try:
                ref = self.blob_store.store_file(Path(arg_rest), now=now)
                self.pending_attachments.append(ref)
                self.console.print(
                    f"[green]已附加 {ref.kind}:[/green] "
                    f"{escape_markup(ref.filename or ref.attachment_id)}"
                )
            except (PraxisError, ValueError, OSError) as exc:
                self.console.print(f"[red]附加失败:[/red] {escape_markup(str(exc))}")
            return True, False

        if cmd == "/model":
            if not arg_rest:
                events = await self.client.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=self.meta,
                        event=ControlActionEvent(action="list_models"),
                    )
                )
                render_outbound_events(self.console, events)
                return True, False
            usage = "[yellow]用法:[/yellow] `/model <profile>` 或 `/model <role>=<profile|default>`"
            if "=" in arg_rest:
                r_part, p_part = arg_rest.split("=", 1)
                role_tok, prof_tok = r_part.strip(), p_part.strip()
                if (
                    not role_tok
                    or not prof_tok
                    or len(role_tok.split()) > 1
                    or len(prof_tok.split()) > 1
                ):
                    self.console.print(usage)
                    return True, False
                args_m: dict[str, object] = {"role": role_tok, "profile": prof_tok}
            else:
                toks = arg_rest.split()
                if len(toks) != 1:
                    self.console.print(usage)
                    return True, False
                args_m = {"profile": toks[0]}
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="switch_model", args=args_m),
                )
            )
            render_outbound_events(self.console, events)
            return True, False

        action_map: dict[str, tuple[ControlActionKind, dict[str, object]]] = {}
        if cmd == "/status":
            action_map[cmd] = ("status", {})
        elif cmd == "/targets":
            action_map[cmd] = ("list_targets", {})
        elif cmd == "/focus":
            if not arg_rest:
                self.console.print(
                    f"[cyan]当前焦点:[/cyan] "
                    f"{escape_markup(self.client.last_client_state.active_target)}"
                )
                return True, False
            action_map[cmd] = ("switch_target", {"target": arg_rest.split()[0]})
        elif cmd == "/handoff":
            parts = arg_rest.split()
            release = "--release" in parts
            pos = [p for p in parts if not p.startswith("--")]
            if not pos:
                self.console.print(
                    "[yellow]用法:[/yellow] `/handoff <目标channel_id> [target] [--release]`"
                )
                return True, False
            action_map[cmd] = (
                "handoff",
                {
                    "to_channel": pos[0],
                    "target": pos[1] if len(pos) >= 2 else "",
                    "release": release,
                },
            )
        elif cmd in ("/new", "/flush"):
            action_map[cmd] = ("flush", {})
        elif cmd == "/decisions":
            if arg_rest.lower() in ("--run", "run", "refresh"):
                action_map[cmd] = ("recommend", {})
            else:
                action_map[cmd] = ("list_decisions", {})
        elif cmd == "/recommend":
            action_map[cmd] = ("recommend", {})
        elif cmd == "/approvals":
            parts = arg_rest.split()
            if parts and parts[0] not in ("list", "--all"):
                action_map[cmd] = ("list_approvals", {"approval_id": parts[0]})
            else:
                action_map[cmd] = ("list_approvals", {})
        elif cmd == "/rollback":
            if not arg_rest:
                self.console.print("[yellow]用法:[/yellow] `/rollback <ledger_entry_id>`")
                return True, False
            action_map[cmd] = ("rollback", {"entry_id": arg_rest.split()[0]})
        elif cmd == "/approve":
            if not arg_rest:
                self.console.print("[yellow]用法:[/yellow] `/approve <id> [备注]`")
                return True, False
            aid, _, note_s = arg_rest.partition(" ")
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=DecisionResponseEvent(
                        target_kind="approval",
                        target_id=aid,
                        choice="approve",
                        note=note_s.strip() or None,
                    ),
                )
            )
            render_outbound_events(self.console, events)
            return True, False
        elif cmd == "/reject":
            if not arg_rest:
                self.console.print("[yellow]用法:[/yellow] `/reject <id> [原因]`")
                return True, False
            aid, _, reason_s = arg_rest.partition(" ")
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=DecisionResponseEvent(
                        target_kind="approval",
                        target_id=aid,
                        choice="reject",
                        note=reason_s.strip() or None,
                    ),
                )
            )
            render_outbound_events(self.console, events)
            return True, False
        elif cmd == "/sync":
            parts = arg_rest.split()
            no_rec = "--no-recommend" in parts
            sids = [p for p in parts if not p.startswith("--")]
            # M1: Exact arg key `no_recommend` expected by ChannelRouter!
            action_map[cmd] = (
                "sync",
                {"source_id": sids[0] if sids else "", "no_recommend": no_rec},
            )
        elif cmd in ("/dnd", "/focus-mode"):
            parts = arg_rest.split()
            if not parts or parts[0].lower() not in ("on", "off"):
                self.console.print("[yellow]用法:[/yellow] `/dnd on|off [分钟]`")
                return True, False
            args_f: dict[str, object] = {"enabled": parts[0].lower() == "on"}
            if len(parts) >= 2 and parts[1].isdigit():
                args_f["minutes"] = int(parts[1])
            action_map[cmd] = ("focus_mode", args_f)
        elif cmd == "/choose":
            parts = arg_rest.split(maxsplit=2)
            if len(parts) < 2:
                self.console.print("[yellow]用法:[/yellow] `/choose <id> <A|B|defer|dismiss|mute>`")
                return True, False
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=DecisionResponseEvent(
                        target_kind="decision",
                        target_id=parts[0],
                        choice=parts[1],
                        note=parts[2] if len(parts) >= 3 else None,
                    ),
                )
            )
            render_outbound_events(self.console, events)
            await self.prompt_and_confirm_pending_action()
            return True, False
        elif cmd == "/cancel":
            active = self.client.last_client_state.active_target
            tid = arg_rest.split()[0] if arg_rest else (
                active.removeprefix("worker:") if active.startswith("worker:") else ""
            )
            if not tid:
                self.console.print("[yellow]用法:[/yellow] `/cancel <task_id>`")
                return True, False
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=WorkerRelayInputEvent(task_id=tid, action="cancel"),
                )
            )
            render_outbound_events(self.console, events)
            return True, False

        if cmd in action_map:
            act_name, act_args = action_map[cmd]
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action=act_name, args=act_args),
                )
            )
            render_outbound_events(self.console, events)
            return True, False

        self.console.print(
            f"[yellow]未知命令: {escape_markup(cmd)}[/yellow] "
            "（输入 `/help` 查看全部在线命令；离线批处理命令如 `praxis distill` / "
            "`praxis signals` / `praxis boundary list` 可直接在终端执行）"
        )
        return True, False

    async def send_message_turn(self, text: str) -> list[ChannelOutboundEvent]:
        attachments = list(self.pending_attachments)
        self.pending_attachments.clear()
        active = self.client.last_client_state.active_target

        if active.startswith("worker:") and self.background_worker_relays:
            try:
                events = await self.client.submit_background_relay(
                    ChannelInboundEnvelope(
                        meta=self.meta,
                        event=UserMessageEvent(text=text, attachments=attachments),
                    )
                )
            except Exception as exc:
                self.pending_attachments = attachments + self.pending_attachments
                self.console.print(
                    f"[red]后台 Worker 派发失败 ({type(exc).__name__}): "
                    f"{escape_markup(str(exc))}[/red]"
                )
                return []
            # M6: Restore pending attachments if worker did not accept/start the relay
            started = any(
                isinstance(e, WorkerStatusEvent) and e.phase == "started" for e in events
            )
            if not started and attachments:
                self.pending_attachments = attachments + self.pending_attachments
            render_outbound_events(self.console, events)
            return events

        req_id = uuid.uuid4().hex[:12]
        self._active_status = Status("[dim]思考中...[/dim]", console=self.console)
        self._active_status.start()
        reasoning_chars = 0
        started_text = False

        def _on_reasoning(delta: str) -> None:
            nonlocal reasoning_chars
            reasoning_chars += len(delta)
            if self._active_status is not None and not started_text:
                self._active_status.update(f"[dim]思考中 ({reasoning_chars} chars)...[/dim]")

        def _on_text(delta: str) -> None:
            nonlocal started_text
            if not started_text:
                self._stop_active_spinner()
                self.console.print("[bold blue]Praxis >[/bold blue] ", end="")
                started_text = True
            self.console.file.write(delta)
            self.console.file.flush()

        def _on_tool(name: str, args_json: str) -> None:
            nonlocal started_text
            self._stop_active_spinner()
            if started_text:
                self.console.file.write("\n")
                self.console.file.flush()
                started_text = False
            self.console.print(
                f"[dim]→ 只读查阅: {escape_markup(name)}({escape_markup(args_json)})[/dim]"
            )
            self._active_status = Status("[dim]分析查阅结果...[/dim]", console=self.console)
            self._active_status.start()

        try:
            events = await self.client.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=UserMessageEvent(text=text, attachments=attachments),
                ),
                on_text_delta=_on_text,
                on_reasoning_delta=_on_reasoning,
                on_tool_call=_on_tool,
                on_jit_escalate=self._interactive_jit_prompt,
                req_id=req_id,
            )
            self._stop_active_spinner()
            if started_text:
                self.console.file.write("\n\n")
                self.console.file.flush()
                non_reply = [e for e in events if not isinstance(e, AssistantReplyEvent)]
                render_outbound_events(self.console, non_reply)
            else:
                render_outbound_events(self.console, events)
            return events
        except (KeyboardInterrupt, asyncio.CancelledError):
            # B1: Cancel only this turn inside daemon so live engine.messages rolls back cleanly!
            self._stop_active_spinner()
            if started_text:
                self.console.file.write("\n")
                self.console.file.flush()
            await self.client.cancel_request(req_id)
            self.pending_attachments = attachments + self.pending_attachments
            self.console.print("[yellow]已中断当前回复（本轮与附件已回滚）。[/yellow]")
            return []
        except Exception as exc:
            self._stop_active_spinner()
            if started_text:
                self.console.file.write("\n")
                self.console.file.flush()
            self.pending_attachments = attachments + self.pending_attachments
            self.console.print(
                f"[red]内核请求失败 ({type(exc).__name__}): {escape_markup(str(exc))}[/red]"
            )
            return []

    async def run_repl(self) -> None:
        # H5: Wrap subscribe() and entire REPL inside try/finally so close() ALWAYS runs!
        try:
            status, state = await self.client.subscribe(self.meta)
            render_daemon_banner(self.console, status, active_target=state.active_target)

            if status.pending_decisions > 0:
                dec_events = await self.client.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=self.meta,
                        event=ControlActionEvent(action="list_decisions"),
                    )
                )
                cards = [e for e in dec_events if isinstance(e, DecisionCardEvent)]
                if cards:
                    render_outbound_events(self.console, cards)

            while self.client.connected:
                self.flush_pushed_notifications()
                st = self.client.last_client_state
                bg_hint = f" [bg:{len(st.running_workers)}]" if st.running_workers else ""
                att_hint = (
                    f" (+{len(self.pending_attachments)} att)" if self.pending_attachments else ""
                )
                prompt_label = (
                    f"[bold cyan]You{bg_hint}{att_hint} > [/bold cyan]"
                    if st.active_target == "main"
                    else (
                        f"[bold magenta]You \\[{escape_markup(st.active_target)}]"
                        f"{bg_hint}{att_hint} > [/bold magenta]"
                    )
                )
                try:
                    user_input = (
                        await asyncio.to_thread(self.console.input, prompt_label)
                    ).strip()
                except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
                    break

                if not user_input and not self.pending_attachments:
                    continue

                try:
                    handled, should_exit = await self.handle_slash_command(user_input)
                    if should_exit:
                        break
                    if handled:
                        continue

                    await self.send_message_turn(user_input)
                    await self.prompt_and_confirm_pending_action()
                except IpcDisconnectedError as exc:
                    self.console.print(
                        f"[bold red]与后台内核断开连接:[/bold red] {escape_markup(str(exc))}"
                    )
                    break
                except (PraxisError, TimeoutError) as exc:
                    self.console.print(f"[red]命令执行失败:[/red] {escape_markup(str(exc))}")
        finally:
            self._stop_active_spinner()
            still_connected = self.client.connected
            await self.client.close()
            if still_connected:
                self.console.print(
                    "[dim]已断开终端连接；Praxis 后台内核仍在运行"
                    "（`praxis status` 查看状态，`praxis stop` 关闭内核）。[/dim]"
                )
