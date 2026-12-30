"""Rich terminal CliChannel adapter: single-track ChannelRouter + non-blocking multi-Worker."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.status import Status

from praxis.channels.router import ChannelRouter, PendingAction
from praxis.chat import (
    ChatEngine,
    handle_chat_distill_command,
    handle_chat_worker_command,
    handle_unknown_slash_command,
    print_startup_banner,
    print_ticket_detail,
)
from praxis.errors import PraxisError
from praxis.schemas.approval import ApprovalTicket
from praxis.schemas.channel import (
    ApprovalCardEvent,
    AssistantReplyEvent,
    ChannelInboundEnvelope,
    ChannelMeta,
    ChannelOutboundEvent,
    ControlActionEvent,
    DecisionCardEvent,
    DecisionResponseEvent,
    DigestNoticeEvent,
    UserMessageEvent,
    WorkerRelayInputEvent,
    WorkerStatusEvent,
)
from praxis.schemas.signal import AttachmentRef
from praxis.storage.blobs import BlobStore
from praxis.storage.log_store import new_ulid
from praxis.workers.worktree_ops import diff_worktree, merge_worktree


class CliChannel:
    """Local trusted terminal Channel routed strictly through ChannelRouter."""

    def __init__(
        self,
        *,
        router: ChannelRouter,
        console: Console,
        blob_store: BlobStore | None = None,
        channel_id: str = "pc_cli",
        background_worker_relays: bool = True,
    ) -> None:
        self.router = router
        self.console = console
        self.blob_store = blob_store or router.blob_store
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

    def render_events(self, events: Sequence[ChannelOutboundEvent]) -> None:
        """Render typed ChannelOutboundEvents to the Rich terminal."""
        for ev in events:
            if isinstance(ev, AssistantReplyEvent):
                if ev.text:
                    self.console.print(
                        f"[bold blue]Praxis >[/bold blue] {escape_markup(ev.text)}\n"
                    )
            elif isinstance(ev, DigestNoticeEvent):
                body = "\n".join(f"  - {escape_markup(item)}" for item in ev.items)
                if body:
                    self.console.print(
                        Panel(body, title=escape_markup(ev.title), border_style="cyan")
                    )
                else:
                    self.console.print(f"[cyan]{escape_markup(ev.title)}[/cyan]")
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
                self.console.print(
                    Panel(
                        f"[{style}]phase={ev.phase}[/{style}]\n"
                        f"{escape_markup(ev.summary)}{extra}",
                        title=escape_markup(ev.label),
                    )
                )
            elif isinstance(ev, ApprovalCardEvent):
                if ev.ticket is not None and not ev.summary_only:
                    print_ticket_detail(self.console, ev.ticket)
                else:
                    self.console.print(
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
                self.console.print(
                    Panel("\n".join(lines), title=f"Decision {card.decision_id}")
                )

    def flush_background_notifications(self) -> list[ChannelOutboundEvent]:
        """Drain and display completed background WorkerStatusEvents without changing focus."""
        events = self.router.drain_background_events(self.meta.channel_id)
        if events:
            self.render_events(events)
        return events

    async def _interactive_jit_prompt(self, ticket: ApprovalTicket) -> bool:
        print_ticket_detail(self.console, ticket)
        engine = self.router.engine
        try:
            ans = (
                await asyncio.to_thread(
                    self.console.input,
                    "[bold yellow]批准本次 JIT 临时提权? [y/N]: [/bold yellow]",
                )
            ).strip()
        except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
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

    def _render_pending_action_panel(self, pending: PendingAction) -> None:
        if pending.kind == "dispatch_worker" and pending.plan is not None:
            plan = pending.plan
            repo_label = escape_markup(str(plan.target_repo)) if plan.target_repo else "(none)"
            ext_label = escape_markup(", ".join(plan.allowed_external_skills[:8])) or "(none)"
            body_lines = [
                f"Space:    {escape_markup(plan.target_space or 'default (conservative)')}",
                f"Backend:  {escape_markup(plan.backend)} ({plan.mode} / {plan.sandbox_profile})",
                f"Role:     {escape_markup(plan.role_profile)}",
                f"Repo:     {repo_label}",
                f"Skills:   {escape_markup(', '.join(plan.skills)) or '(none)'}",
                f"AllowExt: {ext_label}",
                f"Spec:     {escape_markup(plan.spec[:240])}",
            ]
            if plan.elevation_required_skills:
                body_lines.append(
                    f"[bold yellow]Elevation Needed (jit_escalate):[/bold yellow] "
                    f"{escape_markup(', '.join(plan.elevation_required_skills))}"
                )
            if plan.advisory_fail_closed_reason:
                body_lines.append(
                    f"[bold red]Fail-Closed:[/bold red] "
                    f"{escape_markup(plan.advisory_fail_closed_reason)}"
                )
            if plan.tainted_web_capability or pending.tainted or self.router.engine.taint.tainted:
                body_lines.append("[bold red][TAINTED][/bold red] 涉及公网/外部不可信输入")
            self.console.print(
                Panel("\n".join(body_lines), title="Deterministic DispatchPlan Confirmation")
            )
            return

        taint_line = (
            "\n[bold red][TAINTED][/bold red] 涉及外部不可信输入" if pending.tainted else ""
        )
        if pending.kind == "merge_worktree":
            self.console.print(
                Panel(
                    f"Action:    merge_worktree\n"
                    f"Task ID:   {escape_markup(pending.task_id or '-')}\n"
                    f"Preflight: {escape_markup(pending.summary)}{taint_line}",
                    title="Deterministic Merge Confirmation",
                )
            )
            return

        self.console.print(
            Panel(
                f"Action:   followup_worker\n"
                f"Task ID:  {escape_markup(pending.task_id or '-')}\n"
                f"Spec:     {escape_markup((pending.spec or '')[:240])}{taint_line}",
                title="Deterministic Followup Confirmation",
            )
        )

    async def prompt_and_confirm_pending_action(self) -> list[ChannelOutboundEvent]:
        """Deterministically prompt `[y/N]` and execute or cancel channel's PendingAction."""
        pending = self.router.get_pending_action(self.meta.channel_id)
        if pending is None:
            return []
        self._render_pending_action_panel(pending)
        try:
            ans = (
                await asyncio.to_thread(
                    self.console.input,
                    "[bold yellow]确认执行此操作? [y/N]: [/bold yellow]",
                )
            ).strip()
        except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
            ans = ""

        if ans.lower() not in ("y", "yes"):
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="cancel_action"),
                )
            )
            self.render_events(events)
            return events

        status = Status(f"[dim]正在执行已确认操作 ({pending.kind})...[/dim]", console=self.console)
        status.start()
        try:
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(
                        action="confirm_action",
                        args={"action_id": pending.action_id},
                    ),
                ),
                on_jit_escalate=self._interactive_jit_prompt,
            )
        finally:
            status.stop()
        self.render_events(events)
        return events

    def _resolve_focused_or_arg_task(self, arg_rest: str) -> str | None:
        tok = arg_rest.split()[0] if arg_rest.strip() else ""
        if tok:
            return self.router.resolve_worktree_id(tok)
        active = self.router.get_active_target(self.meta.channel_id)
        if active.startswith("worker:"):
            return active.removeprefix("worker:")
        return None

    async def handle_channel_command(self, user_input: str) -> bool:
        """Handle all channel-plane & router-backed slash commands on a single track."""
        cmd, _, arg_rest = user_input.partition(" ")
        arg_rest = arg_rest.strip()

        if cmd == "/targets":
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="list_targets"),
                )
            )
            self.render_events(events)
            return True

        if cmd == "/model":
            if not arg_rest:
                events = await self.router.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=self.meta,
                        event=ControlActionEvent(action="list_models"),
                    )
                )
                self.render_events(events)
                return True
            usage_hint = (
                "[yellow]用法:[/yellow] `/model <profile>` 或 "
                "`/model <role>=<profile|default>`"
            )
            if "=" in arg_rest:
                r_part, p_part = arg_rest.split("=", 1)
                role_tok = r_part.strip()
                prof_tok = p_part.strip()
                bad_pair = (
                    not role_tok
                    or not prof_tok
                    or len(role_tok.split()) > 1
                    or len(prof_tok.split()) > 1
                )
                if bad_pair:
                    self.console.print(usage_hint)
                    return True
                args_m: dict[str, object] = {"role": role_tok, "profile": prof_tok}
            else:
                toks = arg_rest.split()
                if len(toks) != 1:
                    self.console.print(usage_hint)
                    return True
                args_m = {"profile": toks[0]}
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="switch_model", args=args_m),
                )
            )
            self.render_events(events)
            return True

        if cmd == "/focus":
            if not arg_rest:
                active = self.router.get_active_target(self.meta.channel_id)
                self.console.print(
                    f"[cyan]当前焦点:[/cyan] {escape_markup(active)} "
                    "（切换: `/focus <序号|前后缀|main>`，查看列表: `/targets`）"
                )
                return True
            target_tok = arg_rest.split()[0]
            prev_target = self.router.get_active_target(self.meta.channel_id)
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="switch_target", args={"target": target_tok}),
                )
            )
            self.render_events(events)
            new_target = self.router.get_active_target(self.meta.channel_id)
            if new_target != prev_target and self.pending_attachments:
                self.console.print(
                    f"[yellow]提示: 当前仍有 {len(self.pending_attachments)} 个已挂载附件待发送"
                    "（如需清空请执行 `/attach-file clear`）。[/yellow]"
                )
            return True

        if cmd == "/handoff":
            parts = arg_rest.split()
            release = "--release" in parts
            pos = [p for p in parts if not p.startswith("--")]
            if not pos:
                self.console.print(
                    "[yellow]用法:[/yellow] `/handoff <目标channel_id> [target] [--release]`"
                )
                return True
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(
                        action="handoff",
                        args={
                            "to_channel": pos[0],
                            "target": pos[1] if len(pos) >= 2 else "",
                            "release": release,
                        },
                    ),
                )
            )
            self.render_events(events)
            return True

        if cmd == "/followup":
            parts = arg_rest.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                self.console.print(
                    "[yellow]用法: /followup <task_id|序号|后缀> <续改要求>[/yellow]"
                )
                return True
            raw_tid, follow_spec = parts[0], parts[1].strip()
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=WorkerRelayInputEvent(
                        task_id=raw_tid,
                        action="followup",
                        text=follow_spec,
                    ),
                ),
                on_jit_escalate=self._interactive_jit_prompt,
            )
            self.render_events(events)
            return True

        if cmd == "/cancel":
            try:
                tid = self._resolve_focused_or_arg_task(arg_rest)
            except (PraxisError, ValueError) as exc:
                self.console.print(f"[red]取消失败: {escape_markup(str(exc))}[/red]")
                return True
            if tid is None:
                self.console.print(
                    "[yellow]用法: /cancel [task_id|序号]（焦点在 Worker 时可省略）[/yellow]"
                )
                return True
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=WorkerRelayInputEvent(task_id=tid, action="cancel"),
                )
            )
            self.render_events(events)
            return True

        if cmd == "/diff":
            try:
                tid = self._resolve_focused_or_arg_task(arg_rest)
            except (PraxisError, ValueError) as exc:
                self.console.print(f"[red]Diff 失败: {escape_markup(str(exc))}[/red]")
                return True
            if tid is None:
                self.console.print(
                    "[yellow]用法: /diff [task_id|序号]（焦点在 Worker 时可省略）[/yellow]"
                )
                return True
            try:
                diff_text = diff_worktree(self.router.engine.config.workers.worktrees_root, tid)
                self.console.print(diff_text, markup=False)
            except (PraxisError, ValueError, OSError) as exc:
                self.console.print(f"[red]Diff 失败: {escape_markup(str(exc))}[/red]")
            return True

        if cmd == "/merge":
            try:
                tid = self._resolve_focused_or_arg_task(arg_rest)
            except (PraxisError, ValueError) as exc:
                self.console.print(f"[red]合入失败: {escape_markup(str(exc))}[/red]")
                return True
            if tid is None:
                self.console.print(
                    "[yellow]用法: /merge [task_id|序号]（焦点在 Worker 时可省略）[/yellow]"
                )
                return True
            if tid in self.router.running_worker_task_ids():
                self.console.print(
                    f"[yellow]Worker {escape_markup(tid)} 仍在后台运行中，"
                    "请等待完成或先 `/cancel` 后再合入。[/yellow]"
                )
                return True
            now = self.router.now()
            try:
                pre = merge_worktree(
                    self.router.engine.config.workers.worktrees_root,
                    tid,
                    log_store=self.router.engine.log_store,
                    index_db=self.router.engine.index_db,
                    now=now,
                    dry_run=True,
                )
            except (PraxisError, ValueError, OSError) as exc:
                self.console.print(f"[red]合入预检失败: {escape_markup(str(exc))}[/red]")
                return True
            if pre.has_conflicts:
                self.console.print(
                    f"[bold red]检测到合入冲突（主仓库未改动）:[/bold red] "
                    f"{escape_markup(pre.detail)}"
                )
                return True
            if "No changes to merge" in pre.detail:
                self.console.print(f"[dim]{escape_markup(pre.detail)}[/dim]")
                return True
            self.router.set_pending_action(
                self.meta.channel_id,
                PendingAction(
                    action_id=new_ulid(now),
                    kind="merge_worktree",
                    summary=pre.detail,
                    created_at=now,
                    expires_at=now + timedelta(minutes=30),
                    task_id=tid,
                ),
            )
            await self.prompt_and_confirm_pending_action()
            return True

        if cmd == "/attach-file":
            if not arg_rest:
                if self.pending_attachments:
                    names = ", ".join(
                        a.filename or a.url or a.attachment_id for a in self.pending_attachments
                    )
                    self.console.print(
                        f"[cyan]待随下条消息发送的附件:[/cyan] {escape_markup(names)} "
                        "[dim]（清空: `/attach-file clear`）[/dim]"
                    )
                else:
                    self.console.print(
                        "[yellow]用法: /attach-file <本地路径|URL|clear>[/yellow]"
                    )
                return True
            raw_arg = arg_rest.strip().strip('"').strip("'")
            if raw_arg.lower() == "clear":
                cleared = len(self.pending_attachments)
                self.pending_attachments.clear()
                self.console.print(f"[dim]已清空 {cleared} 个待发附件。[/dim]")
                return True
            now = self.router.now()
            if raw_arg.lower().startswith(("http://", "https://")):
                try:
                    ref = AttachmentRef(
                        attachment_id=new_ulid(now),
                        kind="url",
                        mime_type="text/uri-list",
                        size_bytes=len(raw_arg.encode("utf-8")),
                        url=raw_arg,
                        filename=raw_arg[:200],
                    )
                except ValueError as exc:
                    self.console.print(f"[red]无效 URL 附件: {escape_markup(str(exc))}[/red]")
                    return True
                self.pending_attachments.append(ref)
                self.console.print(
                    "[yellow]已挂载外部 URL 附件"
                    "（下轮将经 web_readonly 隔离并标 TAINTED）:[/yellow] "
                    f"{escape_markup(raw_arg)}"
                )
                return True

            if self.blob_store is None:
                self.console.print("[yellow]当前会话未挂载 BlobStore，无法挂载本地文件。[/yellow]")
                return True
            try:
                ref = self.blob_store.store_file(Path(raw_arg), now=now)
            except (PraxisError, ValueError, OSError) as exc:
                self.console.print(f"[red]附件入库失败: {escape_markup(str(exc))}[/red]")
                return True
            self.pending_attachments.append(ref)
            self.console.print(
                f"[green]已入库并挂载附件:[/green] {escape_markup(ref.filename)} "
                f"(kind={ref.kind}, id={ref.attachment_id}, bytes={ref.size_bytes})"
            )
            return True

        if cmd == "/status":
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="status"),
                )
            )
            self.render_events(events)
            return True

        if cmd == "/flush":
            try:
                events = await self.router.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=self.meta,
                        event=ControlActionEvent(action="flush"),
                    )
                )
                self.render_events(events)
            except (PraxisError, OSError, ValueError) as exc:
                self.console.print(f"[red]切帧结算失败: {escape_markup(str(exc))}[/red]")
            return True

        if cmd == "/sync":
            toks = arg_rest.split()
            no_rec = "--no-recommend" in toks
            pos = [t for t in toks if t != "--no-recommend"]
            target_sid = pos[0] if pos else None
            args_map: dict[str, object] = {}
            if target_sid:
                args_map["source_id"] = target_sid
            if no_rec:
                args_map["no_recommend"] = True
            status = Status("[dim]正在同步信息源并执行主动推荐检查...[/dim]", console=self.console)
            status.start()
            try:
                events = await self.router.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=self.meta,
                        event=ControlActionEvent(action="sync", args=args_map),
                    )
                )
            except Exception as exc:
                self.console.print(f"[red]信息源同步失败: {escape_markup(str(exc))}[/red]")
                return True
            finally:
                status.stop()
            self.render_events(events)
            return True

        if cmd == "/decisions":
            action_name = (
                "recommend" if arg_rest.lower() in ("run", "refresh") else "list_decisions"
            )
            status = (
                Status("[dim]正在执行跨源「必要 × 有用」决策推演...[/dim]", console=self.console)
                if action_name == "recommend"
                else None
            )
            if status is not None:
                status.start()
            try:
                events = await self.router.handle_envelope(
                    ChannelInboundEnvelope(
                        meta=self.meta,
                        event=ControlActionEvent(action=action_name),
                    )
                )
            except Exception as exc:
                self.console.print(f"[red]决策查询失败: {escape_markup(str(exc))}[/red]")
                return True
            finally:
                if status is not None:
                    status.stop()
            self.render_events(events)
            return True

        if cmd == "/choose":
            parts = arg_rest.split(maxsplit=2)
            if len(parts) < 2:
                self.console.print(
                    "[yellow]用法: /choose <decision_id|后缀> "
                    "<A|B|defer|dismiss|mute> [note][/yellow]"
                )
                return True
            did, choice_tok = parts[0], parts[1]
            note_text = parts[2].strip() if len(parts) > 2 and parts[2].strip() else None
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=DecisionResponseEvent(
                        target_kind="decision",
                        target_id=did,
                        choice=choice_tok,
                        note=note_text,
                    ),
                )
            )
            if self.router.get_pending_action(self.meta.channel_id) is not None:
                await self.prompt_and_confirm_pending_action()
            else:
                self.render_events(events)
            return True

        if cmd == "/dnd":
            toks = arg_rest.split()
            if not toks:
                args_dnd: dict[str, object] = {}
            else:
                flag = toks[0].lower()
                if flag not in ("on", "off"):
                    self.console.print("[yellow]用法: /dnd [on|off] [minutes][/yellow]")
                    return True
                args_dnd = {"enabled": flag == "on"}
                if flag == "on" and len(toks) > 1:
                    try:
                        args_dnd["minutes"] = int(toks[1])
                    except ValueError:
                        self.console.print("[yellow]分钟数必须为整数，例如 `/dnd on 90`[/yellow]")
                        return True
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="focus_mode", args=args_dnd),
                )
            )
            self.render_events(events)
            return True

        if cmd == "/approvals":
            args_app = {"approval_id": arg_rest.split()[0]} if arg_rest else {}
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=ControlActionEvent(action="list_approvals", args=args_app),
                )
            )
            self.render_events(events)
            return True

        if cmd in ("/approve", "/reject"):
            parts = arg_rest.split(maxsplit=1)
            if not parts or not parts[0]:
                hint = "/approve <id|后缀>" if cmd == "/approve" else "/reject <id|后缀> [reason]"
                self.console.print(f"[yellow]用法: {hint}[/yellow]")
                return True
            target_id = parts[0]
            note = parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=DecisionResponseEvent(
                        target_kind="approval",
                        target_id=target_id,
                        choice="approve" if cmd == "/approve" else "reject",
                        note=note,
                    ),
                )
            )
            self.render_events(events)
            return True

        return False

    async def send_message_turn(
        self,
        text: str,
        *,
        wait_for_worker: bool = True,
    ) -> list[ChannelOutboundEvent]:
        """Send a user message (+ queued attachments) through ChannelRouter."""
        attachments = list(self.pending_attachments)
        self.pending_attachments.clear()
        engine = self.router.engine
        active = self.router.get_active_target(self.meta.channel_id)

        if active != "main":
            envelope = ChannelInboundEnvelope(
                meta=self.meta,
                event=UserMessageEvent(text=text, attachments=attachments),
            )
            if not wait_for_worker:
                try:
                    events = self.router.submit_background_relay(envelope)
                except Exception as exc:
                    self.pending_attachments = attachments + self.pending_attachments
                    self.console.print(
                        f"[red]后台 Worker 启动失败 ({type(exc).__name__}): "
                        f"{escape_markup(str(exc))}[/red]"
                    )
                    return []
                # Restore attachments if background task did not start (e.g., busy or staging fail)
                started = any(
                    isinstance(e, WorkerStatusEvent) and e.phase == "started" for e in events
                )
                if not started and attachments:
                    self.pending_attachments = attachments + self.pending_attachments
                self.render_events(events)
                return events

            status = Status(
                f"[dim]正在向 {escape_markup(active)} 投递消息与附件...[/dim]",
                console=self.console,
            )
            status.start()
            try:
                events = await self.router.handle_envelope(
                    envelope,
                    on_jit_escalate=self._interactive_jit_prompt,
                )
            except (KeyboardInterrupt, asyncio.CancelledError):
                self.pending_attachments = attachments + self.pending_attachments
                self.console.print("[yellow]已中断 Worker 投递（附件已保留）。[/yellow]")
                return []
            except Exception as exc:
                self.pending_attachments = attachments + self.pending_attachments
                self.console.print(
                    f"[red]Worker 投递失败 ({type(exc).__name__}): "
                    f"{escape_markup(str(exc))}[/red]"
                )
                return []
            finally:
                status.stop()
            self.render_events(events)
            return events

        # Streaming main turn
        prev_len = len(engine.messages)
        prev_turns = engine.user_turns_in_epoch
        status_obj: Status | None = Status("[dim]思考中...[/dim]", console=self.console)
        status_obj.start()
        reasoning_chars = 0
        started_text = False

        def _stop_status() -> None:
            nonlocal status_obj
            if status_obj is not None:
                status_obj.stop()
                status_obj = None

        def _on_reasoning(delta: str) -> None:
            nonlocal reasoning_chars
            reasoning_chars += len(delta)
            if status_obj is not None and not started_text:
                status_obj.update(f"[dim]思考中 ({reasoning_chars} chars)...[/dim]")

        def _on_text(delta: str) -> None:
            nonlocal started_text
            if not started_text:
                _stop_status()
                self.console.print("[bold blue]Praxis >[/bold blue] ", end="")
                started_text = True
            self.console.file.write(delta)
            self.console.file.flush()

        def _on_tool(name: str, args_json: str) -> None:
            nonlocal status_obj, started_text
            _stop_status()
            if started_text:
                self.console.file.write("\n")
                self.console.file.flush()
                started_text = False
            self.console.print(
                f"[dim]→ 只读查阅: {escape_markup(name)}({escape_markup(args_json)})[/dim]"
            )
            status_obj = Status("[dim]分析查阅结果...[/dim]", console=self.console)
            status_obj.start()

        try:
            events = await self.router.handle_envelope(
                ChannelInboundEnvelope(
                    meta=self.meta,
                    event=UserMessageEvent(text=text, attachments=attachments),
                ),
                on_text_delta=_on_text,
                on_reasoning_delta=_on_reasoning,
                on_tool_call=_on_tool,
                on_jit_escalate=self._interactive_jit_prompt,
            )
            _stop_status()
            if started_text:
                self.console.file.write("\n\n")
                self.console.file.flush()
                non_reply = [e for e in events if not isinstance(e, AssistantReplyEvent)]
                self.render_events(non_reply)
            else:
                self.render_events(events)
            return events
        except (KeyboardInterrupt, asyncio.CancelledError):
            _stop_status()
            if started_text:
                self.console.file.write("\n")
                self.console.file.flush()
            del engine.messages[prev_len:]
            engine.user_turns_in_epoch = prev_turns
            engine.pending_dispatch_plan = None
            self.router.clear_pending_action(self.meta.channel_id)
            self.pending_attachments = attachments + self.pending_attachments
            self.console.print("[yellow]已中断当前回复（本轮与附件已回滚）。[/yellow]")
            return []
        except Exception as exc:
            _stop_status()
            if started_text:
                self.console.file.write("\n")
                self.console.file.flush()
            del engine.messages[prev_len:]
            engine.user_turns_in_epoch = prev_turns
            engine.pending_dispatch_plan = None
            self.router.clear_pending_action(self.meta.channel_id)
            self.pending_attachments = attachments + self.pending_attachments
            self.console.print(
                f"[red]请求失败 ({type(exc).__name__}): {escape_markup(str(exc))}[/red]"
            )
            return []

    async def run_repl(self) -> None:
        """Interactive terminal loop with cold-start recovery/refresh & non-blocking bg workers."""
        engine = self.router.engine
        state_refreshed = False

        # M4: Recover orphaned drafts + run proactive startup_refresh BEFORE banner & Epoch start!
        orphans = engine.list_orphaned_drafts()
        if orphans:
            self.console.print(
                f"[yellow]检测到 {len(orphans)} 份异常中断未结算草稿，正在自动恢复归档...[/yellow]"
            )
            try:
                recovered_ids = await engine.recover_orphaned_drafts()
                if recovered_ids:
                    state_refreshed = True
                    self.console.print(
                        f"[green]已恢复 {len(recovered_ids)} 份中断对话草稿[/green] "
                        f"({', '.join(recovered_ids)})"
                    )
            except Exception as exc:
                self.console.print(
                    f"[yellow]中断草稿自动恢复失败（原草稿已保留）: "
                    f"{escape_markup(str(exc))}[/yellow]"
                )

        startup_notices: list[ChannelOutboundEvent] = []
        if engine.source_pipeline is not None or engine.decision_recommender is not None:
            startup_status = Status(
                "[dim]正在检查 inbox / 本地信号与主动决策推荐...[/dim]",
                console=self.console,
            )
            startup_status.start()
            try:
                startup_events = await self.router.startup_refresh(meta=self.meta)
            finally:
                startup_status.stop()
            if startup_events:
                state_refreshed = True
                # Keep non-DecisionCard notices; banner renders ALL pending cards once cleanly!
                startup_notices = [
                    ev for ev in startup_events if not isinstance(ev, DecisionCardEvent)
                ]

        if state_refreshed and engine.user_turns_in_epoch == 0:
            engine.start_new_epoch(overlap_messages=[])

        print_startup_banner(engine, self.console)
        if startup_notices:
            self.render_events(startup_notices)

        try:
            while True:
                self.flush_background_notifications()

                active = self.router.get_active_target(self.meta.channel_id)
                running_cnt = len(self.router.running_worker_task_ids())
                bg_hint = f" [bg:{running_cnt}]" if running_cnt else ""
                att_hint = (
                    f" (+{len(self.pending_attachments)} att)" if self.pending_attachments else ""
                )
                prompt_label = (
                    f"[bold cyan]You{bg_hint}{att_hint} > [/bold cyan]"
                    if active == "main"
                    else (
                        f"[bold magenta]You \\[{escape_markup(active)}]"
                        f"{bg_hint}{att_hint} > [/bold magenta]"
                    )
                )
                try:
                    user_input = (
                        await asyncio.to_thread(self.console.input, prompt_label)
                    ).strip()
                except (EOFError, KeyboardInterrupt, asyncio.CancelledError):
                    user_input = "/exit"

                if not user_input and not self.pending_attachments:
                    continue

                cmd_head, _, _ = user_input.partition(" ")
                if cmd_head in ("/exit", "/quit"):
                    break

                if await self.handle_channel_command(user_input):
                    continue

                if await handle_chat_distill_command(engine, self.console, user_input):
                    continue

                if await handle_chat_worker_command(engine, self.console, user_input):
                    continue

                if handle_unknown_slash_command(self.console, user_input):
                    continue

                await self.send_message_turn(
                    user_input,
                    wait_for_worker=not self.background_worker_relays,
                )
                await self.prompt_and_confirm_pending_action()
        finally:
            if self.router.running_worker_task_ids():
                self.console.print("[dim]等待后台 Worker 收尾中...[/dim]")
            final_bg = await self.router.shutdown_background_tasks()
            if final_bg:
                self.render_events(final_bg)
            if engine.user_turns_in_epoch > 0:
                self.console.print("[dim]正在结算当前帧并更新 L1...[/dim]")
                try:
                    res = await engine.flush_epoch(rotate=False)
                    if res.settled:
                        self.console.print(
                            f"[green]结算完成[/green] digest={res.digest_event_id} "
                            f"projected={res.projected_events}"
                        )
                except (PraxisError, OSError, ValueError, KeyboardInterrupt) as exc:
                    self.console.print(
                        f"[red]退出结算失败（原始对话未覆盖旧 L1）: "
                        f"{escape_markup(str(exc))}[/red]"
                    )


async def run_interactive_chat(engine: ChatEngine, console: Console) -> None:
    """Convenience entrypoint delegating to CliChannel -> ChannelRouter."""
    router = ChannelRouter(engine=engine)
    cli = CliChannel(router=router, console=console)
    await cli.run_repl()
