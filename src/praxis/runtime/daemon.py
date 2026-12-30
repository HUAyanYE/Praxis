"""Persistent Praxis Kernel Daemon (Plan B C/S): single living micro-kernel over zero-port IPC."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from praxis.channels.router import ChannelRouter, PendingAction
from praxis.config import (
    PraxisConfig,
    daemon_log_path_for,
    runtime_descriptor_path_for,
)
from praxis.errors import ConfigError, PraxisError
from praxis.runtime.transport import (
    AsyncIpcConnection,
    AsyncIpcServer,
    IpcDisconnectedError,
    connect_ipc,
    default_ipc_endpoint,
    generate_auth_token,
    get_process_create_time,
    is_process_alive,
)
from praxis.schemas.approval import ApprovalTicket
from praxis.schemas.channel import (
    ChannelMeta,
    ChannelOutboundEvent,
    ChannelSecurityTier,
    DecisionCardEvent,
    UserMessageEvent,
)
from praxis.schemas.log import LogEvent, SystemAuditPayload
from praxis.schemas.runtime import (
    ChatHistoryItem,
    ClientStateSnapshot,
    DaemonStatusSnapshot,
    HistoryDigestBanner,
    IpcFamily,
    IpcFrame,
    IpcRequest,
    PendingActionSummary,
    RuntimeDescriptor,
)
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.host_security import harden_file_permissions
from praxis.storage.log_store import new_ulid

logger = logging.getLogger("praxis.daemon")
_MAX_DESCRIPTOR_BYTES = 65_536


def load_runtime_descriptor(home: Path) -> RuntimeDescriptor | None:
    """Read `~/.praxis/runtime.json` safely without following symlinks."""
    path = runtime_descriptor_path_for(home)
    try:
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return None
        if st.st_size > _MAX_DESCRIPTOR_BYTES:
            return None
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        fd = os.open(str(path), flags)
        try:
            raw = os.read(fd, _MAX_DESCRIPTOR_BYTES + 1)
        finally:
            os.close(fd)
        if len(raw) > _MAX_DESCRIPTOR_BYTES:
            return None
        return RuntimeDescriptor.model_validate_json(raw.decode("utf-8"))
    except Exception:
        return None


def is_descriptor_alive(desc: RuntimeDescriptor) -> bool:
    """Verify descriptor PID is alive AND matches creation timestamp (anti-PID-recycle)."""
    return is_process_alive(desc.pid, expected_create_time=desc.pid_create_time)


def cleanup_stale_descriptor(home: Path) -> bool:
    """Remove `~/.praxis/runtime.json` if the recorded daemon process is dead."""
    desc_path = runtime_descriptor_path_for(home)
    with file_lock(desc_path):
        desc = load_runtime_descriptor(home)
        if desc is None:
            return False
        if is_descriptor_alive(desc):
            return False
        with contextlib.suppress(OSError):
            desc_path.unlink()
        if desc.ipc_family == "AF_UNIX":
            expected_sock = (home.expanduser().resolve() / "runtime.sock").resolve()
            with contextlib.suppress(OSError):
                cand = Path(desc.ipc_address).resolve()
                if cand == expected_sock and cand.exists():
                    st = os.lstat(cand)
                    if stat.S_ISSOCK(st.st_mode):
                        cand.unlink()
        return True


def _summarize_pending_action(
    pending: PendingAction | None,
    *,
    engine_tainted: bool,
) -> PendingActionSummary | None:
    if pending is None:
        return None
    if pending.kind == "dispatch_worker" and pending.plan is not None:
        plan = pending.plan
        repo_label = str(plan.target_repo) if plan.target_repo else "(none)"
        ext_label = ", ".join(plan.allowed_external_skills[:8]) or "(none)"
        lines = [
            f"Space:    {plan.target_space or 'default (conservative)'}",
            f"Backend:  {plan.backend} ({plan.mode} / {plan.sandbox_profile})",
            f"Role:     {plan.role_profile}",
            f"Repo:     {repo_label}",
            f"Skills:   {', '.join(plan.skills) or '(none)'}",
            f"AllowExt: {ext_label}",
            f"Spec:     {plan.spec[:240]}",
        ]
        if plan.elevation_required_skills:
            lines.append(
                f"Elevation Needed (jit_escalate): {', '.join(plan.elevation_required_skills)}"
            )
        if plan.advisory_fail_closed_reason:
            lines.append(f"Fail-Closed: {plan.advisory_fail_closed_reason}")
        tainted = bool(plan.tainted_web_capability or pending.tainted or engine_tainted)
        return PendingActionSummary(
            action_id=pending.action_id,
            kind="dispatch_worker",
            title="Deterministic DispatchPlan Confirmation",
            lines=lines,
            tainted=tainted,
        )
    if pending.kind == "merge_worktree":
        return PendingActionSummary(
            action_id=pending.action_id,
            kind="merge_worktree",
            title="Deterministic Merge Confirmation",
            lines=[
                "Action:    merge_worktree",
                f"Task ID:   {pending.task_id or '-'}",
                f"Preflight: {pending.summary}",
            ],
            tainted=pending.tainted,
        )
    return PendingActionSummary(
        action_id=pending.action_id,
        kind="followup_worker",
        title="Deterministic Followup Confirmation",
        lines=[
            "Action:  followup_worker",
            f"Task ID: {pending.task_id or '-'}",
            f"Spec:    {(pending.spec or '')[:240]}",
        ],
        tainted=pending.tainted,
    )


@dataclass(eq=False)
class _ConnectedClient:
    conn: AsyncIpcConnection
    channel_id: str = "pc_cli"
    subscribed: bool = False
    meta: ChannelMeta | None = None
    max_allowed_tier: ChannelSecurityTier = "remote_relayed"
    bound_tier: ChannelSecurityTier | None = None
    bound_owner_verified: bool | None = None
    pending_jit: dict[str, asyncio.Future[bool]] = field(
        default_factory=dict[str, asyncio.Future[bool]]
    )
    in_flight_by_id: dict[str, asyncio.Task[None]] = field(
        default_factory=dict[str, asyncio.Task[None]]
    )


class PraxisDaemon:
    """Single authoritative Praxis micro-kernel runtime hosting ChannelRouter & scheduler."""

    def __init__(
        self,
        *,
        home: Path,
        config: PraxisConfig,
        router: ChannelRouter,
        scheduler_enabled: bool = True,
        sync_interval_sec: int | None = None,
        ipc_address: str | None = None,
    ) -> None:
        self.home = home.expanduser().resolve()
        self.config = config
        self.router = router
        self.scheduler_enabled = scheduler_enabled
        self.sync_interval_sec = (
            sync_interval_sec
            if sync_interval_sec is not None
            else config.runtime.sync_interval_sec
        )
        default_addr, default_family = default_ipc_endpoint(self.home)
        self.ipc_address = ipc_address or default_addr
        self.ipc_family: IpcFamily = default_family
        self.auth_token = generate_auth_token()
        self.local_role_token = generate_auth_token()
        self.mobile_e2ee_role_token = generate_auth_token()
        self.remote_bridge_role_token = generate_auth_token()
        self.log_file = daemon_log_path_for(self.home)

        self.started_at: datetime | None = None
        self.last_sync_at: datetime | None = None
        self.last_recommend_at: datetime | None = None
        self.last_error: str | None = None

        self._shutdown_event = asyncio.Event()
        self._shutdown_force = False
        self._stop_threads_event = threading.Event()
        self._clients: set[_ConnectedClient] = set()
        self._envelope_lock = asyncio.Lock()
        self._server: AsyncIpcServer | None = None
        self._scheduler_task: asyncio.Task[None] | None = None
        self._bg_pusher_task: asyncio.Task[None] | None = None
        self._gateway_task: asyncio.Task[None] | None = None
        self._gateway: Any = None
        self._descriptor_written = False

    def _now(self) -> datetime:
        return datetime.now(self.config.timezone.zoneinfo())

    def _refresh_model_router(self) -> None:
        mrouter = self.router.engine.model_router
        if mrouter is not None:
            with contextlib.suppress(Exception):
                mrouter.reload()

    def status_snapshot(self) -> DaemonStatusSnapshot:
        now = self._now()
        self._refresh_model_router()
        uptime = (now - self.started_at).total_seconds() if self.started_at is not None else 0.0
        engine = self.router.engine
        active_model = (
            engine.model_router.active_summary() if engine.model_router is not None else "(legacy)"
        )
        pending_approvals = (
            len(engine.approval_queue.list_pending(now=now))
            if engine.approval_queue is not None
            else 0
        )
        pending_decisions = (
            len(engine.decision_recommender.decision_store.list_pending(now=now))
            if engine.decision_recommender is not None
            else 0
        )
        return DaemonStatusSnapshot(
            running=not self._shutdown_event.is_set(),
            pid=os.getpid(),
            started_at=self.started_at,
            uptime_sec=max(0.0, uptime),
            ipc_address=self.ipc_address,
            ipc_family=self.ipc_family,
            active_model=active_model,
            connected_clients=len(self._clients),
            running_workers=sorted(self.router.running_worker_task_ids()),
            pending_approvals=pending_approvals,
            pending_decisions=pending_decisions,
            last_sync_at=self.last_sync_at,
            last_recommend_at=self.last_recommend_at,
            last_error=self.last_error,
            scheduler_enabled=self.scheduler_enabled,
            sync_interval_sec=self.sync_interval_sec,
            log_file=str(self.log_file),
        )

    def client_state_snapshot(self, channel_id: str) -> ClientStateSnapshot:
        self._refresh_model_router()
        engine = self.router.engine
        active_model = (
            engine.model_router.active_summary() if engine.model_router is not None else "(legacy)"
        )
        pending = self.router.get_pending_action(channel_id)
        return ClientStateSnapshot(
            active_target=self.router.get_active_target(channel_id),
            running_workers=sorted(self.router.running_worker_task_ids()),
            pending_action=_summarize_pending_action(
                pending, engine_tainted=engine.taint.tainted
            ),
            active_model=active_model,
        )

    def _start_ipc_and_publish_locked(self, loop: asyncio.AbstractEventLoop) -> AsyncIpcServer:
        """Hold singleton file lock across alive check -> IPC bind -> runtime.json write (B2)."""
        desc_path = runtime_descriptor_path_for(self.home)
        with file_lock(desc_path):
            existing = load_runtime_descriptor(self.home)
            if existing is not None and existing.pid != os.getpid() and is_descriptor_alive(
                existing
            ):
                raise ConfigError(
                    f"Praxis daemon is already running (pid={existing.pid}, "
                    f"ipc={existing.ipc_address}). Run `praxis stop` first."
                )
            server = AsyncIpcServer(
                address=self.ipc_address,
                family=self.ipc_family,
                auth_token=self.auth_token,
                on_client=self._handle_client,
            )
            server.start(loop)
            now = self._now()
            self.started_at = now
            desc = RuntimeDescriptor(
                pid=os.getpid(),
                pid_create_time=get_process_create_time(os.getpid()),
                started_at=now,
                ipc_address=self.ipc_address,
                ipc_family=self.ipc_family,
                auth_token=self.auth_token,
                local_role_token=self.local_role_token,
                mobile_e2ee_role_token=self.mobile_e2ee_role_token,
                remote_bridge_role_token=self.remote_bridge_role_token,
                home=str(self.home),
                log_file=str(self.log_file),
            )
            atomic_write_text(desc_path, desc.model_dump_json(indent=2) + "\n")
            harden_file_permissions(desc_path)
            self._descriptor_written = True
            return server

    def _remove_descriptor(self) -> None:
        if not self._descriptor_written:
            return
        desc_path = runtime_descriptor_path_for(self.home)
        with file_lock(desc_path):
            existing = load_runtime_descriptor(self.home)
            if existing is not None and existing.pid == os.getpid():
                with contextlib.suppress(OSError):
                    desc_path.unlink()
            self._descriptor_written = False

    def _append_audit(self, action: str, detail: str) -> None:
        now = self._now()
        with contextlib.suppress(Exception):
            self.router.engine.log_store.append(
                LogEvent(
                    id=new_ulid(now),
                    ts=now,
                    kind="system_audit",
                    trust="derived",
                    payload=SystemAuditPayload(action=action, detail=detail, related_ids=[]),
                ),
                force=True,
            )

    def _apply_role_token(self, client: _ConnectedClient, role_token: str | None) -> None:
        """Bind connection ceiling tier from a daemon-issued role token (C1, before lock)."""
        if not role_token or client.bound_tier is not None:
            return
        tok = role_token.strip()
        if hmac.compare_digest(tok, self.local_role_token):
            client.max_allowed_tier = "local_trusted"
        elif hmac.compare_digest(tok, self.mobile_e2ee_role_token):
            client.max_allowed_tier = "remote_e2ee_owned"
        elif hmac.compare_digest(tok, self.remote_bridge_role_token):
            client.max_allowed_tier = "remote_relayed"

    @staticmethod
    def _enforce_client_tier(
        client: _ConnectedClient,
        meta: ChannelMeta,
    ) -> ChannelMeta:
        """Bind connection tier & owner_verified monotonically within role ceiling (C1/H2)."""
        rank: dict[ChannelSecurityTier, int] = {
            "remote_relayed": 0,
            "remote_e2ee_owned": 1,
            "local_trusted": 2,
        }
        ceiling = client.bound_tier if client.bound_tier is not None else client.max_allowed_tier
        effective_tier = meta.security_tier
        downgraded = False
        if rank[effective_tier] > rank[ceiling]:
            effective_tier = ceiling
            downgraded = True

        if client.bound_tier is None:
            client.bound_tier = effective_tier

        effective_owner = False if downgraded else meta.owner_verified
        if client.bound_owner_verified is None:
            client.bound_owner_verified = effective_owner
        elif not client.bound_owner_verified:
            effective_owner = False

        if (
            effective_tier != meta.security_tier
            or effective_owner != meta.owner_verified
            or downgraded
        ):
            return meta.model_copy(
                update={
                    "security_tier": effective_tier,
                    "owner_verified": effective_owner,
                    "supports_local_tty": (
                        False if effective_tier != "local_trusted" else meta.supports_local_tty
                    ),
                    "remote_allow_host_cmd": False if downgraded else meta.remote_allow_host_cmd,
                }
            )
        return meta

    async def broadcast_events(
        self,
        events: list[ChannelOutboundEvent],
        *,
        target_channel_id: str | None = None,
    ) -> None:
        """Push events concurrently with per-client timeout so slow peers never stall (H5)."""
        if not events:
            return
        targets: list[_ConnectedClient] = []
        for client in list(self._clients):
            if not client.subscribed:
                continue
            if target_channel_id is not None and client.channel_id != target_channel_id:
                continue
            targets.append(client)
        if not targets:
            return

        async def _send_one(client: _ConnectedClient) -> _ConnectedClient | None:
            # Fail-closed default if client meta is missing (H2)
            meta = client.meta or ChannelMeta(
                channel_id=client.channel_id,
                security_tier="remote_relayed",
                owner_verified=False,
            )
            sanitized = [self.router.sanitize_outbound(ev, meta) for ev in events]
            frame = IpcFrame(
                req_id=None,
                kind="push_events",
                events=sanitized,
                client_state=self.client_state_snapshot(client.channel_id),
            )
            try:
                await asyncio.wait_for(client.conn.send_model(frame), timeout=2.0)
                return None
            except Exception:
                return client

        results = await asyncio.gather(*[_send_one(c) for c in targets])
        for dead_client in results:
            if dead_client is not None:
                self._clients.discard(dead_client)
                dead_client.conn.close()

    async def _bg_pusher_loop(self) -> None:
        """Forward completed background worker events promptly to subscribed IPC clients."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(0.35)
            except asyncio.CancelledError:
                break
            subscribed_channels = {c.channel_id for c in list(self._clients) if c.subscribed}
            for cid in subscribed_channels:
                drained = self.router.drain_background_events(cid)
                if drained:
                    await self.broadcast_events(drained, target_channel_id=cid)

    async def _scheduler_loop(self) -> None:
        """Periodic background Source sync + proactive DecisionRecommender tick."""
        if not self.scheduler_enabled or self.sync_interval_sec <= 0:
            return
        logger.info("Daemon scheduler active (interval=%ds).", self.sync_interval_sec)
        while not self._shutdown_event.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=float(self.sync_interval_sec),
                )
                break
            except TimeoutError:
                pass
            except asyncio.CancelledError:
                break
            await self.run_scheduled_tick()

    async def maybe_auto_flush_idle(self) -> bool:
        """Silently settle an active Epoch after idle timeout or across a local calendar day."""
        engine = self.router.engine
        if engine.user_turns_in_epoch <= 0 or engine.last_turn_at is None:
            return False
        tz = self.config.timezone.zoneinfo()
        now = self._now()
        idle_min = self.config.runtime.idle_flush_minutes
        is_idle = idle_min > 0 and (now - engine.last_turn_at) >= timedelta(minutes=idle_min)
        is_cross_day = engine.last_turn_at.astimezone(tz).date() < now.astimezone(tz).date()
        if not (is_idle or is_cross_day):
            return False

        reason = "cross_day" if is_cross_day else f"idle>={idle_min}m"
        async with self._envelope_lock:
            # Re-check under lock in case a new message or manual flush arrived concurrently
            locked_turn: datetime | None = getattr(engine, "last_turn_at", None)
            if engine.user_turns_in_epoch <= 0 or locked_turn is None:
                return False
            now_locked = self._now()
            still_idle = idle_min > 0 and (now_locked - locked_turn) >= timedelta(
                minutes=idle_min
            )
            still_cross_day = (
                locked_turn.astimezone(tz).date() < now_locked.astimezone(tz).date()
            )
            if not (still_idle or still_cross_day):
                return False
            self._refresh_model_router()
            try:
                res = await engine.flush_epoch(rotate=True)
                if res.settled:
                    logger.info(
                        "Auto-flushed active epoch (%s): digest=%s projected=%d",
                        reason,
                        res.digest_event_id,
                        res.projected_events,
                    )
                return res.settled
            except Exception as exc:
                self.last_error = f"auto_flush: {exc}"[:240]
                logger.warning("Daemon idle auto-flush error (%s): %s", reason, exc)
                return False

    async def run_scheduled_tick(self) -> list[ChannelOutboundEvent]:
        """Run idle auto-flush + background Source sync + proactive DecisionRecommender tick."""
        await self.maybe_auto_flush_idle()

        engine = self.router.engine
        if engine.source_pipeline is None and engine.decision_recommender is None:
            return []
        emitted: list[ChannelOutboundEvent] = []
        async with self._envelope_lock:
            self._refresh_model_router()
            now = self._now()
            try:
                if engine.source_pipeline is not None:
                    await engine.source_pipeline.sync_all(now=now)
                    self.last_sync_at = now
                if self.config.runtime.recommend_on_sync and (
                    engine.decision_recommender is not None
                ):
                    rec = await engine.decision_recommender.recommend(now=now)
                    self.last_recommend_at = now
                    for card in rec.cards_created:
                        emitted.append(DecisionCardEvent(card=card))
                self.last_error = None
            except Exception as exc:
                self.last_error = f"scheduler: {exc}"[:240]
                logger.warning("Daemon scheduled tick error: %s", exc)
        if emitted:
            await self.broadcast_events(emitted)
        return emitted

    def request_shutdown(self, *, force: bool = False) -> None:
        if force:
            self._shutdown_force = True
        self._shutdown_event.set()

    async def _safe_send(self, conn: AsyncIpcConnection, frame: IpcFrame) -> bool:
        try:
            await asyncio.wait_for(conn.send_model(frame), timeout=3.0)
            return True
        except (IpcDisconnectedError, TimeoutError, Exception):
            return False

    async def _handle_client(self, conn: AsyncIpcConnection) -> None:
        client = _ConnectedClient(conn=conn)
        self._clients.add(client)
        loop = asyncio.get_running_loop()
        try:
            while not self._shutdown_event.is_set() and not conn.closed:
                try:
                    req = await conn.recv_model(IpcRequest, stop_event=self._stop_threads_event)
                except Exception:
                    break

                # Fast-path: JIT response MUST resolve immediately without waiting on locks
                if req.kind == "jit_response":
                    tid = (req.jit_ticket_id or "").strip()
                    fut = client.pending_jit.pop(tid, None)
                    if fut is not None and not fut.done():
                        fut.set_result(bool(req.jit_approved))
                    await self._safe_send(
                        conn, IpcFrame(req_id=req.req_id, kind="ok", detail="jit_received")
                    )
                    continue

                # Fast-path: Cancel a single in-flight request cleanly without dropping session (B1)
                if req.kind == "cancel_req":
                    target_id = (req.target_req_id or "").strip()
                    in_flight_task = client.in_flight_by_id.get(target_id)
                    if in_flight_task is not None and not in_flight_task.done():
                        in_flight_task.cancel()
                    await self._safe_send(
                        conn, IpcFrame(req_id=req.req_id, kind="ok", detail="cancel_requested")
                    )
                    continue

                if req.kind == "ping":
                    if not await self._safe_send(
                        conn, IpcFrame(req_id=req.req_id, kind="ok", detail="pong")
                    ):
                        break
                    continue

                if req.kind == "status":
                    if not await self._safe_send(
                        conn,
                        IpcFrame(
                            req_id=req.req_id,
                            kind="status",
                            status=self.status_snapshot(),
                        ),
                    ):
                        break
                    continue

                # Bind role capability token if presented before connection tier is locked (C1)
                if req.role_token:
                    self._apply_role_token(client, req.role_token)

                if req.kind == "subscribe":
                    sub_meta = req.meta or ChannelMeta(
                        channel_id=req.channel_id,
                        security_tier="remote_relayed",
                        owner_verified=False,
                    )
                    enforced = self._enforce_client_tier(client, sub_meta)
                    client.channel_id = enforced.channel_id
                    client.subscribed = True
                    client.meta = enforced
                    if not await self._safe_send(
                        conn,
                        IpcFrame(
                            req_id=req.req_id,
                            kind="status",
                            status=self.status_snapshot(),
                            client_state=self.client_state_snapshot(enforced.channel_id),
                        ),
                    ):
                        break
                    # Fan out any queued background worker events for this channel immediately (M2)
                    queued = self.router.drain_background_events(enforced.channel_id)
                    if queued:
                        await self.broadcast_events(queued, target_channel_id=enforced.channel_id)
                    continue

                if req.kind == "history":
                    # Only owner-verified or local_trusted sessions may read owner chat history
                    is_owner = (
                        client.bound_tier == "local_trusted"
                        or (
                            client.bound_tier is None
                            and client.max_allowed_tier == "local_trusted"
                        )
                        or client.bound_owner_verified is True
                    )
                    items_out: list[ChatHistoryItem] = []
                    digest_out: HistoryDigestBanner | None = None
                    if is_owner:
                        raw_items, raw_digest = self.router.engine.recent_history_snapshot(
                            max_messages=req.max_messages
                        )
                        items_out = [
                            ChatHistoryItem(role=r, content=c) for r, c in raw_items
                        ]
                        if raw_digest is not None:
                            d_id, d_ts, d_sum, d_dec = raw_digest
                            digest_out = HistoryDigestBanner(
                                digest_id=d_id,
                                ts=d_ts,
                                summary=d_sum,
                                decisions=d_dec,
                            )
                    if not await self._safe_send(
                        conn,
                        IpcFrame(
                            req_id=req.req_id,
                            kind="history_sync",
                            history_items=items_out,
                            latest_digest=digest_out,
                            client_state=self.client_state_snapshot(client.channel_id),
                        ),
                    ):
                        break
                    continue

                if req.kind == "get_state":
                    target_cid = (
                        client.channel_id
                        if client.bound_tier != "local_trusted"
                        else req.channel_id
                    )
                    if not await self._safe_send(
                        conn,
                        IpcFrame(
                            req_id=req.req_id,
                            kind="client_state",
                            client_state=self.client_state_snapshot(target_cid),
                        ),
                    ):
                        break
                    continue

                if req.kind == "drain_bg":
                    if (
                        client.bound_tier != "local_trusted"
                        and req.channel_id != client.channel_id
                    ):
                        await self._safe_send(
                            conn,
                            IpcFrame(
                                req_id=req.req_id,
                                kind="error",
                                error=f"{client.bound_tier} clients cannot drain another channel.",
                            ),
                        )
                        continue
                    drained = self.router.drain_background_events(req.channel_id)
                    meta_bg = client.meta or ChannelMeta(
                        channel_id=req.channel_id,
                        security_tier="remote_relayed",
                        owner_verified=False,
                    )
                    sanitized_bg = [self.router.sanitize_outbound(ev, meta_bg) for ev in drained]
                    if not await self._safe_send(
                        conn,
                        IpcFrame(
                            req_id=req.req_id,
                            kind="outbound_events",
                            events=sanitized_bg,
                        ),
                    ):
                        break
                    continue

                if req.kind == "shutdown":
                    can_shutdown = (
                        client.max_allowed_tier == "local_trusted"
                        and client.bound_tier in (None, "local_trusted")
                    )
                    if not can_shutdown:
                        tier_label = client.bound_tier or client.max_allowed_tier
                        await self._safe_send(
                            conn,
                            IpcFrame(
                                req_id=req.req_id,
                                kind="error",
                                error=(
                                    f"{tier_label} clients are not permitted to stop daemon."
                                ),
                            ),
                        )
                        continue
                    await self._safe_send(
                        conn,
                        IpcFrame(
                            req_id=req.req_id,
                            kind="ok",
                            detail="Daemon shutdown initiated.",
                        ),
                    )
                    self.request_shutdown(force=req.force)
                    break

                # Dispatch long-running requests concurrently so jit_response / cancel_req stay live
                t = loop.create_task(self._dispatch_async_request(client, req))
                client.in_flight_by_id[req.req_id] = t
                t.add_done_callback(
                    lambda _done, rid=req.req_id: client.in_flight_by_id.pop(rid, None)
                )
        finally:
            for fut in client.pending_jit.values():
                if not fut.done():
                    fut.set_result(False)
            client.pending_jit.clear()
            tasks = list(client.in_flight_by_id.values())
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            client.in_flight_by_id.clear()
            self._clients.discard(client)
            conn.close()

    async def _dispatch_async_request(self, client: _ConnectedClient, req: IpcRequest) -> None:
        conn = client.conn
        loop = asyncio.get_running_loop()
        try:
            if req.kind == "startup_refresh":
                # Fail-closed default if meta omitted (H2)
                raw_meta = req.meta or ChannelMeta(
                    channel_id=req.channel_id,
                    security_tier="remote_relayed",
                    owner_verified=False,
                )
                meta = self._enforce_client_tier(client, raw_meta)
                async with self._envelope_lock:
                    self._refresh_model_router()
                    events = await self.router.startup_refresh(meta=meta)
                    self.last_sync_at = self._now()
                    self.last_recommend_at = self.last_sync_at
                await self._safe_send(
                    conn,
                    IpcFrame(
                        req_id=req.req_id,
                        kind="outbound_events",
                        events=events,
                        client_state=self.client_state_snapshot(meta.channel_id),
                    ),
                )
                return

            if req.kind == "submit_bg_relay":
                if req.envelope is None:
                    raise ConfigError("submit_bg_relay requires an envelope.")
                enforced_meta = self._enforce_client_tier(client, req.envelope.meta)
                env_bg = req.envelope.model_copy(update={"meta": enforced_meta})
                async with self._envelope_lock:
                    self._refresh_model_router()
                    events = self.router.submit_background_relay(env_bg)
                await self._safe_send(
                    conn,
                    IpcFrame(
                        req_id=req.req_id,
                        kind="outbound_events",
                        events=events,
                        client_state=self.client_state_snapshot(env_bg.meta.channel_id),
                    ),
                )
                return

            if req.kind == "envelope":
                if req.envelope is None:
                    raise ConfigError("envelope request requires an envelope payload.")
                enforced_meta = self._enforce_client_tier(client, req.envelope.meta)
                env = req.envelope.model_copy(update={"meta": enforced_meta})
                stream_queue: asyncio.Queue[IpcFrame | None] = asyncio.Queue()

                async def _pump_stream() -> None:
                    while True:
                        item = await stream_queue.get()
                        if item is None:
                            break
                        if not await self._safe_send(conn, item):
                            break

                pump_task = asyncio.create_task(_pump_stream())

                def _on_text(delta: str) -> None:
                    if delta:
                        stream_queue.put_nowait(
                            IpcFrame(req_id=req.req_id, kind="text_delta", delta=delta)
                        )

                def _on_reasoning(delta: str) -> None:
                    if delta:
                        stream_queue.put_nowait(
                            IpcFrame(req_id=req.req_id, kind="reasoning_delta", delta=delta)
                        )

                def _on_tool(name: str, args_json: str) -> None:
                    stream_queue.put_nowait(
                        IpcFrame(
                            req_id=req.req_id,
                            kind="tool_call",
                            tool_name=name,
                            tool_args_json=args_json,
                        )
                    )

                async def _on_jit(ticket: ApprovalTicket) -> bool:
                    if env.meta.security_tier != "local_trusted" or conn.closed:
                        return False
                    fut: asyncio.Future[bool] = loop.create_future()
                    client.pending_jit[ticket.approval_id] = fut
                    cancelled_exc: asyncio.CancelledError | None = None
                    approved = False
                    try:
                        sent = await self._safe_send(
                            conn,
                            IpcFrame(
                                req_id=req.req_id,
                                kind="jit_request",
                                jit_ticket=ticket,
                            ),
                        )
                        if sent:
                            approved = await asyncio.wait_for(fut, timeout=300.0)
                    except asyncio.CancelledError as exc:
                        cancelled_exc = exc
                        approved = False
                    except (TimeoutError, Exception):
                        approved = False
                    finally:
                        client.pending_jit.pop(ticket.approval_id, None)
                    q = self.router.engine.approval_queue
                    if q is not None:
                        if approved:
                            q.approve(ticket.approval_id, now=self._now())
                        else:
                            with contextlib.suppress(Exception):
                                q.reject(
                                    ticket.approval_id,
                                    reason="Denied, cancelled, or timed out via IPC client",
                                    now=self._now(),
                                )
                    if cancelled_exc is not None:
                        raise cancelled_exc
                    return approved and q is not None

                engine = self.router.engine
                is_user_turn = isinstance(env.event, UserMessageEvent)
                try:
                    async with self._envelope_lock:
                        self._refresh_model_router()
                        prev_len = len(engine.messages)
                        prev_turns = engine.user_turns_in_epoch
                        try:
                            events = await self.router.handle_envelope(
                                env,
                                on_text_delta=_on_text,
                                on_reasoning_delta=_on_reasoning,
                                on_tool_call=_on_tool,
                                on_jit_escalate=_on_jit,
                            )
                        except BaseException:
                            # B1: Roll back partial conversation turn on cancel/disconnect/error!
                            if is_user_turn:
                                del engine.messages[prev_len:]
                                engine.user_turns_in_epoch = prev_turns
                                engine.pending_dispatch_plan = None
                                self.router.clear_pending_action(env.meta.channel_id)
                            raise
                finally:
                    stream_queue.put_nowait(None)
                    try:
                        await asyncio.wait_for(pump_task, timeout=1.0)
                    except (TimeoutError, asyncio.CancelledError, Exception):
                        pump_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await pump_task

                await self._safe_send(
                    conn,
                    IpcFrame(
                        req_id=req.req_id,
                        kind="outbound_events",
                        events=events,
                        client_state=self.client_state_snapshot(env.meta.channel_id),
                    ),
                )
                # Immediately deliver queued handoff cards if destination channel is subscribed
                if (
                    getattr(env.event, "kind", None) == "control_action"
                    and getattr(env.event, "action", None) == "handoff"
                ):
                    to_cid = str(getattr(env.event, "args", {}).get("to_channel") or "").strip()
                    if to_cid and any(
                        c.subscribed and c.channel_id == to_cid for c in list(self._clients)
                    ):
                        queued_h = self.router.drain_background_events(to_cid)
                        if queued_h:
                            await self.broadcast_events(queued_h, target_channel_id=to_cid)
                return

            await self._safe_send(
                conn,
                IpcFrame(
                    req_id=req.req_id,
                    kind="error",
                    error=f"Unsupported IPC request kind: {req.kind!r}",
                ),
            )
        except (PraxisError, ValueError) as exc:
            await self._safe_send(conn, IpcFrame(req_id=req.req_id, kind="error", error=str(exc)))
        except asyncio.CancelledError:
            await self._safe_send(
                conn,
                IpcFrame(req_id=req.req_id, kind="error", error="Request cancelled."),
            )
            raise
        except Exception as exc:
            logger.exception("Unhandled daemon request error (%s)", req.kind)
            await self._safe_send(
                conn,
                IpcFrame(
                    req_id=req.req_id,
                    kind="error",
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )

    async def serve(self) -> None:
        """Win singleton lock, bind IPC, recover orphaned drafts, and run until shutdown."""
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        loop = asyncio.get_running_loop()

        # B2: Singleton check + IPC bind + runtime.json publish atomically under file_lock!
        server = self._start_ipc_and_publish_locked(loop)
        self._server = server
        try:
            # Recover orphaned drafts ONLY after winning the singleton lock (B2)
            with contextlib.suppress(Exception):
                orphans = self.router.engine.list_orphaned_drafts()
                if orphans:
                    recovered = await self.router.engine.recover_orphaned_drafts()
                    if recovered:
                        logger.info("Recovered %d orphaned draft(s): %s", len(recovered), recovered)

            self._append_audit(
                "daemon_started",
                f"pid={os.getpid()} ipc={self.ipc_address} family={self.ipc_family}",
            )
            logger.info(
                "Praxis daemon started (pid=%d, ipc=%s, family=%s).",
                os.getpid(),
                self.ipc_address,
                self.ipc_family,
            )

            for sig_name in ("SIGINT", "SIGTERM"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    with contextlib.suppress(NotImplementedError, ValueError, RuntimeError):
                        loop.add_signal_handler(sig, self.request_shutdown)

            self._bg_pusher_task = asyncio.create_task(self._bg_pusher_loop())
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())

            # Auto-start outbound E2EE Mobile Gateway if [mobile].relay_url is configured!
            relay_url = self.config.mobile.relay_url.strip()
            if relay_url:
                try:
                    from praxis.config import env_path_for
                    from praxis.mobile.gateway import MobileE2EEGateway
                    from praxis.models.secrets import SecretResolver

                    relay_token = SecretResolver(env_path_for(self.home)).get_optional(
                        self.config.mobile.relay_host_token_env
                    )
                    gw = MobileE2EEGateway(
                        home=self.home,
                        config=self.config,
                        relay_url=relay_url,
                        relay_host_token=relay_token,
                        daemon_role_token=self.mobile_e2ee_role_token,
                    )
                    self._gateway = gw
                    self._gateway_task = asyncio.create_task(gw.run_forever())
                    logger.info("Auto-started E2EE mobile gateway -> %s", relay_url)
                except Exception as exc:
                    logger.warning("Skipping E2EE mobile gateway auto-start: %s", exc)

            await self._shutdown_event.wait()
        finally:
            logger.info("Praxis daemon shutting down (force=%s)...", self._shutdown_force)
            self._stop_threads_event.set()
            if self._gateway is not None:
                with contextlib.suppress(Exception):
                    self._gateway.request_stop()
            for bg_t in (self._gateway_task, self._scheduler_task, self._bg_pusher_task):
                if bg_t is not None and not bg_t.done():
                    bg_t.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await bg_t

            # H3: Flush active Epoch on graceful shutdown so turns are not left as drafts
            if not self._shutdown_force and self.router.engine.user_turns_in_epoch > 0:
                with contextlib.suppress(Exception):
                    async with self._envelope_lock:
                        await asyncio.wait_for(
                            self.router.engine.flush_epoch(rotate=False),
                            timeout=min(10.0, self.config.runtime.graceful_shutdown_sec),
                        )

            drain_timeout = (
                0.5 if self._shutdown_force else self.config.runtime.graceful_shutdown_sec
            )
            with contextlib.suppress(Exception):
                await self.router.shutdown_background_tasks(timeout_sec=drain_timeout)

            for c in list(self._clients):
                c.conn.close()
            self._clients.clear()

            await server.stop()
            self._server = None

            self._remove_descriptor()
            self._append_audit("daemon_stopped", f"pid={os.getpid()} force={self._shutdown_force}")
            logger.info("Praxis daemon stopped cleanly.")


def spawn_daemon_background(
    *,
    home: Path,
    scheduler_enabled: bool = True,
    sync_interval_sec: int | None = None,
    wait_ready_sec: float = 10.0,
) -> RuntimeDescriptor:
    """Spawn detached Praxis Kernel Daemon process and wait until live IPC ping succeeds."""
    resolved_home = home.expanduser().resolve()
    cleanup_stale_descriptor(resolved_home)

    desc_path = runtime_descriptor_path_for(resolved_home)
    log_path = daemon_log_path_for(resolved_home)
    # M4: Redirect raw child stdout/stderr to daemon.boot.log so RotatingFileHandler on
    # daemon.log never fails Windows rename due to a second open handle.
    boot_log_path = log_path.parent / "daemon.boot.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "praxis.runtime.daemon_entry",
        "--home",
        str(resolved_home),
    ]
    if not scheduler_enabled:
        cmd.append("--no-scheduler")
    if sync_interval_sec is not None:
        cmd.extend(["--sync-interval", str(sync_interval_sec)])

    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        flags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        popen_kwargs["creationflags"] = flags
    else:
        popen_kwargs["start_new_session"] = True

    with file_lock(desc_path):
        existing = load_runtime_descriptor(resolved_home)
        if existing is not None and is_descriptor_alive(existing):
            raise ConfigError(
                f"Praxis daemon is already running (pid={existing.pid}, "
                f"ipc={existing.ipc_address})."
            )
        with boot_log_path.open("a", encoding="utf-8") as boot_fp:
            proc = subprocess.Popen(cmd, stdout=boot_fp, stderr=boot_fp, **popen_kwargs)

    # Single event loop for readiness polling (L4)
    async def _wait_ready() -> RuntimeDescriptor:
        deadline = time.monotonic() + wait_ready_sec
        while time.monotonic() < deadline:
            desc = load_runtime_descriptor(resolved_home)
            if desc is not None and is_descriptor_alive(desc):
                try:
                    conn = await connect_ipc(
                        address=desc.ipc_address,
                        family=desc.ipc_family,
                        auth_token=desc.auth_token,
                        timeout_sec=1.0,
                    )
                    try:
                        await conn.send_model(IpcRequest(req_id="boot_ping", kind="ping"))
                        resp = await asyncio.wait_for(conn.recv_model(IpcFrame), timeout=1.5)
                        if resp.kind == "ok":
                            return desc
                    finally:
                        conn.close()
                except Exception:
                    pass
            if proc.poll() is not None and desc is None:
                raise ConfigError(
                    f"Praxis daemon exited prematurely (code={proc.returncode}). "
                    f"Inspect {boot_log_path} or `praxis logs`."
                )
            await asyncio.sleep(0.15)
        raise ConfigError(
            f"Timed out waiting for Praxis daemon (pid={proc.pid}) to become ready. "
            f"Inspect {log_path} / {boot_log_path} via `praxis logs`."
        )

    return asyncio.run(_wait_ready())
