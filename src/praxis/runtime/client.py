"""Thin async IPC client for attaching CLI / bridges to a running Praxis Kernel Daemon."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from praxis.config import runtime_descriptor_path_for
from praxis.errors import ConfigError, PraxisError
from praxis.runtime.daemon import (
    cleanup_stale_descriptor,
    is_descriptor_alive,
    load_runtime_descriptor,
)
from praxis.runtime.transport import (
    AsyncIpcConnection,
    IpcDisconnectedError,
    connect_ipc,
    terminate_process,
)
from praxis.schemas.approval import ApprovalTicket
from praxis.schemas.channel import (
    ChannelInboundEnvelope,
    ChannelMeta,
    ChannelOutboundEvent,
)
from praxis.schemas.runtime import (
    ChatHistoryItem,
    ClientStateSnapshot,
    DaemonStatusSnapshot,
    HistoryDigestBanner,
    IpcFrame,
    IpcRequest,
    RuntimeDescriptor,
)


@dataclass
class _PendingCall:
    future: asyncio.Future[IpcFrame]
    on_text_delta: Callable[[str], None] | None = None
    on_reasoning_delta: Callable[[str], None] | None = None
    on_tool_call: Callable[[str, str], None] | None = None
    on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None


class DaemonClient:
    """Async multiplexed client talking to PraxisDaemon over zero-port Named Pipe / AF_UNIX."""

    def __init__(
        self,
        *,
        descriptor: RuntimeDescriptor,
        conn: AsyncIpcConnection,
        role_token: str | None = None,
    ) -> None:
        self.descriptor = descriptor
        self._conn = conn
        self._role_token = role_token
        self._pending: dict[str, _PendingCall] = {}
        self._push_queue: list[ChannelOutboundEvent] = []
        self._stop_event = threading.Event()
        self._reader_task: asyncio.Task[None] | None = None
        self._jit_tasks: set[asyncio.Task[None]] = set()
        self.last_client_state: ClientStateSnapshot = ClientStateSnapshot()

    @classmethod
    async def connect(
        cls,
        home: Path,
        *,
        timeout_sec: float = 3.0,
        role: Literal["local", "mobile_e2ee", "remote_bridge"] = "local",
        role_token: str | None = None,
    ) -> DaemonClient:
        resolved_home = home.expanduser().resolve()
        desc = load_runtime_descriptor(resolved_home)
        if desc is None or not is_descriptor_alive(desc):
            cleanup_stale_descriptor(resolved_home)
            raise IpcDisconnectedError(
                "Praxis daemon is not running. Run `praxis start` to start the background kernel."
            )
        conn = await connect_ipc(
            address=desc.ipc_address,
            family=desc.ipc_family,
            auth_token=desc.auth_token,
            timeout_sec=timeout_sec,
        )
        effective_role_tok = role_token
        if effective_role_tok is None:
            if role == "local":
                effective_role_tok = desc.local_role_token or None
            elif role == "mobile_e2ee":
                effective_role_tok = desc.mobile_e2ee_role_token or None
            else:
                effective_role_tok = desc.remote_bridge_role_token or None
        client = cls(descriptor=desc, conn=conn, role_token=effective_role_tok)
        client._reader_task = asyncio.create_task(client._recv_loop())
        return client

    @property
    def connected(self) -> bool:
        return not self._conn.closed

    def drain_pushed_events(self) -> list[ChannelOutboundEvent]:
        events = list(self._push_queue)
        self._push_queue.clear()
        return events

    async def close(self) -> None:
        self._stop_event.set()
        self._conn.close()
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader_task
        for t in list(self._jit_tasks):
            t.cancel()
        if self._jit_tasks:
            await asyncio.gather(*list(self._jit_tasks), return_exceptions=True)
        self._jit_tasks.clear()
        for pending in list(self._pending.values()):
            if not pending.future.done():
                pending.future.set_exception(IpcDisconnectedError("Disconnected from daemon."))
        self._pending.clear()

    async def _recv_loop(self) -> None:
        try:
            while not self._stop_event.is_set() and not self._conn.closed:
                frame = await self._conn.recv_model(IpcFrame, stop_event=self._stop_event)
                if frame.client_state is not None:
                    self.last_client_state = frame.client_state

                if frame.kind == "push_events":
                    self._push_queue.extend(frame.events)
                    continue

                req_id = frame.req_id
                if req_id is None or req_id not in self._pending:
                    continue
                call = self._pending[req_id]

                if frame.kind == "text_delta":
                    if call.on_text_delta is not None and frame.delta:
                        call.on_text_delta(frame.delta)
                    continue
                if frame.kind == "reasoning_delta":
                    if call.on_reasoning_delta is not None and frame.delta:
                        call.on_reasoning_delta(frame.delta)
                    continue
                if frame.kind == "tool_call":
                    if call.on_tool_call is not None and frame.tool_name:
                        call.on_tool_call(frame.tool_name, frame.tool_args_json)
                    continue
                if frame.kind == "jit_request" and frame.jit_ticket is not None:
                    task = asyncio.create_task(self._handle_jit_request(call, frame.jit_ticket))
                    self._jit_tasks.add(task)
                    task.add_done_callback(self._jit_tasks.discard)
                    continue

                self._pending.pop(req_id, None)
                if not call.future.done():
                    if frame.kind == "error":
                        call.future.set_exception(PraxisError(frame.error or "Daemon error"))
                    else:
                        call.future.set_result(frame)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            for pending in list(self._pending.values()):
                if not pending.future.done():
                    pending.future.set_exception(
                        IpcDisconnectedError(f"Daemon connection lost: {exc}")
                    )
            self._pending.clear()

    async def _handle_jit_request(self, call: _PendingCall, ticket: ApprovalTicket) -> None:
        approved = False
        if call.on_jit_escalate is not None:
            try:
                approved = bool(await call.on_jit_escalate(ticket))
            except Exception:
                approved = False
        with contextlib.suppress(Exception):
            await self._conn.send_model(
                IpcRequest(
                    req_id=f"jit_{uuid.uuid4().hex[:8]}",
                    kind="jit_response",
                    jit_ticket_id=ticket.approval_id,
                    jit_approved=approved,
                )
            )

    async def _rpc(
        self,
        req: IpcRequest,
        *,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
        timeout_sec: float | None = None,
    ) -> IpcFrame:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[IpcFrame] = loop.create_future()
        self._pending[req.req_id] = _PendingCall(
            future=fut,
            on_text_delta=on_text_delta,
            on_reasoning_delta=on_reasoning_delta,
            on_tool_call=on_tool_call,
            on_jit_escalate=on_jit_escalate,
        )
        try:
            await self._conn.send_model(req)
            if timeout_sec is not None:
                return await asyncio.wait_for(fut, timeout=timeout_sec)
            return await fut
        finally:
            self._pending.pop(req.req_id, None)

    async def ping(self) -> bool:
        frame = await self._rpc(
            IpcRequest(req_id=uuid.uuid4().hex[:12], kind="ping"),
            timeout_sec=3.0,
        )
        return frame.kind == "ok"

    async def status(self) -> DaemonStatusSnapshot:
        frame = await self._rpc(
            IpcRequest(req_id=uuid.uuid4().hex[:12], kind="status"),
            timeout_sec=5.0,
        )
        if frame.status is None:
            raise IpcDisconnectedError("Daemon returned status frame without payload.")
        return frame.status

    async def subscribe(
        self,
        meta: ChannelMeta,
    ) -> tuple[DaemonStatusSnapshot, ClientStateSnapshot]:
        frame = await self._rpc(
            IpcRequest(
                req_id=uuid.uuid4().hex[:12],
                kind="subscribe",
                channel_id=meta.channel_id,
                meta=meta,
                role_token=self._role_token,
            ),
            timeout_sec=5.0,
        )
        if frame.status is None:
            raise IpcDisconnectedError("Daemon returned subscribe frame without status.")
        state = frame.client_state or ClientStateSnapshot()
        self.last_client_state = state
        return frame.status, state

    async def cancel_request(self, target_req_id: str) -> None:
        with contextlib.suppress(Exception):
            await self._conn.send_model(
                IpcRequest(
                    req_id=f"c_{uuid.uuid4().hex[:8]}",
                    kind="cancel_req",
                    target_req_id=target_req_id,
                )
            )

    async def get_state(self, channel_id: str) -> ClientStateSnapshot:
        frame = await self._rpc(
            IpcRequest(req_id=uuid.uuid4().hex[:12], kind="get_state", channel_id=channel_id),
            timeout_sec=5.0,
        )
        state = frame.client_state or ClientStateSnapshot()
        self.last_client_state = state
        return state

    async def get_history(
        self,
        *,
        max_messages: int = 40,
    ) -> tuple[list[ChatHistoryItem], HistoryDigestBanner | None]:
        frame = await self._rpc(
            IpcRequest(
                req_id=uuid.uuid4().hex[:12],
                kind="history",
                max_messages=max_messages,
                role_token=self._role_token,
            ),
            timeout_sec=5.0,
        )
        return list(frame.history_items), frame.latest_digest

    async def startup_refresh(self, meta: ChannelMeta) -> list[ChannelOutboundEvent]:
        frame = await self._rpc(
            IpcRequest(
                req_id=uuid.uuid4().hex[:12],
                kind="startup_refresh",
                channel_id=meta.channel_id,
                meta=meta,
                role_token=self._role_token,
            ),
            timeout_sec=120.0,
        )
        return list(frame.events)

    async def handle_envelope(
        self,
        envelope: ChannelInboundEnvelope,
        *,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
        req_id: str | None = None,
    ) -> list[ChannelOutboundEvent]:
        frame = await self._rpc(
            IpcRequest(
                req_id=req_id or uuid.uuid4().hex[:12],
                kind="envelope",
                channel_id=envelope.meta.channel_id,
                envelope=envelope,
                role_token=self._role_token,
            ),
            on_text_delta=on_text_delta,
            on_reasoning_delta=on_reasoning_delta,
            on_tool_call=on_tool_call,
            on_jit_escalate=on_jit_escalate,
        )
        return list(frame.events)

    async def submit_background_relay(
        self,
        envelope: ChannelInboundEnvelope,
    ) -> list[ChannelOutboundEvent]:
        frame = await self._rpc(
            IpcRequest(
                req_id=uuid.uuid4().hex[:12],
                kind="submit_bg_relay",
                channel_id=envelope.meta.channel_id,
                envelope=envelope,
                role_token=self._role_token,
            ),
            timeout_sec=15.0,
        )
        return list(frame.events)

    async def drain_background_events(self, channel_id: str) -> list[ChannelOutboundEvent]:
        frame = await self._rpc(
            IpcRequest(req_id=uuid.uuid4().hex[:12], kind="drain_bg", channel_id=channel_id),
            timeout_sec=5.0,
        )
        return list(frame.events)

    async def request_shutdown(self, *, force: bool = False) -> str:
        frame = await self._rpc(
            IpcRequest(
                req_id=uuid.uuid4().hex[:12],
                kind="shutdown",
                role_token=self._role_token,
                force=force,
            ),
            timeout_sec=5.0,
        )
        return frame.detail or "Shutdown requested."


async def inspect_daemon_status(home: Path) -> DaemonStatusSnapshot:
    """Return live DaemonStatusSnapshot if running, else a clean stopped snapshot."""
    resolved_home = home.expanduser().resolve()
    desc = load_runtime_descriptor(resolved_home)
    if desc is None or not is_descriptor_alive(desc):
        cleanup_stale_descriptor(resolved_home)
        return DaemonStatusSnapshot(running=False)
    try:
        client = await DaemonClient.connect(resolved_home, timeout_sec=2.0)
        try:
            return await client.status()
        finally:
            await client.close()
    except Exception as exc:
        alive = is_descriptor_alive(desc)
        if not alive:
            cleanup_stale_descriptor(resolved_home)
            return DaemonStatusSnapshot(running=False)
        return DaemonStatusSnapshot(
            running=True,
            pid=desc.pid,
            started_at=desc.started_at,
            ipc_address=desc.ipc_address,
            ipc_family=desc.ipc_family,
            last_error=f"IPC unreachable: {exc}",
            log_file=desc.log_file,
        )


async def stop_running_daemon(
    home: Path,
    *,
    force: bool = False,
    timeout_sec: float = 12.0,
) -> tuple[bool, str]:
    """Gracefully stop the running Praxis Kernel Daemon (with PID-verified force fallback)."""
    resolved_home = home.expanduser().resolve()
    desc = load_runtime_descriptor(resolved_home)
    if desc is None:
        return False, "Praxis daemon is not running."
    if not is_descriptor_alive(desc):
        cleanup_stale_descriptor(resolved_home)
        return False, f"Cleaned stale runtime descriptor (dead/recycled pid={desc.pid})."

    ipc_sent = False
    try:
        client = await DaemonClient.connect(resolved_home, timeout_sec=2.0)
        try:
            await client.request_shutdown(force=force)
            ipc_sent = True
        finally:
            await client.close()
    except Exception:
        ipc_sent = False

    deadline = time.monotonic() + timeout_sec
    if ipc_sent:
        while time.monotonic() < deadline:
            if not is_descriptor_alive(desc):
                cleanup_stale_descriptor(resolved_home)
                return True, f"Praxis daemon (pid={desc.pid}) stopped cleanly."
            await asyncio.sleep(0.15)

    if force:
        killed = terminate_process(desc.pid, expected_create_time=desc.pid_create_time)
        if killed:
            for _ in range(20):
                if not is_descriptor_alive(desc):
                    break
                await asyncio.sleep(0.1)
            with contextlib.suppress(OSError):
                runtime_descriptor_path_for(resolved_home).unlink()
            return True, f"Force-terminated Praxis daemon (pid={desc.pid})."
        if not is_descriptor_alive(desc):
            cleanup_stale_descriptor(resolved_home)
            return True, f"Cleaned stale daemon descriptor (pid={desc.pid} already exited)."
        raise ConfigError(f"Failed to force-terminate daemon pid={desc.pid}.")

    raise ConfigError(
        f"Praxis daemon (pid={desc.pid}) did not stop within {timeout_sec:.0f}s. "
        "Retry with `praxis stop --force`."
    )
