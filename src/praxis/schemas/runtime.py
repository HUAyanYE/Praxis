"""Schemas for Praxis Kernel Daemon runtime descriptor, status, and zero-port IPC frames."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from praxis.schemas.approval import ApprovalTicket
from praxis.schemas.channel import (
    ChannelInboundEnvelope,
    ChannelMeta,
    ChannelOutboundEvent,
)

IpcFamily = Literal["AF_PIPE", "AF_UNIX"]

IpcRequestKind = Literal[
    "ping",
    "status",
    "subscribe",
    "startup_refresh",
    "envelope",
    "submit_bg_relay",
    "drain_bg",
    "get_state",
    "history",
    "jit_response",
    "cancel_req",
    "shutdown",
]

IpcFrameKind = Literal[
    "ok",
    "error",
    "text_delta",
    "reasoning_delta",
    "tool_call",
    "outbound_events",
    "push_events",
    "history_sync",
    "jit_request",
    "status",
    "client_state",
]


class ChatHistoryItem(BaseModel):
    """Single clean conversation message synced to attached clients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16_000)


class HistoryDigestBanner(BaseModel):
    """Lightweight archived epoch summary banner rendered at top of restored timelines."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    digest_id: str = Field(min_length=1, max_length=64)
    ts: datetime
    summary: str = Field(min_length=1, max_length=2_000)
    decisions: list[str] = Field(default_factory=list[str])


class RuntimeDescriptor(BaseModel):
    """Atomic `~/.praxis/runtime.json` describing the running local Praxis Kernel Daemon."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pid: int = Field(ge=1)
    pid_create_time: int | None = None
    started_at: datetime
    ipc_address: str = Field(min_length=1, max_length=512)
    ipc_family: IpcFamily
    auth_token: str = Field(min_length=32, max_length=128)
    local_role_token: str = Field(default="", max_length=128)
    mobile_e2ee_role_token: str = Field(default="", max_length=128)
    remote_bridge_role_token: str = Field(default="", max_length=128)
    home: str = Field(min_length=1, max_length=1024)
    log_file: str = Field(min_length=1, max_length=1024)
    version: str = Field(default="0.1.0", max_length=64)


class DaemonStatusSnapshot(BaseModel):
    """Live runtime telemetry snapshot for `praxis status`, `/daemon`, and startup banners."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    running: bool
    pid: int | None = None
    started_at: datetime | None = None
    uptime_sec: float = 0.0
    ipc_address: str = ""
    ipc_family: str = ""
    active_model: str = ""
    connected_clients: int = 0
    running_workers: list[str] = Field(default_factory=list[str])
    pending_approvals: int = 0
    pending_decisions: int = 0
    last_sync_at: datetime | None = None
    last_recommend_at: datetime | None = None
    last_error: str | None = None
    scheduler_enabled: bool = True
    sync_interval_sec: int = 300
    log_file: str = ""


class PendingActionSummary(BaseModel):
    """Serializable summary of a channel's pending deterministic confirmation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str = ""
    kind: Literal["dispatch_worker", "merge_worktree", "followup_worker"]
    title: str
    lines: list[str] = Field(default_factory=list[str])
    tainted: bool = False


class ClientStateSnapshot(BaseModel):
    """Lightweight live state snapshot for attached thin CLI clients."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active_target: str = "main"
    running_workers: list[str] = Field(default_factory=list[str])
    pending_action: PendingActionSummary | None = None
    active_model: str = ""


class IpcRequest(BaseModel):
    """Client -> Daemon JSON-only IPC frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    req_id: str = Field(min_length=1, max_length=64)
    kind: IpcRequestKind
    channel_id: str = Field(default="pc_cli", max_length=64)
    meta: ChannelMeta | None = None
    envelope: ChannelInboundEnvelope | None = None
    jit_ticket_id: str | None = None
    jit_approved: bool | None = None
    target_req_id: str | None = None
    role_token: str | None = Field(default=None, max_length=128)
    max_messages: int = Field(default=40, ge=1, le=200)
    force: bool = False


class IpcFrame(BaseModel):
    """Daemon -> Client JSON-only IPC frame (response, streaming delta, JIT prompt, or push)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    req_id: str | None = None
    kind: IpcFrameKind
    delta: str = ""
    tool_name: str = ""
    tool_args_json: str = ""
    events: list[ChannelOutboundEvent] = Field(default_factory=list[ChannelOutboundEvent])
    history_items: list[ChatHistoryItem] = Field(default_factory=list[ChatHistoryItem])
    latest_digest: HistoryDigestBanner | None = None
    status: DaemonStatusSnapshot | None = None
    client_state: ClientStateSnapshot | None = None
    jit_ticket: ApprovalTicket | None = None
    detail: str = ""
    error: str | None = None
