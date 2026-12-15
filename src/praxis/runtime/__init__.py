"""Praxis Kernel Runtime Plane (Plan B C/S): zero-port Named Pipe / AF_UNIX Daemon & Client."""

from __future__ import annotations

from praxis.runtime.cli_attach import DaemonCliClient, format_uptime
from praxis.runtime.client import DaemonClient, inspect_daemon_status, stop_running_daemon
from praxis.runtime.daemon import (
    PraxisDaemon,
    cleanup_stale_descriptor,
    load_runtime_descriptor,
    spawn_daemon_background,
)
from praxis.runtime.transport import (
    AsyncIpcConnection,
    AsyncIpcServer,
    IpcDisconnectedError,
    connect_ipc,
    default_ipc_endpoint,
    generate_auth_token,
    is_process_alive,
    terminate_process,
)

__all__ = [
    "AsyncIpcConnection",
    "AsyncIpcServer",
    "DaemonCliClient",
    "DaemonClient",
    "IpcDisconnectedError",
    "PraxisDaemon",
    "cleanup_stale_descriptor",
    "connect_ipc",
    "default_ipc_endpoint",
    "format_uptime",
    "generate_auth_token",
    "inspect_daemon_status",
    "is_process_alive",
    "load_runtime_descriptor",
    "spawn_daemon_background",
    "stop_running_daemon",
    "terminate_process",
]
