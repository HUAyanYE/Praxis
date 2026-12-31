"""Zero-port local IPC transport: Windows Named Pipe (`AF_PIPE`) & POSIX `AF_UNIX`.

Security invariants:
- Zero TCP ports opened (browser JS / DNS Rebinding cannot reach Named Pipe or AF_UNIX).
- 256-bit HMAC-SHA256 `authkey` challenge-response on every connection before any app data.
- Strictly UTF-8 JSON bytes via `send_bytes`/`recv_bytes` (NEVER pickle `send`/`recv`).
- Bounded 4 MiB max frame size; periodic poll loop so cancellation never hangs on Windows.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import hashlib
import multiprocessing
import multiprocessing.connection as mp_conn
import os
import secrets
import sys
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from praxis.errors import ConfigError, PraxisError
from praxis.schemas.runtime import IpcFamily

MAX_IPC_FRAME_BYTES = 4 * 1024 * 1024
_POLL_SLICE_SEC = 0.2


def generate_auth_token() -> str:
    """Return a fresh 256-bit random hex auth token for IPC challenge-response."""
    return secrets.token_hex(32)


def default_ipc_endpoint(home: Path) -> tuple[str, IpcFamily]:
    """Derive a deterministic local zero-port IPC endpoint scoped to `home`."""
    resolved = str(home.expanduser().resolve())
    if sys.platform == "win32":
        digest = hashlib.sha256(resolved.lower().encode("utf-8")).hexdigest()[:16]
        return rf"\\.\pipe\praxis-{digest}", "AF_PIPE"
    return str(home.expanduser().resolve() / "runtime.sock"), "AF_UNIX"


def get_process_create_time(pid: int) -> int | None:
    """Return an OS-level process creation timestamp token for PID-recycle protection."""
    if pid <= 0:
        return None
    if sys.platform == "win32":
        try:
            class _FILETIME(ctypes.Structure):
                _fields_ = [
                    ("dwLowDateTime", ctypes.c_uint32),
                    ("dwHighDateTime", ctypes.c_uint32),
                ]

            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            process_query_limited = 0x1000
            handle = kernel32.OpenProcess(process_query_limited, False, int(pid))
            if not handle:
                return None
            try:
                ct, et, kt, ut = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
                ok = kernel32.GetProcessTimes(
                    handle,
                    ctypes.byref(ct),
                    ctypes.byref(et),
                    ctypes.byref(kt),
                    ctypes.byref(ut),
                )
                if not ok:
                    return None
                return (int(ct.dwHighDateTime) << 32) | int(ct.dwLowDateTime)
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_text.rfind(")")
        if rparen < 0:
            return None
        fields = stat_text[rparen + 2 :].split()
        # Field 22 (1-based) in /proc/<pid>/stat is starttime -> index 19 after comm
        return int(fields[19]) if len(fields) > 19 else None
    except Exception:
        return None


def is_process_alive(pid: int, *, expected_create_time: int | None = None) -> bool:
    """Check reliably whether a host PID is alive and matches expected creation time."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            process_query_limited = 0x1000
            still_active = 259
            handle = kernel32.OpenProcess(process_query_limited, False, int(pid))
            if not handle:
                # If we cannot open the process (e.g. ERROR_ACCESS_DENIED on a recycled
                # elevated/SYSTEM PID), treat it as NOT our user-owned daemon when
                # expected_create_time is set; otherwise report False so startup never deadlocks.
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                if not ok or int(exit_code.value) != still_active:
                    return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    else:
        # Zombies (exited but not yet reaped) still satisfy os.kill(pid, 0); probe the
        # real process state so a zombie counts as dead and stop loops can finish.
        if os.path.isdir("/proc"):
            try:
                stat_text = Path(f"/proc/{pid}/stat").read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                return False
            rparen = stat_text.rfind(")")
            if rparen >= 0:
                fields = stat_text[rparen + 2 :].split()
                if fields and fields[0] == "Z":
                    return False
        else:
            # No /proc (e.g. macOS): best-effort reap of our own zombie children.
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == pid:
                    return False
            except OSError:
                pass
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return False
        except OSError:
            return False

    if expected_create_time is not None:
        actual = get_process_create_time(pid)
        if actual is not None and actual != expected_create_time:
            return False
    return True


def terminate_process(pid: int, *, expected_create_time: int | None = None) -> bool:
    """Force-terminate a stuck daemon PID only after verifying PID creation time."""
    if pid <= 0 or pid == os.getpid():
        return False
    if expected_create_time is not None:
        actual = get_process_create_time(pid)
        if actual is None or actual != expected_create_time:
            return False
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            process_terminate = 0x0001
            handle = kernel32.OpenProcess(process_terminate, False, int(pid))
            if not handle:
                return False
            try:
                return bool(kernel32.TerminateProcess(handle, 1))
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        import signal

        os.kill(pid, signal.SIGTERM)
        return True
    except OSError:
        return False


class IpcDisconnectedError(PraxisError):
    """Raised when the local IPC pipe/socket closes or is unavailable."""


class AsyncIpcConnection:
    """Async full-duplex JSON-only wrapper over a `multiprocessing.connection.Connection`."""

    def __init__(self, conn: Any) -> None:
        self._conn: Any = conn
        self._send_lock = threading.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def _send_bytes_sync(self, payload: bytes) -> None:
        if len(payload) > MAX_IPC_FRAME_BYTES:
            raise ValueError(
                f"IPC frame exceeds max size ({len(payload)} > {MAX_IPC_FRAME_BYTES} bytes)."
            )
        with self._send_lock:
            if self._closed:
                raise IpcDisconnectedError("IPC connection is already closed.")
            try:
                self._conn.send_bytes(payload)
            except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
                self._closed = True
                raise IpcDisconnectedError(f"IPC send failed: {exc}") from exc

    async def send_model(self, model: BaseModel) -> None:
        payload = model.model_dump_json().encode("utf-8")
        await asyncio.to_thread(self._send_bytes_sync, payload)

    def _recv_bytes_sync(self, stop_event: threading.Event | None = None) -> bytes:
        while not self._closed:
            if stop_event is not None and stop_event.is_set():
                raise IpcDisconnectedError("IPC connection stopped.")
            try:
                ready = bool(self._conn.poll(_POLL_SLICE_SEC))
            except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
                self._closed = True
                raise IpcDisconnectedError(f"IPC poll failed: {exc}") from exc
            if not ready:
                continue
            try:
                data = cast(bytes, self._conn.recv_bytes(MAX_IPC_FRAME_BYTES))
                return data
            except (EOFError, BrokenPipeError, OSError, ValueError) as exc:
                self._closed = True
                raise IpcDisconnectedError(f"IPC recv failed: {exc}") from exc
        raise IpcDisconnectedError("IPC connection closed.")

    async def recv_model[ModelT: BaseModel](
        self,
        model_cls: type[ModelT],
        *,
        stop_event: threading.Event | None = None,
    ) -> ModelT:
        raw = await asyncio.to_thread(self._recv_bytes_sync, stop_event)
        try:
            return model_cls.model_validate_json(raw.decode("utf-8"))
        except Exception as exc:
            raise IpcDisconnectedError(f"Malformed IPC JSON frame: {exc}") from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._conn.close()


class AsyncIpcServer:
    """Asyncio-integrated zero-port IPC server (Windows Named Pipe / POSIX AF_UNIX)."""

    def __init__(
        self,
        *,
        address: str,
        family: IpcFamily,
        auth_token: str,
        on_client: Callable[[AsyncIpcConnection], Awaitable[None]],
    ) -> None:
        self.address = address
        self.family = family
        self.auth_token = auth_token
        self.on_client = on_client
        self._listener: Any = None
        self._stop_event = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        if self.family == "AF_UNIX":
            sock_path = Path(self.address)
            if sock_path.exists():
                with contextlib.suppress(OSError):
                    sock_path.unlink()
            sock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._listener = mp_conn.Listener(
                address=self.address,
                family=self.family,
                authkey=bytes.fromhex(self.auth_token),
            )
        except OSError as exc:
            raise ConfigError(
                f"Failed to bind local IPC endpoint {self.address!r} ({self.family}): {exc}"
            ) from exc

        if self.family == "AF_UNIX":
            with contextlib.suppress(OSError):
                os.chmod(self.address, 0o600)

        self._stop_event.clear()
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="praxis-ipc-accept",
            daemon=True,
        )
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        assert self._listener is not None
        assert self._loop is not None
        while not self._stop_event.is_set():
            try:
                raw_conn = self._listener.accept()
            except (multiprocessing.AuthenticationError, OSError, EOFError, ValueError):
                if self._stop_event.is_set():
                    break
                continue
            if self._stop_event.is_set():
                with contextlib.suppress(Exception):
                    raw_conn.close()
                break
            conn = AsyncIpcConnection(raw_conn)
            try:
                self._loop.call_soon_threadsafe(self._spawn_client_task, conn)
            except RuntimeError:
                conn.close()
                break

    def _spawn_client_task(self, conn: AsyncIpcConnection) -> None:
        task = asyncio.create_task(self._run_client(conn))
        self._client_tasks.add(task)
        task.add_done_callback(self._client_tasks.discard)

    async def _run_client(self, conn: AsyncIpcConnection) -> None:
        try:
            await self.on_client(conn)
        finally:
            conn.close()

    async def stop(self) -> None:
        self._stop_event.set()
        listener = self._listener
        self._listener = None
        if listener is not None:
            # Close listener first, and run bounded sentinel wake in a daemon thread so a
            # stalled handshake can NEVER deadlock daemon shutdown (B3).
            def _wake_once() -> None:
                with contextlib.suppress(Exception):
                    c = mp_conn.Client(
                        address=self.address,
                        family=self.family,
                        authkey=bytes.fromhex(self.auth_token),
                    )
                    c.close()

            wake_thread = threading.Thread(target=_wake_once, daemon=True)
            wake_thread.start()
            await asyncio.to_thread(wake_thread.join, 0.5)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.to_thread(listener.close), timeout=1.0)

        if self._accept_thread is not None:
            await asyncio.to_thread(self._accept_thread.join, 1.5)
            self._accept_thread = None

        if self._client_tasks:
            for t in list(self._client_tasks):
                t.cancel()
            await asyncio.gather(*list(self._client_tasks), return_exceptions=True)
            self._client_tasks.clear()

        if self.family == "AF_UNIX":
            with contextlib.suppress(OSError):
                Path(self.address).unlink()


async def connect_ipc(
    *,
    address: str,
    family: IpcFamily,
    auth_token: str,
    timeout_sec: float = 3.0,
) -> AsyncIpcConnection:
    """Connect to a running Praxis Kernel Daemon over Named Pipe / AF_UNIX with HMAC auth."""
    auth_bytes = bytes.fromhex(auth_token)
    abandoned = threading.Event()

    def _connect_sync() -> Any:
        conn = mp_conn.Client(address=address, family=family, authkey=auth_bytes)
        if abandoned.is_set():
            with contextlib.suppress(Exception):
                conn.close()
            raise IpcDisconnectedError("IPC connect timed out before completion.")
        return conn

    try:
        raw_conn = await asyncio.wait_for(
            asyncio.to_thread(_connect_sync),
            timeout=timeout_sec,
        )
    except Exception as exc:
        abandoned.set()
        raise IpcDisconnectedError(
            f"Cannot connect to Praxis daemon at {address!r}: {exc}"
        ) from exc
    return AsyncIpcConnection(raw_conn)
