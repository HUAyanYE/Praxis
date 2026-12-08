"""Atomic file writing and cross-platform file locking helpers (Windows & POSIX)."""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import threading
import time
from collections.abc import Generator
from pathlib import Path

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


def _get_thread_lock(key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def file_lock(target: Path, *, timeout_sec: float = 10.0) -> Generator[None]:
    """Acquire an advisory exclusive lock for `target` across threads and processes."""
    resolved = target.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    lock_path = resolved.parent / f".{resolved.name}.lock"
    tlock = _get_thread_lock(str(lock_path).lower())

    with tlock:
        fh = lock_path.open("a+b")
        locked = False
        try:
            deadline = time.monotonic() + max(0.1, timeout_sec)
            while True:
                try:
                    if sys.platform == "win32":
                        import msvcrt

                        fh.seek(0)
                        if fh.tell() == 0 and os.fstat(fh.fileno()).st_size == 0:
                            fh.write(b"0")
                            fh.flush()
                            fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out waiting for file lock on {resolved}"
                        ) from None
                    time.sleep(0.02)
            yield
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    if sys.platform == "win32":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                fh.close()


def atomic_write_text(
    target: Path,
    content: str,
    *,
    newline: str = "\n",
    replace_retries: int = 6,
) -> None:
    """Write UTF-8 text atomically via same-directory temp file with Windows replace retry."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    fd_owned = True
    try:
        fh = os.fdopen(fd, "w", encoding="utf-8", newline=newline)
        fd_owned = False
        with fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())

        delay = 0.015
        for attempt in range(max(1, replace_retries)):
            try:
                os.replace(tmp_path, target)
                return
            except PermissionError:
                if attempt + 1 >= replace_retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 2.0, 0.25)
    except BaseException:
        if fd_owned:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
