"""External CLI/tool pull adapter (sanitized env, bounded stdout, shell=False) (M6a)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from praxis.config import DEFAULT_ENV_PASSTHROUGH
from praxis.errors import ConfigError
from praxis.schemas.signal import (
    AttachmentRef,
    Signal,
    SourceConfig,
    derive_signal_external_id,
    sanitize_cursor,
)
from praxis.sources.base import SourceAdapter, SourcePullResult
from praxis.storage.log_store import new_ulid
from praxis.workers.sandbox import build_sanitized_env

MAX_COMMAND_STDOUT_BYTES = 512 * 1024
MAX_COMMAND_STDERR_BYTES = 16 * 1024
_UNSAFE_WIN_WRAPPERS = frozenset({".bat", ".cmd"})


def _assert_safe_command_executable(exe: str) -> None:
    if sys.platform == "win32" and Path(exe).suffix.lower() in _UNSAFE_WIN_WRAPPERS:
        raise ConfigError(
            f"Disallowed Windows batch wrapper {exe!r} in command source: "
            ".bat/.cmd implicitly invoke cmd.exe."
        )


def coerce_signal_item(
    raw: dict[str, Any],
    *,
    source_id: str,
    config: SourceConfig,
    now: datetime,
    extra_attachments: list[AttachmentRef] | None = None,
) -> Signal:
    """Parse an untrusted dict into a strictly validated Signal (with static trust override)."""
    ts_raw = raw.get("ts")
    if isinstance(ts_raw, str) and ts_raw.strip():
        ts = datetime.fromisoformat(ts_raw.strip())
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=now.tzinfo)
    else:
        ts = now

    title = str(raw.get("title") or "").strip()[:200]
    summary = str(raw.get("summary") or raw.get("text") or title).strip()[:8_000]
    if not title:
        title = summary[:120] or f"Signal from {source_id}"
    if not summary:
        summary = title

    ext_id = str(raw.get("external_id") or "").strip()[:200]
    if not ext_id:
        ext_id = derive_signal_external_id(source_id, ts, title, summary)

    cat_raw = str(raw.get("category") or "custom").strip().lower()
    valid_cats = {
        "repo_activity",
        "file_change",
        "message",
        "mail",
        "calendar",
        "health",
        "task_progress",
        "custom",
    }
    category = cat_raw if cat_raw in valid_cats else "custom"

    tags_raw = raw.get("tags")
    tags = (
        [str(t).strip() for t in cast(list[object], tags_raw) if str(t).strip()]
        if isinstance(tags_raw, list)
        else []
    )
    metrics_raw = raw.get("metrics")
    metrics: dict[str, float] = {}
    if isinstance(metrics_raw, dict):
        for k, v in cast(dict[object, object], metrics_raw).items():
            if (
                not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
            ):
                metrics[str(k)] = float(v)
    meta_raw = raw.get("raw_metadata")
    raw_meta: dict[str, str] = {}
    if isinstance(meta_raw, dict):
        for k, v in cast(dict[object, object], meta_raw).items():
            raw_meta[str(k)] = str(v)[:300]

    # Only accept URL attachments from untrusted JSON (never arbitrary host local_path)
    attachments: list[AttachmentRef] = list(extra_attachments or [])
    raw_atts = raw.get("attachments")
    if isinstance(raw_atts, list):
        for item in cast(list[object], raw_atts):
            if not isinstance(item, dict):
                continue
            att_d = cast(dict[str, Any], item)
            if str(att_d.get("kind") or "").strip().lower() != "url":
                continue
            raw_url = str(att_d.get("url") or "").strip()
            if raw_url.startswith(("http://", "https://")):
                attachments.append(
                    AttachmentRef(
                        attachment_id=new_ulid(now),
                        kind="url",
                        mime_type="text/uri-list",
                        url=raw_url[:2_000],
                        caption=str(att_d.get("caption") or "").strip()[:400],
                    )
                )

    url_ref = str(raw.get("url_or_ref")).strip()[:500] if raw.get("url_or_ref") else None
    return Signal.model_validate(
        {
            "source_id": source_id,
            "external_id": ext_id,
            "ts": ts,
            "trust": config.trust,
            "category": category,
            "title": title,
            "summary": summary,
            "url_or_ref": url_ref,
            "tags": tags,
            "attachments": attachments,
            "metrics": metrics,
            "raw_metadata": raw_meta,
        }
    )


def _parse_command_payload(
    stdout_text: str,
    *,
    source_id: str,
    config: SourceConfig,
    now: datetime,
    prev_cursor: str | None,
) -> SourcePullResult:
    stripped = stdout_text.strip()
    if not stripped:
        return SourcePullResult(signals=[], next_cursor=sanitize_cursor(prev_cursor))

    next_cursor = sanitize_cursor(prev_cursor)
    raw_items: list[dict[str, Any]] = []

    try:
        parsed: object = json.loads(stripped)
        if isinstance(parsed, dict):
            obj = cast(dict[str, Any], parsed)
            if "signals" in obj and isinstance(obj["signals"], list):
                for item in cast(list[object], obj["signals"]):
                    if isinstance(item, dict):
                        raw_items.append(cast(dict[str, Any], item))
                if obj.get("next_cursor") is not None:
                    next_cursor = sanitize_cursor(str(obj["next_cursor"]))
            else:
                raw_items.append(obj)
        elif isinstance(parsed, list):
            for item in cast(list[object], parsed):
                if isinstance(item, dict):
                    raw_items.append(cast(dict[str, Any], item))
    except ValueError:
        for line in stripped.splitlines():
            ln = line.strip()
            if not ln:
                continue
            item_obj: object = json.loads(ln)
            if isinstance(item_obj, dict):
                raw_items.append(cast(dict[str, Any], item_obj))

    signals = [
        coerce_signal_item(item, source_id=source_id, config=config, now=now) for item in raw_items
    ]
    return SourcePullResult(signals=signals, next_cursor=next_cursor)


def _run_bounded_command(
    argv: list[str],
    *,
    env: dict[str, str],
    timeout_sec: float,
    source_id: str,
) -> tuple[int, bytes, bytes]:
    """Run command streaming stdout/stderr with hard memory cap before EOF."""
    proc = subprocess.Popen(
        argv,
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    out_buf = bytearray()
    err_buf = bytearray()
    overflowed = [False]

    def _drain_stdout() -> None:
        assert proc.stdout is not None
        while True:
            chunk = proc.stdout.read(16384)
            if not chunk:
                break
            if len(out_buf) + len(chunk) > MAX_COMMAND_STDOUT_BYTES:
                overflowed[0] = True
                with contextlib.suppress(OSError):
                    proc.kill()
                break
            out_buf.extend(chunk)

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            if len(err_buf) < MAX_COMMAND_STDERR_BYTES:
                err_buf.extend(chunk[: MAX_COMMAND_STDERR_BYTES - len(err_buf)])

    t_out = threading.Thread(target=_drain_stdout, daemon=True)
    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_out.start()
    t_err.start()
    try:
        rc = proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            proc.kill()
        proc.wait()
        t_out.join(timeout=1.0)
        t_err.join(timeout=1.0)
        raise RuntimeError(
            f"command source {source_id!r} timed out after {timeout_sec:.1f}s."
        ) from None

    t_out.join(timeout=1.0)
    t_err.join(timeout=1.0)
    if overflowed[0]:
        raise RuntimeError(
            f"command source {source_id!r} stdout exceeded {MAX_COMMAND_STDOUT_BYTES} bytes limit."
        )
    return rc, bytes(out_buf), bytes(err_buf)


def _pull_command_sync(
    source_id: str,
    config: SourceConfig,
    cursor: str | None,
    *,
    now: datetime,
) -> SourcePullResult:
    if not config.command:
        raise ConfigError(f"command source {source_id!r} requires non-empty 'command' argv.")
    _assert_safe_command_executable(config.command[0])

    env = build_sanitized_env(
        allow_keys=DEFAULT_ENV_PASSTHROUGH,
        backend_env_keys=config.env_keys,
    )
    env["PRAXIS_SOURCE_ID"] = source_id
    safe_cur = sanitize_cursor(cursor)
    if safe_cur is not None:
        env["PRAXIS_SOURCE_CURSOR"] = safe_cur

    rc, out_bytes, err_bytes = _run_bounded_command(
        list(config.command),
        env=env,
        timeout_sec=config.timeout_sec,
        source_id=source_id,
    )
    if rc != 0:
        err_msg = err_bytes.decode("utf-8", errors="replace").strip()[:400]
        raise RuntimeError(f"command source {source_id!r} exited with code {rc}: {err_msg}")
    stdout_text = out_bytes.decode("utf-8-sig", errors="replace")
    return _parse_command_payload(
        stdout_text,
        source_id=source_id,
        config=config,
        now=now,
        prev_cursor=safe_cur,
    )


class CommandSourceAdapter(SourceAdapter):
    """Invoke a configured argv command (`shell=False`, sanitized env) and parse Signals."""

    @property
    def adapter_name(self) -> str:
        return "command"

    async def pull(
        self,
        source_id: str,
        config: SourceConfig,
        cursor: str | None,
        *,
        now: datetime,
    ) -> SourcePullResult:
        return await asyncio.to_thread(
            _pull_command_sync,
            source_id,
            config,
            cursor,
            now=now,
        )
