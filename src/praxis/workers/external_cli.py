"""External Coding CLI adapters (detached headless monitor + Windows zero-PTY attach)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from praxis.config import ExternalBackendConfig
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.schemas.approval import ApprovalTicket, BudgetExtendActionPayload
from praxis.schemas.worker import WorkerBudget
from praxis.workers.sandbox import ActiveTimer


@dataclass(frozen=True)
class WorktreeGitEvidence:
    status_short: str
    diff_stat: str
    diff_excerpt: str
    changed_files: list[str]


@dataclass(frozen=True)
class DetachedProcessResult:
    outcome: Literal["succeeded", "failed", "aborted_loop", "paused"]
    exit_code: int | None
    transcript_ref: str
    output_tail: str
    active_sec: float
    cost_usd: float = 0.0
    approval_id: str | None = None
    reason: str = ""


def parse_external_cli_cost_usd(
    text: str,
    *,
    input_cost_per_1m_usd: float = 0.0,
    output_cost_per_1m_usd: float = 0.0,
) -> float:
    """Extract cost from JSON CLI output (Claude total_cost, MiMo step_finish, Hermes tokens)."""
    max_total = 0.0
    step_sum = 0.0
    token_est = 0.0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj: object = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        data = cast(dict[str, Any], obj)
        for key in ("total_cost_usd", "cost_usd"):
            val: object = data.get(key)
            if isinstance(val, (int, float)) and val >= 0:
                max_total = max(max_total, float(val))
        if data.get("type") == "step_finish":
            part_obj: object = data.get("part")
            if isinstance(part_obj, dict):
                part = cast(dict[str, Any], part_obj)
                step_cost: object = part.get("cost")
                if isinstance(step_cost, (int, float)) and step_cost >= 0:
                    step_sum += float(step_cost)
        if data.get("type") == "result" and (
            input_cost_per_1m_usd > 0.0 or output_cost_per_1m_usd > 0.0
        ):
            tok_obj: object = data.get("tokens")
            if isinstance(tok_obj, dict):
                toks = cast(dict[str, Any], tok_obj)
                in_t: object = toks.get("input", 0)
                out_t: object = toks.get("output", 0)
                if isinstance(in_t, (int, float)) and isinstance(out_t, (int, float)):
                    est = (
                        (float(in_t) / 1_000_000.0) * input_cost_per_1m_usd
                        + (float(out_t) / 1_000_000.0) * output_cost_per_1m_usd
                    )
                    token_est = max(token_est, est)
    return round(max(max_total, step_sum, token_est), 6)


_PROMPT_PRECEDING_FLAGS = frozenset({"-p", "--prompt", "--message", "-m", "-q", "--query"})


def build_external_cli_argv(
    backend_cfg: ExternalBackendConfig,
    *,
    mode: Literal["detached", "interactive_attached"],
    prompt: str,
    role_name: str | None = None,
) -> list[str]:
    template = list(
        backend_cfg.detached_args if mode == "detached" else backend_cfg.interactive_args
    )
    extra_args = (
        list(backend_cfg.role_extra_args.get(role_name, ())) if role_name is not None else []
    )
    if extra_args:
        prompt_idx = next((i for i, a in enumerate(template) if "{prompt}" in a), len(template))
        insert_at = (
            prompt_idx - 1
            if prompt_idx > 0 and template[prompt_idx - 1] in _PROMPT_PRECEDING_FLAGS
            else prompt_idx
        )
        template[insert_at:insert_at] = extra_args

    resolved = [arg.replace("{prompt}", prompt) for arg in template]
    return [backend_cfg.executable, *resolved]


def _git_output(cwd: Path, args: Sequence[str], *, preserve_leading: bool = False) -> str:
    res = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        return ""
    return res.stdout.rstrip("\r\n") if preserve_leading else res.stdout.strip()


def collect_worktree_git_evidence(
    worktree_path: Path,
    *,
    max_diff_chars: int = 12_000,
) -> WorktreeGitEvidence:
    """Deterministically collect git status + diff stat + truncated diff from worktree."""
    status_short = _git_output(worktree_path, ["status", "--short"], preserve_leading=True)
    diff_stat = _git_output(worktree_path, ["diff", "--stat"])
    diff_full = _git_output(worktree_path, ["diff"])

    # Also capture staged changes if any
    staged_diff = _git_output(worktree_path, ["diff", "--cached"])
    if staged_diff:
        diff_full = f"{diff_full}\n{staged_diff}".strip()

    changed_files: list[str] = []
    for line in status_short.splitlines():
        if not line.strip():
            continue
        entry = line[3:].strip() if len(line) > 3 else line.strip()
        if entry:
            changed_files.append(entry)

    if len(diff_full) > max_diff_chars:
        diff_excerpt = diff_full[:max_diff_chars] + f"\n[...truncated at {max_diff_chars} chars...]"
    else:
        diff_excerpt = diff_full

    return WorktreeGitEvidence(
        status_short=status_short,
        diff_stat=diff_stat,
        diff_excerpt=diff_excerpt,
        changed_files=changed_files,
    )


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


async def _terminate_gracefully(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        await proc.wait()


async def run_external_detached(
    *,
    task_id: str,
    argv: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    transcript_path: Path,
    transcript_ref: str,
    budget: WorkerBudget,
    timer: ActiveTimer,
    approval_queue: ApprovalQueue,
    now_fn: Callable[[], datetime],
    zero_progress_checks: int = 3,
    zero_progress_interval_sec: float = 45.0,
    poll_interval_sec: float = 0.2,
    input_cost_per_1m_usd: float = 0.0,
    output_cost_per_1m_usd: float = 0.0,
    on_soft_pause: Callable[[ApprovalTicket], object] | None = None,
) -> DetachedProcessResult:
    """Run headless external CLI with streaming log, ActiveTimer, ceilings, and loop check."""
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env=dict(env),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )

    last_lines: deque[str] = deque(maxlen=20)
    max_total_cost: list[float] = [0.0]
    step_cost_sum: list[float] = [0.0]
    token_est_cost: list[float] = [0.0]
    observed_cost: list[float] = [0.0]
    stop_reason: list[tuple[Literal["aborted_loop", "paused"], str, str | None]] = []

    async def _pump_output() -> None:
        assert proc.stdout is not None
        with transcript_path.open("w", encoding="utf-8", newline="\n") as fh:
            while True:
                raw_line = await proc.stdout.readline()
                if not raw_line:
                    break
                text_line = raw_line.decode("utf-8", errors="replace")
                fh.write(text_line)
                fh.flush()
                stripped = text_line.rstrip("\r\n")
                last_lines.append(stripped)
                if stripped.startswith("{"):
                    try:
                        parsed: object = json.loads(stripped)
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, dict):
                        d = cast(dict[str, Any], parsed)
                        for k in ("total_cost_usd", "cost_usd"):
                            v: object = d.get(k)
                            if isinstance(v, (int, float)) and v >= 0:
                                max_total_cost[0] = max(max_total_cost[0], float(v))
                        if d.get("type") == "step_finish":
                            part_o: object = d.get("part")
                            if isinstance(part_o, dict):
                                p = cast(dict[str, Any], part_o)
                                sc: object = p.get("cost")
                                if isinstance(sc, (int, float)) and sc >= 0:
                                    step_cost_sum[0] += float(sc)
                        if d.get("type") == "result" and (
                            input_cost_per_1m_usd > 0.0 or output_cost_per_1m_usd > 0.0
                        ):
                            tok_o: object = d.get("tokens")
                            if isinstance(tok_o, dict):
                                tmap = cast(dict[str, Any], tok_o)
                                in_t: object = tmap.get("input", 0)
                                out_t: object = tmap.get("output", 0)
                                if isinstance(in_t, (int, float)) and isinstance(
                                    out_t, (int, float)
                                ):
                                    est = (
                                        (float(in_t) / 1_000_000.0) * input_cost_per_1m_usd
                                        + (float(out_t) / 1_000_000.0) * output_cost_per_1m_usd
                                    )
                                    token_est_cost[0] = max(token_est_cost[0], est)
                        observed_cost[0] = round(
                            max(max_total_cost[0], step_cost_sum[0], token_est_cost[0]), 6
                        )

    async def _monitor() -> None:
        last_sample_elapsed = timer.elapsed()
        prev_fingerprint: tuple[str, str] | None = None
        stagnant_streak = 0

        while proc.returncode is None:
            await asyncio.sleep(poll_interval_sec)
            if proc.returncode is not None:
                break

            if observed_cost[0] >= float(budget.hard_ceiling_usd):
                timer.pause()
                stop_reason.append(
                    (
                        "aborted_loop",
                        f"Reached hard_ceiling_usd (${observed_cost[0]:.4f} >= "
                        f"${budget.hard_ceiling_usd:.2f})",
                        None,
                    )
                )
                await _terminate_gracefully(proc)
                return

            elapsed = timer.elapsed()
            if elapsed >= float(budget.hard_ceiling_sec):
                timer.pause()
                stop_reason.append(
                    (
                        "aborted_loop",
                        f"Reached hard_ceiling_sec={budget.hard_ceiling_sec}s",
                        None,
                    )
                )
                await _terminate_gracefully(proc)
                return

            if elapsed >= float(budget.soft_pause_sec):
                timer.pause()
                ext_payload = BudgetExtendActionPayload(
                    task_id=task_id,
                    add_soft_sec=max(60, min(7200, budget.soft_pause_sec)),
                )
                ticket = approval_queue.enqueue(
                    action_payload=ext_payload,
                    preview=(
                        f"Detached worker {task_id} hit soft_pause_sec={budget.soft_pause_sec}s "
                        f"(active={elapsed:.1f}s). Worktree checkpoint preserved at {cwd}. "
                        f"Approve to extend by +{ext_payload.add_soft_sec}s and resume."
                    ),
                    reason=f"Extend soft pause budget for detached task {task_id}",
                    tainted=False,
                    now=now_fn(),
                    task_id=task_id,
                )
                if on_soft_pause is not None:
                    on_soft_pause(ticket)
                stop_reason.append(
                    (
                        "paused",
                        f"Reached soft_pause_sec={budget.soft_pause_sec}s; worktree preserved",
                        ticket.approval_id,
                    )
                )
                await _terminate_gracefully(proc)
                return

            if elapsed - last_sample_elapsed >= zero_progress_interval_sec:
                last_sample_elapsed = elapsed
                git_hash = _hash_text(_git_output(cwd, ["status", "--porcelain"]))
                out_hash = _hash_text("\n".join(last_lines))
                fingerprint = (git_hash, out_hash)
                if fingerprint == prev_fingerprint:
                    stagnant_streak += 1
                else:
                    prev_fingerprint = fingerprint
                    stagnant_streak = 0

                if stagnant_streak >= zero_progress_checks:
                    timer.pause()
                    stop_reason.append(
                        (
                            "aborted_loop",
                            "Zero-progress loop detected "
                            f"({zero_progress_checks} identical samples)",
                            None,
                        )
                    )
                    await _terminate_gracefully(proc)
                    return

    timer.start()
    pump_task = asyncio.create_task(_pump_output())
    monitor_task = asyncio.create_task(_monitor())
    try:
        await proc.wait()
    finally:
        timer.pause()
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)
        await pump_task

    tail = "\n".join(last_lines)
    if stop_reason:
        kind, reason, approval_id = stop_reason[0]
        return DetachedProcessResult(
            outcome=kind,
            exit_code=proc.returncode,
            transcript_ref=transcript_ref,
            output_tail=tail,
            active_sec=timer.elapsed(),
            cost_usd=observed_cost[0],
            approval_id=approval_id,
            reason=reason,
        )

    outcome: Literal["succeeded", "failed"] = "succeeded" if proc.returncode == 0 else "failed"
    return DetachedProcessResult(
        outcome=outcome,
        exit_code=proc.returncode,
        transcript_ref=transcript_ref,
        output_tail=tail,
        active_sec=timer.elapsed(),
        cost_usd=observed_cost[0],
        reason="" if outcome == "succeeded" else f"Process exited with code {proc.returncode}",
    )


def run_external_interactive_attached(
    *,
    argv: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    timer: ActiveTimer,
    runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
) -> int:
    """Windows zero-PTY native foreground attach inheriting host stdin/stdout/stderr."""
    timer.start()
    try:
        completed = runner(
            list(argv),
            cwd=str(cwd),
            env=dict(env),
            check=False,
        )
        return int(completed.returncode)
    finally:
        timer.pause()
