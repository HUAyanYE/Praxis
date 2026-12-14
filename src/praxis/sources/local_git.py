"""Built-in zero-dependency LocalGitSourceAdapter (M6a)."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from datetime import datetime
from pathlib import Path

from praxis.errors import ConfigError
from praxis.schemas.signal import Signal, SourceConfig
from praxis.sources.base import SourceAdapter, SourcePullResult


def _git(repo: Path, args: list[str], timeout_sec: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )


def _pull_local_git_sync(
    source_id: str,
    config: SourceConfig,
    cursor: str | None,
    *,
    now: datetime,
) -> SourcePullResult:
    if config.repo is None:
        raise ConfigError(f"local_git source {source_id!r} requires 'repo' path.")
    repo_path = config.repo.expanduser().resolve()
    if not repo_path.is_dir():
        raise ConfigError(f"local_git source {source_id!r} repo not found: {repo_path}")

    head_res = _git(repo_path, ["rev-parse", "HEAD"], config.timeout_sec)
    head_sha = head_res.stdout.strip() if head_res.returncode == 0 else "NO_HEAD"

    branch_res = _git(repo_path, ["rev-parse", "--abbrev-ref", "HEAD"], config.timeout_sec)
    branch = branch_res.stdout.strip() if branch_res.returncode == 0 else "unknown"

    status_res = _git(repo_path, ["status", "--porcelain"], config.timeout_sec)
    if status_res.returncode != 0:
        raise RuntimeError(
            f"git status failed for {repo_path}: "
            f"{status_res.stderr.strip() or status_res.stdout.strip()}"
        )
    dirty_lines = [ln for ln in status_res.stdout.splitlines() if ln.strip()]
    dirty_hash = hashlib.sha256("\n".join(dirty_lines).encode("utf-8")).hexdigest()[:12]
    next_cursor = f"{head_sha}|{branch}|{dirty_hash}"

    if cursor == next_cursor:
        return SourcePullResult(signals=[], next_cursor=next_cursor)

    commit_subject = ""
    if head_sha != "NO_HEAD":
        subj_res = _git(repo_path, ["log", "-1", "--pretty=%s"], config.timeout_sec)
        if subj_res.returncode == 0:
            commit_subject = subj_res.stdout.strip()[:160]

    prev_head = cursor.split("|", 1)[0] if cursor else ""
    change_parts: list[str] = [f"repo={repo_path.name}", f"branch={branch}"]
    if head_sha != prev_head and head_sha != "NO_HEAD":
        change_parts.append(f"HEAD={head_sha[:8]} ({commit_subject or 'commit'})")
    if dirty_lines:
        sample = ", ".join(ln[3:].strip() for ln in dirty_lines[:6])
        change_parts.append(f"dirty_files={len(dirty_lines)} [{sample}]")
    else:
        change_parts.append("working_tree=clean")

    # Encode state transition + timestamp so clean-revert / branch-return never collides in dedup
    trans_hash = hashlib.sha256(
        f"{cursor or 'INIT'}->{next_cursor}|{now.isoformat()}".encode()
    ).hexdigest()[:16]
    title = f"[{repo_path.name}] {branch} ({len(dirty_lines)} dirty)"
    summary = "; ".join(change_parts)
    sig = Signal(
        source_id=source_id,
        external_id=f"git:{next_cursor[:80]}:{trans_hash}",
        ts=now,
        trust=config.trust,
        category="repo_activity",
        title=title[:200],
        summary=summary,
        url_or_ref=str(repo_path),
        tags=[repo_path.name.lower(), branch.lower()],
        metrics={"dirty_files": float(len(dirty_lines))},
        raw_metadata={"repo": str(repo_path), "branch": branch, "head": head_sha},
    )
    return SourcePullResult(signals=[sig], next_cursor=next_cursor)


class LocalGitSourceAdapter(SourceAdapter):
    """Deterministic local Git repository state delta probe (HEAD + branch + dirty status)."""

    @property
    def adapter_name(self) -> str:
        return "local_git"

    async def pull(
        self,
        source_id: str,
        config: SourceConfig,
        cursor: str | None,
        *,
        now: datetime,
    ) -> SourcePullResult:
        return await asyncio.to_thread(
            _pull_local_git_sync,
            source_id,
            config,
            cursor,
            now=now,
        )
