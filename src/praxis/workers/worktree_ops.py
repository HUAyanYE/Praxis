"""Worktree delivery lifecycle: list, diff, in-place followup, and lossless preflight merge."""

from __future__ import annotations

import contextlib
import re
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from praxis.errors import PathTraversalError, SandboxError
from praxis.schemas.log import LogEvent, SystemAuditPayload
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.path_guard import safe_resolve_under
from praxis.workers.external_cli import collect_worktree_git_evidence

_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{1,63}$")


class WorktreeInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    worktree_path: Path
    repo_root: Path
    branch_name: str
    changed_files: list[str] = Field(default_factory=list[str])
    is_dirty: bool = False
    is_paused: bool = False
    ahead_commits: int = 0


class MergeWorktreeResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    repo_root: Path
    branch_name: str
    merged: bool
    has_conflicts: bool = False
    conflict_files: list[str] = Field(default_factory=list[str])
    merge_sha: str | None = None
    detail: str = ""


def _git(cwd: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _resolve_parent_repo(wt_path: Path) -> Path:
    common_res = _git(wt_path, ["rev-parse", "--git-common-dir"])
    if common_res.returncode != 0:
        raise SandboxError(f"Directory {wt_path} is not a valid git worktree.")
    common_raw = Path(common_res.stdout.strip())
    common_dir = common_raw if common_raw.is_absolute() else (wt_path / common_raw).resolve()
    return common_dir.parent


def _resolve_worktree_branch(wt_path: Path, task_id: str) -> str:
    res = _git(wt_path, ["rev-parse", "--abbrev-ref", "HEAD"])
    if res.returncode == 0 and res.stdout.strip() and res.stdout.strip() != "HEAD":
        return res.stdout.strip()
    return f"praxis/{task_id}"


def _resolve_merge_base(repo_root: Path, branch_name: str) -> str:
    res = _git(repo_root, ["merge-base", "HEAD", branch_name])
    return res.stdout.strip() if res.returncode == 0 else ""


def _count_ahead_commits(repo_root: Path, branch_name: str) -> int:
    res = _git(repo_root, ["rev-list", "--count", f"HEAD..{branch_name}"])
    if res.returncode != 0:
        return 0
    try:
        return int(res.stdout.strip())
    except ValueError:
        return 0


def list_worktrees(
    worktrees_root: Path,
    *,
    paused_task_ids: set[str] | None = None,
) -> list[WorktreeInfo]:
    """List active Praxis worktrees under worktrees_root with git & pause metadata."""
    root = worktrees_root.expanduser().resolve()
    if not root.exists():
        return []
    paused = paused_task_ids or set()
    results: list[WorktreeInfo] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        try:
            repo_root = _resolve_parent_repo(entry)
        except SandboxError:
            continue
        task_id = entry.name
        branch_name = _resolve_worktree_branch(entry, task_id)
        base_sha = _resolve_merge_base(repo_root, branch_name)
        ev = collect_worktree_git_evidence(entry, base_sha=base_sha or None)
        is_dirty = bool(ev.status_short.strip())
        ahead = _count_ahead_commits(repo_root, branch_name)
        results.append(
            WorktreeInfo(
                task_id=task_id,
                worktree_path=entry,
                repo_root=repo_root,
                branch_name=branch_name,
                changed_files=ev.changed_files,
                is_dirty=is_dirty,
                is_paused=task_id in paused,
                ahead_commits=ahead,
            )
        )
    return results


def _assert_managed_worktree_branch(info: WorktreeInfo) -> None:
    """Enforce H6: only merge or delete the exact `praxis/<task_id>` branch owned by Praxis."""
    expected = f"praxis/{info.task_id}"
    if info.branch_name != expected:
        raise SandboxError(
            f"Worktree {info.task_id} is on unmanaged branch {info.branch_name!r} "
            f"(expected {expected!r}). Refusing to merge or delete user branch."
        )


def get_worktree_info(
    worktrees_root: Path,
    task_id: str,
    *,
    paused_task_ids: set[str] | None = None,
) -> WorktreeInfo:
    clean_id = task_id.strip()
    if not clean_id or not _SAFE_TASK_ID_RE.match(clean_id):
        raise SandboxError(f"Invalid worktree task_id: {task_id!r}")
    try:
        wt_path, _ = safe_resolve_under(
            worktrees_root,
            clean_id,
            require_single_segment=True,
        )
    except PathTraversalError as exc:
        raise SandboxError(f"Invalid worktree task_id {task_id!r}: {exc}") from exc
    if not wt_path.is_dir():
        raise SandboxError(f"Worktree not found for task_id={clean_id!r} at {wt_path}")
    repo_root = _resolve_parent_repo(wt_path)
    branch_name = _resolve_worktree_branch(wt_path, clean_id)
    base_sha = _resolve_merge_base(repo_root, branch_name)
    ev = collect_worktree_git_evidence(wt_path, base_sha=base_sha or None)
    return WorktreeInfo(
        task_id=clean_id,
        worktree_path=wt_path,
        repo_root=repo_root,
        branch_name=branch_name,
        changed_files=ev.changed_files,
        is_dirty=bool(ev.status_short.strip()),
        is_paused=clean_id in (paused_task_ids or set()),
        ahead_commits=_count_ahead_commits(repo_root, branch_name),
    )


def diff_worktree(
    worktrees_root: Path,
    task_id: str,
    *,
    max_chars: int = 24_000,
) -> str:
    """Render full reviewable diff (committed + staged + unstaged + untracked) for a worktree."""
    info = get_worktree_info(worktrees_root, task_id)
    base_sha = _resolve_merge_base(info.repo_root, info.branch_name)
    ev = collect_worktree_git_evidence(
        info.worktree_path,
        base_sha=base_sha or None,
        max_diff_chars=max_chars,
    )
    sections = [
        f"Task: {info.task_id}",
        f"Repo: {info.repo_root}",
        f"Branch: {info.branch_name} (ahead={info.ahead_commits}, dirty={info.is_dirty})",
        f"Changed Files ({len(ev.changed_files)}): {', '.join(ev.changed_files) or '(none)'}",
    ]
    if ev.diff_stat:
        sections.append(f"\n--- Diff Stat ---\n{ev.diff_stat}")
    if ev.diff_excerpt:
        sections.append(f"\n--- Diff ---\n{ev.diff_excerpt}")
    else:
        sections.append("\n(No diff changes found relative to base HEAD.)")
    return "\n".join(sections)


def _extract_conflict_files(merge_tree_output: str) -> list[str]:
    files: list[str] = []
    for line in merge_tree_output.splitlines():
        m = re.search(r"CONFLICT \([^)]+\): Merge conflict in (.+)$", line)
        if m:
            f = m.group(1).strip()
            if f not in files:
                files.append(f)
    return files


def _preflight_merge_conflicts(repo_root: Path, branch_name: str) -> tuple[bool, list[str], str]:
    """Losslessly check whether merging `branch_name` into HEAD would conflict."""
    mt_res = _git(repo_root, ["merge-tree", "--write-tree", "HEAD", branch_name])
    if mt_res.returncode == 0:
        return False, [], ""
    combined = f"{mt_res.stdout}\n{mt_res.stderr}".strip()
    # Check if git version supports `--write-tree` (Git >= 2.38)
    if "unknown option" not in combined.lower() and "usage:" not in combined.lower():
        conflicts = _extract_conflict_files(combined)
        return True, conflicts, combined[:600]

    # Fallback for older Git: dry merge + immediate abort (safe because caller verified clean tree)
    try_merge = _git(repo_root, ["merge", "--no-commit", "--no-ff", branch_name])
    has_conflict = try_merge.returncode != 0
    out_text = f"{try_merge.stdout}\n{try_merge.stderr}".strip()
    _git(repo_root, ["merge", "--abort"])
    _git(repo_root, ["reset", "--hard", "HEAD"])
    return has_conflict, _extract_conflict_files(out_text), out_text[:600]


def merge_worktree(
    worktrees_root: Path,
    task_id: str,
    *,
    log_store: LogStore,
    index_db: IndexDB,
    now: datetime,
    dry_run: bool = False,
) -> MergeWorktreeResult:
    """Preflight, merge `praxis/<task_id>` into clean main repo, audit, and clean up worktree."""
    info = get_worktree_info(worktrees_root, task_id)
    _assert_managed_worktree_branch(info)

    # 1. Hard check: main repository working tree MUST be clean
    main_status = _git(info.repo_root, ["status", "--porcelain"])
    if main_status.returncode != 0:
        raise SandboxError(f"Failed to inspect target repo status: {main_status.stderr.strip()}")
    if main_status.stdout.strip():
        raise SandboxError(
            f"Target repository {info.repo_root} has uncommitted changes; "
            "refusing to merge worktree onto a dirty main working tree."
        )

    # 2. Inspect dirty worktree edits — NEVER mutate git history during dry_run=True!
    wt_status = _git(info.worktree_path, ["status", "--porcelain"])
    has_dirty_edits = bool(wt_status.returncode == 0 and wt_status.stdout.strip())
    if has_dirty_edits and not dry_run:
        add_res = _git(info.worktree_path, ["add", "-A"])
        if add_res.returncode != 0:
            raise SandboxError(f"Failed to stage worktree edits: {add_res.stderr.strip()}")
        commit_res = _git(
            info.worktree_path,
            ["commit", "-m", f"chore(praxis): snapshot worker task {info.task_id}"],
        )
        if commit_res.returncode != 0:
            err_msg = commit_res.stderr.strip() or commit_res.stdout.strip()
            raise SandboxError(f"Failed to commit worktree snapshot: {err_msg}")

    # 3. Ensure branch has commits ahead of main HEAD (or pending dirty edits in dry_run)
    ahead = _count_ahead_commits(info.repo_root, info.branch_name)
    if ahead == 0 and not (dry_run and has_dirty_edits):
        return MergeWorktreeResult(
            task_id=info.task_id,
            repo_root=info.repo_root,
            branch_name=info.branch_name,
            merged=False,
            has_conflicts=False,
            detail="No changes to merge (worktree branch has 0 commits ahead of HEAD).",
        )

    # 4. Lossless conflict preflight (never dirties main working tree)
    if ahead > 0:
        has_conflicts, conflict_files, conflict_detail = _preflight_merge_conflicts(
            info.repo_root, info.branch_name
        )
        if has_conflicts:
            return MergeWorktreeResult(
                task_id=info.task_id,
                repo_root=info.repo_root,
                branch_name=info.branch_name,
                merged=False,
                has_conflicts=True,
                conflict_files=conflict_files,
                detail=(
                    f"Merge conflict detected in {conflict_files or '(see git output)'}; "
                    f"main repo untouched. Run `/followup {info.task_id}` to resolve in worktree. "
                    f"{conflict_detail}"
                ).strip(),
            )

    if dry_run:
        dirty_note = (
            " (+ uncommitted worktree edits will be snapshotted on confirm)"
            if has_dirty_edits
            else ""
        )
        return MergeWorktreeResult(
            task_id=info.task_id,
            repo_root=info.repo_root,
            branch_name=info.branch_name,
            merged=False,
            has_conflicts=False,
            detail=f"Preflight passed: {ahead} commit(s) ready to merge cleanly{dirty_note}.",
        )

    # 5. Execute merge into main repo
    merge_res = _git(
        info.repo_root,
        ["merge", "--no-ff", info.branch_name, "-m", f"merge(praxis): land task {info.task_id}"],
    )
    if merge_res.returncode != 0:
        _git(info.repo_root, ["merge", "--abort"])
        err_msg = merge_res.stderr.strip() or merge_res.stdout.strip()
        raise SandboxError(f"git merge failed (aborted cleanly): {err_msg}")

    sha_res = _git(info.repo_root, ["rev-parse", "--short", "HEAD"])
    merge_sha = sha_res.stdout.strip() if sha_res.returncode == 0 else "merged"

    # 6. Audit event in PersonalLog
    audit_ev = LogEvent(
        id=new_ulid(now),
        ts=now,
        kind="system_audit",
        trust="derived",
        payload=SystemAuditPayload(
            action="worktree_merged",
            detail=(
                f"Merged worktree {info.task_id} ({info.branch_name}) into "
                f"{info.repo_root} at {merge_sha} ({len(info.changed_files)} file(s))"
            ),
            related_ids=[info.task_id],
        ),
    )
    log_store.append(audit_ev, force=True)
    with contextlib.suppress(Exception):
        index_db.upsert(audit_ev)

    # 7. Clean up worktree and temporary Praxis-managed branch ONLY (H6)
    _git(info.repo_root, ["worktree", "remove", "--force", str(info.worktree_path)])
    _git(info.repo_root, ["worktree", "prune"])
    if info.branch_name == f"praxis/{info.task_id}":
        _git(info.repo_root, ["branch", "-D", info.branch_name])

    return MergeWorktreeResult(
        task_id=info.task_id,
        repo_root=info.repo_root,
        branch_name=info.branch_name,
        merged=True,
        has_conflicts=False,
        merge_sha=merge_sha,
        detail=f"Merged cleanly at {merge_sha} and cleaned up {info.branch_name}.",
    )
