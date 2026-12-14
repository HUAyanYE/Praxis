"""Single-point deterministic path containment and host sensitivity checks."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Collection
from pathlib import Path

from praxis.errors import PathTraversalError

DEFAULT_BLOCKED_SEGMENTS: frozenset[str] = frozenset({".git", ".obsidian", ".praxis"})

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SENSITIVE_HOME_DIRS: frozenset[str] = frozenset(
    {
        ".ssh",
        ".aws",
        ".gnupg",
        ".gpg",
        ".kube",
        ".praxis",
        ".config",
        ".mimocode",
        ".hermes",
        ".claude",
        ".gemini",
        "appdata",
    }
)


def normalize_segment(segment: str) -> str:
    """Normalize path segment against Windows case-insensitivity and trailing dot/space tricks."""
    return segment.strip().rstrip(". ").lower()


def safe_resolve_under(
    root: Path,
    rel_path: str,
    *,
    blocked_segments: Collection[str] = DEFAULT_BLOCKED_SEGMENTS,
    allowed_suffixes: Collection[str] | None = None,
    require_single_segment: bool = False,
) -> tuple[Path, str]:
    """Validate and resolve `rel_path` strictly inside `root`, returning `(resolved, posix_rel)`.

    Guards against:
    - NUL bytes, empty paths, leading slashes, Windows drive letters, NTFS ADS (`:`)
    - `..` traversal and symlink escapes outside `root`
    - Blocked directory segments (case-insensitive + stripped trailing dots/spaces)
    - Disallowed file suffixes (case-insensitive)
    """
    if "\x00" in rel_path:
        raise PathTraversalError(rel_path, "NUL byte in path is forbidden")

    normalized = rel_path.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
        raise PathTraversalError(rel_path, "absolute or empty path is forbidden")

    raw_parts = [p for p in normalized.split("/") if p]
    if not raw_parts:
        raise PathTraversalError(rel_path, "empty path is forbidden")
    if require_single_segment and len(raw_parts) != 1:
        raise PathTraversalError(rel_path, "must be a single filename without directories")

    blocked_norm = {normalize_segment(b) for b in blocked_segments}
    for part in raw_parts:
        if part in (".", "..") or normalize_segment(part) == "..":
            raise PathTraversalError(rel_path, "path traversal segment is forbidden")
        if ":" in part:
            raise PathTraversalError(rel_path, "colon / NTFS alternate data stream is forbidden")
        if normalize_segment(part) in blocked_norm:
            raise PathTraversalError(rel_path, f"access to {part!r} is forbidden")

    root_resolved = root.expanduser().resolve()
    candidate = (root_resolved / "/".join(raw_parts)).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise PathTraversalError(rel_path, f"escapes root directory {root_resolved}")

    resolved_rel = candidate.relative_to(root_resolved)
    if not resolved_rel.parts:
        raise PathTraversalError(rel_path, "path resolves to root directory itself")
    for part in resolved_rel.parts:
        if normalize_segment(part) in blocked_norm:
            raise PathTraversalError(rel_path, f"resolved path accesses blocked segment {part!r}")

    if allowed_suffixes is not None:
        allowed_lower = {s.lower() for s in allowed_suffixes}
        if candidate.suffix.lower() not in allowed_lower:
            raise PathTraversalError(
                rel_path,
                f"only {sorted(allowed_lower)} files are permitted",
            )

    return candidate, resolved_rel.as_posix()


def is_sensitive_host_path(path: Path, *, praxis_home: Path | None = None) -> bool:
    """Return True if `path` is filesystem root, user home root, ~/.praxis, or secret dotfiles."""
    resolved = path.expanduser().resolve()
    if resolved == resolved.parent:
        return True

    home = Path.home().resolve()
    if resolved == home:
        return True

    if praxis_home is not None:
        ph = praxis_home.expanduser().resolve()
        if resolved == ph or resolved.is_relative_to(ph):
            return True

    if resolved.is_relative_to(home):
        rel = resolved.relative_to(home)
        if rel.parts and normalize_segment(rel.parts[0]) in _SENSITIVE_HOME_DIRS:
            # Allow subdirectories inside the OS temp directory (on Windows, AppData/Local/Temp)
            temp_root = Path(tempfile.gettempdir()).resolve()
            return not (resolved != temp_root and resolved.is_relative_to(temp_root))

    # Guard Windows system root (e.g. C:\Windows)
    win_dir = Path("C:/Windows")
    if win_dir.exists():
        wres = win_dir.resolve()
        if resolved == wres or resolved.is_relative_to(wres):
            return True

    return False


def validate_worker_repo_path(
    raw_repo: Path,
    *,
    wiki_dir: Path,
    log_dir: Path,
    praxis_home: Path | None = None,
    worktrees_root: Path | None = None,
) -> Path:
    """Validate a worker target repo is a real Git repo outside sensitive/Praxis-internal dirs."""
    cand = raw_repo.expanduser().resolve()
    if is_sensitive_host_path(cand, praxis_home=praxis_home):
        raise ValueError(f"Blocked sensitive host directory as worker repo: {cand}")
    wiki_root = wiki_dir.expanduser().resolve()
    log_root = log_dir.expanduser().resolve()
    if cand == wiki_root or cand.is_relative_to(wiki_root):
        raise ValueError(f"PersonalWiki cannot be mounted as a coding worker repo: {cand}")
    if cand == log_root or cand.is_relative_to(log_root):
        raise ValueError(f"PersonalLog cannot be mounted as a coding worker repo: {cand}")
    if worktrees_root is not None:
        wt_root = worktrees_root.expanduser().resolve()
        if cand == wt_root or cand.is_relative_to(wt_root):
            raise ValueError(f"Worktrees root cannot be mounted as a source repo: {cand}")
    if not (cand / ".git").exists():
        raise ValueError(
            f"Worker target repo must be a valid Git repository containing .git: {cand}"
        )
    return cand
