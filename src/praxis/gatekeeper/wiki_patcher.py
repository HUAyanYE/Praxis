"""Deterministic PersonalWiki patch compiler, optimistic-lock applier, and Git committer."""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from praxis.errors import (
    AmbiguousPatchTargetError,
    PathTraversalError,
    WikiConcurrentEditError,
    WikiPatchError,
)
from praxis.schemas.approval import (
    CompiledWikiPatch,
    WikiAppendSectionOp,
    WikiCreateFileOp,
    WikiEditOp,
    WikiPatchActionPayload,
    WikiReplaceBlockOp,
)
from praxis.storage.atomic import atomic_write_text

BLOCKED_SEGMENTS = frozenset({".git", ".obsidian"})
PROTECTED_DELETE_FILES = frozenset({"AGENTS.md"})
PROTECTED_DELETE_PREFIXES = ("00-Me/",)
REQUIRED_FRONTMATTER_KEYS = ("type", "updated", "summary")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")


@dataclass
class _WorkingFileState:
    rel_path: str
    op: Literal["create", "modify", "delete"]
    base_sha256: str | None
    original_text: str
    current_text: str | None


def _safe_wiki_path(wiki_dir: Path, rel_path: str) -> tuple[str, Path]:
    root = wiki_dir.resolve()
    normalized = rel_path.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
        raise PathTraversalError(rel_path, "absolute or empty path is forbidden")
    raw_parts = [p for p in normalized.split("/") if p]
    if ".." in raw_parts:
        raise PathTraversalError(rel_path, "path traversal '..' is forbidden")
    candidate = (root / normalized).resolve()
    if not candidate.is_relative_to(root):
        raise PathTraversalError(rel_path, "escapes PersonalWiki root")
    rel = candidate.relative_to(root)
    if any(part in BLOCKED_SEGMENTS for part in rel.parts):
        raise PathTraversalError(rel_path, "access to internal metadata directory is forbidden")
    if candidate.suffix.lower() != ".md":
        raise PathTraversalError(rel_path, "only .md files may be patched")
    return rel.as_posix(), candidate


def _sha256_file(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_create_location(norm_rel: str) -> None:
    parts = norm_rel.split("/")
    if norm_rel.startswith("20-Inbox/") and len(parts) >= 2:
        return
    if norm_rel.startswith("10-Topics/") and len(parts) >= 3:
        return
    raise WikiPatchError(
        f"create_file path {norm_rel!r} must be under 10-Topics/<topic>/*.md or 20-Inbox/*.md."
    )


def _validate_frontmatter(rel_path: str, content: str) -> None:
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        raise WikiPatchError(
            f"create_file {rel_path!r} must begin with 3-field YAML frontmatter "
            "(type, updated, summary)."
        )
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise WikiPatchError(f"create_file {rel_path!r} has unclosed YAML frontmatter.")

    fm_text = "\n".join(lines[1:end_idx])
    try:
        parsed: object = yaml.safe_load(fm_text)
    except yaml.YAMLError as exc:
        raise WikiPatchError(
            f"create_file {rel_path!r} has invalid YAML frontmatter: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise WikiPatchError(f"create_file {rel_path!r} frontmatter must be a YAML mapping.")

    fm_dict = cast(dict[str, Any], parsed)
    for key in REQUIRED_FRONTMATTER_KEYS:
        val: object = fm_dict.get(key)
        if val is None or not str(val).strip():
            raise WikiPatchError(
                f"create_file {rel_path!r} frontmatter is missing required key {key!r}."
            )


def _make_unified_diff(
    rel_path: str,
    op: Literal["create", "modify", "delete"],
    before: str,
    after: str | None,
) -> str:
    from_file = "/dev/null" if op == "create" else f"a/{rel_path}"
    to_file = "/dev/null" if op == "delete" else f"b/{rel_path}"
    before_lines = [] if op == "create" else before.splitlines(keepends=True)
    after_lines = [] if op == "delete" or after is None else after.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_file,
            tofile=to_file,
        )
    )


def compile_ops(wiki_dir: Path, ops: Sequence[WikiEditOp]) -> list[CompiledWikiPatch]:
    """Compile WikiEditOps into immutable CompiledWikiPatch objects with SHA-256 locks."""
    if not ops:
        raise WikiPatchError("Cannot compile empty WikiEditOp list.")

    working: dict[str, _WorkingFileState] = {}
    order: list[str] = []

    def _load_existing(norm_rel: str, target: Path) -> _WorkingFileState:
        if norm_rel in working:
            st = working[norm_rel]
            if st.op == "delete" or st.current_text is None:
                raise WikiPatchError(f"Cannot edit deleted file {norm_rel!r} in same batch.")
            return st
        if not target.is_file():
            raise WikiPatchError(f"Target wiki file does not exist: {norm_rel!r}")
        orig_text = target.read_text(encoding="utf-8")
        st = _WorkingFileState(
            rel_path=norm_rel,
            op="modify",
            base_sha256=_sha256_file(target),
            original_text=orig_text,
            current_text=orig_text,
        )
        working[norm_rel] = st
        order.append(norm_rel)
        return st

    for op in ops:
        norm_rel, target = _safe_wiki_path(wiki_dir, op.rel_path)

        if isinstance(op, WikiCreateFileOp):
            _validate_create_location(norm_rel)
            if norm_rel in working or target.exists():
                raise WikiPatchError(f"Cannot create_file: {norm_rel!r} already exists.")
            _validate_frontmatter(norm_rel, op.content)
            content = op.content if op.content.endswith("\n") else op.content + "\n"
            working[norm_rel] = _WorkingFileState(
                rel_path=norm_rel,
                op="create",
                base_sha256=None,
                original_text="",
                current_text=content,
            )
            order.append(norm_rel)

        elif isinstance(op, WikiReplaceBlockOp):
            st = _load_existing(norm_rel, target)
            assert st.current_text is not None
            hits = st.current_text.count(op.target_exact)
            if hits != 1:
                raise AmbiguousPatchTargetError(
                    f"replace_block on {norm_rel!r}: target_exact matched {hits} times "
                    "(must match exactly 1 time)."
                )
            st.current_text = st.current_text.replace(op.target_exact, op.replacement, 1)

        elif isinstance(op, WikiAppendSectionOp):
            st = _load_existing(norm_rel, target)
            assert st.current_text is not None
            base = st.current_text.rstrip("\n")
            addition = op.content.lstrip("\n")
            if not base:
                merged = addition
            else:
                base_lines = base.splitlines()
                add_lines = addition.splitlines()
                is_table_row = (
                    bool(base_lines)
                    and bool(add_lines)
                    and base_lines[-1].lstrip().startswith("|")
                    and add_lines[0].lstrip().startswith("|")
                )
                sep = "\n" if is_table_row else "\n\n"
                merged = f"{base}{sep}{addition}"
            st.current_text = merged if merged.endswith("\n") else merged + "\n"

        else:
            # WikiDeleteFileOp (exhaustively narrowed by WikiEditOp union)
            if norm_rel in PROTECTED_DELETE_FILES or norm_rel.startswith(PROTECTED_DELETE_PREFIXES):
                raise WikiPatchError(
                    f"Deleting protected PersonalWiki file {norm_rel!r} is strictly forbidden."
                )
            st = _load_existing(norm_rel, target)
            if st.op == "create":
                raise WikiPatchError(
                    f"Cannot delete newly created file {norm_rel!r} in same batch."
                )
            st.op = "delete"
            st.current_text = None

    compiled: list[CompiledWikiPatch] = []
    for norm_rel in order:
        st = working[norm_rel]
        diff_text = _make_unified_diff(norm_rel, st.op, st.original_text, st.current_text)
        compiled.append(
            CompiledWikiPatch(
                rel_path=norm_rel,
                op=st.op,
                base_sha256=st.base_sha256,
                new_content=st.current_text,
                unified_diff=diff_text,
            )
        )
    return compiled


def _git_commit_paths(wiki_dir: Path, rel_paths: list[str], commit_message: str) -> str:
    root = str(wiki_dir.resolve())
    add_res = subprocess.run(
        ["git", "-C", root, "add", "--", *rel_paths],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if add_res.returncode != 0:
        raise WikiPatchError(f"git add failed: {add_res.stderr.strip() or add_res.stdout.strip()}")

    commit_res = subprocess.run(
        ["git", "-C", root, "commit", "-m", commit_message, "--", *rel_paths],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if commit_res.returncode != 0:
        raise WikiPatchError(
            f"git commit failed: {commit_res.stderr.strip() or commit_res.stdout.strip()}"
        )

    rev_res = subprocess.run(
        ["git", "-C", root, "rev-parse", "--short", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return rev_res.stdout.strip() if rev_res.returncode == 0 else "committed"


def apply_patch_payload(wiki_dir: Path, payload: WikiPatchActionPayload) -> str:
    """Verify optimistic locks for ALL patches, atomically apply, and create targeted Git commit."""
    resolved_targets: list[tuple[CompiledWikiPatch, str, Path]] = []

    # Pass 1: Full optimistic lock verification before writing a single byte
    for patch in payload.patches:
        norm_rel, target = _safe_wiki_path(wiki_dir, patch.rel_path)
        if patch.op == "create":
            if target.exists():
                raise WikiConcurrentEditError(
                    f"Cannot apply create patch: {norm_rel!r} already exists on disk."
                )
            if patch.new_content is None:
                raise WikiPatchError(f"Create patch for {norm_rel!r} is missing new_content.")
        else:
            if not target.is_file():
                raise WikiConcurrentEditError(
                    f"Optimistic lock failed: {norm_rel!r} no longer exists on disk."
                )
            current_sha = _sha256_file(target)
            if current_sha != patch.base_sha256:
                raise WikiConcurrentEditError(
                    f"Optimistic lock failed for {norm_rel!r}: expected {patch.base_sha256}, "
                    f"found {current_sha} on disk (file modified externally)."
                )
            if patch.op == "modify" and patch.new_content is None:
                raise WikiPatchError(f"Modify patch for {norm_rel!r} is missing new_content.")
        resolved_targets.append((patch, norm_rel, target))

    # Pass 2: Atomic file writes / deletes
    changed_rel_paths: list[str] = []
    for patch, norm_rel, target in resolved_targets:
        if patch.op in ("create", "modify"):
            assert patch.new_content is not None
            atomic_write_text(target, patch.new_content)
        else:
            target.unlink()
        changed_rel_paths.append(norm_rel)

    # Pass 3: Targeted Git commit (ONLY patched paths; never `git add .`)
    if (wiki_dir.resolve() / ".git").exists():
        sha = _git_commit_paths(wiki_dir, changed_rel_paths, payload.commit_message)
        return f"git:{sha} ({len(changed_rel_paths)} files)"

    return f"applied ({len(changed_rel_paths)} files, no git repo)"


def recompile_edited_patches(
    wiki_dir: Path,
    patches: Sequence[CompiledWikiPatch],
    edited_contents: Mapping[str, str],
) -> list[CompiledWikiPatch]:
    """Recompute unified diffs after human owner edits drafted Markdown content.

    Verifies existing base_sha256 locks and create_file frontmatter so stale or
    malformed edits fail immediately before re-hashing the approval ticket.
    """
    updated: list[CompiledWikiPatch] = []
    for patch in patches:
        if patch.rel_path not in edited_contents or patch.op == "delete":
            updated.append(patch)
            continue

        norm_rel, target = _safe_wiki_path(wiki_dir, patch.rel_path)
        raw_new = edited_contents[patch.rel_path]
        normalized_new = raw_new if raw_new.endswith("\n") else raw_new + "\n"

        if patch.op == "create":
            _validate_frontmatter(norm_rel, normalized_new)
            diff_text = _make_unified_diff(norm_rel, "create", "", normalized_new)
            updated.append(
                patch.model_copy(
                    update={
                        "new_content": normalized_new,
                        "unified_diff": diff_text,
                    }
                )
            )
        else:
            if not target.is_file():
                raise WikiConcurrentEditError(
                    f"Cannot edit stale patch: {norm_rel!r} no longer exists on disk."
                )
            current_sha = _sha256_file(target)
            if current_sha != patch.base_sha256:
                raise WikiConcurrentEditError(
                    f"Cannot edit stale patch for {norm_rel!r}: file was modified externally."
                )
            orig_text = target.read_text(encoding="utf-8")
            diff_text = _make_unified_diff(norm_rel, "modify", orig_text, normalized_new)
            updated.append(
                patch.model_copy(
                    update={
                        "new_content": normalized_new,
                        "unified_diff": diff_text,
                    }
                )
            )
    return updated


_BLOCKING_FLAG_EDITORS = frozenset({"code", "code.cmd", "code.exe", "cursor", "cursor.cmd"})


def resolve_editor_argv(configured_editor: str | None = None) -> list[str]:
    """Resolve human text editor command argv (auto-adding --wait for VS Code / Cursor)."""
    raw = (
        (configured_editor or "").strip()
        or os.environ.get("PRAXIS_EDITOR", "").strip()
        or os.environ.get("VISUAL", "").strip()
        or os.environ.get("EDITOR", "").strip()
    )
    if not raw:
        return ["notepad"] if sys.platform == "win32" else ["vi"]

    argv = shlex.split(raw, posix=(sys.platform != "win32"))
    if not argv:
        return ["notepad"] if sys.platform == "win32" else ["vi"]

    exe_name = Path(argv[0]).name.lower()
    if exe_name in _BLOCKING_FLAG_EDITORS and "--wait" not in argv and "-w" not in argv:
        argv.append("--wait")
    return argv
