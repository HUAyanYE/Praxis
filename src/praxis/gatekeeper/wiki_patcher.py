"""Deterministic PersonalWiki patch compiler, optimistic-lock applier, and Git committer."""

from __future__ import annotations

import difflib
import hashlib
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from praxis.errors import (
    AmbiguousPatchTargetError,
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
from praxis.storage.path_guard import DEFAULT_BLOCKED_SEGMENTS, safe_resolve_under

BLOCKED_SEGMENTS = DEFAULT_BLOCKED_SEGMENTS
PROTECTED_DELETE_FILES = frozenset({"agents.md"})
PROTECTED_DELETE_PREFIXES = ("00-me/",)
REQUIRED_FRONTMATTER_KEYS = ("type", "updated", "summary")


@dataclass
class _WorkingFileState:
    rel_path: str
    op: Literal["create", "modify", "delete"]
    base_sha256: str | None
    original_text: str
    current_text: str | None
    newline: str = "\n"
    has_bom: bool = False


def _is_protected_delete(norm_rel: str) -> bool:
    lowered = norm_rel.lower()
    return lowered in PROTECTED_DELETE_FILES or lowered.startswith(PROTECTED_DELETE_PREFIXES)


def safe_wiki_path(wiki_dir: Path, rel_path: str) -> tuple[str, Path]:
    candidate, norm_rel = safe_resolve_under(
        wiki_dir,
        rel_path,
        blocked_segments=BLOCKED_SEGMENTS,
        allowed_suffixes={".md"},
    )
    return norm_rel, candidate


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
    seen_lower: dict[str, str] = {}
    order: list[str] = []

    def _register_case(norm_rel: str) -> None:
        key = norm_rel.lower()
        existing = seen_lower.get(key)
        if existing is not None and existing != norm_rel:
            raise WikiPatchError(
                f"Case-colliding targets in same patch batch: {existing!r} vs {norm_rel!r}."
            )
        seen_lower[key] = norm_rel

    def _load_existing(norm_rel: str, target: Path) -> _WorkingFileState:
        if norm_rel in working:
            st = working[norm_rel]
            if st.op == "delete" or st.current_text is None:
                raise WikiPatchError(f"Cannot edit deleted file {norm_rel!r} in same batch.")
            return st
        if not target.is_file():
            raise WikiPatchError(f"Target wiki file does not exist: {norm_rel!r}")
        raw_bytes = target.read_bytes()
        base_sha = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise WikiPatchError(
                f"Target wiki file {norm_rel!r} is not valid UTF-8: {exc}"
            ) from exc
        has_bom = raw_text.startswith("\ufeff")
        if has_bom:
            raw_text = raw_text[1:]
        newline = "\r\n" if "\r\n" in raw_text else "\n"
        orig_lf = raw_text.replace("\r\n", "\n")
        st = _WorkingFileState(
            rel_path=norm_rel,
            op="modify",
            base_sha256=base_sha,
            original_text=orig_lf,
            current_text=orig_lf,
            newline=newline,
            has_bom=has_bom,
        )
        working[norm_rel] = st
        order.append(norm_rel)
        return st

    for op in ops:
        norm_rel, target = safe_wiki_path(wiki_dir, op.rel_path)
        _register_case(norm_rel)

        if isinstance(op, WikiCreateFileOp):
            _validate_create_location(norm_rel)
            if norm_rel in working or target.exists():
                raise WikiPatchError(f"Cannot create_file: {norm_rel!r} already exists.")
            clean_content = op.content.lstrip("\ufeff").replace("\r\n", "\n")
            _validate_frontmatter(norm_rel, clean_content)
            content = clean_content if clean_content.endswith("\n") else clean_content + "\n"
            working[norm_rel] = _WorkingFileState(
                rel_path=norm_rel,
                op="create",
                base_sha256=None,
                original_text="",
                current_text=content,
                newline="\n",
                has_bom=False,
            )
            order.append(norm_rel)

        elif isinstance(op, WikiReplaceBlockOp):
            st = _load_existing(norm_rel, target)
            assert st.current_text is not None
            target_lf = op.target_exact.replace("\r\n", "\n")
            replacement_lf = op.replacement.replace("\r\n", "\n")
            hits = st.current_text.count(target_lf)
            if hits != 1:
                raise AmbiguousPatchTargetError(
                    f"replace_block on {norm_rel!r}: target_exact matched {hits} times "
                    "(must match exactly 1 time)."
                )
            st.current_text = st.current_text.replace(target_lf, replacement_lf, 1)

        elif isinstance(op, WikiAppendSectionOp):
            st = _load_existing(norm_rel, target)
            assert st.current_text is not None
            base = st.current_text.rstrip("\n")
            addition = op.content.replace("\r\n", "\n").lstrip("\n")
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
            if _is_protected_delete(norm_rel):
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
        if st.op == "modify" and st.current_text == st.original_text:
            raise WikiPatchError(f"Patch on {norm_rel!r} produced no changes (empty diff).")
        diff_text = _make_unified_diff(norm_rel, st.op, st.original_text, st.current_text)
        final_content: str | None = None
        if st.current_text is not None:
            rendered = (
                st.current_text.replace("\n", st.newline)
                if st.newline != "\n"
                else st.current_text
            )
            final_content = ("\ufeff" + rendered) if st.has_bom else rendered
        compiled.append(
            CompiledWikiPatch(
                rel_path=norm_rel,
                op=st.op,
                base_sha256=st.base_sha256,
                new_content=final_content,
                unified_diff=diff_text,
            )
        )
    return compiled


def _git_has_head(root: str) -> bool:
    res = subprocess.run(
        ["git", "-C", root, "rev-parse", "--verify", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return res.returncode == 0


def _git_is_tracked(root: str, rel_path: str) -> bool:
    res = subprocess.run(
        ["git", "-C", root, "ls-files", "--error-unmatch", "--", rel_path],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return res.returncode == 0


def _git_unstage_paths(root: str, rel_paths: list[str]) -> None:
    if not rel_paths:
        return
    if _git_has_head(root):
        subprocess.run(
            ["git", "-C", root, "reset", "HEAD", "--", *rel_paths],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    else:
        subprocess.run(
            ["git", "-C", root, "rm", "--cached", "-f", "--", *rel_paths],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )


def _git_commit_paths(
    wiki_dir: Path,
    changed_entries: list[tuple[str, Literal["create", "modify", "delete"]]],
    commit_message: str,
) -> str:
    root = str(wiki_dir.resolve())
    git_paths: list[str] = []
    for rel_path, op in changed_entries:
        if op == "delete":
            if _git_is_tracked(root, rel_path):
                git_paths.append(rel_path)
        else:
            git_paths.append(rel_path)

    if not git_paths:
        return f"applied ({len(changed_entries)} untracked file(s), no git commit needed)"

    add_res = subprocess.run(
        ["git", "-C", root, "add", "--", *git_paths],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if add_res.returncode != 0:
        raise WikiPatchError(f"git add failed: {add_res.stderr.strip() or add_res.stdout.strip()}")

    has_head = _git_has_head(root)
    commit_cmd = (
        ["git", "-C", root, "commit", "-m", commit_message, "--", *git_paths]
        if has_head
        else ["git", "-C", root, "commit", "-m", commit_message]
    )
    commit_res = subprocess.run(
        commit_cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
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
        errors="replace",
    )
    sha = rev_res.stdout.strip() if rev_res.returncode == 0 else "committed"
    return f"git:{sha} ({len(changed_entries)} files)"


def apply_patch_payload(wiki_dir: Path, payload: WikiPatchActionPayload) -> str:
    """Verify optimistic locks for ALL patches, atomically apply, and create targeted Git commit."""
    resolved_targets: list[tuple[CompiledWikiPatch, str, Path]] = []

    # Pass 1: Full optimistic lock & protected-path verification before writing a single byte
    for patch in payload.patches:
        norm_rel, target = safe_wiki_path(wiki_dir, patch.rel_path)
        if patch.op == "delete" and _is_protected_delete(norm_rel):
            raise WikiPatchError(
                f"Deleting protected PersonalWiki file {norm_rel!r} is strictly forbidden."
            )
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

    # Snapshot original bytes for transactional rollback on Pass 2 or Pass 3 failure
    backups: list[tuple[Path, bytes | None]] = [
        (target, target.read_bytes() if target.exists() else None)
        for _, _, target in resolved_targets
    ]
    changed_entries: list[tuple[str, Literal["create", "modify", "delete"]]] = []
    has_git = (wiki_dir.resolve() / ".git").exists()
    entered_git = False

    try:
        # Pass 2: Atomic file writes / deletes (newline="" preserves exact CRLF/LF)
        for patch, norm_rel, target in resolved_targets:
            if patch.op in ("create", "modify"):
                assert patch.new_content is not None
                atomic_write_text(target, patch.new_content, newline="")
            else:
                target.unlink()
            changed_entries.append((norm_rel, patch.op))

        # Pass 3: Targeted Git commit (ONLY patched paths; never `git add .`)
        if has_git:
            entered_git = True
            return _git_commit_paths(wiki_dir, changed_entries, payload.commit_message)

        return f"applied ({len(changed_entries)} files, no git repo)"
    except BaseException:
        for target, orig_bytes in reversed(backups):
            try:
                if orig_bytes is None:
                    target.unlink(missing_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(orig_bytes)
            except OSError:
                pass
        if has_git and entered_git:
            _git_unstage_paths(
                str(wiki_dir.resolve()),
                [rel for rel, _ in changed_entries],
            )
        raise
