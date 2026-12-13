"""Deterministic Skill/Role multi-file patch compiler, security jail, snapshot & rollback."""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from praxis.errors import PathTraversalError, SkillConcurrentEditError, SkillPatchError
from praxis.schemas.approval import CompiledSkillFileOp, SkillPatchActionPayload
from praxis.schemas.log import ULID_RE
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.log_store import new_ulid
from praxis.storage.path_guard import (
    DEFAULT_BLOCKED_SEGMENTS,
    normalize_segment,
    safe_resolve_under,
)
from praxis.workers.skills import (
    BUILTIN_ROLE_TEMPLATES,
    BUILTIN_SKILL_TEMPLATES,
    SkillLifecycle,
    SkillSpec,
    list_available_roles,
    list_available_skills,
    load_skill_spec,
    parse_markdown_frontmatter,
)

MAX_TRIAL_SKILLS_PER_SPACE = 3

_SAFE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_MD_FILE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,120}\.md$")
_BLOCKED_SKILL_SEGMENTS: frozenset[str] = DEFAULT_BLOCKED_SEGMENTS | frozenset(
    {".archive", ".snapshots"}
)
_EXECUTABLE_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".sh", ".ps1", ".bat", ".cmd", ".js", ".ts", ".mjs", ".cjs", ".exe", ".dll", ".rb"}
)

SkillTargetKind = Literal["skill_md", "skill_ref", "role_md", "skill_dir"]
SkillLedgerAction = Literal[
    "create",
    "modify",
    "archive",
    "restore",
    "pin",
    "unpin",
    "lock",
    "unlock",
    "rollback",
]


class SkillFileEdit(BaseModel):
    """Uncompiled declarative edit targeting ~/.praxis/skills/ or ~/.praxis/roles/."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["create", "modify", "archive", "restore"]
    target_rel_path: str = Field(min_length=1, max_length=260)
    new_content: str | None = None


class SkillLedgerEntry(BaseModel):
    """Append-only audit ledger row stored in ~/.praxis/skills/ledger.jsonl."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_id: str
    ts: datetime
    action: SkillLedgerAction
    skill_name: str = Field(min_length=1, max_length=64)
    snapshot_dir: str | None = None
    affected_paths: list[str] = Field(default_factory=list[str])
    approval_id: str | None = None
    auto_applied: bool = False
    note: str = Field(default="", max_length=400)

    @field_validator("entry_id")
    @classmethod
    def _val_ulid(cls, value: str) -> str:
        if not ULID_RE.match(value):
            raise ValueError(f"Invalid ledger entry ULID: {value!r}")
        return value

    @field_validator("ts")
    @classmethod
    def _val_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("SkillLedgerEntry.ts must be timezone-aware.")
        return value


def ledger_path_for(home: Path) -> Path:
    return home.expanduser().resolve() / "skills" / "ledger.jsonl"


def snapshots_root_for(home: Path) -> Path:
    return home.expanduser().resolve() / "skills" / ".snapshots"


def archive_root_for(home: Path) -> Path:
    return home.expanduser().resolve() / "skills" / ".archive"


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def normalize_skill_name(skill_name: str) -> str:
    norm = skill_name.strip().lower()
    if not _SAFE_NAME_RE.match(norm):
        raise SkillPatchError(
            f"Invalid skill name {skill_name!r}: expected lowercase [a-z0-9_-], max 64 chars."
        )
    return norm


def validate_skill_scope(scope: str) -> str:
    cleaned = scope.strip()
    if cleaned == "global":
        return "global"
    if cleaned.startswith("space:"):
        space_name = cleaned[len("space:") :].strip().lower()
        if _SAFE_NAME_RE.match(space_name):
            return f"space:{space_name}"
    raise SkillPatchError(
        f"Invalid skill scope {scope!r}: expected 'global' or 'space:<safe_name>'."
    )


def safe_skill_target(
    home: Path,
    rel_path: str,
    *,
    op: Literal["create", "modify", "archive", "restore"],
) -> tuple[str, Path, SkillTargetKind]:
    """Validate and resolve a Skill/Role patch target strictly inside `~/.praxis`."""
    try:
        resolved, norm_rel = safe_resolve_under(
            home,
            rel_path,
            blocked_segments=_BLOCKED_SKILL_SEGMENTS,
            allowed_suffixes=None,
        )
    except PathTraversalError as exc:
        raise SkillPatchError(str(exc)) from exc

    parts = norm_rel.split("/")
    for seg in parts:
        if seg.startswith("."):
            raise SkillPatchError(
                f"Hidden/internal path segment {seg!r} in {rel_path!r} is forbidden."
            )

    if op in ("archive", "restore"):
        if len(parts) != 2 or parts[0] != "skills" or not _SAFE_NAME_RE.match(parts[1]):
            raise SkillPatchError(
                f"{op} target must be 'skills/<safe_name>' (got {norm_rel!r})."
            )
        return norm_rel, resolved, "skill_dir"

    # Hard-block any executable script directory or non-Markdown file
    if any(normalize_segment(seg) == "scripts" for seg in parts):
        raise SkillPatchError(
            f"Executable script directory 'scripts/' is strictly forbidden in skill patches "
            f"(got {norm_rel!r})."
        )
    suffix_lower = resolved.suffix.lower()
    if suffix_lower in _EXECUTABLE_SUFFIXES or suffix_lower != ".md":
        raise SkillPatchError(
            f"Only declarative Markdown (.md) files are permitted in skill patches; "
            f"executable/non-Markdown file {norm_rel!r} is strictly blocked."
        )

    if len(parts) == 3 and parts[0] == "skills" and _SAFE_NAME_RE.match(parts[1]):
        if parts[2] == "SKILL.md":
            return norm_rel, resolved, "skill_md"
        raise SkillPatchError(
            f"Skill root file must be 'skills/<name>/SKILL.md' (got {norm_rel!r})."
        )

    if (
        len(parts) == 4
        and parts[0] == "skills"
        and _SAFE_NAME_RE.match(parts[1])
        and parts[2] == "references"
        and _SAFE_MD_FILE_RE.match(parts[3])
    ):
        return norm_rel, resolved, "skill_ref"

    if len(parts) == 2 and parts[0] == "roles" and _SAFE_MD_FILE_RE.match(parts[1]):
        role_stem = parts[1][:-3]
        if _SAFE_NAME_RE.match(role_stem.lower()):
            return norm_rel, resolved, "role_md"

    raise SkillPatchError(
        f"Disallowed skill patch target {norm_rel!r}. Allowed targets: "
        "'skills/<name>/SKILL.md', 'skills/<name>/references/<file>.md', or 'roles/<role>.md'."
    )


def _dump_markdown_with_frontmatter(meta: dict[str, Any], body: str) -> str:
    dumped = str(
        yaml.safe_dump(  # pyright: ignore[reportUnknownMemberType]
            meta,
            allow_unicode=True,
            sort_keys=False,
        )
    ).strip()
    clean_body = body.replace("\r\n", "\n").strip()
    return f"---\n{dumped}\n---\n{clean_body}\n"


def render_skill_markdown(
    *,
    name: str,
    description: str,
    body: str,
    scope: str = "global",
    provenance: Literal["builtin", "user", "distilled"] = "distilled",
    status: SkillLifecycle = "active",
    contains_private_data: bool = False,
    pinned: bool = False,
    locked: bool = False,
    workaround_for: str | None = None,
    evidence_refs: Sequence[str] = (),
) -> str:
    """Render canonical YAML-frontmatter SKILL.md text."""
    norm_name = normalize_skill_name(name)
    norm_scope = validate_skill_scope(scope)
    clean_desc = description.strip()
    if not clean_desc:
        raise SkillPatchError("Skill description must not be empty.")
    clean_body = body.replace("\r\n", "\n").strip()
    if not clean_body:
        raise SkillPatchError("Skill markdown body must not be empty.")
    meta: dict[str, Any] = {
        "name": norm_name,
        "description": clean_desc,
        "provenance": provenance,
        "status": status,
        "scope": norm_scope,
        "contains_private_data": bool(contains_private_data),
        "pinned": bool(pinned),
        "locked": bool(locked),
    }
    if workaround_for and workaround_for.strip():
        meta["workaround_for"] = workaround_for.strip()
    clean_refs = [r.strip() for r in evidence_refs if r.strip()]
    if clean_refs:
        meta["evidence_refs"] = clean_refs
    return _dump_markdown_with_frontmatter(meta, clean_body)


def _validate_skill_md_content(
    content: str,
    *,
    expected_name: str,
    expected_scope: str,
    enforce_sovereignty: bool,
) -> None:
    try:
        meta, body = parse_markdown_frontmatter(content)
    except Exception as exc:
        raise SkillPatchError(f"Invalid SKILL.md frontmatter: {exc}") from exc

    if not body:
        raise SkillPatchError("SKILL.md body must not be empty.")
    fm_name = str(meta.get("name") or "").strip().lower()
    if fm_name != expected_name:
        raise SkillPatchError(
            f"SKILL.md frontmatter name ({fm_name!r}) must match target skill ({expected_name!r})."
        )
    if not str(meta.get("description") or "").strip():
        raise SkillPatchError("SKILL.md frontmatter must include a non-empty 'description'.")
    fm_scope = validate_skill_scope(str(meta.get("scope") or "global"))
    if fm_scope != expected_scope:
        raise SkillPatchError(
            f"SKILL.md frontmatter scope ({fm_scope!r}) must match payload scope "
            f"({expected_scope!r})."
        )
    if enforce_sovereignty:
        prov = str(meta.get("provenance") or "").strip().lower()
        if prov != "distilled":
            raise SkillPatchError(
                f"AI/Curator skill proposals must declare provenance='distilled' (got {prov!r})."
            )
        if bool(meta.get("locked", False)):
            raise SkillPatchError("AI/Curator proposals cannot set locked=true.")


def _load_existing_skill_if_any(home: Path, skill_name: str) -> SkillSpec | None:
    skills_dir = home.expanduser().resolve() / "skills"
    skill_md = skills_dir / skill_name / "SKILL.md"
    if skill_md.is_file() or skill_name in BUILTIN_SKILL_TEMPLATES:
        return load_skill_spec(skills_dir, skill_name)
    return None


def _check_sovereign_write_allowed(
    existing: SkillSpec | None,
    *,
    op: Literal["create", "modify", "archive", "restore"],
    skill_name: str,
) -> None:
    if existing is None:
        return
    if existing.provenance in ("builtin", "user"):
        raise SkillPatchError(
            f"Skill {skill_name!r} has provenance={existing.provenance!r} and is protected by "
            f"owner sovereignty; AI/Curator cannot {op} it."
        )
    if existing.locked:
        raise SkillPatchError(
            f"Skill {skill_name!r} is locked (locked=true); unlock it before AI/Curator can {op}."
        )


def _make_unified_diff(
    rel_path: str,
    op: Literal["create", "modify", "archive", "restore"],
    before: str,
    after: str | None,
) -> str:
    if op == "archive":
        return f"--- a/{rel_path}\n+++ b/skills/.archive/{Path(rel_path).name}\n@@ archive @@\n"
    if op == "restore":
        return f"--- a/skills/.archive/{Path(rel_path).name}\n+++ b/{rel_path}\n@@ restore @@\n"
    from_file = "/dev/null" if op == "create" else f"a/{rel_path}"
    to_file = f"b/{rel_path}"
    before_lines = [] if op == "create" else before.splitlines(keepends=True)
    after_lines = [] if after is None else after.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_file,
            tofile=to_file,
        )
    )


def build_role_bind_edit(
    home: Path,
    *,
    role_name: str,
    skill_name: str,
) -> SkillFileEdit | None:
    """Build a declarative role-binding edit adding `skill_name` to `roles/<role>.md`.

    Returns `None` if the role already binds `skill_name`.
    """
    norm_skill = normalize_skill_name(skill_name)
    norm_role = role_name.replace("\\", "/").strip()
    if norm_role.startswith("roles/"):
        norm_role = norm_role[len("roles/") :]
    if norm_role.endswith(".md"):
        norm_role = norm_role[:-3]
    norm_role = norm_role.strip().lower()
    if not _SAFE_NAME_RE.match(norm_role):
        raise SkillPatchError(f"Invalid role name for binding: {role_name!r}")

    rel_path = f"roles/{norm_role}.md"
    role_path = home.expanduser().resolve() / "roles" / f"{norm_role}.md"
    if role_path.is_file():
        raw_text = role_path.read_text(encoding="utf-8-sig")
        op: Literal["create", "modify"] = "modify"
    elif norm_role in BUILTIN_ROLE_TEMPLATES:
        raw_text = BUILTIN_ROLE_TEMPLATES[norm_role]
        op = "create"
    else:
        raise SkillPatchError(
            f"Role {role_name!r} not found in ~/.praxis/roles/ or built-ins "
            f"({sorted(BUILTIN_ROLE_TEMPLATES)})."
        )

    try:
        meta, body = parse_markdown_frontmatter(raw_text)
    except Exception as exc:
        raise SkillPatchError(f"Cannot parse role {rel_path!r}: {exc}") from exc

    raw_skills = meta.get("skills")
    existing_skills: list[str] = []
    if isinstance(raw_skills, list):
        for item in cast(list[object], raw_skills):
            s = str(item).strip().lower()
            if s and s not in existing_skills:
                existing_skills.append(s)

    if norm_skill in existing_skills:
        return None

    updated_meta = dict(meta)
    updated_meta["skills"] = [*existing_skills, norm_skill]
    new_content = _dump_markdown_with_frontmatter(updated_meta, body)
    return SkillFileEdit(op=op, target_rel_path=rel_path, new_content=new_content)


def find_roles_binding_skill(home: Path, skill_name: str) -> list[str]:
    """Return sorted role names whose `skills:` frontmatter binds `skill_name`."""
    norm_skill = normalize_skill_name(skill_name)
    roles_dir = home.expanduser().resolve() / "roles"
    return [r.name for r in list_available_roles(roles_dir) if norm_skill in r.skills]


def build_role_unbind_edit(
    home: Path,
    *,
    role_name: str,
    skill_name: str,
) -> SkillFileEdit | None:
    """Build a declarative role edit removing `skill_name` from `roles/<role>.md`."""
    norm_skill = normalize_skill_name(skill_name)
    norm_role = role_name.replace("\\", "/").strip()
    if norm_role.startswith("roles/"):
        norm_role = norm_role[len("roles/") :]
    if norm_role.endswith(".md"):
        norm_role = norm_role[:-3]
    norm_role = norm_role.strip().lower()
    if not _SAFE_NAME_RE.match(norm_role):
        raise SkillPatchError(f"Invalid role name for unbinding: {role_name!r}")

    rel_path = f"roles/{norm_role}.md"
    role_path = home.expanduser().resolve() / "roles" / f"{norm_role}.md"
    if role_path.is_file():
        raw_text = role_path.read_text(encoding="utf-8-sig")
        op: Literal["create", "modify"] = "modify"
    elif norm_role in BUILTIN_ROLE_TEMPLATES:
        raw_text = BUILTIN_ROLE_TEMPLATES[norm_role]
        op = "create"
    else:
        return None

    meta, body = parse_markdown_frontmatter(raw_text)
    raw_skills = meta.get("skills")
    if not isinstance(raw_skills, list):
        return None
    existing_skills = [
        str(item).strip().lower()
        for item in cast(list[object], raw_skills)
        if str(item).strip()
    ]
    if norm_skill not in existing_skills:
        return None
    updated_meta = dict(meta)
    updated_meta["skills"] = [s for s in existing_skills if s != norm_skill]
    return SkillFileEdit(
        op=op,
        target_rel_path=rel_path,
        new_content=_dump_markdown_with_frontmatter(updated_meta, body),
    )


SkillGovernanceTier = Literal["auto_apply", "require_approval"]


@dataclass(frozen=True)
class SkillGovernanceDecision:
    """Deterministic Tier-1 (auto_apply) vs Tier-2 (require_approval) classification."""

    tier: SkillGovernanceTier
    reasons: tuple[str, ...] = ()


def classify_skill_patch_tier(
    home: Path,
    payload: SkillPatchActionPayload,
    *,
    tainted: bool,
    conflicts_with: Sequence[str] = (),
    max_trial_per_space: int = MAX_TRIAL_SKILLS_PER_SPACE,
) -> SkillGovernanceDecision:
    """Deterministically classify a compiled SkillPatchActionPayload into Tier 1 or Tier 2.

    Fail-closed: ANY Tier-2 trigger forces `require_approval`.
    Tier 1 (`auto_apply`) requires untainted input AND either:
      (A) Pure deterministic soft-archive of an unbound, unlocked `distilled` skill; OR
      (B) Scoped `space:<name>` create/modify of a `distilled` + `trial` skill under cap,
          touching zero roles, zero privacy downgrades, and zero declared conflicts.
    """
    home_root = home.expanduser().resolve()
    norm_skill = normalize_skill_name(payload.skill_name)
    existing_skill = _load_existing_skill_if_any(home_root, norm_skill)
    reasons: list[str] = []

    if tainted:
        reasons.append("Contains external_untrusted evidence (TAINTED)")

    clean_conflicts = [c.strip() for c in conflicts_with if c.strip()]
    if clean_conflicts:
        reasons.append(f"Declares conflict with existing skill(s): {', '.join(clean_conflicts)}")

    touches_role = any(op.target_rel_path.startswith("roles/") for op in payload.ops)
    if touches_role:
        reasons.append("Modifies global role binding (roles/*.md)")

    # Case A: Pure deterministic soft-archive
    if len(payload.ops) == 1 and payload.ops[0].op == "archive":
        if existing_skill is None or existing_skill.provenance != "distilled":
            reasons.append("Archive target is not a distilled skill")
        elif existing_skill.locked:
            reasons.append("Target skill is locked")
        bound_roles = find_roles_binding_skill(home_root, norm_skill)
        if bound_roles:
            reasons.append(
                f"Skill is bound to role(s) {', '.join(bound_roles)}; unbinding requires approval"
            )
        if reasons:
            return SkillGovernanceDecision(tier="require_approval", reasons=tuple(reasons))
        return SkillGovernanceDecision(
            tier="auto_apply",
            reasons=("Deterministic soft-archive of unbound distilled skill (reversible)",),
        )

    # Restore via patch always requires explicit action (owners can call restore_archived_skill)
    if any(op.op == "restore" for op in payload.ops):
        reasons.append("Restore op via patch requires explicit confirmation")

    # Case B: Scoped local trial create/modify
    if not payload.scope.startswith("space:"):
        reasons.append(f"Targets non-local scope ({payload.scope})")

    skill_md_op = next(
        (op for op in payload.ops if op.target_rel_path == f"skills/{norm_skill}/SKILL.md"),
        None,
    )
    if skill_md_op is None or skill_md_op.new_content is None:
        reasons.append("Patch does not include declarative SKILL.md metadata for tier check")
    else:
        meta, _ = parse_markdown_frontmatter(skill_md_op.new_content)
        new_prov = str(meta.get("provenance") or "").strip().lower()
        new_status = str(meta.get("status") or "active").strip().lower()
        new_private = bool(meta.get("contains_private_data", False))
        if new_prov != "distilled":
            reasons.append(f"Non-distilled provenance ({new_prov!r})")
        if new_status != "trial":
            reasons.append(f"Targets promoted/active lifecycle status ({new_status!r})")
        if existing_skill is not None:
            if existing_skill.provenance != "distilled":
                reasons.append(f"Existing skill has provenance={existing_skill.provenance!r}")
            if existing_skill.status != "trial":
                reasons.append("Modifies an already-active/promoted skill")
            if existing_skill.contains_private_data and not new_private:
                reasons.append("Downgrades contains_private_data from true to false")
        elif payload.scope.startswith("space:"):
            active_trials = [
                s
                for s in list_available_skills(home_root / "skills")
                if s.scope == payload.scope and s.status == "trial" and s.provenance == "distilled"
            ]
            if len(active_trials) >= max_trial_per_space:
                reasons.append(
                    f"Space {payload.scope!r} reached trial cap ({max_trial_per_space})"
                )

    if reasons:
        return SkillGovernanceDecision(tier="require_approval", reasons=tuple(reasons))
    return SkillGovernanceDecision(
        tier="auto_apply",
        reasons=(f"Untainted local trial skill in {payload.scope} (reversible)",),
    )


def compile_skill_patch(
    home: Path,
    *,
    skill_name: str,
    scope: str = "global",
    ops: Sequence[SkillFileEdit],
    evidence_ids: Sequence[str] = (),
    enforce_sovereignty: bool = True,
) -> SkillPatchActionPayload:
    """Compile declarative SkillFileEdits into a hash-lockable SkillPatchActionPayload."""
    norm_skill = normalize_skill_name(skill_name)
    norm_scope = validate_skill_scope(scope)
    if not ops:
        raise SkillPatchError("Cannot compile empty skill patch op list.")
    if len(ops) > 6:
        raise SkillPatchError("Skill patch batch cannot exceed 6 atomic file ops.")

    home_root = home.expanduser().resolve()
    existing_skill = _load_existing_skill_if_any(home_root, norm_skill)
    seen_targets: set[str] = set()
    compiled_ops: list[CompiledSkillFileOp] = []

    for edit in ops:
        norm_rel, target_path, target_kind = safe_skill_target(
            home_root, edit.target_rel_path, op=edit.op
        )
        key = norm_rel.lower()
        if key in seen_targets:
            raise SkillPatchError(f"Duplicate target path in skill patch batch: {norm_rel!r}")
        seen_targets.add(key)

        if target_kind in ("skill_md", "skill_ref", "skill_dir"):
            parts = norm_rel.split("/")
            if parts[1] != norm_skill:
                raise SkillPatchError(
                    f"Op target {norm_rel!r} does not belong to skill {norm_skill!r}."
                )

        if target_kind == "role_md":
            if edit.op not in ("create", "modify"):
                raise SkillPatchError(f"Unsupported op {edit.op!r} on role file {norm_rel!r}.")
            if enforce_sovereignty and norm_scope != "global":
                raise SkillPatchError(
                    f"Space-scoped skill ({norm_scope!r}) must NOT bind to global role "
                    f"{norm_rel!r}; Dispatcher auto-mounts space skills dynamically."
                )

        if edit.op == "archive":
            if edit.new_content is not None:
                raise SkillPatchError("archive op must not include new_content.")
            if not (target_path / "SKILL.md").is_file():
                raise SkillPatchError(
                    f"Cannot archive {norm_skill!r}: active skill directory not found on disk."
                )
            dest = archive_root_for(home_root) / norm_skill
            if dest.exists():
                raise SkillPatchError(
                    f"Cannot archive {norm_skill!r}: archive destination already exists at {dest}."
                )
            if enforce_sovereignty:
                _check_sovereign_write_allowed(existing_skill, op="archive", skill_name=norm_skill)
            base_sha = _sha256_file(target_path / "SKILL.md")
            diff = _make_unified_diff(norm_rel, "archive", "", None)
            compiled_ops.append(
                CompiledSkillFileOp(
                    op="archive",
                    target_rel_path=norm_rel,
                    base_sha256=base_sha,
                    new_content=None,
                    unified_diff=diff,
                )
            )
            continue

        if edit.op == "restore":
            if edit.new_content is not None:
                raise SkillPatchError("restore op must not include new_content.")
            src = archive_root_for(home_root) / norm_skill
            if not (src / "SKILL.md").is_file():
                raise SkillPatchError(
                    f"Cannot restore {norm_skill!r}: archived skill not found at {src}."
                )
            if target_path.exists():
                raise SkillPatchError(
                    f"Cannot restore {norm_skill!r}: active skill already exists at {target_path}."
                )
            base_sha = _sha256_file(src / "SKILL.md")
            diff = _make_unified_diff(norm_rel, "restore", "", None)
            compiled_ops.append(
                CompiledSkillFileOp(
                    op="restore",
                    target_rel_path=norm_rel,
                    base_sha256=base_sha,
                    new_content=None,
                    unified_diff=diff,
                )
            )
            continue

        # create / modify on .md files
        if edit.new_content is None or not edit.new_content.strip():
            raise SkillPatchError(f"{edit.op} op on {norm_rel!r} requires non-empty new_content.")
        clean_new = edit.new_content.lstrip("\ufeff").replace("\r\n", "\n")
        if not clean_new.endswith("\n"):
            clean_new += "\n"

        if target_kind == "skill_md":
            _validate_skill_md_content(
                clean_new,
                expected_name=norm_skill,
                expected_scope=norm_scope,
                enforce_sovereignty=enforce_sovereignty,
            )

        if edit.op == "create":
            if target_path.exists():
                raise SkillPatchError(f"Cannot create {norm_rel!r}: file already exists on disk.")
            if target_kind == "skill_md" and enforce_sovereignty and existing_skill is not None:
                _check_sovereign_write_allowed(existing_skill, op="create", skill_name=norm_skill)
            diff = _make_unified_diff(norm_rel, "create", "", clean_new)
            compiled_ops.append(
                CompiledSkillFileOp(
                    op="create",
                    target_rel_path=norm_rel,
                    base_sha256=None,
                    new_content=clean_new,
                    unified_diff=diff,
                )
            )
        else:
            # modify
            if not target_path.is_file():
                raise SkillPatchError(f"Cannot modify {norm_rel!r}: file does not exist on disk.")
            if target_kind in ("skill_md", "skill_ref") and enforce_sovereignty:
                _check_sovereign_write_allowed(existing_skill, op="modify", skill_name=norm_skill)
            raw_bytes = target_path.read_bytes()
            base_sha = _sha256_bytes(raw_bytes)
            orig_text = raw_bytes.decode("utf-8-sig").replace("\r\n", "\n")
            if clean_new == orig_text:
                raise SkillPatchError(f"Patch on {norm_rel!r} produced no changes (empty diff).")
            diff = _make_unified_diff(norm_rel, "modify", orig_text, clean_new)
            compiled_ops.append(
                CompiledSkillFileOp(
                    op="modify",
                    target_rel_path=norm_rel,
                    base_sha256=base_sha,
                    new_content=clean_new,
                    unified_diff=diff,
                )
            )

    clean_ev = list(dict.fromkeys(e.strip() for e in evidence_ids if e.strip()))
    return SkillPatchActionPayload(
        skill_name=norm_skill,
        scope=norm_scope,
        ops=compiled_ops,
        evidence_ids=clean_ev,
    )


def format_skill_patch_preview(
    payload: SkillPatchActionPayload,
    *,
    tainted: bool,
    tier_reasons: Sequence[str] = (),
    evidence_summaries: Sequence[str] = (),
) -> str:
    """Render concise decision-brief approval preview for a multi-file skill patch."""
    lines: list[str] = []
    if tainted:
        lines.append("[TAINTED INPUT: Contains external_untrusted evidence — review carefully]")
    touches_role = any(op.target_rel_path.startswith("roles/") for op in payload.ops)
    blast = (
        "[全局/角色变更]"
        if (payload.scope == "global" or touches_role)
        else f"[局部空间 {payload.scope}]"
    )
    lines.append(f"Skill: {payload.skill_name}  |  Scope: {payload.scope}  |  Impact: {blast}")
    if tier_reasons:
        lines.append("Why Approval Required:")
        for reason in tier_reasons:
            lines.append(f"  - {reason}")
    if evidence_summaries:
        lines.append("Evidence:")
        for item in evidence_summaries:
            lines.append(f"  - {item}")
    elif payload.evidence_ids:
        lines.append(f"Evidence IDs: {', '.join(payload.evidence_ids)}")
    lines.append(f"Atomic Ops ({len(payload.ops)}):")
    for op in payload.ops:
        lines.append(f"  - [{op.op}] {op.target_rel_path}")
    lines.append("Reversibility: Automatic snapshot saved before apply (`praxis skill rollback`).")
    lines.append("\nUnified Diff:")
    for op in payload.ops:
        if op.unified_diff.strip():
            lines.append(op.unified_diff.rstrip())
    return "\n".join(lines)


def _create_snapshot(
    home: Path,
    *,
    entry_id: str,
    ts: datetime,
    action: SkillLedgerAction,
    skill_name: str,
    targets: Sequence[tuple[str, Literal["file", "dir"]]],
) -> Path:
    """Snapshot pre-change files/dirs to `~/.praxis/skills/.snapshots/<entry_id>/`."""
    home_root = home.expanduser().resolve()
    snap_dir = snapshots_root_for(home_root) / entry_id
    snap_dir.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    for rel_posix, kind in targets:
        key = f"{kind}:{rel_posix.lower()}"
        if key in seen:
            continue
        seen.add(key)
        src = (home_root / rel_posix).resolve()
        if not src.is_relative_to(home_root):
            raise SkillPatchError(f"Snapshot target {rel_posix!r} escapes Praxis home.")
        if kind == "file":
            if src.is_file():
                backup_rel = f"files/{rel_posix}"
                dest = snap_dir / backup_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                items.append(
                    {
                        "rel_path": rel_posix,
                        "kind": "file",
                        "existed": True,
                        "backup_rel": backup_rel,
                    }
                )
            else:
                items.append(
                    {
                        "rel_path": rel_posix,
                        "kind": "file",
                        "existed": False,
                        "backup_rel": None,
                    }
                )
        else:
            if src.is_dir():
                backup_rel = f"dirs/{rel_posix}"
                dest = snap_dir / backup_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, dest, dirs_exist_ok=True)
                items.append(
                    {
                        "rel_path": rel_posix,
                        "kind": "dir",
                        "existed": True,
                        "backup_rel": backup_rel,
                    }
                )
            else:
                items.append(
                    {
                        "rel_path": rel_posix,
                        "kind": "dir",
                        "existed": False,
                        "backup_rel": None,
                    }
                )

    manifest = {
        "entry_id": entry_id,
        "ts": ts.isoformat(),
        "action": action,
        "skill_name": skill_name,
        "items": items,
    }
    atomic_write_text(
        snap_dir / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    return snap_dir


def _restore_from_snapshot(home: Path, snap_dir: Path) -> list[str]:
    """Restore exact pre-change filesystem state recorded in `snap_dir/manifest.json`."""
    manifest_path = snap_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SkillPatchError(f"Snapshot manifest missing at {manifest_path}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    items = cast(list[dict[str, Any]], raw.get("items", []))
    home_root = home.expanduser().resolve()
    restored_paths: list[str] = []

    for item in reversed(items):
        rel_path = str(item["rel_path"])
        kind = str(item["kind"])
        existed = bool(item["existed"])
        backup_rel = item.get("backup_rel")
        target = (home_root / rel_path).resolve()
        if not target.is_relative_to(home_root):
            raise SkillPatchError(f"Snapshot restore path {rel_path!r} escapes Praxis home.")

        if kind == "file":
            if existed:
                assert isinstance(backup_rel, str)
                src_backup = (snap_dir / backup_rel).resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_text(
                    target,
                    src_backup.read_text(encoding="utf-8"),
                    newline="",
                )
            else:
                target.unlink(missing_ok=True)
                # Clean up empty skill directory if we removed a newly created SKILL.md
                parent = target.parent
                if (
                    parent != home_root
                    and parent.parent == home_root / "skills"
                    and parent.is_dir()
                    and not any(parent.iterdir())
                ):
                    with contextlib.suppress(OSError):
                        parent.rmdir()
        else:
            if target.exists():
                shutil.rmtree(target)
            if existed:
                assert isinstance(backup_rel, str)
                src_backup = (snap_dir / backup_rel).resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_backup, target, dirs_exist_ok=True)
        restored_paths.append(rel_path)

    return restored_paths


def _append_ledger_entry(home: Path, entry: SkillLedgerEntry) -> None:
    path = ledger_path_for(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = entry.model_dump_json() + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()


def apply_skill_patch_entry(
    home: Path,
    payload: SkillPatchActionPayload,
    *,
    now: datetime,
    approval_id: str | None = None,
    auto_applied: bool = False,
    note: str | None = None,
) -> SkillLedgerEntry:
    """Verify optimistic locks for all ops, snapshot, atomically apply, and return ledger entry."""
    home_root = home.expanduser().resolve()
    norm_skill = normalize_skill_name(payload.skill_name)
    validate_skill_scope(payload.scope)
    ledger_file = ledger_path_for(home_root)

    with file_lock(ledger_file):
        # Pass 1: Validate every op, security jail, lock guard, and optimistic SHA-256
        resolved_ops: list[tuple[CompiledSkillFileOp, str, Path, SkillTargetKind]] = []
        snapshot_targets: list[tuple[str, Literal["file", "dir"]]] = []
        existing_skill = _load_existing_skill_if_any(home_root, norm_skill)

        for op in payload.ops:
            norm_rel, target_path, target_kind = safe_skill_target(
                home_root, op.target_rel_path, op=op.op
            )
            if (
                target_kind in ("skill_md", "skill_ref", "skill_dir")
                and norm_rel.split("/")[1] != norm_skill
            ):
                raise SkillPatchError(
                    f"Op target {norm_rel!r} does not match payload skill {norm_skill!r}."
                )

            if op.op == "archive":
                skill_md = target_path / "SKILL.md"
                if not skill_md.is_file():
                    raise SkillConcurrentEditError(
                        f"Cannot archive {norm_skill!r}: {skill_md} no longer exists."
                    )
                if existing_skill is not None and existing_skill.locked:
                    raise SkillPatchError(
                        f"Skill {norm_skill!r} is locked; unlock before applying archive patch."
                    )
                cur_sha = _sha256_file(skill_md)
                if op.base_sha256 is not None and cur_sha != op.base_sha256:
                    raise SkillConcurrentEditError(
                        f"Optimistic lock failed for archive {norm_skill!r}: "
                        f"expected {op.base_sha256}, found {cur_sha}."
                    )
                dest = archive_root_for(home_root) / norm_skill
                if dest.exists():
                    raise SkillConcurrentEditError(
                        f"Archive destination already exists for {norm_skill!r}: {dest}"
                    )
                snapshot_targets.append((f"skills/{norm_skill}", "dir"))
                snapshot_targets.append((f"skills/.archive/{norm_skill}", "dir"))

            elif op.op == "restore":
                src = archive_root_for(home_root) / norm_skill
                skill_md = src / "SKILL.md"
                if not skill_md.is_file():
                    raise SkillConcurrentEditError(
                        f"Cannot restore {norm_skill!r}: archived skill missing at {src}."
                    )
                if target_path.exists():
                    raise SkillConcurrentEditError(
                        f"Cannot restore {norm_skill!r}: active skill already exists."
                    )
                cur_sha = _sha256_file(skill_md)
                if op.base_sha256 is not None and cur_sha != op.base_sha256:
                    raise SkillConcurrentEditError(
                        f"Optimistic lock failed for restore {norm_skill!r}: "
                        f"expected {op.base_sha256}, found {cur_sha}."
                    )
                snapshot_targets.append((f"skills/{norm_skill}", "dir"))
                snapshot_targets.append((f"skills/.archive/{norm_skill}", "dir"))

            elif op.op == "create":
                if target_path.exists():
                    raise SkillConcurrentEditError(
                        f"Cannot create {norm_rel!r}: file already exists on disk."
                    )
                if op.new_content is None:
                    raise SkillPatchError(f"Create op for {norm_rel!r} missing new_content.")
                snapshot_targets.append((norm_rel, "file"))

            else:
                # modify
                if not target_path.is_file():
                    raise SkillConcurrentEditError(
                        f"Optimistic lock failed: {norm_rel!r} no longer exists on disk."
                    )
                if (
                    target_kind in ("skill_md", "skill_ref")
                    and existing_skill is not None
                    and existing_skill.locked
                ):
                    raise SkillPatchError(
                        f"Skill {norm_skill!r} is locked; unlock before applying modify patch."
                    )
                cur_sha = _sha256_file(target_path)
                if cur_sha != op.base_sha256:
                    raise SkillConcurrentEditError(
                        f"Optimistic lock failed for {norm_rel!r}: "
                        f"expected {op.base_sha256}, found {cur_sha}."
                    )
                if op.new_content is None:
                    raise SkillPatchError(f"Modify op for {norm_rel!r} missing new_content.")
                snapshot_targets.append((norm_rel, "file"))

            resolved_ops.append((op, norm_rel, target_path, target_kind))

        primary_action: SkillLedgerAction = payload.ops[0].op
        entry_id = new_ulid(now)
        snap_dir = _create_snapshot(
            home_root,
            entry_id=entry_id,
            ts=now,
            action=primary_action,
            skill_name=norm_skill,
            targets=snapshot_targets,
        )

        # Pass 2: Apply atomically with full rollback on any failure
        try:
            for op, _, target_path, _ in resolved_ops:
                if op.op in ("create", "modify"):
                    assert op.new_content is not None
                    atomic_write_text(target_path, op.new_content, newline="")
                elif op.op == "archive":
                    dest = archive_root_for(home_root) / norm_skill
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(target_path), str(dest))
                else:
                    src = archive_root_for(home_root) / norm_skill
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(target_path))
        except BaseException:
            with contextlib.suppress(Exception):
                _restore_from_snapshot(home_root, snap_dir)
            raise

        # Pass 3: Append ledger entry
        entry_note = note or f"scope={payload.scope} ops={len(resolved_ops)}"
        entry = SkillLedgerEntry(
            entry_id=entry_id,
            ts=now,
            action=primary_action,
            skill_name=norm_skill,
            snapshot_dir=f".snapshots/{entry_id}",
            affected_paths=[rel for _, rel, _, _ in resolved_ops],
            approval_id=approval_id,
            auto_applied=auto_applied,
            note=entry_note[:400],
        )
        _append_ledger_entry(home_root, entry)
        return entry


def apply_skill_patch(
    home: Path,
    payload: SkillPatchActionPayload,
    *,
    now: datetime,
    approval_id: str | None = None,
    auto_applied: bool = False,
    note: str | None = None,
) -> str:
    """Apply compiled skill patch and return concise summary string for ApprovalQueue."""
    entry = apply_skill_patch_entry(
        home,
        payload,
        now=now,
        approval_id=approval_id,
        auto_applied=auto_applied,
        note=note,
    )
    return (
        f"skill={entry.skill_name} ({entry.action}, {len(entry.affected_paths)} op(s), "
        f"ledger={entry.entry_id})"
    )


def list_recent_auto_evolutions(
    skills_dir: Path,
    *,
    now: datetime,
    days: int = 7,
    limit: int = 10,
) -> list[SkillLedgerEntry]:
    """Return recent un-rolled-back Tier-1 auto-applied skill evolutions for post-hoc notice."""
    entries = list_skill_ledger(skills_dir, limit=200)
    if not entries:
        return []
    rolled_back_ids: set[str] = set()
    for e in entries:
        if e.action == "rollback" and e.note.startswith("rolled back "):
            parts = e.note.split()
            if len(parts) >= 3:
                rolled_back_ids.add(parts[2])
    cutoff = now - timedelta(days=max(1, days))
    recent = [
        e
        for e in entries
        if e.auto_applied and e.ts >= cutoff and e.entry_id not in rolled_back_ids
    ]
    return recent[: max(1, limit)]


def set_skill_flags(
    home: Path,
    skill_name: str,
    *,
    pinned: bool | None = None,
    locked: bool | None = None,
    now: datetime,
) -> SkillSpec:
    """Direct owner control to set/clear `pinned` or `locked` with snapshot + ledger audit."""
    if pinned is None and locked is None:
        raise SkillPatchError("At least one of pinned or locked must be specified.")
    home_root = home.expanduser().resolve()
    norm_skill = normalize_skill_name(skill_name)
    skills_dir = home_root / "skills"
    ledger_file = ledger_path_for(home_root)

    with file_lock(ledger_file):
        spec = load_skill_spec(skills_dir, norm_skill)
        skill_md = skills_dir / norm_skill / "SKILL.md"
        meta, body = parse_markdown_frontmatter(spec.raw_markdown)
        updated_meta = dict(meta)
        updated_meta.setdefault("name", spec.name)
        updated_meta.setdefault("description", spec.description)
        updated_meta.setdefault("provenance", spec.provenance)
        updated_meta.setdefault("status", spec.status)
        updated_meta.setdefault("scope", spec.scope)
        updated_meta.setdefault("contains_private_data", spec.contains_private_data)

        action: SkillLedgerAction = "pin"
        if pinned is not None:
            updated_meta["pinned"] = bool(pinned)
            action = "pin" if pinned else "unpin"
        if locked is not None:
            updated_meta["locked"] = bool(locked)
            action = "lock" if locked else "unlock"

        new_content = _dump_markdown_with_frontmatter(updated_meta, body)
        rel_posix = f"skills/{norm_skill}/SKILL.md"
        entry_id = new_ulid(now)
        snap_dir = _create_snapshot(
            home_root,
            entry_id=entry_id,
            ts=now,
            action=action,
            skill_name=norm_skill,
            targets=[(rel_posix, "file")],
        )
        try:
            atomic_write_text(skill_md, new_content, newline="")
        except BaseException:
            with contextlib.suppress(Exception):
                _restore_from_snapshot(home_root, snap_dir)
            raise

        flag_note = (
            f"pinned={updated_meta.get('pinned', False)} "
            f"locked={updated_meta.get('locked', False)}"
        )
        entry = SkillLedgerEntry(
            entry_id=entry_id,
            ts=now,
            action=action,
            skill_name=norm_skill,
            snapshot_dir=f".snapshots/{entry_id}",
            affected_paths=[rel_posix],
            note=flag_note,
        )
        _append_ledger_entry(home_root, entry)
        return load_skill_spec(skills_dir, norm_skill)


def restore_archived_skill(
    home: Path,
    skill_name: str,
    *,
    now: datetime,
) -> SkillSpec:
    """Direct owner restore from `~/.praxis/skills/.archive/<name>/` with snapshot + ledger."""
    home_root = home.expanduser().resolve()
    norm_skill = normalize_skill_name(skill_name)
    skills_dir = home_root / "skills"
    src = archive_root_for(home_root) / norm_skill
    dest = skills_dir / norm_skill
    ledger_file = ledger_path_for(home_root)

    with file_lock(ledger_file):
        if not (src / "SKILL.md").is_file():
            raise SkillPatchError(
                f"Archived skill {norm_skill!r} not found under {archive_root_for(home_root)}."
            )
        if dest.exists():
            raise SkillPatchError(
                f"Cannot restore {norm_skill!r}: active skill already exists at {dest}."
            )
        entry_id = new_ulid(now)
        snap_dir = _create_snapshot(
            home_root,
            entry_id=entry_id,
            ts=now,
            action="restore",
            skill_name=norm_skill,
            targets=[
                (f"skills/{norm_skill}", "dir"),
                (f"skills/.archive/{norm_skill}", "dir"),
            ],
        )
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
        except BaseException:
            with contextlib.suppress(Exception):
                _restore_from_snapshot(home_root, snap_dir)
            raise

        entry = SkillLedgerEntry(
            entry_id=entry_id,
            ts=now,
            action="restore",
            skill_name=norm_skill,
            snapshot_dir=f".snapshots/{entry_id}",
            affected_paths=[f"skills/{norm_skill}"],
            note="restored from .archive",
        )
        _append_ledger_entry(home_root, entry)
        return load_skill_spec(skills_dir, norm_skill)


def list_skill_ledger(skills_dir: Path, *, limit: int = 20) -> list[SkillLedgerEntry]:
    """Read `~/.praxis/skills/ledger.jsonl` and return newest-first entries."""
    path = skills_dir.expanduser().resolve() / "ledger.jsonl"
    if not path.is_file():
        return []
    entries: list[SkillLedgerEntry] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for raw in fh:
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                entries.append(SkillLedgerEntry.model_validate_json(stripped))
            except (ValueError, ValidationError):
                continue
    entries.reverse()
    return entries[: max(1, limit)]


def rollback_skill_entry(
    home: Path,
    entry_id: str,
    *,
    now: datetime,
) -> SkillLedgerEntry:
    """Atomically roll back filesystem state to the pre-change snapshot of `entry_id`."""
    home_root = home.expanduser().resolve()
    skills_dir = home_root / "skills"
    ledger_file = ledger_path_for(home_root)

    with file_lock(ledger_file):
        all_entries = list_skill_ledger(skills_dir, limit=10_000)
        target_entry = next((e for e in all_entries if e.entry_id == entry_id), None)
        if target_entry is None:
            raise SkillPatchError(f"Skill ledger entry not found: {entry_id!r}")
        if not target_entry.snapshot_dir:
            raise SkillPatchError(f"Ledger entry {entry_id!r} has no recorded snapshot.")

        snap_dir = (skills_dir / target_entry.snapshot_dir).resolve()
        if not snap_dir.is_relative_to(snapshots_root_for(home_root)) or not snap_dir.is_dir():
            raise SkillPatchError(f"Snapshot directory missing for entry {entry_id!r}.")

        manifest_raw = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8-sig"))
        snap_items = cast(list[dict[str, Any]], manifest_raw.get("items", []))
        pre_rollback_targets: list[tuple[str, Literal["file", "dir"]]] = [
            (
                str(it["rel_path"]),
                "dir" if str(it["kind"]) == "dir" else "file",
            )
            for it in snap_items
        ]
        rb_entry_id = new_ulid(now)
        safety_snap = _create_snapshot(
            home_root,
            entry_id=rb_entry_id,
            ts=now,
            action="rollback",
            skill_name=target_entry.skill_name,
            targets=pre_rollback_targets,
        )
        try:
            restored = _restore_from_snapshot(home_root, snap_dir)
        except BaseException:
            with contextlib.suppress(Exception):
                _restore_from_snapshot(home_root, safety_snap)
            raise

        rb_entry = SkillLedgerEntry(
            entry_id=rb_entry_id,
            ts=now,
            action="rollback",
            skill_name=target_entry.skill_name,
            snapshot_dir=f".snapshots/{rb_entry_id}",
            affected_paths=restored,
            note=f"rolled back {entry_id} ({target_entry.action})",
        )
        _append_ledger_entry(home_root, rb_entry)
        return rb_entry
