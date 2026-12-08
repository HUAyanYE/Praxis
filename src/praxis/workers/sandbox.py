"""Three-tier deterministic physical sandboxes (M4).

Tier 0: tool_readonly / web_readonly (in-process read-only tools only; zero shell/write)
Tier 1: worktree_native              (isolated git worktree + info/exclude + sanitized env)
Tier 2: host_gated                   (whitelisted host-scripts.toml + regex args + argv exec)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, Field

from praxis.errors import (
    HostScriptError,
    PathTraversalError,
    SandboxError,
)
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext, evaluate_policy
from praxis.schemas.approval import ApprovalTicket, HostCmdActionPayload
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.path_guard import DEFAULT_BLOCKED_SEGMENTS, safe_resolve_under
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.skills import (
    SKILLS_WORKTREE_DIRNAME,
    SkillSpec,
    read_authorized_skill_file,
    stage_skills_into_worktree,
)

CONTEXT_FILENAME = ".praxis_context.md"
PROMPT_FILENAME = ".praxis_prompt.md"
_DISALLOWED_WINDOWS_SCRIPT_SUFFIXES = frozenset({".bat", ".cmd"})
READ_SKILL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_skill",
        "description": (
            "只读读取当前角色已授权的 Skill 文档（默认 SKILL.md，或 references/ 下参考文件）。"
            "仅限读取已授权清单中的技能。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "已授权的 skill 名称"},
                "path": {
                    "type": "string",
                    "description": "Skill 目录内相对路径，默认 SKILL.md",
                    "default": "SKILL.md",
                },
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
}
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


class ActiveTimer:
    """Active execution timer that strictly excludes suspended/approval-wait durations."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        *,
        initial_elapsed: float = 0.0,
    ) -> None:
        self._clock = clock
        self._accumulated: float = max(0.0, initial_elapsed)
        self._running_since: float | None = None

    @property
    def is_running(self) -> bool:
        return self._running_since is not None

    def start(self) -> None:
        if self._running_since is None:
            self._running_since = self._clock()

    def pause(self) -> None:
        if self._running_since is not None:
            self._accumulated += max(0.0, self._clock() - self._running_since)
            self._running_since = None

    def resume(self) -> None:
        self.start()

    def elapsed(self) -> float:
        if self._running_since is None:
            return self._accumulated
        return self._accumulated + max(0.0, self._clock() - self._running_since)


# ---------------------------------------------------------------------------
# Tier 0: tool_readonly
# ---------------------------------------------------------------------------


class ToolReadonlySandbox:
    """Strictly read-only tool dispatcher for in-house sub-agents (zero shell/write/http)."""

    def __init__(
        self,
        *,
        wiki_reader: WikiReader,
        log_store: LogStore,
        index_db: IndexDB,
        now_fn: Callable[[], datetime],
        repo_root: Path | None = None,
        authorized_skills: Sequence[SkillSpec] = (),
    ) -> None:
        self.wiki_reader = wiki_reader
        self.log_store = log_store
        self.index_db = index_db
        self._now_fn = now_fn
        self.repo_root = repo_root.resolve() if repo_root is not None else None
        self.authorized_skills: dict[str, SkillSpec] = {s.name: s for s in authorized_skills}

    def tool_schemas(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "read_wiki",
                    "description": "按相对路径只读读取 PersonalWiki 内的 Markdown 文件。",
                    "parameters": {
                        "type": "object",
                        "properties": {"rel_path": {"type": "string"}},
                        "required": ["rel_path"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_log",
                    "description": "在 PersonalLog 历史记录中执行只读全文检索。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "days": {"type": "integer", "default": 30},
                            "limit": {"type": "integer", "default": 8},
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
        ]
        if self.repo_root is not None:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "按相对路径只读读取目标仓库内的文本文件（禁止路径穿越）。",
                        "parameters": {
                            "type": "object",
                            "properties": {"rel_path": {"type": "string"}},
                            "required": ["rel_path"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        if self.authorized_skills:
            tools.append(READ_SKILL_TOOL_SCHEMA)
        return tools

    def read_repo_file(self, rel_path: str, *, max_chars: int = 32_000) -> str:
        if self.repo_root is None:
            raise PathTraversalError(rel_path, "no target_repo mounted in tool_readonly sandbox")
        candidate, _ = safe_resolve_under(
            self.repo_root,
            rel_path,
            blocked_segments=DEFAULT_BLOCKED_SEGMENTS,
        )
        if not candidate.is_file():
            raise FileNotFoundError(f"Repository file not found: {rel_path}")
        with candidate.open("r", encoding="utf-8-sig", errors="replace") as fh:
            text = fh.read(max_chars + 1)
        if len(text) > max_chars:
            return text[:max_chars] + f"\n\n[...truncated at {max_chars} chars...]"
        return text

    def execute_tool(self, name: str, arguments_json: str) -> str:
        try:
            raw_parsed: object = json.loads(arguments_json) if arguments_json.strip() else {}
            if not isinstance(raw_parsed, dict):
                return "[Tool Error] Arguments must be a JSON object."
            args = cast(dict[str, Any], raw_parsed)
        except ValueError as exc:
            return f"[Tool Error] Invalid JSON arguments: {exc}"

        if name == "read_wiki":
            rel_path = str(args.get("rel_path") or "")
            try:
                return self.wiki_reader.read_file(rel_path)
            except (PathTraversalError, FileNotFoundError) as exc:
                return f"[Tool Error] {exc}"

        if name == "search_log":
            query = str(args.get("query") or "")
            try:
                days = int(args.get("days", 30) or 30)
                limit = int(args.get("limit", 8) or 8)
            except (TypeError, ValueError):
                return "[Tool Error] days and limit must be integers."
            hits = self.index_db.search(
                query,
                log_store=self.log_store,
                now=self._now_fn(),
                days=days,
                limit=limit,
            )
            if not hits:
                return "No matching PersonalLog entries found."
            return "\n".join(
                f"- [{h.event.id} | {h.event.ts.isoformat(timespec='seconds')} | "
                f"{h.event.trust} | score={h.score:.3f}] {h.event.model_dump_json()}"
                for h in hits
            )

        if name == "read_file":
            rel_path = str(args.get("rel_path") or "")
            try:
                return self.read_repo_file(rel_path)
            except (PathTraversalError, FileNotFoundError) as exc:
                return f"[Tool Error] {exc}"

        if name == "read_skill":
            skill_name = str(args.get("name") or "")
            rel_path = str(args.get("path") or "SKILL.md")
            try:
                return read_authorized_skill_file(self.authorized_skills, skill_name, rel_path)
            except (PathTraversalError, FileNotFoundError, ValueError) as exc:
                return f"[Tool Error] {exc}"

        return f"[Tool Error] Disallowed or unknown tool in tool_readonly sandbox: {name}"


# ---------------------------------------------------------------------------
# Tier 1: worktree_native
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorktreeLease:
    task_id: str
    repo_root: Path
    worktree_path: Path
    branch_name: str
    context_file: Path
    skills_dir: Path | None = None
    base_sha: str = ""


def build_sanitized_env(
    *,
    allow_keys: Sequence[str],
    backend_env_keys: Sequence[str] = (),
    source_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Strip all environment variables except explicit passthrough + backend API keys."""
    env_src = source_env if source_env is not None else os.environ
    allowed_upper = {k.upper() for k in (*allow_keys, *backend_env_keys)}
    return {k: v for k, v in env_src.items() if k.upper() in allowed_upper}


def _git_run(repo_dir: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def ensure_info_exclude(repo_dir: Path, pattern: str) -> None:
    res = _git_run(repo_dir, ["rev-parse", "--git-common-dir"])
    if res.returncode != 0:
        raise SandboxError(f"Failed to resolve git common dir: {res.stderr.strip()}")
    common_raw = Path(res.stdout.strip())
    common_dir = common_raw if common_raw.is_absolute() else (repo_dir / common_raw).resolve()
    exclude_file = common_dir / "info" / "exclude"
    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(exclude_file):
        existing = (
            exclude_file.read_text(encoding="utf-8", errors="replace")
            if exclude_file.exists()
            else ""
        )
        existing_lines = {ln.strip() for ln in existing.splitlines()}
        if pattern not in existing_lines:
            prefix = existing if (not existing or existing.endswith("\n")) else existing + "\n"
            atomic_write_text(exclude_file, f"{prefix}{pattern}\n")


def prepare_worktree_native(
    *,
    target_repo: Path,
    worktrees_root: Path,
    task_id: str,
    context_markdown: str,
    skills: Sequence[SkillSpec] = (),
    skill_mount_dir: str = SKILLS_WORKTREE_DIRNAME,
    skill_dir_prefix: str = "",
) -> WorktreeLease:
    """Create an isolated git worktree on branch praxis/<task_id> with clean git status."""
    repo_root = target_repo.expanduser().resolve()
    if not repo_root.is_dir():
        raise SandboxError(f"Target repository directory does not exist: {repo_root}")

    root_wt = worktrees_root.expanduser().resolve()
    root_wt.mkdir(parents=True, exist_ok=True)
    wt_path = root_wt / task_id
    branch_name = f"praxis/{task_id}"

    add_res = _git_run(repo_root, ["worktree", "add", str(wt_path), "-b", branch_name])
    if add_res.returncode != 0:
        raise SandboxError(
            f"git worktree add failed for {repo_root}: "
            f"{add_res.stderr.strip() or add_res.stdout.strip()}"
        )

    try:
        head_res = _git_run(wt_path, ["rev-parse", "HEAD"])
        base_sha = head_res.stdout.strip() if head_res.returncode == 0 else ""

        ensure_info_exclude(wt_path, CONTEXT_FILENAME)
        context_file = wt_path / CONTEXT_FILENAME
        atomic_write_text(context_file, context_markdown)
        staged_skills, exclude_patterns = stage_skills_into_worktree(
            wt_path,
            skills,
            mount_dir=skill_mount_dir,
            dir_prefix=skill_dir_prefix,
        )
        for pattern in exclude_patterns:
            ensure_info_exclude(wt_path, pattern)
    except BaseException:
        # Roll back orphan worktree + branch if staging fails
        _git_run(repo_root, ["worktree", "remove", "--force", str(wt_path)])
        _git_run(repo_root, ["worktree", "prune"])
        _git_run(repo_root, ["branch", "-D", branch_name])
        if wt_path.exists():
            shutil.rmtree(wt_path, ignore_errors=True)
        raise

    return WorktreeLease(
        task_id=task_id,
        repo_root=repo_root,
        worktree_path=wt_path,
        branch_name=branch_name,
        context_file=context_file,
        skills_dir=staged_skills,
        base_sha=base_sha,
    )


def clean_worktrees(
    worktrees_root: Path,
    *,
    force: bool = False,
    protected_task_ids: set[str] | None = None,
) -> list[str]:
    """Remove clean (or forced) Praxis worktrees and their praxis/<task_id> branches."""
    root_wt = worktrees_root.expanduser().resolve()
    if not root_wt.exists():
        return []
    protected = protected_task_ids or set()
    removed: list[str] = []
    for entry in sorted(root_wt.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name in protected:
            continue
        status = _git_run(entry, ["status", "--porcelain"])
        is_dirty = status.returncode == 0 and bool(status.stdout.strip())
        if is_dirty and not force:
            continue
        common_res = _git_run(entry, ["rev-parse", "--git-common-dir"])
        if common_res.returncode == 0:
            common_raw = Path(common_res.stdout.strip())
            common_dir = (
                common_raw if common_raw.is_absolute() else (entry / common_raw).resolve()
            )
            parent_repo = common_dir.parent
            rm_args = ["worktree", "remove", str(entry)]
            if force:
                rm_args.insert(2, "--force")
            rm_res = _git_run(parent_repo, rm_args)
            if rm_res.returncode == 0:
                _git_run(parent_repo, ["worktree", "prune"])
                _git_run(parent_repo, ["branch", "-D", f"praxis/{entry.name}"])
                removed.append(entry.name)
                continue
        if force:
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry.name)
    return removed


# ---------------------------------------------------------------------------
# Tier 2: host_gated
# ---------------------------------------------------------------------------


class HostScriptSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    command: list[str] = Field(min_length=1)
    arg_patterns: dict[str, str] = Field(default_factory=dict[str, str])
    require_approval: bool = True


def _assert_safe_host_executable(executable: str, script_name: str) -> None:
    suffix = Path(executable).suffix.lower()
    if suffix in _DISALLOWED_WINDOWS_SCRIPT_SUFFIXES:
        raise HostScriptError(
            f"Host script {script_name!r} uses disallowed batch wrapper {executable!r} "
            "(.bat/.cmd implicitly invokes cmd.exe even with shell=False)."
        )


def load_host_scripts(host_scripts_path: Path) -> dict[str, HostScriptSpec]:
    if not host_scripts_path.exists():
        return {}
    raw: dict[str, Any] = tomllib.loads(host_scripts_path.read_text(encoding="utf-8-sig"))
    scripts_obj: object = raw.get("scripts")
    if scripts_obj is None:
        return {}
    if not isinstance(scripts_obj, dict):
        raise HostScriptError(f"Invalid [scripts] table in {host_scripts_path}")
    scripts_section = cast(dict[str, Any], scripts_obj)
    return {
        str(name): HostScriptSpec.model_validate(spec)
        for name, spec in scripts_section.items()
    }


def execute_host_cmd_payload(
    payload: HostCmdActionPayload,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    host_scripts_path: Path | None = None,
    timeout_sec: int = 60,
) -> str:
    """Deterministically execute an approved host_cmd payload via argv list (shell=False)."""
    _assert_safe_host_executable(payload.resolved_argv[0], payload.script_name)

    if host_scripts_path is not None:
        scripts = load_host_scripts(host_scripts_path)
        spec = scripts.get(payload.script_name)
        if spec is None:
            raise HostScriptError(
                f"Host script {payload.script_name!r} is no longer registered in "
                f"{host_scripts_path}."
            )
        if spec.command[0] != payload.resolved_argv[0]:
            raise HostScriptError(
                f"Host script {payload.script_name!r} executable changed since approval "
                f"({payload.resolved_argv[0]!r} vs {spec.command[0]!r})."
            )

    try:
        res = runner(
            payload.resolved_argv,
            cwd=payload.cwd,
            shell=False,
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise HostScriptError(
            f"Host script {payload.script_name!r} timed out after {timeout_sec}s."
        ) from exc
    except OSError as exc:
        raise HostScriptError(
            f"Host script {payload.script_name!r} failed to launch: {exc}"
        ) from exc

    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()[:500]
        raise HostScriptError(
            f"Host script {payload.script_name!r} failed (exit={res.returncode}): {detail}"
        )
    out_excerpt = (res.stdout or "").strip()[:2000]
    return f"exit=0 {out_excerpt}".strip()


class HostGatedSandbox:
    """Strict whitelisted host-script runner with regex arg checks and Policy Gatekeeper."""

    def __init__(
        self,
        *,
        host_scripts_path: Path,
        approval_queue: ApprovalQueue,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        allowed_cwd: Path | None = None,
        timeout_sec: int = 60,
    ) -> None:
        self.host_scripts_path = host_scripts_path
        self.approval_queue = approval_queue
        self._runner = runner
        self.allowed_cwd = allowed_cwd.expanduser().resolve() if allowed_cwd is not None else None
        self.timeout_sec = timeout_sec

    def prepare_argv(
        self,
        script_name: str,
        args: Mapping[str, str],
    ) -> tuple[HostScriptSpec, list[str]]:
        scripts = load_host_scripts(self.host_scripts_path)
        spec = scripts.get(script_name)
        if spec is None:
            raise HostScriptError(
                f"Host script {script_name!r} is not registered in {self.host_scripts_path}."
            )
        _assert_safe_host_executable(spec.command[0], script_name)

        required_keys: set[str] = set()
        for token in spec.command:
            required_keys.update(_PLACEHOLDER_RE.findall(token))

        missing = required_keys - set(args.keys())
        if missing:
            raise HostScriptError(
                f"Host script {script_name!r} missing required arguments: {sorted(missing)}"
            )

        for key, value in args.items():
            pattern = spec.arg_patterns.get(key)
            if pattern is None:
                raise HostScriptError(
                    f"Host script {script_name!r} has no regex pattern for argument {key!r}."
                )
            if not re.fullmatch(pattern, value):
                raise HostScriptError(
                    f"Argument {key}={value!r} rejected by pattern {pattern!r} "
                    f"for host script {script_name!r}."
                )

        resolved_argv = [
            _PLACEHOLDER_RE.sub(lambda m: args[m.group(1)], token) for token in spec.command
        ]
        _assert_safe_host_executable(resolved_argv[0], script_name)
        return spec, resolved_argv

    def invoke(
        self,
        *,
        script_name: str,
        args: Mapping[str, str],
        cwd: Path,
        taint: TaintContext,
        now: datetime,
        task_id: str | None = None,
    ) -> str | ApprovalTicket:
        """Validate whitelist & policy; execute directly only if clean & allow, else enqueue."""
        resolved_cwd = cwd.expanduser().resolve()
        if not resolved_cwd.is_dir():
            raise HostScriptError(f"Host script cwd does not exist: {resolved_cwd}")
        if self.allowed_cwd is not None and not resolved_cwd.is_relative_to(self.allowed_cwd):
            raise HostScriptError(
                f"Host script cwd {resolved_cwd} escapes allowed root {self.allowed_cwd}."
            )

        spec, resolved_argv = self.prepare_argv(script_name, args)
        decision = evaluate_policy(
            "host_cmd",
            script_name,
            tainted=taint.tainted,
            host_script_require_approval=spec.require_approval,
        )
        if decision == "deny":
            raise HostScriptError(f"Policy denied host script {script_name!r}.")

        payload = HostCmdActionPayload(
            script_name=script_name,
            resolved_argv=resolved_argv,
            cwd=str(resolved_cwd),
        )
        if decision == "allow":
            return execute_host_cmd_payload(
                payload,
                runner=self._runner,
                timeout_sec=self.timeout_sec,
            )

        preview = f"cwd: {payload.cwd}\nargv: {payload.resolved_argv}"
        return self.approval_queue.enqueue(
            action_payload=payload,
            preview=preview,
            reason=f"Execute host_gated script {script_name!r}",
            tainted=taint.tainted,
            now=now,
            task_id=task_id,
        )
