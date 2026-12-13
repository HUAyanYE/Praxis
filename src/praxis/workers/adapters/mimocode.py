"""MiMoCode-specific adapter supporting native capability discovery and mimocode.json policy."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, cast

from praxis.config import ExternalBackendConfig
from praxis.errors import SandboxError, WorkerError
from praxis.schemas.backend_manifest import (
    BackendCapabilityManifest,
    CompiledEnforcement,
    DiscoveredAgent,
    DiscoveredSkill,
    WorkerCapabilityPolicy,
)
from praxis.storage.atomic import atomic_write_text
from praxis.workers.adapters.base import (
    SubprocessRunner,
    classify_skill_tier,
    matches_skill_patterns,
    resolve_policy_skills,
)
from praxis.workers.sandbox import CONTEXT_FILENAME, PROMPT_FILENAME
from praxis.workers.skills import SkillSpec

MIMOCODE_POLICY_FILENAME = "mimocode.json"
MIMOCODE_SCHEMA_URL = "https://mimo.xiaomi.com/mimocode/config.json"

_MIMO_DENIAL_TEXT_RE = re.compile(
    r"(?:permission\s+denied|not\s+allowed|rejected\s+by\s+permission|denied\s+by\s+rule)"
    r"[^\n]{0,120}?(?:skill[:=\s'\"`]+|\"skill\"\s*:\s*\")([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)


def _extract_cli_prefix(backend_cfg: ExternalBackendConfig) -> list[str]:
    """Extract leading wrapper args before `run` (e.g. `wsl.exe /path/to/mimo`)."""
    prefix: list[str] = [backend_cfg.executable]
    for arg in backend_cfg.detached_args:
        if arg == "run" or arg.startswith("-") or "{prompt}" in arg:
            break
        prefix.append(arg)
    return prefix


def _parent_location_dir(location: str) -> str | None:
    cleaned = location.strip()
    if not cleaned:
        return None
    norm = cleaned.replace("\\", "/")
    if norm.startswith("/"):
        parent = str(PurePosixPath(norm).parent)
        return parent if parent and parent != "/" else None
    p = Path(cleaned)
    parent_p = p.parent
    return parent_p.as_posix() if str(parent_p) not in ("", ".") else None


def _is_git_tracked(worktree_path: Path, rel_path: str) -> bool:
    res = subprocess.run(
        ["git", "-C", str(worktree_path), "ls-files", "--error-unmatch", "--", rel_path],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return res.returncode == 0


class MiMoCodeAdapter:
    """Adapter for MiMoCode CLI (`debug skill`/`debug agent` discovery + `mimocode.json`)."""

    adapter_name: str = "mimocode"

    def __init__(
        self,
        backend_name: str,
        backend_cfg: ExternalBackendConfig,
        *,
        runner: SubprocessRunner = subprocess.run,
    ) -> None:
        self.backend_name = backend_name
        self.backend_cfg = backend_cfg
        self._runner = runner
        self._base_cmd = _extract_cli_prefix(backend_cfg)

    def _run_mimo(self, *subargs: str, timeout: int = 20) -> subprocess.CompletedProcess[str]:
        argv = [*self._base_cmd, *subargs]
        try:
            return self._runner(
                argv,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorkerError(
                f"Failed to execute MiMoCode probe {argv!r} for backend {self.backend_name!r}: "
                f"{exc}"
            ) from exc

    def probe_version(self) -> str:
        res = self._run_mimo(*self.backend_cfg.version_args, timeout=15)
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()[:240]
            raise WorkerError(
                f"MiMoCode version probe failed for {self.backend_name!r} "
                f"(exit={res.returncode}): {detail}"
            )
        combined = (res.stdout or "").strip() or (res.stderr or "").strip()
        first_line = next((ln.strip() for ln in combined.splitlines() if ln.strip()), "")
        return first_line[:120]

    def probe_capabilities(self, *, now: datetime) -> BackendCapabilityManifest:
        version = self.probe_version()

        # 1. Discover installed skills via `mimo debug skill`
        skill_res = self._run_mimo("debug", "skill", timeout=25)
        if skill_res.returncode != 0:
            detail = (skill_res.stderr or skill_res.stdout or "").strip()[:300]
            raise WorkerError(
                f"MiMoCode `debug skill` failed for {self.backend_name!r} "
                f"(exit={skill_res.returncode}): {detail}"
            )
        try:
            raw_skills_obj: object = json.loads((skill_res.stdout or "").strip() or "[]")
        except ValueError as exc:
            raise WorkerError(
                f"MiMoCode `debug skill` returned invalid JSON for {self.backend_name!r}: {exc}"
            ) from exc
        if not isinstance(raw_skills_obj, list):
            raise WorkerError(
                f"MiMoCode `debug skill` expected JSON list for {self.backend_name!r}."
            )

        discovered_skills: list[DiscoveredSkill] = []
        seen_skill_names: set[str] = set()
        for item in cast(list[object], raw_skills_obj):
            if not isinstance(item, dict):
                continue
            row = cast(dict[str, Any], item)
            name = str(row.get("name") or "").strip()
            if not name or name in seen_skill_names:
                continue
            # Never register Praxis's own ephemeral staged skills as native backend skills
            prefix = self.backend_cfg.skill_dir_prefix
            if prefix and name.startswith(prefix):
                continue
            seen_skill_names.add(name)
            desc = str(row.get("description") or "").strip()[:240]
            location = str(row.get("location") or "").strip()
            bundled = bool(row.get("bundled", False))
            discovered_skills.append(
                DiscoveredSkill(
                    name=name,
                    description=desc,
                    location=location,
                    bundled=bundled,
                    tier=classify_skill_tier(name, desc),
                )
            )

        # 2. Discover primary agent postures (build / plan or declared_agents)
        agent_candidates = list(self.backend_cfg.declared_agents) or ["build", "plan"]
        discovered_agents: list[DiscoveredAgent] = []
        for agent_name in agent_candidates:
            agent_res = self._run_mimo("debug", "agent", agent_name, timeout=15)
            if agent_res.returncode != 0:
                continue
            summary = f"Native MiMoCode agent '{agent_name}'"
            mode = "primary"
            try:
                agent_obj: object = json.loads((agent_res.stdout or "").strip())
                if isinstance(agent_obj, dict):
                    ad = cast(dict[str, Any], agent_obj)
                    if isinstance(ad.get("mode"), str) and ad["mode"].strip():
                        mode = str(ad["mode"]).strip()
                    if isinstance(ad.get("description"), str) and ad["description"].strip():
                        summary = str(ad["description"]).strip()[:240]
            except ValueError:
                pass
            discovered_agents.append(
                DiscoveredAgent(name=agent_name, mode=mode, summary=summary)
            )

        return BackendCapabilityManifest(
            backend=self.backend_name,
            adapter=self.adapter_name,
            registered_at=now,
            verified_at=now,
            cli_version=version,
            enforcement_level="native_worktree_policy",
            agents=discovered_agents,
            skills=discovered_skills,
        )

    def compile_worktree_policy(
        self,
        worktree_path: Path,
        *,
        policy: WorkerCapabilityPolicy,
        manifest: BackendCapabilityManifest | None,
        praxis_skills: Sequence[SkillSpec],
        leased_skills: Sequence[str] = (),
    ) -> CompiledEnforcement:
        policy_file = worktree_path / MIMOCODE_POLICY_FILENAME
        if policy_file.exists() and _is_git_tracked(worktree_path, MIMOCODE_POLICY_FILENAME):
            raise SandboxError(
                f"Target repository already tracks {MIMOCODE_POLICY_FILENAME!r}; "
                "refusing to overwrite tracked file to avoid polluting repo diff."
            )

        allowed_skills, denied_skills = resolve_policy_skills(manifest, policy, leased_skills)
        leased_set = {s.strip() for s in leased_skills if s.strip()}

        # 1. Compile permission.skill: default deny -> allow Praxis & policy -> explicit deny
        skill_rules: dict[str, str] = {"*": "deny"}
        prefix = self.backend_cfg.skill_dir_prefix
        if prefix:
            skill_rules[f"{prefix}*"] = "allow"
        for ps in praxis_skills:
            staged_name = f"{prefix}{ps.name}" if prefix else ps.name
            skill_rules[staged_name] = "allow"
        for name in allowed_skills:
            skill_rules[name] = "allow"
        for pat in policy.deny_skills:
            clean_pat = pat.strip()
            if not clean_pat:
                continue
            # Do not overwrite an explicit single-task leased skill with a broad deny glob
            if any(matches_skill_patterns(ls, [clean_pat]) for ls in leased_set):
                continue
            skill_rules[clean_pat] = "deny"
        for name in denied_skills:
            skill_rules[name] = "deny"
        # Re-assert explicitly leased skills last so single-task leases take precedence over globs
        for ls in leased_skills:
            clean_ls = ls.strip()
            if clean_ls:
                skill_rules[clean_ls] = "allow"

        # 2. Compile permission.external_directory for denied skill locations (mimocode `/*` glob)
        ext_dir_rules: dict[str, str] = {}
        if manifest is not None:
            denied_set = set(denied_skills)
            for skill in manifest.skills:
                if skill.name in denied_set and skill.location:
                    parent_dir = _parent_location_dir(skill.location)
                    if parent_dir is not None:
                        glob_dir = f"{parent_dir.rstrip('/')}/*"
                        ext_dir_rules[glob_dir] = "deny"

        # 3. Protect Praxis metadata & staged skills from edits
        mount_dir = self.backend_cfg.skill_mount_dir
        staged_glob = f"{mount_dir}/{prefix}*" if prefix else f"{mount_dir}/*"
        edit_rules: dict[str, str] = {
            MIMOCODE_POLICY_FILENAME: "deny",
            CONTEXT_FILENAME: "deny",
            PROMPT_FILENAME: "deny",
            staged_glob: "deny",
        }

        permission_block: dict[str, Any] = {
            "skill": skill_rules,
            "edit": edit_rules,
        }
        if ext_dir_rules:
            permission_block["external_directory"] = ext_dir_rules

        doc = {
            "$schema": MIMOCODE_SCHEMA_URL,
            "permission": permission_block,
        }
        rendered = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
        atomic_write_text(policy_file, rendered)
        digest = "sha256:" + hashlib.sha256(policy_file.read_bytes()).hexdigest()

        return CompiledEnforcement(
            enforcement_level="native_worktree_policy",
            managed_files=[MIMOCODE_POLICY_FILENAME],
            integrity_hashes={MIMOCODE_POLICY_FILENAME: digest},
            allowed_skills=allowed_skills,
            denied_skills=denied_skills,
        )

    def detect_permission_denials(self, transcript_text: str) -> list[str]:
        denied: list[str] = []

        def _add(name: str) -> None:
            cleaned = name.strip()
            if cleaned and cleaned != "*" and cleaned not in denied:
                denied.append(cleaned)

        for raw_line in transcript_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    obj: object = json.loads(line)
                except ValueError:
                    obj = None
                if isinstance(obj, dict):
                    d = cast(dict[str, Any], obj)
                    # Check MiMoCode tool_use/step error events mentioning skill permission denial
                    part_obj: object = d.get("part")
                    if isinstance(part_obj, dict):
                        part = cast(dict[str, Any], part_obj)
                        tool_name = str(part.get("tool") or "").lower()
                        state_obj: object = part.get("state")
                        if isinstance(state_obj, dict):
                            state = cast(dict[str, Any], state_obj)
                            status = str(state.get("status") or "").lower()
                            err_text = str(state.get("error") or "")
                            if status == "error" and (
                                "permission" in err_text.lower() or "denied" in err_text.lower()
                            ):
                                inp_obj: object = state.get("input")
                                if tool_name == "skill" and isinstance(inp_obj, dict):
                                    inp = cast(dict[str, Any], inp_obj)
                                    sk = str(inp.get("name") or inp.get("skill") or "")
                                    if sk:
                                        _add(sk)
                                        continue
                                for m in _MIMO_DENIAL_TEXT_RE.finditer(err_text):
                                    _add(m.group(1))
                    if d.get("type") in ("error", "permission_denied"):
                        msg = str(d.get("error") or d.get("message") or "")
                        sk_direct = str(d.get("skill") or "")
                        if sk_direct:
                            _add(sk_direct)
                        for m in _MIMO_DENIAL_TEXT_RE.finditer(msg):
                            _add(m.group(1))
                    continue

            for m in _MIMO_DENIAL_TEXT_RE.finditer(line):
                _add(m.group(1))

        return denied
