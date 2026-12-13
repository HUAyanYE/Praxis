"""Generic zero-code external CLI adapter (advisory_only fallback with Fail-Closed guard)."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from praxis.config import ExternalBackendConfig
from praxis.errors import WorkerError
from praxis.schemas.backend_manifest import (
    BackendCapabilityManifest,
    CompiledEnforcement,
    DiscoveredAgent,
    DiscoveredSkill,
    WorkerCapabilityPolicy,
)
from praxis.workers.adapters.base import (
    SubprocessRunner,
    classify_skill_tier,
    resolve_policy_skills,
)
from praxis.workers.skills import SkillSpec

_GENERIC_DENIAL_RE = re.compile(
    r"(?:\[PRAXIS_PERMISSION_DENIED:\s*([A-Za-z0-9_.-]+)\]"
    r"|permission\s+denied[^\n]{0,80}?skill[:=\s'\"`]+([A-Za-z0-9_.-]+))",
    re.IGNORECASE,
)


class GenericCliAdapter:
    """Backend-agnostic adapter for any CLI without native worktree permission compilation."""

    adapter_name: str = "generic"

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

    def probe_version(self) -> str:
        argv = [self.backend_cfg.executable, *self.backend_cfg.version_args]
        try:
            res = self._runner(
                argv,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise WorkerError(
                f"Failed to probe version for backend {self.backend_name!r}: {exc}"
            ) from exc

        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()[:240]
            raise WorkerError(
                f"Version probe failed for backend {self.backend_name!r} "
                f"(exit={res.returncode}): {detail}"
            )
        combined = (res.stdout or "").strip() or (res.stderr or "").strip()
        first_line = next((ln.strip() for ln in combined.splitlines() if ln.strip()), "")
        return first_line[:120]

    def probe_capabilities(self, *, now: datetime) -> BackendCapabilityManifest:
        version = self.probe_version()
        skills = [
            DiscoveredSkill(
                name=name.strip(),
                description="Declared in config.toml",
                location="",
                bundled=False,
                tier=classify_skill_tier(name),
            )
            for name in self.backend_cfg.declared_skills
            if name.strip()
        ]
        agents = [
            DiscoveredAgent(
                name=name.strip(),
                mode="primary",
                summary="Declared in config.toml",
            )
            for name in self.backend_cfg.declared_agents
            if name.strip()
        ]
        return BackendCapabilityManifest(
            backend=self.backend_name,
            adapter=self.adapter_name,
            registered_at=now,
            verified_at=now,
            cli_version=version,
            enforcement_level="advisory_only",
            agents=agents,
            skills=skills,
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
        del worktree_path, praxis_skills
        allowed, denied = resolve_policy_skills(manifest, policy, leased_skills)
        warnings: list[str] = []
        if denied:
            warnings.append(
                f"Backend {self.backend_name!r} uses advisory_only enforcement; "
                f"cannot natively disable host-level skills {denied}."
            )
        return CompiledEnforcement(
            enforcement_level="advisory_only",
            managed_files=[],
            integrity_hashes={},
            allowed_skills=allowed,
            denied_skills=denied,
            warnings=warnings,
        )

    def detect_permission_denials(self, transcript_text: str) -> list[str]:
        found: list[str] = []
        for match in _GENERIC_DENIAL_RE.finditer(transcript_text):
            skill_name = (match.group(1) or match.group(2) or "").strip()
            if skill_name and skill_name not in found:
                found.append(skill_name)
        return found
