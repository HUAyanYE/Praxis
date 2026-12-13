"""External backend adapter protocol and backend-agnostic policy helpers (M5a)."""

from __future__ import annotations

import fnmatch
import subprocess
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Protocol

from praxis.schemas.backend_manifest import (
    BackendCapabilityManifest,
    CapabilityTier,
    CompiledEnforcement,
    WorkerCapabilityPolicy,
)
from praxis.workers.skills import SkillSpec

SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]

_EXTERNAL_ACCOUNT_PATTERNS = (
    "lark*",
    "feishu*",
    "weread*",
    "*mail*",
    "gmail*",
    "outlook*",
    "calendar*",
    "slack*",
    "telegram*",
    "wechat*",
    "dingtalk*",
    "notion*",
    "jira*",
    "linear*",
    "im-*",
)

_WEB_BROWSER_PATTERNS = (
    "playwright*",
    "browser*",
    "puppeteer*",
    "selenium*",
    "chrome*",
    "web-*",
    "crawl*",
    "scrape*",
    "web_search*",
    "fetch*",
)

_ARTIFACT_GEN_PATTERNS = (
    "docx*",
    "pptx*",
    "xlsx*",
    "pdf*",
    "word*",
    "excel*",
    "slide*",
    "canvas*",
    "diagram*",
    "mermaid*",
    "svg*",
    "image*",
    "video*",
    "audio*",
    "doc-coauthoring*",
)

_LOCAL_DEV_PATTERNS = (
    "git*",
    "code*",
    "test*",
    "pytest*",
    "lint*",
    "refactor*",
    "debug*",
    "build*",
    "python*",
    "rust*",
    "node*",
    "dev*",
    "sql*",
    "diff*",
    "audit*",
    "skill-creator*",
    "find-skills*",
    "frontend*",
    "backend*",
    "mcp-builder*",
    "webapp-testing*",
)


def matches_skill_patterns(skill_name: str, patterns: Sequence[str]) -> bool:
    """Case-insensitive glob matching against skill names."""
    lowered = skill_name.strip().lower()
    return any(fnmatch.fnmatchcase(lowered, pat.strip().lower()) for pat in patterns if pat.strip())


def classify_skill_tier(name: str, description: str = "") -> CapabilityTier:
    """Kernel-owned deterministic risk bucketing for discovered external skills."""
    lower_name = name.strip().lower()
    lower_desc = description.strip().lower()

    if matches_skill_patterns(lower_name, _EXTERNAL_ACCOUNT_PATTERNS):
        return "external_account"
    if matches_skill_patterns(lower_name, _WEB_BROWSER_PATTERNS):
        return "web_browser"
    if matches_skill_patterns(lower_name, _ARTIFACT_GEN_PATTERNS):
        return "artifact_gen"
    if matches_skill_patterns(lower_name, _LOCAL_DEV_PATTERNS):
        return "local_dev"

    # Secondary description cues for high-risk categories (fail closed toward higher risk)
    ext_kws = ("飞书", "lark", "feishu", "email", "mail", "calendar", "微信读书")
    if any(kw in lower_desc for kw in ext_kws):
        return "external_account"
    if any(kw in lower_desc for kw in ("playwright", "browser automation", "headless browser")):
        return "web_browser"
    art_kws = (".docx", ".pptx", ".xlsx", ".pdf", "powerpoint", "spreadsheet")
    if any(kw in lower_desc for kw in art_kws):
        return "artifact_gen"
    return "unknown"


def resolve_policy_skills(
    manifest: BackendCapabilityManifest | None,
    policy: WorkerCapabilityPolicy,
    leased_skills: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    """Compute exact `(allowed_skills, denied_skills)` from manifest, policy, and JIT leases."""
    leased_set = {s.strip() for s in leased_skills if s.strip()}
    allowed: list[str] = []
    denied: list[str] = []

    if manifest is not None:
        for skill in manifest.skills:
            if skill.name in leased_set:
                if skill.name not in allowed:
                    allowed.append(skill.name)
                continue
            if matches_skill_patterns(skill.name, policy.deny_skills):
                if skill.name not in denied:
                    denied.append(skill.name)
                continue
            if (
                matches_skill_patterns(skill.name, policy.allow_skills)
                or skill.tier in policy.allow_tiers
            ):
                if skill.name not in allowed:
                    allowed.append(skill.name)
            else:
                if skill.name not in denied:
                    denied.append(skill.name)

    # Ensure explicitly leased skills not listed in manifest still propagate to allowed
    for leased in leased_skills:
        clean = leased.strip()
        if clean and clean not in allowed:
            allowed.append(clean)

    return allowed, denied


def check_advisory_fail_closed(
    manifest: BackendCapabilityManifest | None,
    policy: WorkerCapabilityPolicy,
    leased_skills: Sequence[str] = (),
) -> list[str]:
    """Return high-risk/unknown skills that an advisory_only backend cannot natively block."""
    if manifest is None or manifest.enforcement_level != "advisory_only":
        return []
    _, denied = resolve_policy_skills(manifest, policy, leased_skills)
    denied_set = set(denied)
    return [
        skill.name
        for skill in manifest.skills
        if skill.name in denied_set and skill.tier in ("external_account", "unknown")
    ]


class ExternalBackendAdapter(Protocol):
    """Unified 4-method adapter contract decoupling Praxis core from specific CLI binaries."""

    adapter_name: str

    def probe_version(self) -> str: ...

    def probe_capabilities(self, *, now: datetime) -> BackendCapabilityManifest: ...

    def compile_worktree_policy(
        self,
        worktree_path: Path,
        *,
        policy: WorkerCapabilityPolicy,
        manifest: BackendCapabilityManifest | None,
        praxis_skills: Sequence[SkillSpec],
        leased_skills: Sequence[str] = (),
    ) -> CompiledEnforcement: ...

    def detect_permission_denials(self, transcript_text: str) -> list[str]: ...
