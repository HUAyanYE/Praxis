"""Backend-agnostic external worker capability manifests, spaces, and dispatch schemas (M5a)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from praxis.schemas.worker import SandboxProfile, SizeTier, WorkerMode

CapabilityTier = Literal[
    "local_dev",
    "artifact_gen",
    "web_browser",
    "external_account",
    "unknown",
]

EnforcementLevel = Literal[
    "native_worktree_policy",
    "advisory_only",
]


def _require_tz_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value


class DiscoveredSkill(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=240)
    location: str = ""
    bundled: bool = False
    tier: CapabilityTier = "unknown"


class DiscoveredAgent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=120)
    mode: str = "primary"
    summary: str = Field(default="", max_length=240)


class BackendCapabilityManifest(BaseModel):
    """Persisted registration record stored at ~/.praxis/backends/<name>.manifest.json."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: str = Field(min_length=1, max_length=64)
    adapter: str = Field(min_length=1, max_length=64)
    registered_at: datetime
    verified_at: datetime
    cli_version: str = ""
    enforcement_level: EnforcementLevel
    agents: list[DiscoveredAgent] = Field(default_factory=list[DiscoveredAgent])
    skills: list[DiscoveredSkill] = Field(default_factory=list[DiscoveredSkill])

    @field_validator("registered_at")
    @classmethod
    def _val_reg_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "BackendCapabilityManifest.registered_at")

    @field_validator("verified_at")
    @classmethod
    def _val_ver_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "BackendCapabilityManifest.verified_at")


class ManifestVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    backend: str
    previous_version: str
    current_version: str
    version_changed: bool
    reprobed: bool
    probe_error: str | None = None
    added_skills: list[str] = Field(default_factory=list[str])
    removed_skills: list[str] = Field(default_factory=list[str])
    new_high_risk_skills: list[str] = Field(default_factory=list[str])


class WorkerCapabilityPolicy(BaseModel):
    """Fine-grained external worker capability policy (replaces coarse normal/pure toggle)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allow_tiers: list[CapabilityTier] = Field(default_factory=lambda: ["local_dev"])
    allow_skills: list[str] = Field(default_factory=list[str])
    deny_skills: list[str] = Field(default_factory=lambda: ["lark-*", "weread*", "*mail*"])


class CompiledEnforcement(BaseModel):
    """Adapter-compiled worktree policy files and tamper-detection SHA-256 hashes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enforcement_level: EnforcementLevel
    managed_files: list[str] = Field(default_factory=list[str])
    integrity_hashes: dict[str, str] = Field(default_factory=dict[str, str])
    allowed_skills: list[str] = Field(default_factory=list[str])
    denied_skills: list[str] = Field(default_factory=list[str])
    warnings: list[str] = Field(default_factory=list[str])


class SpaceConfig(BaseModel):
    """Static domain policy entry in ~/.praxis/spaces.toml (read-only lookup per dispatch)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    description: str = ""
    repo: Path | None = None
    wiki_scope: list[str] = Field(default_factory=list[str])
    default_backend: str | None = None
    skill_scopes: list[str] = Field(default_factory=lambda: ["global"])
    archived: bool = False
    worker_policy: WorkerCapabilityPolicy = Field(default_factory=WorkerCapabilityPolicy)


class SpacesRegistryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    default: SpaceConfig = Field(
        default_factory=lambda: SpaceConfig(
            description="未登记仓库/临时任务的全局最保守兜底策略",
            skill_scopes=["global"],
            worker_policy=WorkerCapabilityPolicy(),
        )
    )
    spaces: dict[str, SpaceConfig] = Field(default_factory=dict[str, SpaceConfig])


class DispatchPlan(BaseModel):
    """Deterministic stateless dispatch plan rendered for explicit user confirmation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_space: str | None = None
    backend: str = Field(min_length=1, max_length=64)
    mode: WorkerMode = "detached"
    sandbox_profile: SandboxProfile
    role_profile: str = Field(min_length=1, max_length=120)
    skills: list[str] = Field(default_factory=list[str])
    target_repo: Path | None = None
    spec: str = Field(min_length=1, max_length=16_000)
    est_tier: SizeTier = "M"
    allowed_external_skills: list[str] = Field(default_factory=list[str])
    denied_external_skills: list[str] = Field(default_factory=list[str])
    elevation_required_skills: list[str] = Field(default_factory=list[str])
    tainted_web_capability: bool = False
    advisory_fail_closed_reason: str | None = None
    rationale: str = Field(min_length=1, max_length=600)
    requires_user_confirmation: bool = True
