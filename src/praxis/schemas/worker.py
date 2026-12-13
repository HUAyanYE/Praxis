"""Ephemeral Worker invocation, budget, sandbox profile, and return schemas (M4)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from praxis.schemas.log import ULID_RE, TrustLevel

WorkerMode = Literal["detached", "interactive_attached"]
SandboxProfile = Literal[
    "tool_readonly",
    "web_readonly",
    "worktree_native",
    "host_gated",
]
SizeTier = Literal["S", "M", "L"]
WorkerOutcomeStatus = Literal[
    "succeeded",
    "failed",
    "aborted_loop",
    "paused",
    "detached_completed",
]


class WorkerBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    est_tier: SizeTier = "M"
    soft_pause_sec: int = Field(default=900, ge=30)
    hard_ceiling_usd: float = Field(default=5.0, gt=0.0)
    hard_ceiling_sec: int = Field(default=3600, ge=60)


class WorkerInvocation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    mode: WorkerMode
    role_profile: str | None = None
    extra_skills: list[str] = Field(default_factory=list[str])
    space: str | None = None
    requested_external_skills: list[str] = Field(default_factory=list[str])
    backend: str = Field(min_length=1, max_length=64)
    sandbox_profile: SandboxProfile
    target_repo: Path | None = None
    spec: str = Field(min_length=1, max_length=16_000)
    context_files: list[str] = Field(default_factory=list[str])
    budget: WorkerBudget = Field(default_factory=WorkerBudget)

    @field_validator("task_id")
    @classmethod
    def _val_ulid(cls, value: str) -> str:
        if not ULID_RE.match(value):
            raise ValueError(f"Invalid worker task_id ULID: {value!r}")
        return value

    @model_validator(mode="after")
    def _val_backend_sandbox_compatibility(self) -> WorkerInvocation:
        if self.backend == "inhouse_subagent":
            if self.sandbox_profile not in ("tool_readonly", "web_readonly"):
                raise ValueError(
                    f"inhouse_subagent only supports 'tool_readonly' or 'web_readonly' "
                    f"(got {self.sandbox_profile!r})."
                )
        elif self.sandbox_profile != "worktree_native":
            raise ValueError(
                f"External backend {self.backend!r} only supports 'worktree_native' "
                f"(got {self.sandbox_profile!r})."
            )
        return self


class WorkerReturn(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    status: WorkerOutcomeStatus
    artifacts: list[str] = Field(default_factory=list[str])
    summary: str = Field(min_length=1, max_length=16_000)
    transcript_ref: str | None = None
    trust: TrustLevel = "external_untrusted"
    active_sec: float = Field(ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    worktree_path: Path | None = None
    approval_id: str | None = None
