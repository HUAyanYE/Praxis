"""Approval Gatekeeper & PersonalWiki structured patch schemas (M3 & M4 final contract)."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from praxis.schemas.log import ULID_RE


class WikiCreateFileOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["create_file"] = "create_file"
    rel_path: str = Field(min_length=1, max_length=260)
    content: str = Field(min_length=1, max_length=64_000)


class WikiReplaceBlockOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["replace_block"] = "replace_block"
    rel_path: str = Field(min_length=1, max_length=260)
    target_exact: str = Field(min_length=1)
    replacement: str


class WikiAppendSectionOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["append_section"] = "append_section"
    rel_path: str = Field(min_length=1, max_length=260)
    content: str = Field(min_length=1, max_length=16_000)


class WikiDeleteFileOp(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["delete_file"] = "delete_file"
    rel_path: str = Field(min_length=1, max_length=260)
    reason: str = Field(min_length=1, max_length=240)


WikiEditOp = Annotated[
    WikiCreateFileOp | WikiReplaceBlockOp | WikiAppendSectionOp | WikiDeleteFileOp,
    Field(discriminator="op"),
]


class CompiledWikiPatch(BaseModel):
    """Deterministically compiled immutable wiki patch with optimistic-lock fingerprint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rel_path: str = Field(min_length=1, max_length=260)
    op: Literal["create", "modify", "delete"]
    base_sha256: str | None = None
    new_content: str | None = None
    unified_diff: str


ActionType = Literal[
    "wiki_apply_patch",
    "skill_apply_patch",
    "jit_escalate",
    "host_cmd",
    "budget_extend",
    "external_io",
]
PolicyDecision = Literal["allow", "deny", "require_approval"]
ApprovalStatus = Literal["pending", "approved", "rejected", "expired", "executed", "failed"]


class WikiPatchActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: Literal["wiki_apply_patch"] = "wiki_apply_patch"
    patches: list[CompiledWikiPatch] = Field(min_length=1)
    commit_message: str = Field(min_length=1, max_length=160)
    source_logs: list[str] = Field(default_factory=list[str])
    distill_candidate_ids: list[str] = Field(default_factory=list[str])


class JitEscalateActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: Literal["jit_escalate"] = "jit_escalate"
    task_id: str = Field(min_length=1, max_length=64)
    requested_capability: Literal[
        "network_readonly",
        "worktree_write",
        "host_script",
        "external_skill",
    ]
    target_skills: list[str] = Field(default_factory=list[str])
    justification: str = Field(min_length=1, max_length=300)
    duration_sec: int = Field(default=300, ge=30, le=3600)

    @field_validator("target_skills")
    @classmethod
    def _val_target_skills(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in value:
            s = item.strip()
            if not s or "*" in s or "?" in s:
                raise ValueError(
                    f"Invalid target_skill {item!r}: wildcards and empty names are forbidden."
                )
            if s not in cleaned:
                cleaned.append(s)
        return cleaned

    @model_validator(mode="after")
    def _val_external_skill_targets(self) -> JitEscalateActionPayload:
        if self.requested_capability == "external_skill" and not self.target_skills:
            raise ValueError(
                "JitEscalateActionPayload with requested_capability='external_skill' "
                "must specify at least one explicit target_skill."
            )
        return self


class HostCmdActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: Literal["host_cmd"] = "host_cmd"
    script_name: str = Field(min_length=1, max_length=120)
    resolved_argv: list[str] = Field(min_length=1)
    cwd: str = Field(min_length=1)


class BudgetExtendActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: Literal["budget_extend"] = "budget_extend"
    task_id: str = Field(min_length=1, max_length=64)
    add_soft_sec: int = Field(ge=60, le=7200)
    new_hard_ceiling_usd: float | None = Field(default=None, gt=0)


class CompiledSkillFileOp(BaseModel):
    """Atomic declarative file operation inside ~/.praxis/skills/ or ~/.praxis/roles/."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    op: Literal["create", "modify", "archive", "restore"]
    target_rel_path: str = Field(min_length=1, max_length=260)
    base_sha256: str | None = None
    new_content: str | None = None
    unified_diff: str


class SkillPatchActionPayload(BaseModel):
    """Atomic multi-file skill evolution payload (SKILL.md + optional role binding)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: Literal["skill_apply_patch"] = "skill_apply_patch"
    skill_name: str = Field(min_length=1, max_length=64)
    scope: str = Field(default="global", min_length=1, max_length=80)
    ops: list[CompiledSkillFileOp] = Field(min_length=1, max_length=6)
    evidence_ids: list[str] = Field(default_factory=list[str])


class ExternalIOActionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: Literal["external_io"] = "external_io"
    target: str = Field(min_length=1, max_length=260)
    operation: str = Field(min_length=1, max_length=80)
    summary: str = Field(min_length=1, max_length=600)


ApprovalPayload = Annotated[
    WikiPatchActionPayload
    | SkillPatchActionPayload
    | JitEscalateActionPayload
    | HostCmdActionPayload
    | BudgetExtendActionPayload
    | ExternalIOActionPayload,
    Field(discriminator="action_type"),
]


def compute_payload_hash(payload: ApprovalPayload) -> str:
    """Compute canonical SHA-256 digest of an ApprovalPayload (anti-TOCTOU lock)."""
    canonical = json.dumps(
        payload.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def compute_ticket_hash(
    payload: ApprovalPayload,
    *,
    preview: str,
    tainted: bool,
    expires_at: datetime,
    task_id: str | None,
    hmac_key: bytes | None = None,
) -> str:
    """Compute canonical digest locking action_payload & metadata (keyed HMAC when hmac_key set)."""
    envelope = {
        "action_payload": payload.model_dump(mode="json"),
        "preview": preview,
        "tainted": tainted,
        "expires_at": expires_at.isoformat(),
        "task_id": task_id,
    }
    canonical = json.dumps(
        envelope,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    if hmac_key is not None:
        digest = hmac.new(hmac_key, canonical, hashlib.sha256).hexdigest()
        return f"hmac-sha256:{digest}"
    digest = hashlib.sha256(canonical).hexdigest()
    return f"sha256:{digest}"


def _require_tz_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"ApprovalTicket.{field_name} must be timezone-aware.")
    return value


class ApprovalTicket(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    approval_id: str
    task_id: str | None = None
    created_at: datetime
    expires_at: datetime
    action_type: ActionType
    tainted: bool
    payload_hash: str
    preview: str
    reason: str = Field(min_length=1, max_length=300)
    status: ApprovalStatus = "pending"
    action_payload: ApprovalPayload
    decided_at: datetime | None = None
    decision_note: str | None = None

    @field_validator("approval_id")
    @classmethod
    def _val_ulid(cls, value: str) -> str:
        if not ULID_RE.match(value):
            raise ValueError(f"Invalid approval ULID: {value!r}")
        return value

    @field_validator("created_at")
    @classmethod
    def _val_created_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "created_at")

    @field_validator("expires_at")
    @classmethod
    def _val_expires_at(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "expires_at")

    @field_validator("decided_at")
    @classmethod
    def _val_decided_at(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            return _require_tz_aware(value, "decided_at")
        return None

    @model_validator(mode="after")
    def _val_action_type_matches_payload(self) -> ApprovalTicket:
        if self.action_type != self.action_payload.action_type:
            raise ValueError(
                f"ApprovalTicket.action_type ({self.action_type!r}) does not match "
                f"action_payload.action_type ({self.action_payload.action_type!r})"
            )
        return self
