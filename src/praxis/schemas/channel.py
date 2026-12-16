"""Channel 5-in / 5-out protocol schemas for M6c decoupled interaction plane."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from praxis.schemas.approval import ActionType, ApprovalStatus, ApprovalTicket
from praxis.schemas.decision import DecisionCard
from praxis.schemas.signal import AttachmentRef

ChannelSecurityTier = Literal["local_trusted", "remote_e2ee_owned", "remote_relayed"]
ControlActionKind = Literal[
    "status",
    "list_targets",
    "switch_target",
    "attach_local",
    "focus_mode",
    "sync",
    "flush",
    "rollback",
    "list_approvals",
    "list_decisions",
    "recommend",
    "confirm_action",
    "cancel_action",
    "list_models",
    "switch_model",
    "handoff",
]
WorkerEventPhase = Literal[
    "started",
    "progress",
    "paused",
    "completed",
    "failed",
    "cancelled",
]


class ChannelMeta(BaseModel):
    """Security and capability descriptor for an interaction channel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    channel_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9._:-]+$",
    )
    security_tier: ChannelSecurityTier = "remote_relayed"
    owner_verified: bool = False
    supports_streaming: bool = True
    supports_local_tty: bool = False
    remote_allow_host_cmd: bool = False
    downgrade_unverified_to_signal: bool = True
    sender_id: str | None = Field(default=None, max_length=120)

    @model_validator(mode="after")
    def _validate_security_invariants(self) -> ChannelMeta:
        if self.security_tier != "local_trusted" and self.supports_local_tty:
            raise ValueError(
                f"{self.security_tier} channels cannot declare supports_local_tty=True."
            )
        return self


# ---------------------------------------------------------------------------
# 5 Inbound Events (4 typed payloads + ChannelInboundEnvelope)
# ---------------------------------------------------------------------------


class UserMessageEvent(BaseModel):
    """Natural-language and/or multimodal attachment turn from the user."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["user_message"] = "user_message"
    text: str = Field(default="", max_length=32_000)
    attachments: list[AttachmentRef] = Field(
        default_factory=list[AttachmentRef],
        max_length=10,
    )

    @model_validator(mode="after")
    def _validate_non_empty(self) -> UserMessageEvent:
        if not self.text.strip() and not self.attachments:
            raise ValueError("UserMessageEvent must contain non-empty text or attachments.")
        return self


class DecisionResponseEvent(BaseModel):
    """Deterministic response to a pending DecisionCard or ApprovalTicket."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["decision_response"] = "decision_response"
    target_kind: Literal["decision", "approval"]
    target_id: str = Field(min_length=1, max_length=64)
    choice: str = Field(min_length=1, max_length=32)
    note: str | None = Field(default=None, max_length=2_000)


class WorkerRelayInputEvent(BaseModel):
    """Direct follow-up, answer, or cancellation addressed to a specific Worker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["worker_relay_input"] = "worker_relay_input"
    task_id: str = Field(min_length=1, max_length=64)
    action: Literal["answer", "followup", "cancel"] = "followup"
    text: str = Field(default="", max_length=32_000)
    attachments: list[AttachmentRef] = Field(
        default_factory=list[AttachmentRef],
        max_length=10,
    )

    @model_validator(mode="after")
    def _validate_payload(self) -> WorkerRelayInputEvent:
        if self.action != "cancel" and not self.text.strip() and not self.attachments:
            raise ValueError(
                "WorkerRelayInputEvent requires text or attachments unless cancelling."
            )
        return self


class ControlActionEvent(BaseModel):
    """Deterministic kernel control command (target switching, focus mode, sync, etc.)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["control_action"] = "control_action"
    action: ControlActionKind
    args: dict[str, Any] = Field(default_factory=dict)


ChannelInboundEvent = Annotated[
    UserMessageEvent | DecisionResponseEvent | WorkerRelayInputEvent | ControlActionEvent,
    Field(discriminator="kind"),
]


class ChannelInboundEnvelope(BaseModel):
    """Unified inbound envelope passed from any Channel adapter to ChannelRouter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    meta: ChannelMeta
    event: ChannelInboundEvent


# ---------------------------------------------------------------------------
# 5 Outbound Events
# ---------------------------------------------------------------------------


class AssistantReplyEvent(BaseModel):
    """Reply text (or streaming delta) from the main Praxis continuous stream."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["assistant_reply"] = "assistant_reply"
    text: str = ""
    is_delta: bool = False
    status_hint: str | None = None
    attachments: list[AttachmentRef] = Field(default_factory=list[AttachmentRef])
    target: str = "main"


class DecisionCardEvent(BaseModel):
    """Proactive DecisionCard surfaced to a Channel."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["decision_card"] = "decision_card"
    card: DecisionCard


class ApprovalCardEvent(BaseModel):
    """Pending ApprovalTicket surfaced to a Channel (summary_only strips raw diffs/payloads)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["approval_card"] = "approval_card"
    approval_id: str = Field(min_length=1, max_length=64)
    action_type: ActionType
    status: ApprovalStatus
    tainted: bool = False
    reason: str = ""
    preview_summary: str = ""
    ticket: ApprovalTicket | None = None
    summary_only: bool = False

    @classmethod
    def from_ticket(
        cls,
        ticket: ApprovalTicket,
        *,
        summary_only: bool = False,
        preview_summary: str | None = None,
        reason_override: str | None = None,
    ) -> ApprovalCardEvent:
        reason = reason_override if reason_override is not None else ticket.reason
        summary = (
            preview_summary
            if preview_summary is not None
            else (
                f"[Remote Summary Only] action={ticket.action_type} | "
                f"tainted={ticket.tainted} | reason={reason[:200]} "
                "(full diff visible on local_trusted terminal only)"
                if summary_only
                else ticket.preview
            )
        )
        return cls(
            approval_id=ticket.approval_id,
            action_type=ticket.action_type,
            status=ticket.status,
            tainted=ticket.tainted,
            reason=reason,
            preview_summary=summary,
            ticket=None if summary_only else ticket,
            summary_only=summary_only,
        )


class WorkerStatusEvent(BaseModel):
    """Progress or result notification from a focused or background Worker."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["worker_event"] = "worker_event"
    task_id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    phase: WorkerEventPhase
    summary: str
    approval_id: str | None = None
    attachments: list[AttachmentRef] = Field(default_factory=list[AttachmentRef])


class DigestNoticeEvent(BaseModel):
    """Structured notice / control response / autonomous digest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["digest_notice"] = "digest_notice"
    title: str = Field(min_length=1, max_length=200)
    items: list[str] = Field(default_factory=list)


ChannelOutboundEvent = Annotated[
    AssistantReplyEvent
    | DecisionCardEvent
    | ApprovalCardEvent
    | WorkerStatusEvent
    | DigestNoticeEvent,
    Field(discriminator="kind"),
]


class TargetDescriptor(BaseModel):
    """Selectable conversation target (main stream or active worker worktree)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_id: str
    label: str
    kind: Literal["main", "worker"]
    active: bool = False
    running: bool = False
    detail: str = ""
