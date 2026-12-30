"""Pydantic v2 schemas for Praxis E2EE Mobile Gateway, Device Registry, and Wire Protocol."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from praxis.schemas.channel import ChannelOutboundEvent, ControlActionKind
from praxis.schemas.runtime import (
    ChatHistoryItem,
    ClientStateSnapshot,
    DaemonStatusSnapshot,
    HistoryDigestBanner,
)
from praxis.schemas.signal import AttachmentRef


class HostIdentityRecord(BaseModel):
    """Persistent host P-256 ECDSA identity stored in `~/.praxis/mobile/host_key.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host_id: str = Field(min_length=8, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    created_at: datetime
    private_key_pem: str = Field(min_length=32)
    public_key_raw_b64: str = Field(min_length=40, max_length=160)


class PairedDevice(BaseModel):
    """Paired owner mobile device authorized as `remote_e2ee_owned`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    device_id: str = Field(min_length=6, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    name: str = Field(min_length=1, max_length=64)
    channel_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._:-]+$")
    public_key_raw_b64: str = Field(min_length=40, max_length=160)
    paired_at: datetime
    last_seen_at: datetime | None = None
    revoked: bool = False
    allow_high_risk_approval: bool = False


class DeviceRegistryState(BaseModel):
    """Persisted `~/.praxis/mobile/devices.json` registry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    devices: dict[str, PairedDevice] = Field(default_factory=dict[str, PairedDevice])


class PairingOffer(BaseModel):
    """Short-lived one-time pairing offer encoded into QR / pairing link."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    relay_url: str = Field(min_length=6, max_length=500)
    host_id: str = Field(min_length=8, max_length=64)
    host_pub_b64: str = Field(min_length=40, max_length=160)
    pair_token: str = Field(min_length=32, max_length=128)
    device_name_hint: str = Field(default="android", max_length=64)
    expires_at: datetime


class PendingPairingRecord(BaseModel):
    """Persisted active one-time pairing token (`~/.praxis/mobile/pairing.json`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pair_token: str = Field(min_length=32, max_length=128)
    device_name_hint: str = Field(default="android", max_length=64)
    created_at: datetime
    expires_at: datetime
    consumed: bool = False


# ---------------------------------------------------------------------------
# Unencrypted handshake / pairing payloads carried inside Relay opaque envelopes
# ---------------------------------------------------------------------------


class PairRequestPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pair_req"] = "pair_req"
    device_id: str = Field(min_length=6, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    device_name: str = Field(min_length=1, max_length=64)
    device_pub_b64: str = Field(min_length=40, max_length=160)
    pair_proof_b64: str = Field(min_length=32, max_length=128)
    sig_b64: str = Field(min_length=40, max_length=160)


class PairAckPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pair_ack"] = "pair_ack"
    ok: bool
    device_id: str = ""
    channel_id: str = ""
    host_id: str = ""
    sig_b64: str = ""
    relay_client_token: str = ""
    error: str | None = None


class HandshakeHelloPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["hello"] = "hello"
    device_id: str = Field(min_length=6, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    c_eph_pub_b64: str = Field(min_length=40, max_length=160)
    c_nonce_b64: str = Field(min_length=16, max_length=64)
    ts_ms: int = Field(ge=1)
    sig_b64: str = Field(min_length=40, max_length=160)


class HandshakeAckPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["hello_ack"] = "hello_ack"
    ok: bool
    h_eph_pub_b64: str = ""
    h_nonce_b64: str = ""
    channel_id: str = ""
    sig_b64: str = ""
    error: str | None = None


class EncryptedEnvelopePayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["enc"] = "enc"
    seq: int = Field(ge=1)
    ct: str = Field(min_length=16)


# ---------------------------------------------------------------------------
# E2EE Plaintext Application Messages (exist ONLY inside AES-256-GCM ciphertext!)
# ---------------------------------------------------------------------------


MobileClientOp = Literal[
    "ping",
    "status",
    "history",
    "chat",
    "control",
    "decision",
    "worker_relay",
    "upload_chunk",
    "cancel_req",
]

MobileHostOp = Literal[
    "pong",
    "status",
    "history_sync",
    "text_delta",
    "reasoning_delta",
    "tool_call",
    "outbound_events",
    "push_events",
    "upload_ack",
    "error",
]


class MobileClientPlaintext(BaseModel):
    """Decrypted Mobile -> Host application frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    req_id: str = Field(min_length=1, max_length=64)
    op: MobileClientOp
    text: str = Field(default="", max_length=32_000)
    attachments: list[AttachmentRef] = Field(default_factory=list[AttachmentRef], max_length=10)
    action: ControlActionKind | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    target_kind: Literal["decision", "approval"] | None = None
    target_id: str | None = None
    choice: str | None = None
    note: str | None = None
    task_id: str | None = None
    relay_action: Literal["answer", "followup", "cancel"] = "followup"
    target_req_id: str | None = None
    # Chunked E2EE attachment upload fields
    upload_id: str | None = Field(default=None, max_length=64)
    filename: str | None = Field(default=None, max_length=200)
    mime_type: str | None = Field(default=None, max_length=120)
    chunk_index: int = Field(default=0, ge=0)
    total_chunks: int = Field(default=1, ge=1, le=1024)
    chunk_b64: str = Field(default="", max_length=512_000)


class MobileHostPlaintext(BaseModel):
    """Decrypted Host -> Mobile application frame."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    req_id: str | None = None
    op: MobileHostOp
    delta: str = ""
    tool_name: str = ""
    tool_args_json: str = ""
    events: list[ChannelOutboundEvent] = Field(default_factory=list[ChannelOutboundEvent])
    history_items: list[ChatHistoryItem] = Field(default_factory=list[ChatHistoryItem])
    latest_digest: HistoryDigestBanner | None = None
    status: DaemonStatusSnapshot | None = None
    client_state: ClientStateSnapshot | None = None
    attachment: AttachmentRef | None = None
    upload_id: str | None = None
    error: str | None = None
