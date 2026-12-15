"""Zero-dependency JSONL RemoteBridgeChannel proving heterogeneous remote_relayed channels."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from praxis.schemas.channel import (
    ChannelInboundEnvelope,
    ChannelInboundEvent,
    ChannelMeta,
    ChannelOutboundEvent,
    DigestNoticeEvent,
    UserMessageEvent,
    WorkerRelayInputEvent,
)
from praxis.storage.atomic import atomic_write_text, file_lock

MAX_BRIDGE_INBOX_BYTES = 2 * 1024 * 1024  # 2 MiB batch cap


class BridgeRouterProtocol(Protocol):
    """Minimal routing interface needed by RemoteBridgeChannel (local or IPC Daemon)."""

    async def handle_envelope(
        self,
        envelope: ChannelInboundEnvelope,
    ) -> list[ChannelOutboundEvent]: ...

    def sanitize_outbound(
        self,
        event: ChannelOutboundEvent,
        meta: ChannelMeta,
    ) -> ChannelOutboundEvent: ...


class RemoteBridgeFrame(BaseModel):
    """Inbound JSONL frame from a remote IM / mobile relay bridge."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sender_id: str = Field(min_length=1, max_length=120)
    event: ChannelInboundEvent


class RemoteBridgeChannel:
    """Lightweight JSONL file/stream bridge with strict owner whitelist and remote_relayed tier.

    Inbound JSON frames can NEVER spoof `security_tier`, `owner_verified`, `supports_local_tty`,
    or `remote_allow_host_cmd` — all security metadata is stamped authoritatively by this adapter.
    """

    def __init__(
        self,
        *,
        router: BridgeRouterProtocol,
        channel_id: str = "mobile_bridge",
        allowed_owner_ids: Iterable[str] = (),
        remote_allow_host_cmd: bool = False,
        downgrade_unverified_to_signal: bool = True,
    ) -> None:
        self.router = router
        self.channel_id = channel_id
        self.allowed_owner_ids = {s.strip() for s in allowed_owner_ids if s.strip()}
        self.remote_allow_host_cmd = remote_allow_host_cmd
        self.downgrade_unverified_to_signal = downgrade_unverified_to_signal

    def build_meta(self, sender_id: str) -> ChannelMeta:
        clean_sender = sender_id.strip()
        verified = bool(clean_sender and clean_sender in self.allowed_owner_ids)
        return ChannelMeta(
            channel_id=self.channel_id,
            security_tier="remote_relayed",
            owner_verified=verified,
            supports_streaming=False,
            supports_local_tty=False,
            remote_allow_host_cmd=self.remote_allow_host_cmd,
            downgrade_unverified_to_signal=self.downgrade_unverified_to_signal,
            sender_id=clean_sender or "unknown",
        )

    def _safe_error_event(self, title: str, detail: str) -> DigestNoticeEvent:
        meta = self.build_meta("")
        ev = DigestNoticeEvent(title=title, items=[detail])
        sanitized = self.router.sanitize_outbound(ev, meta)
        assert isinstance(sanitized, DigestNoticeEvent)
        return sanitized

    async def handle_frame(self, frame: RemoteBridgeFrame) -> list[ChannelOutboundEvent]:
        meta = self.build_meta(frame.sender_id)
        # Defense-in-depth (H2): remote JSON frames cannot supply host-local file paths
        if isinstance(frame.event, (UserMessageEvent, WorkerRelayInputEvent)) and any(
            att.kind != "url" for att in frame.event.attachments
        ):
            return [
                self._safe_error_event(
                    "Attachment Rejected",
                    "Remote bridge frames cannot reference host-local blob paths.",
                )
            ]
        envelope = ChannelInboundEnvelope(meta=meta, event=frame.event)
        return await self.router.handle_envelope(envelope)

    async def process_jsonl_line(self, raw_line: str) -> list[str]:
        """Parse one inbound JSONL line and return sanitized serialized outbound JSONL lines."""
        line = raw_line.strip()
        if not line:
            return []
        try:
            payload = json.loads(line)
            frame = RemoteBridgeFrame.model_validate(payload)
        except json.JSONDecodeError as exc:
            err = self._safe_error_event(
                "Invalid Bridge Frame",
                f"Malformed JSON at line {exc.lineno} col {exc.colno}.",
            )
            return [err.model_dump_json()]
        except ValidationError as exc:
            # Never echo raw input_value back over remote wire (M1)
            fields = ", ".join(
                ".".join(str(p) for p in e.get("loc", ())) or "frame" for e in exc.errors()[:5]
            )
            err = self._safe_error_event(
                "Invalid Bridge Frame",
                f"Schema validation failed ({exc.error_count()} error(s) at: {fields}).",
            )
            return [err.model_dump_json()]

        try:
            outbound = await self.handle_frame(frame)
        except Exception as exc:
            err = self._safe_error_event(
                "Bridge Execution Error",
                f"{type(exc).__name__}: {exc}",
            )
            return [err.model_dump_json()]
        return [ev.model_dump_json() for ev in outbound]

    async def process_jsonl_file(
        self,
        inbox_jsonl: Path,
        outbox_jsonl: Path,
        *,
        consume_inbox: bool = False,
    ) -> int:
        """Consume an inbound JSONL batch file under file lock and atomically write outbox."""
        if not inbox_jsonl.is_file():
            return 0
        with file_lock(inbox_jsonl):
            if inbox_jsonl.stat().st_size > MAX_BRIDGE_INBOX_BYTES:
                raise ValueError(
                    f"Bridge inbox exceeds {MAX_BRIDGE_INBOX_BYTES} bytes: {inbox_jsonl}"
                )
            raw_lines = inbox_jsonl.read_text(encoding="utf-8-sig").splitlines()
            out_lines: list[str] = []
            processed = 0
            for raw_line in raw_lines:
                if not raw_line.strip():
                    continue
                processed += 1
                out_lines.extend(await self.process_jsonl_line(raw_line))
            content = ("\n".join(out_lines) + "\n") if out_lines else ""
            atomic_write_text(outbox_jsonl, content)
            if consume_inbox and processed > 0:
                atomic_write_text(inbox_jsonl, "")
            return processed
