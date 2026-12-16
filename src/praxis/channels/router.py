"""Unified orthogonal ChannelRouter: durable session state, actions, focus & background workers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from praxis.chat import ChatEngine
from praxis.config import channel_state_path_for
from praxis.errors import PraxisError
from praxis.gatekeeper.skill_patcher import rollback_skill_entry
from praxis.schemas.approval import ApprovalTicket, JitEscalateActionPayload
from praxis.schemas.backend_manifest import DispatchPlan
from praxis.schemas.channel import (
    ApprovalCardEvent,
    AssistantReplyEvent,
    ChannelInboundEnvelope,
    ChannelMeta,
    ChannelOutboundEvent,
    ControlActionEvent,
    DecisionCardEvent,
    DecisionResponseEvent,
    DigestNoticeEvent,
    TargetDescriptor,
    UserMessageEvent,
    WorkerEventPhase,
    WorkerRelayInputEvent,
    WorkerStatusEvent,
)
from praxis.schemas.log import LogEvent, SystemAuditPayload
from praxis.schemas.model import ALL_MODEL_ROLES
from praxis.schemas.signal import AttachmentRef, Signal, derive_signal_external_id
from praxis.schemas.worker import WorkerBudget, WorkerInvocation
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.storage.blobs import BlobStore
from praxis.storage.log_store import new_ulid
from praxis.workers.dispatcher import dispatch_plan_to_invocation
from praxis.workers.web import validate_public_url
from praxis.workers.worktree_ops import get_worktree_info, list_worktrees, merge_worktree

_SOURCE_ID_SAFE_RE = re.compile(r"[^a-z0-9_-]+")
_DIFF_HEADER_RE = re.compile(r"^(?:diff --git |--- |\+\+\+ |@@ )")
_CODE_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
_DEFAULT_ACTION_TTL_MINUTES = 30


class AmbiguousIdError(ValueError):
    """Raised when a short prefix/suffix matches more than one candidate ID."""


def resolve_unique_prefix(
    raw_ref: str,
    candidates: Sequence[str],
    *,
    label: str = "ID",
) -> str:
    """Resolve an exact ID, unique prefix, or unique suffix (min 3 chars unless exact)."""
    needle = raw_ref.strip()
    if not needle:
        raise ValueError(f"{label} must not be empty.")
    for cand in candidates:
        if cand == needle:
            return cand
    upper = needle.upper()
    ci_exact = [c for c in candidates if c.upper() == upper]
    if len(ci_exact) == 1:
        return ci_exact[0]
    if len(needle) < 3:
        raise ValueError(
            f"{label} {needle!r} not found (use at least 3 characters for prefix/suffix matching)."
        )
    prefix_matches = [c for c in candidates if c.upper().startswith(upper)]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(prefix_matches) > 1:
        preview = ", ".join(prefix_matches[:5])
        raise AmbiguousIdError(f"Ambiguous {label} prefix {needle!r}; matches: {preview}")
    suffix_matches = [c for c in candidates if c.upper().endswith(upper)]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if len(suffix_matches) > 1:
        preview = ", ".join(suffix_matches[:5])
        raise AmbiguousIdError(f"Ambiguous {label} suffix {needle!r}; matches: {preview}")
    raise ValueError(f"{label} not found: {needle!r}")


class PendingAction(BaseModel):
    """Per-channel durable transactional action awaiting deterministic owner confirmation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_id: str = Field(min_length=1, max_length=64)
    kind: Literal["dispatch_worker", "merge_worktree", "followup_worker"]
    summary: str
    created_at: datetime
    expires_at: datetime
    plan: DispatchPlan | None = None
    task_id: str | None = None
    spec: str | None = None
    decision_id: str | None = None
    choice: str | None = None
    note: str | None = None
    tainted: bool = False


PendingDispatch = PendingAction


class PersistedChannelState(BaseModel):
    """Atomic cross-process channel session state (~/.praxis/channel-state.json)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    targets_by_channel: dict[str, str] = Field(default_factory=dict[str, str])
    pending_actions: dict[str, PendingAction] = Field(default_factory=dict[str, PendingAction])


class ChannelStateStore:
    """File-locked atomic persistence enabling stateful multi-batch `praxis bridge run`."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self, *, now: datetime | None = None) -> PersistedChannelState:
        if not self.path.exists():
            return PersistedChannelState()
        try:
            raw = self.path.read_text(encoding="utf-8-sig").strip()
            if not raw:
                return PersistedChannelState()
            state = PersistedChannelState.model_validate_json(raw)
        except (OSError, ValueError, ValidationError):
            return PersistedChannelState()
        if now is not None:
            active_pending = {
                cid: pa for cid, pa in state.pending_actions.items() if now <= pa.expires_at
            }
            if len(active_pending) != len(state.pending_actions):
                return state.model_copy(update={"pending_actions": active_pending})
        return state

    def save(self, state: PersistedChannelState) -> None:
        with file_lock(self.path):
            serialized = json.dumps(
                state.model_dump(mode="json"),
                ensure_ascii=False,
                indent=2,
            )
            atomic_write_text(self.path, serialized + "\n")


def _safe_channel_source_id(channel_id: str) -> str:
    """Produce a Signal-valid lowercase source_id matching ^[a-z0-9][a-z0-9_-]{0,63}$."""
    cleaned = _SOURCE_ID_SAFE_RE.sub("_", channel_id.strip().lower()).strip("_-") or "remote"
    return f"channel_{cleaned}"[:64]


def _extract_url_from_attachment(att: AttachmentRef) -> str | None:
    for cand in (att.url, att.filename):
        if cand is None:
            continue
        s = cand.strip()
        if s.lower().startswith(("http://", "https://")):
            return s
    return None


def _redact_json_value(value: Any, *, redact_fn: Callable[[str], str], key_name: str = "") -> Any:
    if isinstance(value, str):
        if key_name.lower() in ("repo", "target_repo", "cwd", "path", "local_path"):
            base = Path(value).name or "repo"
            return f"<redacted-path:{redact_fn(base)}>"
        return redact_fn(value)[:240]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in cast(dict[object, object], value).items():
            ks = str(k)
            out[ks] = _redact_json_value(v, redact_fn=redact_fn, key_name=ks)
        return out
    if isinstance(value, list):
        return [
            _redact_json_value(item, redact_fn=redact_fn)
            for item in cast(list[object], value)
        ]
    return value


def _sanitize_remote_attachments(
    attachments: list[AttachmentRef],
    *,
    redact_fn: Callable[[str], str],
) -> list[AttachmentRef]:
    """Strip host-local file paths and redact URL/metadata for remote_relayed channels."""
    safe: list[AttachmentRef] = []
    for att in attachments:
        if att.kind != "url":
            continue
        safe_url = redact_fn(att.url or "")
        if not safe_url.lower().startswith(("http://", "https://")) or any(
            ch.isspace() for ch in safe_url
        ):
            continue
        safe.append(
            att.model_copy(
                update={
                    "url": safe_url[:2_000],
                    "filename": redact_fn(att.filename)[:200],
                    "caption": redact_fn(att.caption)[:400],
                }
            )
        )
    return safe


def _summarize_remote_worker_text(text: str, *, redact_fn: Callable[[str], str]) -> str:
    """Stateful secret redaction + code/diff stripping for remote_relayed channels."""
    redacted = redact_fn(text)
    safe_lines: list[str] = []
    in_code_fence = False
    in_diff_hunk = False
    stripped_sensitive = False

    for line in redacted.splitlines():
        if _CODE_FENCE_RE.match(line):
            in_code_fence = not in_code_fence
            stripped_sensitive = True
            continue
        if in_code_fence:
            stripped_sensitive = True
            continue
        if _DIFF_HEADER_RE.match(line):
            in_diff_hunk = True
            stripped_sensitive = True
            continue
        if in_diff_hunk:
            if not line or line[0] in ("+", "-", " ", "\\"):
                stripped_sensitive = True
                continue
            in_diff_hunk = False
        safe_lines.append(line)

    joined = "\n".join(safe_lines).strip()
    if stripped_sensitive:
        suffix = "\n[Remote Summary Only: private code/diff stripped; inspect locally via `/diff`]"
        joined = (joined[:600] + suffix) if joined else suffix.strip()
    elif len(joined) > 800:
        joined = joined[:800] + " ...[truncated for remote channel]"
    return joined


def _parse_bool_arg(raw: object, *, default: bool = True) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
        raise ValueError(f"Invalid boolean flag: {raw!r}")
    raise ValueError(f"Invalid boolean flag type: {type(raw).__name__}")


def _parse_minutes_arg(raw: object) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("minutes must be an integer, not bool.")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, str) and raw.strip():
        val = int(raw.strip())
    else:
        raise ValueError(f"Invalid minutes value: {raw!r}")
    if val < 1:
        raise ValueError("minutes must be >= 1.")
    return min(1440, val)


class ChannelRouter:
    """Single orthogonal entrypoint from all local/remote Channels into the Praxis micro-kernel."""

    def __init__(
        self,
        *,
        engine: ChatEngine,
        blob_store: BlobStore | None = None,
        home: Path | None = None,
        now_fn: Callable[[], datetime] | None = None,
        url_validator: Callable[[str], str] | None = None,
    ) -> None:
        self.engine = engine
        self.blob_store = blob_store
        self.home = home
        self._now_fn = now_fn or engine.now
        self._url_validator = url_validator or validate_public_url
        self._state_store = (
            ChannelStateStore(channel_state_path_for(home)) if home is not None else None
        )
        loaded = (
            self._state_store.load(now=self._now_fn())
            if self._state_store is not None
            else PersistedChannelState()
        )
        self.targets_by_channel: dict[str, str] = dict(loaded.targets_by_channel)
        self.pending_actions: dict[str, PendingAction] = dict(loaded.pending_actions)
        self.pending_dispatches = self.pending_actions
        # Keyed globally by task_id -> (owner_channel_id, Task) so no two channels collide!
        self._bg_tasks: dict[str, tuple[str, asyncio.Task[list[ChannelOutboundEvent]]]] = {}
        self._explicitly_cancelled: set[str] = set()
        self._completed_events: dict[str, list[ChannelOutboundEvent]] = {}

    def now(self) -> datetime:
        return self._now_fn()

    def _persist_state(self) -> None:
        if self._state_store is None:
            return
        self._state_store.save(
            PersistedChannelState(
                targets_by_channel=dict(self.targets_by_channel),
                pending_actions=dict(self.pending_actions),
            )
        )

    # ------------------------------------------------------------------
    # Pending Action helpers (per-channel durable transactional confirmation)
    # ------------------------------------------------------------------

    def set_pending_action(self, channel_id: str, action: PendingAction) -> None:
        self.pending_actions[channel_id] = action
        self._persist_state()

    def get_pending_action(self, channel_id: str) -> PendingAction | None:
        pa = self.pending_actions.get(channel_id)
        if pa is not None and self.now() > pa.expires_at:
            self.pending_actions.pop(channel_id, None)
            self._persist_state()
            return None
        return pa

    def pop_pending_action(self, channel_id: str) -> PendingAction | None:
        pa = self.pending_actions.pop(channel_id, None)
        if pa is not None:
            self._persist_state()
            if self.now() > pa.expires_at:
                return None
        return pa

    def clear_pending_action(self, channel_id: str) -> None:
        if channel_id in self.pending_actions:
            self.pending_actions.pop(channel_id, None)
            self._persist_state()

    def pop_pending_dispatch(self, channel_id: str) -> PendingAction | None:
        return self.pop_pending_action(channel_id)

    def clear_pending_dispatch(self, channel_id: str) -> None:
        self.clear_pending_action(channel_id)

    # ------------------------------------------------------------------
    # Short-ID & Target resolution helpers
    # ------------------------------------------------------------------

    def running_worker_task_ids(self) -> set[str]:
        return {tid for tid, (_cid, t) in self._bg_tasks.items() if not t.done()}

    def resolve_worktree_id(self, raw_ref: str) -> str:
        """Resolve a 1-based target ordinal, unique ULID prefix/suffix, or exact task_id."""
        cleaned = raw_ref.strip().removeprefix("worker:").strip()
        worktrees = list_worktrees(self.engine.config.workers.worktrees_root)
        ids = [wt.task_id for wt in worktrees]
        if cleaned.isdigit():
            idx = int(cleaned)
            if 1 <= idx <= len(ids):
                return ids[idx - 1]
            # Fall back to prefix/suffix match for all-numeric ULID fragments (L1)
        return resolve_unique_prefix(cleaned, ids, label="Worker task_id")

    def resolve_decision_id(self, raw_ref: str) -> str:
        if self.engine.decision_recommender is None:
            return raw_ref.strip()
        all_cards = self.engine.decision_recommender.decision_store.load_all()
        pending_ids = [c.decision_id for c in all_cards if c.status == "pending"]
        try:
            return resolve_unique_prefix(raw_ref, pending_ids, label="Decision ID")
        except AmbiguousIdError:
            raise
        except ValueError:
            all_ids = [c.decision_id for c in all_cards]
            return resolve_unique_prefix(raw_ref, all_ids, label="Decision ID")

    def resolve_approval_id(self, raw_ref: str) -> str:
        if self.engine.approval_queue is None:
            return raw_ref.strip()
        all_tickets = self.engine.approval_queue.load_all()
        pending_ids = [t.approval_id for t in all_tickets if t.status == "pending"]
        try:
            return resolve_unique_prefix(raw_ref, pending_ids, label="Approval ID")
        except AmbiguousIdError:
            raise
        except ValueError:
            all_ids = [t.approval_id for t in all_tickets]
            return resolve_unique_prefix(raw_ref, all_ids, label="Approval ID")

    def get_active_target(self, channel_id: str) -> str:
        target = self.targets_by_channel.get(channel_id, "main")
        if target.startswith("worker:"):
            tid = target.removeprefix("worker:")
            try:
                get_worktree_info(self.engine.config.workers.worktrees_root, tid)
            except (PraxisError, ValueError):
                self.targets_by_channel[channel_id] = "main"
                self._persist_state()
                return "main"
        return target

    def list_targets(self, channel_id: str) -> list[TargetDescriptor]:
        active = self.get_active_target(channel_id)
        running_ids = self.running_worker_task_ids()
        targets: list[TargetDescriptor] = [
            TargetDescriptor(
                target_id="main",
                label="main (Praxis continuous stream)",
                kind="main",
                active=(active == "main"),
                detail="Primary memory & orchestrator stream",
            )
        ]
        runner = self.engine.worker_runner
        paused: set[str] = (
            {cp.task_id for cp in runner.checkpoint_store.load_all()}
            if (runner is not None and runner.checkpoint_store is not None)
            else set()
        )
        worktrees = list_worktrees(
            self.engine.config.workers.worktrees_root,
            paused_task_ids=paused,
        )
        for idx, wt in enumerate(worktrees, start=1):
            tid = f"worker:{wt.task_id}"
            is_running = wt.task_id in running_ids
            flags: list[str] = []
            if is_running:
                flags.append("running")
            if wt.is_paused:
                flags.append("paused")
            if wt.is_dirty:
                flags.append("dirty")
            if wt.ahead_commits > 0:
                flags.append(f"+{wt.ahead_commits}c")
            status_str = ",".join(flags) or "clean"
            targets.append(
                TargetDescriptor(
                    target_id=tid,
                    label=f"[{idx}] {tid} ({wt.branch_name})",
                    kind="worker",
                    active=(active == tid),
                    running=is_running,
                    detail=f"repo={wt.repo_root.name} files={len(wt.changed_files)} [{status_str}]",
                )
            )
        return targets

    def switch_target(self, channel_id: str, target: str) -> str:
        raw = target.strip()
        if not raw or raw.lower() in ("main", "root", "praxis", "0"):
            self.targets_by_channel[channel_id] = "main"
            self._persist_state()
            return "main"
        tid = self.resolve_worktree_id(raw)
        get_worktree_info(self.engine.config.workers.worktrees_root, tid)
        canonical = f"worker:{tid}"
        self.targets_by_channel[channel_id] = canonical
        self._persist_state()
        return canonical

    def handoff_target(
        self,
        *,
        from_meta: ChannelMeta,
        to_channel_id: str,
        target: str | None = None,
        release: bool = False,
        now: datetime | None = None,
    ) -> tuple[str, bool, int]:
        """Transfer a worker/main session focus and live bg notifications to another channel.

        Returns `(canonical_target, transferred_running_task, moved_queued_events)`.
        """
        if not from_meta.owner_verified:
            raise ValueError("Only owner-verified channels can initiate a handoff.")
        dest = to_channel_id.strip()
        if not dest or not re.match(r"^[a-zA-Z0-9._:-]{1,64}$", dest):
            raise ValueError(
                f"Invalid destination channel_id {to_channel_id!r} "
                "(expected 1..64 chars of [a-zA-Z0-9._:-])."
            )
        if dest == from_meta.channel_id:
            raise ValueError("Destination channel must differ from the current channel.")

        ts = now or self.now()
        if target is not None and target.strip():
            canonical = self.switch_target(dest, target)
        else:
            current = self.get_active_target(from_meta.channel_id)
            canonical = self.switch_target(dest, current)

        if release and from_meta.channel_id != dest:
            self.targets_by_channel[from_meta.channel_id] = "main"
            self._persist_state()

        transferred_running = False
        moved_queued = 0
        summary_items: list[str] = [
            f"From: {from_meta.channel_id} -> {dest}",
            f"Target: {canonical}",
        ]
        # Fail-closed remote sanitization for events queued into another channel
        dest_safe_meta = ChannelMeta(
            channel_id=dest,
            security_tier="remote_relayed",
            owner_verified=True,
        )

        if canonical.startswith("worker:"):
            tid = canonical.removeprefix("worker:")
            info = get_worktree_info(self.engine.config.workers.worktrees_root, tid)
            summary_items.append(
                f"Worktree: {info.branch_name} (repo={info.repo_root.name}, "
                f"changed_files={len(info.changed_files)})"
            )
            bg_entry = self._bg_tasks.get(tid)
            if bg_entry is not None:
                _old_cid, bg_task = bg_entry
                if not bg_task.done():
                    self._bg_tasks[tid] = (dest, bg_task)
                    transferred_running = True
                    summary_items.append(
                        "Live background task: RUNNING (completion notice transferred to you)."
                    )
            else:
                summary_items.append("Live background task: idle (ready for your next followup).")

            # Move any already-queued completion notices for this task to dest channel
            src_queue = self._completed_events.get(from_meta.channel_id, [])
            if src_queue:
                remaining: list[ChannelOutboundEvent] = []
                dest_bucket = self._completed_events.setdefault(dest, [])
                for ev_item in src_queue:
                    if isinstance(ev_item, WorkerStatusEvent) and ev_item.task_id == tid:
                        dest_bucket.append(self.sanitize_outbound(ev_item, dest_safe_meta))
                        moved_queued += 1
                    else:
                        remaining.append(ev_item)
                self._completed_events[from_meta.channel_id] = remaining

            # Attach brief recent transcript excerpt if available
            transcript_path = self.engine.log_store.transcripts_dir / f"{tid}.md"
            if transcript_path.is_file():
                try:
                    raw_t = transcript_path.read_text(encoding="utf-8", errors="replace").strip()
                    if raw_t:
                        excerpt = raw_t[-360:].replace("\r\n", "\n")
                        summary_items.append(f"Recent transcript tail:\n{excerpt}")
                except OSError:
                    pass
        else:
            summary_items.append(
                f"Main continuous session (turns_in_epoch={self.engine.user_turns_in_epoch})."
            )
            for msg in reversed(self.engine.messages):
                raw_content = str(msg.get("content") or "").strip()
                if msg.get("role") in ("user", "assistant") and raw_content:
                    snippet = raw_content[:240]
                    summary_items.append(f"Last {msg['role']} message: {snippet}")
                    break

        handoff_card = self.sanitize_outbound(
            DigestNoticeEvent(
                title=f"Session Handoff ({canonical})",
                items=summary_items,
            ),
            dest_safe_meta,
        )
        self._completed_events.setdefault(dest, []).append(handoff_card)

        self.engine.log_store.append(
            LogEvent(
                id=new_ulid(ts),
                ts=ts,
                kind="system_audit",
                trust="derived",
                payload=SystemAuditPayload(
                    action="channel_handoff",
                    detail=(
                        f"{from_meta.channel_id} -> {dest} target={canonical} "
                        f"running_transferred={transferred_running} moved_events={moved_queued} "
                        f"release={release}"
                    ),
                    related_ids=(
                        [canonical.removeprefix("worker:")]
                        if canonical.startswith("worker:")
                        else []
                    ),
                ),
            ),
            force=True,
        )
        return canonical, transferred_running, moved_queued

    # ------------------------------------------------------------------
    # Proactive Startup Refresh & Background Worker Notifications
    # ------------------------------------------------------------------

    async def startup_refresh(
        self,
        *,
        meta: ChannelMeta,
        include_remote_sources: bool = False,
    ) -> list[ChannelOutboundEvent]:
        """Cold-start pass: consume inbox/local sources + 0-LLM-fast-exit recommend."""
        if not meta.owner_verified:
            return []
        now = self.now()
        raw_events: list[ChannelOutboundEvent] = []

        if self.engine.source_pipeline is not None:
            try:
                report = (
                    await self.engine.source_pipeline.sync_all(now=now)
                    if include_remote_sources
                    else await self.engine.source_pipeline.sync_fast_local(now=now)
                )
                if report.inbox_processed > 0 or report.total_evaluated > 0:
                    raw_events.append(
                        DigestNoticeEvent(
                            title="Startup Signal Refresh",
                            items=[
                                f"inbox={report.inbox_processed} (failed={report.inbox_failed}) | "
                                f"evaluate={report.total_evaluated} "
                                f"log_only={report.total_logged_only}"
                            ],
                        )
                    )
            except Exception as exc:
                raw_events.append(
                    DigestNoticeEvent(
                        title="Startup Sync Warning",
                        items=[f"Source refresh skipped: {exc}"],
                    )
                )

        if self.engine.decision_recommender is not None:
            try:
                rec = await self.engine.decision_recommender.recommend(now=now)
                for card in rec.cards_created:
                    raw_events.append(DecisionCardEvent(card=card))
            except Exception as exc:
                raw_events.append(
                    DigestNoticeEvent(
                        title="Startup Recommendation Warning",
                        items=[f"Proactive recommendation skipped: {exc}"],
                    )
                )

        return [self.sanitize_outbound(ev, meta) for ev in raw_events]

    def emit_background_worker_event(
        self,
        event: WorkerStatusEvent,
        *,
        meta: ChannelMeta,
    ) -> WorkerStatusEvent:
        """Tag a background Worker event with `[task_id]` without EVER altering active_target."""
        tag = f"[{event.task_id}]"
        label = event.label if tag in event.label else f"{tag} {event.label}"
        summary = event.summary if tag in event.summary else f"{tag} {event.summary}"
        tagged = event.model_copy(update={"label": label[:120], "summary": summary})
        sanitized = self.sanitize_outbound(tagged, meta)
        assert isinstance(sanitized, WorkerStatusEvent)
        return sanitized

    def drain_background_events(self, channel_id: str) -> list[ChannelOutboundEvent]:
        """Atomically drain completed background worker notifications for `channel_id`."""
        events = self._completed_events.pop(channel_id, [])
        done_keys = [tid for tid, (_cid, t) in self._bg_tasks.items() if t.done()]
        for tid in done_keys:
            self._bg_tasks.pop(tid, None)
        return events

    def submit_background_relay(
        self,
        envelope: ChannelInboundEnvelope,
    ) -> list[ChannelOutboundEvent]:
        """Launch a non-blocking Worker relay on the live asyncio loop without blocking focus."""
        meta = envelope.meta
        ev = envelope.event
        if not meta.owner_verified:
            return [
                self.sanitize_outbound(item, meta)
                for item in self._handle_unverified(meta, ev, now=self.now())
            ]

        if isinstance(ev, UserMessageEvent):
            active = self.get_active_target(meta.channel_id)
            if not active.startswith("worker:"):
                raise ValueError("submit_background_relay requires focus on a worker target.")
            relay = WorkerRelayInputEvent(
                task_id=active.removeprefix("worker:"),
                action="followup",
                text=ev.text,
                attachments=list(ev.attachments),
            )
        elif isinstance(ev, WorkerRelayInputEvent):
            relay = ev
        else:
            raise ValueError(
                "submit_background_relay expects UserMessageEvent or WorkerRelayInputEvent."
            )

        if meta.security_tier == "remote_relayed" and any(
            a.kind != "url" for a in relay.attachments
        ):
            return [
                self.sanitize_outbound(
                    WorkerStatusEvent(
                        task_id=relay.task_id,
                        label=f"[{relay.task_id}] Attachment Rejected",
                        phase="failed",
                        summary="Remote frames cannot stage arbitrary host-local blob paths.",
                    ),
                    meta,
                )
            ]

        try:
            resolved_tid = self.resolve_worktree_id(relay.task_id)
            info = get_worktree_info(self.engine.config.workers.worktrees_root, resolved_tid)
        except (PraxisError, ValueError) as exc:
            if self.targets_by_channel.get(meta.channel_id) == f"worker:{relay.task_id}":
                self.targets_by_channel[meta.channel_id] = "main"
                self._persist_state()
            return [
                self.sanitize_outbound(
                    WorkerStatusEvent(
                        task_id=relay.task_id,
                        label=f"[{relay.task_id}] Worktree Missing",
                        phase="failed",
                        summary=f"{exc} Focus automatically reset to main.",
                    ),
                    meta,
                )
            ]

        relay = relay.model_copy(update={"task_id": resolved_tid})
        existing = self._bg_tasks.get(resolved_tid)
        if existing is not None and not existing[1].done():
            return [
                self.sanitize_outbound(
                    WorkerStatusEvent(
                        task_id=resolved_tid,
                        label=f"[{resolved_tid}] Already Running",
                        phase="progress",
                        summary=(
                            f"[{resolved_tid}] Worker is already running in background; "
                            "wait for completion or run `/cancel`."
                        ),
                    ),
                    meta,
                )
            ]

        # Stage attachments synchronously BEFORE spawning background task so errors fail fast!
        try:
            follow_spec, relay_tainted = self._prepare_relay_spec_and_stage(
                relay,
                worktree_path=info.worktree_path,
                extra_tainted=False,
                taint_main_engine=False,
            )
        except (PraxisError, ValueError, OSError) as exc:
            return [
                self.sanitize_outbound(
                    WorkerStatusEvent(
                        task_id=resolved_tid,
                        label=f"[{resolved_tid}] Attachment Staging Failed",
                        phase="failed",
                        summary=f"[{resolved_tid}] Failed to stage attachment: {exc}",
                    ),
                    meta,
                )
            ]

        async def _bg_coro() -> list[ChannelOutboundEvent]:
            return await self._execute_prepared_worker_relay(
                meta=meta,
                relay=relay,
                worktree_path=info.worktree_path,
                repo_root=info.repo_root,
                branch_name=info.branch_name,
                follow_spec=follow_spec,
                relay_tainted=relay_tainted,
                on_jit_escalate=None,
                from_background=True,
            )

        task = asyncio.create_task(_bg_coro())
        self._bg_tasks[resolved_tid] = (meta.channel_id, task)

        def _on_done(done_task: asyncio.Task[list[ChannelOutboundEvent]]) -> None:
            entry = self._bg_tasks.pop(resolved_tid, None)
            if resolved_tid in self._explicitly_cancelled:
                self._explicitly_cancelled.discard(resolved_tid)
                return
            owner_cid = entry[0] if entry is not None else meta.channel_id
            owner_meta = (
                meta
                if owner_cid == meta.channel_id
                else ChannelMeta(
                    channel_id=owner_cid,
                    security_tier="remote_relayed",
                    owner_verified=True,
                )
            )
            bucket = self._completed_events.setdefault(owner_cid, [])
            if done_task.cancelled():
                bucket.append(
                    self.emit_background_worker_event(
                        WorkerStatusEvent(
                            task_id=resolved_tid,
                            label=f"{info.branch_name} cancelled",
                            phase="cancelled",
                            summary="Background worker task was cancelled.",
                        ),
                        meta=owner_meta,
                    )
                )
                return
            exc = done_task.exception()
            if exc is not None:
                bucket.append(
                    self.emit_background_worker_event(
                        WorkerStatusEvent(
                            task_id=resolved_tid,
                            label=f"{info.branch_name} failed",
                            phase="failed",
                            summary=f"Background worker crashed ({type(exc).__name__}): {exc}",
                        ),
                        meta=owner_meta,
                    )
                )
                return
            for item in done_task.result():
                if isinstance(item, WorkerStatusEvent):
                    bucket.append(self.emit_background_worker_event(item, meta=owner_meta))
                else:
                    bucket.append(self.sanitize_outbound(item, owner_meta))

        task.add_done_callback(_on_done)

        return [
            self.sanitize_outbound(
                WorkerStatusEvent(
                    task_id=resolved_tid,
                    label=f"[{resolved_tid}] {info.branch_name}",
                    phase="started",
                    summary=(
                        f"[{resolved_tid}] Started in background. "
                        "You can `/focus` another worker or `main` freely; completion notice "
                        "will appear without hijacking your active focus."
                    ),
                    attachments=list(relay.attachments),
                ),
                meta,
            )
        ]

    async def shutdown_background_tasks(
        self,
        *,
        timeout_sec: float = 10.0,
    ) -> list[ChannelOutboundEvent]:
        """Await or cancel any running background worker tasks cleanly on exit."""
        pending = [t for (_cid, t) in self._bg_tasks.values() if not t.done()]
        if pending:
            done, not_done = await asyncio.wait(pending, timeout=timeout_sec)
            for t in not_done:
                t.cancel()
            if not_done:
                await asyncio.gather(*not_done, return_exceptions=True)
            _ = done
        drained: list[ChannelOutboundEvent] = []
        for cid in list(self._completed_events.keys()):
            drained.extend(self.drain_background_events(cid))
        return drained

    # ------------------------------------------------------------------
    # Outbound rendering & sanitization
    # ------------------------------------------------------------------

    def render_pending_approvals(self, *, meta: ChannelMeta) -> list[ApprovalCardEvent]:
        """Return sanitized ApprovalCardEvents (summary_only forced on remote_relayed)."""
        if self.engine.approval_queue is None:
            return []
        tickets = self.engine.approval_queue.list_pending(now=self.now())
        out: list[ApprovalCardEvent] = []
        for t in tickets:
            ev = ApprovalCardEvent.from_ticket(t, summary_only=False)
            sanitized = self.sanitize_outbound(ev, meta)
            assert isinstance(sanitized, ApprovalCardEvent)
            out.append(sanitized)
        return out

    def render_pending_decisions(self, *, meta: ChannelMeta) -> list[DecisionCardEvent]:
        """Return sanitized DecisionCardEvents for a channel."""
        if self.engine.decision_recommender is None:
            return []
        cards = self.engine.decision_recommender.decision_store.list_pending(now=self.now())
        out: list[DecisionCardEvent] = []
        for c in cards:
            sanitized = self.sanitize_outbound(DecisionCardEvent(card=c), meta)
            assert isinstance(sanitized, DecisionCardEvent)
            out.append(sanitized)
        return out

    def sanitize_outbound(
        self,
        event: ChannelOutboundEvent,
        meta: ChannelMeta,
    ) -> ChannelOutboundEvent:
        """Apply secret redaction, path stripping & diff stripping for remote_relayed channels."""
        if meta.security_tier != "remote_relayed":
            return event

        redact = self.engine.log_store.redact_text

        if isinstance(event, AssistantReplyEvent):
            return event.model_copy(
                update={
                    "text": redact(event.text),
                    "status_hint": redact(event.status_hint) if event.status_hint else None,
                    "attachments": _sanitize_remote_attachments(
                        event.attachments, redact_fn=redact
                    ),
                }
            )

        if isinstance(event, DecisionCardEvent):
            c = event.card
            safe_opts = [
                o.model_copy(
                    update={
                        "label": redact(o.label)[:120],
                        "consequence": redact(o.consequence)[:240],
                        "action_args": _redact_json_value(o.action_args, redact_fn=redact),
                    }
                )
                for o in c.options
            ]
            safe_card = c.model_copy(
                update={
                    "title": redact(c.title)[:120],
                    "why_now": redact(c.why_now)[:500],
                    "cost_of_inaction": redact(c.cost_of_inaction)[:300],
                    "dedup_key": redact(c.dedup_key)[:120],
                    "source_keys": [redact(sk) for sk in c.source_keys],
                    "decision_note": redact(c.decision_note) if c.decision_note else None,
                    "options": safe_opts,
                }
            )
            return DecisionCardEvent(card=safe_card)

        if isinstance(event, ApprovalCardEvent):
            redacted_reason = redact(event.reason)
            remote_summary = (
                f"[Remote Summary Only] id={event.approval_id} | "
                f"action={event.action_type} | status={event.status} | "
                f"tainted={event.tainted} | reason={redacted_reason[:200]} "
                "(private diff/payload withheld on remote_relayed channel)"
            )
            return ApprovalCardEvent(
                approval_id=event.approval_id,
                action_type=event.action_type,
                status=event.status,
                tainted=event.tainted,
                reason=redacted_reason,
                preview_summary=remote_summary,
                ticket=None,
                summary_only=True,
            )

        if isinstance(event, WorkerStatusEvent):
            return event.model_copy(
                update={
                    "label": redact(event.label)[:120],
                    "summary": _summarize_remote_worker_text(event.summary, redact_fn=redact),
                    "attachments": _sanitize_remote_attachments(
                        event.attachments, redact_fn=redact
                    ),
                }
            )

        return event.model_copy(
            update={
                "title": redact(event.title)[:200],
                "items": [redact(item) for item in event.items],
            }
        )

    # ------------------------------------------------------------------
    # Main inbound envelope dispatcher
    # ------------------------------------------------------------------

    async def handle_envelope(
        self,
        envelope: ChannelInboundEnvelope,
        *,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
    ) -> list[ChannelOutboundEvent]:
        """Process one typed ChannelInboundEnvelope and return sanitized outbound events."""
        meta = envelope.meta
        ev = envelope.event
        now = self.now()

        if not meta.owner_verified:
            raw_events = self._handle_unverified(meta, ev, now=now)
            return [self.sanitize_outbound(item, meta) for item in raw_events]

        effective_jit = None if meta.security_tier != "local_trusted" else on_jit_escalate

        if isinstance(ev, ControlActionEvent):
            raw_events = await self._handle_control_action(
                meta,
                ev,
                now=now,
                on_jit_escalate=effective_jit,
            )
        elif isinstance(ev, DecisionResponseEvent):
            raw_events = await self._handle_decision_response(meta, ev, now=now)
        elif isinstance(ev, WorkerRelayInputEvent):
            raw_events = await self._handle_worker_relay(
                meta,
                ev,
                now=now,
                on_jit_escalate=effective_jit,
            )
        else:
            raw_events = await self._handle_user_message(
                meta,
                ev,
                now=now,
                on_text_delta=on_text_delta,
                on_reasoning_delta=on_reasoning_delta,
                on_tool_call=on_tool_call,
                on_jit_escalate=effective_jit,
            )

        return [self.sanitize_outbound(item, meta) for item in raw_events]

    def _handle_unverified(
        self,
        meta: ChannelMeta,
        ev: UserMessageEvent | DecisionResponseEvent | WorkerRelayInputEvent | ControlActionEvent,
        *,
        now: datetime,
    ) -> list[ChannelOutboundEvent]:
        if (
            isinstance(ev, UserMessageEvent)
            and meta.downgrade_unverified_to_signal
            and self.engine.source_pipeline is not None
        ):
            src_id = _safe_channel_source_id(meta.channel_id)
            sender = meta.sender_id or "unknown"
            title = f"Unverified message from {sender} ({meta.channel_id})"[:200]
            safe_url_atts = [a for a in ev.attachments if a.kind == "url"]
            summary = (ev.text.strip() or f"[{len(safe_url_atts)} url attachment(s)]")[:8_000]
            ext_id = derive_signal_external_id(src_id, now, f"{sender}:{title}", summary)
            sig = Signal(
                source_id=src_id,
                external_id=ext_id,
                ts=now,
                trust="external_untrusted",
                category="message",
                title=title,
                summary=summary,
                tags=["unverified_channel", meta.channel_id],
                attachments=safe_url_atts,
                raw_metadata={"sender_id": sender, "channel_id": meta.channel_id},
            )
            try:
                ing = self.engine.source_pipeline.ingest_signal(sig, now=now, from_push=True)
            except (PraxisError, ValueError) as exc:
                return [
                    DigestNoticeEvent(
                        title="Unverified Message Rejected",
                        items=[
                            f"Sender {sender!r} is not owner_verified; downgrade failed: {exc}"
                        ],
                    )
                ]
            return [
                DigestNoticeEvent(
                    title="Unverified Channel Message Downgraded",
                    items=[
                        f"Sender {sender!r} is not owner_verified; control plane bypassed.",
                        f"Ingested as external_untrusted Signal (source={src_id}, "
                        f"action={ing.action}, event_id={ing.event_id or '-'}).",
                    ],
                )
            ]

        return [
            DigestNoticeEvent(
                title="Access Denied (Unverified Sender)",
                items=[
                    f"Channel {meta.channel_id!r} (sender={meta.sender_id or 'unknown'}) "
                    "is not owner_verified; control/decision/worker actions are blocked.",
                ],
            )
        ]

    async def _execute_pending_action(
        self,
        meta: ChannelMeta,
        pending: PendingAction,
        *,
        now: datetime,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
    ) -> list[ChannelOutboundEvent]:
        """Deterministically execute a confirmed PendingAction and commit its DecisionCard."""
        if pending.kind == "dispatch_worker":
            runner = self.engine.worker_runner
            if runner is None or pending.plan is None:
                return [
                    DigestNoticeEvent(
                        title="Dispatch Unavailable",
                        items=["WorkerRunner or DispatchPlan is missing."],
                    )
                ]
            # H1/C2: Remote safety gate for elevated OR tainted worktree_native dispatches
            if meta.security_tier != "local_trusted" and not meta.remote_allow_host_cmd:
                if pending.plan.elevation_required_skills:
                    return [
                        DigestNoticeEvent(
                            title="Blocked: Remote Elevated Dispatch Requires Local Confirmation",
                            items=[
                                f"Plan requests elevated skills: "
                                f"{', '.join(pending.plan.elevation_required_skills)}.",
                                "请在本地终端确认涉及外部技能提权的派发计划。",
                            ],
                        )
                    ]
                if pending.tainted and pending.plan.sandbox_profile == "worktree_native":
                    return [
                        DigestNoticeEvent(
                            title="Blocked: Remote Tainted Write Dispatch Requires Local Review",
                            items=[
                                "Tainted worktree_native dispatches cannot be confirmed remotely.",
                                "请回到本地终端核验 [TAINTED] 派发目标与 Spec 后再确认。",
                            ],
                        )
                    ]
            if pending.tainted:
                self.engine.taint.mark_tainted(
                    f"confirm_dispatch:{pending.decision_id or pending.action_id}"
                )
            inv = dispatch_plan_to_invocation(
                pending.plan,
                task_id=new_ulid(now),
                config=self.engine.config,
            )
            try:
                ret = await runner.run(
                    inv,
                    on_jit_escalate=on_jit_escalate,
                    caller_tainted=self.engine.taint.tainted or pending.tainted,
                )
            except (PraxisError, ValueError, OSError) as exc:
                return [
                    WorkerStatusEvent(
                        task_id=inv.task_id,
                        label=f"[{inv.task_id}] Dispatch Failed",
                        phase="failed",
                        summary=f"Dispatch failed: {exc}",
                    )
                ]
            if ret.trust == "external_untrusted":
                self.engine.taint.mark_tainted(f"dispatch:{ret.task_id}")
            if (
                ret.status not in ("failed", "aborted_loop")
                and pending.decision_id is not None
                and pending.choice is not None
                and self.engine.decision_executor is not None
            ):
                self.engine.decision_executor.commit_accepted(
                    pending.decision_id,
                    pending.choice,
                    now=now,
                    note=pending.note,
                    detail=f"Dispatched worker task={ret.task_id} ({ret.status})",
                )
            phase_map: dict[str, WorkerEventPhase] = {
                "succeeded": "completed",
                "detached_completed": "completed",
                "paused": "paused",
                "failed": "failed",
                "aborted_loop": "failed",
            }
            return [
                WorkerStatusEvent(
                    task_id=ret.task_id,
                    label=f"[{ret.task_id}] {pending.plan.backend}",
                    phase=phase_map.get(ret.status, "completed"),
                    summary=ret.summary,
                    approval_id=ret.approval_id,
                )
            ]

        if pending.kind == "merge_worktree":
            if not pending.task_id:
                return [
                    DigestNoticeEvent(
                        title="Merge Failed",
                        items=["Pending merge action is missing task_id."],
                    )
                ]
            # H1/C2: Remote channels must NEVER blindly merge into primary Git repo without opt-in
            if meta.security_tier != "local_trusted" and not meta.remote_allow_host_cmd:
                return [
                    DigestNoticeEvent(
                        title="Blocked: Remote Worktree Merge Requires Local Diff Review",
                        items=[
                            f"Worktree {pending.task_id} cannot be merged from "
                            f"{meta.security_tier}.",
                            "请在本地终端执行 `/diff` 核验改动后再确认合入。",
                        ],
                    )
                ]
            # H2: Never merge while a background worker is mutating the same worktree!
            if pending.task_id in self.running_worker_task_ids():
                return [
                    DigestNoticeEvent(
                        title="Merge Blocked (Worker Running)",
                        items=[
                            f"Worker {pending.task_id} is still running in background; "
                            "wait for completion or `/cancel` before merging."
                        ],
                    )
                ]
            try:
                merged = merge_worktree(
                    self.engine.config.workers.worktrees_root,
                    pending.task_id,
                    log_store=self.engine.log_store,
                    index_db=self.engine.index_db,
                    now=now,
                    dry_run=False,
                )
            except (PraxisError, ValueError, OSError) as exc:
                return [DigestNoticeEvent(title="Merge Failed", items=[str(exc)])]

            if merged.has_conflicts:
                return [
                    DigestNoticeEvent(
                        title="Merge Conflict Detected",
                        items=[
                            merged.detail,
                            "DecisionCard remains pending; run `/followup` to resolve conflicts.",
                        ],
                    )
                ]

            if pending.tainted:
                self.engine.taint.mark_tainted(f"confirm_merge:{pending.task_id}")

            target_key = f"worker:{pending.task_id}"
            changed_target = False
            for cid, active in list(self.targets_by_channel.items()):
                if active == target_key:
                    self.targets_by_channel[cid] = "main"
                    changed_target = True
            if changed_target:
                self._persist_state()

            if (
                pending.decision_id is not None
                and pending.choice is not None
                and self.engine.decision_executor is not None
            ):
                self.engine.decision_executor.commit_accepted(
                    pending.decision_id,
                    pending.choice,
                    now=now,
                    note=pending.note,
                    detail=f"Merged {pending.task_id}: {merged.detail}",
                )
            return [DigestNoticeEvent(title="Worktree Merged", items=[merged.detail])]

        # followup_worker
        if not pending.task_id:
            return [
                DigestNoticeEvent(
                    title="Followup Failed",
                    items=["Pending followup action is missing task_id."],
                )
            ]
        if (
            meta.security_tier != "local_trusted"
            and not meta.remote_allow_host_cmd
            and pending.tainted
        ):
            return [
                DigestNoticeEvent(
                    title="Blocked: Remote Tainted Followup Requires Local Review",
                    items=[
                        f"Tainted followup on {pending.task_id} requires local terminal review."
                    ],
                )
            ]
        if pending.tainted:
            self.engine.taint.mark_tainted(f"confirm_followup:{pending.task_id}")
        relay = WorkerRelayInputEvent(
            task_id=pending.task_id,
            action="followup",
            text=pending.spec or "Continue task.",
        )
        events = await self._handle_worker_relay(
            meta,
            relay,
            now=now,
            on_jit_escalate=on_jit_escalate,
            extra_tainted=pending.tainted,
        )
        failed = any(isinstance(e, WorkerStatusEvent) and e.phase == "failed" for e in events)
        if (
            not failed
            and pending.decision_id is not None
            and pending.choice is not None
            and self.engine.decision_executor is not None
        ):
            self.engine.decision_executor.commit_accepted(
                pending.decision_id,
                pending.choice,
                now=now,
                note=pending.note,
                detail=f"Executed followup on {pending.task_id}",
            )
        return events

    async def _handle_control_action(
        self,
        meta: ChannelMeta,
        ev: ControlActionEvent,
        *,
        now: datetime,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
    ) -> list[ChannelOutboundEvent]:
        if ev.action == "status":
            state = self.engine.state_store.load_state(now=now)
            backlog = self.engine.log_store.count_after(state.last_log_cursor)
            active = self.get_active_target(meta.channel_id)
            focus_on = (
                self.engine.decision_recommender.boundary_store.is_focus_active(now=now)
                if self.engine.decision_recommender is not None
                else False
            )
            pending_app = (
                len(self.engine.approval_queue.list_pending(now=now))
                if self.engine.approval_queue is not None
                else 0
            )
            pending_dec = (
                len(self.engine.decision_recommender.decision_store.list_pending(now=now))
                if self.engine.decision_recommender is not None
                else 0
            )
            running_cnt = len(self.running_worker_task_ids())
            model_line = (
                f"Active Model: {self.engine.model_router.active_summary()}"
                if self.engine.model_router is not None
                else f"Active Model: {self.engine.config.llm.default.model}"
            )
            return [
                DigestNoticeEvent(
                    title="Praxis Status",
                    items=[
                        f"Active Target ({meta.channel_id}): {active} | "
                        f"BgWorkersRunning={running_cnt}",
                        model_line,
                        f"Threads={len(state.active_threads)} | Loops={len(state.pending_loops)} | "
                        f"Constraints={len(state.transient_constraints)} | "
                        f"Questions={len(state.open_questions)} | Backlog={backlog}",
                        f"Pending Approvals={pending_app} | Pending Decisions={pending_dec} | "
                        f"FocusMode={'ON' if focus_on else 'OFF'} | "
                        f"Tainted={'YES' if self.engine.taint.tainted else 'no'}",
                    ],
                )
            ]

        if ev.action == "list_models":
            mrouter = self.engine.model_router
            if mrouter is None:
                return [
                    DigestNoticeEvent(
                        title="Models",
                        items=["ModelRouter is not attached to this session."],
                    )
                ]
            mrouter.reload()
            statuses = mrouter.list_statuses()
            if not statuses:
                return [
                    DigestNoticeEvent(
                        title="Models",
                        items=[
                            "No model profiles configured in ~/.praxis/models.toml. "
                            "Run `praxis model discover --register` or `praxis model add ...`."
                        ],
                    )
                ]
            items_m: list[str] = []
            for st in statuses:
                mark = "* " if st.is_active else "  "
                roles_str = f" routes=[{','.join(st.bound_roles)}]" if st.bound_roles else ""
                auth_s = (
                    "no-key"
                    if st.auth_status == "no_key_needed"
                    else ("ready" if st.auth_status == "ready" else f"MISSING {st.api_key_env}")
                )
                items_m.append(
                    f"{mark}{st.name}: {st.model} "
                    f"[{st.provider}/{st.locality} | json={st.json_mode} | {auth_s}]{roles_str}"
                )
            return [DigestNoticeEvent(title="Configured Models", items=items_m)]

        if ev.action == "switch_model":
            if meta.security_tier != "local_trusted":
                return [
                    DigestNoticeEvent(
                        title="Model Switch Denied",
                        items=[
                            f"Security policy blocks model/route switching from "
                            f"{meta.security_tier} channels to prevent unauthorized cloud "
                            "exfiltration or models.toml modification. Switch models from a "
                            "local_trusted CLI session."
                        ],
                    )
                ]
            mrouter = self.engine.model_router
            if mrouter is None:
                return [
                    DigestNoticeEvent(
                        title="Model Switch Unavailable",
                        items=["ModelRouter is not attached."],
                    )
                ]
            mrouter.reload()
            role_raw = str(ev.args.get("role") or "").strip().lower()
            profile_arg = str(ev.args.get("profile") or "").strip()
            persist_flag = _parse_bool_arg(ev.args.get("persist"), default=True)
            try:
                if role_raw:
                    if role_raw not in ALL_MODEL_ROLES:
                        raise ValueError(
                            f"Unknown model role {role_raw!r}. "
                            f"Valid: {', '.join(ALL_MODEL_ROLES)}"
                        )
                    if not profile_arg:
                        raise ValueError(
                            f"Specify a profile name or 'default' to clear role {role_raw!r} "
                            f"(e.g. `/model {role_raw}=default`)."
                        )
                    mrouter.set_route(role_raw, profile_arg, persist=persist_flag)
                    target_desc = (
                        "active default"
                        if profile_arg.lower() in ("default", "active", "none")
                        else profile_arg
                    )
                    self.engine.log_store.append(
                        LogEvent(
                            id=new_ulid(now),
                            ts=now,
                            kind="system_audit",
                            trust="derived",
                            payload=SystemAuditPayload(
                                action="model_route_updated",
                                detail=(
                                    f"channel={meta.channel_id} "
                                    f"role={role_raw} -> {target_desc}"
                                ),
                                related_ids=[],
                            ),
                        ),
                        force=True,
                    )
                    return [
                        DigestNoticeEvent(
                            title="Model Route Updated",
                            items=[f"Role {role_raw!r} -> {target_desc}"],
                        )
                    ]
                if not profile_arg:
                    raise ValueError("Provide a model profile name.")
                switched_name, switched_prof = mrouter.switch_active(
                    profile_arg, persist=persist_flag
                )
                self.engine.log_store.append(
                    LogEvent(
                        id=new_ulid(now),
                        ts=now,
                        kind="system_audit",
                        trust="derived",
                        payload=SystemAuditPayload(
                            action="model_active_switched",
                            detail=(
                                f"channel={meta.channel_id} active={switched_name} "
                                f"({switched_prof.provider}/{switched_prof.effective_locality()})"
                            ),
                            related_ids=[],
                        ),
                    ),
                    force=True,
                )
                notice_items = [
                    f"Active model -> {switched_name} "
                    f"({switched_prof.provider}/{switched_prof.effective_locality()}: "
                    f"{switched_prof.model})"
                ]
                pinned_chat = mrouter.registry.routes.get("chat")
                if pinned_chat and pinned_chat != switched_name:
                    chat_prof = mrouter.registry.profiles[pinned_chat]
                    notice_items.append(
                        f"Warning: role 'chat' is explicitly pinned to {pinned_chat!r} "
                        f"({chat_prof.provider}/{chat_prof.effective_locality()}) and still "
                        f"overrides active for chat turns; run `/model chat=default` to follow "
                        f"{switched_name!r}."
                    )
                return [
                    DigestNoticeEvent(
                        title="Active Model Switched",
                        items=notice_items,
                    )
                ]
            except (PraxisError, ValueError) as exc:
                return [DigestNoticeEvent(title="Model Switch Failed", items=[str(exc)])]

        if ev.action == "list_targets":
            targets = self.list_targets(meta.channel_id)
            items = [
                f"{'* ' if t.active else '  '}{t.label}" + (f" ({t.detail})" if t.detail else "")
                for t in targets
            ]
            return [DigestNoticeEvent(title=f"Targets ({meta.channel_id})", items=items)]

        if ev.action == "switch_target":
            target_arg = str(ev.args.get("target") or "main")
            try:
                switched = self.switch_target(meta.channel_id, target_arg)
            except (PraxisError, ValueError) as exc:
                return [DigestNoticeEvent(title="Switch Target Failed", items=[str(exc)])]
            return [
                DigestNoticeEvent(
                    title="Active Target Switched",
                    items=[f"Channel {meta.channel_id} focus -> {switched}"],
                )
            ]

        if ev.action == "handoff":
            to_channel = str(ev.args.get("to_channel") or "").strip()
            target_raw = str(ev.args.get("target") or "").strip() or None
            release_flag = _parse_bool_arg(ev.args.get("release"), default=False)
            try:
                canonical, transferred_running, moved_queued = self.handoff_target(
                    from_meta=meta,
                    to_channel_id=to_channel,
                    target=target_raw,
                    release=release_flag,
                    now=now,
                )
            except (PraxisError, ValueError) as exc:
                return [DigestNoticeEvent(title="Handoff Failed", items=[str(exc)])]
            details = [
                f"Handed off {canonical} -> channel {to_channel!r}.",
                f"Running task transferred: {'yes' if transferred_running else 'no'} "
                f"| queued notices moved: {moved_queued}",
            ]
            if release_flag:
                details.append(f"Channel {meta.channel_id} focus reset -> main.")
            return [DigestNoticeEvent(title="Session Handed Off", items=details)]

        if ev.action == "list_approvals":
            target_id_raw = str(ev.args.get("approval_id") or "").strip()
            if target_id_raw and self.engine.approval_queue is not None:
                try:
                    resolved = self.resolve_approval_id(target_id_raw)
                    ticket = self.engine.approval_queue.get(resolved)
                except (PraxisError, ValueError) as exc:
                    return [DigestNoticeEvent(title="Approval Lookup Failed", items=[str(exc)])]
                return [ApprovalCardEvent.from_ticket(ticket, summary_only=False)]
            cards = self.render_pending_approvals(meta=meta)
            if not cards:
                return [
                    DigestNoticeEvent(title="Pending Approvals", items=["当前没有待审票据。"])
                ]
            return list(cards)

        if ev.action == "list_decisions":
            cards_dec = self.render_pending_decisions(meta=meta)
            if not cards_dec:
                return [
                    DigestNoticeEvent(
                        title="Pending Decisions",
                        items=["当前没有待拍板的主动决策推荐。"],
                    )
                ]
            return list(cards_dec)

        if ev.action == "recommend":
            if self.engine.decision_recommender is None:
                return [
                    DigestNoticeEvent(
                        title="Recommender Unavailable",
                        items=["DecisionRecommender is not attached."],
                    )
                ]
            rec = await self.engine.decision_recommender.recommend(now=now)
            out_events: list[ChannelOutboundEvent] = [
                DecisionCardEvent(card=c) for c in rec.cards_created
            ]
            if not out_events:
                msg = rec.skipped_reason or "未发现需要你拍板的新增事项（0 新增推荐卡）。"
                out_events.append(DigestNoticeEvent(title="Decision Recommendation", items=[msg]))
            return out_events

        if ev.action == "confirm_action":
            req_aid = str(ev.args.get("action_id") or "").strip()
            peek = self.get_pending_action(meta.channel_id)
            if peek is None:
                return [
                    DigestNoticeEvent(
                        title="No Pending Action",
                        items=["There is no pending action awaiting confirmation on this channel."],
                    )
                ]
            if req_aid and peek.action_id != req_aid:
                return [
                    DigestNoticeEvent(
                        title="Action ID Mismatch",
                        items=[
                            f"Pending action is {peek.action_id}, not {req_aid}."
                        ],
                    )
                ]
            pending = self.pop_pending_action(meta.channel_id)
            if pending is None:
                return [
                    DigestNoticeEvent(
                        title="Pending Action Expired",
                        items=["The pending action expired before confirmation."],
                    )
                ]
            return await self._execute_pending_action(
                meta,
                pending,
                now=now,
                on_jit_escalate=on_jit_escalate,
            )

        if ev.action == "cancel_action":
            pending = self.pop_pending_action(meta.channel_id)
            if pending is None:
                return [
                    DigestNoticeEvent(
                        title="No Pending Action",
                        items=["Nothing to cancel on this channel."],
                    )
                ]
            note = " (DecisionCard remains pending)" if pending.decision_id is not None else ""
            return [
                DigestNoticeEvent(
                    title="Pending Action Cancelled",
                    items=[f"Cancelled {pending.kind}{note}."],
                )
            ]

        if ev.action == "attach_local":
            if meta.security_tier != "local_trusted" or not meta.supports_local_tty:
                return [
                    DigestNoticeEvent(
                        title="Local TTY Attach Denied",
                        items=[
                            "attach_local requires a local_trusted channel with local TTY support."
                        ],
                    )
                ]
            return [
                DigestNoticeEvent(
                    title="Local TTY Attach Ready",
                    items=["Use `/attach <backend> <repo> [spec]` on the local terminal."],
                )
            ]

        if ev.action == "focus_mode":
            if self.engine.decision_recommender is None:
                return [
                    DigestNoticeEvent(
                        title="Focus Mode Unavailable",
                        items=["DecisionBoundaryStore is not attached."],
                    )
                ]
            if "enabled" not in ev.args:
                active_dnd = self.engine.decision_recommender.boundary_store.is_focus_active(
                    now=now
                )
                return [
                    DigestNoticeEvent(
                        title="Focus Mode Status",
                        items=[f"focus_mode={'ON' if active_dnd else 'OFF'}"],
                    )
                ]
            try:
                enabled = _parse_bool_arg(ev.args.get("enabled"), default=True)
                mins = _parse_minutes_arg(ev.args.get("minutes")) if enabled else None
            except ValueError as exc:
                return [DigestNoticeEvent(title="Invalid Focus Mode Args", items=[str(exc)])]
            st = self.engine.decision_recommender.boundary_store.set_focus_mode(
                enabled, now=now, duration_minutes=mins
            )
            until_str = (
                f" until {st.focus_until.isoformat(timespec='minutes')}" if st.focus_until else ""
            )
            return [
                DigestNoticeEvent(
                    title="Focus Mode Updated",
                    items=[f"focus_mode={'ON' if st.focus_mode else 'OFF'}{until_str}"],
                )
            ]

        if ev.action == "sync":
            if self.engine.source_pipeline is None:
                return [
                    DigestNoticeEvent(
                        title="Sync Unavailable",
                        items=["SourcePipeline is not attached."],
                    )
                ]
            sid = str(ev.args.get("source_id") or "").strip() or None
            no_rec = _parse_bool_arg(ev.args.get("no_recommend"), default=False)
            report = await self.engine.source_pipeline.sync_all(now=now, source_id=sid)
            items = [
                f"inbox={report.inbox_processed} (failed={report.inbox_failed}) | "
                f"evaluate={report.total_evaluated} log_only={report.total_logged_only} "
                f"dropped={report.total_dropped} dup={report.total_duplicates}"
            ]
            for s in report.source_summaries:
                if s.error:
                    items.append(f"{s.source_id} ({s.adapter}) error: {s.error}")
            out_sync: list[ChannelOutboundEvent] = [
                DigestNoticeEvent(title="Sources Synced", items=items)
            ]
            if not no_rec and self.engine.decision_recommender is not None:
                try:
                    rec = await self.engine.decision_recommender.recommend(now=now)
                    for c in rec.cards_created:
                        out_sync.append(DecisionCardEvent(card=c))
                except Exception as exc:
                    out_sync.append(
                        DigestNoticeEvent(
                            title="Post-Sync Recommendation Warning",
                            items=[f"Skipped proactive recommendation: {exc}"],
                        )
                    )
            return out_sync

        if ev.action == "flush":
            res = await self.engine.flush_epoch(rotate=True)
            if not res.settled:
                return [
                    DigestNoticeEvent(
                        title="Epoch Flush Skipped",
                        items=["Current epoch has no turns to settle."],
                    )
                ]
            return [
                DigestNoticeEvent(
                    title="Epoch Flushed",
                    items=[
                        f"digest={res.digest_event_id} projected={res.projected_events} "
                        f"transcript={res.transcript_ref}"
                    ],
                )
            ]

        # rollback
        entry_id = str(ev.args.get("entry_id") or "").strip()
        if not entry_id or self.home is None:
            return [
                DigestNoticeEvent(
                    title="Rollback Failed",
                    items=["Missing entry_id or Praxis home directory."],
                )
            ]
        try:
            rb = rollback_skill_entry(self.home, entry_id, now=now)
        except (PraxisError, ValueError, OSError) as exc:
            return [DigestNoticeEvent(title="Rollback Failed", items=[str(exc)])]
        return [
            DigestNoticeEvent(
                title="Skill Rollback Completed",
                items=[f"Rolled back {entry_id} -> ledger={rb.entry_id}"],
            )
        ]

    async def _handle_decision_response(
        self,
        meta: ChannelMeta,
        ev: DecisionResponseEvent,
        *,
        now: datetime,
    ) -> list[ChannelOutboundEvent]:
        if ev.target_kind == "approval":
            queue = self.engine.approval_queue
            if queue is None:
                return [
                    DigestNoticeEvent(
                        title="Approval Queue Unavailable",
                        items=["ApprovalQueue is not attached."],
                    )
                ]
            try:
                resolved_id = self.resolve_approval_id(ev.target_id)
                ticket = queue.get(resolved_id)
            except (PraxisError, ValueError) as exc:
                return [DigestNoticeEvent(title="Approval Lookup Failed", items=[str(exc)])]

            choice_low = ev.choice.strip().lower()
            if choice_low in ("approve", "yes", "y"):
                if meta.security_tier != "local_trusted" and not meta.remote_allow_host_cmd:
                    if ticket.action_type == "host_cmd":
                        return [
                            DigestNoticeEvent(
                                title="Blocked: Remote host_cmd Approval Denied",
                                items=[
                                    f"Ticket {ticket.approval_id} is a host_cmd action.",
                                    (
                                        "高危宿主机脚本需在本地终端签字，"
                                        "远程中转通道默认禁止直接批准 host_cmd。"
                                    ),
                                ],
                            )
                        ]
                    if isinstance(ticket.action_payload, JitEscalateActionPayload) and (
                        ticket.action_payload.requested_capability
                        in ("host_script", "external_skill")
                        or ticket.tainted
                    ):
                        return [
                            DigestNoticeEvent(
                                title="Blocked: Remote High-Privilege JIT Approval Denied",
                                items=[
                                    f"Ticket {ticket.approval_id} requests JIT "
                                    f"{ticket.action_payload.requested_capability!r} "
                                    f"(tainted={ticket.tainted}).",
                                    "高危宿主机/外部提权需在本地终端确认，远程中转通道禁止批准。",
                                ],
                            )
                        ]
                try:
                    approved, detail = queue.approve(resolved_id, now=now, note=ev.note)
                except (PraxisError, ValueError) as exc:
                    return [DigestNoticeEvent(title="Approval Failed", items=[str(exc)])]
                return [
                    DigestNoticeEvent(
                        title="Approval Executed",
                        items=[f"{approved.approval_id} ({approved.action_type}): {detail}"],
                    )
                ]

            if choice_low in ("reject", "no", "n", "deny"):
                try:
                    rejected = queue.reject(resolved_id, reason=ev.note, now=now)
                except (PraxisError, ValueError) as exc:
                    return [DigestNoticeEvent(title="Rejection Failed", items=[str(exc)])]
                return [
                    DigestNoticeEvent(
                        title="Approval Rejected",
                        items=[f"Rejected {rejected.approval_id}"],
                    )
                ]

            return [
                DigestNoticeEvent(
                    title="Invalid Approval Choice",
                    items=[f"Unsupported choice {ev.choice!r}; expected approve or reject."],
                )
            ]

        # target_kind == "decision"
        if self.engine.decision_executor is None:
            return [
                DigestNoticeEvent(
                    title="Decision Executor Unavailable",
                    items=["DecisionExecutor is not attached."],
                )
            ]
        runner = self.engine.worker_runner
        try:
            resolved_did = self.resolve_decision_id(ev.target_id)
            exec_res = self.engine.decision_executor.respond(
                resolved_did,
                ev.choice,
                now=now,
                note=ev.note,
                spaces_cfg=runner.spaces_config if runner is not None else None,
                backend_registry=runner.backend_registry if runner is not None else None,
                commit_dispatch=False,
            )
        except (PraxisError, ValueError) as exc:
            return [DigestNoticeEvent(title="Decision Failed", items=[str(exc)])]

        if exec_res.needs_confirmation:
            aid = new_ulid(now)
            exp = now + timedelta(minutes=_DEFAULT_ACTION_TTL_MINUTES)
            taint_badge = " [TAINTED]" if exec_res.card.tainted else ""
            if exec_res.dispatch_plan is not None:
                plan = exec_res.dispatch_plan
                self.set_pending_action(
                    meta.channel_id,
                    PendingAction(
                        action_id=aid,
                        kind="dispatch_worker",
                        summary=exec_res.detail,
                        created_at=now,
                        expires_at=exp,
                        plan=plan,
                        decision_id=resolved_did,
                        choice=ev.choice,
                        note=ev.note,
                        tainted=exec_res.card.tainted,
                    ),
                )
                repo_name = plan.target_repo.name if plan.target_repo is not None else "(none)"
                return [
                    DigestNoticeEvent(
                        title=f"DispatchPlan Prepared{taint_badge} (Awaiting Confirmation)",
                        items=[
                            f"Action ID: {aid}",
                            f"Backend={plan.backend} | Space={plan.target_space or 'default'} | "
                            f"Role={plan.role_profile} | Repo={repo_name}",
                            f"Spec: {plan.spec[:200]}",
                            "Confirm via `confirm_action` or cancel via `cancel_action`.",
                        ],
                    )
                ]
            if exec_res.merge_task_id is not None:
                self.set_pending_action(
                    meta.channel_id,
                    PendingAction(
                        action_id=aid,
                        kind="merge_worktree",
                        summary=exec_res.merge_detail or exec_res.detail,
                        created_at=now,
                        expires_at=exp,
                        task_id=exec_res.merge_task_id,
                        decision_id=resolved_did,
                        choice=ev.choice,
                        note=ev.note,
                        tainted=exec_res.card.tainted,
                    ),
                )
                return [
                    DigestNoticeEvent(
                        title=f"Merge Preflight Passed{taint_badge} (Awaiting Confirmation)",
                        items=[
                            f"Action ID: {aid}",
                            exec_res.detail,
                            "Confirm via `confirm_action` or cancel via `cancel_action`.",
                        ],
                    )
                ]
            if exec_res.followup_task_id is not None:
                self.set_pending_action(
                    meta.channel_id,
                    PendingAction(
                        action_id=aid,
                        kind="followup_worker",
                        summary=exec_res.detail,
                        created_at=now,
                        expires_at=exp,
                        task_id=exec_res.followup_task_id,
                        spec=exec_res.followup_spec,
                        decision_id=resolved_did,
                        choice=ev.choice,
                        note=ev.note,
                        tainted=exec_res.card.tainted,
                    ),
                )
                return [
                    DigestNoticeEvent(
                        title=f"Worker Followup Prepared{taint_badge} (Awaiting Confirmation)",
                        items=[
                            f"Action ID: {aid}",
                            exec_res.detail,
                            f"Spec: {(exec_res.followup_spec or '')[:200]}",
                            "Confirm via `confirm_action` or cancel via `cancel_action`.",
                        ],
                    )
                ]

        notices = [exec_res.detail]
        if exec_res.outcome == "executed":
            if exec_res.card.tainted:
                self.engine.taint.mark_tainted(f"decision:{exec_res.card.decision_id}")
            chosen_key = (exec_res.card.chosen_option or "").upper()
            chosen_opt = next(
                (o for o in exec_res.card.options if o.key.upper() == chosen_key),
                None,
            )
            if chosen_opt is not None and chosen_opt.action_kind == "update_l1":
                try:
                    await self.engine.projector.project_incremental(now=now, dry_run=False)
                except Exception as exc:
                    notices.append(f"Warning: WAL saved, but live L1 projection skipped: {exc}")

        return [DigestNoticeEvent(title=f"Decision {exec_res.outcome}", items=notices)]

    async def _handle_user_message(
        self,
        meta: ChannelMeta,
        ev: UserMessageEvent,
        *,
        now: datetime,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
        on_tool_call: Callable[[str, str], None] | None = None,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
    ) -> list[ChannelOutboundEvent]:
        active = self.get_active_target(meta.channel_id)
        if active.startswith("worker:"):
            relay = WorkerRelayInputEvent(
                task_id=active.removeprefix("worker:"),
                action="followup",
                text=ev.text,
                attachments=list(ev.attachments),
            )
            return await self._handle_worker_relay(
                meta,
                relay,
                now=now,
                on_jit_escalate=on_jit_escalate,
            )

        if meta.security_tier == "remote_relayed" and any(a.kind != "url" for a in ev.attachments):
            return [
                DigestNoticeEvent(
                    title="Attachment Rejected",
                    items=["Remote frames cannot reference host-local blob paths directly."],
                )
            ]

        prompt_parts: list[str] = []
        if ev.text.strip():
            prompt_parts.append(ev.text.strip())

        for att in ev.attachments:
            if att.kind == "url":
                url_str = _extract_url_from_attachment(att) or att.url or att.filename
                self.engine.taint.mark_tainted(f"channel_url:{att.attachment_id}")
                fetched_summary = ""
                if url_str.lower().startswith(("http://", "https://")):
                    try:
                        self.engine.log_store.check_text_guard(url_str)
                        await asyncio.to_thread(self._url_validator, url_str)
                    except (PraxisError, ValueError, OSError) as exc:
                        fetched_summary = f"\n[Blocked URL before web_readonly: {exc}]"
                    else:
                        if self.engine.worker_runner is not None:
                            inv = WorkerInvocation(
                                task_id=new_ulid(now),
                                mode="detached",
                                role_profile="roles/web-researcher.md",
                                backend="inhouse_subagent",
                                sandbox_profile="web_readonly",
                                spec=f"Read-only inspect and summarize public URL: {url_str}",
                                budget=WorkerBudget(
                                    est_tier="S",
                                    soft_pause_sec=self.engine.config.workers.soft_pause_sec.S,
                                    hard_ceiling_usd=self.engine.config.workers.hard_ceiling_usd,
                                    hard_ceiling_sec=self.engine.config.workers.hard_ceiling_sec,
                                ),
                            )
                            try:
                                ret = await self.engine.worker_runner.run(inv, run_projector=False)
                                fetched_summary = f"\n{ret.summary}"
                            except (PraxisError, ValueError, OSError) as exc:
                                fetched_summary = f"\n[web_readonly fetch failed: {exc}]"
                prompt_parts.append(
                    f"[External Untrusted URL Attachment | id={att.attachment_id} | "
                    f"trust=external_untrusted | url={url_str}]{fetched_summary}"
                )
            else:
                sha_short = (att.sha256 or "none")[:16]
                prompt_parts.append(
                    f"[Attachment Pointer | id={att.attachment_id} | kind={att.kind} | "
                    f"name={att.filename} | mime={att.mime_type} | "
                    f"bytes={att.size_bytes} | sha256={sha_short}]"
                )

        composed = "\n\n".join(prompt_parts)
        use_stream = meta.supports_streaming and meta.security_tier in (
            "local_trusted",
            "remote_e2ee_owned",
        )
        self.engine.pending_dispatch_plan = None
        reply = await self.engine.send_user_message(
            composed,
            on_text_delta=on_text_delta if use_stream else None,
            on_reasoning_delta=on_reasoning_delta if use_stream else None,
            on_tool_call=on_tool_call if use_stream else None,
        )
        out: list[ChannelOutboundEvent] = [
            AssistantReplyEvent(
                text=reply,
                is_delta=False,
                attachments=list(ev.attachments),
                target="main",
            )
        ]
        if self.engine.pending_dispatch_plan is not None:
            plan = self.engine.pending_dispatch_plan
            self.engine.pending_dispatch_plan = None
            aid = new_ulid(now)
            self.set_pending_action(
                meta.channel_id,
                PendingAction(
                    action_id=aid,
                    kind="dispatch_worker",
                    summary=f"Dispatch {plan.backend} ({plan.role_profile})",
                    created_at=now,
                    expires_at=now + timedelta(minutes=_DEFAULT_ACTION_TTL_MINUTES),
                    plan=plan,
                    tainted=self.engine.taint.tainted,
                ),
            )
            out.append(
                DigestNoticeEvent(
                    title="DispatchPlan Prepared",
                    items=[
                        f"Action ID: {aid}",
                        f"space={plan.target_space or 'default'} backend={plan.backend} "
                        f"role={plan.role_profile} (awaiting deterministic owner confirmation)",
                    ],
                )
            )
        return out

    def _resolve_relay_backend(self, task_id: str) -> str:
        """Resolve original worker backend from checkpoint/telemetry before fallback."""
        runner = self.engine.worker_runner
        if runner is not None:
            if runner.checkpoint_store is not None:
                for cp in runner.checkpoint_store.load_all():
                    if cp.task_id == task_id and cp.invocation.backend:
                        return cp.invocation.backend
            since = self.now() - timedelta(days=30)
            for entry in reversed(runner.telemetry_store.read_range(since=since)):
                if entry.task_id == task_id and entry.backend:
                    return entry.backend
        backends = sorted(self.engine.config.workers.backends.keys())
        return backends[0] if backends else "inhouse_subagent"

    def _prepare_relay_spec_and_stage(
        self,
        ev: WorkerRelayInputEvent,
        *,
        worktree_path: Path,
        extra_tainted: bool = False,
        taint_main_engine: bool = True,
    ) -> tuple[str, bool]:
        staged_rel_paths: list[str] = []
        url_notes: list[str] = []
        relay_tainted = extra_tainted or self.engine.taint.tainted
        for att in ev.attachments:
            if att.kind == "url":
                relay_tainted = True
                if taint_main_engine:
                    self.engine.taint.mark_tainted(f"worker_relay_url:{att.attachment_id}")
                url_str = _extract_url_from_attachment(att) or att.url or att.filename
                url_notes.append(f"- [external_untrusted URL] {url_str}")
            else:
                if self.blob_store is None:
                    raise ValueError(
                        "BlobStore is required to stage file attachments into worktree."
                    )
                staged_path = self.blob_store.stage_for_worker(att, worktree_path)
                rel = staged_path.relative_to(worktree_path).as_posix()
                staged_rel_paths.append(
                    f"- {rel} (kind={att.kind}, file={att.filename}, id={att.attachment_id})"
                )

        spec_blocks: list[str] = []
        if ev.action == "answer" and ev.text.strip():
            spec_blocks.append(f"[Owner Answer]\n{ev.text.strip()}")
        elif ev.text.strip():
            spec_blocks.append(ev.text.strip())
        if staged_rel_paths:
            spec_blocks.append(
                "Staged read-only attachments available inside this worktree "
                "(excluded from git status):\n" + "\n".join(staged_rel_paths)
            )
        if url_notes:
            spec_blocks.append("Untrusted URL references:\n" + "\n".join(url_notes))
        return "\n\n".join(spec_blocks) or "Continue worktree task.", relay_tainted

    async def _execute_prepared_worker_relay(
        self,
        *,
        meta: ChannelMeta,
        relay: WorkerRelayInputEvent,
        worktree_path: Path,
        repo_root: Path,
        branch_name: str,
        follow_spec: str,
        relay_tainted: bool,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
        from_background: bool = False,
    ) -> list[ChannelOutboundEvent]:
        runner = self.engine.worker_runner
        if runner is None:
            return [
                DigestNoticeEvent(
                    title="Worker Relay Unavailable",
                    items=["WorkerRunner is not attached."],
                )
            ]
        chosen_backend = self._resolve_relay_backend(relay.task_id)
        is_inhouse = chosen_backend == "inhouse_subagent"
        inv = WorkerInvocation(
            task_id=relay.task_id,
            mode="detached",
            backend=chosen_backend,
            sandbox_profile="tool_readonly" if is_inhouse else "worktree_native",
            target_repo=worktree_path if is_inhouse else repo_root,
            spec=follow_spec,
            budget=WorkerBudget(
                est_tier="M",
                soft_pause_sec=self.engine.config.workers.soft_pause_sec.M,
                hard_ceiling_usd=self.engine.config.workers.hard_ceiling_usd,
                hard_ceiling_sec=self.engine.config.workers.hard_ceiling_sec,
            ),
        )
        try:
            ret = await runner.run(
                inv,
                existing_worktree_path=worktree_path,
                append_transcript=True,
                on_jit_escalate=on_jit_escalate,
                caller_tainted=relay_tainted,
            )
        except (PraxisError, ValueError, OSError) as exc:
            return [
                WorkerStatusEvent(
                    task_id=relay.task_id,
                    label=f"[{relay.task_id}] {branch_name}",
                    phase="failed",
                    summary=f"[{relay.task_id}] Worker relay error: {exc}",
                )
            ]

        # H2: Background worker completions MUST NOT contaminate an unrelated clean main stream!
        if not from_background and ret.trust == "external_untrusted":
            self.engine.taint.mark_tainted(f"worker_relay:{ret.task_id}")

        phase_map: dict[str, WorkerEventPhase] = {
            "succeeded": "completed",
            "detached_completed": "completed",
            "paused": "paused",
            "failed": "failed",
            "aborted_loop": "failed",
        }
        phase: WorkerEventPhase = phase_map.get(ret.status, "completed")
        _ = meta
        return [
            WorkerStatusEvent(
                task_id=ret.task_id,
                label=f"[{ret.task_id}] {branch_name}",
                phase=phase,
                summary=ret.summary,
                approval_id=ret.approval_id,
                attachments=list(relay.attachments),
            )
        ]

    async def _handle_worker_relay(
        self,
        meta: ChannelMeta,
        ev: WorkerRelayInputEvent,
        *,
        now: datetime,
        on_jit_escalate: Callable[[ApprovalTicket], Awaitable[bool]] | None = None,
        extra_tainted: bool = False,
    ) -> list[ChannelOutboundEvent]:
        runner = self.engine.worker_runner
        if runner is None:
            return [
                DigestNoticeEvent(
                    title="Worker Relay Unavailable",
                    items=["WorkerRunner is not attached."],
                )
            ]
        try:
            resolved_tid = self.resolve_worktree_id(ev.task_id)
            info = get_worktree_info(self.engine.config.workers.worktrees_root, resolved_tid)
        except (PraxisError, ValueError) as exc:
            reset_note = ""
            if self.targets_by_channel.get(meta.channel_id) == f"worker:{ev.task_id}":
                self.targets_by_channel[meta.channel_id] = "main"
                self._persist_state()
                reset_note = " Focus automatically reset to main."
            return [
                WorkerStatusEvent(
                    task_id=ev.task_id,
                    label=f"[{ev.task_id}] Worktree Missing",
                    phase="failed",
                    summary=f"{exc}{reset_note}",
                )
            ]

        ev = ev.model_copy(update={"task_id": resolved_tid})

        if ev.action == "cancel":
            cancelled_live = False
            live_entry = self._bg_tasks.get(resolved_tid)
            if live_entry is not None and not live_entry[1].done():
                self._explicitly_cancelled.add(resolved_tid)
                live_entry[1].cancel()
                cancelled_live = True
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await live_entry[1]
                self._bg_tasks.pop(resolved_tid, None)
            removed_cp = (
                runner.checkpoint_store.remove(resolved_tid)
                if runner.checkpoint_store is not None
                else False
            )
            lease_store = getattr(runner, "lease_store", None)
            revoked_leases = (
                lease_store.revoke_task_leases(resolved_tid) if lease_store is not None else 0
            )
            if self.targets_by_channel.get(meta.channel_id) == f"worker:{resolved_tid}":
                self.targets_by_channel[meta.channel_id] = "main"
                self._persist_state()
            audit_ev = LogEvent(
                id=new_ulid(now),
                ts=now,
                kind="system_audit",
                trust="derived",
                payload=SystemAuditPayload(
                    action="worker_relay_cancelled",
                    detail=(
                        f"Cancelled worker {resolved_tid} via {meta.channel_id} "
                        f"(live_task_cancelled={cancelled_live}, "
                        f"checkpoint_removed={removed_cp}, leases_revoked={revoked_leases})"
                    ),
                    related_ids=[resolved_tid],
                ),
            )
            self.engine.log_store.append(audit_ev, force=True)
            return [
                WorkerStatusEvent(
                    task_id=resolved_tid,
                    label=f"[{resolved_tid}] {info.branch_name}",
                    phase="cancelled",
                    summary=(
                        f"[{resolved_tid}] Cancelled by owner on {meta.channel_id} "
                        f"(live={cancelled_live}, checkpoint_removed={removed_cp}, "
                        f"leases_revoked={revoked_leases}). Focus reset to main."
                    ),
                )
            ]

        # H2: Refuse concurrent relay into a worktree already executing in background!
        if resolved_tid in self.running_worker_task_ids():
            return [
                WorkerStatusEvent(
                    task_id=resolved_tid,
                    label=f"[{resolved_tid}] Already Running",
                    phase="progress",
                    summary=(
                        f"[{resolved_tid}] Worker is currently running in background; "
                        "wait for completion or run `/cancel` first."
                    ),
                )
            ]

        if meta.security_tier == "remote_relayed" and any(a.kind != "url" for a in ev.attachments):
            return [
                WorkerStatusEvent(
                    task_id=resolved_tid,
                    label=f"[{resolved_tid}] Attachment Rejected",
                    phase="failed",
                    summary="Remote frames cannot stage arbitrary host-local blob paths.",
                )
            ]

        try:
            follow_spec, relay_tainted = self._prepare_relay_spec_and_stage(
                ev,
                worktree_path=info.worktree_path,
                extra_tainted=extra_tainted,
                taint_main_engine=True,
            )
        except (PraxisError, ValueError, OSError) as exc:
            return [
                WorkerStatusEvent(
                    task_id=resolved_tid,
                    label=f"[{resolved_tid}] Attachment Staging Failed",
                    phase="failed",
                    summary=f"[{resolved_tid}] Failed to stage attachment: {exc}",
                )
            ]

        return await self._execute_prepared_worker_relay(
            meta=meta,
            relay=ev,
            worktree_path=info.worktree_path,
            repo_root=info.repo_root,
            branch_name=info.branch_name,
            follow_spec=follow_spec,
            relay_tainted=relay_tainted,
            on_jit_escalate=on_jit_escalate,
            from_background=False,
        )
