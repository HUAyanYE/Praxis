"""Deterministic Policy Engine and monotonic per-task TaintContext (zero LLM)."""

from __future__ import annotations

import re

from praxis.schemas.approval import ActionType, PolicyDecision
from praxis.schemas.log import TrustLevel

_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_FORBIDDEN_SEGMENTS = frozenset({".git", ".obsidian", ".praxis"})


class TaintContext:
    """Monotonic per-task taint tracker.

    Once tainted by any `external_untrusted` input, `tainted` becomes irreversibly True
    for the lifetime of this task/call chain. There is intentionally no reset/clear method.
    """

    def __init__(self) -> None:
        self._tainted: bool = False
        self._sources: list[str] = []

    @property
    def tainted(self) -> bool:
        return self._tainted

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(self._sources)

    def mark_tainted(self, source_id: str) -> None:
        self._tainted = True
        if source_id and source_id not in self._sources:
            self._sources.append(source_id)

    def observe_trust(self, trust: TrustLevel, source_id: str) -> None:
        if trust == "external_untrusted":
            self.mark_tainted(source_id)


def _is_forbidden_resource(target_resource: str) -> bool:
    normalized = target_resource.replace("\\", "/").strip()
    if not normalized:
        return True
    if normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
        return True
    parts = [segment for segment in normalized.split("/") if segment]
    if ".." in parts:
        return True
    return any(segment.lower() in _FORBIDDEN_SEGMENTS for segment in parts)


def evaluate_policy(
    action_type: ActionType,
    target_resource: str,
    *,
    tainted: bool,
    auto_allow_clean_inbox_write: bool = False,
    host_script_require_approval: bool = True,
) -> PolicyDecision:
    """Pure deterministic policy table (first matching rule wins)."""
    normalized = target_resource.replace("\\", "/").strip()

    # Rule 1: path traversal, VCS/Obsidian internals, or ~/.praxis secret dir -> deny
    if _is_forbidden_resource(normalized):
        return "deny"

    # Rule 2 & 3: PersonalWiki writes
    if action_type == "wiki_apply_patch":
        if (
            normalized == "AGENTS.md"
            or normalized.startswith("00-Me/")
            or normalized.startswith("10-Topics/")
        ):
            return "require_approval"
        if normalized.startswith("20-Inbox/"):
            if not tainted and auto_allow_clean_inbox_write:
                return "allow"
            return "require_approval"
        return "require_approval"

    # Rule 4: any tainted write/escalation/external action -> require_approval
    if tainted:
        return "require_approval"

    # Rule 5: host_cmd may auto-allow explicit read-only whitelisted probes when clean
    if action_type == "host_cmd" and not host_script_require_approval:
        return "allow"

    return "require_approval"
