"""Atomic dynamic DecisionBoundary store (~/.praxis/decision-boundary.json) (M6b)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

from praxis.schemas.decision import BoundaryRuleStat, DecisionBoundaryState
from praxis.storage.atomic import atomic_write_text, file_lock


def normalize_pattern_key(key: str) -> str:
    return key.strip().lower()[:120]


class DecisionBoundaryStore:
    """File-locked store calibrating focus mode, cooldowns, and auto-mute boundaries."""

    def __init__(self, boundary_path: Path) -> None:
        self.boundary_path = boundary_path.expanduser().resolve()

    def _load_unlocked(self) -> DecisionBoundaryState:
        if not self.boundary_path.is_file():
            return DecisionBoundaryState()
        raw = self.boundary_path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return DecisionBoundaryState()
        return DecisionBoundaryState.model_validate_json(raw)

    def _save_unlocked(self, state: DecisionBoundaryState) -> None:
        serialized = json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2)
        atomic_write_text(self.boundary_path, serialized + "\n")

    def load(self) -> DecisionBoundaryState:
        with file_lock(self.boundary_path):
            return self._load_unlocked()

    def is_focus_active(self, *, now: datetime) -> bool:
        st = self.load()
        if not st.focus_mode:
            return False
        return st.focus_until is None or now < st.focus_until

    def set_focus_mode(
        self,
        enabled: bool,
        *,
        now: datetime,
        duration_minutes: int | None = None,
    ) -> DecisionBoundaryState:
        with file_lock(self.boundary_path):
            st = self._load_unlocked()
            focus_until = (
                now + timedelta(minutes=max(1, duration_minutes))
                if enabled and duration_minutes is not None
                else None
            )
            updated = st.model_copy(
                update={"focus_mode": bool(enabled), "focus_until": focus_until}
            )
            self._save_unlocked(updated)
            return updated

    def is_pattern_muted(self, pattern_key: str, *, now: datetime) -> bool:
        st = self.load()
        rule = st.rules.get(normalize_pattern_key(pattern_key))
        if rule is None:
            return False
        if rule.muted:
            return True
        return rule.cooldown_until is not None and now < rule.cooldown_until

    def is_dedup_cooling_down(self, dedup_key: str, *, now: datetime) -> bool:
        st = self.load()
        until = st.dedup_cooldowns.get(dedup_key.strip().lower())
        return until is not None and now < until

    def advance_cursor(self, event_id: str) -> DecisionBoundaryState:
        """Monotonically advance `last_evaluated_event_id`."""
        clean = event_id.strip()
        if not clean:
            return self.load()
        with file_lock(self.boundary_path):
            st = self._load_unlocked()
            if st.last_evaluated_event_id is None or clean > st.last_evaluated_event_id:
                updated = st.model_copy(update={"last_evaluated_event_id": clean})
                self._save_unlocked(updated)
                return updated
            return st

    def record_accepted(
        self,
        pattern_keys: Sequence[str],
        *,
        now: datetime,
    ) -> DecisionBoundaryState:
        with file_lock(self.boundary_path):
            st = self._load_unlocked()
            rules = dict(st.rules)
            for raw_k in pattern_keys:
                pk = normalize_pattern_key(raw_k)
                if not pk:
                    continue
                cur = rules.get(pk) or BoundaryRuleStat(pattern_key=pk, updated_at=now)
                rules[pk] = cur.model_copy(
                    update={
                        "accepted_count": cur.accepted_count + 1,
                        "consecutive_dismissals": 0,
                        "updated_at": now,
                    }
                )
            updated = st.model_copy(update={"rules": rules})
            self._save_unlocked(updated)
            return updated

    def record_deferred(
        self,
        dedup_key: str,
        *,
        now: datetime,
        hours: int = 24,
    ) -> DecisionBoundaryState:
        norm = dedup_key.strip().lower()
        with file_lock(self.boundary_path):
            st = self._load_unlocked()
            # Prune expired cooldowns while inserting new one
            cooldowns = {k: v for k, v in st.dedup_cooldowns.items() if now < v}
            cooldowns[norm] = now + timedelta(hours=max(1, hours))
            updated = st.model_copy(update={"dedup_cooldowns": cooldowns})
            self._save_unlocked(updated)
            return updated

    def record_dismissed(
        self,
        pattern_keys: Sequence[str],
        *,
        now: datetime,
        explicit_mute: bool = False,
        reason: str | None = None,
    ) -> tuple[DecisionBoundaryState, list[str]]:
        newly_muted: list[str] = []
        with file_lock(self.boundary_path):
            st = self._load_unlocked()
            rules = dict(st.rules)
            threshold = st.auto_mute_after_dismissals
            for raw_k in pattern_keys:
                pk = normalize_pattern_key(raw_k)
                if not pk:
                    continue
                cur = rules.get(pk) or BoundaryRuleStat(pattern_key=pk, updated_at=now)
                new_consec = cur.consecutive_dismissals + 1
                should_mute = cur.muted or explicit_mute or (new_consec >= threshold)
                if should_mute and not cur.muted:
                    newly_muted.append(pk)
                mute_reason = cur.muted_reason
                if should_mute and not cur.muted:
                    mute_reason = (
                        (reason or "").strip()[:240]
                        or (
                            "Explicitly muted by owner"
                            if explicit_mute
                            else f"Auto-muted after {new_consec} consecutive dismissals"
                        )
                    )
                rules[pk] = cur.model_copy(
                    update={
                        "dismissed_count": cur.dismissed_count + 1,
                        "consecutive_dismissals": new_consec,
                        "muted": should_mute,
                        "muted_reason": mute_reason,
                        "updated_at": now,
                    }
                )
            updated = st.model_copy(update={"rules": rules})
            self._save_unlocked(updated)
            return updated, newly_muted

    def unmute(self, pattern_key: str, *, now: datetime) -> bool:
        """Unmute `pattern_key`; returns True if an existing rule was updated, False if absent."""
        pk = normalize_pattern_key(pattern_key)
        with file_lock(self.boundary_path):
            st = self._load_unlocked()
            cur = st.rules.get(pk)
            if cur is None:
                return False
            rules = dict(st.rules)
            rules[pk] = cur.model_copy(
                update={
                    "muted": False,
                    "muted_reason": None,
                    "consecutive_dismissals": 0,
                    "cooldown_until": None,
                    "updated_at": now,
                }
            )
            updated = st.model_copy(update={"rules": rules})
            self._save_unlocked(updated)
            return True
