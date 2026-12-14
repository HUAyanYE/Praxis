"""Atomic DecisionCard persistence store (~/.praxis/decisions.json) (M6b)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from praxis.errors import PraxisError
from praxis.schemas.decision import DecisionCard, DecisionStatus
from praxis.storage.atomic import atomic_write_text, file_lock


class DecisionNotFoundError(PraxisError):
    """Raised when a DecisionCard ID does not exist."""


class DecisionStateError(PraxisError):
    """Raised when a DecisionCard is expired or not pending."""


class DecisionStore:
    """File-locked store for proactive DecisionCards."""

    def __init__(self, decisions_path: Path) -> None:
        self.decisions_path = decisions_path.expanduser().resolve()

    def _load_unlocked(self) -> list[DecisionCard]:
        if not self.decisions_path.is_file():
            return []
        raw = self.decisions_path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return []
        data: object = json.loads(raw)
        if not isinstance(data, list):
            return []
        return [DecisionCard.model_validate(item) for item in cast(list[Any], data)]

    def _save_unlocked(self, cards: Sequence[DecisionCard]) -> None:
        serialized = json.dumps(
            [c.model_dump(mode="json") for c in cards],
            ensure_ascii=False,
            indent=2,
        )
        atomic_write_text(self.decisions_path, serialized + "\n")

    def load_all(self) -> list[DecisionCard]:
        with file_lock(self.decisions_path):
            return self._load_unlocked()

    def list_pending(self, *, now: datetime) -> list[DecisionCard]:
        cards = self.load_all()
        return [c for c in cards if c.status == "pending" and now <= c.expires_at]

    def get(self, decision_id: str) -> DecisionCard:
        for c in self.load_all():
            if c.decision_id == decision_id:
                return c
        raise DecisionNotFoundError(f"Decision card not found: {decision_id!r}")

    def active_dedup_keys(self, *, now: datetime) -> set[str]:
        return {c.dedup_key.strip().lower() for c in self.list_pending(now=now)}

    def add_cards(
        self,
        cards: Sequence[DecisionCard],
        *,
        now: datetime,
    ) -> list[DecisionCard]:
        if not cards:
            return []
        added: list[DecisionCard] = []
        with file_lock(self.decisions_path):
            existing = self._load_unlocked()
            active_keys = {
                c.dedup_key.strip().lower()
                for c in existing
                if c.status == "pending" and now <= c.expires_at
            }
            for card in cards:
                dk = card.dedup_key.strip().lower()
                if dk in active_keys:
                    continue
                existing.append(card)
                active_keys.add(dk)
                added.append(card)
            if added:
                self._save_unlocked(existing)
        return added

    def mark_decided(
        self,
        decision_id: str,
        *,
        status: DecisionStatus,
        chosen_option: str | None,
        note: str | None,
        now: datetime,
    ) -> DecisionCard:
        with file_lock(self.decisions_path):
            cards = self._load_unlocked()
            idx_match: int | None = None
            for idx, c in enumerate(cards):
                if c.decision_id == decision_id:
                    idx_match = idx
                    break
            if idx_match is None:
                raise DecisionNotFoundError(f"Decision card not found: {decision_id!r}")
            card = cards[idx_match]
            if card.status != "pending":
                raise DecisionStateError(
                    f"Decision {decision_id!r} cannot transition from status {card.status!r}."
                )
            if now > card.expires_at:
                expired = card.model_copy(
                    update={"status": "expired", "decided_at": now, "decision_note": "expired"}
                )
                cards[idx_match] = expired
                self._save_unlocked(cards)
                raise DecisionStateError(
                    f"Decision {decision_id!r} expired at {card.expires_at.isoformat()}."
                )
            updated = card.model_copy(
                update={
                    "status": status,
                    "chosen_option": chosen_option,
                    "decided_at": now,
                    "decision_note": note[:300] if note else None,
                }
            )
            cards[idx_match] = updated
            self._save_unlocked(cards)
            return updated
