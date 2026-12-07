"""Atomic persistence for L1 active-state.yaml and distill-queue.json."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from praxis.schemas.state import ActiveStateL1, DistillCandidate
from praxis.storage.atomic import atomic_write_text


def dump_state_yaml(state: ActiveStateL1) -> str:
    data: dict[str, Any] = state.model_dump(mode="json")
    return str(
        yaml.safe_dump(  # pyright: ignore[reportUnknownMemberType]
            data,
            allow_unicode=True,
            sort_keys=False,
            default_flow_style=False,
            width=120,
        )
    )


class StateStore:
    """Atomic reader/writer for ~/.praxis/active-state.yaml and distill-queue.json."""

    def __init__(self, state_path: Path, distill_queue_path: Path) -> None:
        self.state_path = state_path
        self.distill_queue_path = distill_queue_path

    def load_state(self, *, now: datetime) -> ActiveStateL1:
        if not self.state_path.exists():
            return ActiveStateL1(updated_at=now)
        raw = self.state_path.read_text(encoding="utf-8").strip()
        if not raw:
            return ActiveStateL1(updated_at=now)
        data = yaml.safe_load(raw)
        return ActiveStateL1.model_validate(data)

    def save_state(self, state: ActiveStateL1) -> str:
        yaml_text = dump_state_yaml(state)
        atomic_write_text(self.state_path, yaml_text)
        return yaml_text

    def load_distill_queue(self) -> list[DistillCandidate]:
        if not self.distill_queue_path.exists():
            return []
        raw = self.distill_queue_path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        items = json.loads(raw)
        return [DistillCandidate.model_validate(item) for item in items]

    def load_unconsumed_distill_candidates(self) -> list[DistillCandidate]:
        return [c for c in self.load_distill_queue() if not c.consumed]

    def _save_distill_queue(self, items: list[DistillCandidate]) -> None:
        serialized = json.dumps(
            [c.model_dump(mode="json") for c in items],
            ensure_ascii=False,
            indent=2,
        )
        atomic_write_text(self.distill_queue_path, serialized + "\n")

    def append_distill_candidates(self, new_candidates: list[DistillCandidate]) -> None:
        if not new_candidates:
            return
        existing = self.load_distill_queue()
        self._save_distill_queue([*existing, *new_candidates])

    def mark_distill_candidates_consumed(self, candidate_ids: list[str]) -> int:
        if not candidate_ids:
            return 0
        target_ids = set(candidate_ids)
        existing = self.load_distill_queue()
        updated: list[DistillCandidate] = []
        marked = 0
        for item in existing:
            if item.candidate_id in target_ids and not item.consumed:
                updated.append(item.model_copy(update={"consumed": True}))
                marked += 1
            else:
                updated.append(item)
        if marked > 0:
            self._save_distill_queue(updated)
        return marked
