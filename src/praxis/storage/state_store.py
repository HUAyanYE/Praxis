"""Atomic, locked persistence for L1 active-state.yaml and distill-queue.json."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import ValidationError

from praxis.errors import ConfigError
from praxis.schemas.state import ActiveStateL1, DistillCandidate
from praxis.storage.atomic import atomic_write_text, file_lock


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
    """Atomic, file-locked reader/writer for active-state.yaml and distill-queue.json."""

    def __init__(self, state_path: Path, distill_queue_path: Path) -> None:
        self.state_path = state_path
        self.distill_queue_path = distill_queue_path

    def load_state(self, *, now: datetime) -> ActiveStateL1:
        if not self.state_path.exists():
            return ActiveStateL1(updated_at=now)
        try:
            raw = self.state_path.read_text(encoding="utf-8-sig").strip()
            if not raw:
                return ActiveStateL1(updated_at=now)
            data: object = yaml.safe_load(raw)
            if data is None:
                return ActiveStateL1(updated_at=now)
            return ActiveStateL1.model_validate(data)
        except (yaml.YAMLError, ValidationError, UnicodeDecodeError, OSError) as exc:
            raise ConfigError(
                f"Corrupted L1 state file at {self.state_path}: {exc}. "
                "Run `praxis rebuild-l1 --apply` to reconstruct from PersonalLog."
            ) from exc

    def save_state(self, state: ActiveStateL1) -> str:
        yaml_text = dump_state_yaml(state)
        with file_lock(self.state_path):
            atomic_write_text(self.state_path, yaml_text)
        return yaml_text

    def load_distill_queue(self) -> list[DistillCandidate]:
        if not self.distill_queue_path.exists():
            return []
        try:
            raw = self.distill_queue_path.read_text(encoding="utf-8-sig").strip()
            if not raw:
                return []
            items: object = json.loads(raw)
            if not isinstance(items, list):
                raise ValueError(f"Expected JSON list, got {type(items).__name__}")
            return [DistillCandidate.model_validate(item) for item in cast(list[object], items)]
        except (ValueError, ValidationError, UnicodeDecodeError, OSError) as exc:
            raise ConfigError(
                f"Corrupted distill queue at {self.distill_queue_path}: {exc}"
            ) from exc

    def load_unconsumed_distill_candidates(self) -> list[DistillCandidate]:
        return [c for c in self.load_distill_queue() if not c.consumed]

    def _save_distill_queue_unlocked(self, items: list[DistillCandidate]) -> None:
        serialized = json.dumps(
            [c.model_dump(mode="json") for c in items],
            ensure_ascii=False,
            indent=2,
        )
        atomic_write_text(self.distill_queue_path, serialized + "\n")

    def append_distill_candidates(self, new_candidates: list[DistillCandidate]) -> None:
        if not new_candidates:
            return
        with file_lock(self.distill_queue_path):
            existing = self.load_distill_queue()
            self._save_distill_queue_unlocked([*existing, *new_candidates])

    def mark_distill_candidates_consumed(self, candidate_ids: list[str]) -> int:
        if not candidate_ids:
            return 0
        target_ids = set(candidate_ids)
        with file_lock(self.distill_queue_path):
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
                self._save_distill_queue_unlocked(updated)
            return marked
