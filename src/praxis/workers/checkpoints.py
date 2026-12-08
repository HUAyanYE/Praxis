"""Durable checkpoint persistence for soft-paused workers (~/.praxis/paused-tasks.json)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from praxis.errors import WorkerError
from praxis.schemas.worker import WorkerInvocation
from praxis.storage.atomic import atomic_write_text, file_lock


class PausedTaskCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    invocation: WorkerInvocation
    worktree_path: Path | None = None
    base_sha: str = ""
    elapsed_sec: float = Field(ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    approval_id: str
    paused_at: datetime
    pause_reason: Literal["budget_extend", "jit_escalate"] = "budget_extend"
    extended: bool = False


class CheckpointStore:
    """Atomic store enabling real budget_extend & jit_escalate approval -> resume."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load_all(self) -> list[PausedTaskCheckpoint]:
        if not self.path.exists():
            return []
        raw = self.path.read_text(encoding="utf-8-sig").strip()
        if not raw:
            return []
        items_obj: object = json.loads(raw)
        if not isinstance(items_obj, list):
            return []
        return [PausedTaskCheckpoint.model_validate(item) for item in cast(list[Any], items_obj)]

    def _save_all(self, items: list[PausedTaskCheckpoint]) -> None:
        serialized = json.dumps(
            [item.model_dump(mode="json") for item in items],
            ensure_ascii=False,
            indent=2,
        )
        atomic_write_text(self.path, serialized + "\n")

    def save(self, checkpoint: PausedTaskCheckpoint) -> None:
        with file_lock(self.path):
            items = [c for c in self.load_all() if c.task_id != checkpoint.task_id]
            items.append(checkpoint)
            self._save_all(items)

    def get(self, task_id: str) -> PausedTaskCheckpoint:
        for item in self.load_all():
            if item.task_id == task_id:
                return item
        raise WorkerError(f"No paused task checkpoint found for task_id={task_id!r}.")

    def apply_budget_extension(
        self,
        task_id: str,
        *,
        add_soft_sec: int,
        new_hard_ceiling_usd: float | None = None,
    ) -> PausedTaskCheckpoint:
        """Apply an approved BudgetExtendActionPayload to a paused task checkpoint."""
        with file_lock(self.path):
            items = self.load_all()
            for idx, cp in enumerate(items):
                if cp.task_id != task_id:
                    continue
                old_budget = cp.invocation.budget
                new_soft = old_budget.soft_pause_sec + add_soft_sec
                new_hard_sec = max(old_budget.hard_ceiling_sec, new_soft + 60)
                new_hard_usd = (
                    new_hard_ceiling_usd
                    if new_hard_ceiling_usd is not None
                    else old_budget.hard_ceiling_usd
                )
                new_budget = old_budget.model_copy(
                    update={
                        "soft_pause_sec": new_soft,
                        "hard_ceiling_sec": new_hard_sec,
                        "hard_ceiling_usd": new_hard_usd,
                    }
                )
                updated = cp.model_copy(
                    update={
                        "invocation": cp.invocation.model_copy(update={"budget": new_budget}),
                        "extended": True,
                    }
                )
                items[idx] = updated
                self._save_all(items)
                return updated
        raise WorkerError(
            f"Cannot extend budget: no paused checkpoint found for task_id={task_id!r}."
        )

    def mark_resumable(self, task_id: str) -> bool:
        """Unlock a paused checkpoint (e.g. after jit_escalate approval) if one exists."""
        with file_lock(self.path):
            items = self.load_all()
            for idx, cp in enumerate(items):
                if cp.task_id == task_id:
                    if not cp.extended:
                        items[idx] = cp.model_copy(update={"extended": True})
                        self._save_all(items)
                    return True
        return False

    def remove(self, task_id: str) -> bool:
        with file_lock(self.path):
            items = self.load_all()
            remaining = [c for c in items if c.task_id != task_id]
            if len(remaining) == len(items):
                return False
            self._save_all(remaining)
            return True
