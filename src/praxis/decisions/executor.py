"""Deterministic DecisionExecutor connecting owner choices to Actions & BoundaryStore (M6b)."""

from __future__ import annotations

import contextlib
from datetime import datetime
from pathlib import Path
from typing import Literal

from praxis.config import PraxisConfig
from praxis.decisions.boundary import DecisionBoundaryStore
from praxis.decisions.store import DecisionStateError, DecisionStore
from praxis.schemas.backend_manifest import DispatchPlan, SpacesRegistryConfig
from praxis.schemas.decision import DecisionCard, DecisionExecutionResult, DecisionOption
from praxis.schemas.log import HumanNotePayload, LogEvent
from praxis.schemas.worker import SizeTier
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.path_guard import validate_worker_repo_path
from praxis.workers.dispatcher import build_dispatch_plan
from praxis.workers.registry import BackendRegistry
from praxis.workers.worktree_ops import get_worktree_info, merge_worktree


class DecisionExecutor:
    """Execute deterministic owner responses (`A`/`B`/`defer`/`dismiss`/`mute`) to DecisionCards."""

    def __init__(
        self,
        *,
        config: PraxisConfig,
        home: Path,
        log_store: LogStore,
        index_db: IndexDB,
        decision_store: DecisionStore,
        boundary_store: DecisionBoundaryStore,
    ) -> None:
        self.config = config
        self.home = home.expanduser().resolve()
        self.log_store = log_store
        self.index_db = index_db
        self.decision_store = decision_store
        self.boundary_store = boundary_store

    def _validate_target_repo(self, raw_repo: Path) -> Path:
        """Guard against LLM-injected sensitive host or Praxis-internal directories."""
        return validate_worker_repo_path(
            raw_repo,
            wiki_dir=self.config.paths.wiki_dir,
            log_dir=self.config.paths.log_dir,
            praxis_home=self.home,
            worktrees_root=self.config.workers.worktrees_root,
        )

    def _log_owner_decision(self, *, text: str, now: datetime) -> None:
        ev = LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="human_note",
            trust="owner",
            payload=HumanNotePayload(text=text[:32_000]),
        )
        self.log_store.append(ev, force=False)
        with contextlib.suppress(Exception):
            self.index_db.upsert(ev)

    def _build_option_dispatch_plan(
        self,
        card: DecisionCard,
        matched_opt: DecisionOption,
        *,
        spaces_cfg: SpacesRegistryConfig | None,
        backend_registry: BackendRegistry | None,
    ) -> DispatchPlan:
        spec_text = str(
            matched_opt.action_args.get("spec")
            or f"{card.title}: {matched_opt.label} ({card.why_now})"
        ).strip()
        space_opt = (
            str(matched_opt.action_args["space"]).strip()
            if matched_opt.action_args.get("space")
            else None
        )
        repo_opt: Path | None = None
        if matched_opt.action_args.get("repo"):
            repo_opt = self._validate_target_repo(Path(str(matched_opt.action_args["repo"])))
        backend_opt = (
            str(matched_opt.action_args["backend"]).strip()
            if matched_opt.action_args.get("backend")
            else None
        )
        role_opt = (
            str(matched_opt.action_args["role"]).strip()
            if matched_opt.action_args.get("role")
            else None
        )
        raw_tier = str(matched_opt.action_args.get("tier") or "M").upper()
        tier_opt: SizeTier = (
            "S" if raw_tier == "S" else ("L" if raw_tier == "L" else "M")
        )
        return build_dispatch_plan(
            config=self.config,
            spaces_cfg=spaces_cfg or SpacesRegistryConfig(),
            registry=backend_registry
            or BackendRegistry(
                backends_dir=self.home / "backends",
                backends_config=self.config.workers.backends,
            ),
            roles_dir=self.home / "roles",
            skills_dir=self.home / "skills",
            spec=spec_text,
            nominated_space=space_opt,
            repo=repo_opt,
            backend=backend_opt,
            role_profile=role_opt,
            est_tier=tier_opt,
            rationale=f"Decision {card.decision_id} [{matched_opt.key}]: {card.title}",
        )

    def commit_accepted(
        self,
        decision_id: str,
        option_key: str,
        *,
        now: datetime,
        note: str | None = None,
        detail: str | None = None,
    ) -> DecisionExecutionResult:
        """Finalize a pending DecisionCard as accepted (called AFTER user confirmation)."""
        card = self.decision_store.get(decision_id)
        upper = option_key.strip().upper()
        matched_opt = next((o for o in card.options if o.key.upper() == upper), None)
        if matched_opt is None:
            raise ValueError(f"Unknown option key {option_key!r} for {decision_id!r}.")
        args_note = f" | Args: {matched_opt.action_args}" if matched_opt.action_args else ""
        decision_log = (
            f"[Decision Accepted {decision_id}] {card.title} -> "
            f"[{matched_opt.key}] {matched_opt.label}{args_note}"
            + (f" | Note: {note}" if note else "")
        )
        self.log_store.check_text_guard(decision_log)
        updated = self.decision_store.mark_decided(
            decision_id,
            status="accepted",
            chosen_option=matched_opt.key,
            note=note or matched_opt.label,
            now=now,
        )
        self.boundary_store.record_accepted(
            card.source_keys or [f"dedup:{card.dedup_key}"],
            now=now,
        )
        self._log_owner_decision(text=decision_log, now=now)
        return DecisionExecutionResult(
            card=updated,
            outcome="executed",
            detail=detail or f"Accepted [{matched_opt.key}] {matched_opt.label}",
        )

    def respond(
        self,
        decision_id: str,
        choice: str,
        *,
        now: datetime,
        note: str | None = None,
        spaces_cfg: SpacesRegistryConfig | None = None,
        backend_registry: BackendRegistry | None = None,
        defer_hours: int = 24,
        commit_dispatch: bool = True,
    ) -> DecisionExecutionResult:
        """Deterministically resolve a pending DecisionCard and update DecisionBoundary.

        When `commit_dispatch=False` and the chosen option is `dispatch_worker`, returns
        `outcome="plan_ready"` WITHOUT mutating the card so callers can prompt `[y/N]` and
        call `commit_accepted(...)` only after confirmation!
        """
        clean_choice = choice.strip()
        if not clean_choice:
            raise ValueError("Decision choice must not be empty.")
        upper = clean_choice.upper()
        card = self.decision_store.get(decision_id)
        if card.status != "pending":
            raise DecisionStateError(
                f"Decision {decision_id!r} is already {card.status!r}."
            )
        if now > card.expires_at:
            self.decision_store.mark_decided(
                decision_id,
                status="expired",
                chosen_option=None,
                note="expired",
                now=now,
            )
            raise DecisionStateError(f"Decision {decision_id!r} has expired.")

        if upper == "DEFER":
            updated = self.decision_store.mark_decided(
                decision_id,
                status="deferred",
                chosen_option="DEFER",
                note=note or f"Deferred for {defer_hours}h",
                now=now,
            )
            self.boundary_store.record_deferred(card.dedup_key, now=now, hours=defer_hours)
            return DecisionExecutionResult(
                card=updated,
                outcome="deferred",
                detail=f"Deferred {card.title!r} for {defer_hours}h (cooling down).",
            )

        if upper in ("DISMISS", "MUTE"):
            explicit_mute = upper == "MUTE"
            updated = self.decision_store.mark_decided(
                decision_id,
                status="dismissed",
                chosen_option=upper,
                note=note,
                now=now,
            )
            # Always cool down the specific dismissed item so it won't immediately re-trigger
            self.boundary_store.record_deferred(card.dedup_key, now=now, hours=defer_hours)
            pattern_targets = card.source_keys or [f"dedup:{card.dedup_key}"]
            _, newly_muted = self.boundary_store.record_dismissed(
                pattern_targets,
                now=now,
                explicit_mute=explicit_mute,
                reason=note,
            )
            outcome: Literal["dismissed", "muted"] = (
                "muted" if (explicit_mute or newly_muted) else "dismissed"
            )
            mute_suffix = (
                f" | Auto-muted pattern(s): {', '.join(newly_muted)}"
                if newly_muted
                else ""
            )
            return DecisionExecutionResult(
                card=updated,
                outcome=outcome,
                detail=f"Dismissed {card.title!r}{mute_suffix}",
                auto_muted_keys=newly_muted,
            )

        matched_opt = next((o for o in card.options if o.key.upper() == upper), None)
        if matched_opt is None:
            valid = ", ".join([o.key for o in card.options] + ["defer", "dismiss", "mute"])
            raise ValueError(f"Unknown choice {choice!r} for {decision_id!r}. Valid: {valid}")

        if matched_opt.action_kind == "defer":
            updated = self.decision_store.mark_decided(
                decision_id,
                status="deferred",
                chosen_option=matched_opt.key,
                note=note or matched_opt.label,
                now=now,
            )
            self.boundary_store.record_deferred(card.dedup_key, now=now, hours=defer_hours)
            return DecisionExecutionResult(
                card=updated,
                outcome="deferred",
                detail=f"Deferred via option {matched_opt.key}: {matched_opt.label}",
            )

        if matched_opt.action_kind == "dispatch_worker":
            dispatch_plan = self._build_option_dispatch_plan(
                card,
                matched_opt,
                spaces_cfg=spaces_cfg,
                backend_registry=backend_registry,
            )
            detail_msg = (
                f"Prepared DispatchPlan ({dispatch_plan.backend}, "
                f"space={dispatch_plan.target_space or 'default'}) — awaiting confirmation"
            )
            if not commit_dispatch:
                return DecisionExecutionResult(
                    card=card,
                    outcome="plan_ready",
                    detail=detail_msg,
                    dispatch_plan=dispatch_plan,
                    needs_confirmation=True,
                )
            committed = self.commit_accepted(
                decision_id,
                matched_opt.key,
                now=now,
                note=note,
                detail=detail_msg,
            )
            return committed.model_copy(
                update={
                    "outcome": "plan_ready",
                    "dispatch_plan": dispatch_plan,
                    "needs_confirmation": True,
                }
            )

        action_detail = f"Accepted [{matched_opt.key}] {matched_opt.label}"
        if matched_opt.action_kind == "merge_worktree":
            tid = str(matched_opt.action_args.get("task_id") or "").strip()
            if not tid:
                raise ValueError("merge_worktree option is missing 'task_id'.")
            pre = merge_worktree(
                self.config.workers.worktrees_root,
                tid,
                log_store=self.log_store,
                index_db=self.index_db,
                now=now,
                dry_run=True,
            )
            if pre.has_conflicts:
                raise DecisionStateError(
                    f"Merge conflict preflight failed for {tid}: {pre.detail} "
                    f"(card remains pending; run `/followup {tid}` to resolve conflicts)"
                )
            if "No changes to merge" in pre.detail:
                raise DecisionStateError(
                    f"Nothing to merge for {tid}: {pre.detail} (card remains pending)"
                )
            action_detail = (
                f"Preflight merge OK for {tid}: {pre.detail} — awaiting confirmation"
            )
            if not commit_dispatch:
                return DecisionExecutionResult(
                    card=card,
                    outcome="plan_ready",
                    detail=action_detail,
                    merge_task_id=tid,
                    merge_detail=pre.detail,
                    needs_confirmation=True,
                )
        elif matched_opt.action_kind == "followup_worker":
            tid = str(matched_opt.action_args.get("task_id") or "").strip()
            if not tid:
                raise ValueError("followup_worker option is missing 'task_id'.")
            info = get_worktree_info(self.config.workers.worktrees_root, tid)
            follow_spec = str(matched_opt.action_args.get("spec") or matched_opt.label).strip()
            action_detail = (
                f"Prepared followup on worktree {info.task_id} ({info.branch_name}) — "
                "awaiting confirmation"
            )
            if not commit_dispatch:
                return DecisionExecutionResult(
                    card=card,
                    outcome="plan_ready",
                    detail=action_detail,
                    followup_task_id=info.task_id,
                    followup_spec=follow_spec,
                    needs_confirmation=True,
                )

        return self.commit_accepted(
            decision_id,
            matched_opt.key,
            now=now,
            note=note,
            detail=action_detail,
        )
