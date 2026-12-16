"""Detached background entrypoint for `python -m praxis.runtime.daemon_entry`."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from praxis.channels.router import ChannelRouter
from praxis.chat import ChatEngine
from praxis.config import (
    approvals_path_for,
    backends_dir_for,
    blobs_dir_for,
    daemon_log_path_for,
    decision_boundary_path_for,
    decisions_path_for,
    distill_queue_path_for,
    env_path_for,
    host_scripts_path_for,
    inbox_dir_for,
    leases_path_for,
    load_config,
    models_path_for,
    paused_tasks_path_for,
    resolve_praxis_home,
    roles_dir_for,
    skills_dir_for,
    sources_path_for,
    sources_state_path_for,
    spaces_path_for,
    state_path_for,
    telemetry_runs_path_for,
)
from praxis.decisions import (
    DecisionBoundaryStore,
    DecisionExecutor,
    DecisionRecommender,
    DecisionStore,
)
from praxis.gatekeeper.approvals import ActionExecutor, ApprovalQueue, RejectHook
from praxis.gatekeeper.leases import CapabilityLeaseStore
from praxis.gatekeeper.skill_patcher import apply_skill_patch
from praxis.gatekeeper.wiki_patcher import apply_patch_payload
from praxis.memory.distiller import Distiller
from praxis.memory.projector import Projector
from praxis.memory.skill_curator import SkillCurator
from praxis.models import ModelRegistryStore, ModelRouter, SecretResolver
from praxis.runtime.daemon import PraxisDaemon
from praxis.schemas.approval import (
    ActionType,
    ApprovalTicket,
    BudgetExtendActionPayload,
    HostCmdActionPayload,
    JitEscalateActionPayload,
    SkillPatchActionPayload,
    WikiPatchActionPayload,
)
from praxis.schemas.telemetry import TelemetryStore
from praxis.sources import SourcePipeline, SourceStateStore, load_sources_config
from praxis.storage.blobs import BlobStore
from praxis.storage.host_security import load_or_create_integrity_key
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.registry import BackendRegistry
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import HostGatedSandbox, execute_host_cmd_payload
from praxis.workers.spaces import load_spaces_config


def build_daemon_for_home(
    *,
    home: Path | None = None,
    scheduler_enabled: bool = True,
    sync_interval_sec: int | None = None,
    ipc_address: str | None = None,
) -> PraxisDaemon:
    """Assemble a complete standalone PraxisDaemon instance for `home`."""
    resolved_home = resolve_praxis_home(home)
    cfg = load_config(resolved_home)
    tz = cfg.timezone.zoneinfo()

    log_store = LogStore(cfg.paths.log_dir, tz, deny_patterns=cfg.guard.deny_patterns)
    index_db = IndexDB(cfg.paths.log_dir, half_life_days=cfg.search.half_life_days)
    wiki_reader = WikiReader(cfg.paths.wiki_dir)
    state_store = StateStore(
        state_path_for(resolved_home), distill_queue_path_for(resolved_home)
    )

    mstore = ModelRegistryStore(models_path_for(resolved_home))
    mrouter = ModelRouter(
        registry=mstore.load(legacy_default=cfg.llm.default),
        secret_resolver=SecretResolver(env_file=env_path_for(resolved_home)),
        store=mstore,
        legacy_default=cfg.llm.default,
    )

    integrity_key = load_or_create_integrity_key(resolved_home)
    lease_store = CapabilityLeaseStore(
        leases_path_for(resolved_home),
        approvals_path=approvals_path_for(resolved_home),
        hmac_key=integrity_key,
    )
    checkpoint_store = CheckpointStore(paused_tasks_path_for(resolved_home))

    from datetime import datetime

    def _exec_wiki_patch(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, WikiPatchActionPayload):
            raise TypeError(f"Expected WikiPatchActionPayload, got {type(payload).__name__}")
        return apply_patch_payload(cfg.paths.wiki_dir, payload)

    def _exec_skill_patch(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, SkillPatchActionPayload):
            raise TypeError(f"Expected SkillPatchActionPayload, got {type(payload).__name__}")
        return apply_skill_patch(
            resolved_home, payload, now=datetime.now(tz), approval_id=ticket.approval_id
        )

    def _exec_host_cmd(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, HostCmdActionPayload):
            raise TypeError(f"Expected HostCmdActionPayload, got {type(payload).__name__}")
        return execute_host_cmd_payload(
            payload, host_scripts_path=host_scripts_path_for(resolved_home)
        )

    def _exec_budget_extend(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, BudgetExtendActionPayload):
            raise TypeError(f"Expected BudgetExtendActionPayload, got {type(payload).__name__}")
        updated = checkpoint_store.apply_budget_extension(
            payload.task_id,
            add_soft_sec=payload.add_soft_sec,
            new_hard_ceiling_usd=payload.new_hard_ceiling_usd,
        )
        return (
            f"task={payload.task_id} extended to "
            f"soft_pause={updated.invocation.budget.soft_pause_sec}s"
        )

    def _exec_jit_escalate(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, JitEscalateActionPayload):
            raise TypeError(f"Expected JitEscalateActionPayload, got {type(payload).__name__}")
        lease = lease_store.grant(
            task_id=payload.task_id,
            capability=payload.requested_capability,
            approval_id=ticket.approval_id,
            duration_sec=payload.duration_sec,
            now=datetime.now(tz),
            target_skills=payload.target_skills,
        )
        checkpoint_store.mark_resumable(payload.task_id)
        return f"lease={lease.lease_id} cap={lease.capability}"

    def _on_reject_paused(ticket: ApprovalTicket) -> None:
        if ticket.task_id:
            checkpoint_store.remove(ticket.task_id)

    executors: dict[ActionType, ActionExecutor] = {
        "wiki_apply_patch": _exec_wiki_patch,
        "skill_apply_patch": _exec_skill_patch,
        "host_cmd": _exec_host_cmd,
        "budget_extend": _exec_budget_extend,
        "jit_escalate": _exec_jit_escalate,
    }
    reject_hooks: dict[ActionType, RejectHook] = {
        "budget_extend": _on_reject_paused,
        "jit_escalate": _on_reject_paused,
    }
    approval_queue = ApprovalQueue(
        approvals_path=approvals_path_for(resolved_home),
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        default_ttl_hours=cfg.gatekeeper.default_approval_ttl_hours,
        executors=executors,
        reject_hooks=reject_hooks,
        hmac_key=integrity_key,
    )
    host_sandbox = HostGatedSandbox(
        host_scripts_path=host_scripts_path_for(resolved_home),
        approval_queue=approval_queue,
    )
    projector = Projector(cfg, log_store, state_store, mrouter.for_role("projector"))
    telemetry_store = TelemetryStore(telemetry_runs_path_for(resolved_home))
    worker_runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=approval_queue,
        telemetry_store=telemetry_store,
        llm_client=mrouter.for_role("worker"),
        projector=projector,
        roles_dir=roles_dir_for(resolved_home),
        skills_dir=skills_dir_for(resolved_home),
        lease_store=lease_store,
        checkpoint_store=checkpoint_store,
        backend_registry=BackendRegistry(
            backends_dir=backends_dir_for(resolved_home),
            backends_config=cfg.workers.backends,
        ),
        spaces_config=load_spaces_config(spaces_path_for(resolved_home)),
        host_sandbox=host_sandbox,
    )
    distiller = Distiller(
        config=cfg,
        log_store=log_store,
        state_store=state_store,
        wiki_reader=wiki_reader,
        approval_queue=approval_queue,
        llm_client=mrouter.for_role("distiller"),
    )
    skill_curator = SkillCurator(
        config=cfg,
        home=resolved_home,
        log_store=log_store,
        telemetry_store=telemetry_store,
        approval_queue=approval_queue,
        llm_client=mrouter.for_role("curator"),
    )
    source_pipeline = SourcePipeline(
        sources_config=load_sources_config(sources_path_for(resolved_home)),
        state_store=SourceStateStore(sources_state_path_for(resolved_home)),
        log_store=log_store,
        index_db=index_db,
        inbox_dir=inbox_dir_for(resolved_home),
        worker_runner=worker_runner,
        llm_client=mrouter.for_role("normalizer"),
    )
    boundary_store = DecisionBoundaryStore(decision_boundary_path_for(resolved_home))
    decision_store = DecisionStore(decisions_path_for(resolved_home))
    decision_recommender = DecisionRecommender(
        config=cfg,
        home=resolved_home,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        boundary_store=boundary_store,
        decision_store=decision_store,
        llm_client=mrouter.for_role("recommender"),
        checkpoint_store=checkpoint_store,
    )
    decision_executor = DecisionExecutor(
        config=cfg,
        home=resolved_home,
        log_store=log_store,
        index_db=index_db,
        decision_store=decision_store,
        boundary_store=boundary_store,
    )
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=mrouter.for_role("chat"),
        model_router=mrouter,
        projector=projector,
        approval_queue=approval_queue,
        distiller=distiller,
        skill_curator=skill_curator,
        source_pipeline=source_pipeline,
        decision_recommender=decision_recommender,
        decision_executor=decision_executor,
        worker_runner=worker_runner,
        host_sandbox=host_sandbox,
    )
    blob_store = BlobStore(blobs_dir_for(resolved_home))
    router = ChannelRouter(engine=engine, blob_store=blob_store, home=resolved_home)
    return PraxisDaemon(
        home=resolved_home,
        config=cfg,
        router=router,
        scheduler_enabled=scheduler_enabled,
        sync_interval_sec=sync_interval_sec,
        ipc_address=ipc_address,
    )


def _configure_logging(log_file: Path, *, foreground: bool = False) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
    ]
    if foreground:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Praxis persistent Kernel Daemon")
    parser.add_argument("--home", type=Path, default=None)
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--sync-interval", type=int, default=None)
    parser.add_argument("--foreground", action="store_true")
    args = parser.parse_args(argv)

    resolved_home = resolve_praxis_home(args.home)
    _configure_logging(daemon_log_path_for(resolved_home), foreground=bool(args.foreground))

    daemon = build_daemon_for_home(
        home=resolved_home,
        scheduler_enabled=not bool(args.no_scheduler),
        sync_interval_sec=args.sync_interval,
    )
    asyncio.run(daemon.serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
