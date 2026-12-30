"""Thin Typer CLI entrypoint for Praxis (exit codes: 0 ok, 2 config/arg, 3 guard, 4 LLM)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
import sys
import time
import webbrowser
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table

from praxis.archmap import (
    DEFAULT_MAP_HTML_REL,
    detect_repo_root,
    scan_and_validate_architecture,
    write_architecture_html,
)
from praxis.channels import ChannelRouter, CliChannel, RemoteBridgeChannel
from praxis.channels.router import resolve_unique_prefix
from praxis.chat import (
    ChatEngine,
    print_approvals_table,
    print_distill_result,
    print_ticket_detail,
)
from praxis.config import (
    PraxisConfig,
    approvals_path_for,
    backends_dir_for,
    blobs_dir_for,
    config_path_for,
    daemon_log_path_for,
    decision_boundary_path_for,
    decisions_path_for,
    distill_queue_path_for,
    env_path_for,
    host_scripts_path_for,
    inbox_dir_for,
    leases_path_for,
    load_config,
    mobile_dir_for,
    models_path_for,
    paused_tasks_path_for,
    render_default_config_toml,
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
from praxis.errors import (
    ConfigError,
    LLMProjectionError,
    PraxisError,
    SensitiveDataBlockedError,
)
from praxis.gatekeeper.approvals import ActionExecutor, ApprovalQueue, RejectHook
from praxis.gatekeeper.leases import CapabilityLeaseStore
from praxis.gatekeeper.policy import TaintContext
from praxis.gatekeeper.skill_patcher import (
    apply_skill_patch,
    list_skill_ledger,
    restore_archived_skill,
    rollback_skill_entry,
    set_skill_flags,
)
from praxis.gatekeeper.wiki_patcher import apply_patch_payload
from praxis.memory.distiller import Distiller
from praxis.memory.projector import Projector
from praxis.memory.skill_curator import SkillCurator
from praxis.mobile import MobileDeviceStore, MobileE2EEGateway, b64u_encode
from praxis.models import (
    ModelRegistryStore,
    ModelRouter,
    SecretResolver,
    discover_local_models,
    render_default_models_toml,
)
from praxis.runtime import (
    DaemonCliClient,
    DaemonClient,
    format_uptime,
    inspect_daemon_status,
    spawn_daemon_background,
    stop_running_daemon,
)
from praxis.runtime.daemon_entry import build_daemon_for_home
from praxis.schemas.approval import (
    ActionType,
    ApprovalTicket,
    BudgetExtendActionPayload,
    HostCmdActionPayload,
    JitEscalateActionPayload,
    SkillPatchActionPayload,
    WikiPatchActionPayload,
)
from praxis.schemas.log import (
    ExternalEventPayload,
    HumanNotePayload,
    LogEvent,
    TrustLevel,
    extract_searchable_text,
)
from praxis.schemas.model import (
    ALL_MODEL_ROLES,
    JsonMode,
    MaxTokensParam,
    ModelProfile,
    ModelProviderKind,
    ModelRole,
)
from praxis.schemas.signal import (
    AttachmentRef,
    Signal,
    SignalCategory,
    derive_signal_external_id,
)
from praxis.schemas.telemetry import TelemetryStore
from praxis.schemas.worker import SandboxProfile, SizeTier, WorkerBudget, WorkerInvocation
from praxis.sources import (
    SourcePipeline,
    SourceStateStore,
    load_sources_config,
    render_default_sources_toml,
)
from praxis.storage.atomic import atomic_write_text
from praxis.storage.blobs import BlobStore
from praxis.storage.host_security import load_or_create_integrity_key
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore, dump_state_yaml
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.bottlenecks import analyze_bottlenecks
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.dispatcher import dispatch_plan_to_invocation
from praxis.workers.registry import BackendRegistry
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import HostGatedSandbox, clean_worktrees, execute_host_cmd_payload
from praxis.workers.skills import (
    list_archived_skills,
    list_available_roles,
    list_available_skills,
    seed_builtin_roles_and_skills,
)
from praxis.workers.spaces import load_spaces_config
from praxis.workers.worktree_ops import (
    diff_worktree,
    get_worktree_info,
    list_worktrees,
    merge_worktree,
)

app = typer.Typer(
    name="praxis",
    help="Praxis — Personal Agent micro-kernel.",
    no_args_is_help=False,
)
index_app = typer.Typer(help="Manage disposable derived SQLite FTS5 index.")
worktree_app = typer.Typer(help="Manage isolated Praxis worker git worktrees.")
backend_app = typer.Typer(help="Manage registered external worker backends and manifests.")
skill_app = typer.Typer(help="Manage scoped Skills, Curator evolution, pin/lock, and rollback.")
source_app = typer.Typer(help="Manage pluggable input Sources and sync state.")
boundary_app = typer.Typer(help="Inspect and tune dynamic DecisionBoundary & focus mode.")
bridge_app = typer.Typer(help="Run JSONL RemoteBridgeChannel for heterogeneous remote relays.")
model_app = typer.Typer(help="Manage pluggable LLM model profiles, routing, and local discovery.")
device_app = typer.Typer(help="Manage E2EE paired mobile devices (PWA / Android App).")
gateway_app = typer.Typer(help="Run outbound E2EE Mobile Gateway to your stateless Rust Relay.")
secret_app = typer.Typer(help="Manage encrypted host API secrets (Windows DPAPI vault).")
app.add_typer(index_app, name="index")
app.add_typer(worktree_app, name="worktree")
app.add_typer(backend_app, name="backend")
app.add_typer(skill_app, name="skill")
app.add_typer(source_app, name="source")
app.add_typer(boundary_app, name="boundary")
app.add_typer(bridge_app, name="bridge")
app.add_typer(model_app, name="model")
app.add_typer(device_app, name="device")
app.add_typer(gateway_app, name="gateway")
app.add_typer(secret_app, name="secret")

console = Console()


def _build_runtime(
    home: Path | None = None,
) -> tuple[Path, PraxisConfig, LogStore, IndexDB, WikiReader, StateStore]:
    resolved_home = resolve_praxis_home(home)
    cfg = load_config(resolved_home)
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(cfg.paths.log_dir, tz, deny_patterns=cfg.guard.deny_patterns)
    index_db = IndexDB(cfg.paths.log_dir, half_life_days=cfg.search.half_life_days)
    wiki_reader = WikiReader(cfg.paths.wiki_dir)
    state_store = StateStore(state_path_for(resolved_home), distill_queue_path_for(resolved_home))
    return resolved_home, cfg, log_store, index_db, wiki_reader, state_store


def _build_model_router(home: Path, cfg: PraxisConfig) -> ModelRouter:
    store = ModelRegistryStore(models_path_for(home))
    registry = store.load(legacy_default=cfg.llm.default)
    secrets = SecretResolver(env_file=env_path_for(home))
    return ModelRouter(
        registry=registry,
        secret_resolver=secrets,
        store=store,
        legacy_default=cfg.llm.default,
    )


def _handle_error(exc: Exception) -> None:
    if isinstance(exc, SensitiveDataBlockedError):
        console.print(f"[bold red]Blocked:[/bold red] {exc}")
        raise typer.Exit(code=3) from exc
    if isinstance(exc, LLMProjectionError):
        console.print(f"[bold red]LLM Error:[/bold red] {exc}")
        raise typer.Exit(code=4) from exc
    if isinstance(exc, (ConfigError, PraxisError, ValueError)):
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc
    raise exc


def _build_approval_queue(
    home: Path,
    cfg: PraxisConfig,
    log_store: LogStore,
    index_db: IndexDB,
    state_store: StateStore,
) -> ApprovalQueue:
    integrity_key = load_or_create_integrity_key(home)
    lease_store = CapabilityLeaseStore(
        leases_path_for(home),
        approvals_path=approvals_path_for(home),
        hmac_key=integrity_key,
    )
    checkpoint_store = CheckpointStore(paused_tasks_path_for(home))
    tz = cfg.timezone.zoneinfo()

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
            home,
            payload,
            now=datetime.now(tz),
            approval_id=ticket.approval_id,
        )

    def _exec_host_cmd(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, HostCmdActionPayload):
            raise TypeError(f"Expected HostCmdActionPayload, got {type(payload).__name__}")
        return execute_host_cmd_payload(payload, host_scripts_path=host_scripts_path_for(home))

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
            f"soft_pause={updated.invocation.budget.soft_pause_sec}s "
            f"(run `praxis resume {payload.task_id}`)"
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
        skills_note = (
            f" skills={payload.target_skills}" if payload.target_skills else ""
        )
        return (
            f"lease={lease.lease_id} cap={lease.capability}{skills_note} "
            f"expires={lease.expires_at.isoformat(timespec='seconds')}"
        )

    def _on_reject_paused_task(ticket: ApprovalTicket) -> None:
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
        "budget_extend": _on_reject_paused_task,
        "jit_escalate": _on_reject_paused_task,
    }
    return ApprovalQueue(
        approvals_path=approvals_path_for(home),
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        default_ttl_hours=cfg.gatekeeper.default_approval_ttl_hours,
        executors=executors,
        reject_hooks=reject_hooks,
        hmac_key=integrity_key,
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    attach: Annotated[
        bool,
        typer.Option("--attach", help="Require attaching to a running Praxis Kernel Daemon"),
    ] = False,
    standalone: Annotated[
        bool,
        typer.Option("--standalone", help="Run standalone local REPL without attaching to daemon"),
    ] = False,
) -> None:
    """Attach to the running Praxis Kernel Daemon (or start an interactive standalone console)."""
    if ctx.invoked_subcommand is not None:
        return
    if attach and standalone:
        console.print("[bold red]Error:[/bold red] Cannot combine --attach and --standalone.")
        raise typer.Exit(code=2)
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        if not standalone:
            dstatus = asyncio.run(inspect_daemon_status(home))
            if dstatus.running and dstatus.last_error is None:
                async def _run_attached() -> None:
                    client = await DaemonClient.connect(home)
                    cli_attached = DaemonCliClient(
                        client=client,
                        console=console,
                        blob_store=BlobStore(blobs_dir_for(home)),
                        tz_now=lambda: datetime.now(cfg.timezone.zoneinfo()),
                    )
                    await cli_attached.run_repl()

                asyncio.run(_run_attached())
                return
            if attach:
                raise ConfigError(
                    "Praxis daemon is not running. Start it first with `praxis start`."
                )
            console.print(
                "[dim]提示: Praxis 后台内核未运行，当前以独立前台会话启动"
                "（如需常驻后台与随时关闭终端不断开任务，请先执行 `praxis start`）。[/dim]"
            )
        mrouter = _build_model_router(home, cfg)
        projector = Projector(cfg, log_store, state_store, mrouter.for_role("projector"))
        approval_queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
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
            home=home,
            log_store=log_store,
            telemetry_store=TelemetryStore(telemetry_runs_path_for(home)),
            approval_queue=approval_queue,
            llm_client=mrouter.for_role("curator"),
        )
        host_sandbox = HostGatedSandbox(
            host_scripts_path=host_scripts_path_for(home),
            approval_queue=approval_queue,
        )
        worker_runner = _build_worker_runner(
            home,
            cfg,
            log_store,
            index_db,
            wiki_reader,
            state_store,
            approval_queue=approval_queue,
            host_sandbox=host_sandbox,
            model_router=mrouter,
        )
        source_pipeline = SourcePipeline(
            sources_config=load_sources_config(sources_path_for(home)),
            state_store=SourceStateStore(sources_state_path_for(home)),
            log_store=log_store,
            index_db=index_db,
            inbox_dir=inbox_dir_for(home),
            worker_runner=worker_runner,
            llm_client=mrouter.for_role("normalizer"),
        )
        boundary_store = DecisionBoundaryStore(decision_boundary_path_for(home))
        decision_store = DecisionStore(decisions_path_for(home))
        decision_recommender = DecisionRecommender(
            config=cfg,
            home=home,
            log_store=log_store,
            index_db=index_db,
            wiki_reader=wiki_reader,
            state_store=state_store,
            boundary_store=boundary_store,
            decision_store=decision_store,
            llm_client=mrouter.for_role("recommender"),
            checkpoint_store=CheckpointStore(paused_tasks_path_for(home)),
        )
        decision_executor = DecisionExecutor(
            config=cfg,
            home=home,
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
        blob_store = BlobStore(blobs_dir_for(home))
        router = ChannelRouter(engine=engine, blob_store=blob_store, home=home)
        cli_channel = CliChannel(router=router, console=console, blob_store=blob_store)
        asyncio.run(cli_channel.run_repl())
    except Exception as exc:
        _handle_error(exc)


@app.command()
def init(
    wiki_dir: Annotated[Path, typer.Option("--wiki-dir")] = Path("E:/Wiki-Base/PersonalWiki"),
    log_dir: Annotated[Path, typer.Option("--log-dir")] = Path("E:/Wiki-Base/PersonalLog"),
) -> None:
    """Initialize ~/.praxis/config.toml, active-state.yaml, and PersonalLog repository."""
    try:
        home = resolve_praxis_home()
        home.mkdir(parents=True, exist_ok=True)
        cfg_file = config_path_for(home)
        if not cfg_file.exists():
            atomic_write_text(cfg_file, render_default_config_toml(wiki_dir, log_dir))
            console.print(f"[green]Created config:[/green] {cfg_file}")
        else:
            console.print(f"[dim]Config already exists:[/dim] {cfg_file}")

        cfg = load_config(home)
        tz = cfg.timezone.zoneinfo()
        now = datetime.now(tz)

        log_store = LogStore(cfg.paths.log_dir, tz, deny_patterns=cfg.guard.deny_patterns)
        log_store.ensure_dirs()

        log_gitignore = cfg.paths.log_dir / ".gitignore"
        if not log_gitignore.exists():
            atomic_write_text(log_gitignore, ".cache/\n*.sqlite*\n.DS_Store\nThumbs.db\n")

        if not (cfg.paths.log_dir / ".git").exists():
            subprocess.run(
                ["git", "-C", str(cfg.paths.log_dir), "init"],
                check=False,
                capture_output=True,
                text=True,
            )
            console.print(f"[green]Initialized Git repo:[/green] {cfg.paths.log_dir}")

        state_store = StateStore(state_path_for(home), distill_queue_path_for(home))
        if not state_store.state_path.exists():
            initial_state = state_store.load_state(now=now)
            state_store.save_state(initial_state)
            console.print(f"[green]Created L1 state:[/green] {state_store.state_path}")

        roles_dir = roles_dir_for(home)
        skills_dir = skills_dir_for(home)
        seed_builtin_roles_and_skills(roles_dir, skills_dir)
        console.print(f"[green]Initialized roles & skills:[/green] {roles_dir} | {skills_dir}")

        sources_file = sources_path_for(home)
        if not sources_file.exists():
            atomic_write_text(sources_file, render_default_sources_toml())
            console.print(f"[green]Created sources template:[/green] {sources_file}")
        models_file = models_path_for(home)
        if not models_file.exists():
            atomic_write_text(models_file, render_default_models_toml())
            console.print(f"[green]Created models registry:[/green] {models_file}")
        inbox_dir = inbox_dir_for(home)
        inbox_dir.mkdir(parents=True, exist_ok=True)
        blobs_dir = blobs_dir_for(home)
        blobs_dir.mkdir(parents=True, exist_ok=True)
        console.print(f"[green]Initialized inbox & blobs:[/green] {inbox_dir} | {blobs_dir}")
        console.print(
            "[dim]Next: run `praxis model discover --register` for local Ollama/LM Studio, "
            "or `praxis model add ...` (API keys may go in env or ~/.praxis/.env).[/dim]"
        )
    except Exception as exc:
        _handle_error(exc)


@app.command()
def log(
    text: Annotated[str, typer.Argument(help="Semantic note text to append to PersonalLog")],
    force: Annotated[bool, typer.Option("--force", help="Bypass guard redaction patterns")] = False,
) -> None:
    """Append a human_note event to PersonalLog WAL and update FTS5 index."""
    try:
        _, cfg, log_store, index_db, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        event = LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="human_note",
            trust="owner",
            payload=HumanNotePayload(text=text),
        )
        shard = log_store.append(event, force=force)
        index_db.upsert(event)
        console.print(f"[green]{event.id}[/green] -> {shard.name}")
    except Exception as exc:
        _handle_error(exc)


@index_app.command("rebuild")
def index_rebuild() -> None:
    """Drop and fully rebuild PersonalLog/.cache/index.sqlite from JSONL shards."""
    try:
        _, _, log_store, index_db, _, _ = _build_runtime()
        count = index_db.rebuild(log_store)
        console.print(f"[green]Rebuilt FTS5 index:[/green] {count} events indexed.")
    except Exception as exc:
        _handle_error(exc)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query (Chinese/English supported)")],
    days: Annotated[int | None, typer.Option("--days")] = 30,
    trust: Annotated[TrustLevel | None, typer.Option("--trust")] = None,
    limit: Annotated[int, typer.Option("--limit")] = 10,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Search PersonalLog via trigram FTS5 with time decay and trust weighting."""
    try:
        _, cfg, log_store, index_db, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        hits = index_db.search(
            query,
            log_store=log_store,
            now=now,
            days=days,
            trust=trust,
            limit=limit,
        )
        if as_json:
            console.print(
                json.dumps([h.model_dump(mode="json") for h in hits], ensure_ascii=False, indent=2)
            )
            return

        if not hits:
            console.print("[dim]No matching events found.[/dim]")
            return

        table = Table(title=f"Search: {query}")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Time", no_wrap=True)
        table.add_column("Trust", no_wrap=True)
        table.add_column("Score", justify="right", no_wrap=True)
        table.add_column("Content")
        for h in hits:
            excerpt = extract_searchable_text(h.event).replace("\n", " ")[:120]
            table.add_row(
                h.event.id,
                h.event.ts.strftime("%Y-%m-%d %H:%M"),
                h.event.trust,
                f"{h.score:.3f}",
                excerpt,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@app.command()
def project(
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    max_batches: Annotated[int, typer.Option("--max-batches")] = 5,
) -> None:
    """Incrementally project unconsumed PersonalLog events into L1 active-state.yaml."""
    try:
        home, cfg, log_store, _, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = _build_model_router(home, cfg).for_role("projector")
        projector = Projector(cfg, log_store, state_store, llm)
        summary = asyncio.run(
            projector.project_incremental(now=now, dry_run=dry_run, max_batches=max_batches)
        )
        prefix = "[yellow][DRY RUN][/yellow] " if dry_run else ""
        console.print(
            f"{prefix}batches={summary.batches_processed} "
            f"events={summary.events_consumed} "
            f"applied={summary.applied_ops} "
            f"rejected={summary.rejected_ops} "
            f"skipped={summary.skipped_events} "
            f"distill_new={summary.new_distill_candidates}"
        )
        for warn in summary.warnings:
            console.print(f"[yellow]Warning:[/yellow] {warn}")
    except Exception as exc:
        _handle_error(exc)


@app.command("rebuild-l1")
def rebuild_l1(
    days: Annotated[int, typer.Option("--days")] = 14,
    apply: Annotated[bool, typer.Option("--apply")] = False,
) -> None:
    """Slow-track full replay of recent PersonalLog to recalibrate L1 active-state."""
    try:
        home, cfg, log_store, _, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = _build_model_router(home, cfg).for_role("projector")
        projector = Projector(cfg, log_store, state_store, llm)
        res = asyncio.run(projector.rebuild_l1(now=now, days=days, apply=apply))
        console.print(
            f"Replayed {res.events_replayed} events from last {days}d | "
            f"diffs={len(res.diffs)} | applied={res.applied}"
        )
        color_map = {"added": "green", "removed": "red", "modified": "yellow"}
        for d in res.diffs:
            color = color_map.get(d.change, "white")
            console.print(f"[{color}]{d.change.upper()}[/{color}] {d.slot}.{d.item_id}: {d.detail}")
    except Exception as exc:
        _handle_error(exc)


@app.command()
def status(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Display current L1 active state, cursor lag, and character budget usage."""
    try:
        home, cfg, log_store, _, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        state = state_store.load_state(now=now)
        backlog = log_store.count_after(state.last_log_cursor)
        yaml_len = len(dump_state_yaml(state))
        budget = cfg.l1.warn_char_budget
        daemon_st = asyncio.run(inspect_daemon_status(home))
        active_model_str = (
            daemon_st.active_model
            if (daemon_st.running and daemon_st.active_model)
            else _build_model_router(home, cfg).active_summary()
        )

        if as_json:
            payload = {
                "daemon": daemon_st.model_dump(mode="json"),
                "state": state.model_dump(mode="json"),
                "unprojected_backlog": backlog,
                "yaml_chars": yaml_len,
                "warn_char_budget": budget,
                "active_model": active_model_str,
            }
            typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
            return

        if daemon_st.running:
            last_sync_s = (
                daemon_st.last_sync_at.strftime("%H:%M:%S")
                if daemon_st.last_sync_at is not None
                else "-"
            )
            console.print(
                f"[bold green]Daemon:[/bold green] RUNNING (pid={daemon_st.pid}, "
                f"uptime={format_uptime(daemon_st.uptime_sec)}, "
                f"clients={daemon_st.connected_clients}, "
                f"workers={len(daemon_st.running_workers)}, "
                f"last_sync={last_sync_s})  |  [dim]{escape_markup(daemon_st.ipc_address)}[/dim]"
            )
        else:
            console.print(
                "[bold yellow]Daemon:[/bold yellow] STOPPED  "
                "[dim](run `praxis start` to launch persistent background kernel)[/dim]"
            )

        console.print(
            f"[bold]Model:[/bold] {escape_markup(active_model_str)}  |  "
            f"[bold]Cursor:[/bold] {state.last_log_cursor or 'None'}  |  "
            f"[bold]Backlog:[/bold] {backlog}  |  "
            f"[bold]Size:[/bold] {yaml_len}/{budget} chars"
        )
        sections: list[tuple[str, list[str]]] = [
            (
                "Active Threads",
                [
                    f"[{t.status}] {t.id} — {t.title}: {t.state} (next: {t.next_action})"
                    for t in state.active_threads
                ],
            ),
            (
                "Pending Loops",
                [
                    f"{lp.id} — {lp.waiting_for} (check_after: {lp.check_after})"
                    for lp in state.pending_loops
                ],
            ),
            (
                "Transient Constraints",
                [
                    f"{c.id} — {c.content} (expires: {c.expires_at}, trust={c.trust})"
                    for c in state.transient_constraints
                ],
            ),
            (
                "Open Questions",
                [
                    f"{q.id} — {q.question} (touched: {q.last_touched})"
                    for q in state.open_questions
                ],
            ),
        ]
        for label, rows in sections:
            console.print(f"\n[bold cyan]{label} ({len(rows)})[/bold cyan]")
            if not rows:
                console.print("  [dim](empty)[/dim]")
            else:
                for line in rows:
                    console.print(f"  - {line}")
    except Exception as exc:
        _handle_error(exc)


@app.command()
def distill(
    days: Annotated[int | None, typer.Option("--days")] = None,
) -> None:
    """Run two-stage offline L2 -> L3 distillation into ApprovalQueue (never mutates Wiki)."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        mrouter = _build_model_router(home, cfg)
        approval_queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        distiller = Distiller(
            config=cfg,
            log_store=log_store,
            state_store=state_store,
            wiki_reader=wiki_reader,
            approval_queue=approval_queue,
            llm_client=mrouter.for_role("distiller"),
        )
        res = asyncio.run(distiller.run_distill(now=now, days=days))
        print_distill_result(console, res, now=now)

        # Deterministic weekly Top-N worker bottleneck report (0 LLM cost)
        lookback = days if days is not None else cfg.distiller.lookback_days
        telemetry_store = TelemetryStore(telemetry_runs_path_for(home))
        report = analyze_bottlenecks(
            telemetry_store=telemetry_store,
            log_store=log_store,
            now=now,
            days=lookback,
            small_soft_pause_sec=cfg.workers.soft_pause_sec.S,
        )
        if report.total_runs > 0:
            console.print(
                f"\n[bold cyan]Worker Bottleneck Diagnostics "
                f"(last {lookback}d, total={report.total_runs})[/bold cyan]"
            )
            if report.top_by_active_sec:
                console.print("  [bold]Top Slowest (active_sec):[/bold]")
                for e in report.top_by_active_sec:
                    console.print(
                        f"    - {e.task_id} [{e.backend}/{e.est_tier}] "
                        f"{e.active_sec:.1f}s \\${e.cost_usd:.2f} ({e.outcome}) {e.summary}"
                    )
            if report.top_by_cost_usd:
                console.print("  [bold]Top Most Expensive (cost_usd):[/bold]")
                for e in report.top_by_cost_usd:
                    console.print(
                        f"    - {e.task_id} [{e.backend}/{e.est_tier}] "
                        f"\\${e.cost_usd:.4f} {e.active_sec:.1f}s ({e.outcome}) {e.summary}"
                    )
            if report.small_tier_overruns:
                console.print("  [bold yellow]S-Tier Overruns:[/bold yellow]")
                for e in report.small_tier_overruns:
                    console.print(
                        f"    - {e.task_id} [{e.backend}] {e.active_sec:.1f}s "
                        f"> {cfg.workers.soft_pause_sec.S}s | {e.summary}"
                    )
            if report.aborted_loops:
                console.print("  [bold red]Aborted Loops:[/bold red]")
                for e in report.aborted_loops:
                    console.print(
                        f"    - {e.task_id} [{e.backend}] {e.active_sec:.1f}s | {e.summary}"
                    )

        # Periodic version-gated external backend capability verification (0 reprobe if unchanged)
        registry = BackendRegistry(
            backends_dir=backends_dir_for(home),
            backends_config=cfg.workers.backends,
        )
        verify_results = registry.verify_all(now=now, force=False)
        for vr in verify_results:
            if vr.probe_error:
                console.print(
                    f"[yellow]Backend verify warning ({vr.backend}):[/yellow] {vr.probe_error} "
                    "(previous manifest preserved)"
                )
            elif vr.reprobed:
                console.print(
                    f"[cyan]Backend manifest updated ({vr.backend}):[/cyan] "
                    f"v{vr.previous_version or '?'} -> v{vr.current_version or '?'} | "
                    f"+{len(vr.added_skills)} / -{len(vr.removed_skills)} skills"
                )
                if vr.new_high_risk_skills:
                    console.print(
                        f"  [bold yellow]New high-risk/unknown skills:[/bold yellow] "
                        f"{', '.join(vr.new_high_risk_skills)} (default denied by policy)"
                    )

        # Hermes Curator offline skill retirement + guarded >=2-signal emergence
        curator = SkillCurator(
            config=cfg,
            home=home,
            log_store=log_store,
            telemetry_store=telemetry_store,
            approval_queue=approval_queue,
            llm_client=mrouter.for_role("curator"),
        )
        curate_res = asyncio.run(
            curator.curate(now=now, days=lookback, run_emergence_llm=True)
        )
        for entry in [*curate_res.auto_archived, *curate_res.auto_learned]:
            console.print(
                f"[green][Auto Skill {entry.action}][/green] {entry.skill_name} "
                f"({entry.note}) [dim]rollback: praxis skill rollback {entry.entry_id}[/dim]"
            )
        if curate_res.tickets_created:
            print_approvals_table(
                console,
                curate_res.tickets_created,
                now=now,
                title="Enqueued Skill Curator Tier-2 Proposals",
            )
        for warn in curate_res.warnings:
            console.print(f"[yellow]Curator warning:[/yellow] {warn}")
    except Exception as exc:
        _handle_error(exc)


@app.command()
def approvals(
    target: Annotated[
        str | None,
        typer.Argument(help="Omit or 'list' to show pending; pass an approval_id to inspect diff"),
    ] = None,
    show_all: Annotated[
        bool,
        typer.Option("--all", help="Include decided/expired tickets"),
    ] = False,
) -> None:
    """List pending approval tickets or inspect a specific ticket's full preview."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        if target is None or target == "list":
            tickets = queue.load_all() if show_all else queue.list_pending(now=now)
            title = "All Approval Tickets" if show_all else "Pending Approvals"
            print_approvals_table(console, tickets, now=now, title=title)
            return
        ticket = queue.get(target)
        print_ticket_detail(console, ticket)
    except Exception as exc:
        _handle_error(exc)


@app.command()
def revise(
    approval_id: Annotated[str, typer.Argument(help="26-char ULID of pending wiki/skill ticket")],
    instruction: Annotated[str, typer.Argument(help="Owner revision instruction for the Agent")],
) -> None:
    """Ask the Agent to revise a pending wiki or skill draft per your instruction."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        mrouter = _build_model_router(home, cfg)
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        target_ticket = queue.get(approval_id)
        if target_ticket.action_type == "skill_apply_patch":
            curator = SkillCurator(
                config=cfg,
                home=home,
                log_store=log_store,
                telemetry_store=TelemetryStore(telemetry_runs_path_for(home)),
                approval_queue=queue,
                llm_client=mrouter.for_role("curator"),
            )
            new_ticket = asyncio.run(
                curator.revise_ticket(approval_id, instruction=instruction, now=now)
            )
            if new_ticket is None:
                console.print(
                    f"[yellow]Dropped skill draft[/yellow] (old ticket {approval_id} superseded)"
                )
                return
            console.print(
                f"[green]Revised skill draft[/green] (old ticket {approval_id} superseded)"
            )
            print_ticket_detail(console, new_ticket)
            return

        distiller = Distiller(
            config=cfg,
            log_store=log_store,
            state_store=state_store,
            wiki_reader=wiki_reader,
            approval_queue=queue,
            llm_client=mrouter.for_role("distiller"),
        )
        res = asyncio.run(distiller.revise_ticket(approval_id, instruction=instruction, now=now))
        console.print(f"[green]Revised[/green] (old ticket {approval_id} superseded)")
        print_distill_result(console, res, now=now)
        for new_ticket in res.tickets_created:
            print_ticket_detail(console, new_ticket)
    except Exception as exc:
        _handle_error(exc)


def _format_approval_payload_summary(ticket: ApprovalTicket) -> str:
    """Render exact executable payload details before approval to prevent TOCTOU blind-signing."""
    p = ticket.action_payload
    if isinstance(p, HostCmdActionPayload):
        return f"script={p.script_name}\nargv={p.resolved_argv!r}\ncwd={p.cwd}"
    if isinstance(p, WikiPatchActionPayload):
        files = ", ".join(f"{op.op}:{op.rel_path}" for op in p.patches[:8])
        return f"commit={p.commit_message!r}\npatches({len(p.patches)}): {files}"
    if isinstance(p, SkillPatchActionPayload):
        ops = ", ".join(f"{op.op}:{op.target_rel_path}" for op in p.ops[:8])
        return f"skill={p.skill_name} scope={p.scope}\nops({len(p.ops)}): {ops}"
    if isinstance(p, JitEscalateActionPayload):
        skills = f" skills={p.target_skills}" if p.target_skills else ""
        return (
            f"task={p.task_id} capability={p.requested_capability}{skills} "
            f"duration={p.duration_sec}s\njustification={p.justification}"
        )
    if isinstance(p, BudgetExtendActionPayload):
        return (
            f"task={p.task_id} add_soft_sec={p.add_soft_sec}s "
            f"new_hard_ceiling_usd={p.new_hard_ceiling_usd}"
        )
    return json.dumps(p.model_dump(mode="json"), ensure_ascii=False)[:600]


@app.command()
def approve(
    approval_id: Annotated[str, typer.Argument(help="26-char ULID of pending approval ticket")],
    note: Annotated[str | None, typer.Option("--note", help="Optional decision note")] = None,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip interactive confirmation prompt"),
    ] = False,
) -> None:
    """Verify TTL, HMAC payload integrity, and re-display payload, then execute approval ticket."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        pending = queue.get(approval_id)
        payload_summary = _format_approval_payload_summary(pending)
        console.print(
            Panel.fit(
                f"[bold]Approval ID:[/bold] {escape_markup(pending.approval_id)}\n"
                f"[bold]Action:[/bold]      {escape_markup(pending.action_type)}"
                f"{'  [bold red](TAINTED)[/bold red]' if pending.tainted else ''}\n"
                f"[bold]Reason:[/bold]      {escape_markup(pending.reason)}\n"
                f"[bold]Payload:[/bold]\n{escape_markup(payload_summary)}",
                title="Approval Payload Verification",
                border_style="yellow" if pending.tainted else "cyan",
            )
        )
        if (
            not yes
            and sys.stdin.isatty()
            and not typer.confirm("Execute this exact approval payload?", default=False)
        ):
            console.print("[yellow]Approval cancelled.[/yellow]")
            return
        ticket, detail = queue.approve(approval_id, now=now, note=note)
        console.print(
            f"[green]Approved & Executed:[/green] {ticket.approval_id} "
            f"({ticket.action_type}) -> {detail}"
        )
    except Exception as exc:
        _handle_error(exc)


@app.command()
def reject(
    approval_id: Annotated[str, typer.Argument(help="26-char ULID of pending approval ticket")],
    reason: Annotated[
        str | None,
        typer.Option("--reason", help="Optional feedback logged as trust=owner into PersonalLog"),
    ] = None,
) -> None:
    """Reject a pending approval ticket (reason optional; logged as owner feedback if given)."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        ticket = queue.reject(approval_id, reason=reason, now=now)
        if reason and reason.strip():
            console.print(
                f"[yellow]Rejected:[/yellow] {ticket.approval_id} "
                f"(logged owner feedback into PersonalLog)"
            )
        else:
            console.print(f"[yellow]Dismissed:[/yellow] {ticket.approval_id}")
    except Exception as exc:
        _handle_error(exc)


def _build_worker_runner(
    home: Path,
    cfg: PraxisConfig,
    log_store: LogStore,
    index_db: IndexDB,
    wiki_reader: WikiReader,
    state_store: StateStore,
    *,
    approval_queue: ApprovalQueue | None = None,
    host_sandbox: HostGatedSandbox | None = None,
    model_router: ModelRouter | None = None,
) -> WorkerRunner:
    mrouter = model_router if model_router is not None else _build_model_router(home, cfg)
    llm = mrouter.for_role("worker")
    projector = Projector(cfg, log_store, state_store, mrouter.for_role("projector"))
    queue = (
        approval_queue
        if approval_queue is not None
        else _build_approval_queue(home, cfg, log_store, index_db, state_store)
    )
    telemetry_store = TelemetryStore(telemetry_runs_path_for(home))
    lease_store = CapabilityLeaseStore(
        leases_path_for(home),
        approvals_path=approvals_path_for(home),
        hmac_key=queue.hmac_key,
    )
    checkpoint_store = CheckpointStore(paused_tasks_path_for(home))
    backend_registry = BackendRegistry(
        backends_dir=backends_dir_for(home),
        backends_config=cfg.workers.backends,
    )
    spaces_config = load_spaces_config(spaces_path_for(home))
    resolved_host_sb = (
        host_sandbox
        if host_sandbox is not None
        else HostGatedSandbox(
            host_scripts_path=host_scripts_path_for(home),
            approval_queue=queue,
        )
    )
    return WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry_store,
        llm_client=llm,
        projector=projector,
        roles_dir=roles_dir_for(home),
        skills_dir=skills_dir_for(home),
        lease_store=lease_store,
        checkpoint_store=checkpoint_store,
        backend_registry=backend_registry,
        spaces_config=spaces_config,
        host_sandbox=resolved_host_sb,
    )


def _make_cli_jit_callback(
    queue: ApprovalQueue,
    cfg: PraxisConfig,
) -> Callable[[ApprovalTicket], Awaitable[bool]]:
    async def _prompt(ticket: ApprovalTicket) -> bool:
        print_ticket_detail(console, ticket)
        now = datetime.now(cfg.timezone.zoneinfo())
        try:
            ans = console.input(
                "[bold yellow]Approve this JIT escalation? [y/N]: [/bold yellow]"
            ).strip()
        except (EOFError, KeyboardInterrupt):
            with contextlib.suppress(Exception):
                queue.reject(ticket.approval_id, reason="Aborted interactively", now=now)
            return False
        if ans.lower() not in ("y", "yes"):
            queue.reject(ticket.approval_id, reason="Denied interactively", now=now)
            return False
        queue.approve(ticket.approval_id, now=now)
        return True

    return _prompt


@app.command("run")
def run_worker(
    backend: Annotated[str, typer.Option("--backend", help="Worker backend name")],
    spec: Annotated[str, typer.Option("--spec", help="Task specification prompt")],
    repo: Annotated[Path | None, typer.Option("--repo", help="Target Git repository path")] = None,
    space: Annotated[str | None, typer.Option("--space", help="Explicit domain space name")] = None,
    role: Annotated[str | None, typer.Option("--role", help="Optional expert role profile")] = None,
    skill: Annotated[
        list[str] | None,
        typer.Option("--skill", help="Extra authorized Praxis skill name (repeatable)"),
    ] = None,
    ext_skill: Annotated[
        list[str] | None,
        typer.Option("--ext-skill", help="Requested external worker skill (may trigger JIT)"),
    ] = None,
    tier: Annotated[SizeTier, typer.Option("--tier", help="Estimated size tier (S/M/L)")] = "M",
    sandbox: Annotated[
        SandboxProfile,
        typer.Option("--sandbox", help="Sandbox tier profile"),
    ] = "worktree_native",
) -> None:
    """Dispatch a detached headless Ephemeral Worker with automatic Exit Hook Squash Merge."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)
        budget = WorkerBudget(
            est_tier=tier,
            soft_pause_sec=cfg.workers.soft_pause_sec.for_tier(tier),
            hard_ceiling_usd=cfg.workers.hard_ceiling_usd,
            hard_ceiling_sec=cfg.workers.hard_ceiling_sec,
        )
        inv = WorkerInvocation(
            task_id=new_ulid(now),
            mode="detached",
            role_profile=role,
            extra_skills=list(skill or []),
            space=space,
            requested_external_skills=list(ext_skill or []),
            backend=backend,
            sandbox_profile=sandbox,
            target_repo=repo,
            spec=spec,
            budget=budget,
        )
        ret = asyncio.run(
            runner.run(
                inv,
                on_jit_escalate=_make_cli_jit_callback(runner.approval_queue, cfg),
            )
        )
        console.print(
            f"[bold]Task:[/bold] {ret.task_id} | [bold]Status:[/bold] {ret.status} | "
            f"[bold]Active:[/bold] {ret.active_sec:.1f}s | [bold]Trust:[/bold] {ret.trust}"
        )
        if ret.worktree_path is not None:
            console.print(f"[dim]Worktree: {ret.worktree_path}[/dim]")
        if ret.approval_id is not None:
            console.print(
                f"[yellow]Paused pending approval:[/yellow] {ret.approval_id}\n"
                f"Approve with `praxis approve {ret.approval_id}`, "
                f"then continue with `praxis resume {ret.task_id}`."
            )
        console.print(ret.summary)
    except Exception as exc:
        _handle_error(exc)


@app.command()
def resume(
    task_id: Annotated[str, typer.Argument(help="26-char ULID of a soft-paused worker task")],
) -> None:
    """Resume a soft-paused worker from its preserved worktree after budget_extend approval."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)
        ret = asyncio.run(
            runner.resume(
                task_id,
                on_jit_escalate=_make_cli_jit_callback(runner.approval_queue, cfg),
            )
        )
        if ret.status == "paused" and ret.approval_id is not None:
            console.print(
                f"[yellow]Resumed task paused again:[/yellow] {ret.task_id} | "
                f"approval={ret.approval_id} | active={ret.active_sec:.1f}s | "
                f"cost=\\${ret.cost_usd:.4f}\n"
                f"Approve with `praxis approve {ret.approval_id}`, "
                f"then continue with `praxis resume {ret.task_id}`."
            )
        else:
            console.print(
                f"[green]Resumed task finished:[/green] {ret.task_id} | status={ret.status} | "
                f"active={ret.active_sec:.1f}s | cost=\\${ret.cost_usd:.4f}"
            )
        console.print(ret.summary)
    except Exception as exc:
        _handle_error(exc)


@app.command()
def web(
    query: Annotated[str, typer.Argument(help="Public web query (no private 00-Me data exposed)")],
) -> None:
    """Dispatch an isolated web_readonly researcher sub-worker (roles/web-researcher.md)."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)
        inv = WorkerInvocation(
            task_id=new_ulid(now),
            mode="detached",
            role_profile="roles/web-researcher.md",
            backend="inhouse_subagent",
            sandbox_profile="web_readonly",
            spec=query,
            budget=WorkerBudget(
                est_tier="S",
                soft_pause_sec=cfg.workers.soft_pause_sec.S,
                hard_ceiling_usd=cfg.workers.hard_ceiling_usd,
                hard_ceiling_sec=cfg.workers.hard_ceiling_sec,
            ),
        )
        ret = asyncio.run(runner.run(inv, run_projector=False))
        console.print(
            f"[bold cyan]Web Research ({ret.task_id}, {ret.active_sec:.1f}s, "
            f"trust={ret.trust}):[/bold cyan]"
        )
        console.print(ret.summary)
    except Exception as exc:
        _handle_error(exc)


@app.command("host-run")
def host_run(
    script_name: Annotated[str, typer.Argument(help="Registered script name in host-scripts.toml")],
    arg: Annotated[
        list[str] | None,
        typer.Option("--arg", help="Key=value argument (repeatable)"),
    ] = None,
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory")] = None,
) -> None:
    """Invoke a Tier-3 host_gated whitelisted script (auto-enqueues approval when required)."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        host_sb = HostGatedSandbox(
            host_scripts_path=host_scripts_path_for(home),
            approval_queue=queue,
        )
        kv_args: dict[str, str] = {}
        for pair in arg or []:
            if "=" not in pair:
                raise ValueError(f"Invalid --arg {pair!r}: expected key=value.")
            k, v = pair.split("=", 1)
            kv_args[k] = v
        out = host_sb.invoke(
            script_name=script_name,
            args=kv_args,
            cwd=cwd or Path.cwd(),
            taint=TaintContext(),
            now=now,
        )
        if isinstance(out, ApprovalTicket):
            console.print(
                f"[yellow]Enqueued host_cmd approval:[/yellow] {out.approval_id}\n"
                f"{out.preview}\n"
                f"Run `praxis approve {out.approval_id}` to execute."
            )
            return
        console.print(f"[green]Host script succeeded:[/green] {out}")
    except Exception as exc:
        _handle_error(exc)


@app.command()
def attach(
    backend: Annotated[str, typer.Option("--backend", help="External CLI backend name")],
    repo: Annotated[Path, typer.Option("--repo", help="Target Git repository path")],
    role: Annotated[str | None, typer.Option("--role", help="Optional expert role profile")] = None,
    skill: Annotated[
        list[str] | None,
        typer.Option("--skill", help="Extra authorized skill name (repeatable)"),
    ] = None,
    spec: Annotated[str, typer.Option("--spec", help="Initial task spec")] = "Interactive session",
    tier: Annotated[SizeTier, typer.Option("--tier", help="Estimated size tier (S/M/L)")] = "M",
) -> None:
    """Create isolated worktree, attach foreground CLI (zero PTY), and run Exit Hook on exit."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)
        budget = WorkerBudget(
            est_tier=tier,
            soft_pause_sec=cfg.workers.soft_pause_sec.for_tier(tier),
            hard_ceiling_usd=cfg.workers.hard_ceiling_usd,
            hard_ceiling_sec=cfg.workers.hard_ceiling_sec,
        )
        inv = WorkerInvocation(
            task_id=new_ulid(now),
            mode="interactive_attached",
            role_profile=role,
            extra_skills=list(skill or []),
            backend=backend,
            sandbox_profile="worktree_native",
            target_repo=repo,
            spec=spec,
            budget=budget,
        )

        def _prompt_owner_note() -> str:
            try:
                return console.input(
                    "[bold cyan][Praxis Exit Hook] 一句话补充本次关键结论"
                    "（直接回车跳过，自动基于 git diff 归流）: [/bold cyan]"
                ).strip()
            except (EOFError, KeyboardInterrupt):
                return ""

        ret = asyncio.run(runner.run(inv, owner_note_provider=_prompt_owner_note))
        console.print(
            f"[green]Exit Hook 归流完成[/green] task={ret.task_id} status={ret.status} "
            f"active={ret.active_sec:.1f}s worktree={ret.worktree_path}"
        )
        console.print(ret.summary)
    except Exception as exc:
        _handle_error(exc)


@app.command("red-team")
def red_team(
    target: Annotated[str, typer.Argument(help="Prompt text or path to file to audit")],
    repo: Annotated[
        Path | None,
        typer.Option("--repo", help="Optional target repo (read-only)"),
    ] = None,
) -> None:
    """Launch isolated in-house read-only red-team auditor (roles/red-team.md)."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)

        maybe_file = Path(target)
        if maybe_file.is_file():
            file_body = maybe_file.read_text(encoding="utf-8", errors="replace")[:14_000]
            spec_text = f"Red-team audit of file `{maybe_file.name}`:\n\n{file_body}"
        else:
            spec_text = target

        inv = WorkerInvocation(
            task_id=new_ulid(now),
            mode="detached",
            role_profile="roles/red-team.md",
            backend="inhouse_subagent",
            sandbox_profile="tool_readonly",
            target_repo=repo,
            spec=spec_text,
            budget=WorkerBudget(
                est_tier="S",
                soft_pause_sec=cfg.workers.soft_pause_sec.S,
                hard_ceiling_usd=cfg.workers.hard_ceiling_usd,
                hard_ceiling_sec=cfg.workers.hard_ceiling_sec,
            ),
        )
        ret = asyncio.run(
            runner.run(
                inv,
                on_jit_escalate=_make_cli_jit_callback(runner.approval_queue, cfg),
            )
        )
        console.print(
            f"[bold magenta]Red-Team Audit ({ret.task_id}, "
            f"{ret.active_sec:.1f}s):[/bold magenta]"
        )
        console.print(ret.summary)
    except Exception as exc:
        _handle_error(exc)


@worktree_app.command("list")
def worktree_list() -> None:
    """List active Praxis worker git worktrees and their change status."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        cp_store = CheckpointStore(paused_tasks_path_for(home))
        paused = {cp.task_id for cp in cp_store.load_all()}
        items = list_worktrees(cfg.workers.worktrees_root, paused_task_ids=paused)
        if not items:
            console.print("[dim]No active Praxis worktrees found.[/dim]")
            return
        table = Table(title="Active Praxis Worktrees")
        table.add_column("Task ID", style="bold cyan", no_wrap=True)
        table.add_column("Branch", no_wrap=True)
        table.add_column("Repo")
        table.add_column("Files", justify="right")
        table.add_column("Status", no_wrap=True)
        for w in items:
            state_flags: list[str] = []
            if w.is_paused:
                state_flags.append("paused")
            if w.is_dirty:
                state_flags.append("dirty")
            if w.ahead_commits > 0:
                state_flags.append(f"+{w.ahead_commits}c")
            table.add_row(
                w.task_id,
                w.branch_name,
                str(w.repo_root),
                str(len(w.changed_files)),
                ", ".join(state_flags) or "clean",
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@worktree_app.command("diff")
def worktree_diff(
    task_id: Annotated[str, typer.Argument(help="Task ID of the isolated worktree")],
) -> None:
    """Display full git diff (committed + unstaged + untracked) for a worktree."""
    try:
        _, cfg, _, _, _, _ = _build_runtime()
        console.print(diff_worktree(cfg.workers.worktrees_root, task_id))
    except Exception as exc:
        _handle_error(exc)


@worktree_app.command("followup")
def worktree_followup(
    task_id: Annotated[str, typer.Argument(help="Existing worktree task ID")],
    spec: Annotated[str, typer.Argument(help="Follow-up revision prompt in same worktree")],
    backend: Annotated[str | None, typer.Option("--backend", help="Backend override")] = None,
    role: Annotated[str | None, typer.Option("--role", help="Role override")] = None,
) -> None:
    """Run an external worker IN-PLACE on an existing worktree to revise/resolve conflicts."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        info = get_worktree_info(cfg.workers.worktrees_root, task_id)
        chosen_backend = backend or (
            sorted(cfg.workers.backends.keys())[0] if cfg.workers.backends else ""
        )
        if not chosen_backend:
            raise ConfigError("No external worker backend configured.")
        runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)
        budget = WorkerBudget(
            est_tier="M",
            soft_pause_sec=cfg.workers.soft_pause_sec.M,
            hard_ceiling_usd=cfg.workers.hard_ceiling_usd,
            hard_ceiling_sec=cfg.workers.hard_ceiling_sec,
        )
        inv = WorkerInvocation(
            task_id=task_id,
            mode="detached",
            role_profile=role,
            backend=chosen_backend,
            sandbox_profile="worktree_native",
            target_repo=info.repo_root,
            spec=spec,
            budget=budget,
        )
        ret = asyncio.run(
            runner.run(
                inv,
                existing_worktree_path=info.worktree_path,
                append_transcript=True,
                on_jit_escalate=_make_cli_jit_callback(runner.approval_queue, cfg),
            )
        )
        console.print(
            f"[bold]Followup Task:[/bold] {ret.task_id} | [bold]Status:[/bold] {ret.status} | "
            f"[bold]Active:[/bold] {ret.active_sec:.1f}s"
        )
        console.print(ret.summary)
    except Exception as exc:
        _handle_error(exc)


@worktree_app.command("merge")
def worktree_merge_cmd(
    task_id: Annotated[str, typer.Argument(help="Task ID of worktree to merge into source repo")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip interactive confirmation")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Preflight check only")] = False,
) -> None:
    """Preflight and cleanly merge a worktree branch into its source repository."""
    try:
        _, cfg, log_store, index_db, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        pre = merge_worktree(
            cfg.workers.worktrees_root,
            task_id,
            log_store=log_store,
            index_db=index_db,
            now=now,
            dry_run=True,
        )
        if pre.has_conflicts:
            console.print(f"[bold red]Conflict detected:[/bold red] {pre.detail}")
            raise typer.Exit(code=2)
        if dry_run or "No changes to merge" in pre.detail:
            console.print(f"[cyan]{pre.detail}[/cyan]")
            return
        if not yes:
            ans = console.input(
                f"[bold yellow]Merge {pre.branch_name} into {pre.repo_root}? [y/N]: [/bold yellow]"
            ).strip()
            if ans.lower() not in ("y", "yes"):
                console.print("[dim]Merge cancelled.[/dim]")
                return
        res = merge_worktree(
            cfg.workers.worktrees_root,
            task_id,
            log_store=log_store,
            index_db=index_db,
            now=now,
            dry_run=False,
        )
        console.print(f"[green]Merged:[/green] {res.detail}")
    except Exception as exc:
        _handle_error(exc)


@worktree_app.command("clean")
def worktree_clean(
    force: Annotated[
        bool,
        typer.Option("--force", help="Also remove worktrees with uncommitted changes"),
    ] = False,
) -> None:
    """Safely remove clean (or forced) Praxis worker git worktrees."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        cp_store = CheckpointStore(paused_tasks_path_for(home))
        protected = {cp.task_id for cp in cp_store.load_all()}
        removed = clean_worktrees(
            cfg.workers.worktrees_root,
            force=force,
            protected_task_ids=protected,
        )
        if not removed:
            console.print("[dim]No removable Praxis worktrees found.[/dim]")
            return
        console.print(f"[green]Removed {len(removed)} worktree(s):[/green] {', '.join(removed)}")
    except Exception as exc:
        _handle_error(exc)


@backend_app.command("list")
def backend_list() -> None:
    """List configured external worker backends and their registration manifests."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        registry = BackendRegistry(
            backends_dir=backends_dir_for(home),
            backends_config=cfg.workers.backends,
        )
        table = Table(title="External Worker Backends")
        table.add_column("Backend", style="bold cyan", no_wrap=True)
        table.add_column("Adapter", no_wrap=True)
        table.add_column("Version", no_wrap=True)
        table.add_column("Enforcement", no_wrap=True)
        table.add_column("Skills", justify="right")
        table.add_column("Verified At")
        for name, bcfg in sorted(cfg.workers.backends.items()):
            m = registry.load_manifest(name)
            if m is None:
                table.add_row(name, bcfg.adapter, "-", "[yellow]unregistered[/yellow]", "0", "-")
            else:
                table.add_row(
                    name,
                    m.adapter,
                    m.cli_version or "?",
                    m.enforcement_level,
                    str(len(m.skills)),
                    m.verified_at.isoformat(timespec="seconds"),
                )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@backend_app.command("register")
def backend_register(
    name: Annotated[str, typer.Argument(help="Configured external backend name")],
) -> None:
    """Probe and persist capability manifest for an external worker backend."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        registry = BackendRegistry(
            backends_dir=backends_dir_for(home),
            backends_config=cfg.workers.backends,
        )
        manifest = registry.register(name, now=now)
        console.print(
            f"[green]Registered backend {manifest.backend!r}[/green] "
            f"(adapter={manifest.adapter}, version={manifest.cli_version or '?'}, "
            f"enforcement={manifest.enforcement_level}, skills={len(manifest.skills)}, "
            f"agents={len(manifest.agents)})"
        )
        if manifest.skills:
            table = Table(title=f"Discovered Skills ({manifest.backend})")
            table.add_column("Skill", style="bold cyan")
            table.add_column("Tier", style="yellow")
            table.add_column("Bundled")
            table.add_column("Description")
            for sk in manifest.skills:
                table.add_row(sk.name, sk.tier, "yes" if sk.bundled else "no", sk.description[:80])
            console.print(table)
    except Exception as exc:
        _handle_error(exc)


@backend_app.command("verify")
def backend_verify(
    name: Annotated[
        str | None,
        typer.Argument(help="Optional backend name (omit to verify all configured backends)"),
    ] = None,
    force: Annotated[
        bool,
        typer.Option("--force", help="Force full capability reprobe even if version unchanged"),
    ] = False,
) -> None:
    """Verify external backend CLI version and refresh capability manifest on change/expiry."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        registry = BackendRegistry(
            backends_dir=backends_dir_for(home),
            backends_config=cfg.workers.backends,
        )
        results = (
            [registry.verify(name, now=now, force=force)]
            if name is not None
            else registry.verify_all(now=now, force=force)
        )
        for vr in results:
            if vr.probe_error:
                console.print(
                    f"[red]Verify failed ({vr.backend}):[/red] {vr.probe_error} "
                    "(previous manifest preserved)"
                )
            elif not vr.reprobed:
                console.print(
                    f"[dim]Up to date ({vr.backend}):[/dim] v{vr.current_version or '?'} "
                    "(skipped full probe)"
                )
            else:
                console.print(
                    f"[green]Verified & updated ({vr.backend}):[/green] "
                    f"v{vr.previous_version or '?'} -> v{vr.current_version or '?'} | "
                    f"added={vr.added_skills} removed={vr.removed_skills}"
                )
                if vr.new_high_risk_skills:
                    console.print(
                        f"  [yellow]New high-risk/unknown skills:[/yellow] "
                        f"{', '.join(vr.new_high_risk_skills)}"
                    )
    except Exception as exc:
        _handle_error(exc)


@app.command("spaces")
def list_spaces_cmd() -> None:
    """List static domain policies from ~/.praxis/spaces.toml (with conservative default)."""
    try:
        home, _, _, _, _, _ = _build_runtime()
        spaces_cfg = load_spaces_config(spaces_path_for(home))
        table = Table(title="Configured Domain Spaces (Read-Only Lookup)")
        table.add_column("Space", style="bold cyan", no_wrap=True)
        table.add_column("Repo")
        table.add_column("Allow Tiers", style="green")
        table.add_column("Deny Globs", style="yellow")
        table.add_column("Backend")
        table.add_row(
            "[default]",
            "-",
            ", ".join(spaces_cfg.default.worker_policy.allow_tiers) or "-",
            ", ".join(spaces_cfg.default.worker_policy.deny_skills) or "-",
            spaces_cfg.default.default_backend or "auto",
        )
        for name, sp in sorted(spaces_cfg.spaces.items()):
            label = f"{name} (archived)" if sp.archived else name
            table.add_row(
                label,
                str(sp.repo) if sp.repo is not None else "-",
                ", ".join(sp.worker_policy.allow_tiers) or "-",
                ", ".join(sp.worker_policy.deny_skills) or "-",
                sp.default_backend or "auto",
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@app.command("roles")
def list_roles() -> None:
    """List unified Role Profiles shared by in-house sub-workers and external workers."""
    try:
        home = resolve_praxis_home()
        roles = list_available_roles(roles_dir_for(home))
        table = Table(title="Unified Worker Roles")
        table.add_column("Role", style="bold cyan")
        table.add_column("Skills", style="green")
        table.add_column("Source", style="dim")
        table.add_column("Description")
        for r in roles:
            source = "built-in" if r.is_builtin else str(r.source_path)
            table.add_row(r.name, ", ".join(r.skills) or "-", source, r.description)
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@app.command("skills")
def list_skills() -> None:
    """List unified Skills available for Role binding and progressive disclosure."""
    try:
        home = resolve_praxis_home()
        skills = list_available_skills(skills_dir_for(home))
        table = Table(title="Unified Worker Skills")
        table.add_column("Skill", style="bold cyan")
        table.add_column("Scope", style="green")
        table.add_column("Provenance", style="dim")
        table.add_column("Flags", style="yellow")
        table.add_column("Source", style="dim")
        table.add_column("Description")
        for s in skills:
            flags: list[str] = []
            if s.status == "trial":
                flags.append("trial")
            if s.pinned:
                flags.append("pin")
            if s.locked:
                flags.append("lock")
            if s.contains_private_data:
                flags.append("priv")
            source = "built-in" if s.is_builtin else str(s.source_dir)
            table.add_row(
                s.name,
                s.scope,
                s.provenance,
                ",".join(flags) or "-",
                source,
                s.description,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("list")
def skill_list(
    show_all: Annotated[
        bool,
        typer.Option("--all", help="Also show soft-archived skills under .archive/"),
    ] = False,
) -> None:
    """List active (and optionally soft-archived) Praxis skills with scope/provenance/flags."""
    try:
        home = resolve_praxis_home()
        sdir = skills_dir_for(home)
        active = list_available_skills(sdir)
        table = Table(title="Active Praxis Skills")
        table.add_column("Skill", style="bold cyan")
        table.add_column("Scope", style="green")
        table.add_column("Provenance", style="dim")
        table.add_column("Flags", style="yellow")
        table.add_column("Description")
        for s in active:
            flags: list[str] = []
            if s.status == "trial":
                flags.append("trial")
            if s.pinned:
                flags.append("pin")
            if s.locked:
                flags.append("lock")
            if s.contains_private_data:
                flags.append("priv")
            table.add_row(s.name, s.scope, s.provenance, ",".join(flags) or "-", s.description)
        console.print(table)

        if show_all:
            archived = list_archived_skills(sdir)
            if archived:
                arch_table = Table(title="Soft-Archived Skills (.archive/)")
                arch_table.add_column("Skill", style="dim cyan")
                arch_table.add_column("Scope")
                arch_table.add_column("Provenance")
                arch_table.add_column("Description")
                for s in archived:
                    arch_table.add_row(s.name, s.scope, s.provenance, s.description)
                console.print(arch_table)
            else:
                console.print("[dim]No soft-archived skills.[/dim]")
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("learn")
def skill_learn(
    task_id: Annotated[
        str | None,
        typer.Argument(help="Optional 26-char worker task_id ULID to extract evidence from"),
    ] = None,
    hint: Annotated[
        str | None,
        typer.Option("--hint", help="Optional owner guidance or rule summary"),
    ] = None,
) -> None:
    """Synthesize a declarative scoped Skill proposal into ApprovalQueue."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = _build_model_router(home, cfg).for_role("curator")
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        curator = SkillCurator(
            config=cfg,
            home=home,
            log_store=log_store,
            telemetry_store=TelemetryStore(telemetry_runs_path_for(home)),
            approval_queue=queue,
            llm_client=llm,
        )
        learn_res = asyncio.run(curator.learn(now=now, task_id=task_id, hint=hint))
        if learn_res.outcome == "skipped":
            console.print(f"[dim]{learn_res.summary or 'No reusable skill generated.'}[/dim]")
            return
        if learn_res.outcome == "auto_applied" and learn_res.ledger_entry is not None:
            console.print(
                f"[green]Auto-applied Tier-1 trial skill:[/green] "
                f"{learn_res.skill_name} ({learn_res.scope})\n"
                f"[dim]{learn_res.summary}[/dim]"
            )
            return
        assert learn_res.ticket is not None
        console.print(
            f"[yellow]Enqueued Tier-2 skill_apply_patch:[/yellow] {learn_res.ticket.approval_id}"
        )
        print_ticket_detail(console, learn_res.ticket)
        console.print(
            f"[dim]Run `praxis revise {learn_res.ticket.approval_id} \"<note>\"` or "
            f"`praxis approve {learn_res.ticket.approval_id}`.[/dim]"
        )
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("curate")
def skill_curate(
    days: Annotated[int, typer.Option("--days", min=1, help="Signal lookback window")] = 30,
    archive_after_days: Annotated[
        int,
        typer.Option("--archive-after-days", min=1, help="Idle days before distilled soft-archive"),
    ] = 30,
    no_llm: Annotated[
        bool,
        typer.Option("--no-llm", help="Run deterministic soft-archive scan only (0 LLM calls)"),
    ] = False,
) -> None:
    """Run offline Hermes Curator pass (soft-archive idle/failing distilled skills + emergence)."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = _build_model_router(home, cfg).for_role("curator")
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        curator = SkillCurator(
            config=cfg,
            home=home,
            log_store=log_store,
            telemetry_store=TelemetryStore(telemetry_runs_path_for(home)),
            approval_queue=queue,
            llm_client=llm,
        )
        res = asyncio.run(
            curator.curate(
                now=now,
                days=days,
                archive_after_days=archive_after_days,
                run_emergence_llm=not no_llm,
            )
        )
        console.print(f"[cyan]{res.summary}[/cyan]")
        for entry in [*res.auto_archived, *res.auto_learned]:
            console.print(
                f"[green][Auto {entry.action}][/green] {entry.skill_name} ({entry.note}) "
                f"[dim]rollback: praxis skill rollback {entry.entry_id}[/dim]"
            )
        if res.tickets_created:
            print_approvals_table(
                console,
                res.tickets_created,
                now=now,
                title="Enqueued Skill Curator Tier-2 Proposals",
            )
        for warn in res.warnings:
            console.print(f"[yellow]Warning:[/yellow] {warn}")
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("pin")
def skill_pin(
    name: Annotated[str, typer.Argument(help="Skill name to protect from idle archiving")],
) -> None:
    """Pin a skill so Curator never proposes idle archiving."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        spec = set_skill_flags(home, name, pinned=True, now=datetime.now(cfg.timezone.zoneinfo()))
        console.print(f"[green]Pinned skill:[/green] {spec.name} (pinned={spec.pinned})")
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("unpin")
def skill_unpin(
    name: Annotated[str, typer.Argument(help="Skill name to unpin")],
) -> None:
    """Remove idle-archive pin from a skill."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        spec = set_skill_flags(home, name, pinned=False, now=datetime.now(cfg.timezone.zoneinfo()))
        console.print(f"[green]Unpinned skill:[/green] {spec.name} (pinned={spec.pinned})")
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("lock")
def skill_lock(
    name: Annotated[str, typer.Argument(help="Skill name to lock against all AI proposals")],
) -> None:
    """Lock a skill so AI/Curator cannot propose any edit, merge, or archive."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        spec = set_skill_flags(home, name, locked=True, now=datetime.now(cfg.timezone.zoneinfo()))
        console.print(f"[green]Locked skill:[/green] {spec.name} (locked={spec.locked})")
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("unlock")
def skill_unlock(
    name: Annotated[str, typer.Argument(help="Skill name to unlock")],
) -> None:
    """Unlock a previously locked skill."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        spec = set_skill_flags(home, name, locked=False, now=datetime.now(cfg.timezone.zoneinfo()))
        console.print(f"[green]Unlocked skill:[/green] {spec.name} (locked={spec.locked})")
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("restore")
def skill_restore(
    name: Annotated[str, typer.Argument(help="Soft-archived skill name to restore")],
) -> None:
    """Restore a soft-archived skill from ~/.praxis/skills/.archive/<name>/."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        spec = restore_archived_skill(home, name, now=datetime.now(cfg.timezone.zoneinfo()))
        console.print(f"[green]Restored skill:[/green] {spec.name} (scope={spec.scope})")
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("ledger")
def skill_ledger(
    limit: Annotated[int, typer.Option("--limit", min=1, max=200)] = 20,
) -> None:
    """Display recent Skill evolution and rollback audit ledger entries."""
    try:
        home = resolve_praxis_home()
        entries = list_skill_ledger(skills_dir_for(home), limit=limit)
        if not entries:
            console.print("[dim]Skill ledger is empty.[/dim]")
            return
        table = Table(title="Skill Audit Ledger (Newest First)")
        table.add_column("Entry ID", style="cyan", no_wrap=True)
        table.add_column("Time", no_wrap=True)
        table.add_column("Action", style="yellow", no_wrap=True)
        table.add_column("Skill", style="bold")
        table.add_column("Affected Paths")
        table.add_column("Note")
        for e in entries:
            action_label = f"{e.action} [auto]" if e.auto_applied else e.action
            table.add_row(
                e.entry_id,
                e.ts.isoformat(timespec="seconds"),
                action_label,
                e.skill_name,
                ", ".join(e.affected_paths),
                e.note,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@skill_app.command("rollback")
def skill_rollback(
    entry_id: Annotated[str, typer.Argument(help="26-char ULID of ledger entry to roll back")],
) -> None:
    """Roll back filesystem state to the pre-change snapshot of a ledger entry."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        rb = rollback_skill_entry(home, entry_id, now=datetime.now(cfg.timezone.zoneinfo()))
        console.print(
            f"[green]Rolled back {entry_id}[/green] -> new ledger={rb.entry_id} "
            f"(restored: {', '.join(rb.affected_paths)})"
        )
    except Exception as exc:
        _handle_error(exc)


@source_app.command("list")
def source_list() -> None:
    """List configured input Sources from ~/.praxis/sources.toml and their sync cursors."""
    try:
        home = resolve_praxis_home()
        cfg = load_sources_config(sources_path_for(home))
        st_store = SourceStateStore(sources_state_path_for(home))
        state = st_store.load_all()
        if not cfg.sources:
            console.print("[dim]No sources configured in ~/.praxis/sources.toml.[/dim]")
            return
        table = Table(title="Configured Input Sources")
        table.add_column("Source", style="bold cyan", no_wrap=True)
        table.add_column("Adapter", no_wrap=True)
        table.add_column("Enabled", no_wrap=True)
        table.add_column("Trust", style="yellow", no_wrap=True)
        table.add_column("Default", no_wrap=True)
        table.add_column("Last Sync")
        table.add_column("Status")
        for sid, scfg in sorted(cfg.sources.items()):
            cst = state.sources.get(sid)
            last_ts = (
                cst.last_sync_at.isoformat(timespec="seconds")
                if cst and cst.last_sync_at
                else "-"
            )
            err = (
                f"[red]{escape_markup(cst.last_error[:60])}[/red]"
                if (cst and cst.last_error)
                else "ok"
            )
            table.add_row(
                escape_markup(sid),
                scfg.adapter,
                "yes" if scfg.enabled else "no",
                scfg.trust,
                scfg.default_action,
                last_ts,
                err,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@app.command("sync")
def sync_sources(
    source_id: Annotated[
        str | None,
        typer.Argument(help="Optional single source_id to sync (omit to sync all + inbox)"),
    ] = None,
    no_recommend: Annotated[
        bool,
        typer.Option("--no-recommend", help="Skip automatic proactive DecisionRecommender pass"),
    ] = False,
) -> None:
    """Consume ~/.praxis/inbox/, pull configured Sources, and run proactive recommendation."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        mrouter = _build_model_router(home, cfg)
        runner = _build_worker_runner(
            home, cfg, log_store, index_db, wiki_reader, state_store, model_router=mrouter
        )
        pipeline = SourcePipeline(
            sources_config=load_sources_config(sources_path_for(home)),
            state_store=SourceStateStore(sources_state_path_for(home)),
            log_store=log_store,
            index_db=index_db,
            inbox_dir=inbox_dir_for(home),
            worker_runner=runner,
            llm_client=mrouter.for_role("normalizer"),
        )
        report = asyncio.run(pipeline.sync_all(now=now, source_id=source_id))
        console.print(
            f"[green]Sync complete:[/green] inbox={report.inbox_processed} "
            f"(failed={report.inbox_failed}) | evaluate={report.total_evaluated} "
            f"log_only={report.total_logged_only} dropped={report.total_dropped} "
            f"dup={report.total_duplicates}"
        )
        for s in report.source_summaries:
            if s.error:
                console.print(
                    f"  [yellow]{escape_markup(s.source_id)} ({s.adapter}):[/yellow] "
                    f"{escape_markup(s.error)}"
                )
            else:
                console.print(
                    f"  - {escape_markup(s.source_id)} [{s.adapter}]: fetched={s.fetched} "
                    f"eval={s.evaluated} log={s.logged_only} drop={s.dropped} dup={s.duplicates}"
                )
        if not no_recommend:
            bstore = DecisionBoundaryStore(decision_boundary_path_for(home))
            dstore = DecisionStore(decisions_path_for(home))
            recommender = DecisionRecommender(
                config=cfg,
                home=home,
                log_store=log_store,
                index_db=index_db,
                wiki_reader=wiki_reader,
                state_store=state_store,
                boundary_store=bstore,
                decision_store=dstore,
                llm_client=mrouter.for_role("recommender"),
                checkpoint_store=CheckpointStore(paused_tasks_path_for(home)),
            )
            try:
                rec = asyncio.run(recommender.recommend(now=now))
                if rec.cards_created:
                    console.print(
                        f"\n[bold magenta]Proactive Decisions Generated "
                        f"({len(rec.cards_created)}):[/bold magenta]"
                    )
                    for c in rec.cards_created:
                        taint_s = " [bold red][TAINTED][/bold red]" if c.tainted else ""
                        console.print(
                            f"  - [cyan]{c.decision_id[-6:]}[/cyan]{taint_s} "
                            f"[bold]{escape_markup(c.title)}[/bold] — {escape_markup(c.why_now)}"
                        )
                    console.print("[dim]Run `praxis decisions` to inspect & decide.[/dim]")
            except Exception as exc:
                console.print(
                    f"[yellow]Post-sync recommendation skipped: {escape_markup(str(exc))}[/yellow]"
                )
    except Exception as exc:
        _handle_error(exc)


@app.command("ingest")
def ingest_signal_cmd(
    source: Annotated[str, typer.Option("--source", help="Source ID (from sources.toml or new)")],
    title: Annotated[str | None, typer.Option("--title", help="Signal title")] = None,
    summary: Annotated[str | None, typer.Option("--summary", help="Signal summary text")] = None,
    category: Annotated[SignalCategory, typer.Option("--category", help="Signal category")] = (
        "custom"
    ),
    external_id: Annotated[str | None, typer.Option("--external-id")] = None,
    url: Annotated[str | None, typer.Option("--url", help="Optional source URL/ref")] = None,
    metric: Annotated[
        list[str] | None,
        typer.Option("--metric", help="Numeric metric key=value (repeatable)"),
    ] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", help="Tag (repeatable)")] = None,
    attach: Annotated[
        list[Path] | None,
        typer.Option("--attach", help="Local file/image/audio attachment (repeatable)"),
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option("--file", help="Ingest raw text or Signal JSON file"),
    ] = None,
) -> None:
    """Push-ingest a normalized Signal (or raw file) through SourcePipeline."""
    try:
        home, cfg, log_store, index_db, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = _build_model_router(home, cfg).for_role("normalizer")
        pipeline = SourcePipeline(
            sources_config=load_sources_config(sources_path_for(home)),
            state_store=SourceStateStore(sources_state_path_for(home)),
            log_store=log_store,
            index_db=index_db,
            inbox_dir=inbox_dir_for(home),
            llm_client=llm,
        )
        blob_store = BlobStore(blobs_dir_for(home))
        att_refs: list[AttachmentRef] = []
        for ap in attach or []:
            att_refs.append(blob_store.store_file(ap, now=now))

        if file is not None:
            resolved_file = file.expanduser().resolve()
            if not resolved_file.is_file():
                raise ConfigError(f"Ingest file not found: {resolved_file}")
            raw_content = resolved_file.read_text(encoding="utf-8-sig")
            if resolved_file.suffix.lower() == ".json":
                batch = pipeline.ingest_json_payload(
                    raw_content,
                    default_source_id=source,
                    now=now,
                    extra_attachments=att_refs,
                    enforce_source_id=True,
                )
                for item_res in batch:
                    console.print(
                        f"[green]Ingested:[/green] source={escape_markup(item_res.source_id)} "
                        f"action={item_res.action} event_id={item_res.event_id or '-'}"
                    )
                return
            res = asyncio.run(
                pipeline.ingest_raw_text(
                    raw_content,
                    source_id=source,
                    now=now,
                    attachments=att_refs,
                    from_push=True,
                )
            )
        else:
            clean_summary = (summary or title or "").strip()
            if not clean_summary:
                raise ConfigError("Provide --summary, --title, or --file.")
            clean_title = (title or clean_summary[:120]).strip()
            metrics: dict[str, float] = {}
            for item in metric or []:
                if "=" not in item:
                    raise ConfigError(f"Invalid --metric {item!r}: expected key=value.")
                mk, mv = item.split("=", 1)
                metrics[mk.strip()] = float(mv.strip())
            ext = external_id or derive_signal_external_id(source, now, clean_title, clean_summary)
            sig = Signal(
                source_id=source,
                external_id=ext,
                ts=now,
                trust="external_untrusted",
                category=category,
                title=clean_title[:200],
                summary=clean_summary[:8_000],
                url_or_ref=url,
                tags=list(tag or []),
                attachments=att_refs,
                metrics=metrics,
            )
            res = pipeline.ingest_signal(sig, now=now, from_push=True)

        console.print(
            f"[green]Ingested:[/green] source={escape_markup(res.source_id)} "
            f"action={res.action} event_id={res.event_id or '-'}"
        )
    except Exception as exc:
        _handle_error(exc)


@app.command("signals")
def query_signals_cmd(
    source: Annotated[str | None, typer.Option("--source", help="Filter by source_id")] = None,
    category: Annotated[str | None, typer.Option("--category", help="Filter by category")] = None,
    only_eval: Annotated[
        bool,
        typer.Option("--only-eval", help="Only show route_action=evaluate signals"),
    ] = False,
    days: Annotated[int, typer.Option("--days", min=1)] = 7,
    query: Annotated[str | None, typer.Option("--query", help="Full-text filter")] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=200)] = 25,
) -> None:
    """Query normalized Signals across all Sources using the unified filter surface."""
    try:
        _, cfg, log_store, index_db, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        route_f: Literal["evaluate"] | None = "evaluate" if only_eval else None
        events = index_db.query_signals(
            log_store=log_store,
            source_id=source,
            category=category,
            route_action=route_f,
            query=query,
            since=now - timedelta(days=days),
            limit=limit,
        )
        if not events:
            console.print("[dim]No matching normalized signals found.[/dim]")
            return
        table = Table(title=f"Normalized Signals (last {days}d)")
        table.add_column("Time", no_wrap=True)
        table.add_column("Source", style="cyan", no_wrap=True)
        table.add_column("Route", style="yellow", no_wrap=True)
        table.add_column("Trust", no_wrap=True)
        table.add_column("Summary")
        for ev in events:
            p = ev.payload
            if isinstance(p, ExternalEventPayload):
                trust_short = "ext" if ev.trust == "external_untrusted" else ev.trust
                cat_label = escape_markup(p.category or "-")
                summary_text = escape_markup((p.title or p.summary)[:90])
                table.add_row(
                    ev.ts.strftime("%m-%d %H:%M"),
                    escape_markup(p.source_id or p.origin),
                    p.route_action or "-",
                    trust_short,
                    f"[{cat_label}] {summary_text}",
                )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@app.command("decisions")
def decisions_cmd(
    run: Annotated[
        bool,
        typer.Option("--run", help="Run cross-source Necessary x Useful recommendation now"),
    ] = False,
) -> None:
    """List pending proactive DecisionCards (or run recommendation pass with --run)."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        bstore = DecisionBoundaryStore(decision_boundary_path_for(home))
        dstore = DecisionStore(decisions_path_for(home))
        if run:
            llm = _build_model_router(home, cfg).for_role("recommender")
            recommender = DecisionRecommender(
                config=cfg,
                home=home,
                log_store=log_store,
                index_db=index_db,
                wiki_reader=wiki_reader,
                state_store=state_store,
                boundary_store=bstore,
                decision_store=dstore,
                llm_client=llm,
                checkpoint_store=CheckpointStore(paused_tasks_path_for(home)),
            )
            rec = asyncio.run(recommender.recommend(now=now))
            if rec.skipped_reason:
                console.print(f"[dim]{escape_markup(rec.skipped_reason)}[/dim]")
            for w in rec.warnings:
                console.print(f"[yellow]Warning:[/yellow] {escape_markup(w)}")

        cards = dstore.list_pending(now=now)
        if not cards:
            console.print("[dim]No pending proactive DecisionCards.[/dim]")
            return
        for c in cards:
            taint_str = " [bold red][TAINTED][/bold red]" if c.tainted else ""
            console.print(
                f"\n[bold cyan]{c.decision_id}[/bold cyan]{taint_str} "
                f"[bold]{escape_markup(c.title)}[/bold] ({c.necessity_trigger}, {c.urgency})"
            )
            console.print(f"  Why now: {escape_markup(c.why_now)}")
            console.print(f"  Cost of inaction: {escape_markup(c.cost_of_inaction)}")
            for opt in c.options:
                star = " *" if opt.recommended else ""
                console.print(
                    f"  \\[{escape_markup(opt.key)}]{star} {escape_markup(opt.label)} — "
                    f"{escape_markup(opt.consequence)}"
                )
            console.print(
                f"  [dim]Run `praxis decide {c.decision_id} <A|B|defer|dismiss|mute>`[/dim]"
            )
    except Exception as exc:
        _handle_error(exc)


@app.command("decide")
def decide_cmd(
    decision_id: Annotated[
        str,
        typer.Argument(help="ULID (or unique prefix) of pending DecisionCard"),
    ],
    choice: Annotated[str, typer.Argument(help="Option key (A/B/C) or defer/dismiss/mute")],
    note: Annotated[str | None, typer.Option("--note", help="Optional decision rationale")] = None,
) -> None:
    """Resolve a pending DecisionCard deterministically and update DecisionBoundary."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        bstore = DecisionBoundaryStore(decision_boundary_path_for(home))
        dstore = DecisionStore(decisions_path_for(home))
        all_cards = dstore.load_all()
        pending_ids = [c.decision_id for c in all_cards if c.status == "pending"]
        try:
            resolved_did = resolve_unique_prefix(decision_id, pending_ids, label="Decision ID")
        except ValueError:
            resolved_did = resolve_unique_prefix(
                decision_id,
                [c.decision_id for c in all_cards],
                label="Decision ID",
            )
        executor = DecisionExecutor(
            config=cfg,
            home=home,
            log_store=log_store,
            index_db=index_db,
            decision_store=dstore,
            boundary_store=bstore,
        )
        res = executor.respond(
            resolved_did,
            choice,
            now=now,
            note=note,
            spaces_cfg=load_spaces_config(spaces_path_for(home)),
            backend_registry=BackendRegistry(
                backends_dir=backends_dir_for(home),
                backends_config=cfg.workers.backends,
            ),
            commit_dispatch=False,
        )
        if res.dispatch_plan is not None:
            plan = res.dispatch_plan
            console.print(
                f"[bold]DispatchPlan[/bold] backend={escape_markup(plan.backend)} "
                f"space={escape_markup(plan.target_space or 'default')} "
                f"role={escape_markup(plan.role_profile)} "
                f"repo={escape_markup(str(plan.target_repo)) if plan.target_repo else '(none)'}\n"
                f"  Spec: {escape_markup(plan.spec[:240])}"
            )
            if plan.elevation_required_skills:
                console.print(
                    f"  [bold yellow]Elevation Needed:[/bold yellow] "
                    f"{escape_markup(', '.join(plan.elevation_required_skills))}"
                )
            if plan.advisory_fail_closed_reason:
                console.print(
                    f"  [bold red]Fail-Closed:[/bold red] "
                    f"{escape_markup(plan.advisory_fail_closed_reason)}"
                )
            if res.card.tainted or plan.tainted_web_capability:
                console.print(
                    "  [bold red][TAINTED][/bold red] Decision influenced by external input."
                )
            try:
                ans = console.input("[bold yellow]Confirm dispatch? [y/N]: [/bold yellow]").strip()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans.lower() not in ("y", "yes"):
                console.print("[dim]Dispatch cancelled; decision remains pending.[/dim]")
                return
            runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)
            inv = dispatch_plan_to_invocation(plan, task_id=new_ulid(now), config=cfg)
            ret = asyncio.run(
                runner.run(
                    inv,
                    on_jit_escalate=_make_cli_jit_callback(runner.approval_queue, cfg),
                    caller_tainted=res.card.tainted,
                )
            )
            if ret.status in ("failed", "aborted_loop"):
                console.print(
                    f"[red]Dispatch failed ({ret.status}); decision remains pending:[/red]\n"
                    f"{escape_markup(ret.summary)}"
                )
                raise typer.Exit(code=2)
            executor.commit_accepted(
                resolved_did,
                choice,
                now=now,
                note=note,
                detail=f"Dispatched task={ret.task_id} ({ret.status})",
            )
            console.print(
                f"[green]Dispatched:[/green] task={ret.task_id} status={ret.status} "
                f"active={ret.active_sec:.1f}s\n{escape_markup(ret.summary)}"
            )
            return

        if res.merge_task_id is not None:
            console.print(
                f"[bold]Merge Preflight OK[/bold] task={res.merge_task_id}\n"
                f"  Detail: {escape_markup(res.merge_detail or res.detail)}"
            )
            if res.card.tainted:
                console.print(
                    "  [bold red][TAINTED][/bold red] Decision influenced by external input."
                )
            try:
                ans = console.input("[bold yellow]Confirm merge? [y/N]: [/bold yellow]").strip()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans.lower() not in ("y", "yes"):
                console.print("[dim]Merge cancelled; decision remains pending.[/dim]")
                return
            merged = merge_worktree(
                cfg.workers.worktrees_root,
                res.merge_task_id,
                log_store=log_store,
                index_db=index_db,
                now=now,
                dry_run=False,
            )
            if merged.has_conflicts:
                console.print(
                    f"[bold red]Merge conflict:[/bold red] {escape_markup(merged.detail)}"
                )
                raise typer.Exit(code=2)
            executor.commit_accepted(
                resolved_did,
                choice,
                now=now,
                note=note,
                detail=f"Merged {res.merge_task_id}: {merged.detail}",
            )
            console.print(f"[green]Merged:[/green] {escape_markup(merged.detail)}")
            return

        if res.followup_task_id is not None:
            info = get_worktree_info(cfg.workers.worktrees_root, res.followup_task_id)
            console.print(
                f"[bold]Worker Followup[/bold] task={info.task_id} ({info.branch_name})\n"
                f"  Spec: {escape_markup((res.followup_spec or '')[:240])}"
            )
            if res.card.tainted:
                console.print(
                    "  [bold red][TAINTED][/bold red] Decision influenced by external input."
                )
            try:
                ans = console.input("[bold yellow]Confirm followup? [y/N]: [/bold yellow]").strip()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans.lower() not in ("y", "yes"):
                console.print("[dim]Followup cancelled; decision remains pending.[/dim]")
                return
            runner = _build_worker_runner(home, cfg, log_store, index_db, wiki_reader, state_store)
            chosen_backend = ""
            if runner.checkpoint_store is not None:
                for cp in runner.checkpoint_store.load_all():
                    if cp.task_id == info.task_id and cp.invocation.backend:
                        chosen_backend = cp.invocation.backend
                        break
            if not chosen_backend:
                for entry in reversed(
                    runner.telemetry_store.read_range(since=now - timedelta(days=30))
                ):
                    if entry.task_id == info.task_id and entry.backend:
                        chosen_backend = entry.backend
                        break
            if not chosen_backend:
                backends = sorted(cfg.workers.backends.keys())
                chosen_backend = backends[0] if backends else "inhouse_subagent"
            is_inhouse = chosen_backend == "inhouse_subagent"
            inv = WorkerInvocation(
                task_id=info.task_id,
                mode="detached",
                backend=chosen_backend,
                sandbox_profile="tool_readonly" if is_inhouse else "worktree_native",
                target_repo=info.worktree_path if is_inhouse else info.repo_root,
                spec=res.followup_spec or "Continue task.",
                budget=WorkerBudget(
                    est_tier="M",
                    soft_pause_sec=cfg.workers.soft_pause_sec.M,
                    hard_ceiling_usd=cfg.workers.hard_ceiling_usd,
                    hard_ceiling_sec=cfg.workers.hard_ceiling_sec,
                ),
            )
            ret = asyncio.run(
                runner.run(
                    inv,
                    existing_worktree_path=info.worktree_path,
                    append_transcript=True,
                    on_jit_escalate=_make_cli_jit_callback(runner.approval_queue, cfg),
                    caller_tainted=res.card.tainted,
                )
            )
            if ret.status in ("failed", "aborted_loop"):
                console.print(
                    f"[red]Followup failed ({ret.status}); decision remains pending:[/red]\n"
                    f"{escape_markup(ret.summary)}"
                )
                raise typer.Exit(code=2)
            executor.commit_accepted(
                resolved_did,
                choice,
                now=now,
                note=note,
                detail=f"Followup executed on {info.task_id} ({ret.status})",
            )
            console.print(
                f"[green]Followup done:[/green] task={ret.task_id} status={ret.status}\n"
                f"{escape_markup(ret.summary)}"
            )
            return

        console.print(f"[green]{res.outcome}:[/green] {escape_markup(res.detail)}")
        if res.outcome == "executed":
            chosen_key = (res.card.chosen_option or "").upper()
            chosen_opt = next(
                (o for o in res.card.options if o.key.upper() == chosen_key),
                None,
            )
            if chosen_opt is not None and chosen_opt.action_kind == "update_l1":
                try:
                    llm = _build_model_router(home, cfg).for_role("projector")
                    asyncio.run(
                        Projector(cfg, log_store, state_store, llm).project_incremental(
                            now=now,
                            dry_run=False,
                        )
                    )
                except Exception as exc:
                    console.print(
                        f"[yellow]Decision recorded in WAL; L1 projection skipped: "
                        f"{escape_markup(str(exc))}[/yellow]"
                    )
    except Exception as exc:
        _handle_error(exc)


@boundary_app.command("list")
def boundary_list() -> None:
    """Inspect dynamic DecisionBoundary focus mode, muted patterns, and acceptance stats."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        bstore = DecisionBoundaryStore(decision_boundary_path_for(home))
        st = bstore.load()
        focus_active = bstore.is_focus_active(now=now)
        console.print(
            f"[bold cyan]Focus Mode:[/bold cyan] {'ON' if focus_active else 'OFF'} | "
            f"[bold]Max Cards/Batch:[/bold] {st.max_cards_per_batch} | "
            f"[bold]Auto-Mute After:[/bold] {st.auto_mute_after_dismissals} dismissals | "
            f"[bold]Signal Cursor:[/bold] {st.last_evaluated_event_id or '-'}"
        )
        if not st.rules:
            console.print("[dim]No learned boundary rules yet.[/dim]")
            return
        table = Table(title="Dynamic Decision Boundary Rules")
        table.add_column("Pattern", style="cyan")
        table.add_column("Accepted", justify="right")
        table.add_column("Dismissed", justify="right")
        table.add_column("Muted", style="yellow")
        table.add_column("Reason")
        for pk, rule in sorted(st.rules.items()):
            table.add_row(
                escape_markup(pk),
                str(rule.accepted_count),
                str(rule.dismissed_count),
                "YES" if rule.muted else "no",
                escape_markup(rule.muted_reason or "-"),
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@boundary_app.command("unmute")
def boundary_unmute(
    pattern_key: Annotated[str, typer.Argument(help="Pattern key to unmute (e.g. github:mail)")],
) -> None:
    """Unmute a previously muted recommendation pattern."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        bstore = DecisionBoundaryStore(decision_boundary_path_for(home))
        if not bstore.unmute(pattern_key, now=now):
            console.print(
                f"[yellow]Pattern not found in boundary rules:[/yellow] "
                f"{escape_markup(pattern_key)}"
            )
            return
        console.print(f"[green]Unmuted pattern:[/green] {escape_markup(pattern_key)}")
    except Exception as exc:
        _handle_error(exc)


@boundary_app.command("focus")
def boundary_focus(
    mode: Annotated[str, typer.Argument(help="'on' or 'off'")],
    minutes: Annotated[
        int | None,
        typer.Option("--minutes", min=1, max=1440, help="Optional duration in minutes"),
    ] = None,
) -> None:
    """Toggle attention-firewall focus mode (silences non-urgent proactive recommendations)."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        low = mode.strip().lower()
        if low not in ("on", "off"):
            raise ConfigError("Expected 'on' or 'off'.")
        bstore = DecisionBoundaryStore(decision_boundary_path_for(home))
        st = bstore.set_focus_mode(low == "on", now=now, duration_minutes=minutes)
        until_note = (
            f" until {st.focus_until.isoformat(timespec='minutes')}"
            if st.focus_until
            else ""
        )
        console.print(
            f"[green]Focus mode {'ON' if st.focus_mode else 'OFF'}[/green]{until_note}"
        )
    except Exception as exc:
        _handle_error(exc)


@bridge_app.command("run")
def bridge_run_cmd(
    inbox_jsonl: Annotated[Path, typer.Argument(help="Inbound JSONL file from remote bridge")],
    outbox_jsonl: Annotated[Path, typer.Argument(help="Outbound JSONL file for sanitized replies")],
    owner: Annotated[
        list[str],
        typer.Option("--owner", help="Authorized owner sender_id (repeatable whitelist)"),
    ],
    channel_id: Annotated[
        str,
        typer.Option("--channel-id", help="Logical remote channel_id"),
    ] = "mobile_bridge",
    consume: Annotated[
        bool,
        typer.Option("--consume", help="Truncate inbox_jsonl after atomic outbox write"),
    ] = False,
    standalone: Annotated[
        bool,
        typer.Option("--standalone", help="Bypass running daemon and process in standalone mode"),
    ] = False,
) -> None:
    """Process an inbound remote JSONL batch through the running Daemon (or standalone router)."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        if not standalone:
            dstatus = asyncio.run(inspect_daemon_status(home))
            if dstatus.running and dstatus.last_error is None:
                from praxis.schemas.channel import (
                    ChannelInboundEnvelope,
                    ChannelMeta,
                    ChannelOutboundEvent,
                    DigestNoticeEvent,
                )

                class _DaemonBridgeRouter:
                    def __init__(self, client: DaemonClient) -> None:
                        self._client = client

                    async def handle_envelope(
                        self, envelope: ChannelInboundEnvelope
                    ) -> list[ChannelOutboundEvent]:
                        return await self._client.handle_envelope(envelope)

                    def sanitize_outbound(
                        self, event: ChannelOutboundEvent, meta: ChannelMeta
                    ) -> ChannelOutboundEvent:
                        _ = meta
                        if isinstance(event, DigestNoticeEvent):
                            return event.model_copy(
                                update={
                                    "title": log_store.redact_text(event.title)[:200],
                                    "items": [log_store.redact_text(i) for i in event.items],
                                }
                            )
                        return event

                async def _run_via_daemon() -> int:
                    client = await DaemonClient.connect(home)
                    try:
                        # Lock this IPC connection to remote_relayed before sending any frames (H2)
                        await client.subscribe(
                            ChannelMeta(
                                channel_id=channel_id,
                                security_tier="remote_relayed",
                                owner_verified=False,
                            )
                        )
                        bridge_live = RemoteBridgeChannel(
                            router=_DaemonBridgeRouter(client),
                            channel_id=channel_id,
                            allowed_owner_ids=owner,
                            remote_allow_host_cmd=False,
                        )
                        return await bridge_live.process_jsonl_file(
                            inbox_jsonl.expanduser().resolve(),
                            outbox_jsonl.expanduser().resolve(),
                            consume_inbox=consume,
                        )
                    finally:
                        await client.close()

                count = asyncio.run(_run_via_daemon())
                console.print(
                    f"[green]Bridge processed {count} frame(s) via live daemon[/green] "
                    f"-> {escape_markup(str(outbox_jsonl))}"
                )
                return
        mrouter = _build_model_router(home, cfg)
        projector = Projector(cfg, log_store, state_store, mrouter.for_role("projector"))
        approval_queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        host_sandbox = HostGatedSandbox(
            host_scripts_path=host_scripts_path_for(home),
            approval_queue=approval_queue,
        )
        worker_runner = _build_worker_runner(
            home,
            cfg,
            log_store,
            index_db,
            wiki_reader,
            state_store,
            approval_queue=approval_queue,
            host_sandbox=host_sandbox,
            model_router=mrouter,
        )
        source_pipeline = SourcePipeline(
            sources_config=load_sources_config(sources_path_for(home)),
            state_store=SourceStateStore(sources_state_path_for(home)),
            log_store=log_store,
            index_db=index_db,
            inbox_dir=inbox_dir_for(home),
            worker_runner=worker_runner,
            llm_client=mrouter.for_role("normalizer"),
        )
        bstore = DecisionBoundaryStore(decision_boundary_path_for(home))
        dstore = DecisionStore(decisions_path_for(home))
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
            source_pipeline=source_pipeline,
            decision_recommender=DecisionRecommender(
                config=cfg,
                home=home,
                log_store=log_store,
                index_db=index_db,
                wiki_reader=wiki_reader,
                state_store=state_store,
                boundary_store=bstore,
                decision_store=dstore,
                llm_client=mrouter.for_role("recommender"),
                checkpoint_store=CheckpointStore(paused_tasks_path_for(home)),
            ),
            decision_executor=DecisionExecutor(
                config=cfg,
                home=home,
                log_store=log_store,
                index_db=index_db,
                decision_store=dstore,
                boundary_store=bstore,
            ),
            worker_runner=worker_runner,
            host_sandbox=host_sandbox,
        )
        blob_store = BlobStore(blobs_dir_for(home))
        router = ChannelRouter(engine=engine, blob_store=blob_store, home=home)
        bridge = RemoteBridgeChannel(
            router=router,
            channel_id=channel_id,
            allowed_owner_ids=owner,
            remote_allow_host_cmd=False,
        )
        count = asyncio.run(
            bridge.process_jsonl_file(
                inbox_jsonl.expanduser().resolve(),
                outbox_jsonl.expanduser().resolve(),
                consume_inbox=consume,
            )
        )
        console.print(
            f"[green]Bridge processed {count} frame(s)[/green] "
            f"-> {escape_markup(str(outbox_jsonl))}"
        )
    except Exception as exc:
        _handle_error(exc)


@model_app.command("list")
def model_list() -> None:
    """List registered LLM model profiles, active selection, per-role routes, and auth status."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        mrouter = _build_model_router(home, cfg)
        statuses = mrouter.list_statuses()
        if not statuses:
            console.print(
                "[dim]No model profiles configured. Run `praxis model discover --register` "
                "or `praxis model add ...`.[/dim]"
            )
            return
        table = Table(title="Configured Model Profiles (~/.praxis/models.toml)")
        table.add_column("Profile", style="bold cyan", no_wrap=True)
        table.add_column("Provider", no_wrap=True)
        table.add_column("Model")
        table.add_column("Locality", no_wrap=True)
        table.add_column("Routes / Active", style="green")
        table.add_column("JSON Mode", no_wrap=True)
        table.add_column("Auth", no_wrap=True)
        for st in statuses:
            tags: list[str] = []
            if st.is_active:
                tags.append("ACTIVE")
            if st.bound_roles:
                tags.append(",".join(st.bound_roles))
            if st.auth_status == "no_key_needed":
                auth_s = "[dim]local (no key)[/dim]"
            elif st.auth_status == "ready":
                auth_s = f"[green]ready[/green] ({escape_markup(st.api_key_env or '')})"
            else:
                auth_s = f"[yellow]missing[/yellow] ({escape_markup(st.api_key_env or '')})"
            table.add_row(
                escape_markup(st.name),
                st.provider,
                escape_markup(st.model),
                st.locality,
                escape_markup(" | ".join(tags) if tags else "-"),
                st.json_mode,
                auth_s,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@model_app.command("add")
def model_add(
    name: Annotated[str, typer.Argument(help="Short profile name (e.g. deepseek, qwen_local)")],
    provider: Annotated[
        ModelProviderKind,
        typer.Option("--provider", help="Wire adapter: openai_compat|ollama|anthropic|gemini"),
    ],
    model: Annotated[str, typer.Option("--model", help="Remote or local model identifier")],
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Override API/server base URL (auto-defaulted if omitted)"),
    ] = None,
    api_key_env: Annotated[
        str | None,
        typer.Option("--api-key-env", help="Env var name holding API key (omit for local models)"),
    ] = None,
    json_mode: Annotated[
        JsonMode | None,
        typer.Option(
            "--json-mode",
            help="JSON mode: json_schema|json_object|prompt_only (auto per provider if omitted)",
        ),
    ] = None,
    max_tokens_param: Annotated[
        MaxTokensParam,
        typer.Option("--max-tokens-param", help="openai_compat: max_tokens|max_completion_tokens"),
    ] = "max_tokens",
    context_window: Annotated[int, typer.Option("--context-window", min=4096)] = 32_768,
    max_output: Annotated[int, typer.Option("--max-output", min=256)] = 4_096,
    timeout_sec: Annotated[float, typer.Option("--timeout", min=5.0)] = 90.0,
    use: Annotated[
        bool,
        typer.Option("--use", help="Also switch active default model to this profile"),
    ] = False,
) -> None:
    """Register or update a pluggable model profile in ~/.praxis/models.toml."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        store = ModelRegistryStore(models_path_for(home))
        resolved_json_mode: JsonMode = (
            json_mode
            if json_mode is not None
            else ("prompt_only" if provider in ("anthropic", "ollama") else "json_object")
        )
        prof = ModelProfile(
            provider=provider,
            model=model,
            base_url=base_url or "",
            api_key_env=(api_key_env or "").strip() or None,
            context_window_tokens=context_window,
            max_output_tokens=max_output,
            max_tokens_param=max_tokens_param,
            json_mode=resolved_json_mode,
            timeout_sec=timeout_sec,
        )
        updated = store.upsert_profile(
            name,
            prof,
            set_active=use,
            legacy_default=cfg.llm.default,
        )
        active_note = " [ACTIVE]" if updated.active == name else ""
        console.print(
            f"[green]Saved model profile:[/green] {escape_markup(name)}{active_note} "
            f"({prof.provider}/{prof.effective_locality()} -> {escape_markup(prof.model)} @ "
            f"{escape_markup(prof.base_url)})"
        )
    except Exception as exc:
        _handle_error(exc)


@model_app.command("use")
def model_use(
    name: Annotated[
        str,
        typer.Argument(help="Profile name to activate (or 'default' with --role to clear route)"),
    ],
    role: Annotated[
        ModelRole | None,
        typer.Option(
            "--role",
            help=f"Optional role route ({'|'.join(ALL_MODEL_ROLES)}); omit to set global active",
        ),
    ] = None,
) -> None:
    """Switch the global active model or bind a specific subsystem role route."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        store = ModelRegistryStore(models_path_for(home))
        if role is not None:
            updated = store.set_route(role, name, legacy_default=cfg.llm.default)
            bound = updated.routes.get(role)
            if bound is None:
                active_esc = escape_markup(updated.active)
                console.print(
                    f"[green]Cleared route:[/green] {role} -> follows active ({active_esc})"
                )
            else:
                console.print(f"[green]Bound route:[/green] {role} -> {escape_markup(bound)}")
            return
        updated = store.set_active(name, legacy_default=cfg.llm.default)
        prof = updated.profiles[name]
        console.print(
            f"[green]Active model switched:[/green] {escape_markup(name)} "
            f"({prof.provider}/{prof.effective_locality()}: {escape_markup(prof.model)})"
        )
        pinned_chat = updated.routes.get("chat")
        if pinned_chat and pinned_chat != name:
            chat_p = updated.profiles[pinned_chat]
            console.print(
                f"[yellow]Note:[/yellow] role 'chat' is pinned to "
                f"{escape_markup(pinned_chat)} ({chat_p.provider}/{chat_p.effective_locality()}) "
                "and overrides active. Run `praxis model use default --role chat` to clear."
            )
    except Exception as exc:
        _handle_error(exc)


@model_app.command("remove")
def model_remove(
    name: Annotated[str, typer.Argument(help="Profile name to remove (must not be active)")],
) -> None:
    """Remove an inactive model profile from ~/.praxis/models.toml."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        store = ModelRegistryStore(models_path_for(home))
        store.remove_profile(name, legacy_default=cfg.llm.default)
        console.print(f"[green]Removed model profile:[/green] {escape_markup(name)}")
    except Exception as exc:
        _handle_error(exc)


@model_app.command("test")
def model_test(
    name: Annotated[
        str | None,
        typer.Argument(help="Optional profile name to probe (defaults to active chat profile)"),
    ] = None,
) -> None:
    """Run a live connectivity + auth + structured JSON probe against a model profile."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        mrouter = _build_model_router(home, cfg)
        res = asyncio.run(mrouter.probe_profile(name))
        if res.ok:
            reply_esc = escape_markup(res.reply_preview)
            console.print(
                f"[green]PASS[/green] {escape_markup(res.profile_name)} "
                f"({res.provider}/{res.locality}: {escape_markup(res.model)}) | "
                f"{res.latency_ms}ms | json_ok={res.json_ok} | reply={reply_esc}"
            )
            return
        console.print(
            f"[bold red]FAIL[/bold red] {escape_markup(res.profile_name)} "
            f"({res.provider}/{res.locality}: {escape_markup(res.model)}) | "
            f"{res.latency_ms}ms\n  {escape_markup(res.error or 'Unknown error')}"
        )
        raise typer.Exit(code=4)
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_error(exc)


@model_app.command("discover")
def model_discover(
    register: Annotated[
        bool,
        typer.Option("--register", help="Register discovered local models into models.toml"),
    ] = False,
    ollama_url: Annotated[
        str,
        typer.Option("--ollama-url", help="Local Ollama base URL"),
    ] = "http://127.0.0.1:11434",
    lmstudio_url: Annotated[
        str,
        typer.Option("--lmstudio-url", help="Local LM Studio OpenAI-compat base URL"),
    ] = "http://127.0.0.1:1234/v1",
) -> None:
    """Probe local Ollama & LM Studio servers and optionally register discovered models."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        found = asyncio.run(
            discover_local_models(ollama_url=ollama_url, lmstudio_url=lmstudio_url)
        )
        if not found:
            console.print(
                "[dim]No running local models detected on "
                f"{escape_markup(ollama_url)} or {escape_markup(lmstudio_url)}.[/dim]"
            )
            return
        table = Table(title=f"Discovered Local Models ({len(found)})")
        table.add_column("Suggested Profile", style="bold cyan", no_wrap=True)
        table.add_column("Engine", no_wrap=True)
        table.add_column("Provider", no_wrap=True)
        table.add_column("Model")
        table.add_column("Base URL")
        for item in found:
            table.add_row(
                escape_markup(item.suggested_profile),
                item.engine_name,
                item.provider,
                escape_markup(item.model),
                escape_markup(item.base_url),
            )
        console.print(table)
        if register:
            store = ModelRegistryStore(models_path_for(home))
            existing_before = store.exists()
            should_auto_activate = not existing_before
            if existing_before:
                cur_reg = store.load(legacy_default=cfg.llm.default)
                discovered_models = {item.model for item in found}
                starter = cur_reg.profiles.get("local_ollama")
                if (
                    cur_reg.active == "local_ollama"
                    and set(cur_reg.profiles.keys()) == {"local_ollama"}
                    and starter is not None
                    and starter.model not in discovered_models
                ):
                    should_auto_activate = True
            for idx, item in enumerate(found):
                prof = ModelProfile(
                    provider=item.provider,
                    model=item.model,
                    base_url=item.base_url,
                    api_key_env=None,
                    context_window_tokens=32_768,
                    max_output_tokens=4_096,
                    max_tokens_param="max_tokens",
                    json_mode="prompt_only",
                )
                store.upsert_profile(
                    item.suggested_profile,
                    prof,
                    set_active=(should_auto_activate and idx == 0),
                    legacy_default=None if not existing_before else cfg.llm.default,
                )
            console.print(
                f"[green]Registered {len(found)} local model profile(s)[/green] "
                f"in {models_path_for(home)}."
            )
            if should_auto_activate:
                first_esc = escape_markup(found[0].suggested_profile)
                console.print(f"[green]Active model set to:[/green] {first_esc}")
            else:
                cur_active = store.load(legacy_default=cfg.llm.default).active
                console.print(
                    f"[dim]Active model remains {escape_markup(cur_active)}; "
                    "run `praxis model use <profile>` to switch.[/dim]"
                )
    except Exception as exc:
        _handle_error(exc)


@app.command("start")
def daemon_start(
    foreground: Annotated[
        bool,
        typer.Option("--foreground", "-f", help="Run daemon in foreground instead of detaching"),
    ] = False,
    no_scheduler: Annotated[
        bool,
        typer.Option("--no-scheduler", help="Disable periodic background Source/Recommender ticks"),
    ] = False,
    sync_interval: Annotated[
        int | None,
        typer.Option("--sync-interval", min=0, help="Override background sync interval (seconds)"),
    ] = None,
) -> None:
    """Start the persistent Praxis Kernel Daemon (zero-port Named Pipe / AF_UNIX IPC)."""
    try:
        home = resolve_praxis_home()
        # Validate config exists before spawning
        load_config(home)
        if foreground:
            from praxis.runtime.daemon_entry import _configure_logging  # pyright: ignore[reportPrivateUsage]

            _configure_logging(daemon_log_path_for(home), foreground=True)
            daemon = build_daemon_for_home(
                home=home,
                scheduler_enabled=not no_scheduler,
                sync_interval_sec=sync_interval,
            )
            console.print(
                f"[green]Running Praxis daemon in foreground[/green] "
                f"(ipc={escape_markup(daemon.ipc_address)}). Press Ctrl+C to stop."
            )
            try:
                asyncio.run(daemon.serve())
            except KeyboardInterrupt:
                console.print("\n[yellow]Praxis daemon stopped by KeyboardInterrupt.[/yellow]")
            return

        desc = spawn_daemon_background(
            home=home,
            scheduler_enabled=not no_scheduler,
            sync_interval_sec=sync_interval,
        )
        console.print(
            f"[green]Praxis daemon started[/green] pid={desc.pid} | "
            f"ipc={escape_markup(desc.ipc_address)} ({desc.ipc_family})\n"
            f"[dim]Log: {escape_markup(desc.log_file)}\n"
            "Attach anytime with `praxis`, inspect with `praxis status`, "
            "or stop with `praxis stop`.[/dim]"
        )
    except Exception as exc:
        _handle_error(exc)


@app.command("stop")
def daemon_stop(
    force: Annotated[
        bool,
        typer.Option("--force", help="Force-terminate daemon PID if graceful shutdown times out"),
    ] = False,
    timeout: Annotated[
        float,
        typer.Option("--timeout", min=1.0, max=120.0, help="Graceful stop wait timeout (seconds)"),
    ] = 12.0,
) -> None:
    """Gracefully stop the running Praxis Kernel Daemon."""
    try:
        home = resolve_praxis_home()
        stopped, msg = asyncio.run(stop_running_daemon(home, force=force, timeout_sec=timeout))
        style = "green" if stopped else "yellow"
        console.print(f"[{style}]{escape_markup(msg)}[/{style}]")
    except Exception as exc:
        _handle_error(exc)


@app.command("restart")
def daemon_restart(
    no_scheduler: Annotated[
        bool,
        typer.Option("--no-scheduler", help="Disable periodic background Source/Recommender ticks"),
    ] = False,
    sync_interval: Annotated[
        int | None,
        typer.Option("--sync-interval", min=0, help="Override background sync interval (seconds)"),
    ] = None,
) -> None:
    """Gracefully stop (if running) and restart the persistent Praxis Kernel Daemon."""
    try:
        home = resolve_praxis_home()
        load_config(home)
        stopped, msg = asyncio.run(stop_running_daemon(home, force=False, timeout_sec=12.0))
        if stopped:
            console.print(f"[dim]{escape_markup(msg)}[/dim]")
        desc = spawn_daemon_background(
            home=home,
            scheduler_enabled=not no_scheduler,
            sync_interval_sec=sync_interval,
        )
        console.print(
            f"[green]Praxis daemon restarted[/green] pid={desc.pid} | "
            f"ipc={escape_markup(desc.ipc_address)} ({desc.ipc_family})"
        )
    except Exception as exc:
        _handle_error(exc)


def _tail_file_lines(path: Path, max_lines: int) -> list[str]:
    """Read last `max_lines` from EOF in bounded chunks without loading huge logs into RAM."""
    chunk_size = 8192
    with path.open("rb") as fp:
        fp.seek(0, 2)
        pos = fp.tell()
        buf = bytearray()
        newline_count = 0
        while pos > 0 and newline_count <= max_lines:
            read_sz = min(chunk_size, pos)
            pos -= read_sz
            fp.seek(pos)
            data = fp.read(read_sz)
            buf[:0] = data
            newline_count += data.count(b"\n")
            if len(buf) >= 2 * 1024 * 1024:
                break
    return bytes(buf).decode("utf-8", errors="replace").splitlines()[-max_lines:]


@app.command("logs")
def daemon_logs(
    lines: Annotated[int, typer.Option("--lines", "-n", min=1, max=2000)] = 50,
    follow: Annotated[bool, typer.Option("--follow", "-f", help="Stream new log lines")] = False,
) -> None:
    """View recent lines from the Praxis Kernel Daemon log (~/.praxis/logs/daemon.log)."""
    try:
        home = resolve_praxis_home()
        log_path = daemon_log_path_for(home)
        if not log_path.is_file():
            console.print(f"[dim]Daemon log not found yet: {escape_markup(str(log_path))}[/dim]")
            return
        for line in _tail_file_lines(log_path, lines):
            console.print(escape_markup(line))
        if not follow:
            return
        console.print("[dim]--- Following daemon log (Ctrl+C to stop) ---[/dim]")
        with log_path.open("r", encoding="utf-8", errors="replace") as fp:
            fp.seek(0, 2)
            try:
                while True:
                    chunk = fp.readline()
                    if chunk:
                        console.print(escape_markup(chunk.rstrip("\r\n")))
                    else:
                        time.sleep(0.25)
            except KeyboardInterrupt:
                return
    except Exception as exc:
        _handle_error(exc)


@device_app.command("list")
def device_list() -> None:
    """List paired E2EE mobile devices in ~/.praxis/mobile/devices.json."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        store = MobileDeviceStore(mobile_dir_for(home))
        host = store.ensure_host_identity(now=datetime.now(cfg.timezone.zoneinfo()))
        console.print(
            f"[bold cyan]Host ID:[/bold cyan] {escape_markup(host.host_id)}  |  "
            f"[dim]PubKey: {escape_markup(host.public_key_raw_b64[:24])}...[/dim]"
        )
        devices = store.list_devices()
        if not devices:
            console.print(
                "[dim]No paired mobile devices yet. Run `praxis device pair --relay wss://...`[/dim]"
            )
            return
        table = Table(title="Paired E2EE Mobile Devices")
        table.add_column("Device ID", style="cyan", no_wrap=True)
        table.add_column("Name", style="bold")
        table.add_column("Channel ID", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Last Seen")
        for d in devices:
            st = "[red]REVOKED[/red]" if d.revoked else "[green]active[/green]"
            seen = d.last_seen_at.isoformat(timespec="seconds") if d.last_seen_at else "-"
            table.add_row(
                escape_markup(d.device_id),
                escape_markup(d.name),
                escape_markup(d.channel_id),
                st,
                seen,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)


@device_app.command("pair")
def device_pair(
    relay: Annotated[
        str | None,
        typer.Option("--relay", help="WSS relay URL (defaults to [mobile].relay_url)"),
    ] = None,
    pwa_origin: Annotated[
        str | None,
        typer.Option("--pwa-origin", help="HTTPS origin of your hosted PWA (e.g. https://praxis.example.com)"),
    ] = None,
    name: Annotated[str, typer.Option("--name", help="Friendly device name hint")] = "android",
    ttl: Annotated[int, typer.Option("--ttl", min=30, max=1800, help="Offer TTL in seconds")] = 300,
) -> None:
    """Create a one-time E2EE pairing code & link for your Android PWA / mobile client."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        relay_url = (relay or cfg.mobile.relay_url).strip()
        if not relay_url:
            raise ConfigError(
                "Provide `--relay wss://<your-domain>/ws` or set `[mobile] relay_url` "
                "in config.toml."
            )
        now = datetime.now(cfg.timezone.zoneinfo())
        store = MobileDeviceStore(mobile_dir_for(home))
        offer = store.create_pairing_offer(
            relay_url=relay_url,
            now=now,
            device_name_hint=name,
            ttl_sec=ttl,
        )
        offer_b64 = b64u_encode(offer.model_dump_json().encode("utf-8"))
        origin = (pwa_origin or cfg.mobile.pwa_origin).strip().rstrip("/")
        if not origin:
            if relay_url.startswith("wss://"):
                origin = "https://" + relay_url[6:].split("/", 1)[0]
            elif relay_url.startswith("ws://"):
                origin = "http://" + relay_url[5:].split("/", 1)[0]
        # Put pairing payload in URL fragment (#pair=...) so it is NEVER sent to server access logs!
        pair_url = f"{origin}/#pair={offer_b64}" if origin else f"#pair={offer_b64}"
        console.print(
            f"[bold green]One-Time E2EE Pairing Offer Created[/bold green] "
            f"(expires {offer.expires_at.isoformat(timespec='seconds')})\n"
            f"[bold]Host ID:[/bold] {escape_markup(offer.host_id)}\n"
            f"[bold]Relay:[/bold]   {escape_markup(offer.relay_url)}\n\n"
            f"[bold cyan]Pairing URL (fragment stays client-side, never hits server logs):"
            f"[/bold cyan]\n"
            f"{escape_markup(pair_url)}\n\n"
            f"[bold]Raw Pairing Code (paste into PWA setup screen):[/bold]\n"
            f"{escape_markup(offer_b64)}"
        )
    except Exception as exc:
        _handle_error(exc)


@device_app.command("revoke")
def device_revoke(
    device_id: Annotated[str, typer.Argument(help="Device ID, prefix, or channel_id to revoke")],
) -> None:
    """Immediately revoke a paired mobile device (kills its E2EE session & blocks reconnect)."""
    try:
        home = resolve_praxis_home()
        store = MobileDeviceStore(mobile_dir_for(home))
        revoked = store.revoke_device(device_id)
        console.print(
            f"[yellow]Revoked mobile device:[/yellow] {escape_markup(revoked.device_id)} "
            f"({escape_markup(revoked.name)} / {escape_markup(revoked.channel_id)})"
        )
    except Exception as exc:
        _handle_error(exc)


@gateway_app.command("run")
def gateway_run(
    relay: Annotated[
        str | None,
        typer.Option("--relay", help="WSS relay URL (defaults to [mobile].relay_url)"),
    ] = None,
    host_token_env: Annotated[
        str | None,
        typer.Option("--host-token-env", help="Env var holding RELAY_HOST_TOKEN"),
    ] = None,
) -> None:
    """Run the outbound E2EE Mobile Gateway in the foreground (connects Relay <-> PraxisDaemon)."""
    try:
        home, cfg, _, _, _, _ = _build_runtime()
        relay_url = (relay or cfg.mobile.relay_url).strip()
        if not relay_url:
            raise ConfigError(
                "Provide `--relay wss://<your-domain>/ws` or set `[mobile] relay_url` "
                "in config.toml."
            )
        token_env = host_token_env or cfg.mobile.relay_host_token_env
        relay_token = SecretResolver(env_path_for(home)).get_optional(token_env)
        gw = MobileE2EEGateway(
            home=home,
            config=cfg,
            relay_url=relay_url,
            relay_host_token=relay_token,
        )
        console.print(
            f"[green]Running E2EE Mobile Gateway[/green] "
            f"host={escape_markup(gw.host_identity.host_id)} "
            f"-> {escape_markup(relay_url)}. Press Ctrl+C to stop."
        )
        try:
            asyncio.run(gw.run_forever())
        except KeyboardInterrupt:
            console.print("\n[yellow]E2EE Mobile Gateway stopped.[/yellow]")
    except Exception as exc:
        _handle_error(exc)


@secret_app.command("set")
def secret_set(
    name: Annotated[str, typer.Argument(help="Secret env var name (e.g. OPENAI_API_KEY)")],
    value: Annotated[
        str | None,
        typer.Option("--value", help="Secret value (omit to prompt securely without echo)"),
    ] = None,
) -> None:
    """Encrypt and store an API secret in Windows DPAPI vault (~/.praxis/secrets.dpapi.json)."""
    try:
        home = resolve_praxis_home()
        raw_val = value if value is not None else typer.prompt(f"Value for {name}", hide_input=True)
        resolver = SecretResolver(env_path_for(home))
        resolver.set_dpapi_secret(name, raw_val)
        console.print(
            f"[green]Stored encrypted secret[/green] {escape_markup(name.strip())} "
            f"in {escape_markup(str(resolver.dpapi_file))}"
        )
    except Exception as exc:
        _handle_error(exc)


@secret_app.command("list")
def secret_list() -> None:
    """List secret names stored in the encrypted DPAPI vault (values are never printed)."""
    try:
        home = resolve_praxis_home()
        names = SecretResolver(env_path_for(home)).list_dpapi_secret_names()
        if not names:
            console.print("[dim]No secrets stored in DPAPI vault.[/dim]")
            return
        for item in names:
            console.print(f"• {escape_markup(item)}")
    except Exception as exc:
        _handle_error(exc)


@secret_app.command("delete")
def secret_delete(
    name: Annotated[str, typer.Argument(help="Secret name to remove from DPAPI vault")],
) -> None:
    """Delete a secret from the encrypted DPAPI vault."""
    try:
        home = resolve_praxis_home()
        removed = SecretResolver(env_path_for(home)).delete_dpapi_secret(name)
        if removed:
            console.print(f"[yellow]Deleted secret:[/yellow] {escape_markup(name.strip())}")
        else:
            console.print(f"[dim]Secret not found:[/dim] {escape_markup(name.strip())}")
    except Exception as exc:
        _handle_error(exc)


@app.command("map")
def arch_map(
    check: Annotated[
        bool,
        typer.Option("--check", help="Validate manifest vs source tree drift and exit non-zero."),
    ] = False,
    build: Annotated[
        bool,
        typer.Option("--build", help="Regenerate offline interactive HTML map from live scan."),
    ] = False,
    open_browser: Annotated[
        bool,
        typer.Option("--open", help="Open the generated offline HTML map in your browser."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Custom output path for generated HTML map."),
    ] = None,
    repo: Annotated[
        Path | None,
        typer.Option("--repo", help="Praxis repository root (auto-detected by default)."),
    ] = None,
) -> None:
    """Inspect, validate, or regenerate the C-level living architecture map."""
    try:
        repo_root = detect_repo_root(repo)
        report = scan_and_validate_architecture(repo_root)

        organ_names = {o.id: o.short_name for o in report.spec.organs}
        table = Table(title="Praxis Living Architecture Map")
        table.add_column("#", style="bold cyan", justify="right", no_wrap=True)
        table.add_column("核心部件", style="bold")
        table.add_column("Python", justify="right", no_wrap=True)
        table.add_column("Rust/PWA", justify="right", no_wrap=True)
        table.add_column("Symbols", justify="right", no_wrap=True)
        table.add_column("LOC", justify="right", no_wrap=True)
        table.add_column("AST 依赖")
        for o in report.spec.organs:
            st = report.stats_by_organ[o.id]
            deps = (
                ", ".join(f"{organ_names.get(k, k)}({v})" for k, v in st.depends_on.items())
                or "-"
            )
            table.add_row(
                str(o.number),
                o.name,
                str(st.python_files),
                str(st.aux_files),
                str(st.public_symbols),
                f"{st.total_lines:,}",
                deps,
            )
        console.print(table)

        total_interfaces = sum(len(o.interfaces) for o in report.spec.organs)
        total_symbols = sum(st.public_symbols for st in report.stats_by_organ.values())
        passed_forbidden = sum(
            1
            for ev in report.boundary_evaluations
            if ev.rule.status == "forbidden" and ev.eval_status == "pass"
        )
        if report.watch_findings:
            console.print("[bold yellow]Architecture audit watch items:[/bold yellow]")
            for ev in report.watch_findings:
                src_name = organ_names.get(ev.rule.source, ev.rule.source)
                tgt_name = organ_names.get(ev.rule.target, ev.rule.target)
                console.print(
                    f"  [yellow]•[/yellow] {escape_markup(f'[{ev.rule.id}]')} "
                    f"{escape_markup(src_name)} -> {escape_markup(tgt_name)} "
                    f"({len(ev.edges)} file edges)"
                )

        if not report.is_valid:
            console.print("[bold red]Architecture map drift detected:[/bold red]")
            for err in report.error_messages():
                console.print(f"  [red]•[/red] {escape_markup(err)}")
            if check or build or output is not None:
                raise typer.Exit(code=1)
        else:
            console.print(
                f"[green]Zero drift verified[/green] "
                f"({len(report.spec.organs)} organs · {len(report.spec.lifelines)} lifelines · "
                f"{total_interfaces} interfaces · {total_symbols} public symbols · "
                f"{passed_forbidden} forbidden rules passed · "
                f"{len(report.watch_findings)} watch · "
                f"manifest: {escape_markup(str(report.manifest_path))})"
            )

        html_path: Path | None = None
        if build or output is not None:
            html_path = write_architecture_html(report, output_path=output)
            console.print(f"[green]Built offline HTML map:[/green] {escape_markup(str(html_path))}")
        elif open_browser:
            default_html = repo_root / DEFAULT_MAP_HTML_REL
            html_path = (
                default_html
                if default_html.is_file()
                else write_architecture_html(report, output_path=default_html)
            )

        if open_browser and html_path is not None:
            webbrowser.open(html_path.resolve().as_uri())
            console.print(f"[cyan]Opened in browser:[/cyan] {escape_markup(str(html_path))}")
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_error(exc)

