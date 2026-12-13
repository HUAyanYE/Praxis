"""Thin Typer CLI entrypoint for Praxis (exit codes: 0 ok, 2 config/arg, 3 guard, 4 LLM)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import subprocess
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from praxis.chat import (
    ChatEngine,
    print_approvals_table,
    print_distill_result,
    print_ticket_detail,
    run_interactive_chat,
)
from praxis.config import (
    PraxisConfig,
    approvals_path_for,
    backends_dir_for,
    config_path_for,
    distill_queue_path_for,
    host_scripts_path_for,
    leases_path_for,
    load_config,
    paused_tasks_path_for,
    render_default_config_toml,
    resolve_praxis_home,
    roles_dir_for,
    skills_dir_for,
    spaces_path_for,
    state_path_for,
    telemetry_runs_path_for,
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
from praxis.gatekeeper.wiki_patcher import apply_patch_payload
from praxis.llm.client import LLMClient
from praxis.memory.distiller import Distiller
from praxis.memory.projector import Projector
from praxis.schemas.approval import (
    ActionType,
    ApprovalTicket,
    BudgetExtendActionPayload,
    HostCmdActionPayload,
    JitEscalateActionPayload,
    WikiPatchActionPayload,
)
from praxis.schemas.log import HumanNotePayload, LogEvent, TrustLevel, extract_searchable_text
from praxis.schemas.telemetry import TelemetryStore
from praxis.schemas.worker import SandboxProfile, SizeTier, WorkerBudget, WorkerInvocation
from praxis.storage.atomic import atomic_write_text
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore, dump_state_yaml
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.bottlenecks import analyze_bottlenecks
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.registry import BackendRegistry
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import HostGatedSandbox, clean_worktrees, execute_host_cmd_payload
from praxis.workers.skills import (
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
app.add_typer(index_app, name="index")
app.add_typer(worktree_app, name="worktree")
app.add_typer(backend_app, name="backend")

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
    lease_store = CapabilityLeaseStore(leases_path_for(home))
    checkpoint_store = CheckpointStore(paused_tasks_path_for(home))
    tz = cfg.timezone.zoneinfo()

    def _exec_wiki_patch(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, WikiPatchActionPayload):
            raise TypeError(f"Expected WikiPatchActionPayload, got {type(payload).__name__}")
        return apply_patch_payload(cfg.paths.wiki_dir, payload)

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
    )


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Run permanent interactive continuous-stream console when invoked with no subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        llm = LLMClient(cfg.llm.default)
        projector = Projector(cfg, log_store, state_store, llm)
        approval_queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        distiller = Distiller(
            config=cfg,
            log_store=log_store,
            state_store=state_store,
            wiki_reader=wiki_reader,
            approval_queue=approval_queue,
            llm_client=llm,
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
        )
        engine = ChatEngine(
            config=cfg,
            log_store=log_store,
            index_db=index_db,
            wiki_reader=wiki_reader,
            state_store=state_store,
            llm_client=llm,
            projector=projector,
            approval_queue=approval_queue,
            distiller=distiller,
            worker_runner=worker_runner,
            host_sandbox=host_sandbox,
        )
        asyncio.run(run_interactive_chat(engine, console))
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
        _, cfg, log_store, _, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = LLMClient(cfg.llm.default)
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
        _, cfg, log_store, _, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = LLMClient(cfg.llm.default)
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
        _, cfg, log_store, _, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        state = state_store.load_state(now=now)
        backlog = log_store.count_after(state.last_log_cursor)
        yaml_len = len(dump_state_yaml(state))
        budget = cfg.l1.warn_char_budget

        if as_json:
            payload = {
                "state": state.model_dump(mode="json"),
                "unprojected_backlog": backlog,
                "yaml_chars": yaml_len,
                "warn_char_budget": budget,
            }
            console.print(json.dumps(payload, ensure_ascii=False, indent=2))
            return

        console.print(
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
        llm = LLMClient(cfg.llm.default)
        approval_queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        distiller = Distiller(
            config=cfg,
            log_store=log_store,
            state_store=state_store,
            wiki_reader=wiki_reader,
            approval_queue=approval_queue,
            llm_client=llm,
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
    approval_id: Annotated[str, typer.Argument(help="26-char ULID of pending wiki patch ticket")],
    instruction: Annotated[str, typer.Argument(help="Owner revision instruction for the Agent")],
) -> None:
    """Ask the Agent to revise a pending distill draft per your instruction and emit a new diff."""
    try:
        home, cfg, log_store, index_db, wiki_reader, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        llm = LLMClient(cfg.llm.default)
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        distiller = Distiller(
            config=cfg,
            log_store=log_store,
            state_store=state_store,
            wiki_reader=wiki_reader,
            approval_queue=queue,
            llm_client=llm,
        )
        res = asyncio.run(distiller.revise_ticket(approval_id, instruction=instruction, now=now))
        console.print(f"[green]Revised[/green] (old ticket {approval_id} superseded)")
        print_distill_result(console, res, now=now)
        for new_ticket in res.tickets_created:
            print_ticket_detail(console, new_ticket)
    except Exception as exc:
        _handle_error(exc)


@app.command()
def approve(
    approval_id: Annotated[str, typer.Argument(help="26-char ULID of pending approval ticket")],
    note: Annotated[str | None, typer.Option("--note", help="Optional decision note")] = None,
) -> None:
    """Verify TTL, SHA-256 payload hash, and optimistic lock, then execute approval ticket."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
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
) -> WorkerRunner:
    llm = LLMClient(cfg.llm.default)
    projector = Projector(cfg, log_store, state_store, llm)
    queue = (
        approval_queue
        if approval_queue is not None
        else _build_approval_queue(home, cfg, log_store, index_db, state_store)
    )
    telemetry_store = TelemetryStore(telemetry_runs_path_for(home))
    lease_store = CapabilityLeaseStore(leases_path_for(home))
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
        table.add_column("Private", style="yellow")
        table.add_column("Source", style="dim")
        table.add_column("Description")
        for s in skills:
            source = "built-in" if s.is_builtin else str(s.source_dir)
            table.add_row(
                s.name,
                "yes" if s.contains_private_data else "no",
                source,
                s.description,
            )
        console.print(table)
    except Exception as exc:
        _handle_error(exc)
