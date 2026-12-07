"""Thin Typer CLI entrypoint for Praxis (exit codes: 0 ok, 2 config/arg, 3 guard, 4 LLM)."""

from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from praxis.chat import (
    ChatEngine,
    edit_ticket_in_editor,
    print_approvals_table,
    print_ticket_detail,
    run_interactive_chat,
)
from praxis.config import (
    PraxisConfig,
    approvals_path_for,
    config_path_for,
    distill_queue_path_for,
    load_config,
    render_default_config_toml,
    resolve_praxis_home,
    state_path_for,
)
from praxis.errors import (
    ConfigError,
    LLMProjectionError,
    PraxisError,
    SensitiveDataBlockedError,
)
from praxis.gatekeeper.approvals import ActionExecutor, ApprovalQueue
from praxis.gatekeeper.wiki_patcher import apply_patch_payload
from praxis.llm.client import LLMClient
from praxis.memory.distiller import Distiller
from praxis.memory.projector import Projector
from praxis.schemas.approval import ActionType, ApprovalTicket, WikiPatchActionPayload
from praxis.schemas.log import HumanNotePayload, LogEvent, TrustLevel, extract_searchable_text
from praxis.storage.atomic import atomic_write_text
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore, dump_state_yaml
from praxis.storage.wiki_reader import WikiReader

app = typer.Typer(
    name="praxis",
    help="Praxis — Personal Agent micro-kernel.",
    no_args_is_help=False,
)
index_app = typer.Typer(help="Manage disposable derived SQLite FTS5 index.")
app.add_typer(index_app, name="index")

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
    def _exec_wiki_patch(ticket: ApprovalTicket) -> str:
        payload = ticket.action_payload
        if not isinstance(payload, WikiPatchActionPayload):
            raise TypeError(f"Expected WikiPatchActionPayload, got {type(payload).__name__}")
        return apply_patch_payload(cfg.paths.wiki_dir, payload)

    executors: dict[ActionType, ActionExecutor] = {
        "wiki_apply_patch": _exec_wiki_patch,
    }
    return ApprovalQueue(
        approvals_path=approvals_path_for(home),
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        default_ttl_hours=cfg.gatekeeper.default_approval_ttl_hours,
        executors=executors,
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
        engine = ChatEngine(
            config=cfg,
            log_store=log_store,
            index_db=index_db,
            wiki_reader=wiki_reader,
            state_store=state_store,
            llm_client=llm,
            projector=projector,
            approval_queue=approval_queue,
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
        taint_str = "[bold red]TAINTED[/bold red]" if res.tainted else "[green]clean[/green]"
        console.print(
            f"events={res.events_scanned} candidates={res.candidates_scanned} "
            f"wiki_read={len(res.wiki_files_read)} tickets={len(res.tickets_created)} "
            f"conflicts={len(res.belief_conflicts)} taint={taint_str}"
        )
        if res.nothing_to_distill_reason:
            console.print(f"[dim]{res.nothing_to_distill_reason}[/dim]")
        if res.belief_conflicts:
            console.print("\n[bold yellow]Belief Conflicts Detected:[/bold yellow]")
            for c in res.belief_conflicts:
                console.print(
                    f"  - [cyan]{c.wiki_rel_path}[/cyan] (log={c.new_evidence_log_id}): "
                    f"{c.conflict_explanation} -> {c.suggested_direction}"
                )
        if res.tickets_created:
            print_approvals_table(
                console,
                res.tickets_created,
                now=now,
                title="Enqueued Distill Approvals",
            )
            console.print(
                "[dim]使用 `praxis approvals <id>` 查看完整 Diff，"
                "使用 `praxis edit <id>` 在编辑器中修改草稿，"
                "使用 `praxis approve <id>` 放行落盘。[/dim]"
            )
        for warn in res.warnings:
            console.print(f"[yellow]Warning:[/yellow] {warn}")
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
def edit(
    approval_id: Annotated[str, typer.Argument(help="26-char ULID of pending wiki patch ticket")],
    editor: Annotated[
        str | None,
        typer.Option("--editor", help="Override editor command (e.g. 'code --wait' or 'notepad')"),
    ] = None,
) -> None:
    """Open a pending distill draft in your text editor, then recompute diff and payload hash."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        edit_ticket_in_editor(
            queue,
            approval_id,
            wiki_dir=cfg.paths.wiki_dir,
            now=now,
            console=console,
            configured_editor=editor or cfg.gatekeeper.editor,
        )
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
    reason: Annotated[str, typer.Option("--reason", help="Why this proposal is rejected")],
) -> None:
    """Reject a pending approval ticket and log owner-trusted feedback to PersonalLog."""
    try:
        home, cfg, log_store, index_db, _, state_store = _build_runtime()
        now = datetime.now(cfg.timezone.zoneinfo())
        queue = _build_approval_queue(home, cfg, log_store, index_db, state_store)
        ticket = queue.reject(approval_id, reason=reason, now=now)
        console.print(
            f"[yellow]Rejected:[/yellow] {ticket.approval_id} "
            f"(logged owner feedback into PersonalLog)"
        )
    except Exception as exc:
        _handle_error(exc)
