"""Unified Ephemeral Worker Runner, real Checkpoint Resume, Exit Hook, and Telemetry writer."""

from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from praxis.config import PraxisConfig
from praxis.errors import SensitiveDataBlockedError, WorkerConfigError, WorkerError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.leases import CapabilityLeaseStore
from praxis.llm.client import LLMClientProtocol
from praxis.memory.context_packer import pack_external_worker_prompt, pack_worker_context
from praxis.memory.projector import Projector
from praxis.models.router import RoleBoundLLMClient
from praxis.schemas.approval import JitEscalateActionPayload
from praxis.schemas.backend_manifest import CompiledEnforcement, SpacesRegistryConfig
from praxis.schemas.log import (
    HumanNotePayload,
    LogEvent,
    SystemAuditPayload,
    WorkerOutcomePayload,
)
from praxis.schemas.telemetry import RunMetric, RunMetricOutcome, TelemetryStore
from praxis.schemas.worker import WorkerInvocation, WorkerReturn
from praxis.storage.atomic import atomic_write_text
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.adapters import check_advisory_fail_closed, resolve_policy_skills
from praxis.workers.checkpoints import CheckpointStore, PausedTaskCheckpoint
from praxis.workers.external_cli import (
    WorktreeGitEvidence,
    build_external_cli_argv,
    collect_worktree_git_evidence,
    run_external_detached,
    run_external_interactive_attached,
)
from praxis.workers.inhouse import (
    JitEscalateCallback,
    SoftPauseCallback,
    run_inhouse_readonly_worker,
)
from praxis.workers.registry import BackendRegistry
from praxis.workers.sandbox import (
    PROMPT_FILENAME,
    ActiveTimer,
    HostGatedSandbox,
    ToolReadonlySandbox,
    build_sanitized_env,
    ensure_info_exclude,
    prepare_worktree_native,
)
from praxis.workers.skills import (
    DEFAULT_EXTERNAL_ROLE,
    resolve_worker_role_and_skills,
    should_inline_inhouse_skills,
)
from praxis.workers.spaces import resolve_space
from praxis.workers.web import WebReadonlySandbox

_LONG_PROMPT_SPILL_THRESHOLD = 6000
ESCALATION_REQUEST_FILENAME = ".praxis_escalation_request.json"

EXIT_HOOK_SYSTEM_PROMPT = """你是 Praxis 的 Ephemeral Worker 退出归流器（Exit Hook Squash Merge）。
请综合任务规格（Spec）、worktree 的真实 git diff 铁证、以及用户的补充结论（如有），
提炼一份简洁、高保真、去废话的结果摘要（summary）和关键产物列表（artifacts）。
严禁编造 git diff 或输出中未出现的修改。"""


class _ExitHookDigest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    summary: str = Field(min_length=1, max_length=16_000)
    artifacts: list[str] = Field(default_factory=list[str])


def _map_worker_status_to_log_status(
    status: str,
) -> Literal["succeeded", "failed", "aborted_loop", "detached_completed"]:
    if status == "succeeded":
        return "succeeded"
    if status == "aborted_loop":
        return "aborted_loop"
    if status == "detached_completed":
        return "detached_completed"
    return "failed"


def _map_worker_status_to_metric_outcome(
    status: str,
    *,
    paused_resumed: bool,
) -> RunMetricOutcome:
    if status == "aborted_loop":
        return "aborted_loop"
    if status in ("succeeded", "detached_completed"):
        return "paused_resumed" if paused_resumed else "succeeded"
    return "failed"


class WorkerRunner:
    """Unified dual-mode Ephemeral Worker scheduler with Exit Hook, JIT leases, and real resume."""

    def __init__(
        self,
        *,
        config: PraxisConfig,
        log_store: LogStore,
        index_db: IndexDB,
        wiki_reader: WikiReader,
        state_store: StateStore,
        approval_queue: ApprovalQueue,
        telemetry_store: TelemetryStore,
        llm_client: LLMClientProtocol,
        projector: Projector,
        roles_dir: Path,
        skills_dir: Path | None = None,
        lease_store: CapabilityLeaseStore | None = None,
        checkpoint_store: CheckpointStore | None = None,
        backend_registry: BackendRegistry | None = None,
        spaces_config: SpacesRegistryConfig | None = None,
        web_sandbox: WebReadonlySandbox | None = None,
        host_sandbox: HostGatedSandbox | None = None,
        now_fn: Callable[[], datetime] | None = None,
        clock_fn: Callable[[], float] | None = None,
        interactive_runner: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
    ) -> None:
        self.config = config
        self.log_store = log_store
        self.index_db = index_db
        self.wiki_reader = wiki_reader
        self.state_store = state_store
        self.approval_queue = approval_queue
        self.telemetry_store = telemetry_store
        self.llm_client = llm_client
        self.projector = projector
        self.roles_dir = roles_dir
        self.skills_dir = skills_dir if skills_dir is not None else roles_dir.parent / "skills"
        self.lease_store = lease_store
        self.checkpoint_store = checkpoint_store
        self.backend_registry = (
            backend_registry
            if backend_registry is not None
            else BackendRegistry(
                backends_dir=roles_dir.parent / "backends",
                backends_config=config.workers.backends,
            )
        )
        self.spaces_config = spaces_config if spaces_config is not None else SpacesRegistryConfig()
        self.web_sandbox = web_sandbox if web_sandbox is not None else WebReadonlySandbox()
        self.host_sandbox = host_sandbox
        self._now_fn = now_fn or (lambda: datetime.now(self.config.timezone.zoneinfo()))
        self._clock_fn = clock_fn
        self._interactive_runner = interactive_runner

    def _new_timer(self, *, initial_elapsed: float = 0.0) -> ActiveTimer:
        if self._clock_fn is not None:
            return ActiveTimer(clock=self._clock_fn, initial_elapsed=initial_elapsed)
        return ActiveTimer(initial_elapsed=initial_elapsed)

    def _safe_index_upsert(self, ev: LogEvent) -> None:
        with contextlib.suppress(Exception):
            self.index_db.upsert(ev)

    async def _synthesize_exit_digest(
        self,
        *,
        invocation: WorkerInvocation,
        git_evidence: WorktreeGitEvidence | None,
        raw_output: str,
        owner_note: str | None,
    ) -> _ExitHookDigest:
        parts = [f"## [Task Spec]\n{invocation.spec}"]
        if git_evidence is not None:
            parts.append(
                f"## [Git Status]\n{git_evidence.status_short or '(clean)'}\n\n"
                f"## [Git Diff Stat]\n{git_evidence.diff_stat or '(none)'}\n\n"
                f"## [Git Diff Excerpt]\n{git_evidence.diff_excerpt or '(none)'}"
            )
        if raw_output.strip():
            parts.append(f"## [Worker Output Tail]\n{raw_output.strip()[:6000]}")
        if owner_note and owner_note.strip():
            parts.append(f"## [Owner Supplement (trust=owner)]\n{owner_note.strip()}")

        try:
            res = await self.llm_client.complete_json(
                system_prompt=EXIT_HOOK_SYSTEM_PROMPT,
                user_prompt="\n\n".join(parts),
                response_model=_ExitHookDigest,
                temperature=0.0,
            )
            return res.parsed
        except Exception:
            fallback_artifacts = git_evidence.changed_files if git_evidence is not None else []
            tail_excerpt = raw_output.strip()[-800:] if raw_output.strip() else ""
            fallback_summary = (
                f"Worker {invocation.backend} ({invocation.mode}) finished. "
                f"Changed files: {', '.join(fallback_artifacts) or 'none'}."
            )
            if tail_excerpt:
                fallback_summary += f"\nOutput tail:\n{tail_excerpt}"
            return _ExitHookDigest(summary=fallback_summary[:16_000], artifacts=fallback_artifacts)

    def _verify_policy_integrity(
        self,
        wt_path: Path,
        enforcement: CompiledEnforcement,
    ) -> list[str]:
        tampered: list[str] = []
        for rel_file, expected_sha in enforcement.integrity_hashes.items():
            target = wt_path / rel_file
            if not target.is_file():
                tampered.append(f"{rel_file} (deleted)")
                continue
            actual_sha = "sha256:" + hashlib.sha256(target.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                tampered.append(f"{rel_file} (modified)")
        return tampered

    def _consume_escalation_request_file(self, wt_path: Path) -> tuple[list[str], str]:
        req_file = wt_path / ESCALATION_REQUEST_FILENAME
        if not req_file.is_file():
            return [], ""
        raw = ""
        try:
            raw = req_file.read_text(encoding="utf-8-sig", errors="replace").strip()
        finally:
            req_file.unlink(missing_ok=True)
        if not raw:
            return [], ""
        try:
            parsed: object = json.loads(raw)
        except ValueError:
            return [], ""
        if not isinstance(parsed, dict):
            return [], ""
        d = cast(dict[str, Any], parsed)
        raw_skills: object = d.get("skills")
        skills: list[str] = []
        if isinstance(raw_skills, list):
            for item in cast(list[object], raw_skills):
                s = str(item).strip()
                if s and "*" not in s and "?" not in s and s not in skills:
                    skills.append(s)
        justification = str(d.get("justification") or "").strip()[:300]
        return skills, justification

    async def _finalize_exit_hook(
        self,
        *,
        invocation: WorkerInvocation,
        worker_return: WorkerReturn,
        paused_resumed: bool,
        model_label: str,
        role_name: str | None = None,
        space_name: str | None = None,
        skills_used: list[str] | None = None,
        owner_note: str | None = None,
        base_sha: str = "",
        run_projector: bool = True,
    ) -> WorkerReturn:
        """Mandatory Exit Hook: checkpoint save on pause, or Log + Telemetry + L1."""
        now = self._now_fn()

        # Persist durable checkpoint when paused so `praxis approve` + `praxis resume` truly work
        if (
            worker_return.status == "paused"
            and worker_return.approval_id is not None
            and self.checkpoint_store is not None
        ):
            pause_reason: Literal["budget_extend", "jit_escalate"] = "budget_extend"
            try:
                paused_ticket = self.approval_queue.get(worker_return.approval_id)
                if paused_ticket.action_type == "jit_escalate":
                    pause_reason = "jit_escalate"
            except Exception:
                pass
            self.checkpoint_store.save(
                PausedTaskCheckpoint(
                    task_id=invocation.task_id,
                    invocation=invocation,
                    worktree_path=worker_return.worktree_path,
                    base_sha=base_sha,
                    elapsed_sec=round(worker_return.active_sec, 3),
                    cost_usd=worker_return.cost_usd,
                    approval_id=worker_return.approval_id,
                    paused_at=now,
                    pause_reason=pause_reason,
                    extended=False,
                )
            )
            return worker_return

        # Revoke any single-task JIT leases on terminal exit
        if self.lease_store is not None:
            self.lease_store.revoke_task_leases(invocation.task_id)

        # 1. Worker outcome & telemetry FIRST so a blocked owner_note never drops execution records
        repo_name = invocation.target_repo.name if invocation.target_repo is not None else None
        effective_space = space_name if space_name is not None else invocation.space
        outcome_ev = LogEvent(
            id=new_ulid(now),
            ts=now,
            kind="worker_outcome",
            trust=worker_return.trust,
            payload=WorkerOutcomePayload(
                task_id=invocation.task_id,
                backend=invocation.backend,
                status=_map_worker_status_to_log_status(worker_return.status),
                summary=worker_return.summary,
                repo=repo_name,
                space=effective_space,
                artifacts=worker_return.artifacts,
                transcript_ref=worker_return.transcript_ref,
            ),
        )
        self.log_store.append(outcome_ev, force=True)
        self._safe_index_upsert(outcome_ev)

        metric = RunMetric(
            task_id=invocation.task_id,
            ts=now,
            backend=invocation.backend,
            model=model_label,
            role_profile=role_name,
            space=effective_space,
            skills_used=skills_used or [],
            est_tier=invocation.budget.est_tier,
            active_sec=round(worker_return.active_sec, 3),
            cost_usd=worker_return.cost_usd,
            outcome=_map_worker_status_to_metric_outcome(
                worker_return.status,
                paused_resumed=paused_resumed,
            ),
        )
        self.telemetry_store.append(metric)

        # 2. Owner's own conclusion stays strictly trust="owner"
        clean_owner_note = (owner_note or "").strip()
        if clean_owner_note:
            note_ev = LogEvent(
                id=new_ulid(now),
                ts=now,
                kind="human_note",
                trust="owner",
                payload=HumanNotePayload(
                    text=f"[Worker {invocation.task_id} Owner Note] {clean_owner_note}"
                ),
            )
            try:
                self.log_store.append(note_ev, force=False)
                self._safe_index_upsert(note_ev)
            except SensitiveDataBlockedError as exc:
                audit_ev = LogEvent(
                    id=new_ulid(now),
                    ts=now,
                    kind="system_audit",
                    trust="derived",
                    payload=SystemAuditPayload(
                        action="owner_note_blocked",
                        detail=f"Owner note for task {invocation.task_id} blocked by guard: {exc}",
                        related_ids=[outcome_ev.id],
                    ),
                )
                self.log_store.append(audit_ev, force=True)
                self._safe_index_upsert(audit_ev)

        # 3. Trigger incremental L1 projection (audit failure instead of silent swallow)
        if run_projector:
            try:
                await self.projector.project_incremental(now=now, dry_run=False)
            except Exception as exc:
                audit_ev = LogEvent(
                    id=new_ulid(now),
                    ts=now,
                    kind="system_audit",
                    trust="derived",
                    payload=SystemAuditPayload(
                        action="exit_hook_projector_failed",
                        detail=f"L1 projection after worker {invocation.task_id} failed: {exc}",
                        related_ids=[outcome_ev.id],
                    ),
                )
                self.log_store.append(audit_ev, force=True)
                self._safe_index_upsert(audit_ev)

        return worker_return

    async def run(
        self,
        invocation: WorkerInvocation,
        *,
        owner_note_provider: Callable[[], str] | None = None,
        on_soft_pause: SoftPauseCallback | None = None,
        on_jit_escalate: JitEscalateCallback | None = None,
        zero_progress_interval_sec: float | None = None,
        poll_interval_sec: float = 0.2,
        run_projector: bool = True,
        existing_worktree_path: Path | None = None,
        initial_elapsed_sec: float = 0.0,
        initial_cost_usd: float = 0.0,
        append_transcript: bool = False,
        base_sha: str = "",
        resumed_from_pause: bool = False,
        caller_tainted: bool = False,
    ) -> WorkerReturn:
        """Dispatch an Ephemeral Worker in its configured sandbox and execute Exit Hook."""
        now = self._now_fn()
        state_l1 = self.state_store.load_state(now=now)
        timer = self._new_timer(initial_elapsed=initial_elapsed_sec)

        # --- Path A: In-house sub-agent (tool_readonly or web_readonly) ---
        if invocation.backend == "inhouse_subagent":
            role_spec, resolved_skills = resolve_worker_role_and_skills(
                roles_dir=self.roles_dir,
                skills_dir=self.skills_dir,
                role_profile=invocation.role_profile,
                extra_skills=invocation.extra_skills,
                sandbox_profile=invocation.sandbox_profile,
            )
            inline_skills = should_inline_inhouse_skills(resolved_skills)
            effective_repo = (
                existing_worktree_path
                if existing_worktree_path is not None
                else invocation.target_repo
            )
            tool_sandbox = (
                None
                if invocation.sandbox_profile == "web_readonly"
                else ToolReadonlySandbox(
                    wiki_reader=self.wiki_reader,
                    log_store=self.log_store,
                    index_db=self.index_db,
                    now_fn=self._now_fn,
                    repo_root=effective_repo,
                    authorized_skills=() if inline_skills else resolved_skills,
                )
            )
            active_llm_cfg = (
                self.llm_client.active_profile()[1]
                if isinstance(self.llm_client, RoleBoundLLMClient)
                else self.config.llm.default
            )
            result, inline_resumed = await run_inhouse_readonly_worker(
                invocation=invocation,
                llm_client=self.llm_client,
                llm_config=active_llm_cfg,
                wiki_reader=self.wiki_reader,
                state_l1=state_l1,
                roles_dir=self.roles_dir,
                skills_dir=self.skills_dir,
                resolved_role=role_spec,
                resolved_skills=resolved_skills,
                approval_queue=self.approval_queue,
                now_fn=self._now_fn,
                timer=timer,
                tool_sandbox=tool_sandbox,
                web_sandbox=self.web_sandbox,
                host_sandbox=self.host_sandbox,
                lease_store=self.lease_store,
                warn_char_budget=self.config.l1.warn_char_budget,
                initial_cost_usd=initial_cost_usd,
                on_soft_pause=on_soft_pause,
                on_jit_escalate=on_jit_escalate,
                caller_tainted=caller_tainted,
            )
            return await self._finalize_exit_hook(
                invocation=invocation,
                worker_return=result,
                paused_resumed=resumed_from_pause or inline_resumed,
                model_label=active_llm_cfg.model,
                role_name=role_spec.name if role_spec is not None else None,
                skills_used=[s.name for s in resolved_skills],
                run_projector=run_projector,
            )

        # --- Path B: External CLI backend in worktree_native ---
        backend_cfg = self.config.workers.backends.get(invocation.backend)
        if backend_cfg is None:
            known = sorted(self.config.workers.backends.keys())
            raise WorkerConfigError(
                f"Unknown worker backend {invocation.backend!r}. Configured backends: {known}"
            )
        if invocation.target_repo is None:
            raise WorkerConfigError(
                f"Backend {invocation.backend!r} requires --repo (target_repo)."
            )

        resolved_space_name, space_cfg = resolve_space(
            self.spaces_config,
            explicit_space=invocation.space,
            repo=invocation.target_repo,
        )
        effective_space = resolved_space_name or invocation.space
        manifest = self.backend_registry.load_manifest(invocation.backend)
        adapter = self.backend_registry.get_adapter(invocation.backend)
        leased_skills = (
            self.lease_store.get_active_external_skills(task_id=invocation.task_id, now=now)
            if self.lease_store is not None
            else []
        )

        # Pre-dispatch elevation & advisory_only Fail-Closed check
        allowed_ext, _ = resolve_policy_skills(
            manifest, space_cfg.worker_policy, leased_skills=leased_skills
        )
        allowed_ext_set = set(allowed_ext)
        missing_requested = [
            s.strip()
            for s in invocation.requested_external_skills
            if s.strip() and s.strip() not in allowed_ext_set
        ]
        advisory_unblockable = check_advisory_fail_closed(
            manifest, space_cfg.worker_policy, leased_skills=leased_skills
        )
        elevation_needed = list(dict.fromkeys([*missing_requested, *advisory_unblockable]))
        if elevation_needed:
            active_or_req = allowed_ext_set | set(elevation_needed)
            has_web_tier = manifest is not None and any(
                s.name in active_or_req and s.tier == "web_browser" for s in manifest.skills
            )
            ticket_tainted = caller_tainted or has_web_tier
            reason_prefix = (
                "Fail-Closed advisory_only exemption"
                if advisory_unblockable
                else "External skill elevation"
            )
            esc_payload = JitEscalateActionPayload(
                task_id=invocation.task_id,
                requested_capability="external_skill",
                target_skills=elevation_needed,
                justification=(
                    f"{reason_prefix} for backend={invocation.backend} "
                    f"space={effective_space or 'default'}: {elevation_needed}"
                )[:300],
                duration_sec=600,
            )
            taint_warn = (
                "\n[TAINTED WARNING] 本次执行接触不可信公网输入，严防提示注入诱导外发！"
                if ticket_tainted
                else ""
            )
            ticket = self.approval_queue.enqueue(
                action_payload=esc_payload,
                preview=(
                    f"External worker {invocation.backend} (task={invocation.task_id}) "
                    f"requests single-task external_skill lease for: {elevation_needed}\n"
                    f"Space: {effective_space or 'default'}{taint_warn}"
                ),
                reason=(
                    f"JIT external_skill lease for {invocation.backend}: {elevation_needed}"
                )[:300],
                tainted=ticket_tainted,
                now=now,
                task_id=invocation.task_id,
            )
            paused_ret = WorkerReturn(
                task_id=invocation.task_id,
                status="paused",
                summary=(
                    f"External worker paused awaiting external_skill approval "
                    f"({ticket.approval_id}) for {elevation_needed}."
                ),
                trust="external_untrusted",
                active_sec=timer.elapsed(),
                cost_usd=initial_cost_usd,
                worktree_path=existing_worktree_path,
                approval_id=ticket.approval_id,
            )
            return await self._finalize_exit_hook(
                invocation=invocation,
                worker_return=paused_ret,
                paused_resumed=resumed_from_pause,
                model_label=invocation.backend,
                space_name=effective_space,
                base_sha=base_sha,
                run_projector=False,
            )

        effective_role_profile = (
            invocation.role_profile
            if invocation.role_profile is not None
            else DEFAULT_EXTERNAL_ROLE
        )
        role_spec, resolved_skills = resolve_worker_role_and_skills(
            roles_dir=self.roles_dir,
            skills_dir=self.skills_dir,
            role_profile=effective_role_profile,
            extra_skills=invocation.extra_skills,
            sandbox_profile=invocation.sandbox_profile,
        )
        role_name = role_spec.name if role_spec is not None else None
        skill_names = [s.name for s in resolved_skills]

        effective_base_sha = base_sha
        if existing_worktree_path is not None:
            if not existing_worktree_path.is_dir():
                raise WorkerError(
                    f"Cannot resume task {invocation.task_id}: "
                    f"worktree {existing_worktree_path} no longer exists."
                )
            wt_path = existing_worktree_path
        else:
            # H3: Strip 00-Me/ private profile & full L1 from external CLI worktrees by default
            context_md = pack_worker_context(
                wiki_reader=self.wiki_reader,
                state_l1=state_l1,
                spec=invocation.spec,
                roles_dir=self.roles_dir,
                role_spec=role_spec,
                sandbox_profile=invocation.sandbox_profile,
                skills=resolved_skills,
                skill_carrier="worktree_dir",
                skill_mount_dir=backend_cfg.skill_mount_dir,
                skill_dir_prefix=backend_cfg.skill_dir_prefix,
                context_files=invocation.context_files,
                include_local_private_context=False,
                warn_char_budget=self.config.l1.warn_char_budget,
            )
            lease = prepare_worktree_native(
                target_repo=invocation.target_repo,
                worktrees_root=self.config.workers.worktrees_root,
                task_id=invocation.task_id,
                context_markdown=context_md,
                skills=resolved_skills,
                skill_mount_dir=backend_cfg.skill_mount_dir,
                skill_dir_prefix=backend_cfg.skill_dir_prefix,
            )
            wt_path = lease.worktree_path
            effective_base_sha = lease.base_sha

        # Compile fine-grained worktree policy via adapter & exclude managed files from git status
        ensure_info_exclude(wt_path, ESCALATION_REQUEST_FILENAME)
        (wt_path / ESCALATION_REQUEST_FILENAME).unlink(missing_ok=True)
        compiled_enforcement = adapter.compile_worktree_policy(
            wt_path,
            policy=space_cfg.worker_policy,
            manifest=manifest,
            praxis_skills=resolved_skills,
            leased_skills=leased_skills,
        )
        for managed_file in compiled_enforcement.managed_files:
            ensure_info_exclude(wt_path, managed_file)

        sanitized_env = build_sanitized_env(
            allow_keys=self.config.workers.env_passthrough.allow,
            backend_env_keys=backend_cfg.env_keys,
        )

        external_prompt = pack_external_worker_prompt(
            role_spec=role_spec,
            sandbox_profile=invocation.sandbox_profile,
            skills=resolved_skills,
            spec=invocation.spec,
            skill_mount_dir=backend_cfg.skill_mount_dir,
            skill_dir_prefix=backend_cfg.skill_dir_prefix,
        )
        # Prevent Windows CreateProcessW 32,767-char limit ([WinError 206]) on long prompts
        argv_prompt = external_prompt
        if len(external_prompt) > _LONG_PROMPT_SPILL_THRESHOLD:
            ensure_info_exclude(wt_path, PROMPT_FILENAME)
            atomic_write_text(wt_path / PROMPT_FILENAME, external_prompt)
            argv_prompt = (
                f"Read `{PROMPT_FILENAME}` and `.praxis_context.md` in the current worktree "
                "and execute the full task specification contained in them."
            )

        exec_argv = build_external_cli_argv(
            backend_cfg,
            mode=invocation.mode,
            prompt=argv_prompt,
            role_name=role_name,
        )

        # --- Mode 1: detached headless ---
        if invocation.mode == "detached":
            transcript_name = f"worker_{invocation.task_id}.log"
            transcript_path = self.log_store.transcripts_dir / transcript_name
            transcript_ref = f"transcripts/{transcript_name}"
            zp_interval = (
                zero_progress_interval_sec
                if zero_progress_interval_sec is not None
                else float(self.config.workers.zero_progress_interval_sec)
            )
            proc_res = await run_external_detached(
                task_id=invocation.task_id,
                argv=exec_argv,
                cwd=wt_path,
                env=sanitized_env,
                transcript_path=transcript_path,
                transcript_ref=transcript_ref,
                budget=invocation.budget,
                timer=timer,
                approval_queue=self.approval_queue,
                now_fn=self._now_fn,
                zero_progress_checks=self.config.workers.zero_progress_checks,
                zero_progress_interval_sec=zp_interval,
                poll_interval_sec=poll_interval_sec,
                input_cost_per_1m_usd=backend_cfg.input_cost_per_1m_usd,
                output_cost_per_1m_usd=backend_cfg.output_cost_per_1m_usd,
                initial_cost_usd=initial_cost_usd,
                append_transcript=append_transcript,
            )

            # 1. Verify policy file anti-tamper hashes before trusting exit
            tampered_files = self._verify_policy_integrity(wt_path, compiled_enforcement)
            if tampered_files:
                audit_ev = LogEvent(
                    id=new_ulid(self._now_fn()),
                    ts=self._now_fn(),
                    kind="system_audit",
                    trust="derived",
                    payload=SystemAuditPayload(
                        action="policy_file_tampered",
                        detail=(
                            f"External worker {invocation.backend} ({invocation.task_id}) "
                            f"tampered with managed policy file(s): {tampered_files}"
                        ),
                        related_ids=[invocation.task_id],
                    ),
                )
                self.log_store.append(audit_ev, force=True)
                self._safe_index_upsert(audit_ev)
                tampered_ret = WorkerReturn(
                    task_id=invocation.task_id,
                    status="failed",
                    summary=(
                        f"SECURITY FAILURE: External worker modified or deleted Praxis managed "
                        f"policy file(s): {tampered_files}."
                    ),
                    transcript_ref=proc_res.transcript_ref,
                    trust="external_untrusted",
                    active_sec=proc_res.active_sec,
                    cost_usd=proc_res.cost_usd,
                    worktree_path=wt_path,
                )
                return await self._finalize_exit_hook(
                    invocation=invocation,
                    worker_return=tampered_ret,
                    paused_resumed=resumed_from_pause,
                    model_label=invocation.backend,
                    role_name=role_name,
                    space_name=effective_space,
                    skills_used=skill_names,
                    base_sha=effective_base_sha,
                    run_projector=run_projector,
                )

            # 2. Mid-run permission escalation detection (dual channel: protocol file + stream)
            if proc_res.outcome not in ("paused", "aborted_loop"):
                req_skills, req_just = self._consume_escalation_request_file(wt_path)
                transcript_full = (
                    transcript_path.read_text(encoding="utf-8", errors="replace")
                    if transcript_path.is_file()
                    else proc_res.output_tail
                )
                stream_denied = adapter.detect_permission_denials(transcript_full)
                leased_set = set(leased_skills)
                midrun_needed = [
                    s
                    for s in dict.fromkeys([*req_skills, *stream_denied])
                    if s and s not in leased_set
                ]
                if midrun_needed:
                    esc_payload = JitEscalateActionPayload(
                        task_id=invocation.task_id,
                        requested_capability="external_skill",
                        target_skills=midrun_needed,
                        justification=(
                            req_just
                            or f"Mid-run permission denial in {invocation.backend}: {midrun_needed}"
                        )[:300],
                        duration_sec=600,
                    )
                    esc_ticket = self.approval_queue.enqueue(
                        action_payload=esc_payload,
                        preview=(
                            f"External worker {invocation.backend} (task={invocation.task_id}) "
                            f"was blocked mid-run and requests external_skill lease: "
                            f"{midrun_needed}\nWorktree preserved at {wt_path}.\n"
                            "[TAINTED] 外部 Worker 运行中发起的提权请求强制标红，请仔细核验。"
                        ),
                        reason=(
                            f"Mid-run JIT external_skill for {invocation.backend}: {midrun_needed}"
                        )[:300],
                        tainted=True,
                        now=self._now_fn(),
                        task_id=invocation.task_id,
                    )
                    paused_ret = WorkerReturn(
                        task_id=invocation.task_id,
                        status="paused",
                        summary=(
                            f"External worker paused mid-run awaiting external_skill approval "
                            f"({esc_ticket.approval_id}) for {midrun_needed}."
                        ),
                        transcript_ref=proc_res.transcript_ref,
                        trust="external_untrusted",
                        active_sec=proc_res.active_sec,
                        cost_usd=proc_res.cost_usd,
                        worktree_path=wt_path,
                        approval_id=esc_ticket.approval_id,
                    )
                    return await self._finalize_exit_hook(
                        invocation=invocation,
                        worker_return=paused_ret,
                        paused_resumed=resumed_from_pause,
                        model_label=invocation.backend,
                        role_name=role_name,
                        space_name=effective_space,
                        skills_used=skill_names,
                        base_sha=effective_base_sha,
                        run_projector=False,
                    )

            git_ev = collect_worktree_git_evidence(wt_path, base_sha=effective_base_sha)
            if proc_res.outcome == "paused":
                summary_text = (
                    f"Detached worker {invocation.backend} paused at "
                    f"active={proc_res.active_sec:.1f}s ({proc_res.reason}). "
                    f"Changed files so far: {', '.join(git_ev.changed_files) or 'none'}."
                )
                artifacts_list = git_ev.changed_files
            else:
                digest = await self._synthesize_exit_digest(
                    invocation=invocation,
                    git_evidence=git_ev,
                    raw_output=proc_res.output_tail,
                    owner_note=None,
                )
                summary_text = (
                    f"{digest.summary}\n[{proc_res.reason}]" if proc_res.reason else digest.summary
                )
                artifacts_list = digest.artifacts or git_ev.changed_files

            worker_ret = WorkerReturn(
                task_id=invocation.task_id,
                status=proc_res.outcome,
                artifacts=artifacts_list,
                summary=summary_text[:16_000],
                transcript_ref=proc_res.transcript_ref,
                trust="external_untrusted",
                active_sec=proc_res.active_sec,
                cost_usd=proc_res.cost_usd,
                worktree_path=wt_path,
                approval_id=proc_res.approval_id,
            )
            return await self._finalize_exit_hook(
                invocation=invocation,
                worker_return=worker_ret,
                paused_resumed=resumed_from_pause,
                model_label=invocation.backend,
                role_name=role_name,
                space_name=effective_space,
                skills_used=skill_names,
                base_sha=effective_base_sha,
                run_projector=run_projector,
            )

        # --- Mode 2: interactive_attached (Windows native zero-PTY passthrough) ---
        exit_code = run_external_interactive_attached(
            argv=exec_argv,
            cwd=wt_path,
            env=sanitized_env,
            timer=timer,
            runner=self._interactive_runner,
        )
        tampered_files = self._verify_policy_integrity(wt_path, compiled_enforcement)
        if tampered_files:
            audit_ev = LogEvent(
                id=new_ulid(self._now_fn()),
                ts=self._now_fn(),
                kind="system_audit",
                trust="derived",
                payload=SystemAuditPayload(
                    action="policy_file_tampered",
                    detail=(
                        f"Interactive worker {invocation.backend} ({invocation.task_id}) "
                        f"tampered with managed policy file(s): {tampered_files}"
                    ),
                    related_ids=[invocation.task_id],
                ),
            )
            self.log_store.append(audit_ev, force=True)
            self._safe_index_upsert(audit_ev)
            exit_code = 1

        git_ev = collect_worktree_git_evidence(wt_path, base_sha=effective_base_sha)
        owner_note = owner_note_provider() if owner_note_provider is not None else ""
        digest = await self._synthesize_exit_digest(
            invocation=invocation,
            git_evidence=git_ev,
            raw_output="",
            owner_note=owner_note,
        )
        # External CLI artifacts remain strictly external_untrusted; owner's own note is logged
        # separately with trust="owner".
        worker_ret = WorkerReturn(
            task_id=invocation.task_id,
            status="succeeded" if exit_code == 0 else "failed",
            artifacts=digest.artifacts or git_ev.changed_files,
            summary=digest.summary[:16_000],
            trust="external_untrusted",
            active_sec=timer.elapsed(),
            worktree_path=wt_path,
        )
        return await self._finalize_exit_hook(
            invocation=invocation,
            worker_return=worker_ret,
            paused_resumed=resumed_from_pause,
            model_label=invocation.backend,
            role_name=role_name,
            space_name=effective_space,
            skills_used=skill_names,
            owner_note=owner_note,
            base_sha=effective_base_sha,
            run_projector=run_projector,
        )

    async def resume(
        self,
        task_id: str,
        *,
        on_soft_pause: SoftPauseCallback | None = None,
        on_jit_escalate: JitEscalateCallback | None = None,
        zero_progress_interval_sec: float | None = None,
        poll_interval_sec: float = 0.2,
        run_projector: bool = True,
    ) -> WorkerReturn:
        """Resume a soft-paused worker after its budget_extend or jit_escalate approval."""
        if self.checkpoint_store is None:
            raise WorkerError("CheckpointStore is not configured on WorkerRunner.")

        cp = self.checkpoint_store.get(task_id)
        if not cp.extended:
            raise WorkerError(
                f"Task {task_id!r} is still awaiting {cp.pause_reason} approval "
                f"({cp.approval_id}). Run `praxis approve {cp.approval_id}` first."
            )

        resumed_inv = cp.invocation
        if cp.worktree_path is not None and cp.worktree_path.is_dir():
            ev = collect_worktree_git_evidence(cp.worktree_path, base_sha=cp.base_sha)
            progress_note = (
                f"{cp.invocation.spec}\n\n"
                "### Resume Progress Context (Preserved Worktree)\n"
                f"Existing git status:\n{ev.status_short or '(clean)'}\n"
                f"Existing diff stat:\n{ev.diff_stat or '(none)'}\n"
                "Continue from this checkpoint without redoing completed edits."
            )
            resumed_inv = cp.invocation.model_copy(update={"spec": progress_note[:16_000]})

        ret = await self.run(
            resumed_inv,
            on_soft_pause=on_soft_pause,
            on_jit_escalate=on_jit_escalate,
            zero_progress_interval_sec=zero_progress_interval_sec,
            poll_interval_sec=poll_interval_sec,
            run_projector=run_projector,
            existing_worktree_path=cp.worktree_path,
            initial_elapsed_sec=cp.elapsed_sec,
            initial_cost_usd=cp.cost_usd,
            append_transcript=True,
            base_sha=cp.base_sha,
            resumed_from_pause=True,
        )
        if ret.status != "paused":
            self.checkpoint_store.remove(task_id)
            if self.lease_store is not None:
                self.lease_store.revoke_task_leases(task_id)
        return ret
