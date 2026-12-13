"""Stateless worker dispatch planner assembling space policy, skills, and elevation checks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from praxis.config import PraxisConfig
from praxis.errors import WorkerConfigError
from praxis.schemas.backend_manifest import (
    DispatchPlan,
    SpacesRegistryConfig,
)
from praxis.schemas.worker import (
    SandboxProfile,
    SizeTier,
    WorkerBudget,
    WorkerInvocation,
    WorkerMode,
)
from praxis.workers.adapters import check_advisory_fail_closed, resolve_policy_skills
from praxis.workers.registry import BackendRegistry
from praxis.workers.skills import (
    DEFAULT_EXTERNAL_ROLE,
    list_available_skills,
    load_role_spec,
)
from praxis.workers.spaces import resolve_space

MAX_DISPATCH_SKILLS = 8


def build_dispatch_plan(
    *,
    config: PraxisConfig,
    spaces_cfg: SpacesRegistryConfig,
    registry: BackendRegistry,
    roles_dir: Path,
    skills_dir: Path,
    spec: str,
    explicit_space: str | None = None,
    nominated_space: str | None = None,
    repo: Path | None = None,
    backend: str | None = None,
    mode: WorkerMode = "detached",
    role_profile: str | None = None,
    extra_skills: Sequence[str] = (),
    requested_external_skills: Sequence[str] = (),
    leased_skills: Sequence[str] = (),
    est_tier: SizeTier = "M",
    rationale: str = "",
) -> DispatchPlan:
    """Statelessly compile a deterministic DispatchPlan from spaces.toml + cached manifest."""
    clean_spec = spec.strip()
    if not clean_spec:
        raise ValueError("Dispatch spec must not be empty.")

    space_name, space_cfg = resolve_space(
        spaces_cfg,
        explicit_space=explicit_space,
        repo=repo,
        nominated_space=nominated_space,
    )
    target_repo = repo.expanduser().resolve() if repo is not None else (
        space_cfg.repo.expanduser().resolve() if space_cfg.repo is not None else None
    )

    # Resolve backend
    chosen_backend = (backend or "").strip()
    if not chosen_backend:
        if space_cfg.default_backend:
            chosen_backend = space_cfg.default_backend
        elif target_repo is not None and config.workers.backends:
            chosen_backend = sorted(config.workers.backends.keys())[0]
        else:
            chosen_backend = "inhouse_subagent"

    if chosen_backend != "inhouse_subagent" and chosen_backend not in config.workers.backends:
        known = sorted(config.workers.backends.keys())
        raise WorkerConfigError(
            f"Unknown worker backend {chosen_backend!r}. Configured backends: {known}"
        )

    is_inhouse = chosen_backend == "inhouse_subagent"
    sandbox_profile: SandboxProfile = "tool_readonly" if is_inhouse else "worktree_native"
    chosen_role = (
        role_profile.strip()
        if role_profile and role_profile.strip()
        else ("red-team" if is_inhouse else DEFAULT_EXTERNAL_ROLE)
    )
    role_spec = load_role_spec(roles_dir, chosen_role)

    # Assemble Praxis skills: role's global skills + matching space-scoped skills + explicit extras
    assembled_skills: list[str] = []
    if role_spec is not None:
        for sk in role_spec.skills:
            if sk not in assembled_skills and len(assembled_skills) < MAX_DISPATCH_SKILLS:
                assembled_skills.append(sk)

    if space_name is not None:
        target_scope = f"space:{space_name}"
        if target_scope in space_cfg.skill_scopes:
            for sk_spec in list_available_skills(skills_dir):
                if sk_spec.scope == target_scope and sk_spec.name not in assembled_skills:
                    if len(assembled_skills) >= MAX_DISPATCH_SKILLS:
                        break
                    assembled_skills.append(sk_spec.name)

    for extra in extra_skills:
        clean_extra = extra.strip()
        if (
            clean_extra
            and clean_extra not in assembled_skills
            and len(assembled_skills) < MAX_DISPATCH_SKILLS
        ):
            assembled_skills.append(clean_extra)

    # Evaluate external backend capabilities against space worker_policy (zero subprocesses)
    allowed_ext: list[str] = []
    denied_ext: list[str] = []
    elevation_required: list[str] = []
    tainted_web = False
    advisory_reason: str | None = None

    if not is_inhouse:
        manifest = registry.load_manifest(chosen_backend)
        allowed_ext, denied_ext = resolve_policy_skills(
            manifest, space_cfg.worker_policy, leased_skills=leased_skills
        )
        allowed_set = set(allowed_ext)
        for req_sk in requested_external_skills:
            clean_req = req_sk.strip()
            if clean_req and clean_req not in allowed_set and clean_req not in elevation_required:
                elevation_required.append(clean_req)

        # Fail-Closed guard: advisory_only backend cannot natively block external_account/unknown
        unblockable = check_advisory_fail_closed(
            manifest, space_cfg.worker_policy, leased_skills=leased_skills
        )
        if unblockable:
            advisory_reason = (
                f"Backend {chosen_backend!r} is advisory_only and cannot natively disable "
                f"high-risk/unknown skills: {unblockable}. Explicit approval exemption required."
            )
            for sk in unblockable:
                if sk not in elevation_required:
                    elevation_required.append(sk)

        if manifest is not None:
            active_or_req = set(allowed_ext) | {s.strip() for s in requested_external_skills}
            tainted_web = any(
                s.name in active_or_req and s.tier == "web_browser" for s in manifest.skills
            )

    summary_rationale = rationale.strip() or (
        f"Space={space_name or 'default'}, backend={chosen_backend}, role={chosen_role}, "
        f"tier={est_tier}"
    )

    return DispatchPlan(
        target_space=space_name,
        backend=chosen_backend,
        mode=mode,
        sandbox_profile=sandbox_profile,
        role_profile=chosen_role,
        skills=assembled_skills,
        target_repo=target_repo,
        spec=clean_spec,
        est_tier=est_tier,
        allowed_external_skills=allowed_ext,
        denied_external_skills=denied_ext,
        elevation_required_skills=elevation_required,
        tainted_web_capability=tainted_web,
        advisory_fail_closed_reason=advisory_reason,
        rationale=summary_rationale[:600],
        requires_user_confirmation=True,
    )


def dispatch_plan_to_invocation(
    plan: DispatchPlan,
    *,
    task_id: str,
    config: PraxisConfig,
) -> WorkerInvocation:
    """Deterministically materialize an approved DispatchPlan into a WorkerInvocation."""
    budget = WorkerBudget(
        est_tier=plan.est_tier,
        soft_pause_sec=config.workers.soft_pause_sec.for_tier(plan.est_tier),
        hard_ceiling_usd=config.workers.hard_ceiling_usd,
        hard_ceiling_sec=config.workers.hard_ceiling_sec,
    )
    return WorkerInvocation(
        task_id=task_id,
        mode=plan.mode,
        role_profile=plan.role_profile,
        extra_skills=list(plan.skills),
        space=plan.target_space,
        requested_external_skills=list(plan.elevation_required_skills),
        backend=plan.backend,
        sandbox_profile=plan.sandbox_profile,
        target_repo=plan.target_repo,
        spec=plan.spec,
        budget=budget,
    )
