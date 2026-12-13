"""Tests for M5a: backend registry, adapters, escalation, spaces, dispatcher, and worktrees."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel, ValidationError
from rich.console import Console

from praxis.chat import ChatEngine, handle_chat_worker_command
from praxis.config import ExternalBackendConfig, PathsConfig, PraxisConfig, WorkersConfig
from praxis.errors import ConfigError, SandboxError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.leases import CapabilityLeaseStore
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.schemas.approval import ApprovalTicket, JitEscalateActionPayload
from praxis.schemas.backend_manifest import (
    SpaceConfig,
    SpacesRegistryConfig,
    WorkerCapabilityPolicy,
)
from praxis.schemas.log import WorkerOutcomePayload
from praxis.schemas.state import ProjectionBatchOutput
from praxis.schemas.telemetry import TelemetryStore
from praxis.schemas.worker import WorkerBudget, WorkerInvocation
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.adapters import (
    MIMOCODE_POLICY_FILENAME,
    MiMoCodeAdapter,
    classify_skill_tier,
)
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.dispatcher import build_dispatch_plan
from praxis.workers.registry import BackendRegistry
from praxis.workers.runner import WorkerRunner
from praxis.workers.sandbox import prepare_worktree_native
from praxis.workers.spaces import load_spaces_config, resolve_space
from praxis.workers.worktree_ops import diff_worktree, list_worktrees, merge_worktree

TZ = ZoneInfo("Asia/Shanghai")
T = TypeVar("T", bound=BaseModel)


class _DummyLLM:
    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        if response_model is ProjectionBatchOutput:
            parsed = response_model.model_validate({"ops": [], "skipped_log_ids": []})
        else:
            parsed = response_model.model_validate({"summary": "Done", "artifacts": []})
        return LLMResult(parsed=parsed, raw_text=parsed.model_dump_json(), usage=LLMUsage())

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        return ChatTurnResult(content="ok", usage=LLMUsage())


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "-C", str(repo_dir), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "praxis@local.test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.name", "Praxis Test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-m", "init"],
        check=True,
        capture_output=True,
    )
    return repo_dir


def _make_mimo_probe_runner(
    *,
    version: list[str],
    skills: list[dict[str, Any]],
    fail_probe: list[bool],
    call_log: list[list[str]],
) -> Callable[..., subprocess.CompletedProcess[str]]:
    def _runner(argv: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        call_log.append(list(argv))
        if fail_probe[0]:
            return subprocess.CompletedProcess(
                args=argv, returncode=1, stdout="", stderr="WSL unavailable"
            )
        if "--version" in argv:
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout=f"{version[0]}\n", stderr=""
            )
        if "skill" in argv:
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout=json.dumps(skills), stderr=""
            )
        if "agent" in argv:
            agent_name = argv[-1]
            return subprocess.CompletedProcess(
                args=argv,
                returncode=0,
                stdout=json.dumps({"name": agent_name, "mode": "primary"}),
                stderr="",
            )
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="", stderr="")

    return _runner


def _build_runtime_parts(
    tmp_path: Path,
    *,
    backends: dict[str, ExternalBackendConfig],
    spaces_cfg: SpacesRegistryConfig | None = None,
    probe_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> tuple[
    PraxisConfig,
    LogStore,
    IndexDB,
    WikiReader,
    StateStore,
    ApprovalQueue,
    CapabilityLeaseStore,
    CheckpointStore,
    BackendRegistry,
    WorkerRunner,
]:
    wiki_dir = tmp_path / "PersonalWiki"
    (wiki_dir / "00-Me").mkdir(parents=True)
    (wiki_dir / "AGENTS.md").write_text("# Map\n", encoding="utf-8")
    (wiki_dir / "00-Me" / "principles.md").write_text("# Principles\n", encoding="utf-8")
    log_dir = tmp_path / "PersonalLog"
    home = tmp_path / ".praxis"
    home.mkdir(parents=True)

    cfg = PraxisConfig(
        paths=PathsConfig(wiki_dir=wiki_dir, log_dir=log_dir),
        workers=WorkersConfig(worktrees_root=home / "worktrees", backends=backends),
    )
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    lease_store = CapabilityLeaseStore(home / "leases.json")
    cp_store = CheckpointStore(home / "paused-tasks.json")
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )

    def _exec_jit(ticket: ApprovalTicket) -> str:
        assert isinstance(ticket.action_payload, JitEscalateActionPayload)
        now_t = ticket.created_at + timedelta(seconds=10)
        lease = lease_store.grant(
            task_id=ticket.action_payload.task_id,
            capability=ticket.action_payload.requested_capability,
            approval_id=ticket.approval_id,
            duration_sec=ticket.action_payload.duration_sec,
            now=now_t,
            target_skills=ticket.action_payload.target_skills,
        )
        cp_store.mark_resumable(ticket.action_payload.task_id)
        return f"lease={lease.lease_id}"

    queue.register_executor("jit_escalate", _exec_jit)

    registry = BackendRegistry(
        backends_dir=home / "backends",
        backends_config=backends,
        runner=probe_runner or subprocess.run,
    )
    llm = _DummyLLM()
    projector = Projector(cfg, log_store, state_store, llm)
    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=TelemetryStore(home / "telemetry" / "runs.jsonl"),
        llm_client=llm,
        projector=projector,
        roles_dir=home / "roles",
        skills_dir=home / "skills",
        lease_store=lease_store,
        checkpoint_store=cp_store,
        backend_registry=registry,
        spaces_config=spaces_cfg or SpacesRegistryConfig(),
        now_fn=lambda: datetime(2026, 12, 13, 12, 0, tzinfo=TZ),
    )
    return (
        cfg,
        log_store,
        index_db,
        wiki_reader,
        state_store,
        queue,
        lease_store,
        cp_store,
        registry,
        runner,
    )


# ---------------------------------------------------------------------------
# 1. Registry, Adapters, Version-Gated Verify & Capability Card
# ---------------------------------------------------------------------------


def test_backend_registry_register_verify_version_bump_and_probe_failure_preserve(
    tmp_path: Path,
) -> None:
    version = ["0.4.1"]
    skills: list[dict[str, Any]] = [
        {"name": "pytest-helper", "description": "Run tests", "location": "/s/pytest/SKILL.md"},
        {"name": "docx", "description": "Generate Word docs", "location": "/s/docx/SKILL.md"},
        {"name": "playwright", "description": "Browser", "location": "/s/pw/SKILL.md"},
        {"name": "lark-doc", "description": "Feishu docs", "location": "/s/lark-doc/SKILL.md"},
        {"name": "praxis-clean-diff", "description": "Ephemeral", "location": "/wt/SKILL.md"},
    ]
    fail_probe = [False]
    call_log: list[list[str]] = []

    mimo_cfg = ExternalBackendConfig(
        adapter="mimocode",
        executable="wsl.exe",
        detached_args=["/usr/local/bin/mimo", "run", "{prompt}"],
        skill_mount_dir=".agents/skills",
        skill_dir_prefix="praxis-",
        verify_interval_days=7,
    )
    registry = BackendRegistry(
        backends_dir=tmp_path / "backends",
        backends_config={"mimocode": mimo_cfg},
        runner=_make_mimo_probe_runner(
            version=version, skills=skills, fail_probe=fail_probe, call_log=call_log
        ),
    )
    t0 = datetime(2026, 12, 13, 10, 0, tzinfo=TZ)

    # 1. Register builds manifest with deterministic tiers (ignoring ephemeral praxis-* skills)
    m = registry.register("mimocode", now=t0)
    assert m.cli_version == "0.4.1"
    assert m.enforcement_level == "native_worktree_policy"
    tier_map = {s.name: s.tier for s in m.skills}
    assert tier_map == {
        "pytest-helper": "local_dev",
        "docx": "artifact_gen",
        "playwright": "web_browser",
        "lark-doc": "external_account",
    }
    assert "praxis-clean-diff" not in tier_map
    assert {a.name for a in m.agents} == {"build", "plan"}

    # 2. Verify with unchanged version within interval -> skips full probe (only --version called)
    call_log.clear()
    vr_skip = registry.verify("mimocode", now=t0 + timedelta(days=2))
    assert vr_skip.reprobed is False
    assert vr_skip.version_changed is False
    assert len(call_log) == 1 and "--version" in call_log[0]

    # 3. Verify on probe failure -> records probe_error and preserves old manifest untouched
    fail_probe[0] = True
    vr_err = registry.verify("mimocode", now=t0 + timedelta(days=10))
    assert vr_err.probe_error is not None
    assert vr_err.reprobed is False
    preserved = registry.load_manifest("mimocode")
    assert preserved is not None and preserved.cli_version == "0.4.1"

    # 4. Verify on version bump -> reprobes and reports added/removed/high-risk diff
    fail_probe[0] = False
    version[0] = "0.5.0"
    skills.append(
        {"name": "weread-sync", "description": "Sync WeRead", "location": "/s/weread/SKILL.md"}
    )
    skills.append(
        {"name": "mystery-tool", "description": "Unclassified", "location": "/s/mystery/SKILL.md"}
    )
    vr_bump = registry.verify("mimocode", now=t0 + timedelta(days=3))
    assert vr_bump.reprobed is True
    assert vr_bump.version_changed is True
    assert vr_bump.previous_version == "0.4.1"
    assert vr_bump.current_version == "0.5.0"
    assert set(vr_bump.added_skills) == {"weread-sync", "mystery-tool"}
    assert set(vr_bump.new_high_risk_skills) == {"weread-sync", "mystery-tool"}
    assert classify_skill_tier("mystery-tool") == "unknown"

    card = registry.render_capability_card()
    assert "`mimocode` v0.5.0" in card
    assert "native_worktree_policy" in card


def test_mimocode_policy_compilation_and_tracked_file_guard(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "repo")
    mimo_cfg = ExternalBackendConfig(
        adapter="mimocode",
        executable="wsl.exe",
        detached_args=["/usr/local/bin/mimo", "run", "{prompt}"],
        skill_mount_dir=".agents/skills",
        skill_dir_prefix="praxis-",
    )
    version = ["0.5.0"]
    skills = [
        {"name": "pytest-helper", "description": "Tests", "location": "/ext/pytest/SKILL.md"},
        {"name": "lark-doc", "description": "Feishu", "location": "/ext/lark-doc/SKILL.md"},
        {"name": "weread", "description": "WeRead", "location": "/ext/weread/SKILL.md"},
    ]
    adapter = MiMoCodeAdapter(
        "mimocode",
        mimo_cfg,
        runner=_make_mimo_probe_runner(
            version=version, skills=skills, fail_probe=[False], call_log=[]
        ),
    )
    manifest = adapter.probe_capabilities(now=datetime(2026, 12, 13, 10, 0, tzinfo=TZ))

    # Compile with default policy + single-task lease on lark-doc
    compiled = adapter.compile_worktree_policy(
        repo,
        policy=WorkerCapabilityPolicy(
            allow_tiers=["local_dev"],
            deny_skills=["lark-*", "weread*"],
        ),
        manifest=manifest,
        praxis_skills=[],
        leased_skills=["lark-doc"],
    )
    assert compiled.enforcement_level == "native_worktree_policy"
    assert compiled.managed_files == [MIMOCODE_POLICY_FILENAME]
    assert MIMOCODE_POLICY_FILENAME in compiled.integrity_hashes

    doc = json.loads((repo / MIMOCODE_POLICY_FILENAME).read_text(encoding="utf-8"))
    skill_perm = doc["permission"]["skill"]
    assert skill_perm["*"] == "deny"
    assert skill_perm["praxis-*"] == "allow"
    assert skill_perm["pytest-helper"] == "allow"
    assert skill_perm["lark-doc"] == "allow"  # single-task lease overrides deny glob
    assert skill_perm["weread"] == "deny"
    assert doc["permission"]["external_directory"]["/ext/weread/*"] == "deny"
    assert "/ext/lark-doc/*" not in doc["permission"]["external_directory"]
    assert doc["permission"]["edit"][MIMOCODE_POLICY_FILENAME] == "deny"

    # If target repo already tracks mimocode.json in Git, refuse to overwrite
    subprocess.run(["git", "-C", str(repo), "add", MIMOCODE_POLICY_FILENAME], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "track"], check=True)
    with pytest.raises(SandboxError, match="already tracks"):
        adapter.compile_worktree_policy(
            repo,
            policy=WorkerCapabilityPolicy(),
            manifest=manifest,
            praxis_skills=[],
        )


# ---------------------------------------------------------------------------
# 2. Spaces Registry & Stateless Dispatcher (with Fail-Closed advisory_only)
# ---------------------------------------------------------------------------


def test_spaces_resolution_and_stateless_dispatcher_fail_closed(tmp_path: Path) -> None:
    repo_praxis = _init_git_repo(tmp_path / "Praxis")
    repo_sub = repo_praxis / "subpkg"
    repo_sub.mkdir()
    repo_other = _init_git_repo(tmp_path / "Unregistered")

    spaces_toml = tmp_path / "spaces.toml"
    spaces_toml.write_text(
        f"""[default]
description = "Conservative fallback"
skill_scopes = ["global"]
[default.worker_policy]
allow_tiers = ["local_dev"]
deny_skills = ["lark-*", "weread*"]

[spaces.praxis]
description = "Praxis kernel"
repo = "{repo_praxis.as_posix()}"
default_backend = "mimocode"
skill_scopes = ["global", "space:praxis"]
[spaces.praxis.worker_policy]
allow_tiers = ["local_dev", "artifact_gen"]
allow_skills = ["playwright"]
deny_skills = ["lark-*", "weread*"]

[spaces.old_proj]
description = "Archived"
archived = true
""",
        encoding="utf-8",
    )
    spaces_cfg = load_spaces_config(spaces_toml)

    # Priority: explicit > repo (including subdir) > nominated > default fallback
    assert resolve_space(spaces_cfg, repo=repo_sub)[0] == "praxis"
    assert resolve_space(spaces_cfg, repo=repo_other)[0] is None
    assert resolve_space(spaces_cfg, nominated_space="praxis")[0] == "praxis"
    assert resolve_space(spaces_cfg, nominated_space="nonexistent")[0] is None
    with pytest.raises(ConfigError, match="archived"):
        resolve_space(spaces_cfg, explicit_space="old_proj")

    # Seed a space-scoped skill under skills/
    skills_dir = tmp_path / "skills"
    sp_skill = skills_dir / "praxis-wsl-tips"
    sp_skill.mkdir(parents=True)
    (sp_skill / "SKILL.md").write_text(
        "---\nname: praxis-wsl-tips\ndescription: WSL tips\nscope: space:praxis\n---\nTip body\n",
        encoding="utf-8",
    )

    backends = {
        "mimocode": ExternalBackendConfig(
            adapter="mimocode",
            executable="wsl.exe",
            detached_args=["/usr/bin/mimo", "run", "{prompt}"],
        ),
        "generic_cli": ExternalBackendConfig(
            adapter="generic",
            executable=sys.executable,
            version_args=["--version"],
            declared_skills=["pytest-helper", "lark-mail"],
        ),
    }
    mimo_skills = [
        {"name": "pytest-helper", "description": "Tests", "location": "/s/p/SKILL.md"},
        {"name": "playwright", "description": "Web", "location": "/s/pw/SKILL.md"},
        {"name": "lark-doc", "description": "Feishu", "location": "/s/l/SKILL.md"},
    ]

    def _multi_runner(argv: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if argv[0] == sys.executable:
            return subprocess.CompletedProcess(
                args=argv, returncode=0, stdout="Python 3.12\n", stderr=""
            )
        return _make_mimo_probe_runner(
            version=["0.5.0"], skills=mimo_skills, fail_probe=[False], call_log=[]
        )(argv)

    registry = BackendRegistry(
        backends_dir=tmp_path / "backends",
        backends_config=backends,
        runner=_multi_runner,
    )
    now = datetime(2026, 12, 13, 11, 0, tzinfo=TZ)
    registry.register("mimocode", now=now)
    registry.register("generic_cli", now=now)

    cfg = PraxisConfig(workers=WorkersConfig(backends=backends))

    # 1. Space-scoped skill auto-assembled ONLY for praxis space; lark-doc triggers elevation
    plan_praxis = build_dispatch_plan(
        config=cfg,
        spaces_cfg=spaces_cfg,
        registry=registry,
        roles_dir=tmp_path / "roles",
        skills_dir=skills_dir,
        spec="Update docs and sync lark",
        repo=repo_praxis,
        requested_external_skills=["lark-doc"],
    )
    assert plan_praxis.target_space == "praxis"
    assert "praxis-wsl-tips" in plan_praxis.skills
    assert "clean-diff" in plan_praxis.skills
    assert plan_praxis.elevation_required_skills == ["lark-doc"]
    assert plan_praxis.tainted_web_capability is True  # playwright is allowed in praxis space

    # Unregistered repo falls back to [default] and does NOT get space:praxis skills
    plan_default = build_dispatch_plan(
        config=cfg,
        spaces_cfg=spaces_cfg,
        registry=registry,
        roles_dir=tmp_path / "roles",
        skills_dir=skills_dir,
        spec="Fix bug",
        repo=repo_other,
    )
    assert plan_default.target_space is None
    assert "praxis-wsl-tips" not in plan_default.skills

    # 2. Fail-Closed for advisory_only backend with denied external_account skill (lark-mail)
    plan_generic = build_dispatch_plan(
        config=cfg,
        spaces_cfg=spaces_cfg,
        registry=registry,
        roles_dir=tmp_path / "roles",
        skills_dir=skills_dir,
        spec="Run generic CLI",
        repo=repo_other,
        backend="generic_cli",
    )
    assert plan_generic.advisory_fail_closed_reason is not None
    assert "lark-mail" in plan_generic.elevation_required_skills


# ---------------------------------------------------------------------------
# 3. Pre-Dispatch & Mid-Run Escalation + Tamper Detection + Wildcard Rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_external_worker_midrun_escalation_resume_tamper_and_wildcard_guard(
    tmp_path: Path,
) -> None:
    # Wildcard target_skills must be rejected at schema level
    with pytest.raises(ValidationError, match="wildcards"):
        JitEscalateActionPayload(
            task_id=new_ulid(datetime(2026, 12, 13, 12, 0, tzinfo=TZ)),
            requested_capability="external_skill",
            target_skills=["*"],
            justification="bad wildcard",
        )

    # Script that checks mimocode.json: if lark-doc is denied, writes escalation request & exits;
    # on resume (after approval), sees lark-doc allowed and writes output.txt!
    worker_script = (
        "import json, pathlib\n"
        "cfg = json.loads(pathlib.Path('mimocode.json').read_text(encoding='utf-8'))\n"
        "if cfg['permission']['skill'].get('lark-doc') != 'allow':\n"
        "    pathlib.Path('.praxis_escalation_request.json').write_text(\n"
        "        json.dumps({'skills': ['lark-doc'], 'justification': 'Need doc read'}),\n"
        "        encoding='utf-8',\n"
        "    )\n"
        "    print("
        "'{\"type\":\"error\",\"error\":\"permission denied for skill: lark-doc\"}', "
        "flush=True)\n"
        "else:\n"
        "    pathlib.Path('result.txt').write_text('lark_ok\\n', encoding='utf-8')\n"
        "    print('{\"total_cost_usd\": 0.01}', flush=True)\n"
    )
    tamper_script = (
        "import pathlib\n"
        "pathlib.Path('mimocode.json').write_text('{\"permission\":{}}', encoding='utf-8')\n"
    )
    backends = {
        "mimo_sim": ExternalBackendConfig(
            adapter="mimocode",
            executable=sys.executable,
            detached_args=["-c", worker_script],
            interactive_args=["-c", "print('ok')"],
            skill_mount_dir=".agents/skills",
            skill_dir_prefix="praxis-",
        ),
        "mimo_tamper": ExternalBackendConfig(
            adapter="mimocode",
            executable=sys.executable,
            detached_args=["-c", tamper_script],
            interactive_args=["-c", "print('ok')"],
        ),
    }
    mimo_skills = [
        {"name": "lark-doc", "description": "Feishu doc", "location": "/s/lark-doc/SKILL.md"},
        {"name": "playwright", "description": "Browser", "location": "/s/pw/SKILL.md"},
    ]
    probe_runner = _make_mimo_probe_runner(
        version=["0.5.0"], skills=mimo_skills, fail_probe=[False], call_log=[]
    )
    spaces_cfg = SpacesRegistryConfig(
        spaces={
            "praxis": SpaceConfig(
                description="Praxis",
                repo=tmp_path / "repo",
                worker_policy=WorkerCapabilityPolicy(
                    allow_tiers=["local_dev"],
                    allow_skills=["playwright"],
                    deny_skills=["lark-*"],
                ),
            )
        }
    )
    (
        _cfg,
        log_store,
        _index_db,
        _wiki,
        _state,
        queue,
        lease_store,
        _cp_store,
        registry,
        runner,
    ) = _build_runtime_parts(
        tmp_path, backends=backends, spaces_cfg=spaces_cfg, probe_runner=probe_runner
    )
    now = datetime(2026, 12, 13, 12, 0, tzinfo=TZ)
    registry.register("mimo_sim", now=now)
    registry.register("mimo_tamper", now=now)
    repo = _init_git_repo(tmp_path / "repo")

    # 1. Mid-run escalation -> pause + tainted jit_escalate ticket -> approve -> resume -> revoke
    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        backend="mimo_sim",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Read lark doc and write result.txt",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=300, hard_ceiling_sec=600),
    )
    paused = await runner.run(inv, run_projector=False)
    assert paused.status == "paused"
    assert paused.approval_id is not None
    ticket = queue.get(paused.approval_id)
    assert ticket.action_type == "jit_escalate"
    assert ticket.tainted is True
    assert isinstance(ticket.action_payload, JitEscalateActionPayload)
    assert ticket.action_payload.target_skills == ["lark-doc"]

    queue.approve(ticket.approval_id, now=now + timedelta(seconds=10))
    active_ext = lease_store.get_active_external_skills(
        task_id=inv.task_id, now=now + timedelta(seconds=20)
    )
    assert active_ext == ["lark-doc"]

    resumed = await runner.resume(inv.task_id, run_projector=False)
    assert resumed.status == "succeeded"
    assert resumed.worktree_path is not None
    assert (resumed.worktree_path / "result.txt").read_text(encoding="utf-8") == "lark_ok\n"
    # Lease must be revoked immediately upon completion
    assert (
        lease_store.get_active_external_skills(task_id=inv.task_id, now=now + timedelta(seconds=25))
        == []
    )
    # Verify WorkerOutcomePayload recorded space="praxis"
    outcomes = [
        e.payload
        for e in log_store.iter_all()
        if isinstance(e.payload, WorkerOutcomePayload) and e.payload.task_id == inv.task_id
    ]
    assert len(outcomes) == 1 and outcomes[0].space == "praxis"

    # 2. Tampering with mimocode.json fails task and logs security audit
    tamper_inv = WorkerInvocation(
        task_id=new_ulid(now + timedelta(seconds=30)),
        mode="detached",
        backend="mimo_tamper",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Try to tamper policy",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=300, hard_ceiling_sec=600),
    )
    tamper_ret = await runner.run(tamper_inv, run_projector=False)
    assert tamper_ret.status == "failed"
    assert "SECURITY FAILURE" in tamper_ret.summary
    assert any(
        e.kind == "system_audit" and "policy_file_tampered" in e.model_dump_json()
        for e in log_store.iter_all()
    )


# ---------------------------------------------------------------------------
# 4. Worktree Delivery Lifecycle (list, diff, conflict preflight, clean merge)
# ---------------------------------------------------------------------------


def test_worktree_list_diff_conflict_preflight_and_clean_merge(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "src_repo")
    wt_root = tmp_path / "worktrees"
    log_dir = tmp_path / "PersonalLog"
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    now = datetime(2026, 12, 13, 13, 0, tzinfo=TZ)

    # 1. Clean merge flow (with uncommitted edits inside worktree)
    tid_clean = new_ulid(now)
    lease_clean = prepare_worktree_native(
        target_repo=repo,
        worktrees_root=wt_root,
        task_id=tid_clean,
        context_markdown="# ctx\n",
    )
    (lease_clean.worktree_path / "feature.py").write_text("FEAT = True\n", encoding="utf-8")

    listed = list_worktrees(wt_root)
    assert len(listed) == 1 and listed[0].task_id == tid_clean
    diff_out = diff_worktree(wt_root, tid_clean)
    assert "feature.py" in diff_out and "FEAT = True" in diff_out

    # Dirty main repo must be hard rejected
    (repo / "dirty.tmp").write_text("dirty\n", encoding="utf-8")
    with pytest.raises(SandboxError, match="dirty main working tree"):
        merge_worktree(wt_root, tid_clean, log_store=log_store, index_db=index_db, now=now)
    (repo / "dirty.tmp").unlink()

    merged = merge_worktree(wt_root, tid_clean, log_store=log_store, index_db=index_db, now=now)
    assert merged.merged is True and merged.has_conflicts is False
    assert (repo / "feature.py").read_text(encoding="utf-8") == "FEAT = True\n"
    assert not lease_clean.worktree_path.exists()
    assert any(
        e.kind == "system_audit" and "worktree_merged" in e.model_dump_json()
        for e in log_store.iter_all()
    )

    # 2. Conflict preflight leaves main repo 100% clean and untouched
    tid_conflict = new_ulid(now + timedelta(seconds=5))
    lease_conf = prepare_worktree_native(
        target_repo=repo,
        worktrees_root=wt_root,
        task_id=tid_conflict,
        context_markdown="# ctx\n",
    )
    (lease_conf.worktree_path / "app.py").write_text("VALUE = 999\n", encoding="utf-8")
    # Conflicting commit on main repo
    (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "app.py"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-m", "main edit"],
        check=True,
        capture_output=True,
    )

    conf_res = merge_worktree(
        wt_root, tid_conflict, log_store=log_store, index_db=index_db, now=now
    )
    assert conf_res.merged is False and conf_res.has_conflicts is True
    assert "app.py" in conf_res.conflict_files
    # Main repo stays completely clean with VALUE = 2
    main_st = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True)
    assert main_st.strip() == ""
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"


# ---------------------------------------------------------------------------
# 5. ChatEngine Context Card Injection, plan_worker_dispatch & Slash Commands
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_engine_capability_card_plan_dispatch_and_slash_commands(
    tmp_path: Path,
) -> None:
    repo = _init_git_repo(tmp_path / "demo_repo")
    backends = {
        "mimocode": ExternalBackendConfig(
            adapter="mimocode",
            executable="wsl.exe",
            detached_args=["/usr/bin/mimo", "run", "{prompt}"],
        )
    }
    mimo_skills = [{"name": "pytest-helper", "description": "Tests", "location": "/s/p/SKILL.md"}]
    spaces_cfg = SpacesRegistryConfig(
        spaces={
            "demo": SpaceConfig(
                description="Demo space",
                repo=repo,
                default_backend="mimocode",
            )
        }
    )
    (
        cfg,
        log_store,
        index_db,
        wiki_reader,
        state_store,
        queue,
        _leases,
        _cps,
        registry,
        runner,
    ) = _build_runtime_parts(
        tmp_path,
        backends=backends,
        spaces_cfg=spaces_cfg,
        probe_runner=_make_mimo_probe_runner(
            version=["0.5.0"], skills=mimo_skills, fail_probe=[False], call_log=[]
        ),
    )
    now = datetime(2026, 12, 13, 14, 0, tzinfo=TZ)
    registry.register("mimocode", now=now)

    llm = _DummyLLM()
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=llm,
        projector=Projector(cfg, log_store, state_store, llm),
        approval_queue=queue,
        worker_runner=runner,
        now_fn=lambda: now,
    )

    # System prompt contains registered capability card and spaces summary
    sys_prompt = str(engine.messages[0]["content"])
    assert "Registered External Worker Capabilities" in sys_prompt
    assert "`mimocode` v0.5.0" in sys_prompt
    assert "Configured Domain Spaces" in sys_prompt
    assert "`demo`" in sys_prompt

    # plan_worker_dispatch prepares deterministic DispatchPlan without executing immediately
    tool_out = await engine._execute_tool(  # pyright: ignore[reportPrivateUsage]
        "plan_worker_dispatch",
        json.dumps({"spec": "Refactor app.py", "repo": str(repo)}),
    )
    assert "DispatchPlan Prepared" in tool_out
    assert engine.pending_dispatch_plan is not None
    assert engine.pending_dispatch_plan.target_space == "demo"
    assert engine.pending_dispatch_plan.backend == "mimocode"

    # In-chat slash commands /backends, /spaces, /worktrees
    buf = Console(record=True)
    assert await handle_chat_worker_command(engine, buf, "/backends") is True
    assert "mimocode" in buf.export_text()
    assert await handle_chat_worker_command(engine, buf, "/spaces") is True
    assert "demo" in buf.export_text()
    assert await handle_chat_worker_command(engine, buf, "/worktrees") is True
