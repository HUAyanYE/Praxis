"""Unit & integration tests for unified Role + Skill progressive disclosure (M4)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from praxis.chat import parse_external_worker_chat_args
from praxis.config import (
    ExternalBackendConfig,
    PathsConfig,
    PraxisConfig,
    WorkersConfig,
    render_default_config_toml,
)
from praxis.errors import PathTraversalError, WorkerConfigError
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage, ToolCall
from praxis.memory.projector import Projector
from praxis.schemas.telemetry import TelemetryStore
from praxis.schemas.worker import WorkerBudget, WorkerInvocation
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore, new_ulid
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.checkpoints import CheckpointStore
from praxis.workers.external_cli import build_external_cli_argv, parse_external_cli_cost_usd
from praxis.workers.runner import WorkerRunner
from praxis.workers.skills import (
    list_available_roles,
    list_available_skills,
    load_role_spec,
    read_authorized_skill_file,
    resolve_worker_role_and_skills,
    seed_builtin_roles_and_skills,
)

TZ = ZoneInfo("Asia/Shanghai")


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@praxis.local"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Praxis Test"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


class _ProgressiveSkillMockLLM:
    """Mock LLM that verifies progressive disclosure and calls `read_skill` on turn 1."""

    def __init__(self, *, target_skill: str, target_path: str = "SKILL.md") -> None:
        self.target_skill = target_skill
        self.target_path = target_path
        self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        temperature: float = 0.0,
    ) -> LLMResult[Any]:
        parsed = response_model.model_validate(
            {"summary": "Mock exit digest", "artifacts": ["app.py"]}
        )
        return LLMResult(parsed=parsed, raw_text="{}", usage=LLMUsage())

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        on_text_delta: Any = None,
        on_reasoning_delta: Any = None,
    ) -> ChatTurnResult:
        self.calls.append((list(messages), tools))
        if len(self.calls) == 1:
            return ChatTurnResult(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_skill_1",
                        name="read_skill",
                        arguments_json=json.dumps(
                            {"name": self.target_skill, "path": self.target_path}
                        ),
                    )
                ],
                usage=LLMUsage(prompt_tokens=120, completion_tokens=20),
            )
        tool_msg = messages[-1]["content"]
        return ChatTurnResult(
            content=f"Completed using skill content: {tool_msg[:200]}",
            tool_calls=[],
            usage=LLMUsage(prompt_tokens=200, completion_tokens=40),
        )


def _setup_runtime(
    tmp_path: Path,
    *,
    backends: dict[str, ExternalBackendConfig] | None = None,
    llm: Any | None = None,
) -> tuple[WorkerRunner, TelemetryStore, Path, Path]:
    wiki = tmp_path / "wiki"
    (wiki / "00-Me").mkdir(parents=True)
    (wiki / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")
    (wiki / "00-Me" / "principles.md").write_text("Radical honesty.\n", encoding="utf-8")
    (wiki / "00-Me" / "profile.md").write_text("Owner profile.\n", encoding="utf-8")

    log_dir = tmp_path / "log"
    home = tmp_path / "home"
    roles_dir = home / "roles"
    skills_dir = home / "skills"
    seed_builtin_roles_and_skills(roles_dir, skills_dir)

    cfg = PraxisConfig(
        paths=PathsConfig(wiki_dir=wiki, log_dir=log_dir),
        workers=WorkersConfig(
            worktrees_root=home / "worktrees",
            backends=backends or {},
        ),
    )
    log_store = LogStore(log_dir, TZ)
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )
    telemetry = TelemetryStore(home / "telemetry" / "runs.jsonl")
    mock_llm = llm or _ProgressiveSkillMockLLM(target_skill="clean-diff")
    projector = Projector(cfg, log_store, state_store, mock_llm)

    runner = WorkerRunner(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        approval_queue=queue,
        telemetry_store=telemetry,
        llm_client=mock_llm,
        projector=projector,
        roles_dir=roles_dir,
        skills_dir=skills_dir,
        checkpoint_store=CheckpointStore(home / "paused-tasks.json"),
        now_fn=lambda: datetime(2026, 12, 8, 10, 0, tzinfo=TZ),
    )
    return runner, telemetry, roles_dir, skills_dir


def test_role_and_skill_registry_frontmatter_and_privacy_guard(tmp_path: Path) -> None:
    roles_dir = tmp_path / "roles"
    skills_dir = tmp_path / "skills"
    seed_builtin_roles_and_skills(roles_dir, skills_dir)

    # Built-in roles + skills are seeded cleanly
    roles = {r.name: r for r in list_available_roles(roles_dir)}
    skills = {s.name: s for s in list_available_skills(skills_dir)}
    assert {"software-engineer", "code-auditor", "red-team", "web-researcher"} <= set(roles)
    assert {"clean-diff", "evidence-first-audit"} <= set(skills)
    assert roles["software-engineer"].skills == ("clean-diff",)

    # Plain Markdown role without frontmatter remains 100% compatible
    (roles_dir / "plain-reviewer.md").write_text("You are a plain reviewer.\n", encoding="utf-8")
    plain = load_role_spec(roles_dir, "plain-reviewer")
    assert plain is not None
    assert plain.skills == ()
    assert "plain reviewer" in plain.body

    # Private skill is blocked from web_readonly (Lethal Trifecta guard)
    priv_dir = skills_dir / "private-notes"
    priv_dir.mkdir(parents=True)
    (priv_dir / "SKILL.md").write_text(
        "---\nname: private-notes\ndescription: Internal SOP\ncontains_private_data: true\n---\n"
        "Secret SOP body.\n",
        encoding="utf-8",
    )
    with pytest.raises(WorkerConfigError, match="contains_private_data=true"):
        resolve_worker_role_and_skills(
            roles_dir=roles_dir,
            skills_dir=skills_dir,
            role_profile="web-researcher",
            extra_skills=["private-notes"],
            sandbox_profile="web_readonly",
        )

    # Unknown skill fails strictly (no silent drop)
    with pytest.raises(WorkerConfigError, match="not found"):
        resolve_worker_role_and_skills(
            roles_dir=roles_dir,
            skills_dir=skills_dir,
            role_profile="red-team",
            extra_skills=["nonexistent-skill"],
            sandbox_profile="tool_readonly",
        )

    # Authorized reader blocks unauthorized skill & path traversal
    _, resolved = resolve_worker_role_and_skills(
        roles_dir=roles_dir,
        skills_dir=skills_dir,
        role_profile="software-engineer",
        sandbox_profile="tool_readonly",
    )
    auth_map = {s.name: s for s in resolved}
    assert "Clean Diff" in read_authorized_skill_file(auth_map, "clean-diff")
    with pytest.raises(PathTraversalError):
        read_authorized_skill_file(auth_map, "evidence-first-audit")
    with pytest.raises(PathTraversalError):
        read_authorized_skill_file(auth_map, "clean-diff", "../private-notes/SKILL.md")


@pytest.mark.asyncio
async def test_inhouse_worker_progressive_disclosure_and_telemetry(tmp_path: Path) -> None:
    llm = _ProgressiveSkillMockLLM(target_skill="custom-check", target_path="references/rules.md")
    runner, telemetry, roles_dir, skills_dir = _setup_runtime(tmp_path, llm=llm)

    # Create a shared custom skill with a reference file + shared custom role
    sk_dir = skills_dir / "custom-check"
    (sk_dir / "references").mkdir(parents=True)
    (sk_dir / "SKILL.md").write_text(
        "---\nname: custom-check\ndescription: Custom verification rule\n---\n"
        "UNIQUE_SKILL_BODY_SENTINEL\n",
        encoding="utf-8",
    )
    (sk_dir / "references" / "rules.md").write_text(
        "REFERENCE_RULE_TOKEN_999\n",
        encoding="utf-8",
    )
    (roles_dir / "shared-specialist.md").write_text(
        "---\ndescription: Shared specialist\nskills:\n  - custom-check\n---\n"
        "ROLE_IDENTITY_SHARED_SPECIALIST\n",
        encoding="utf-8",
    )

    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        role_profile="shared-specialist",
        backend="inhouse_subagent",
        sandbox_profile="tool_readonly",
        spec="Audit the component.",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=120),
    )
    ret = await runner.run(inv, run_projector=False)
    assert ret.status == "succeeded"

    # Initial system prompt contains Role + manifest ONLY (progressive disclosure: NOT body!)
    first_messages, first_tools = llm.calls[0]
    sys_prompt = first_messages[0]["content"]
    assert "ROLE_IDENTITY_SHARED_SPECIALIST" in sys_prompt
    assert "`custom-check`" in sys_prompt
    assert "UNIQUE_SKILL_BODY_SENTINEL" not in sys_prompt
    tool_names = [t["function"]["name"] for t in (first_tools or [])]
    assert "read_skill" in tool_names

    # Second turn received the reference file via read_skill
    assert "REFERENCE_RULE_TOKEN_999" in ret.summary

    # Telemetry records role_profile + skills_used
    metrics = telemetry.read_range(datetime(2026, 12, 1, tzinfo=TZ))
    assert len(metrics) == 1
    assert metrics[0].role_profile == "shared-specialist"
    assert metrics[0].skills_used == ["custom-check"]


@pytest.mark.asyncio
async def test_inhouse_worker_inlines_small_standalone_skill_without_tool_hop(
    tmp_path: Path,
) -> None:
    class _SingleTurnMockLLM:
        def __init__(self) -> None:
            self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []

        async def complete_json(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            response_model: type[Any],
            temperature: float = 0.0,
        ) -> LLMResult[Any]:
            parsed = response_model.model_validate({"summary": "ok", "artifacts": []})
            return LLMResult(parsed=parsed, raw_text="{}", usage=LLMUsage())

        async def chat_turn(
            self,
            *,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            temperature: float = 0.2,
            on_text_delta: Any = None,
            on_reasoning_delta: Any = None,
        ) -> ChatTurnResult:
            self.calls.append((list(messages), tools))
            return ChatTurnResult(
                content="Audited in 1 turn with zero tool hops.",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=100, completion_tokens=20),
            )

    llm = _SingleTurnMockLLM()
    runner, telemetry, _, _ = _setup_runtime(tmp_path, llm=llm)
    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        role_profile="code-auditor",
        backend="inhouse_subagent",
        sandbox_profile="tool_readonly",
        spec="Audit the patch.",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=120),
    )
    ret = await runner.run(inv, run_projector=False)
    assert ret.status == "succeeded"
    assert len(llm.calls) == 1
    first_messages, first_tools = llm.calls[0]
    sys_prompt = first_messages[0]["content"]
    # Built-in evidence-first-audit is short & standalone -> inlined directly, no read_skill hop!
    assert "Evidence-First Audit SOP" in sys_prompt
    tool_names = [t["function"]["name"] for t in (first_tools or [])]
    assert "read_skill" not in tool_names

    metrics = telemetry.read_range(datetime(2026, 12, 1, tzinfo=TZ))
    assert metrics[0].role_profile == "code-auditor"
    assert metrics[0].skills_used == ["evidence-first-audit"]


@pytest.mark.asyncio
async def test_inhouse_worker_uses_progressive_disclosure_for_large_skill(tmp_path: Path) -> None:
    llm = _ProgressiveSkillMockLLM(target_skill="huge-sop", target_path="SKILL.md")
    runner, _, roles_dir, skills_dir = _setup_runtime(tmp_path, llm=llm)

    sk_dir = skills_dir / "huge-sop"
    sk_dir.mkdir(parents=True)
    huge_body = "HUGE_SOP_HEADER\n" + ("detailed checklist rule line.\n" * 120)
    (sk_dir / "SKILL.md").write_text(
        f"---\nname: huge-sop\ndescription: Large SOP exceeding inline threshold\n---\n{huge_body}",
        encoding="utf-8",
    )
    (roles_dir / "heavy-auditor.md").write_text(
        "---\ndescription: Heavy auditor\nskills:\n  - huge-sop\n---\nHeavy auditor body.\n",
        encoding="utf-8",
    )

    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        role_profile="heavy-auditor",
        backend="inhouse_subagent",
        sandbox_profile="tool_readonly",
        spec="Run deep audit.",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=120),
    )
    ret = await runner.run(inv, run_projector=False)
    assert ret.status == "succeeded"
    first_messages, first_tools = llm.calls[0]
    assert "HUGE_SOP_HEADER" not in first_messages[0]["content"]
    assert "read_skill" in [t["function"]["name"] for t in (first_tools or [])]
    assert "HUGE_SOP_HEADER" in ret.summary


@pytest.mark.asyncio
async def test_external_worker_injects_shared_role_and_stages_excluded_skills(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    # Fake external CLI script: inspects prompt, reads .praxis_skills & .praxis_context.md,
    # verifies git status excludes both, and writes a proof file.
    probe_script = tmp_path / "probe_cli.py"
    probe_script.write_text(
        "import json, pathlib, subprocess, sys\n"
        "prompt = sys.argv[1]\n"
        "assert 'ROLE_IDENTITY_SHARED_SPECIALIST' in prompt, 'missing inline role'\n"
        "assert '.praxis_context.md' in prompt, 'missing context charter'\n"
        "assert '.praxis_skills/custom-check/SKILL.md' in prompt, 'missing skill pointer'\n"
        "assert pathlib.Path('.praxis_context.md').is_file()\n"
        "skill_txt = pathlib.Path('.praxis_skills/custom-check/SKILL.md').read_text('utf-8')\n"
        "assert 'UNIQUE_SKILL_BODY_SENTINEL' in skill_txt\n"
        "assert not pathlib.Path('.praxis_skills/clean-diff').exists(), 'leaked skill'\n"
        "st = subprocess.check_output(['git', 'status', '--short'], text=True)\n"
        "assert '.praxis_context.md' not in st and '.praxis_skills' not in st, f'polluted: {st}'\n"
        "pathlib.Path('app.py').write_text('VALUE = 42\\n', encoding='utf-8')\n"
        "print(json.dumps({'type': 'step_finish', 'part': {'cost': 0.0012}}))\n",
        encoding="utf-8",
    )

    backends = {
        "probe": ExternalBackendConfig(
            executable=sys.executable,
            detached_args=[str(probe_script), "{prompt}"],
            interactive_args=[str(probe_script), "{prompt}"],
        )
    }
    runner, telemetry, roles_dir, skills_dir = _setup_runtime(tmp_path, backends=backends)

    # Exact SAME Role + Skill as in-house worker test above!
    sk_dir = skills_dir / "custom-check"
    sk_dir.mkdir(parents=True)
    (sk_dir / "SKILL.md").write_text(
        "---\nname: custom-check\ndescription: Custom verification rule\n---\n"
        "UNIQUE_SKILL_BODY_SENTINEL\n",
        encoding="utf-8",
    )
    (roles_dir / "shared-specialist.md").write_text(
        "---\ndescription: Shared specialist\nskills:\n  - custom-check\n---\n"
        "ROLE_IDENTITY_SHARED_SPECIALIST\n",
        encoding="utf-8",
    )

    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        role_profile="shared-specialist",
        backend="probe",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Update VALUE to 42.",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=120),
    )
    ret = await runner.run(inv, run_projector=False)
    assert ret.status == "succeeded"
    assert ret.cost_usd == pytest.approx(0.0012)
    assert (repo / "app.py").read_text(encoding="utf-8") == "VALUE = 1\n"
    assert ret.worktree_path is not None
    assert (ret.worktree_path / "app.py").read_text(encoding="utf-8") == "VALUE = 42\n"

    metrics = telemetry.read_range(datetime(2026, 12, 1, tzinfo=TZ))
    assert len(metrics) == 1
    assert metrics[0].role_profile == "shared-specialist"
    assert metrics[0].skills_used == ["custom-check"]


@pytest.mark.asyncio
async def test_external_worker_defaults_to_software_engineer_role(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    probe_script = tmp_path / "probe_default.py"
    probe_script.write_text(
        "import pathlib, sys\n"
        "prompt = sys.argv[1]\n"
        "assert 'Expert Role Profile: software-engineer' in prompt\n"
        "assert '.praxis_skills/clean-diff/SKILL.md' in prompt\n"
        "assert pathlib.Path('.praxis_skills/clean-diff/SKILL.md').is_file()\n",
        encoding="utf-8",
    )
    backends = {
        "probe": ExternalBackendConfig(
            executable=sys.executable,
            detached_args=[str(probe_script), "{prompt}"],
            interactive_args=[str(probe_script), "{prompt}"],
        )
    }
    runner, telemetry, _, _ = _setup_runtime(tmp_path, backends=backends)
    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        role_profile=None,
        backend="probe",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Inspect repo.",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=120),
    )
    ret = await runner.run(inv, run_projector=False)
    assert ret.status == "succeeded"
    metrics = telemetry.read_range(datetime(2026, 12, 1, tzinfo=TZ))
    assert metrics[0].role_profile == "software-engineer"
    assert metrics[0].skills_used == ["clean-diff"]


def test_parse_external_worker_chat_args_preserves_windows_paths() -> None:
    backend, repo, role, skills, spec = parse_external_worker_chat_args(
        r"mimocode D:\LocalRepository\Praxis "
        r"--role code-auditor --skill clean-diff 审查 worker 模块"
    )
    assert backend == "mimocode"
    assert repo == r"D:\LocalRepository\Praxis"
    assert role == "code-auditor"
    assert skills == ["clean-diff"]
    assert spec == "审查 worker 模块"

    b2, r2, role2, skills2, spec2 = parse_external_worker_chat_args(
        r"--role software-engineer mimocode D:\Repo fix bug in calc.py"
    )
    assert (b2, r2, role2, skills2, spec2) == (
        "mimocode",
        r"D:\Repo",
        "software-engineer",
        [],
        "fix bug in calc.py",
    )


def test_default_backends_contain_only_mimocode_and_generalized_adapter(tmp_path: Path) -> None:
    import tomllib

    cfg = WorkersConfig()
    assert list(cfg.backends.keys()) == ["mimocode"]
    mimo = cfg.backends["mimocode"]
    assert mimo.skill_mount_dir == ".agents/skills"
    assert mimo.skill_dir_prefix == "praxis-"
    assert mimo.role_extra_args["software-engineer"] == ["--agent", "build"]
    assert mimo.role_extra_args["code-auditor"] == ["--agent", "plan"]

    # Rendered default TOML parses cleanly and keeps only mimocode
    rendered = render_default_config_toml(tmp_path / "wiki", tmp_path / "log")
    parsed = PraxisConfig.model_validate(tomllib.loads(rendered))
    assert list(parsed.workers.backends.keys()) == ["mimocode"]

    # Detached argv injects `--agent plan` cleanly before prompt
    detached_argv = build_external_cli_argv(
        mimo, mode="detached", prompt="audit repo", role_name="code-auditor"
    )
    assert detached_argv[-3:] == ["--agent", "plan", "audit repo"]

    # Interactive argv injects `--agent build` BEFORE `--prompt` (never splitting `--prompt <val>`)
    interactive_argv = build_external_cli_argv(
        mimo, mode="interactive_attached", prompt="fix bug", role_name="software-engineer"
    )
    assert interactive_argv[-4:] == ["--agent", "build", "--prompt", "fix bug"]

    # Generic `-q <prompt>` flag preservation & token-based cost fallback
    custom_cli = ExternalBackendConfig(
        executable="custom-cli",
        detached_args=["run", "-q", "{prompt}"],
        role_extra_args={"code-auditor": ["--readonly"]},
    )
    custom_argv = build_external_cli_argv(
        custom_cli, mode="detached", prompt="audit", role_name="code-auditor"
    )
    assert custom_argv[-3:] == ["--readonly", "-q", "audit"]

    token_log = '{"type": "result", "exit_code": 0, "tokens": {"input": 20000, "output": 500}}\n'
    est = parse_external_cli_cost_usd(
        token_log, input_cost_per_1m_usd=0.5, output_cost_per_1m_usd=2.0
    )
    assert est == pytest.approx(0.011)


@pytest.mark.asyncio
async def test_shared_agents_skills_mount_preserves_repo_skills_and_excludes_praxis_only(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    # Target repo already has its own `.agents/skills/repo-style/SKILL.md`
    repo_skill = repo / ".agents" / "skills" / "repo-style"
    repo_skill.mkdir(parents=True)
    (repo_skill / "SKILL.md").write_text(
        "---\nname: repo-style\ndescription: Repo native style\n---\nREPO_NATIVE_RULE\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "add repo skill"],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    probe_script = tmp_path / "probe_adapter.py"
    probe_script.write_text(
        "import pathlib, subprocess, sys\n"
        "assert '--agent' in sys.argv and 'build' in sys.argv, f'missing agent flag: {sys.argv}'\n"
        "prompt = sys.argv[-1]\n"
        "assert '四级冲突仲裁优先级' in prompt\n"
        "assert '.agents/skills/praxis-clean-diff/SKILL.md' in prompt\n"
        "repo_sk = pathlib.Path('.agents/skills/repo-style/SKILL.md').read_text('utf-8')\n"
        "assert 'REPO_NATIVE_RULE' in repo_sk, 'repo skill was clobbered!'\n"
        "praxis_sk = pathlib.Path('.agents/skills/praxis-clean-diff/SKILL.md').read_text('utf-8')\n"
        "assert 'name: praxis-clean-diff' in praxis_sk\n"
        "st = subprocess.check_output(['git', 'status', '--short'], text=True)\n"
        "assert 'praxis-clean-diff' not in st and '.praxis_context.md' not in st, f'dirty: {st}'\n",
        encoding="utf-8",
    )

    backends = {
        "mimocode": ExternalBackendConfig(
            executable=sys.executable,
            detached_args=[str(probe_script), "{prompt}"],
            interactive_args=[str(probe_script), "{prompt}"],
            skill_mount_dir=".agents/skills",
            skill_dir_prefix="praxis-",
            role_extra_args={"software-engineer": ["--agent", "build"]},
        )
    }
    runner, _, _, _ = _setup_runtime(tmp_path, backends=backends)
    now = datetime(2026, 12, 8, 10, 0, tzinfo=TZ)
    inv = WorkerInvocation(
        task_id=new_ulid(now),
        mode="detached",
        role_profile="software-engineer",
        backend="mimocode",
        sandbox_profile="worktree_native",
        target_repo=repo,
        spec="Verify shared .agents/skills mount.",
        budget=WorkerBudget(est_tier="S", soft_pause_sec=120),
    )
    ret = await runner.run(inv, run_projector=False)
    assert ret.status == "succeeded"
