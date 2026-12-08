"""Tests for four-tier physical sandboxes (M4 spec cases #15 - #18)."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest

from praxis.errors import (
    HostScriptError,
    PathTraversalError,
    SandboxError,
    SandboxUnavailableError,
    WorkerConfigError,
)
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext
from praxis.memory.context_packer import load_role_prompt, pack_worker_context
from praxis.schemas.approval import ApprovalTicket, HostCmdActionPayload
from praxis.schemas.state import ActiveStateL1
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.sandbox import (
    HostGatedSandbox,
    ToolReadonlySandbox,
    build_container_argv,
    build_sanitized_env,
    clean_worktrees,
    ensure_docker_available,
    execute_host_cmd_payload,
    prepare_worktree_native,
)
from praxis.workers.web import WebReadonlySandbox, validate_public_url

TZ = ZoneInfo("Asia/Shanghai")


def _init_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "README.md").write_text("# Demo Repo\n", encoding="utf-8")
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
        ["git", "-C", str(repo_dir), "commit", "-m", "initial commit"],
        check=True,
        capture_output=True,
    )
    return repo_dir


def test_tier0_tool_readonly_no_write_or_shell_and_blocks_traversal(tmp_path: Path) -> None:
    wiki_dir = tmp_path / "PersonalWiki"
    wiki_dir.mkdir()
    (wiki_dir / "AGENTS.md").write_text("# Map\n", encoding="utf-8")
    log_dir = tmp_path / "PersonalLog"
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    repo_dir = _init_git_repo(tmp_path / "demo_repo")
    (repo_dir / "main.py").write_text("print('hello')\n", encoding="utf-8")

    sb = ToolReadonlySandbox(
        wiki_reader=WikiReader(wiki_dir),
        log_store=log_store,
        index_db=index_db,
        now_fn=lambda: datetime(2026, 12, 8, 9, 0, tzinfo=TZ),
        repo_root=repo_dir,
    )
    tool_names = {t["function"]["name"] for t in sb.tool_schemas()}
    assert tool_names == {"read_wiki", "search_log", "read_file"}
    assert "shell" not in tool_names
    assert "write_file" not in tool_names

    # Valid read works; disallowed tools & traversal are blocked
    assert "print('hello')" in sb.execute_tool("read_file", '{"rel_path": "main.py"}')
    assert "Disallowed" in sb.execute_tool("shell", '{"cmd": "echo pwn"}')
    with pytest.raises(PathTraversalError):
        sb.read_repo_file("../PersonalWiki/AGENTS.md")
    with pytest.raises(PathTraversalError):
        sb.read_repo_file(".git/config")


def test_tier1_worktree_native_isolation_clean_status_and_env_strip(tmp_path: Path) -> None:
    repo = _init_git_repo(tmp_path / "src_repo")
    wt_root = tmp_path / "worktrees"
    task_id = "01M98K00000000000000000001"

    lease = prepare_worktree_native(
        target_repo=repo,
        worktrees_root=wt_root,
        task_id=task_id,
        context_markdown="# Context\nMinimal worker brief.\n",
    )
    assert lease.worktree_path.is_dir()
    assert lease.branch_name == f"praxis/{task_id}"
    assert lease.context_file.is_file()

    # Worktree git status must stay completely clean despite .praxis_context.md
    status = subprocess.run(
        ["git", "-C", str(lease.worktree_path), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert status.stdout.strip() == ""

    # Environment stripping removes unrelated secrets while preserving whitelisted + backend key
    fake_env = {
        "PATH": "/usr/bin",
        "ANTHROPIC_API_KEY": "sk-ant-allowed",
        "MIMO_API_KEY": "sk-mimo-secret-must-strip",
        "AWS_SECRET_ACCESS_KEY": "aws-secret-must-strip",
    }
    clean_env = build_sanitized_env(
        allow_keys=["PATH"],
        backend_env_keys=["ANTHROPIC_API_KEY"],
        source_env=fake_env,
    )
    assert clean_env == {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "sk-ant-allowed"}

    # Clean worktree can be safely removed
    removed = clean_worktrees(wt_root)
    assert removed == [task_id]
    assert not lease.worktree_path.exists()


def test_tier2_container_isolated_never_degrades_when_docker_unavailable(tmp_path: Path) -> None:
    def _missing_docker(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("docker not found")

    with pytest.raises(SandboxUnavailableError, match="Refusing to degrade"):
        ensure_docker_available(runner=_missing_docker)

    def _stopped_docker(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["docker", "info"], returncode=1, stdout="", stderr="Cannot connect to daemon"
        )

    with pytest.raises(SandboxUnavailableError, match="Refusing to degrade"):
        ensure_docker_available(runner=_stopped_docker)

    argv = build_container_argv(
        worktree_path=tmp_path,
        image="python:3.12-slim",
        command_argv=["python", "-c", "print(1)"],
    )
    assert "--network=none" in argv
    assert "--cap-drop=ALL" in argv
    assert "--security-opt=no-new-privileges" in argv
    assert "--read-only" in argv
    assert "--tmpfs" in argv


def test_tier3_host_gated_whitelist_regex_approval_and_no_shell(tmp_path: Path) -> None:
    log_dir = tmp_path / "PersonalLog"
    home = tmp_path / ".praxis"
    home.mkdir()
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
    )

    scripts_toml = home / "host-scripts.toml"
    scripts_toml.write_text(
        """[scripts.esp32_serial_peek]
command = ["py", "-m", "serial.tools.miniterm", "{port}", "115200"]
arg_patterns = { port = "^COM\\\\d{1,2}$" }
require_approval = false

[scripts.esp32_flash]
command = ["esptool", "--port", "{port}", "write_flash", "0x0", "{firmware}"]
arg_patterns = { port = "^COM\\\\d{1,2}$", firmware = "^[\\\\w./\\\\\\\\-]+\\\\.bin$" }
require_approval = true
""",
        encoding="utf-8",
    )

    recorded_calls: list[tuple[list[str], bool]] = []

    def _fake_runner(
        argv: list[str],
        *,
        shell: bool = False,
        **_kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        recorded_calls.append((argv, shell))
        return subprocess.CompletedProcess(args=argv, returncode=0, stdout="OK", stderr="")

    host_sb = HostGatedSandbox(
        host_scripts_path=scripts_toml,
        approval_queue=queue,
        runner=_fake_runner,
    )
    now = datetime(2026, 12, 8, 9, 30, tzinfo=TZ)

    # 1. Unregistered script -> rejected
    with pytest.raises(HostScriptError, match="not registered"):
        host_sb.invoke(
            script_name="rm_rf_root",
            args={},
            cwd=tmp_path,
            taint=TaintContext(),
            now=now,
        )

    # 2. Shell injection in arg -> rejected by fullmatch regex
    with pytest.raises(HostScriptError, match="rejected by pattern"):
        host_sb.invoke(
            script_name="esp32_serial_peek",
            args={"port": "COM3; calc.exe"},
            cwd=tmp_path,
            taint=TaintContext(),
            now=now,
        )

    # 3. Clean read-only whitelisted probe -> runs directly with shell=False
    res_clean = host_sb.invoke(
        script_name="esp32_serial_peek",
        args={"port": "COM3"},
        cwd=tmp_path,
        taint=TaintContext(),
        now=now,
    )
    assert isinstance(res_clean, str)
    assert res_clean.startswith("exit=0")
    assert recorded_calls[-1] == (["py", "-m", "serial.tools.miniterm", "COM3", "115200"], False)

    # 4. require_approval=true -> enqueues ApprovalTicket instead of executing
    res_flash = host_sb.invoke(
        script_name="esp32_flash",
        args={"port": "COM3", "firmware": "build/app.bin"},
        cwd=tmp_path,
        taint=TaintContext(),
        now=now,
    )
    assert isinstance(res_flash, ApprovalTicket)
    assert res_flash.action_type == "host_cmd"
    assert len(recorded_calls) == 1  # NOT executed yet

    # 5. Even read-only probe MUST go through approval when tainted=True
    dirty_taint = TaintContext()
    dirty_taint.mark_tainted("external_ev_1")
    res_dirty = host_sb.invoke(
        script_name="esp32_serial_peek",
        args={"port": "COM3"},
        cwd=tmp_path,
        taint=dirty_taint,
        now=now,
    )
    assert isinstance(res_dirty, ApprovalTicket)
    assert res_dirty.tainted is True

    # 6. Approving flash ticket executes via argv list with shell=False
    queue.register_executor(
        "host_cmd",
        lambda t: execute_host_cmd_payload(
            t.action_payload,  # type: ignore[arg-type]
            runner=_fake_runner,
        ),
    )
    executed_ticket, detail = queue.approve(res_flash.approval_id, now=now)
    assert executed_ticket.status == "executed"
    assert "exit=0" in detail
    assert isinstance(res_flash.action_payload, HostCmdActionPayload)
    assert recorded_calls[-1] == (
        ["esptool", "--port", "COM3", "write_flash", "0x0", "build/app.bin"],
        False,
    )


@pytest.mark.asyncio
async def test_web_readonly_ssrf_guard_offline_fetch_and_zero_private_context(
    tmp_path: Path,
) -> None:
    # 1. SSRF protection rejects private IPs, localhost, non-http schemes, and private DNS
    for bad_url in (
        "http://127.0.0.1:8080/secret",
        "http://localhost/admin",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "file:///C:/Windows/win.ini",
    ):
        with pytest.raises(SandboxError):
            validate_public_url(bad_url)

    with pytest.raises(SandboxError, match="non-public IP"):
        validate_public_url("https://internal.example.com/", resolver=lambda _h: ["10.0.0.5"])

    # 2. Offline MockTransport verifies DDG HTML search & script-stripped HTML fetch
    def _handler(request: httpx.Request) -> httpx.Response:
        if "duckduckgo.com" in str(request.url):
            html = (
                '<html><body><a class="result__a" href="https://yz.ucas.ac.cn/line">UCAS 2025</a>'
                '<a class="result__snippet">Automation score line 310</a></body></html>'
            )
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(
            200,
            text=(
                "<html><head><script>alert(1)</script></head>"
                "<body><h1>Official 310</h1></body></html>"
            ),
            headers={"content-type": "text/html"},
        )

    web_sb = WebReadonlySandbox(
        transport=httpx.MockTransport(_handler),
        dns_resolver=lambda _h: ["93.184.216.34"],
    )
    search_out = await web_sb.execute_tool("web_search", '{"query": "UCAS automation line"}')
    assert "UCAS 2025" in search_out
    assert "https://yz.ucas.ac.cn/line" in search_out

    fetch_out = await web_sb.execute_tool("fetch_url", '{"url": "https://yz.ucas.ac.cn/line"}')
    assert "Official 310" in fetch_out
    assert "alert(1)" not in fetch_out
    disallowed = await web_sb.execute_tool("read_wiki", '{"rel_path": "00-Me/profile.md"}')
    assert "Disallowed" in disallowed

    # 3. web_readonly context packing strips ALL 00-Me/PersonalWiki/L1 private context
    wiki_dir = tmp_path / "PersonalWiki"
    (wiki_dir / "00-Me").mkdir(parents=True)
    (wiki_dir / "00-Me" / "profile.md").write_text("SECRET_BIRTH_YEAR_1998", encoding="utf-8")
    (wiki_dir / "00-Me" / "principles.md").write_text("SECRET_PRINCIPLE", encoding="utf-8")
    roles_dir = tmp_path / "roles"
    roles_dir.mkdir()

    packed = pack_worker_context(
        wiki_reader=WikiReader(wiki_dir),
        state_l1=ActiveStateL1(updated_at=datetime(2026, 12, 8, 9, 0, tzinfo=TZ)),
        spec="Query UCAS 2025 score line",
        roles_dir=roles_dir,
        role_profile="roles/web-researcher.md",
        include_local_private_context=False,
    )
    assert "SECRET_BIRTH_YEAR_1998" not in packed
    assert "SECRET_PRINCIPLE" not in packed
    assert "Query UCAS 2025 score line" in packed

    # 4. Unknown explicit role raises WorkerConfigError instead of silently returning ""
    with pytest.raises(WorkerConfigError, match="not found"):
        load_role_prompt(roles_dir, "roles/nonexistent-role.md")
