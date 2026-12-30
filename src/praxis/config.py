"""Configuration loading and path resolution for Praxis."""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

from praxis.errors import ConfigError

DEFAULT_DENY_PATTERNS: list[str] = [
    r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
    r"(?<![A-Za-z0-9_-])(sk|tp|ttp)-[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])",
    r"(?<![0-9])\d{17}[\dXx](?![0-9A-Za-z])",
]


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    wiki_dir: Path = Path("E:/Wiki-Base/PersonalWiki")
    log_dir: Path = Path("E:/Wiki-Base/PersonalLog")


class TimezoneConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = "Asia/Shanghai"

    @field_validator("name")
    @classmethod
    def _validate_tz(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except Exception as exc:  # pragma: no cover - defensive
            raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
        return value

    def zoneinfo(self) -> ZoneInfo:
        return ZoneInfo(self.name)


class LLMProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_url: str = "https://api.xiaomimimo.com/v1"
    model: str = "mimo-v2.6-flash"
    api_key_env: str = "MIMO_API_KEY"
    context_window_tokens: int = Field(default=1_000_000, ge=4096)
    timeout_sec: float = Field(default=60.0, gt=0)
    max_completion_tokens: int = Field(default=65_536, ge=256)
    max_retries: int = Field(default=2, ge=0, le=5)
    supports_json_schema: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)
    input_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1_000_000.0) * self.input_cost_per_1m_usd
            + (completion_tokens / 1_000_000.0) * self.output_cost_per_1m_usd
        )

    def resolve_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ConfigError(
                f"Environment variable {self.api_key_env!r} is not set or empty."
            )
        return key


class LLMConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    default: LLMProviderConfig = Field(default_factory=LLMProviderConfig)


class ProjectorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_max_events: int = Field(default=100, ge=1)
    batch_context_ratio: float = Field(default=0.10, gt=0.0, le=0.5)
    chars_per_token_est: float = Field(default=1.5, gt=0.5, le=5.0)


class L1Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stale_days: int = Field(default=14, ge=1)
    warn_char_budget: int = Field(default=6000, ge=500)
    max_source_logs_per_item: int = Field(default=10, ge=1)


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    half_life_days: float = Field(default=30.0, gt=0.0)


class GuardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    deny_patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_DENY_PATTERNS))


class GatekeeperConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    default_approval_ttl_hours: int = Field(default=12, ge=1, le=168)
    auto_allow_clean_inbox_write: bool = False


class DistillerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lookback_days: int = Field(default=7, ge=1, le=365)
    max_wiki_files_per_run: int = Field(default=8, ge=1, le=32)


DEFAULT_ENV_PASSTHROUGH: list[str] = [
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "COMSPEC",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "HOME",
    "LANG",
    "PYTHONUTF8",
    "WSLENV",
]


class SoftPauseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    S: int = Field(default=300, ge=30)
    M: int = Field(default=900, ge=30)
    L: int = Field(default=1800, ge=30)

    def for_tier(self, tier: str) -> int:
        if tier == "S":
            return self.S
        if tier == "L":
            return self.L
        return self.M


class EnvPassthroughConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    allow: list[str] = Field(default_factory=lambda: list(DEFAULT_ENV_PASSTHROUGH))


class ExternalBackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter: Literal["generic", "mimocode"] = "generic"
    executable: str = Field(min_length=1)
    detached_args: list[str] = Field(default_factory=list[str])
    interactive_args: list[str] = Field(default_factory=list[str])
    version_args: list[str] = Field(default_factory=lambda: ["--version"])
    verify_interval_days: int = Field(default=7, ge=1, le=365)
    env_keys: list[str] = Field(default_factory=list[str])
    skill_mount_dir: str = ".praxis_skills"
    skill_dir_prefix: str = ""
    role_extra_args: dict[str, list[str]] = Field(default_factory=dict[str, list[str]])
    input_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)
    capabilities: list[str] = Field(default_factory=list[str])
    declared_skills: list[str] = Field(default_factory=list[str])
    declared_agents: list[str] = Field(default_factory=list[str])

    @field_validator("skill_mount_dir")
    @classmethod
    def _validate_skill_mount_dir(cls, value: str) -> str:
        norm = value.replace("\\", "/").strip().strip("/")
        if not norm or norm.startswith("/") or ":" in norm:
            raise ValueError(f"Invalid skill_mount_dir: {value!r}")
        parts = [p for p in norm.split("/") if p]
        if ".." in parts or ".git" in parts:
            raise ValueError(f"Disallowed segment in skill_mount_dir: {value!r}")
        return "/".join(parts)


def _default_worker_backends() -> dict[str, ExternalBackendConfig]:
    return {
        "mimocode": ExternalBackendConfig(
            adapter="mimocode",
            executable="wsl.exe",
            detached_args=[
                "/home/wangfengye/.mimocode/bin/mimo",
                "run",
                "-m",
                "xiaomi/mimo-v2.6-flash",
                "--format",
                "json",
                "--yolo",
                "{prompt}",
            ],
            interactive_args=[
                "/home/wangfengye/.mimocode/bin/mimo",
                "-m",
                "xiaomi/mimo-v2.6-flash",
                "--trust",
                "--prompt",
                "{prompt}",
            ],
            env_keys=[],
            skill_mount_dir=".agents/skills",
            skill_dir_prefix="praxis-",
            role_extra_args={
                "software-engineer": ["--agent", "build"],
                "code-auditor": ["--agent", "plan"],
                "red-team": ["--agent", "plan"],
            },
            capabilities=[
                "multi-file-coding",
                "pytest-verification",
                "native-agents-skills",
                "playwright-and-docs",
            ],
        ),
    }


class WorkersConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    worktrees_root: Path = Path("~/.praxis/worktrees")
    hard_ceiling_usd: float = Field(default=5.0, gt=0.0)
    hard_ceiling_sec: int = Field(default=3600, ge=60)
    zero_progress_checks: int = Field(default=3, ge=1)
    zero_progress_interval_sec: int = Field(default=45, ge=1)
    soft_pause_sec: SoftPauseConfig = Field(default_factory=SoftPauseConfig)
    env_passthrough: EnvPassthroughConfig = Field(default_factory=EnvPassthroughConfig)
    backends: dict[str, ExternalBackendConfig] = Field(default_factory=_default_worker_backends)


class RuntimeConfig(BaseModel):
    """Persistent Kernel Daemon (Plan B C/S) scheduling and shutdown settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sync_interval_sec: int = Field(default=300, ge=0, le=86_400)
    recommend_on_sync: bool = True
    idle_flush_minutes: int = Field(default=30, ge=0, le=1440)
    graceful_shutdown_sec: float = Field(default=10.0, gt=0.0, le=120.0)


class MobileConfig(BaseModel):
    """End-to-end encrypted mobile PWA / App gateway settings (E2 Relay)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relay_url: str = Field(default="", max_length=500)
    relay_host_token_env: str | None = Field(default=None, max_length=128)
    pwa_origin: str = Field(default="", max_length=500)
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=65_536, le=100 * 1024 * 1024)


class PraxisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    paths: PathsConfig = Field(default_factory=PathsConfig)
    timezone: TimezoneConfig = Field(default_factory=TimezoneConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    projector: ProjectorConfig = Field(default_factory=ProjectorConfig)
    l1: L1Config = Field(default_factory=L1Config)
    search: SearchConfig = Field(default_factory=SearchConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    gatekeeper: GatekeeperConfig = Field(default_factory=GatekeeperConfig)
    distiller: DistillerConfig = Field(default_factory=DistillerConfig)
    workers: WorkersConfig = Field(default_factory=WorkersConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    mobile: MobileConfig = Field(default_factory=MobileConfig)

    def batch_max_chars(self, context_window_tokens: int | None = None) -> int:
        window = (
            context_window_tokens
            if context_window_tokens is not None
            else self.llm.default.context_window_tokens
        )
        return int(
            window
            * self.projector.batch_context_ratio
            * self.projector.chars_per_token_est
        )


def resolve_praxis_home(override: Path | None = None) -> Path:
    if override is not None:
        return override.expanduser().resolve()
    env_home = os.environ.get("PRAXIS_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser().resolve()
    return (Path.home() / ".praxis").resolve()


def config_path_for(home: Path) -> Path:
    return home / "config.toml"


def state_path_for(home: Path) -> Path:
    return home / "active-state.yaml"


def distill_queue_path_for(home: Path) -> Path:
    return home / "distill-queue.json"


def approvals_path_for(home: Path) -> Path:
    return home / "approvals.json"


def host_scripts_path_for(home: Path) -> Path:
    return home / "host-scripts.toml"


def telemetry_runs_path_for(home: Path) -> Path:
    return home / "telemetry" / "runs.jsonl"


def roles_dir_for(home: Path) -> Path:
    return home / "roles"


def skills_dir_for(home: Path) -> Path:
    return home / "skills"


def leases_path_for(home: Path) -> Path:
    return home / "leases.json"


def paused_tasks_path_for(home: Path) -> Path:
    return home / "paused-tasks.json"


def backends_dir_for(home: Path) -> Path:
    return home / "backends"


def spaces_path_for(home: Path) -> Path:
    return home / "spaces.toml"


def blobs_dir_for(home: Path) -> Path:
    return home / "blobs"


def sources_path_for(home: Path) -> Path:
    return home / "sources.toml"


def sources_state_path_for(home: Path) -> Path:
    return home / "sources" / "state.json"


def inbox_dir_for(home: Path) -> Path:
    return home / "inbox"


def decisions_path_for(home: Path) -> Path:
    return home / "decisions.json"


def decision_boundary_path_for(home: Path) -> Path:
    return home / "decision-boundary.json"


def channel_state_path_for(home: Path) -> Path:
    return home / "channel-state.json"


def models_path_for(home: Path) -> Path:
    return home / "models.toml"


def env_path_for(home: Path) -> Path:
    return home / ".env"


def dpapi_secrets_path_for(home: Path) -> Path:
    return home / "secrets.dpapi.json"


def runtime_descriptor_path_for(home: Path) -> Path:
    return home / "runtime.json"


def runtime_lock_path_for(home: Path) -> Path:
    return home / "runtime.lock"


def daemon_log_path_for(home: Path) -> Path:
    return home / "logs" / "daemon.log"


def mobile_dir_for(home: Path) -> Path:
    return home / "mobile"


def _describe_toml_error(raw_bytes: bytes, exc: tomllib.TOMLDecodeError) -> str:
    """Attach the offending line excerpt to a TOMLDecodeError message."""
    detail = str(exc)
    match = re.search(r"\(at line (\d+), column (\d+)\)", detail)
    if match is None:
        return detail
    line_no = int(match.group(1))
    col_no = int(match.group(2))
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()
    if 1 <= line_no <= len(lines):
        excerpt = lines[line_no - 1]
        detail += f"\n  line {line_no}: {excerpt}"
        detail += f"\n  {' ' * (col_no - 1)}^"
    return detail


def load_config(home: Path | None = None) -> PraxisConfig:
    resolved_home = resolve_praxis_home(home)
    cfg_file = config_path_for(resolved_home)
    if not cfg_file.exists():
        raise ConfigError(
            f"Config file not found at {cfg_file}. Run `praxis init` first."
        )
    raw_bytes = b""
    try:
        raw_bytes = cfg_file.read_bytes()
        # utf-8-sig strips a BOM if present; a bare BOM otherwise reaches
        # tomllib as U+FEFF and fails with a misleading 1:1 parse error.
        data = tomllib.loads(raw_bytes.decode("utf-8-sig"))
        return PraxisConfig.model_validate(data)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(
            f"Failed to load config from {cfg_file}: {_describe_toml_error(raw_bytes, exc)}"
        ) from exc
    except Exception as exc:
        raise ConfigError(f"Failed to load config from {cfg_file}: {exc}") from exc


def render_default_config_toml(wiki_dir: Path, log_dir: Path) -> str:
    wiki_posix = wiki_dir.as_posix()
    log_posix = log_dir.as_posix()
    return f'''[paths]
wiki_dir = "{wiki_posix}"
log_dir = "{log_posix}"

[timezone]
name = "Asia/Shanghai"

[llm.default]
base_url = "https://api.xiaomimimo.com/v1"
model = "mimo-v2.6-flash"
api_key_env = "MIMO_API_KEY"
context_window_tokens = 1000000
timeout_sec = 60.0
max_completion_tokens = 65536
max_retries = 2
supports_json_schema = false

[projector]
batch_max_events = 100
batch_context_ratio = 0.10
chars_per_token_est = 1.5

[l1]
stale_days = 14
warn_char_budget = 6000
max_source_logs_per_item = 10

[search]
half_life_days = 30.0

[guard]
deny_patterns = [
  '-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----',
  '(?<![A-Za-z0-9_-])(sk|tp|ttp)-[A-Za-z0-9_-]{{20,}}(?![A-Za-z0-9_-])',
  '(?<![0-9])\\d{{17}}[\\dXx](?![0-9A-Za-z])',
]

[gatekeeper]
default_approval_ttl_hours = 12
auto_allow_clean_inbox_write = false

[distiller]
lookback_days = 7
max_wiki_files_per_run = 8

[workers]
worktrees_root = "~/.praxis/worktrees"
hard_ceiling_usd = 5.0
hard_ceiling_sec = 3600
zero_progress_checks = 3
zero_progress_interval_sec = 45

[workers.soft_pause_sec]
S = 300
M = 900
L = 1800

[workers.env_passthrough]
allow = [
  "PATH",
  "PATHEXT",
  "SYSTEMROOT",
  "SYSTEMDRIVE",
  "COMSPEC",
  "TEMP",
  "TMP",
  "USERPROFILE",
  "APPDATA",
  "LOCALAPPDATA",
  "HOME",
  "LANG",
  "PYTHONUTF8",
  "WSLENV",
]

[workers.backends.mimocode]
adapter = "mimocode"
executable = "wsl.exe"
detached_args = [
  "/home/wangfengye/.mimocode/bin/mimo",
  "run",
  "-m",
  "xiaomi/mimo-v2.6-flash",
  "--format",
  "json",
  "--yolo",
  "{{prompt}}",
]
interactive_args = [
  "/home/wangfengye/.mimocode/bin/mimo",
  "-m",
  "xiaomi/mimo-v2.6-flash",
  "--trust",
  "--prompt",
  "{{prompt}}",
]
env_keys = []
skill_mount_dir = ".agents/skills"
skill_dir_prefix = "praxis-"
capabilities = [
  "multi-file-coding",
  "pytest-verification",
  "native-agents-skills",
  "playwright-and-docs",
]

[workers.backends.mimocode.role_extra_args]
software-engineer = ["--agent", "build"]
code-auditor = ["--agent", "plan"]
red-team = ["--agent", "plan"]
'''
