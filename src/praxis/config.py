"""Configuration loading and path resolution for Praxis."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator

from praxis.errors import ConfigError

DEFAULT_DENY_PATTERNS: list[str] = [
    r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----",
    r"\b(sk|tp|ttp)-[A-Za-z0-9]{20,}\b",
    r"\b\d{17}[\dXx]\b",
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
    editor: str | None = None


class DistillerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    lookback_days: int = Field(default=7, ge=1, le=365)
    max_wiki_files_per_run: int = Field(default=8, ge=1, le=32)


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

    def batch_max_chars(self) -> int:
        return int(
            self.llm.default.context_window_tokens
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


def load_config(home: Path | None = None) -> PraxisConfig:
    resolved_home = resolve_praxis_home(home)
    cfg_file = config_path_for(resolved_home)
    if not cfg_file.exists():
        raise ConfigError(
            f"Config file not found at {cfg_file}. Run `praxis init` first."
        )
    try:
        raw_bytes = cfg_file.read_bytes()
        data = tomllib.loads(raw_bytes.decode("utf-8"))
        return PraxisConfig.model_validate(data)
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
  '\\b(sk|tp|ttp)-[A-Za-z0-9]{{20,}}\\b',
  '\\b\\d{{17}}[\\dXx]\\b',
]

[gatekeeper]
default_approval_ttl_hours = 12
auto_allow_clean_inbox_write = false

[distiller]
lookback_days = 7
max_wiki_files_per_run = 8
'''
