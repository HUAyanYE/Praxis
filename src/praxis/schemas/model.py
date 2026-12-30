"""Pluggable Model Plane schemas: provider-agnostic ModelProfile, Registry, and Probes."""

from __future__ import annotations

import ipaddress
import re
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ModelProviderKind = Literal["openai_compat", "ollama", "anthropic", "gemini"]
ModelLocality = Literal["local", "cloud"]
JsonMode = Literal["json_schema", "json_object", "prompt_only"]
MaxTokensParam = Literal["max_completion_tokens", "max_tokens"]
ModelRole = Literal[
    "chat",
    "projector",
    "recommender",
    "distiller",
    "curator",
    "normalizer",
    "worker",
]

ALL_MODEL_ROLES: tuple[ModelRole, ...] = (
    "chat",
    "projector",
    "recommender",
    "distiller",
    "curator",
    "normalizer",
    "worker",
)

DEFAULT_BASE_URLS: dict[ModelProviderKind, str] = {
    "openai_compat": "https://api.openai.com/v1",
    "ollama": "http://127.0.0.1:11434",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}

_PROFILE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_LOCAL_HOSTS = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})
_RESERVED_EXTRA_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "host",
        "content-length",
        "transfer-encoding",
        "proxy-authorization",
        "cookie",
    }
)
_RESERVED_EXTRA_BODY = frozenset(
    {
        "model",
        "messages",
        "stream",
        "stream_options",
        "tools",
        "tool_choice",
        "response_format",
    }
)


def _is_safe_local_host(host: str) -> bool:
    clean = host.strip().lower().rstrip(".")
    if not clean:
        return False
    if clean in _LOCAL_HOSTS:
        return True
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_loopback:
        return True
    if (
        addr.is_link_local
        or addr.is_unspecified
        or addr.is_multicast
        or addr.is_reserved
    ):
        return False
    return bool(addr.is_private)


def validate_endpoint_url(url: str) -> tuple[str, str]:
    """Validate an HTTP(S) model base_url; returns (normalized_url, scheme)."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"base_url must use http:// or https://, got {cleaned!r}")
    if not parsed.hostname:
        raise ValueError(f"base_url must include a non-empty hostname, got {cleaned!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain embedded username/password credentials.")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain query parameters or fragments.")
    return cleaned.rstrip("/"), scheme


def infer_locality(provider: ModelProviderKind, base_url: str) -> ModelLocality:
    """Infer whether a model endpoint is strictly local (loopback/RFC1918 private) or cloud."""
    _ = provider
    parsed = urlparse(base_url.strip())
    host = parsed.hostname or ""
    if _is_safe_local_host(host):
        return "local"
    return "cloud"


def validate_local_discovery_url(url: str) -> str:
    """Validate that a local discovery URL targets loopback/private HTTP(S) only (anti-SSRF)."""
    normalized, _ = validate_endpoint_url(url)
    if infer_locality("ollama", normalized) != "local":
        raise ValueError(
            f"Local discovery URL must target a loopback or private host, got {normalized!r}."
        )
    return normalized


class ModelProfile(BaseModel):
    """Provider-agnostic model endpoint descriptor (cloud API or local inference server)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ModelProviderKind = "openai_compat"
    model: str = Field(min_length=1, max_length=160)
    base_url: str = Field(default="", max_length=500)
    locality: ModelLocality | None = None
    api_key_env: str | None = Field(default=None, max_length=128)
    context_window_tokens: int = Field(default=128_000, ge=4096)
    max_output_tokens: int = Field(default=8_192, ge=256)
    max_tokens_param: MaxTokensParam = "max_tokens"
    json_mode: JsonMode = "prompt_only"
    supports_tools: bool = True
    supports_vision: bool = False
    supports_streaming: bool = True
    timeout_sec: float = Field(default=90.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)
    extra_headers: dict[str, str] = Field(default_factory=dict[str, str])
    extra_body: dict[str, Any] = Field(default_factory=dict)
    input_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m_usd: float = Field(default=0.0, ge=0.0)

    @field_validator("api_key_env")
    @classmethod
    def _val_api_key_env(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if not _ENV_NAME_RE.match(cleaned):
            raise ValueError(f"Invalid environment variable name: {value!r}")
        return cleaned

    @field_validator("extra_headers")
    @classmethod
    def _val_extra_headers(cls, value: dict[str, str]) -> dict[str, str]:
        cleaned: dict[str, str] = {}
        for k, v in value.items():
            key = k.strip()
            if not key:
                raise ValueError("extra_headers keys must not be empty.")
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in key) or any(
                ord(ch) < 32 or ord(ch) == 127 for ch in v
            ):
                raise ValueError(f"extra_headers {key!r} contains disallowed control characters.")
            if key.lower() in _RESERVED_EXTRA_HEADERS:
                raise ValueError(
                    f"Header {key!r} is reserved and cannot be set in extra_headers "
                    "(use api_key_env for authentication)."
                )
            cleaned[key] = v
        return cleaned

    @field_validator("extra_body")
    @classmethod
    def _val_extra_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key = k.strip()
            if not key:
                raise ValueError("extra_body keys must not be empty.")
            if key in _RESERVED_EXTRA_BODY:
                raise ValueError(
                    f"Key {key!r} is reserved and cannot be overridden via extra_body."
                )
            cleaned[key] = v
        return cleaned

    @model_validator(mode="after")
    def _finalize_defaults(self) -> ModelProfile:
        raw_url = self.base_url.strip() or DEFAULT_BASE_URLS[self.provider]
        normalized_url, scheme = validate_endpoint_url(raw_url)
        inferred = infer_locality(self.provider, normalized_url)
        if self.locality == "local" and inferred != "local":
            raise ValueError(
                f"Cannot mark public endpoint {normalized_url!r} as locality='local' "
                "(privacy firewall invariant)."
            )
        resolved_locality: ModelLocality = self.locality or inferred
        if resolved_locality == "cloud" and scheme != "https":
            raise ValueError(
                f"Cloud model profile requires https:// base_url to protect API keys in transit, "
                f"got {normalized_url!r}."
            )
        if self.max_output_tokens >= self.context_window_tokens:
            raise ValueError(
                f"max_output_tokens ({self.max_output_tokens}) must be smaller than "
                f"context_window_tokens ({self.context_window_tokens})."
            )
        object.__setattr__(self, "base_url", normalized_url)
        object.__setattr__(self, "locality", resolved_locality)
        return self

    def effective_locality(self) -> ModelLocality:
        return self.locality or infer_locality(self.provider, self.base_url)

    def is_local(self) -> bool:
        return (
            self.effective_locality() == "local"
            and infer_locality(self.provider, self.base_url) == "local"
        )

    def estimate_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1_000_000.0) * self.input_cost_per_1m_usd
            + (completion_tokens / 1_000_000.0) * self.output_cost_per_1m_usd
        )


class ModelsRegistryConfig(BaseModel):
    """Multi-profile model registry persisted in ~/.praxis/models.toml."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active: str = Field(default="", max_length=64)
    routes: dict[ModelRole, str] = Field(default_factory=dict[ModelRole, str])
    fallback_order: list[str] = Field(default_factory=list[str])
    profiles: dict[str, ModelProfile] = Field(default_factory=dict[str, ModelProfile])

    @field_validator("profiles")
    @classmethod
    def _val_profile_names(cls, value: dict[str, ModelProfile]) -> dict[str, ModelProfile]:
        for name in value:
            if not _PROFILE_NAME_RE.match(name):
                raise ValueError(f"Invalid model profile name: {name!r}")
        return value

    @model_validator(mode="after")
    def _val_references(self) -> ModelsRegistryConfig:
        if self.active and self.active not in self.profiles:
            raise ValueError(
                f"active model profile {self.active!r} is not defined in [profiles]."
            )
        for role, pname in self.routes.items():
            if pname not in self.profiles:
                raise ValueError(
                    f"Route {role!r} references undefined model profile {pname!r}."
                )
        for fb in self.fallback_order:
            if fb not in self.profiles:
                raise ValueError(
                    f"fallback_order references undefined model profile {fb!r}."
                )
        return self


class ModelStatusEntry(BaseModel):
    """Display summary for `praxis model list` / `/model`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    provider: ModelProviderKind
    model: str
    base_url: str
    locality: ModelLocality
    is_active: bool
    bound_roles: list[ModelRole] = Field(default_factory=list[ModelRole])
    json_mode: JsonMode
    auth_status: Literal["ready", "no_key_needed", "missing_key"]
    api_key_env: str | None = None


class ModelProbeResult(BaseModel):
    """Live health-check outcome for `praxis model test`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_name: str
    provider: ModelProviderKind
    model: str
    locality: ModelLocality
    ok: bool
    latency_ms: int = 0
    json_ok: bool = False
    reply_preview: str = ""
    error: str | None = None


class DiscoveredLocalModel(BaseModel):
    """Auto-discovered local inference model (Ollama / LM Studio)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: Literal["ollama", "openai_compat"]
    engine_name: str
    base_url: str
    model: str
    suggested_profile: str
