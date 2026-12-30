"""Atomic ~/.praxis/models.toml registry store, legacy migration bridge, and local discovery."""

from __future__ import annotations

import asyncio
import json
import re
import tomllib
from pathlib import Path
from typing import Any, cast

import httpx

from praxis.config import LLMProviderConfig
from praxis.errors import ConfigError
from praxis.schemas.model import (
    DiscoveredLocalModel,
    ModelProfile,
    ModelRole,
    ModelsRegistryConfig,
    validate_local_discovery_url,
)
from praxis.storage.atomic import atomic_write_text, file_lock

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return _toml_str(val)
    if isinstance(val, list):
        return "[" + ", ".join(_toml_value(x) for x in cast(list[Any], val)) + "]"
    if isinstance(val, dict):
        pairs = ", ".join(
            f"{_toml_str(str(k))} = {_toml_value(v)}"
            for k, v in sorted(cast(dict[str, Any], val).items())
        )
        return f"{{ {pairs} }}"
    return _toml_str(str(val))


def dump_models_toml(registry: ModelsRegistryConfig) -> str:
    """Serialize ModelsRegistryConfig deterministically as clean readable TOML."""
    lines: list[str] = [
        "# Praxis Pluggable Model Plane (~/.praxis/models.toml)",
        "# Managed via `praxis model list/add/use/remove/test/discover` or `/model`.",
        "",
        f"active = {_toml_str(registry.active)}",
    ]
    if registry.fallback_order:
        arr = ", ".join(_toml_str(x) for x in registry.fallback_order)
        lines.append(f"fallback_order = [{arr}]")
    lines.append("")

    if registry.routes:
        lines.append("[routes]")
        for role, pname in sorted(registry.routes.items()):
            lines.append(f"{role} = {_toml_str(pname)}")
        lines.append("")

    for name, prof in sorted(registry.profiles.items()):
        lines.append(f"[profiles.{_toml_str(name)}]" if "." in name else f"[profiles.{name}]")
        lines.append(f"provider = {_toml_str(prof.provider)}")
        lines.append(f"model = {_toml_str(prof.model)}")
        lines.append(f"base_url = {_toml_str(prof.base_url)}")
        lines.append(f"locality = {_toml_str(prof.effective_locality())}")
        if prof.api_key_env:
            lines.append(f"api_key_env = {_toml_str(prof.api_key_env)}")
        lines.append(f"context_window_tokens = {prof.context_window_tokens}")
        lines.append(f"max_output_tokens = {prof.max_output_tokens}")
        lines.append(f"max_tokens_param = {_toml_str(prof.max_tokens_param)}")
        lines.append(f"json_mode = {_toml_str(prof.json_mode)}")
        lines.append(f"supports_tools = {'true' if prof.supports_tools else 'false'}")
        lines.append(f"supports_vision = {'true' if prof.supports_vision else 'false'}")
        lines.append(f"supports_streaming = {'true' if prof.supports_streaming else 'false'}")
        lines.append(f"timeout_sec = {prof.timeout_sec}")
        lines.append(f"max_retries = {prof.max_retries}")
        if prof.input_cost_per_1m_usd > 0 or prof.output_cost_per_1m_usd > 0:
            lines.append(f"input_cost_per_1m_usd = {prof.input_cost_per_1m_usd}")
            lines.append(f"output_cost_per_1m_usd = {prof.output_cost_per_1m_usd}")
        if prof.extra_headers:
            hdr_pairs = ", ".join(
                f"{_toml_str(k)} = {_toml_str(v)}" for k, v in sorted(prof.extra_headers.items())
            )
            lines.append(f"extra_headers = {{ {hdr_pairs} }}")
        if prof.extra_body:
            lines.append(f"extra_body = {_toml_value(prof.extra_body)}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_default_models_toml() -> str:
    """Render clean provider-agnostic ~/.praxis/models.toml starter template."""
    return """# Praxis Pluggable Model Plane (~/.praxis/models.toml)
# Freely swap cloud APIs or local inference servers (Ollama / LM Studio / vLLM / llama.cpp).
# Put API keys in `praxis secret set <KEY>` (DPAPI on Windows), shell env, or ~/.praxis/.env
# (not injected into worker env vars; for OS-level disk isolation use a containerized worker).
# Quick commands:
#   praxis model discover --register   # Auto-detect running local Ollama / LM Studio models
#   praxis model add my_api --provider openai_compat --base-url ... --model ... --api-key-env ...
#   praxis model use <profile>         # Switch active model (or `/model <profile>` inside REPL)
#   praxis model test                  # Verify live connectivity + JSON mode

active = "local_ollama"
# fallback_order = ["local_ollama"]    # Optional: cloud -> local fallback (local NEVER -> cloud)

# Optional per-role routing (omit to use `active` everywhere):
# [routes]
# chat = "claude"
# projector = "local_ollama"
# recommender = "local_ollama"
# distiller = "claude"

[profiles.local_ollama]
provider = "ollama"
model = "qwen2.5:14b"
base_url = "http://127.0.0.1:11434"
locality = "local"
context_window_tokens = 32768
max_output_tokens = 4096
json_mode = "prompt_only"
supports_tools = true
supports_streaming = true

# [profiles.lmstudio]
# provider = "openai_compat"
# model = "local-model"
# base_url = "http://127.0.0.1:1234/v1"
# locality = "local"
# max_tokens_param = "max_tokens"
# json_mode = "prompt_only"

# [profiles.deepseek]
# provider = "openai_compat"
# model = "deepseek-chat"
# base_url = "https://api.deepseek.com/v1"
# api_key_env = "DEEPSEEK_API_KEY"
# max_tokens_param = "max_tokens"
# json_mode = "json_object"

# [profiles.openai]
# provider = "openai_compat"
# model = "gpt-4.1-mini"
# base_url = "https://api.openai.com/v1"
# api_key_env = "OPENAI_API_KEY"
# max_tokens_param = "max_completion_tokens"
# json_mode = "json_object"

# [profiles.claude]
# provider = "anthropic"
# model = "claude-sonnet-4-6"
# base_url = "https://api.anthropic.com"
# api_key_env = "ANTHROPIC_API_KEY"
# json_mode = "prompt_only"

# [profiles.gemini]
# provider = "gemini"
# model = "gemini-2.5-flash"
# base_url = "https://generativelanguage.googleapis.com/v1beta"
# api_key_env = "GEMINI_API_KEY"
# json_mode = "json_object"
"""


def profile_from_legacy_llm_config(legacy: LLMProviderConfig) -> ModelProfile:
    """Convert legacy config.toml [llm.default] into a clean ModelProfile."""
    return ModelProfile(
        provider="openai_compat",
        model=legacy.model,
        base_url=legacy.base_url,
        api_key_env=legacy.api_key_env or None,
        context_window_tokens=legacy.context_window_tokens,
        max_output_tokens=legacy.max_completion_tokens,
        max_tokens_param="max_completion_tokens",
        json_mode="json_schema" if legacy.supports_json_schema else "json_object",
        timeout_sec=legacy.timeout_sec,
        max_retries=legacy.max_retries,
        extra_body=dict(legacy.extra_body),
        input_cost_per_1m_usd=legacy.input_cost_per_1m_usd,
        output_cost_per_1m_usd=legacy.output_cost_per_1m_usd,
    )


class ModelRegistryStore:
    """Atomic store for ~/.praxis/models.toml."""

    def __init__(self, models_path: Path) -> None:
        self.models_path = models_path

    def exists(self) -> bool:
        return self.models_path.is_file()

    def load(
        self,
        *,
        legacy_default: LLMProviderConfig | None = None,
    ) -> ModelsRegistryConfig:
        if not self.models_path.exists():
            if legacy_default is not None:
                return ModelsRegistryConfig(
                    active="default",
                    profiles={"default": profile_from_legacy_llm_config(legacy_default)},
                )
            return ModelsRegistryConfig()
        try:
            raw = self.models_path.read_text(encoding="utf-8-sig")
            data = tomllib.loads(raw)
            return ModelsRegistryConfig.model_validate(data)
        except Exception as exc:
            raise ConfigError(f"Failed to load models registry {self.models_path}: {exc}") from exc

    def save(self, registry: ModelsRegistryConfig) -> None:
        with file_lock(self.models_path):
            atomic_write_text(self.models_path, dump_models_toml(registry))

    def upsert_profile(
        self,
        name: str,
        profile: ModelProfile,
        *,
        set_active: bool = False,
        legacy_default: LLMProviderConfig | None = None,
    ) -> ModelsRegistryConfig:
        with file_lock(self.models_path):
            reg = self.load(legacy_default=legacy_default)
            new_profiles = dict(reg.profiles)
            new_profiles[name] = profile
            new_active = name if (set_active or not reg.active) else reg.active
            updated = reg.model_copy(update={"active": new_active, "profiles": new_profiles})
            ModelsRegistryConfig.model_validate(updated.model_dump())
            atomic_write_text(self.models_path, dump_models_toml(updated))
            return updated

    def set_active(
        self,
        name: str,
        *,
        legacy_default: LLMProviderConfig | None = None,
    ) -> ModelsRegistryConfig:
        with file_lock(self.models_path):
            reg = self.load(legacy_default=legacy_default)
            if name not in reg.profiles:
                raise ConfigError(
                    f"Model profile {name!r} not found. Available: {sorted(reg.profiles.keys())}"
                )
            updated = reg.model_copy(update={"active": name})
            atomic_write_text(self.models_path, dump_models_toml(updated))
            return updated

    def set_route(
        self,
        role: ModelRole,
        profile_name: str | None,
        *,
        legacy_default: LLMProviderConfig | None = None,
    ) -> ModelsRegistryConfig:
        with file_lock(self.models_path):
            reg = self.load(legacy_default=legacy_default)
            routes = dict(reg.routes)
            if profile_name is None or profile_name.lower() in ("default", "active", "none", ""):
                routes.pop(role, None)
            else:
                if profile_name not in reg.profiles:
                    raise ConfigError(
                        f"Model profile {profile_name!r} not found. "
                        f"Available: {sorted(reg.profiles.keys())}"
                    )
                routes[role] = profile_name
            updated = reg.model_copy(update={"routes": routes})
            atomic_write_text(self.models_path, dump_models_toml(updated))
            return updated

    def remove_profile(
        self,
        name: str,
        *,
        legacy_default: LLMProviderConfig | None = None,
    ) -> ModelsRegistryConfig:
        with file_lock(self.models_path):
            reg = self.load(legacy_default=legacy_default)
            if name not in reg.profiles:
                raise ConfigError(f"Model profile {name!r} does not exist.")
            if reg.active == name:
                raise ConfigError(
                    f"Cannot remove active model profile {name!r}; switch active model first."
                )
            new_profiles = {k: v for k, v in reg.profiles.items() if k != name}
            new_routes = {r: p for r, p in reg.routes.items() if p != name}
            new_fb = [p for p in reg.fallback_order if p != name]
            updated = reg.model_copy(
                update={
                    "profiles": new_profiles,
                    "routes": new_routes,
                    "fallback_order": new_fb,
                }
            )
            atomic_write_text(self.models_path, dump_models_toml(updated))
            return updated


def _suggest_profile_name(prefix: str, model_id: str) -> str:
    slug = _SLUG_RE.sub("_", model_id.strip().replace(":", "_").replace("/", "_")).strip("._-")
    return f"{prefix}_{slug or 'model'}"[:64]


async def discover_local_models(
    *,
    ollama_url: str = "http://127.0.0.1:11434",
    lmstudio_url: str = "http://127.0.0.1:1234/v1",
    timeout_sec: float = 1.5,
) -> list[DiscoveredLocalModel]:
    """Probe local Ollama & LM Studio servers concurrently (strictly loopback/private URLs)."""
    safe_ollama = validate_local_discovery_url(ollama_url)
    safe_lmstudio = validate_local_discovery_url(lmstudio_url)

    async def _probe_ollama() -> list[DiscoveredLocalModel]:
        found: list[DiscoveredLocalModel] = []
        try:
            async with httpx.AsyncClient(
                timeout=timeout_sec,
                trust_env=False,
                follow_redirects=False,
            ) as client:
                resp = await client.get(f"{safe_ollama}/api/tags")
                if resp.status_code != 200:
                    return []
                data: dict[str, Any] = resp.json()
            for item in cast(list[dict[str, Any]], data.get("models") or []):
                mname = str(item.get("name") or "").strip()
                if mname and len(mname) <= 160:
                    found.append(
                        DiscoveredLocalModel(
                            provider="ollama",
                            engine_name="ollama",
                            base_url=safe_ollama,
                            model=mname,
                            suggested_profile=_suggest_profile_name("ollama", mname),
                        )
                    )
        except (httpx.HTTPError, ValueError, OSError):
            return []
        return found

    async def _probe_lmstudio() -> list[DiscoveredLocalModel]:
        found: list[DiscoveredLocalModel] = []
        try:
            async with httpx.AsyncClient(
                timeout=timeout_sec,
                trust_env=False,
                follow_redirects=False,
            ) as client:
                resp = await client.get(f"{safe_lmstudio}/models")
                if resp.status_code != 200:
                    return []
                data: dict[str, Any] = resp.json()
            for item in cast(list[dict[str, Any]], data.get("data") or []):
                mid = str(item.get("id") or "").strip()
                if mid and len(mid) <= 160:
                    found.append(
                        DiscoveredLocalModel(
                            provider="openai_compat",
                            engine_name="lmstudio",
                            base_url=safe_lmstudio,
                            model=mid,
                            suggested_profile=_suggest_profile_name("lmstudio", mid),
                        )
                    )
        except (httpx.HTTPError, ValueError, OSError):
            return []
        return found

    ol, lms = await asyncio.gather(_probe_ollama(), _probe_lmstudio())
    combined = [*ol, *lms]
    # Deduplicate colliding suggested_profile slugs deterministically
    used_slugs: set[str] = set()
    deduped: list[DiscoveredLocalModel] = []
    for entry in combined:
        base_slug = entry.suggested_profile
        slug = base_slug
        n = 2
        while slug in used_slugs:
            suffix = f"_{n}"
            slug = f"{base_slug[: 64 - len(suffix)]}{suffix}"
            n += 1
        used_slugs.add(slug)
        deduped.append(
            entry if slug == base_slug else entry.model_copy(update={"suggested_profile": slug})
        )
    return deduped
