"""Live hot-swappable ModelRouter with per-role routing and privacy-preserving fallback."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict

from praxis.config import LLMProviderConfig
from praxis.errors import ConfigError, LLMProjectionError
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.models.adapters import ModelAdapter, default_adapters
from praxis.models.registry import ModelRegistryStore
from praxis.models.secrets import SecretResolver
from praxis.schemas.model import (
    ModelProbeResult,
    ModelProfile,
    ModelProviderKind,
    ModelRole,
    ModelsRegistryConfig,
    ModelStatusEntry,
    infer_locality,
)

T = TypeVar("T", bound=BaseModel)


class _PingDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: str


class ModelRouter:
    """Central pluggable Model Plane: resolves role -> profile -> adapter with live hot-switch."""

    def __init__(
        self,
        *,
        registry: ModelsRegistryConfig,
        secret_resolver: SecretResolver | None = None,
        store: ModelRegistryStore | None = None,
        adapters: dict[ModelProviderKind, ModelAdapter] | None = None,
        legacy_default: LLMProviderConfig | None = None,
    ) -> None:
        self.registry = registry
        self.secret_resolver = secret_resolver or SecretResolver()
        self.store = store
        self.legacy_default = legacy_default
        self.adapters: dict[ModelProviderKind, ModelAdapter] = (
            dict(adapters) if adapters is not None else default_adapters()
        )

    def reload(self) -> ModelsRegistryConfig:
        """Reload models.toml from disk if a store is attached (prevents stale overwrites)."""
        if self.store is not None and self.store.exists():
            self.registry = self.store.load(legacy_default=self.legacy_default)
        return self.registry

    def resolve_profile(self, role: ModelRole | None = None) -> tuple[str, ModelProfile]:
        if role is not None and role in self.registry.routes:
            pname = self.registry.routes[role]
            return pname, self.registry.profiles[pname]
        if self.registry.active and self.registry.active in self.registry.profiles:
            pname = self.registry.active
            return pname, self.registry.profiles[pname]
        if self.registry.profiles:
            first = sorted(self.registry.profiles.keys())[0]
            return first, self.registry.profiles[first]
        raise ConfigError(
            "No model profiles configured in ~/.praxis/models.toml. "
            "Run `praxis model discover --register` or `praxis model add ...`."
        )

    def active_summary(self) -> str:
        try:
            name, prof = self.resolve_profile("chat")
        except ConfigError:
            return "(unconfigured)"
        return f"{name} ({prof.provider}/{prof.effective_locality()}: {prof.model})"

    def switch_active(self, profile_name: str, *, persist: bool = True) -> tuple[str, ModelProfile]:
        clean = profile_name.strip()
        if persist and self.store is not None and self.store.exists():
            self.registry = self.store.set_active(clean, legacy_default=self.legacy_default)
            return clean, self.registry.profiles[clean]
        if clean not in self.registry.profiles:
            raise ConfigError(
                f"Unknown model profile {clean!r}. "
                f"Available: {', '.join(sorted(self.registry.profiles.keys())) or '(none)'}"
            )
        self.registry = self.registry.model_copy(update={"active": clean})
        if persist and self.store is not None:
            self.store.save(self.registry)
        return clean, self.registry.profiles[clean]

    def set_route(
        self,
        role: ModelRole,
        profile_name: str | None,
        *,
        persist: bool = True,
    ) -> ModelsRegistryConfig:
        if persist and self.store is not None and self.store.exists():
            self.registry = self.store.set_route(
                role,
                profile_name.strip() if profile_name is not None else None,
                legacy_default=self.legacy_default,
            )
            return self.registry
        routes = dict(self.registry.routes)
        if profile_name is None or profile_name.strip().lower() in (
            "default",
            "active",
            "none",
            "",
        ):
            routes.pop(role, None)
        else:
            clean = profile_name.strip()
            if clean not in self.registry.profiles:
                raise ConfigError(
                    f"Unknown model profile {clean!r}. "
                    f"Available: {', '.join(sorted(self.registry.profiles.keys()))}"
                )
            routes[role] = clean
        self.registry = self.registry.model_copy(update={"routes": routes})
        if persist and self.store is not None:
            self.store.save(self.registry)
        return self.registry

    def list_statuses(self) -> list[ModelStatusEntry]:
        out: list[ModelStatusEntry] = []
        for name, prof in sorted(self.registry.profiles.items()):
            roles: list[ModelRole] = [
                r for r, pname in sorted(self.registry.routes.items()) if pname == name
            ]
            if not prof.api_key_env:
                auth: Literal["ready", "no_key_needed", "missing_key"] = "no_key_needed"
            elif self.secret_resolver.get_optional(prof.api_key_env):
                auth = "ready"
            else:
                auth = "missing_key"
            out.append(
                ModelStatusEntry(
                    name=name,
                    provider=prof.provider,
                    model=prof.model,
                    base_url=prof.base_url,
                    locality=prof.effective_locality(),
                    is_active=(self.registry.active == name),
                    bound_roles=roles,
                    json_mode=prof.json_mode,
                    auth_status=auth,
                    api_key_env=prof.api_key_env,
                )
            )
        return out

    def _candidate_chain(self, primary_name: str) -> list[tuple[str, ModelProfile]]:
        """Build privacy-preserving fallback chain: local profiles NEVER fall back to cloud!"""
        primary = self.registry.profiles[primary_name]
        chain: list[tuple[str, ModelProfile]] = [(primary_name, primary)]
        seen: set[str] = {primary_name}
        primary_is_local = (
            primary.is_local() and infer_locality(primary.provider, primary.base_url) == "local"
        )
        for fb_name in self.registry.fallback_order:
            if fb_name in seen or fb_name not in self.registry.profiles:
                continue
            fb_prof = self.registry.profiles[fb_name]
            fb_is_local = (
                fb_prof.is_local() and infer_locality(fb_prof.provider, fb_prof.base_url) == "local"
            )
            # Non-overridable privacy firewall: local workload NEVER escalates to a cloud API!
            if primary_is_local and not fb_is_local:
                continue
            seen.add(fb_name)
            chain.append((fb_name, fb_prof))
        return chain

    def _get_adapter(self, profile: ModelProfile) -> ModelAdapter:
        adapter = self.adapters.get(profile.provider)
        if adapter is None:
            raise ConfigError(f"Unsupported model provider adapter: {profile.provider!r}")
        return adapter

    async def complete_json(
        self,
        *,
        role: ModelRole | None = None,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        primary_name, _ = self.resolve_profile(role)
        chain = self._candidate_chain(primary_name)
        last_err: Exception | None = None
        for idx, (_pname, prof) in enumerate(chain):
            adapter = self._get_adapter(prof)
            try:
                api_key = self.secret_resolver.resolve_required(prof.api_key_env)
                return await adapter.complete_json(
                    prof,
                    api_key,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=response_model,
                    temperature=temperature,
                )
            except (LLMProjectionError, ConfigError) as exc:
                last_err = exc
                if idx + 1 < len(chain):
                    continue
                raise
        raise last_err or LLMProjectionError("No model available.")

    async def chat_turn(
        self,
        *,
        role: ModelRole | None = None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        primary_name, _ = self.resolve_profile(role)
        chain = self._candidate_chain(primary_name)
        last_err: Exception | None = None
        for idx, (_pname, prof) in enumerate(chain):
            adapter = self._get_adapter(prof)
            emitted_any = False

            def _wrap_text(delta: str) -> None:
                nonlocal emitted_any
                emitted_any = True
                if on_text_delta is not None:
                    on_text_delta(delta)

            try:
                api_key = self.secret_resolver.resolve_required(prof.api_key_env)
                return await adapter.chat_turn(
                    prof,
                    api_key,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    on_text_delta=_wrap_text if on_text_delta is not None else None,
                    on_reasoning_delta=on_reasoning_delta,
                )
            except (LLMProjectionError, ConfigError) as exc:
                last_err = exc
                # Never fallback mid-stream after partial text already reached the user
                if not emitted_any and idx + 1 < len(chain):
                    continue
                raise
        raise last_err or LLMProjectionError("No model available.")

    async def probe_profile(self, profile_name: str | None = None) -> ModelProbeResult:
        """Live ping verifying connectivity, auth, latency, and structured JSON output."""
        if profile_name is not None:
            if profile_name not in self.registry.profiles:
                raise ConfigError(f"Unknown model profile {profile_name!r}.")
            pname, prof = profile_name, self.registry.profiles[profile_name]
        else:
            pname, prof = self.resolve_profile("chat")

        t0 = time.perf_counter()
        try:
            api_key = self.secret_resolver.resolve_required(prof.api_key_env)
            adapter = self._get_adapter(prof)
            res = await adapter.complete_json(
                prof,
                api_key,
                system_prompt='Reply ONLY with JSON {"status": "ok"}.',
                user_prompt="ping",
                response_model=_PingDraft,
                temperature=0.0,
            )
            ms = int((time.perf_counter() - t0) * 1000)
            return ModelProbeResult(
                profile_name=pname,
                provider=prof.provider,
                model=prof.model,
                locality=prof.effective_locality(),
                ok=True,
                latency_ms=ms,
                json_ok=True,
                reply_preview=res.parsed.status[:120],
            )
        except Exception as exc:
            ms = int((time.perf_counter() - t0) * 1000)
            return ModelProbeResult(
                profile_name=pname,
                provider=prof.provider,
                model=prof.model,
                locality=prof.effective_locality(),
                ok=False,
                latency_ms=ms,
                json_ok=False,
                error=str(exc)[:300],
            )

    def for_role(self, role: ModelRole) -> RoleBoundLLMClient:
        """Return a dynamic LLMClientProtocol view bound to `role` (supports live hot-switch)."""
        return RoleBoundLLMClient(router=self, role=role)


class RoleBoundLLMClient:
    """Thin LLMClientProtocol facade resolving live ModelRouter profile on every call."""

    def __init__(self, *, router: ModelRouter, role: ModelRole) -> None:
        self.router = router
        self.role: ModelRole = role

    def active_profile(self) -> tuple[str, ModelProfile]:
        return self.router.resolve_profile(self.role)

    def estimate_cost_usd(self, usage: LLMUsage) -> float:
        _, prof = self.active_profile()
        return prof.estimate_cost_usd(usage.prompt_tokens, usage.completion_tokens)

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        return await self.router.complete_json(
            role=self.role,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=response_model,
            temperature=temperature,
        )

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        return await self.router.chat_turn(
            role=self.role,
            messages=messages,
            tools=tools,
            temperature=temperature,
            on_text_delta=on_text_delta,
            on_reasoning_delta=on_reasoning_delta,
        )
