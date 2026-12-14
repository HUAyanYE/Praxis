"""Pluggable Model Plane: adapters, registry store, local discovery, and live ModelRouter."""

from __future__ import annotations

from praxis.models.adapters import (
    AnthropicAdapter,
    GeminiAdapter,
    ModelAdapter,
    OllamaAdapter,
    OpenAICompatAdapter,
    default_adapters,
)
from praxis.models.registry import (
    ModelRegistryStore,
    discover_local_models,
    dump_models_toml,
    profile_from_legacy_llm_config,
    render_default_models_toml,
)
from praxis.models.router import ModelRouter, RoleBoundLLMClient
from praxis.models.secrets import SecretResolver, parse_dotenv_text

__all__ = [
    "AnthropicAdapter",
    "GeminiAdapter",
    "ModelAdapter",
    "ModelRegistryStore",
    "ModelRouter",
    "OllamaAdapter",
    "OpenAICompatAdapter",
    "RoleBoundLLMClient",
    "SecretResolver",
    "default_adapters",
    "discover_local_models",
    "dump_models_toml",
    "parse_dotenv_text",
    "profile_from_legacy_llm_config",
    "render_default_models_toml",
]
