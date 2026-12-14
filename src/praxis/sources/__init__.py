"""Pluggable Source adapters, state store, and unified SourcePipeline (M6a)."""

from praxis.sources.base import (
    SourceAdapter,
    SourcePullResult,
    SourceStateStore,
    load_sources_config,
)
from praxis.sources.command import CommandSourceAdapter
from praxis.sources.local_git import LocalGitSourceAdapter
from praxis.sources.pipeline import (
    SignalNormalizer,
    SourcePipeline,
    render_default_sources_toml,
)
from praxis.sources.worker_source import WorkerSourceAdapter

__all__ = [
    "CommandSourceAdapter",
    "LocalGitSourceAdapter",
    "SignalNormalizer",
    "SourceAdapter",
    "SourcePipeline",
    "SourcePullResult",
    "SourceStateStore",
    "WorkerSourceAdapter",
    "load_sources_config",
    "render_default_sources_toml",
]
