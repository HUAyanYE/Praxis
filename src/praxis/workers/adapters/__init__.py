"""External worker backend adapter factory and exports."""

from __future__ import annotations

import subprocess

from praxis.config import ExternalBackendConfig
from praxis.workers.adapters.base import (
    ExternalBackendAdapter,
    SubprocessRunner,
    check_advisory_fail_closed,
    classify_skill_tier,
    matches_skill_patterns,
    resolve_policy_skills,
)
from praxis.workers.adapters.generic import GenericCliAdapter
from praxis.workers.adapters.mimocode import MIMOCODE_POLICY_FILENAME, MiMoCodeAdapter


def create_backend_adapter(
    backend_name: str,
    backend_cfg: ExternalBackendConfig,
    *,
    runner: SubprocessRunner = subprocess.run,
) -> ExternalBackendAdapter:
    """Instantiate the configured adapter without hardcoding backend names in Praxis core."""
    if backend_cfg.adapter == "mimocode":
        return MiMoCodeAdapter(backend_name, backend_cfg, runner=runner)
    return GenericCliAdapter(backend_name, backend_cfg, runner=runner)


__all__ = [
    "ExternalBackendAdapter",
    "GenericCliAdapter",
    "MIMOCODE_POLICY_FILENAME",
    "MiMoCodeAdapter",
    "SubprocessRunner",
    "check_advisory_fail_closed",
    "classify_skill_tier",
    "create_backend_adapter",
    "matches_skill_patterns",
    "resolve_policy_skills",
]
