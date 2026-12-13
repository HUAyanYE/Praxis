"""Read-only domain policy table (~/.praxis/spaces.toml) with conservative default fallback."""

from __future__ import annotations

import tomllib
from pathlib import Path

from praxis.errors import ConfigError
from praxis.schemas.backend_manifest import SpaceConfig, SpacesRegistryConfig


def load_spaces_config(spaces_path: Path) -> SpacesRegistryConfig:
    """Load ~/.praxis/spaces.toml or return conservative built-in [default] if absent."""
    if not spaces_path.is_file():
        return SpacesRegistryConfig()
    try:
        raw = spaces_path.read_text(encoding="utf-8-sig")
        data = tomllib.loads(raw)
        return SpacesRegistryConfig.model_validate(data)
    except Exception as exc:
        raise ConfigError(f"Failed to load spaces registry from {spaces_path}: {exc}") from exc


def resolve_space(
    spaces_cfg: SpacesRegistryConfig,
    *,
    explicit_space: str | None = None,
    repo: Path | None = None,
    nominated_space: str | None = None,
) -> tuple[str | None, SpaceConfig]:
    """Deterministically resolve domain Space without any global mutable session mode.

    Priority:
    1. Explicit `--space` (must exist and not archived)
    2. Explicit `--repo` path match (exact or subdirectory of a registered space.repo; deepest wins)
    3. Dispatcher-nominated space (only if registered and not archived)
    4. Conservative `[default]` fallback (`target_space=None`)
    """
    if explicit_space is not None and explicit_space.strip():
        key = explicit_space.strip()
        sp = spaces_cfg.spaces.get(key)
        if sp is None:
            known = sorted(k for k, v in spaces_cfg.spaces.items() if not v.archived)
            raise ConfigError(
                f"Unknown space {key!r} in spaces.toml. Active spaces: {known}"
            )
        if sp.archived:
            raise ConfigError(f"Space {key!r} is archived and cannot be targeted.")
        return key, sp

    if repo is not None:
        resolved_repo = repo.expanduser().resolve()
        best_match: tuple[int, str, SpaceConfig] | None = None
        for name, sp in spaces_cfg.spaces.items():
            if sp.archived or sp.repo is None:
                continue
            sp_repo = sp.repo.expanduser().resolve()
            if resolved_repo == sp_repo or resolved_repo.is_relative_to(sp_repo):
                depth = len(sp_repo.parts)
                if best_match is None or depth > best_match[0]:
                    best_match = (depth, name, sp)
        if best_match is not None:
            return best_match[1], best_match[2]

    if nominated_space is not None and nominated_space.strip():
        key = nominated_space.strip()
        sp = spaces_cfg.spaces.get(key)
        if sp is not None and not sp.archived:
            return key, sp

    return None, spaces_cfg.default


def render_spaces_summary(spaces_cfg: SpacesRegistryConfig) -> str:
    """Render concise active spaces overview for main console prompt injection."""
    active = [(k, v) for k, v in sorted(spaces_cfg.spaces.items()) if not v.archived]
    if not active:
        return ""
    lines: list[str] = []
    for name, sp in active:
        repo_str = str(sp.repo) if sp.repo is not None else "(no repo)"
        tiers = ",".join(sp.worker_policy.allow_tiers) or "none"
        lines.append(
            f"- `{name}`: {sp.description or '(no description)'} "
            f"[repo={repo_str}, tiers={tiers}, backend={sp.default_backend or 'default'}]"
        )
    return "\n".join(lines)
