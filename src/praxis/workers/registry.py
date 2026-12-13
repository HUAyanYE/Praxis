"""Backend-agnostic external worker capability registry, periodic verification, and cards."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

from praxis.config import ExternalBackendConfig
from praxis.errors import WorkerConfigError, WorkerError
from praxis.schemas.backend_manifest import (
    BackendCapabilityManifest,
    ManifestVerificationResult,
)
from praxis.storage.atomic import atomic_write_text, file_lock
from praxis.workers.adapters import (
    ExternalBackendAdapter,
    SubprocessRunner,
    create_backend_adapter,
)


class BackendRegistry:
    """Persists and periodically verifies `~/.praxis/backends/<name>.manifest.json`."""

    def __init__(
        self,
        *,
        backends_dir: Path,
        backends_config: Mapping[str, ExternalBackendConfig],
        runner: SubprocessRunner = subprocess.run,
    ) -> None:
        self.backends_dir = backends_dir.expanduser().resolve()
        self.backends_config = dict(backends_config)
        self._runner = runner

    def manifest_path(self, backend_name: str) -> Path:
        return self.backends_dir / f"{backend_name}.manifest.json"

    def get_backend_config(self, backend_name: str) -> ExternalBackendConfig:
        cfg = self.backends_config.get(backend_name)
        if cfg is None:
            known = sorted(self.backends_config.keys())
            raise WorkerConfigError(
                f"Unknown external worker backend {backend_name!r}. Configured: {known}"
            )
        return cfg

    def get_adapter(self, backend_name: str) -> ExternalBackendAdapter:
        cfg = self.get_backend_config(backend_name)
        return create_backend_adapter(backend_name, cfg, runner=self._runner)

    def load_manifest(self, backend_name: str) -> BackendCapabilityManifest | None:
        """Fast, zero-subprocess disk read for hot-path startup and dispatch."""
        path = self.manifest_path(backend_name)
        if not path.is_file():
            return None
        try:
            raw = path.read_text(encoding="utf-8-sig").strip()
            if not raw:
                return None
            return BackendCapabilityManifest.model_validate_json(raw)
        except Exception:
            return None

    def _save_manifest(self, manifest: BackendCapabilityManifest) -> None:
        path = self.manifest_path(manifest.backend)
        with file_lock(path):
            rendered = json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2)
            atomic_write_text(path, rendered + "\n")

    def list_manifests(self) -> list[BackendCapabilityManifest]:
        manifests: list[BackendCapabilityManifest] = []
        for name in sorted(self.backends_config.keys()):
            m = self.load_manifest(name)
            if m is not None:
                manifests.append(m)
        return manifests

    def register(self, backend_name: str, *, now: datetime) -> BackendCapabilityManifest:
        """Run initial admission probe and atomically save the backend capability manifest."""
        adapter = self.get_adapter(backend_name)
        existing = self.load_manifest(backend_name)
        manifest = adapter.probe_capabilities(now=now)
        if existing is not None:
            manifest = manifest.model_copy(update={"registered_at": existing.registered_at})
        self._save_manifest(manifest)
        return manifest

    def verify(
        self,
        backend_name: str,
        *,
        now: datetime,
        force: bool = False,
    ) -> ManifestVerificationResult:
        """Version-gated periodic re-verification; never overwrites manifest on probe failure."""
        cfg = self.get_backend_config(backend_name)
        adapter = create_backend_adapter(backend_name, cfg, runner=self._runner)
        existing = self.load_manifest(backend_name)
        prev_version = existing.cli_version if existing is not None else ""

        try:
            current_version = adapter.probe_version()
        except WorkerError as exc:
            return ManifestVerificationResult(
                backend=backend_name,
                previous_version=prev_version,
                current_version=prev_version,
                version_changed=False,
                reprobed=False,
                probe_error=str(exc),
            )

        version_changed = existing is None or (current_version != prev_version)
        interval_expired = (
            existing is None
            or (now - existing.verified_at).total_seconds() >= cfg.verify_interval_days * 86400
        )

        if not force and not version_changed and not interval_expired:
            return ManifestVerificationResult(
                backend=backend_name,
                previous_version=prev_version,
                current_version=current_version,
                version_changed=False,
                reprobed=False,
            )

        try:
            fresh = adapter.probe_capabilities(now=now)
        except WorkerError as exc:
            return ManifestVerificationResult(
                backend=backend_name,
                previous_version=prev_version,
                current_version=current_version,
                version_changed=version_changed,
                reprobed=False,
                probe_error=str(exc),
            )

        if existing is not None:
            fresh = fresh.model_copy(update={"registered_at": existing.registered_at})

        old_names: set[str] = {s.name for s in existing.skills} if existing is not None else set()
        new_by_name = {s.name: s for s in fresh.skills}
        added = sorted(set(new_by_name.keys()) - old_names)
        removed = sorted(old_names - set(new_by_name.keys()))
        new_high_risk = [
            name
            for name in added
            if new_by_name[name].tier in ("external_account", "web_browser", "unknown")
        ]

        self._save_manifest(fresh)
        return ManifestVerificationResult(
            backend=backend_name,
            previous_version=prev_version,
            current_version=fresh.cli_version,
            version_changed=version_changed,
            reprobed=True,
            added_skills=added,
            removed_skills=removed,
            new_high_risk_skills=new_high_risk,
        )

    def verify_all(
        self,
        *,
        now: datetime,
        force: bool = False,
    ) -> list[ManifestVerificationResult]:
        return [
            self.verify(name, now=now, force=force)
            for name in sorted(self.backends_config.keys())
        ]

    def render_capability_card(self) -> str:
        """Render concise <=10-line capability card per registered backend for ChatEngine."""
        lines: list[str] = []
        for name in sorted(self.backends_config.keys()):
            manifest = self.load_manifest(name)
            if manifest is None:
                lines.append(
                    f"- `{name}` (unregistered — run `praxis backend register {name}`)"
                )
                continue
            by_tier: dict[str, list[str]] = {}
            for sk in manifest.skills:
                by_tier.setdefault(sk.tier, []).append(sk.name)
            tier_parts: list[str] = []
            for tier in ("local_dev", "artifact_gen", "web_browser", "external_account", "unknown"):
                items = by_tier.get(tier, [])
                if items:
                    sample = ", ".join(items[:4])
                    suffix = f" (+{len(items) - 4})" if len(items) > 4 else ""
                    tier_parts.append(f"{tier}=[{sample}{suffix}]")
            tier_str = "; ".join(tier_parts) if tier_parts else "(no skills)"
            agents_str = ", ".join(a.name for a in manifest.agents) or "default"
            lines.append(
                f"- `{name}` v{manifest.cli_version or '?'} "
                f"(adapter={manifest.adapter}, enforcement={manifest.enforcement_level}, "
                f"agents={agents_str}): {tier_str}"
            )
        return "\n".join(lines)
