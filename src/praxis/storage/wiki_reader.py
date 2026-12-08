"""Read-only Tier 0 sandboxed reader for PersonalWiki (zero write capability)."""

from __future__ import annotations

from pathlib import Path

from praxis.storage.path_guard import (
    DEFAULT_BLOCKED_SEGMENTS,
    normalize_segment,
    safe_resolve_under,
)

BLOCKED_TOP_DIRS = DEFAULT_BLOCKED_SEGMENTS
RESIDENT_FILES = ("AGENTS.md", "00-Me/profile.md", "00-Me/principles.md")


class WikiReader:
    """Strictly read-only reader locked to PersonalWiki markdown files."""

    def __init__(self, wiki_dir: Path) -> None:
        self.wiki_dir = wiki_dir.expanduser().resolve()

    def _safe_resolve(self, rel_path: str) -> Path:
        resolved, _ = safe_resolve_under(
            self.wiki_dir,
            rel_path,
            blocked_segments=BLOCKED_TOP_DIRS,
            allowed_suffixes={".md"},
        )
        return resolved

    def read_file(self, rel_path: str, *, max_chars: int = 32_000) -> str:
        """Stream-read a markdown file within PersonalWiki safely (bounded RAM, BOM-stripped)."""
        target = self._safe_resolve(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"Wiki file not found: {rel_path}")
        cap = max(1, max_chars)
        with target.open("r", encoding="utf-8-sig", errors="replace") as fh:
            chunk = fh.read(cap + 1)
        if len(chunk) > cap:
            return chunk[:cap] + f"\n\n[...truncated at {cap} chars...]"
        return chunk

    def load_resident_files(self) -> dict[str, str]:
        """Load AGENTS.md, 00-Me/profile.md, and 00-Me/principles.md (empty string if missing)."""
        loaded: dict[str, str] = {}
        for rel in RESIDENT_FILES:
            try:
                loaded[rel] = self.read_file(rel)
            except FileNotFoundError:
                loaded[rel] = ""
        return loaded

    def list_markdown_files(self) -> list[str]:
        """List all readable .md POSIX paths in PersonalWiki (excluding internal/escapes)."""
        if not self.wiki_dir.exists():
            return []
        blocked_norm = {normalize_segment(b) for b in BLOCKED_TOP_DIRS}
        found: list[str] = []
        for path in self.wiki_dir.rglob("*"):
            if path.suffix.lower() != ".md" or not path.is_file():
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(self.wiki_dir):
                continue
            rel = resolved.relative_to(self.wiki_dir)
            if any(normalize_segment(part) in blocked_norm for part in rel.parts):
                continue
            found.append(rel.as_posix())
        found = sorted(set(found))
        return found
