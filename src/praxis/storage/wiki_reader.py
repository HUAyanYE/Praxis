"""Read-only Tier 0 sandboxed reader for PersonalWiki (zero write capability)."""

from __future__ import annotations

from pathlib import Path

from praxis.errors import PathTraversalError

BLOCKED_TOP_DIRS = frozenset({".git", ".obsidian"})
RESIDENT_FILES = ("AGENTS.md", "00-Me/profile.md", "00-Me/principles.md")


class WikiReader:
    """Strictly read-only reader locked to PersonalWiki markdown files."""

    def __init__(self, wiki_dir: Path) -> None:
        self.wiki_dir = wiki_dir.resolve()

    def _safe_resolve(self, rel_path: str) -> Path:
        normalized = rel_path.replace("\\", "/").strip()
        if not normalized or normalized.startswith("/"):
            raise PathTraversalError(rel_path, "absolute or empty path is forbidden")
        candidate = (self.wiki_dir / normalized).resolve()
        if not candidate.is_relative_to(self.wiki_dir):
            raise PathTraversalError(rel_path, "escapes PersonalWiki root")
        rel_parts = candidate.relative_to(self.wiki_dir).parts
        if any(part in BLOCKED_TOP_DIRS for part in rel_parts):
            raise PathTraversalError(rel_path, "access to internal metadata directory is forbidden")
        if candidate.suffix.lower() != ".md":
            raise PathTraversalError(rel_path, "only .md files may be read")
        return candidate

    def read_file(self, rel_path: str, *, max_chars: int = 32_000) -> str:
        """Read a markdown file within PersonalWiki safely."""
        target = self._safe_resolve(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"Wiki file not found: {rel_path}")
        text = target.read_text(encoding="utf-8")
        if len(text) > max_chars:
            return text[:max_chars] + f"\n\n[...truncated at {max_chars} chars...]"
        return text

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
        """List all readable .md relative POSIX paths in PersonalWiki (excluding internal dirs)."""
        if not self.wiki_dir.exists():
            return []
        found: list[str] = []
        for path in self.wiki_dir.rglob("*.md"):
            if not path.is_file():
                continue
            rel = path.relative_to(self.wiki_dir)
            if any(part in BLOCKED_TOP_DIRS for part in rel.parts):
                continue
            found.append(rel.as_posix())
        found.sort()
        return found
