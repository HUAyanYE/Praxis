"""Test 11: WikiReader Tier-0 read-only access and strict path-traversal protection."""

from __future__ import annotations

from pathlib import Path

import pytest

from praxis.errors import PathTraversalError
from praxis.storage.wiki_reader import WikiReader


def test_wiki_reader_resident_loading_and_traversal_blocked(tmp_path: Path) -> None:
    wiki = tmp_path / "PersonalWiki"
    (wiki / "00-Me").mkdir(parents=True)
    (wiki / ".git").mkdir(parents=True)
    (wiki / "AGENTS.md").write_text("# Map\n", encoding="utf-8")
    (wiki / "00-Me" / "profile.md").write_text("# Profile\n", encoding="utf-8")
    (wiki / ".git" / "config.md").write_text("secret", encoding="utf-8")
    (tmp_path / "outside.md").write_text("outside secret", encoding="utf-8")

    reader = WikiReader(wiki)
    resident = reader.load_resident_files()
    assert resident["AGENTS.md"] == "# Map\n"
    assert resident["00-Me/profile.md"] == "# Profile\n"
    assert resident["00-Me/principles.md"] == ""

    with pytest.raises(PathTraversalError):
        reader.read_file("../outside.md")

    with pytest.raises(PathTraversalError):
        reader.read_file(".git/config.md")

    with pytest.raises(PathTraversalError):
        reader.read_file("00-Me/profile.txt")
