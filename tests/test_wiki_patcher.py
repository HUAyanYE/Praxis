"""Tests for deterministic PersonalWiki patch compiler, optimistic locking, and Git commit."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from praxis.errors import (
    AmbiguousPatchTargetError,
    PathTraversalError,
    WikiConcurrentEditError,
    WikiPatchError,
)
from praxis.gatekeeper.wiki_patcher import apply_patch_payload, compile_ops
from praxis.schemas.approval import (
    WikiAppendSectionOp,
    WikiCreateFileOp,
    WikiDeleteFileOp,
    WikiPatchActionPayload,
    WikiReplaceBlockOp,
)


def _init_wiki_repo(tmp_path: Path) -> Path:
    wiki = tmp_path / "PersonalWiki"
    (wiki / "00-Me").mkdir(parents=True)
    (wiki / "10-Topics" / "agent").mkdir(parents=True)
    (wiki / "20-Inbox").mkdir(parents=True)

    (wiki / "AGENTS.md").write_text("# Wiki Map\n- 10-Topics/agent/_index.md\n", encoding="utf-8")
    (wiki / "00-Me" / "principles.md").write_text(
        "---\ntype: principles\nupdated: 2026-12-07\nsummary: Core principles\n---\n\n"
        "## Rules\n- Anti-sycophancy.\n",
        encoding="utf-8",
    )
    (wiki / "10-Topics" / "agent" / "_index.md").write_text(
        "---\ntype: topic-index\nupdated: 2026-12-07\nsummary: Agent notes\n---\n\n"
        "## Core Claim\nSandbox isolates untrusted code.\n\n"
        "## Duplicate\nREPEAT_LINE\nREPEAT_LINE\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "-C", str(wiki), "init"], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(wiki), "config", "user.email", "praxis@local.test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-C", str(wiki), "config", "user.name", "Praxis Test"],
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "-C", str(wiki), "add", "."], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(wiki), "commit", "-m", "init wiki"],
        check=True,
        capture_output=True,
    )
    return wiki


def test_create_file_validation_and_protected_delete(tmp_path: Path) -> None:
    wiki = _init_wiki_repo(tmp_path)

    # Missing frontmatter -> rejected
    with pytest.raises(WikiPatchError, match="frontmatter"):
        compile_ops(
            wiki,
            [WikiCreateFileOp(rel_path="20-Inbox/bad.md", content="# No Frontmatter\n")],
        )

    # Missing summary key in frontmatter -> rejected
    with pytest.raises(WikiPatchError, match="summary"):
        compile_ops(
            wiki,
            [
                WikiCreateFileOp(
                    rel_path="20-Inbox/bad2.md",
                    content="---\ntype: note\nupdated: 2026-12-07\n---\nBody\n",
                )
            ],
        )

    # Path traversal -> rejected
    with pytest.raises(PathTraversalError):
        compile_ops(
            wiki,
            [
                WikiCreateFileOp(
                    rel_path="../escape.md",
                    content="---\ntype: n\nupdated: 2026-12-07\nsummary: s\n---\nx\n",
                )
            ],
        )

    # Invalid create_file root -> rejected
    with pytest.raises(WikiPatchError):
        compile_ops(
            wiki,
            [
                WikiCreateFileOp(
                    rel_path="00-Me/new.md",
                    content="---\ntype: n\nupdated: 2026-12-07\nsummary: s\n---\nx\n",
                )
            ],
        )

    # Deleting AGENTS.md or 00-Me/* -> strictly forbidden
    with pytest.raises(WikiPatchError, match="protected"):
        compile_ops(wiki, [WikiDeleteFileOp(rel_path="AGENTS.md", reason="bad")])
    with pytest.raises(WikiPatchError, match="protected"):
        compile_ops(wiki, [WikiDeleteFileOp(rel_path="00-Me/principles.md", reason="bad")])


def test_replace_block_unique_and_ambiguous(tmp_path: Path) -> None:
    wiki = _init_wiki_repo(tmp_path)

    # Exact 1 match -> valid difflib unified diff
    patches = compile_ops(
        wiki,
        [
            WikiReplaceBlockOp(
                rel_path="10-Topics/agent/_index.md",
                target_exact="Sandbox isolates untrusted code.",
                replacement="Four-tier sandbox matches threat level to isolation cost.",
            )
        ],
    )
    assert len(patches) == 1
    assert patches[0].base_sha256 is not None
    assert patches[0].base_sha256.startswith("sha256:")
    assert "-Sandbox isolates untrusted code." in patches[0].unified_diff
    assert "+Four-tier sandbox matches threat level to isolation cost." in patches[0].unified_diff

    # 0 matches -> AmbiguousPatchTargetError
    with pytest.raises(AmbiguousPatchTargetError):
        compile_ops(
            wiki,
            [
                WikiReplaceBlockOp(
                    rel_path="10-Topics/agent/_index.md",
                    target_exact="NON_EXISTENT_SNIPPET",
                    replacement="x",
                )
            ],
        )

    # 2 matches -> AmbiguousPatchTargetError
    with pytest.raises(AmbiguousPatchTargetError):
        compile_ops(
            wiki,
            [
                WikiReplaceBlockOp(
                    rel_path="10-Topics/agent/_index.md",
                    target_exact="REPEAT_LINE",
                    replacement="ONCE",
                )
            ],
        )


def test_optimistic_lock_aborts_entire_batch_with_zero_writes(tmp_path: Path) -> None:
    wiki = _init_wiki_repo(tmp_path)
    patches = compile_ops(
        wiki,
        [
            WikiCreateFileOp(
                rel_path="20-Inbox/new-thought.md",
                content="---\ntype: note\nupdated: 2026-12-07\nsummary: Test\n---\nHello\n",
            ),
            WikiReplaceBlockOp(
                rel_path="10-Topics/agent/_index.md",
                target_exact="Sandbox isolates untrusted code.",
                replacement="Updated via patch.",
            ),
        ],
    )
    payload = WikiPatchActionPayload(
        patches=patches,
        commit_message="chore(distill): test optimistic lock",
    )

    # Simulate user editing the file in Obsidian after patch compilation
    target = wiki / "10-Topics" / "agent" / "_index.md"
    orig_body = target.read_text(encoding="utf-8")
    target.write_text(orig_body + "\nManual Obsidian edit!\n", encoding="utf-8")

    with pytest.raises(WikiConcurrentEditError):
        apply_patch_payload(wiki, payload)

    # Zero files written: even the sibling create_file must NOT exist
    assert not (wiki / "20-Inbox" / "new-thought.md").exists()
    assert "Manual Obsidian edit!" in target.read_text(encoding="utf-8")


def test_apply_patch_creates_targeted_git_commit_leaving_untracked_drafts(tmp_path: Path) -> None:
    wiki = _init_wiki_repo(tmp_path)

    # User has an uncommitted personal draft in Obsidian
    user_draft = wiki / "20-Inbox" / "my-uncommitted-draft.md"
    user_draft.write_text("# Rough scratch\nDo not auto-commit me.\n", encoding="utf-8")

    patches = compile_ops(
        wiki,
        [
            WikiAppendSectionOp(
                rel_path="10-Topics/agent/_index.md",
                content="## New Insight\nDeterministic reducers beat freeform state rewrites.",
            ),
            WikiCreateFileOp(
                rel_path="10-Topics/agent/gatekeeper.md",
                content=(
                    "---\ntype: note\nupdated: 2026-12-07\nsummary: Gatekeeper design\n---\n\n"
                    "# Gatekeeper\nHash-locked approvals prevent TOCTOU.\n"
                ),
            ),
        ],
    )
    payload = WikiPatchActionPayload(
        patches=patches,
        commit_message="chore(distill): update agent topic",
    )

    result = apply_patch_payload(wiki, payload)
    assert result.startswith("git:")

    # Verify files updated on disk
    assert (wiki / "10-Topics" / "agent" / "gatekeeper.md").is_file()
    assert "Deterministic reducers" in (wiki / "10-Topics" / "agent" / "_index.md").read_text(
        encoding="utf-8"
    )

    # Verify latest git commit contains ONLY the 2 patched files
    show_res = subprocess.run(
        ["git", "-C", str(wiki), "show", "--name-only", "--pretty=format:%s", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    lines = [ln.strip() for ln in show_res.stdout.splitlines() if ln.strip()]
    assert lines[0] == "chore(distill): update agent topic"
    assert set(lines[1:]) == {
        "10-Topics/agent/_index.md",
        "10-Topics/agent/gatekeeper.md",
    }

    # Verify user's uncommitted Obsidian draft is STILL untracked
    status_res = subprocess.run(
        ["git", "-C", str(wiki), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "?? 20-Inbox/my-uncommitted-draft.md" in status_res.stdout


def test_append_section_preserves_markdown_table_continuity(tmp_path: Path) -> None:
    wiki = _init_wiki_repo(tmp_path)
    (wiki / "AGENTS.md").write_text(
        "# Map\n\n| Dir | Desc |\n| :--- | :--- |\n| `10-Topics/agent/` | Agent |\n",
        encoding="utf-8",
    )

    patches = compile_ops(
        wiki,
        [
            WikiAppendSectionOp(
                rel_path="AGENTS.md",
                content="| `10-Topics/control/` | Control |",
            )
        ],
    )
    assert len(patches) == 1
    assert patches[0].new_content is not None
    normalized_content = patches[0].new_content.replace("\r\n", "\n")
    assert (
        "| `10-Topics/agent/` | Agent |\n| `10-Topics/control/` | Control |\n"
        in normalized_content
    )
    assert "\n\n| `10-Topics/control/`" not in normalized_content
