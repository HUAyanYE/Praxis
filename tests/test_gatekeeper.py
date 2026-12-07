"""Tests for Policy Gatekeeper, monotonic TaintContext, and hash-locked ApprovalQueue."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from praxis.errors import (
    ApprovalExpiredError,
    ApprovalStateError,
    ApprovalTamperedError,
)
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.policy import TaintContext, evaluate_policy
from praxis.gatekeeper.wiki_patcher import resolve_editor_argv
from praxis.schemas.approval import (
    ApprovalTicket,
    CompiledWikiPatch,
    HostCmdActionPayload,
    WikiPatchActionPayload,
)
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore

TZ = ZoneInfo("Asia/Shanghai")


def _make_queue(tmp_path: Path) -> tuple[ApprovalQueue, LogStore, IndexDB, StateStore]:
    log_dir = tmp_path / "PersonalLog"
    home = tmp_path / ".praxis"
    home.mkdir(parents=True, exist_ok=True)
    log_store = LogStore(log_dir, TZ)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    state_store = StateStore(home / "active-state.yaml", home / "distill-queue.json")
    queue = ApprovalQueue(
        approvals_path=home / "approvals.json",
        log_store=log_store,
        index_db=index_db,
        state_store=state_store,
        default_ttl_hours=12,
    )
    return queue, log_store, index_db, state_store


def test_policy_decision_matrix() -> None:
    # Rule 1: internal dirs and path traversal are always denied
    assert evaluate_policy("wiki_apply_patch", ".git/config", tainted=False) == "deny"
    assert evaluate_policy("wiki_apply_patch", ".obsidian/app.json", tainted=False) == "deny"
    assert evaluate_policy("wiki_apply_patch", "../secret.md", tainted=False) == "deny"
    assert evaluate_policy("external_io", ".praxis/config.toml", tainted=False) == "deny"
    assert evaluate_policy("wiki_apply_patch", "C:/Windows/win.ini", tainted=False) == "deny"

    # Rule 2: PersonalWiki core & topics always require approval
    assert evaluate_policy("wiki_apply_patch", "AGENTS.md", tainted=False) == "require_approval"
    assert (
        evaluate_policy("wiki_apply_patch", "00-Me/principles.md", tainted=False)
        == "require_approval"
    )
    assert (
        evaluate_policy("wiki_apply_patch", "10-Topics/agent/index.md", tainted=False)
        == "require_approval"
    )

    # Rule 3: 20-Inbox honors auto_allow_clean_inbox_write only when untainted
    assert (
        evaluate_policy(
            "wiki_apply_patch",
            "20-Inbox/idea.md",
            tainted=False,
            auto_allow_clean_inbox_write=False,
        )
        == "require_approval"
    )
    assert (
        evaluate_policy(
            "wiki_apply_patch",
            "20-Inbox/idea.md",
            tainted=False,
            auto_allow_clean_inbox_write=True,
        )
        == "allow"
    )
    assert (
        evaluate_policy(
            "wiki_apply_patch",
            "20-Inbox/idea.md",
            tainted=True,
            auto_allow_clean_inbox_write=True,
        )
        == "require_approval"
    )

    # Rule 4 & 5: clean read-only host probe vs tainted escalation
    assert (
        evaluate_policy(
            "host_cmd",
            "esp32_serial_peek",
            tainted=False,
            host_script_require_approval=False,
        )
        == "allow"
    )
    assert (
        evaluate_policy(
            "host_cmd",
            "esp32_serial_peek",
            tainted=True,
            host_script_require_approval=False,
        )
        == "require_approval"
    )
    assert evaluate_policy("jit_escalate", "task-1", tainted=False) == "require_approval"


def test_taint_context_monotonic_irreversible() -> None:
    ctx = TaintContext()
    assert not ctx.tainted
    ctx.observe_trust("owner", "ev_1")
    ctx.observe_trust("derived", "ev_2")
    assert not ctx.tainted

    ctx.observe_trust("external_untrusted", "ev_3")
    assert ctx.tainted
    assert ctx.sources == ("ev_3",)

    # Observing trusted events afterwards cannot untaint
    ctx.observe_trust("owner", "ev_4")
    assert ctx.tainted
    assert not hasattr(ctx, "clear")
    assert not hasattr(ctx, "reset")


def test_approval_tampered_payload_raises_error(tmp_path: Path) -> None:
    queue, _, _, _ = _make_queue(tmp_path)
    executed_called = False

    def _exec(ticket: ApprovalTicket) -> str:
        nonlocal executed_called
        executed_called = True
        return f"ran {ticket.approval_id}"

    queue.register_executor("host_cmd", _exec)
    now = datetime(2026, 12, 7, 10, 0, tzinfo=TZ)
    payload = HostCmdActionPayload(
        script_name="esp32_flash",
        resolved_argv=["esptool", "--port", "COM3", "write_flash", "0x0", "fw.bin"],
        cwd="D:/firmware",
    )
    ticket = queue.enqueue(
        action_payload=payload,
        preview="esptool --port COM3 write_flash 0x0 fw.bin",
        reason="Flash firmware",
        tainted=False,
        now=now,
    )

    # Tamper with approvals.json on disk (swap firmware argument without updating payload_hash)
    raw = json.loads(queue.approvals_path.read_text(encoding="utf-8"))
    raw[0]["action_payload"]["resolved_argv"][-1] = "evil.bin"
    queue.approvals_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ApprovalTamperedError):
        queue.approve(ticket.approval_id, now=now + timedelta(minutes=5))
    assert not executed_called


def test_approval_expired_marks_status_expired(tmp_path: Path) -> None:
    queue, _, _, _ = _make_queue(tmp_path)
    queue.register_executor("wiki_apply_patch", lambda _t: "ok")
    now = datetime(2026, 12, 7, 10, 0, tzinfo=TZ)
    payload = WikiPatchActionPayload(
        patches=[
            CompiledWikiPatch(
                rel_path="20-Inbox/note.md",
                op="create",
                base_sha256=None,
                new_content="---\ntype: note\nupdated: 2026-12-07\nsummary: x\n---\nhi\n",
                unified_diff="+++ b/20-Inbox/note.md\n+hi\n",
            )
        ],
        commit_message="test",
    )
    ticket = queue.enqueue(
        action_payload=payload,
        preview="+hi",
        reason="test expiry",
        tainted=False,
        now=now,
        ttl_hours=1,
    )

    with pytest.raises(ApprovalExpiredError):
        queue.approve(ticket.approval_id, now=now + timedelta(hours=2))

    reloaded = queue.get(ticket.approval_id)
    assert reloaded.status == "expired"
    assert queue.list_pending(now=now + timedelta(hours=2)) == []


def test_reject_writes_owner_note_to_personal_log(tmp_path: Path) -> None:
    queue, log_store, index_db, _ = _make_queue(tmp_path)
    now = datetime(2026, 12, 7, 10, 0, tzinfo=TZ)
    payload = HostCmdActionPayload(
        script_name="esp32_flash",
        resolved_argv=["esptool", "--port", "COM3"],
        cwd="D:/firmware",
    )
    ticket = queue.enqueue(
        action_payload=payload,
        preview="esptool --port COM3",
        reason="Flash firmware",
        tainted=True,
        now=now,
    )

    rejected = queue.reject(
        ticket.approval_id,
        reason="Not connected to target board yet",
        now=now + timedelta(minutes=2),
    )
    assert rejected.status == "rejected"
    assert rejected.decision_note == "Not connected to target board yet"

    # Cannot approve or reject again
    with pytest.raises(ApprovalStateError):
        queue.approve(ticket.approval_id, now=now + timedelta(minutes=3))

    # Owner-trusted human_note recorded in PersonalLog and indexed
    events = list(log_store.iter_all())
    human_notes = [e for e in events if e.kind == "human_note"]
    assert len(human_notes) == 1
    assert human_notes[0].trust == "owner"
    assert "Not connected to target board yet" in human_notes[0].model_dump_json()

    hits = index_db.search(
        "target board",
        log_store=log_store,
        now=now + timedelta(minutes=3),
    )
    assert any(h.event.id == human_notes[0].id for h in hits)


def test_owner_edit_recomputes_diff_and_hash_and_blocks_tampered(tmp_path: Path) -> None:
    queue, log_store, _, _ = _make_queue(tmp_path)
    wiki_dir = tmp_path / "PersonalWiki"
    (wiki_dir / "20-Inbox").mkdir(parents=True)

    now = datetime(2026, 12, 7, 11, 0, tzinfo=TZ)
    orig_draft = "---\ntype: note\nupdated: 2026-12-07\nsummary: Draft\n---\n\nInitial text.\n"
    payload = WikiPatchActionPayload(
        patches=[
            CompiledWikiPatch(
                rel_path="20-Inbox/idea.md",
                op="create",
                base_sha256=None,
                new_content=orig_draft,
                unified_diff="+++ b/20-Inbox/idea.md\n+Initial text.\n",
            )
        ],
        commit_message="chore(distill): add idea",
    )
    ticket = queue.enqueue(
        action_payload=payload,
        preview=payload.patches[0].unified_diff,
        reason="Add idea",
        tainted=False,
        now=now,
    )

    edited_draft = "---\ntype: note\nupdated: 2026-12-07\nsummary: Polished\n---\n\nOwner text.\n"
    updated = queue.update_wiki_patch_contents(
        ticket.approval_id,
        wiki_dir=wiki_dir,
        edited_contents={"20-Inbox/idea.md": edited_draft},
        now=now + timedelta(minutes=3),
    )
    assert updated.payload_hash != ticket.payload_hash
    assert isinstance(updated.action_payload, WikiPatchActionPayload)
    assert updated.action_payload.patches[0].new_content == edited_draft
    assert "+Owner text." in updated.preview

    # Audit log recorded owner edit
    audits = [e for e in log_store.iter_all() if e.kind == "system_audit"]
    assert any("approval_edited" in e.model_dump_json() for e in audits)

    # Approve still verifies newly locked hash and executes cleanly
    queue.register_executor("wiki_apply_patch", lambda _t: "applied-edited")
    executed, detail = queue.approve(ticket.approval_id, now=now + timedelta(minutes=4))
    assert executed.status == "executed"
    assert detail == "applied-edited"

    # Editor resolution auto-adds --wait for VS Code
    assert resolve_editor_argv("code") == ["code", "--wait"]
    assert resolve_editor_argv("code --wait") == ["code", "--wait"]
    assert resolve_editor_argv("notepad") == ["notepad"]
