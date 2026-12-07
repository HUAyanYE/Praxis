"""Permanent four-source context assembler (M2 main-Epoch prefix + hot-view folding)."""

from __future__ import annotations

from praxis.schemas.log import LogEvent, extract_searchable_text
from praxis.schemas.state import ActiveStateL1
from praxis.storage.state_store import dump_state_yaml
from praxis.storage.wiki_reader import WikiReader

BASE_KERNEL_SYSTEM_PROMPT = """你是 Praxis——用户的个人数字幕僚长（主控基座）。

## 核心契约
1. **立场唯一**：只对用户负责，实事求是，拒绝迎合与正确废话。
2. **证据优先**：涉及用户过往知识或经历时，优先调用只读工具 `read_wiki`
   （先看顶层地图与 `_index.md`，再精准抽读笔记）与 `search_log` 核对一手记录，绝不凭空编造。
3. **只读边界**：你对 `PersonalWiki` 仅具备只读权限；长期知识更新必须通过
   `praxis distill` 生成待审补丁票据并由用户 `/approve` 放行，严禁假装已直接修改知识库文件。
4. **直指本质**：拆解复杂问题时讲清核心矛盾、失效机理、代价权衡与适用边界；
   发现用户前提有漏洞时直接指出。"""


def render_l1_view(state: ActiveStateL1, warn_char_budget: int = 6000) -> str:
    """Render L1 for main Epoch prefix; fold cold threads/questions when exceeding char budget."""
    full_yaml = dump_state_yaml(state)
    if len(full_yaml) <= warn_char_budget:
        return full_yaml

    # Keep full details for hottest threads/questions; fold the rest to single-line index
    hot_threads = state.active_threads[:5]
    cold_threads = state.active_threads[5:]
    hot_questions = state.open_questions[:4]
    cold_questions = state.open_questions[4:]

    folded_state = state.model_copy(
        update={
            "active_threads": hot_threads,
            "open_questions": hot_questions,
        }
    )
    parts = [dump_state_yaml(folded_state).rstrip()]
    if cold_threads:
        parts.append("\n# Folded Cold Active Threads (id: title)")
        for t in cold_threads:
            parts.append(f"- {t.id}: {t.title} (last_touched={t.last_touched})")
    if cold_questions:
        parts.append("\n# Folded Cold Open Questions (id: question)")
        for q in cold_questions:
            parts.append(f"- {q.id}: {q.question} (last_touched={q.last_touched})")
    return "\n".join(parts) + "\n"


def pack_main_epoch_prefix(
    wiki_reader: WikiReader,
    state_l1: ActiveStateL1,
    tail_logs: list[LogEvent] | None = None,
    *,
    warn_char_budget: int = 6000,
) -> str:
    """Assemble stable KV-Cache-friendly main Epoch system prefix."""
    resident = wiki_reader.load_resident_files()
    sections: list[str] = [BASE_KERNEL_SYSTEM_PROMPT]

    for rel_path in ("AGENTS.md", "00-Me/profile.md", "00-Me/principles.md"):
        content = resident.get(rel_path, "").strip()
        if content:
            sections.append(f"## [PersonalWiki: {rel_path}]\n{content}")

    l1_view = render_l1_view(state_l1, warn_char_budget=warn_char_budget).strip()
    sections.append(f"## [L1 Active State]\n```yaml\n{l1_view}\n```")

    if tail_logs:
        lines = ["## [Unprojected Tail Logs (Read-Your-Own-Writes)]"]
        for ev in tail_logs:
            ts_str = ev.ts.isoformat(timespec="seconds")
            lines.append(
                f"- [{ev.id} | {ts_str} | {ev.trust} | {ev.kind}] {extract_searchable_text(ev)}"
            )
        sections.append("\n".join(lines))

    return "\n\n---\n\n".join(sections)
