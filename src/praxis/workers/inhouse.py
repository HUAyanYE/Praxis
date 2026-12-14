"""In-house ephemeral sub-agent supporting tool_readonly, web_readonly, and JIT escalation."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from praxis.config import LLMProviderConfig
from praxis.errors import (
    HostScriptError,
    PathTraversalError,
    SensitiveDataBlockedError,
    WorkerConfigError,
)
from praxis.gatekeeper.approvals import ApprovalQueue
from praxis.gatekeeper.leases import CapabilityLeaseStore, RequestedCapability
from praxis.gatekeeper.policy import TaintContext, evaluate_policy
from praxis.llm.client import LLMClientProtocol
from praxis.memory.context_packer import pack_worker_context
from praxis.schemas.approval import (
    ApprovalTicket,
    BudgetExtendActionPayload,
    JitEscalateActionPayload,
)
from praxis.schemas.log import TrustLevel
from praxis.schemas.model import ModelProfile
from praxis.schemas.state import ActiveStateL1
from praxis.schemas.worker import WorkerInvocation, WorkerReturn
from praxis.storage.wiki_reader import WikiReader
from praxis.workers.sandbox import (
    READ_SKILL_TOOL_SCHEMA,
    ActiveTimer,
    HostGatedSandbox,
    ToolReadonlySandbox,
)
from praxis.workers.skills import (
    RoleSpec,
    SkillSpec,
    read_authorized_skill_file,
    resolve_worker_role_and_skills,
    should_inline_inhouse_skills,
)
from praxis.workers.web import WebReadonlySandbox

MAX_INHOUSE_ROUNDS = 12

SoftPauseCallback = Callable[[ApprovalTicket], Awaitable[int | None]]
JitEscalateCallback = Callable[[ApprovalTicket], Awaitable[bool]]

_REQUEST_CAPABILITY_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "request_capability",
        "description": (
            "向主进程审批门披露式申请临时提权能力（JIT sudo）。"
            "仅在当前只读工具不足以完成任务时调用，必须提供清晰理由。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "capability": {
                    "type": "string",
                    "enum": ["network_readonly", "host_script"],
                    "description": "申请的受控临时能力",
                },
                "justification": {
                    "type": "string",
                    "description": "为什么需要该能力的具体理由",
                },
                "duration_sec": {
                    "type": "integer",
                    "description": "临时租约时长（秒，30-3600），默认 300",
                    "default": 300,
                },
            },
            "required": ["capability", "justification"],
            "additionalProperties": False,
        },
    },
}

_RUN_HOST_SCRIPT_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_host_script",
        "description": (
            "调用已在 ~/.praxis/host-scripts.toml 注册的宿主机白名单脚本"
            "（需持有 host_script 租约）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "script_name": {"type": "string"},
                "args": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                },
            },
            "required": ["script_name"],
            "additionalProperties": False,
        },
    },
}


async def run_inhouse_readonly_worker(
    *,
    invocation: WorkerInvocation,
    llm_client: LLMClientProtocol,
    llm_config: LLMProviderConfig | ModelProfile,
    wiki_reader: WikiReader,
    state_l1: ActiveStateL1,
    roles_dir: Path,
    skills_dir: Path | None = None,
    resolved_role: RoleSpec | None = None,
    resolved_skills: Sequence[SkillSpec] | None = None,
    approval_queue: ApprovalQueue,
    now_fn: Callable[[], datetime],
    timer: ActiveTimer,
    tool_sandbox: ToolReadonlySandbox | None = None,
    web_sandbox: WebReadonlySandbox | None = None,
    host_sandbox: HostGatedSandbox | None = None,
    lease_store: CapabilityLeaseStore | None = None,
    warn_char_budget: int = 6000,
    initial_cost_usd: float = 0.0,
    on_soft_pause: SoftPauseCallback | None = None,
    on_jit_escalate: JitEscalateCallback | None = None,
    caller_tainted: bool = False,
) -> tuple[WorkerReturn, bool]:
    """Run an isolated in-house sub-agent whose memory and JIT leases are torn down on exit.

    Supports:
    - `tool_readonly`: local Wiki/Log/repo read-only (zero network by default; supports JIT lease)
    - `web_readonly`: public web read-only (ZERO 00-Me/Wiki/Log private context; no exfiltration)
    """
    is_web_only = invocation.sandbox_profile == "web_readonly"
    taint = TaintContext()
    if is_web_only:
        taint.mark_tainted(f"web_readonly:{invocation.task_id}")
    elif caller_tainted:
        taint.mark_tainted(f"caller_tainted:{invocation.task_id}")

    if resolved_skills is None:
        role_spec, skills_list = resolve_worker_role_and_skills(
            roles_dir=roles_dir,
            skills_dir=skills_dir if skills_dir is not None else roles_dir.parent / "skills",
            role_profile=invocation.role_profile,
            extra_skills=invocation.extra_skills,
            sandbox_profile=invocation.sandbox_profile,
        )
    else:
        role_spec = resolved_role
        skills_list = list(resolved_skills)

    inline_skills = should_inline_inhouse_skills(skills_list)
    progressive_skills: dict[str, SkillSpec] = (
        {} if inline_skills else {s.name: s for s in skills_list}
    )

    system_prompt = pack_worker_context(
        wiki_reader=wiki_reader,
        state_l1=state_l1,
        spec=invocation.spec,
        roles_dir=roles_dir,
        role_profile=invocation.role_profile,
        role_spec=role_spec,
        sandbox_profile=invocation.sandbox_profile,
        skills=skills_list,
        skill_carrier="inhouse_inline" if inline_skills else "inhouse_tool",
        context_files=invocation.context_files,
        warn_char_budget=warn_char_budget,
        include_local_private_context=not is_web_only,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": invocation.spec},
    ]

    soft_limit = float(invocation.budget.soft_pause_sec)
    hard_limit_sec = float(invocation.budget.hard_ceiling_sec)
    hard_limit_usd = float(invocation.budget.hard_ceiling_usd)
    total_cost_usd = max(0.0, initial_cost_usd)
    paused_resumed = False
    jit_requests_count = [0]
    web_search_calls = [0]

    def _active_tools() -> list[dict[str, Any]]:
        now = now_fn()
        if is_web_only:
            tools = list(web_sandbox.tool_schemas()) if web_sandbox is not None else []
            if progressive_skills:
                tools.append(READ_SKILL_TOOL_SCHEMA)
            return tools

        tools = list(tool_sandbox.tool_schemas()) if tool_sandbox is not None else []
        if progressive_skills and not any(
            t.get("function", {}).get("name") == "read_skill" for t in tools
        ):
            tools.append(READ_SKILL_TOOL_SCHEMA)
        if lease_store is not None:
            tools.append(_REQUEST_CAPABILITY_TOOL)
            if (
                web_sandbox is not None
                and web_search_calls[0] == 0
                and lease_store.has_active_lease(
                    task_id=invocation.task_id,
                    capability="network_readonly",
                    now=now,
                )
            ):
                # Expose guarded web_search only (never raw fetch_url alongside 00-Me/ context)
                tools.extend(
                    t
                    for t in web_sandbox.tool_schemas()
                    if t.get("function", {}).get("name") == "web_search"
                )
            if host_sandbox is not None and lease_store.has_active_lease(
                task_id=invocation.task_id,
                capability="host_script",
                now=now,
            ):
                tools.append(_RUN_HOST_SCRIPT_TOOL)
        return tools

    def _trust_level() -> TrustLevel:
        return "external_untrusted" if (is_web_only or taint.tainted) else "derived"

    timer.start()
    try:
        for _ in range(MAX_INHOUSE_ROUNDS):
            elapsed = timer.elapsed()
            if elapsed >= hard_limit_sec:
                timer.pause()
                return (
                    WorkerReturn(
                        task_id=invocation.task_id,
                        status="aborted_loop",
                        summary=(
                            f"In-house worker reached hard_ceiling_sec "
                            f"({invocation.budget.hard_ceiling_sec}s)."
                        ),
                        trust=_trust_level(),
                        active_sec=timer.elapsed(),
                        cost_usd=round(total_cost_usd, 6),
                    ),
                    paused_resumed,
                )

            if total_cost_usd >= hard_limit_usd:
                timer.pause()
                return (
                    WorkerReturn(
                        task_id=invocation.task_id,
                        status="aborted_loop",
                        summary=(
                            f"In-house worker reached hard_ceiling_usd "
                            f"(${total_cost_usd:.4f} >= ${hard_limit_usd:.2f})."
                        ),
                        trust=_trust_level(),
                        active_sec=timer.elapsed(),
                        cost_usd=round(total_cost_usd, 6),
                    ),
                    paused_resumed,
                )

            if elapsed >= soft_limit:
                timer.pause()
                ext_payload = BudgetExtendActionPayload(
                    task_id=invocation.task_id,
                    add_soft_sec=max(60, min(7200, invocation.budget.soft_pause_sec)),
                )
                ticket = approval_queue.enqueue(
                    action_payload=ext_payload,
                    preview=(
                        f"In-house task {invocation.task_id} reached soft pause "
                        f"({elapsed:.1f}s >= {soft_limit:.0f}s). "
                        f"Approve to extend by +{ext_payload.add_soft_sec}s."
                    ),
                    reason=f"Extend soft pause budget for task {invocation.task_id}",
                    tainted=taint.tainted,
                    now=now_fn(),
                    task_id=invocation.task_id,
                )
                if on_soft_pause is None:
                    return (
                        WorkerReturn(
                            task_id=invocation.task_id,
                            status="paused",
                            summary=(
                                f"In-house worker paused at soft_pause_sec={soft_limit:.0f}s; "
                                f"approval_id={ticket.approval_id}."
                            ),
                            trust=_trust_level(),
                            active_sec=timer.elapsed(),
                            cost_usd=round(total_cost_usd, 6),
                            approval_id=ticket.approval_id,
                        ),
                        paused_resumed,
                    )
                added_sec = await on_soft_pause(ticket)
                if added_sec is None or added_sec <= 0:
                    return (
                        WorkerReturn(
                            task_id=invocation.task_id,
                            status="paused",
                            summary=(
                                f"In-house worker paused (extension not granted): "
                                f"approval_id={ticket.approval_id}."
                            ),
                            trust=_trust_level(),
                            active_sec=timer.elapsed(),
                            cost_usd=round(total_cost_usd, 6),
                            approval_id=ticket.approval_id,
                        ),
                        paused_resumed,
                    )
                soft_limit += float(added_sec)
                paused_resumed = True
                timer.resume()

            turn = await llm_client.chat_turn(
                messages=messages,
                tools=_active_tools(),
                temperature=0.2,
            )
            total_cost_usd += llm_config.estimate_cost_usd(
                turn.usage.prompt_tokens,
                turn.usage.completion_tokens,
            )

            if not turn.tool_calls:
                timer.pause()
                final_text = turn.content.strip() or "(empty worker response)"
                return (
                    WorkerReturn(
                        task_id=invocation.task_id,
                        status="succeeded",
                        summary=final_text[:16_000],
                        trust=_trust_level(),
                        active_sec=timer.elapsed(),
                        cost_usd=round(total_cost_usd, 6),
                    ),
                    paused_resumed,
                )

            messages.append(
                {
                    "role": "assistant",
                    "content": turn.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments_json},
                        }
                        for tc in turn.tool_calls
                    ],
                }
            )

            for tc in turn.tool_calls:
                result_text, paused_ticket = await _dispatch_inhouse_tool(
                    tool_name=tc.name,
                    arguments_json=tc.arguments_json,
                    invocation=invocation,
                    is_web_only=is_web_only,
                    taint=taint,
                    timer=timer,
                    now_fn=now_fn,
                    approval_queue=approval_queue,
                    tool_sandbox=tool_sandbox,
                    web_sandbox=web_sandbox,
                    host_sandbox=host_sandbox,
                    lease_store=lease_store,
                    authorized_skills=progressive_skills,
                    on_jit_escalate=on_jit_escalate,
                    jit_requests_count=jit_requests_count,
                    web_search_calls=web_search_calls,
                )
                if paused_ticket is not None:
                    return (
                        WorkerReturn(
                            task_id=invocation.task_id,
                            status="paused",
                            summary=(
                                f"Worker paused awaiting JIT escalation approval "
                                f"({paused_ticket.approval_id}): {paused_ticket.reason}"
                            ),
                            trust=_trust_level(),
                            active_sec=timer.elapsed(),
                            cost_usd=round(total_cost_usd, 6),
                            approval_id=paused_ticket.approval_id,
                        ),
                        paused_resumed,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_text,
                    }
                )

        timer.pause()
        return (
            WorkerReturn(
                task_id=invocation.task_id,
                status="aborted_loop",
                summary=f"In-house worker reached max tool rounds ({MAX_INHOUSE_ROUNDS}).",
                trust=_trust_level(),
                active_sec=timer.elapsed(),
                cost_usd=round(total_cost_usd, 6),
            ),
            paused_resumed,
        )
    finally:
        timer.pause()
        messages.clear()
        if lease_store is not None:
            lease_store.revoke_task_leases(invocation.task_id)


async def _dispatch_inhouse_tool(
    *,
    tool_name: str,
    arguments_json: str,
    invocation: WorkerInvocation,
    is_web_only: bool,
    taint: TaintContext,
    timer: ActiveTimer,
    now_fn: Callable[[], datetime],
    approval_queue: ApprovalQueue,
    tool_sandbox: ToolReadonlySandbox | None,
    web_sandbox: WebReadonlySandbox | None,
    host_sandbox: HostGatedSandbox | None,
    lease_store: CapabilityLeaseStore | None,
    authorized_skills: Mapping[str, SkillSpec],
    on_jit_escalate: JitEscalateCallback | None,
    jit_requests_count: list[int],
    web_search_calls: list[int],
) -> tuple[str, ApprovalTicket | None]:
    now = now_fn()

    # Authorized progressive-disclosure skill reader (safe in both tool_readonly and web_readonly)
    if tool_name == "read_skill":
        try:
            raw_skill_args: object = json.loads(arguments_json) if arguments_json.strip() else {}
            if not isinstance(raw_skill_args, dict):
                return "[Tool Error] Arguments must be a JSON object.", None
            skill_args = cast(dict[str, Any], raw_skill_args)
        except ValueError as exc:
            return f"[Tool Error] Invalid JSON arguments: {exc}", None
        skill_name = str(skill_args.get("name") or "")
        rel_path = str(skill_args.get("path") or "SKILL.md")
        try:
            return read_authorized_skill_file(authorized_skills, skill_name, rel_path), None
        except (PathTraversalError, FileNotFoundError, WorkerConfigError, ValueError) as exc:
            return f"[Tool Error] {exc}", None

    # Pure web_readonly sandbox: strictly public web tools only
    if is_web_only:
        if web_sandbox is None:
            return "[Tool Error] web_readonly sandbox not configured.", None
        return await web_sandbox.execute_tool(tool_name, arguments_json), None

    # Disclosed JIT escalation request (capped per task to prevent approval spam)
    if tool_name == "request_capability":
        if lease_store is None:
            return "[Tool Error] JIT escalation is disabled for this worker.", None
        if jit_requests_count[0] >= 2:
            return "[Tool Error] Max JIT capability requests (2) reached for this task.", None
        try:
            raw_json: object = json.loads(arguments_json) if arguments_json.strip() else {}
            if not isinstance(raw_json, dict):
                return "[Tool Error] Arguments must be a JSON object.", None
            args = cast(dict[str, Any], raw_json)
        except ValueError as exc:
            return f"[Tool Error] Invalid JSON arguments: {exc}", None
        cap_raw = str(args.get("capability") or "")
        if cap_raw not in ("network_readonly", "host_script"):
            return f"[Tool Error] Unsupported JIT capability: {cap_raw!r}", None
        cap: Literal["network_readonly", "host_script"] = cap_raw
        justification = str(args.get("justification") or "").strip()[:300]
        if not justification:
            return "[Tool Error] justification is required for JIT escalation.", None
        try:
            duration_sec = max(30, min(3600, int(args.get("duration_sec", 300) or 300)))
        except (TypeError, ValueError):
            return "[Tool Error] duration_sec must be an integer.", None

        decision = evaluate_policy("jit_escalate", cap, tainted=taint.tainted)
        if decision == "deny":
            return f"[Tool Error] Policy denied JIT capability {cap!r}.", None

        jit_requests_count[0] += 1
        timer.pause()
        payload = JitEscalateActionPayload(
            task_id=invocation.task_id,
            requested_capability=cap,
            justification=justification,
            duration_sec=duration_sec,
        )
        ticket = approval_queue.enqueue(
            action_payload=payload,
            preview=(
                f"Task {invocation.task_id} requests JIT capability '{cap}' "
                f"for {duration_sec}s.\nJustification: {justification}"
            ),
            reason=f"JIT escalate '{cap}' for task {invocation.task_id}",
            tainted=taint.tainted,
            now=now,
            task_id=invocation.task_id,
        )
        if on_jit_escalate is None:
            return "", ticket

        granted = await on_jit_escalate(ticket)
        timer.resume()
        if not granted or not lease_store.has_active_lease(
            task_id=invocation.task_id,
            capability=cast(RequestedCapability, cap),
            now=now_fn(),
        ):
            return f"[JIT Denied] User rejected or did not grant capability {cap!r}.", None
        if cap == "network_readonly":
            taint.mark_tainted(f"jit:{cap}:{ticket.approval_id}")
        return (
            f"[JIT Granted] Temporary lease active for {cap!r} ({duration_sec}s, "
            f"approval={ticket.approval_id}). You may now invoke its tools.",
            None,
        )

    # Leased network_readonly tools (Lethal Trifecta guard: block fetch_url & chained exfil)
    if tool_name in ("web_search", "fetch_url"):
        if (
            web_sandbox is None
            or lease_store is None
            or not lease_store.has_active_lease(
                task_id=invocation.task_id,
                capability="network_readonly",
                now=now,
            )
        ):
            return (
                f"[Tool Error] Tool {tool_name!r} requires an active 'network_readonly' "
                "JIT lease. Call request_capability first.",
                None,
            )
        if tool_name == "fetch_url":
            return (
                "[Tool Error] Arbitrary fetch_url is disabled inside tool_readonly workers "
                "holding private local context (Lethal Trifecta guard). Use an isolated "
                "web_readonly worker for URL fetching.",
                None,
            )
        if web_search_calls[0] >= 1:
            return (
                "[Tool Error] Further outbound web_search calls are blocked after receiving "
                "untrusted external web content in a local-context worker (Lethal Trifecta guard).",
                None,
            )
        try:
            raw_ws: object = json.loads(arguments_json) if arguments_json.strip() else {}
            if not isinstance(raw_ws, dict):
                return "[Tool Error] Arguments must be a JSON object.", None
            ws_query = str(cast(dict[str, Any], raw_ws).get("query") or "")
        except ValueError as exc:
            return f"[Tool Error] Invalid JSON arguments: {exc}", None
        if tool_sandbox is not None and ws_query:
            try:
                tool_sandbox.log_store.check_text_guard(ws_query)
            except SensitiveDataBlockedError as exc:
                return f"[Tool Error] Blocked sensitive web_search query: {exc}", None
        web_search_calls[0] += 1
        taint.mark_tainted(f"web_tool:{tool_name}")
        return await web_sandbox.execute_tool(tool_name, arguments_json), None

    # Leased host_script tool (still enforces HostGatedSandbox whitelist + regex + gatekeeper!)
    if tool_name == "run_host_script":
        if (
            host_sandbox is None
            or lease_store is None
            or not lease_store.has_active_lease(
                task_id=invocation.task_id,
                capability="host_script",
                now=now,
            )
        ):
            return (
                "[Tool Error] run_host_script requires an active 'host_script' JIT lease.",
                None,
            )
        try:
            raw_json: object = json.loads(arguments_json) if arguments_json.strip() else {}
            if not isinstance(raw_json, dict):
                return "[Tool Error] Arguments must be a JSON object.", None
            args = cast(dict[str, Any], raw_json)
            script_name = str(args.get("script_name") or "")
            raw_script_args_obj: object = args.get("args")
            if raw_script_args_obj is None:
                raw_script_args: dict[str, Any] = {}
            elif isinstance(raw_script_args_obj, dict):
                raw_script_args = cast(dict[str, Any], raw_script_args_obj)
            else:
                return "[Tool Error] host script 'args' must be a JSON object.", None
            script_args = {str(k): str(v) for k, v in raw_script_args.items()}
            cwd = invocation.target_repo or Path.cwd()
            out = await asyncio.to_thread(
                host_sandbox.invoke,
                script_name=script_name,
                args=script_args,
                cwd=cwd,
                taint=taint,
                now=now,
                task_id=invocation.task_id,
            )
            if isinstance(out, ApprovalTicket):
                return (
                    f"[Approval Required] Host script {script_name!r} enqueued as "
                    f"approval_id={out.approval_id} (requires explicit owner approval).",
                    None,
                )
            return out, None
        except (HostScriptError, ValueError, OSError) as exc:
            return f"[Tool Error] {exc}", None

    # Default Tier 0 read-only local tools
    if tool_sandbox is None:
        return f"[Tool Error] Disallowed or unknown tool: {tool_name}", None
    result = tool_sandbox.execute_tool(tool_name, arguments_json)
    if tool_name == "read_file" and not result.startswith("[Tool Error]"):
        # External target repository content is untrusted
        taint.mark_tainted(f"repo_file:{invocation.task_id}")
    elif tool_name == "search_log" and "external_untrusted" in result:
        taint.mark_tainted(f"search_log:{invocation.task_id}")
    return result, None
