"""Thin native-async wire adapters for OpenAI-compat, Ollama, Anthropic, and Gemini."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
import weakref
from collections.abc import Callable
from typing import Any, Protocol, TypeVar, cast

import httpx
from pydantic import BaseModel, ValidationError

from praxis.errors import LLMProjectionError
from praxis.llm.client import (
    ChatTurnResult,
    LLMResult,
    LLMUsage,
    ToolCall,
    _extract_json_candidate,  # pyright: ignore[reportPrivateUsage]
)
from praxis.schemas.model import ModelProfile, ModelProviderKind

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_MAX_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_ERROR_BYTES = 16_384
_GEMINI_STRIPPED_SCHEMA_KEYS = frozenset(
    {"additionalProperties", "$schema", "$defs", "title", "default"}
)


class ModelAdapter(Protocol):
    """Provider-specific thin HTTP wire adapter."""

    async def chat_turn(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult: ...

    async def complete_json(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]: ...


def _new_tool_call_id(prefix: str, idx: int) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}_{idx}"


def _scrub_secret(text: str, api_key: str | None) -> str:
    if api_key and len(api_key) >= 6:
        return text.replace(api_key, "[REDACTED]")
    return text


_POOLED_CLIENTS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[bool, float, int], httpx.AsyncClient]
] = weakref.WeakKeyDictionary()


def _build_httpx_client(profile: ModelProfile) -> httpx.AsyncClient:
    """Create a hardened httpx.AsyncClient respecting local privacy and redirect boundaries."""
    timeout = httpx.Timeout(
        connect=min(10.0, profile.timeout_sec),
        read=profile.timeout_sec,
        write=min(30.0, profile.timeout_sec),
        pool=10.0,
    )
    limits = httpx.Limits(
        max_connections=20,
        max_keepalive_connections=10,
        keepalive_expiry=60.0,
    )
    # Local endpoints MUST NEVER route through system HTTP(S)_PROXY or ~/.netrc
    return httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        trust_env=not profile.is_local(),
        follow_redirects=False,
    )


def _get_pooled_httpx_client(profile: ModelProfile) -> httpx.AsyncClient:
    """Reuse loop-scoped Keep-Alive httpx.AsyncClient to eliminate per-turn DNS/TCP/TLS latency."""
    loop = asyncio.get_running_loop()
    bucket = _POOLED_CLIENTS.get(loop)
    if bucket is None:
        bucket = {}
        _POOLED_CLIENTS[loop] = bucket
    key = (not profile.is_local(), float(profile.timeout_sec), id(httpx.AsyncClient))
    existing = bucket.get(key)
    if existing is not None and not existing.is_closed:
        return existing
    client = _build_httpx_client(profile)
    bucket[key] = client
    return client


def _merge_extra_body(body: dict[str, Any], profile: ModelProfile) -> dict[str, Any]:
    """Merge non-reserved ModelProfile.extra_body fields (e.g. MiMo thinking disabled)."""
    if not profile.extra_body:
        return body
    merged = dict(body)
    for k, v in profile.extra_body.items():
        if k not in merged:
            merged[k] = v
    return merged


async def _read_bounded_bytes(resp: httpx.Response, *, max_bytes: int) -> bytes:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise LLMProjectionError(
                f"LLM HTTP response exceeded safety limit ({max_bytes} bytes)."
            )
    return bytes(buf)


async def _read_error_excerpt(resp: httpx.Response, api_key: str | None) -> str:
    buf = bytearray()
    try:
        async for chunk in resp.aiter_bytes():
            buf.extend(chunk)
            if len(buf) >= _MAX_ERROR_BYTES:
                break
    except httpx.HTTPError:
        pass
    text = bytes(buf[:_MAX_ERROR_BYTES]).decode("utf-8", errors="replace").strip()[:500]
    return _scrub_secret(text, api_key)


async def _post_json_with_retry(
    *,
    profile: ModelProfile,
    api_key: str | None,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    t0 = time.perf_counter()
    last_err: Exception | None = None
    attempts = profile.max_retries + 1
    for attempt in range(attempts):
        try:
            client = _get_pooled_httpx_client(profile)
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code >= 400:
                    detail = await _read_error_excerpt(resp, api_key)
                    last_err = LLMProjectionError(
                        f"LLM HTTP {resp.status_code} ({url}): {detail or resp.reason_phrase}"
                    )
                    if resp.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                        await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                        continue
                    raise last_err
                raw_bytes = await _read_bounded_bytes(resp, max_bytes=_MAX_RESPONSE_BYTES)
                payload: dict[str, Any] = json.loads(raw_bytes.decode("utf-8"))
            return payload, int((time.perf_counter() - t0) * 1000)
        except LLMProjectionError:
            raise
        except httpx.HTTPError as exc:
            safe_exc = _scrub_secret(str(exc), api_key)
            last_err = LLMProjectionError(f"LLM HTTP request failed ({url}): {safe_exc}")
            if attempt + 1 < attempts:
                await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                continue
            raise last_err from exc
        except (ValueError, OSError) as exc:
            safe_exc = _scrub_secret(str(exc), api_key)
            raise LLMProjectionError(f"LLM client error ({url}): {safe_exc}") from exc
    raise last_err or LLMProjectionError(f"LLM request failed ({url}).")


def _build_json_system_prompt(system_prompt: str, response_model: type[BaseModel]) -> str:
    schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    return (
        f"{system_prompt}\n\n"
        "You MUST reply with a single valid JSON object strictly conforming to this "
        f"JSON Schema (no extra keys, no markdown prose):\n{schema_json}"
    )


async def _run_json_repair_loop[ModelT: BaseModel](
    *,
    profile: ModelProfile,
    response_model: type[ModelT],
    invoke_once: Callable[[list[dict[str, Any]]], Any],
    initial_messages: list[dict[str, Any]],
) -> LLMResult[ModelT]:
    messages = list(initial_messages)
    acc_prompt = 0
    acc_completion = 0
    acc_latency = 0
    last_err: Exception | None = None

    for attempt in range(profile.max_retries + 1):
        raw_content, usage = await invoke_once(messages)
        acc_prompt += usage.prompt_tokens
        acc_completion += usage.completion_tokens
        acc_latency += usage.latency_ms
        candidate = _extract_json_candidate(raw_content)
        try:
            parsed = response_model.model_validate_json(candidate)
            return LLMResult(
                parsed=parsed,
                raw_text=raw_content,
                usage=LLMUsage(
                    prompt_tokens=acc_prompt,
                    completion_tokens=acc_completion,
                    latency_ms=acc_latency,
                ),
            )
        except ValidationError as exc:
            last_err = exc
            if attempt >= profile.max_retries:
                break
            messages.append({"role": "assistant", "content": raw_content or "(empty)"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed Pydantic validation:\n"
                        f"{exc}\n\n"
                        "Return ONLY a corrected JSON object matching the required schema."
                    ),
                }
            )
    raise LLMProjectionError(
        f"Model {profile.model!r} failed schema {response_model.__name__} "
        f"after {profile.max_retries + 1} attempts: {last_err}"
    )


# ---------------------------------------------------------------------------
# 1. OpenAI-Compatible Adapter (OpenAI / MiMo / DeepSeek / OpenRouter / LM Studio / vLLM)
# ---------------------------------------------------------------------------


class OpenAICompatAdapter:
    """Thin adapter for any OpenAI `/chat/completions` compatible cloud or local server."""

    @staticmethod
    def _headers(profile: ModelProfile, api_key: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **profile.extra_headers}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _endpoint(profile: ModelProfile) -> str:
        return f"{profile.base_url.rstrip('/')}/chat/completions"

    @staticmethod
    def _parse_usage(payload: dict[str, Any], latency_ms: int) -> LLMUsage:
        usage_raw = cast(dict[str, Any], payload.get("usage") or {})
        return LLMUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
            completion_tokens=int(usage_raw.get("completion_tokens") or 0),
            latency_ms=latency_ms,
        )

    async def complete_json(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        sys_text = _build_json_system_prompt(system_prompt, response_model)

        async def _invoke(msgs: list[dict[str, Any]]) -> tuple[str, LLMUsage]:
            body: dict[str, Any] = {
                "model": profile.model,
                "messages": msgs,
                "temperature": temperature,
                profile.max_tokens_param: profile.max_output_tokens,
            }
            if profile.json_mode == "json_schema":
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": True,
                        "schema": response_model.model_json_schema(),
                    },
                }
            elif profile.json_mode == "json_object":
                body["response_format"] = {"type": "json_object"}
            body = _merge_extra_body(body, profile)
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile),
                headers=self._headers(profile, api_key),
                body=body,
            )
            choices = cast(list[dict[str, Any]], payload.get("choices") or [])
            if not choices:
                raise LLMProjectionError("LLM returned empty choices.")
            msg = cast(dict[str, Any], choices[0].get("message") or {})
            content = str(msg.get("content") or "")
            return content, self._parse_usage(payload, latency_ms)

        return await _run_json_repair_loop(
            profile=profile,
            response_model=response_model,
            invoke_once=_invoke,
            initial_messages=[
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_prompt},
            ],
        )

    async def chat_turn(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        use_stream = bool(
            profile.supports_streaming
            and (on_text_delta is not None or on_reasoning_delta is not None)
        )
        body: dict[str, Any] = {
            "model": profile.model,
            "messages": messages,
            "temperature": temperature,
            profile.max_tokens_param: profile.max_output_tokens,
        }
        if tools and profile.supports_tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body = _merge_extra_body(body, profile)

        if not use_stream:
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile),
                headers=self._headers(profile, api_key),
                body=body,
            )
            choices = cast(list[dict[str, Any]], payload.get("choices") or [])
            if not choices:
                raise LLMProjectionError("LLM chat_turn returned empty choices.")
            msg = cast(dict[str, Any], choices[0].get("message") or {})
            text = str(msg.get("content") or "")
            if text and on_text_delta is not None:
                on_text_delta(text)
            reasoning = str(msg.get("reasoning_content") or "")
            if reasoning and on_reasoning_delta is not None:
                on_reasoning_delta(reasoning)
            tcs: list[ToolCall] = []
            for tc_raw in cast(list[dict[str, Any]], msg.get("tool_calls") or []):
                fn = cast(dict[str, Any], tc_raw.get("function") or {})
                name = str(fn.get("name") or "")
                if not name:
                    continue
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    args_json = json.dumps(raw_args, ensure_ascii=False)
                else:
                    args_json = str(raw_args or "{}")
                tcs.append(
                    ToolCall(
                        id=str(tc_raw.get("id") or _new_tool_call_id("oa", len(tcs))),
                        name=name,
                        arguments_json=args_json,
                    )
                )
            return ChatTurnResult(
                content=text,
                tool_calls=tcs,
                usage=self._parse_usage(payload, latency_ms),
            )

        stream_body = dict(body)
        stream_body["stream"] = True
        stream_body["stream_options"] = {"include_usage": True}
        include_usage_enabled = True
        attempts = profile.max_retries + 1
        t0 = time.perf_counter()

        for attempt in range(attempts):
            content_parts: list[str] = []
            tc_acc: dict[int, dict[str, str]] = {}
            prompt_tokens = 0
            completion_tokens = 0
            emitted_any = False
            saw_done = False
            saw_finish_reason = False
            try:
                client = _get_pooled_httpx_client(profile)
                async with client.stream(
                    "POST",
                    self._endpoint(profile),
                    headers=self._headers(profile, api_key),
                    json=stream_body,
                ) as resp:
                    if resp.status_code >= 400:
                        err_text = await _read_error_excerpt(resp, api_key)
                        # Some OpenAI-compat servers reject `stream_options` with 400/422
                        if resp.status_code in (400, 422) and include_usage_enabled:
                            stream_body.pop("stream_options", None)
                            include_usage_enabled = False
                            continue
                        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                            await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                            continue
                        raise LLMProjectionError(
                            f"LLM streaming HTTP {resp.status_code} ({self._endpoint(profile)}): "
                            f"{err_text or resp.reason_phrase}"
                        )
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or line.startswith(":") or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            saw_done = True
                            break
                        try:
                            chunk: dict[str, Any] = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            err_msg = _scrub_secret(str(chunk["error"])[:300], api_key)
                            raise LLMProjectionError(f"LLM stream error: {err_msg}")
                        usage_c = cast(dict[str, Any] | None, chunk.get("usage"))
                        if usage_c:
                            prompt_tokens = int(usage_c.get("prompt_tokens") or prompt_tokens)
                            completion_tokens = int(
                                usage_c.get("completion_tokens") or completion_tokens
                            )
                        choices_c = cast(list[dict[str, Any]], chunk.get("choices") or [])
                        if not choices_c:
                            continue
                        if choices_c[0].get("finish_reason"):
                            saw_finish_reason = True
                        delta = cast(dict[str, Any], choices_c[0].get("delta") or {})
                        r_delta = delta.get("reasoning_content")
                        if isinstance(r_delta, str) and r_delta:
                            emitted_any = True
                            if on_reasoning_delta is not None:
                                on_reasoning_delta(r_delta)
                        c_delta = delta.get("content")
                        if isinstance(c_delta, str) and c_delta:
                            emitted_any = True
                            content_parts.append(c_delta)
                            if on_text_delta is not None:
                                on_text_delta(c_delta)
                        for tc_d in cast(list[dict[str, Any]], delta.get("tool_calls") or []):
                            tc_id = str(tc_d.get("id") or "")
                            if "index" in tc_d and tc_d["index"] is not None:
                                idx = int(tc_d["index"])
                            elif tc_id and tc_acc:
                                existing = next(
                                    (k for k, v in tc_acc.items() if v["id"] == tc_id),
                                    None,
                                )
                                idx = existing if existing is not None else max(tc_acc) + 1
                            else:
                                idx = 0
                            slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc_id:
                                slot["id"] = tc_id
                            fn_d = cast(dict[str, Any], tc_d.get("function") or {})
                            if fn_d.get("name"):
                                slot["name"] += str(fn_d["name"])
                            if fn_d.get("arguments") is not None:
                                arg_val = fn_d["arguments"]
                                if isinstance(arg_val, dict):
                                    slot["arguments"] += json.dumps(arg_val, ensure_ascii=False)
                                else:
                                    slot["arguments"] += str(arg_val)
            except LLMProjectionError:
                raise
            except httpx.HTTPError as exc:
                safe_exc = _scrub_secret(str(exc), api_key)
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError(f"LLM streaming request failed: {safe_exc}") from exc

            if not (saw_done or saw_finish_reason):
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError(
                    "LLM stream terminated unexpectedly before completion marker."
                )

            latency_ms = int((time.perf_counter() - t0) * 1000)
            tool_calls = [
                ToolCall(
                    id=slot["id"] or _new_tool_call_id("oa", idx),
                    name=slot["name"],
                    arguments_json=slot["arguments"] or "{}",
                )
                for idx, slot in sorted(tc_acc.items())
                if slot["name"]
            ]
            return ChatTurnResult(
                content="".join(content_parts),
                tool_calls=tool_calls,
                usage=LLMUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=latency_ms,
                ),
            )
        raise LLMProjectionError("LLM streaming request exhausted retries.")


# ---------------------------------------------------------------------------
# 2. Ollama Native Adapter (`POST /api/chat`, zero API key, local-first)
# ---------------------------------------------------------------------------


class OllamaAdapter:
    """Thin native adapter for Ollama `/api/chat` (NDJSON streaming, zero API key required)."""

    @staticmethod
    def _endpoint(profile: ModelProfile) -> str:
        return f"{profile.base_url.rstrip('/')}/api/chat"

    @staticmethod
    def _headers(profile: ModelProfile, api_key: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **profile.extra_headers}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _translate_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        call_name_by_id: dict[str, str] = {}
        for m in messages:
            role = str(m.get("role") or "user")
            content = str(m.get("content") or "")
            item: dict[str, Any] = {"role": role, "content": content}
            if role == "assistant" and m.get("tool_calls"):
                ol_tcs: list[dict[str, Any]] = []
                for tc in cast(list[dict[str, Any]], m["tool_calls"]):
                    fn = cast(dict[str, Any], tc.get("function") or {})
                    name = str(fn.get("name") or "")
                    cid = str(tc.get("id") or "")
                    if cid and name:
                        call_name_by_id[cid] = name
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            parsed_args = {}
                    else:
                        parsed_args = raw_args
                    safe_args: dict[str, Any] = (
                        cast(dict[str, Any], parsed_args) if isinstance(parsed_args, dict) else {}
                    )
                    ol_tcs.append({"function": {"name": name, "arguments": safe_args}})
                item["tool_calls"] = ol_tcs
            elif role == "tool":
                cid = str(m.get("tool_call_id") or "")
                tname = str(m.get("name") or call_name_by_id.get(cid, ""))
                if tname:
                    item["tool_name"] = tname
            out.append(item)
        return out

    async def complete_json(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        sys_text = _build_json_system_prompt(system_prompt, response_model)

        async def _invoke(msgs: list[dict[str, Any]]) -> tuple[str, LLMUsage]:
            body: dict[str, Any] = {
                "model": profile.model,
                "messages": self._translate_messages(msgs),
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": profile.max_output_tokens,
                    "num_ctx": profile.context_window_tokens,
                },
            }
            if profile.json_mode == "json_schema":
                body["format"] = response_model.model_json_schema()
            elif profile.json_mode == "json_object":
                body["format"] = "json"
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile),
                headers=self._headers(profile, api_key),
                body=body,
            )
            if payload.get("error"):
                raise LLMProjectionError(
                    f"Ollama error: {_scrub_secret(str(payload['error'])[:300], api_key)}"
                )
            msg = cast(dict[str, Any], payload.get("message") or {})
            content = str(msg.get("content") or "")
            usage = LLMUsage(
                prompt_tokens=int(payload.get("prompt_eval_count") or 0),
                completion_tokens=int(payload.get("eval_count") or 0),
                latency_ms=latency_ms,
            )
            return content, usage

        return await _run_json_repair_loop(
            profile=profile,
            response_model=response_model,
            invoke_once=_invoke,
            initial_messages=[
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_prompt},
            ],
        )

    async def chat_turn(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        use_stream = bool(
            profile.supports_streaming
            and (on_text_delta is not None or on_reasoning_delta is not None)
        )
        body: dict[str, Any] = {
            "model": profile.model,
            "messages": self._translate_messages(messages),
            "stream": use_stream,
            "options": {
                "temperature": temperature,
                "num_predict": profile.max_output_tokens,
                "num_ctx": profile.context_window_tokens,
            },
        }
        if tools and profile.supports_tools:
            body["tools"] = tools

        if not use_stream:
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile),
                headers=self._headers(profile, api_key),
                body=body,
            )
            if payload.get("error"):
                raise LLMProjectionError(
                    f"Ollama error: {_scrub_secret(str(payload['error'])[:300], api_key)}"
                )
            msg = cast(dict[str, Any], payload.get("message") or {})
            text = str(msg.get("content") or "")
            thinking = str(msg.get("thinking") or "")
            if text and on_text_delta is not None:
                on_text_delta(text)
            if thinking and on_reasoning_delta is not None:
                on_reasoning_delta(thinking)
            tcs = self._extract_ollama_tool_calls(msg)
            return ChatTurnResult(
                content=text,
                tool_calls=tcs,
                usage=LLMUsage(
                    prompt_tokens=int(payload.get("prompt_eval_count") or 0),
                    completion_tokens=int(payload.get("eval_count") or 0),
                    latency_ms=latency_ms,
                ),
            )

        attempts = profile.max_retries + 1
        t0 = time.perf_counter()
        for attempt in range(attempts):
            content_parts: list[str] = []
            tcs_acc: list[ToolCall] = []
            prompt_tokens = 0
            completion_tokens = 0
            emitted_any = False
            saw_done = False
            try:
                async with (
                    _build_httpx_client(profile) as client,
                    client.stream(
                        "POST",
                        self._endpoint(profile),
                        headers=self._headers(profile, api_key),
                        json=body,
                    ) as resp,
                ):
                    if resp.status_code >= 400:
                        err_text = await _read_error_excerpt(resp, api_key)
                        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                            await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                            continue
                        raise LLMProjectionError(
                            f"Ollama HTTP {resp.status_code} ({self._endpoint(profile)}): "
                            f"{err_text or resp.reason_phrase}"
                        )
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            chunk: dict[str, Any] = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            err_s = _scrub_secret(str(chunk["error"])[:300], api_key)
                            raise LLMProjectionError(f"Ollama stream error: {err_s}")
                        msg_c = cast(dict[str, Any], chunk.get("message") or {})
                        th = msg_c.get("thinking")
                        if isinstance(th, str) and th:
                            emitted_any = True
                            if on_reasoning_delta is not None:
                                on_reasoning_delta(th)
                        ct = msg_c.get("content")
                        if isinstance(ct, str) and ct:
                            emitted_any = True
                            content_parts.append(ct)
                            if on_text_delta is not None:
                                on_text_delta(ct)
                        tcs_acc.extend(self._extract_ollama_tool_calls(msg_c, offset=len(tcs_acc)))
                        if chunk.get("done"):
                            saw_done = True
                            prompt_tokens = int(chunk.get("prompt_eval_count") or prompt_tokens)
                            completion_tokens = int(chunk.get("eval_count") or completion_tokens)
                            break
            except LLMProjectionError:
                raise
            except httpx.HTTPError as exc:
                safe_exc = _scrub_secret(str(exc), api_key)
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError(f"Ollama streaming request failed: {safe_exc}") from exc

            if not saw_done:
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError("Ollama stream terminated unexpectedly before done=true.")

            return ChatTurnResult(
                content="".join(content_parts),
                tool_calls=tcs_acc,
                usage=LLMUsage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                ),
            )
        raise LLMProjectionError("Ollama streaming request exhausted retries.")

    @staticmethod
    def _extract_ollama_tool_calls(msg: dict[str, Any], offset: int = 0) -> list[ToolCall]:
        out: list[ToolCall] = []
        for idx, tc_raw in enumerate(cast(list[dict[str, Any]], msg.get("tool_calls") or [])):
            fn = cast(dict[str, Any], tc_raw.get("function") or {})
            name = str(fn.get("name") or "")
            if not name:
                continue
            args = fn.get("arguments", {})
            args_json = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            out.append(
                ToolCall(
                    id=_new_tool_call_id("ollama", offset + idx),
                    name=name,
                    arguments_json=args_json,
                )
            )
        return out


# ---------------------------------------------------------------------------
# 3. Anthropic Messages Adapter (`POST /v1/messages`)
# ---------------------------------------------------------------------------


class AnthropicAdapter:
    """Thin native adapter for Anthropic Messages API (`/v1/messages`)."""

    @staticmethod
    def _endpoint(profile: ModelProfile) -> str:
        base = profile.base_url.rstrip("/")
        return f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"

    @staticmethod
    def _headers(profile: ModelProfile, api_key: str | None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            **profile.extra_headers,
        }
        if api_key:
            headers["x-api-key"] = api_key
        return headers

    @staticmethod
    def _translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tool in tools:
            fn = cast(dict[str, Any], tool.get("function") or {})
            out.append(
                {
                    "name": str(fn.get("name") or ""),
                    "description": str(fn.get("description") or ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        return out

    @staticmethod
    def _append_coalesced(
        out: list[dict[str, Any]],
        *,
        role: str,
        blocks: list[dict[str, Any]],
    ) -> None:
        if not blocks:
            blocks = [{"type": "text", "text": "(empty)"}]
        if out and out[-1]["role"] == role:
            existing = cast(list[dict[str, Any]], out[-1]["content"])
            existing.extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    @classmethod
    def _translate_messages(
        cls, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_chunks: list[str] = []
        out: list[dict[str, Any]] = []
        for m in messages:
            role = str(m.get("role") or "user")
            content = str(m.get("content") or "")
            if role == "system":
                if content.strip():
                    system_chunks.append(content)
                continue
            if role == "tool":
                cls._append_coalesced(
                    out,
                    role="user",
                    blocks=[
                        {
                            "type": "tool_result",
                            "tool_use_id": str(m.get("tool_call_id") or "call_0"),
                            "content": content or "(empty)",
                        }
                    ],
                )
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if content.strip():
                    blocks.append({"type": "text", "text": content})
                for tc in cast(list[dict[str, Any]], m.get("tool_calls") or []):
                    fn = cast(dict[str, Any], tc.get("function") or {})
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_in = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        parsed_in = {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(tc.get("id") or _new_tool_call_id("anth", len(blocks))),
                            "name": str(fn.get("name") or ""),
                            "input": parsed_in if isinstance(parsed_in, dict) else {},
                        }
                    )
                cls._append_coalesced(out, role="assistant", blocks=blocks)
                continue
            cls._append_coalesced(
                out,
                role="user",
                blocks=[{"type": "text", "text": content or "(empty)"}],
            )
        return "\n\n".join(system_chunks), out

    async def complete_json(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        sys_text = _build_json_system_prompt(system_prompt, response_model)

        async def _invoke(msgs: list[dict[str, Any]]) -> tuple[str, LLMUsage]:
            sys_str, anth_msgs = self._translate_messages(msgs)
            body: dict[str, Any] = {
                "model": profile.model,
                "max_tokens": profile.max_output_tokens,
                "temperature": temperature,
                "messages": anth_msgs,
            }
            if sys_str:
                body["system"] = sys_str
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile),
                headers=self._headers(profile, api_key),
                body=body,
            )
            text_parts = [
                str(b.get("text") or "")
                for b in cast(list[dict[str, Any]], payload.get("content") or [])
                if b.get("type") == "text"
            ]
            usage_raw = cast(dict[str, Any], payload.get("usage") or {})
            usage = LLMUsage(
                prompt_tokens=int(usage_raw.get("input_tokens") or 0),
                completion_tokens=int(usage_raw.get("output_tokens") or 0),
                latency_ms=latency_ms,
            )
            return "".join(text_parts), usage

        return await _run_json_repair_loop(
            profile=profile,
            response_model=response_model,
            invoke_once=_invoke,
            initial_messages=[
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_prompt},
            ],
        )

    async def chat_turn(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        sys_str, anth_msgs = self._translate_messages(messages)
        use_stream = bool(
            profile.supports_streaming
            and (on_text_delta is not None or on_reasoning_delta is not None)
        )
        body: dict[str, Any] = {
            "model": profile.model,
            "max_tokens": profile.max_output_tokens,
            "temperature": temperature,
            "messages": anth_msgs,
        }
        if sys_str:
            body["system"] = sys_str
        if tools and profile.supports_tools:
            body["tools"] = self._translate_tools(tools)

        if not use_stream:
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile),
                headers=self._headers(profile, api_key),
                body=body,
            )
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            tcs: list[ToolCall] = []
            for blk in cast(list[dict[str, Any]], payload.get("content") or []):
                btype = blk.get("type")
                if btype == "text":
                    text_parts.append(str(blk.get("text") or ""))
                elif btype == "thinking":
                    reasoning_parts.append(str(blk.get("thinking") or ""))
                elif btype == "tool_use":
                    tcs.append(
                        ToolCall(
                            id=str(blk.get("id") or _new_tool_call_id("anth", len(tcs))),
                            name=str(blk.get("name") or ""),
                            arguments_json=json.dumps(
                                blk.get("input") or {}, ensure_ascii=False
                            ),
                        )
                    )
            text = "".join(text_parts)
            reasoning = "".join(reasoning_parts)
            if text and on_text_delta is not None:
                on_text_delta(text)
            if reasoning and on_reasoning_delta is not None:
                on_reasoning_delta(reasoning)
            usage_raw = cast(dict[str, Any], payload.get("usage") or {})
            return ChatTurnResult(
                content=text,
                tool_calls=tcs,
                usage=LLMUsage(
                    prompt_tokens=int(usage_raw.get("input_tokens") or 0),
                    completion_tokens=int(usage_raw.get("output_tokens") or 0),
                    latency_ms=latency_ms,
                ),
            )

        body["stream"] = True
        attempts = profile.max_retries + 1
        t0 = time.perf_counter()
        for attempt in range(attempts):
            text_parts_s: list[str] = []
            tc_acc: dict[int, dict[str, str]] = {}
            in_toks = 0
            out_toks = 0
            emitted_any = False
            saw_stop = False
            try:
                async with (
                    _build_httpx_client(profile) as client,
                    client.stream(
                        "POST",
                        self._endpoint(profile),
                        headers=self._headers(profile, api_key),
                        json=body,
                    ) as resp,
                ):
                    if resp.status_code >= 400:
                        err_text = await _read_error_excerpt(resp, api_key)
                        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                            await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                            continue
                        raise LLMProjectionError(
                            f"Anthropic HTTP {resp.status_code}: {err_text or resp.reason_phrase}"
                        )
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            ev_obj: dict[str, Any] = json.loads(line[5:].strip())
                        except json.JSONDecodeError:
                            continue
                        etype = ev_obj.get("type")
                        if etype == "error":
                            err_s = _scrub_secret(str(ev_obj.get("error") or ev_obj)[:300], api_key)
                            raise LLMProjectionError(f"Anthropic stream error: {err_s}")
                        if etype == "message_stop":
                            saw_stop = True
                            break
                        if etype == "message_start":
                            u = cast(
                                dict[str, Any],
                                cast(dict[str, Any], ev_obj.get("message") or {}).get("usage")
                                or {},
                            )
                            in_toks = int(u.get("input_tokens") or in_toks)
                        elif etype == "message_delta":
                            u = cast(dict[str, Any], ev_obj.get("usage") or {})
                            out_toks = int(u.get("output_tokens") or out_toks)
                        elif etype == "content_block_start":
                            idx = int(ev_obj.get("index") or 0)
                            cb = cast(dict[str, Any], ev_obj.get("content_block") or {})
                            if cb.get("type") == "tool_use":
                                tc_acc[idx] = {
                                    "id": str(cb.get("id") or _new_tool_call_id("anth", idx)),
                                    "name": str(cb.get("name") or ""),
                                    "arguments": "",
                                }
                        elif etype == "content_block_delta":
                            idx = int(ev_obj.get("index") or 0)
                            delta = cast(dict[str, Any], ev_obj.get("delta") or {})
                            dtype = delta.get("type")
                            if dtype == "text_delta":
                                t_d = str(delta.get("text") or "")
                                if t_d:
                                    emitted_any = True
                                    text_parts_s.append(t_d)
                                    if on_text_delta is not None:
                                        on_text_delta(t_d)
                            elif dtype == "thinking_delta":
                                r_d = str(delta.get("thinking") or "")
                                if r_d:
                                    emitted_any = True
                                    if on_reasoning_delta is not None:
                                        on_reasoning_delta(r_d)
                            elif dtype == "input_json_delta" and idx in tc_acc:
                                tc_acc[idx]["arguments"] += str(delta.get("partial_json") or "")
            except LLMProjectionError:
                raise
            except httpx.HTTPError as exc:
                safe_exc = _scrub_secret(str(exc), api_key)
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError(f"Anthropic streaming failed: {safe_exc}") from exc

            if not saw_stop:
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError(
                    "Anthropic stream terminated unexpectedly before message_stop."
                )

            tcs_s = [
                ToolCall(
                    id=slot["id"],
                    name=slot["name"],
                    arguments_json=slot["arguments"] or "{}",
                )
                for _idx, slot in sorted(tc_acc.items())
                if slot["name"]
            ]
            return ChatTurnResult(
                content="".join(text_parts_s),
                tool_calls=tcs_s,
                usage=LLMUsage(
                    prompt_tokens=in_toks,
                    completion_tokens=out_toks,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                ),
            )
        raise LLMProjectionError("Anthropic streaming request exhausted retries.")


# ---------------------------------------------------------------------------
# 4. Google Gemini Native Adapter (`generateContent`, API key in header only)
# ---------------------------------------------------------------------------


def _sanitize_gemini_schema(node: Any) -> Any:
    """Recursively strip JSON Schema keywords rejected by Gemini v1beta FunctionDeclaration."""
    if isinstance(node, list):
        return [_sanitize_gemini_schema(item) for item in cast(list[Any], node)]
    if not isinstance(node, dict):
        return node
    src = cast(dict[str, Any], node)
    out: dict[str, Any] = {}
    for k, v in src.items():
        if k in _GEMINI_STRIPPED_SCHEMA_KEYS:
            continue
        if k == "properties" and isinstance(v, dict):
            cleaned_props = {
                pk: _sanitize_gemini_schema(pv)
                for pk, pv in cast(dict[str, Any], v).items()
            }
            if cleaned_props:
                out["properties"] = cleaned_props
            continue
        out[k] = _sanitize_gemini_schema(v)
    return out


class GeminiAdapter:
    """Thin native adapter for Gemini API (header `x-goog-api-key`, never query-string key)."""

    @staticmethod
    def _endpoint(profile: ModelProfile, *, stream: bool = False) -> str:
        method = "streamGenerateContent?alt=sse" if stream else "generateContent"
        model_ref = (
            profile.model if profile.model.startswith("models/") else f"models/{profile.model}"
        )
        return f"{profile.base_url.rstrip('/')}/{model_ref}:{method}"

    @staticmethod
    def _headers(profile: ModelProfile, api_key: str | None) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **profile.extra_headers}
        if api_key:
            headers["x-goog-api-key"] = api_key
        return headers

    @staticmethod
    def _translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        decls: list[dict[str, Any]] = []
        for tool in tools:
            fn = cast(dict[str, Any], tool.get("function") or {})
            raw_params = cast(dict[str, Any], fn.get("parameters") or {})
            cleaned = cast(dict[str, Any], _sanitize_gemini_schema(raw_params))
            decl: dict[str, Any] = {
                "name": str(fn.get("name") or ""),
                "description": str(fn.get("description") or ""),
            }
            if cleaned:
                decl["parameters"] = cleaned
            decls.append(decl)
        return [{"functionDeclarations": decls}]

    @staticmethod
    def _append_coalesced(
        contents: list[dict[str, Any]],
        *,
        role: str,
        parts: list[dict[str, Any]],
    ) -> None:
        if not parts:
            parts = [{"text": "(empty)"}]
        if contents and contents[-1]["role"] == role:
            existing = cast(list[dict[str, Any]], contents[-1]["parts"])
            existing.extend(parts)
        else:
            contents.append({"role": role, "parts": list(parts)})

    @classmethod
    def _translate_messages(
        cls, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_chunks: list[str] = []
        contents: list[dict[str, Any]] = []
        call_name_by_id: dict[str, str] = {}
        for m in messages:
            role = str(m.get("role") or "user")
            content = str(m.get("content") or "")
            if role == "system":
                if content.strip():
                    system_chunks.append(content)
                continue
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                if content.strip():
                    parts.append({"text": content})
                for tc in cast(list[dict[str, Any]], m.get("tool_calls") or []):
                    fn = cast(dict[str, Any], tc.get("function") or {})
                    name = str(fn.get("name") or "")
                    cid = str(tc.get("id") or name)
                    call_name_by_id[cid] = name
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        args_obj = {}
                    safe_args: dict[str, Any] = (
                        cast(dict[str, Any], args_obj) if isinstance(args_obj, dict) else {}
                    )
                    parts.append({"functionCall": {"name": name, "args": safe_args}})
                cls._append_coalesced(contents, role="model", parts=parts)
                continue
            if role == "tool":
                cid = str(m.get("tool_call_id") or "")
                fn_name = str(m.get("name") or call_name_by_id.get(cid, "tool"))
                cls._append_coalesced(
                    contents,
                    role="user",
                    parts=[
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": {"result": content},
                            }
                        }
                    ],
                )
                continue
            cls._append_coalesced(
                contents,
                role="user",
                parts=[{"text": content or "(empty)"}],
            )
        return "\n\n".join(system_chunks), contents

    async def complete_json(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        sys_text = _build_json_system_prompt(system_prompt, response_model)

        async def _invoke(msgs: list[dict[str, Any]]) -> tuple[str, LLMUsage]:
            sys_str, contents = self._translate_messages(msgs)
            gen_cfg: dict[str, Any] = {
                "temperature": temperature,
                "maxOutputTokens": profile.max_output_tokens,
            }
            if profile.json_mode in ("json_object", "json_schema"):
                gen_cfg["responseMimeType"] = "application/json"
            body: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
            if sys_str:
                body["systemInstruction"] = {"parts": [{"text": sys_str}]}
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile, stream=False),
                headers=self._headers(profile, api_key),
                body=body,
            )
            if payload.get("error"):
                err_s = _scrub_secret(str(payload["error"])[:300], api_key)
                raise LLMProjectionError(f"Gemini error: {err_s}")
            text, _thought, _tcs, usage, _fin = self._parse_gemini_payload(payload, latency_ms)
            return text, usage

        return await _run_json_repair_loop(
            profile=profile,
            response_model=response_model,
            invoke_once=_invoke,
            initial_messages=[
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_prompt},
            ],
        )

    async def chat_turn(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        sys_str, contents = self._translate_messages(messages)
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": profile.max_output_tokens,
            },
        }
        if sys_str:
            body["systemInstruction"] = {"parts": [{"text": sys_str}]}
        if tools and profile.supports_tools:
            body["tools"] = self._translate_tools(tools)

        use_stream = bool(
            profile.supports_streaming
            and (on_text_delta is not None or on_reasoning_delta is not None)
        )
        if not use_stream:
            payload, latency_ms = await _post_json_with_retry(
                profile=profile,
                api_key=api_key,
                url=self._endpoint(profile, stream=False),
                headers=self._headers(profile, api_key),
                body=body,
            )
            if payload.get("error"):
                err_s = _scrub_secret(str(payload["error"])[:300], api_key)
                raise LLMProjectionError(f"Gemini error: {err_s}")
            text, thought, tcs, usage, _fin = self._parse_gemini_payload(payload, latency_ms)
            if thought and on_reasoning_delta is not None:
                on_reasoning_delta(thought)
            if text and on_text_delta is not None:
                on_text_delta(text)
            return ChatTurnResult(content=text, tool_calls=tcs, usage=usage)

        attempts = profile.max_retries + 1
        t0 = time.perf_counter()
        for attempt in range(attempts):
            text_parts: list[str] = []
            tcs_acc: list[ToolCall] = []
            p_toks = 0
            c_toks = 0
            emitted_any = False
            saw_finish = False
            try:
                async with (
                    _build_httpx_client(profile) as client,
                    client.stream(
                        "POST",
                        self._endpoint(profile, stream=True),
                        headers=self._headers(profile, api_key),
                        json=body,
                    ) as resp,
                ):
                    if resp.status_code >= 400:
                        err_text = await _read_error_excerpt(resp, api_key)
                        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt + 1 < attempts:
                            await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                            continue
                        raise LLMProjectionError(
                            f"Gemini HTTP {resp.status_code}: {err_text or resp.reason_phrase}"
                        )
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line.startswith("data:"):
                            continue
                        try:
                            chunk: dict[str, Any] = json.loads(line[5:].strip())
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("error"):
                            err_s = _scrub_secret(str(chunk["error"])[:300], api_key)
                            raise LLMProjectionError(f"Gemini stream error: {err_s}")
                        t_c, th_c, tcs_c, u_c, fin = self._parse_gemini_payload(
                            chunk, 0, tc_offset=len(tcs_acc)
                        )
                        if fin:
                            saw_finish = True
                        if th_c:
                            emitted_any = True
                            if on_reasoning_delta is not None:
                                on_reasoning_delta(th_c)
                        if t_c:
                            emitted_any = True
                            text_parts.append(t_c)
                            if on_text_delta is not None:
                                on_text_delta(t_c)
                        tcs_acc.extend(tcs_c)
                        p_toks = u_c.prompt_tokens or p_toks
                        c_toks = u_c.completion_tokens or c_toks
            except LLMProjectionError:
                raise
            except httpx.HTTPError as exc:
                safe_exc = _scrub_secret(str(exc), api_key)
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError(f"Gemini streaming failed: {safe_exc}") from exc

            if not saw_finish and not tcs_acc:
                if not emitted_any and attempt + 1 < attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise LLMProjectionError(
                    "Gemini stream terminated unexpectedly before finishReason."
                )

            return ChatTurnResult(
                content="".join(text_parts),
                tool_calls=tcs_acc,
                usage=LLMUsage(
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                ),
            )
        raise LLMProjectionError("Gemini streaming request exhausted retries.")

    @staticmethod
    def _parse_gemini_payload(
        payload: dict[str, Any],
        latency_ms: int,
        *,
        tc_offset: int = 0,
    ) -> tuple[str, str, list[ToolCall], LLMUsage, bool]:
        cands = cast(list[dict[str, Any]], payload.get("candidates") or [])
        text_parts: list[str] = []
        thought_parts: list[str] = []
        tcs: list[ToolCall] = []
        saw_finish = False
        if cands:
            if cands[0].get("finishReason"):
                saw_finish = True
            content = cast(dict[str, Any], cands[0].get("content") or {})
            for p in cast(list[dict[str, Any]], content.get("parts") or []):
                if isinstance(p.get("text"), str):
                    if p.get("thought") is True:
                        thought_parts.append(str(p["text"]))
                    else:
                        text_parts.append(str(p["text"]))
                fc = p.get("functionCall")
                if isinstance(fc, dict):
                    fc_d = cast(dict[str, Any], fc)
                    name = str(fc_d.get("name") or "")
                    if name:
                        tcs.append(
                            ToolCall(
                                id=_new_tool_call_id("gemini", tc_offset + len(tcs)),
                                name=name,
                                arguments_json=json.dumps(
                                    fc_d.get("args") or {}, ensure_ascii=False
                                ),
                            )
                        )
        meta = cast(dict[str, Any], payload.get("usageMetadata") or {})
        usage = LLMUsage(
            prompt_tokens=int(meta.get("promptTokenCount") or 0),
            completion_tokens=int(meta.get("candidatesTokenCount") or 0),
            latency_ms=latency_ms,
        )
        return "".join(text_parts), "".join(thought_parts), tcs, usage, saw_finish


def default_adapters() -> dict[ModelProviderKind, ModelAdapter]:
    return {
        "openai_compat": OpenAICompatAdapter(),
        "ollama": OllamaAdapter(),
        "anthropic": AnthropicAdapter(),
        "gemini": GeminiAdapter(),
    }
