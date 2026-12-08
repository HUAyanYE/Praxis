"""Thin native-async OpenAI-compatible HTTP client (MiMo / OpenAI / compatible APIs)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from typing import Any, Protocol, TypeVar, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from praxis.config import LLMProviderConfig
from praxis.errors import LLMProjectionError

T = TypeVar("T", bound=BaseModel)

FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


class LLMUsage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0


class LLMResult[ModelT: BaseModel](BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    parsed: ModelT
    raw_text: str
    usage: LLMUsage


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    arguments_json: str


class ChatTurnResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list[ToolCall])
    usage: LLMUsage


class LLMClientProtocol(Protocol):
    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]: ...

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult: ...


def _extract_json_candidate(raw_text: str) -> str:
    """Extract first valid JSON object/array even with trailing prose or nested code blocks."""
    stripped = raw_text.strip()
    decoder = json.JSONDecoder()

    def _try_decode_at(text: str, pos: int) -> str | None:
        try:
            _, end_idx = decoder.raw_decode(text, pos)
            return text[pos:end_idx]
        except ValueError:
            return None

    # 1. Direct decode from start if it begins with { or [
    if stripped.startswith(("{", "[")):
        found = _try_decode_at(stripped, 0)
        if found is not None:
            return found

    # 2. Scan for first valid JSON object/array anywhere (handles ```json fences + nested fences)
    for idx, ch in enumerate(stripped):
        if ch in ("{", "["):
            found = _try_decode_at(stripped, idx)
            if found is not None:
                return found

    match = FENCED_JSON_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class LLMClient:
    """Native-async thin OpenAI-compatible client built directly on httpx.AsyncClient."""

    def __init__(self, config: LLMProviderConfig, api_key: str | None = None) -> None:
        self.config = config
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        key = self._api_key if self._api_key is not None else self.config.resolve_api_key()
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }

    def _endpoint(self) -> str:
        return f"{self.config.base_url.rstrip('/')}/chat/completions"

    async def _post_completion(self, body: dict[str, Any]) -> tuple[dict[str, Any], int]:
        t0 = time.perf_counter()
        last_err: Exception | None = None
        max_attempts = self.config.max_retries + 1
        for attempt in range(max_attempts):
            try:
                async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
                    resp = await client.post(self._endpoint(), headers=self._headers(), json=body)
                    resp.raise_for_status()
                    payload: dict[str, Any] = resp.json()
                latency_ms = int((time.perf_counter() - t0) * 1000)
                return payload, latency_ms
            except httpx.HTTPStatusError as exc:
                detail = exc.response.text.strip()[:500]
                last_err = LLMProjectionError(
                    f"LLM HTTP {exc.response.status_code} ({self._endpoint()}): {detail or exc}"
                )
                if (
                    exc.response.status_code in _RETRYABLE_STATUS_CODES
                    and attempt + 1 < max_attempts
                ):
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise last_err from exc
            except httpx.HTTPError as exc:
                last_err = LLMProjectionError(f"LLM HTTP request failed: {exc}")
                if attempt + 1 < max_attempts:
                    await asyncio.sleep(min(0.4 * (2**attempt), 3.0))
                    continue
                raise last_err from exc
            except (ValueError, ImportError, OSError) as exc:
                raise LLMProjectionError(f"LLM client error: {exc}") from exc
        raise last_err or LLMProjectionError("LLM request failed.")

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
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        temperature: float = 0.0,
    ) -> LLMResult[T]:
        schema_dict = response_model.model_json_schema()
        sys_text = system_prompt
        if self.config.supports_json_schema:
            response_format: dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": schema_dict,
                    "strict": True,
                },
            }
        else:
            response_format = {"type": "json_object"}
            schema_json = json.dumps(schema_dict, ensure_ascii=False)
            sys_text = (
                f"{system_prompt}\n\n"
                "You MUST reply with a single valid JSON object strictly conforming to this "
                f"JSON Schema (no extra keys, no markdown prose):\n{schema_json}"
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user_prompt},
        ]

        last_err: Exception | None = None
        acc_prompt = 0
        acc_completion = 0
        acc_latency = 0
        for attempt in range(self.config.max_retries + 1):
            body: dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": temperature,
                "max_completion_tokens": self.config.max_completion_tokens,
                "response_format": response_format,
            }
            payload, latency_ms = await self._post_completion(body)
            usage = self._parse_usage(payload, latency_ms)
            acc_prompt += usage.prompt_tokens
            acc_completion += usage.completion_tokens
            acc_latency += usage.latency_ms
            choices = cast(list[dict[str, Any]], payload.get("choices") or [])
            if not choices:
                last_err = LLMProjectionError("LLM returned empty choices list.")
                continue
            first_msg = cast(dict[str, Any], choices[0].get("message") or {})
            raw_content = str(first_msg.get("content") or "")
            candidate = _extract_json_candidate(raw_content)
            try:
                parsed = response_model.model_validate_json(candidate)
                total_usage = LLMUsage(
                    prompt_tokens=acc_prompt,
                    completion_tokens=acc_completion,
                    latency_ms=acc_latency,
                )
                return LLMResult(parsed=parsed, raw_text=raw_content, usage=total_usage)
            except ValidationError as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your JSON failed strict schema validation:\n"
                                f"{exc}\n"
                                "Fix every error and return ONLY the corrected valid JSON object."
                            ),
                        }
                    )

        raise LLMProjectionError(
            f"LLM failed to produce valid {response_model.__name__} "
            f"after {self.config.max_retries + 1} attempts: {last_err}"
        ) from last_err

    async def _stream_chat_completion(
        self,
        body: dict[str, Any],
        *,
        on_text_delta: Callable[[str], None] | None,
        on_reasoning_delta: Callable[[str], None] | None,
    ) -> ChatTurnResult:
        t0 = time.perf_counter()
        stream_body: dict[str, Any] = {**body, "stream": True}
        content_chunks: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        usage = LLMUsage()
        saw_done = False
        saw_finish_reason = False

        try:
            async with (
                httpx.AsyncClient(timeout=self.config.timeout_sec) as client,
                client.stream("POST", self._endpoint(), headers=self._headers(), json=stream_body)
                as resp,
            ):
                if resp.status_code >= 400:
                    err_bytes = await resp.aread()
                    detail = err_bytes.decode("utf-8", errors="replace").strip()[:500]
                    raise LLMProjectionError(
                        f"LLM HTTP {resp.status_code} ({self._endpoint()}): {detail}"
                    )
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = cast(dict[str, Any], json.loads(data_str))
                    except ValueError:
                        continue
                    if chunk.get("error"):
                        raise LLMProjectionError(f"LLM SSE stream error: {chunk['error']}")
                    if chunk.get("usage"):
                        latency_ms = int((time.perf_counter() - t0) * 1000)
                        usage = self._parse_usage(chunk, latency_ms)
                    choices = cast(list[dict[str, Any]], chunk.get("choices") or [])
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        saw_finish_reason = True
                    delta = cast(dict[str, Any], choices[0].get("delta") or {})
                    reasoning_piece = delta.get("reasoning_content")
                    if isinstance(reasoning_piece, str) and reasoning_piece and on_reasoning_delta:
                        on_reasoning_delta(reasoning_piece)
                    text_piece = delta.get("content")
                    if isinstance(text_piece, str) and text_piece:
                        content_chunks.append(text_piece)
                        if on_text_delta:
                            on_text_delta(text_piece)
                    raw_tcs = cast(list[dict[str, Any]], delta.get("tool_calls") or [])
                    for raw_tc in raw_tcs:
                        idx = int(raw_tc.get("index", 0) or 0)
                        slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if raw_tc.get("id"):
                            slot["id"] = str(raw_tc["id"])
                        fn = cast(dict[str, Any], raw_tc.get("function") or {})
                        if fn.get("name"):
                            slot["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["arguments"] += str(fn["arguments"])
        except LLMProjectionError:
            raise
        except httpx.HTTPError as exc:
            raise LLMProjectionError(f"LLM SSE stream failed: {exc}") from exc
        except (ValueError, ImportError, OSError) as exc:
            raise LLMProjectionError(f"LLM stream client error: {exc}") from exc

        if not saw_done and not saw_finish_reason:
            raise LLMProjectionError(
                "LLM SSE stream terminated prematurely without [DONE] or finish_reason."
            )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        if usage.latency_ms == 0:
            usage = usage.model_copy(update={"latency_ms": latency_ms})

        parsed_calls = [
            ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments_json=slot["arguments"] or "{}",
            )
            for idx, slot in sorted(tc_acc.items())
            if slot["name"]
        ]
        return ChatTurnResult(
            content="".join(content_chunks),
            tool_calls=parsed_calls,
            usage=usage,
        )

    async def chat_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Callable[[str], None] | None = None,
        on_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ChatTurnResult:
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": self.config.max_completion_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        if on_text_delta is not None or on_reasoning_delta is not None:
            return await self._stream_chat_completion(
                body,
                on_text_delta=on_text_delta,
                on_reasoning_delta=on_reasoning_delta,
            )

        payload, latency_ms = await self._post_completion(body)
        usage = self._parse_usage(payload, latency_ms)
        choices = cast(list[dict[str, Any]], payload.get("choices") or [])
        if not choices:
            raise LLMProjectionError("LLM returned empty choices list during chat_turn.")

        msg = cast(dict[str, Any], choices[0].get("message") or {})
        content = str(msg.get("content") or "")
        parsed_calls: list[ToolCall] = []
        raw_calls = cast(list[dict[str, Any]], msg.get("tool_calls") or [])
        for raw_tc in raw_calls:
            fn = cast(dict[str, Any], raw_tc.get("function") or {})
            parsed_calls.append(
                ToolCall(
                    id=str(raw_tc.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments_json=str(fn.get("arguments") or "{}"),
                )
            )
        return ChatTurnResult(content=content, tool_calls=parsed_calls, usage=usage)
