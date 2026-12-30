"""Tests for Praxis Pluggable Model Plane (schemas, secrets, 4 adapters, router, CLI)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from pydantic import BaseModel, ConfigDict
from typer.testing import CliRunner

from praxis.channels.router import ChannelRouter
from praxis.chat import ChatEngine
from praxis.cli import app
from praxis.config import (
    LLMProviderConfig,
    PraxisConfig,
    config_path_for,
    models_path_for,
    render_default_config_toml,
)
from praxis.errors import ConfigError, LLMProjectionError
from praxis.llm.client import ChatTurnResult, LLMResult, LLMUsage
from praxis.memory.projector import Projector
from praxis.models import (
    AnthropicAdapter,
    GeminiAdapter,
    ModelRegistryStore,
    ModelRouter,
    OllamaAdapter,
    OpenAICompatAdapter,
    SecretResolver,
    discover_local_models,
    dump_models_toml,
    parse_dotenv_text,
    render_default_models_toml,
)
from praxis.schemas.channel import (
    ChannelInboundEnvelope,
    ChannelMeta,
    ControlActionEvent,
    DigestNoticeEvent,
)
from praxis.schemas.model import (
    ModelProfile,
    ModelsRegistryConfig,
    infer_locality,
)
from praxis.storage.blobs import BlobStore
from praxis.storage.index_db import IndexDB
from praxis.storage.log_store import LogStore
from praxis.storage.state_store import StateStore
from praxis.storage.wiki_reader import WikiReader


class _SampleOut(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str
    score: int


def _patch_httpx_transport(handler: Any) -> Any:
    """Patch httpx.AsyncClient to inject MockTransport while preserving timeout/kwargs."""
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(handler)

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    return patch("httpx.AsyncClient", side_effect=_factory)


# ---------------------------------------------------------------------------
# 1. Schema & Locality Inference
# ---------------------------------------------------------------------------


def test_model_profile_defaults_and_locality() -> None:
    ol = ModelProfile(provider="ollama", model="qwen2.5:14b")
    assert ol.base_url == "http://127.0.0.1:11434"
    assert ol.effective_locality() == "local"
    assert ol.is_local() is True
    assert ol.api_key_env is None

    lms = ModelProfile(
        provider="openai_compat",
        model="llama-3.1-8b",
        base_url="http://127.0.0.1:1234/v1",
    )
    assert lms.is_local() is True

    cloud = ModelProfile(
        provider="openai_compat",
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
    )
    assert cloud.is_local() is False
    assert infer_locality("openai_compat", "http://localhost:8000/v1") == "local"
    assert infer_locality("ollama", "http://[::1]:11434") == "local"
    assert infer_locality("openai_compat", "https://api.openai.com/v1") == "cloud"


def test_registry_cross_reference_validation() -> None:
    prof = ModelProfile(provider="ollama", model="qwen2.5:7b")
    reg = ModelsRegistryConfig(
        active="qwen",
        routes={"projector": "qwen"},
        fallback_order=["qwen"],
        profiles={"qwen": prof},
    )
    assert reg.active == "qwen"

    with pytest.raises(ValueError, match="active model profile"):
        ModelsRegistryConfig(active="missing", profiles={"qwen": prof})

    with pytest.raises(ValueError, match="Route 'chat'"):
        ModelsRegistryConfig(active="qwen", routes={"chat": "ghost"}, profiles={"qwen": prof})

    with pytest.raises(ValueError, match="fallback_order references undefined"):
        ModelsRegistryConfig(active="qwen", fallback_order=["ghost"], profiles={"qwen": prof})


# ---------------------------------------------------------------------------
# 2. Isolated SecretResolver (os.environ + ~/.praxis/.env, never leaks)
# ---------------------------------------------------------------------------


def test_secret_resolver_isolation_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Comment line\n"
        'export TEST_PRAXIS_KEY_A="from_dotenv_a"\n'
        "TEST_PRAXIS_KEY_B='from_dotenv_b'\n"
        "TEST_PRAXIS_KEY_C=plain_c\n",
        encoding="utf-8",
    )
    parsed = parse_dotenv_text(env_file.read_text(encoding="utf-8"))
    assert parsed == {
        "TEST_PRAXIS_KEY_A": "from_dotenv_a",
        "TEST_PRAXIS_KEY_B": "from_dotenv_b",
        "TEST_PRAXIS_KEY_C": "plain_c",
    }

    monkeypatch.delenv("TEST_PRAXIS_KEY_A", raising=False)
    monkeypatch.delenv("TEST_PRAXIS_KEY_B", raising=False)
    monkeypatch.setenv("TEST_PRAXIS_KEY_B", "from_os_env")

    resolver = SecretResolver(env_file=env_file)
    # Local model: api_key_env=None -> None without error
    assert resolver.resolve_required(None) is None
    # Process env takes precedence over .env
    assert resolver.resolve_required("TEST_PRAXIS_KEY_B") == "from_os_env"
    # Fallback to .env works WITHOUT polluting os.environ!
    assert resolver.resolve_required("TEST_PRAXIS_KEY_A") == "from_dotenv_a"
    assert "TEST_PRAXIS_KEY_A" not in os.environ

    with pytest.raises(ConfigError, match="TEST_PRAXIS_MISSING"):
        resolver.resolve_required("TEST_PRAXIS_MISSING")


def test_secret_resolver_rejects_symlink(tmp_path: Path) -> None:
    real_file = tmp_path / "real.env"
    real_file.write_text("SECRET_K=123\n", encoding="utf-8")
    link_file = tmp_path / ".env"
    try:
        link_file.symlink_to(real_file)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")
    resolver = SecretResolver(env_file=link_file)
    assert resolver.get_optional("SECRET_K") is None
    with pytest.raises(ConfigError, match="SECRET_K"):
        resolver.resolve_required("SECRET_K")


# ---------------------------------------------------------------------------
# 3. Four Native Wire Adapters (OpenAI-Compat, Ollama, Anthropic, Gemini)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_openai_compat_adapter_local_no_auth_and_json_repair() -> None:
    seen_headers: list[dict[str, str]] = []
    seen_bodies: list[dict[str, Any]] = []
    call_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        seen_headers.append(dict(request.headers))
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        if call_count == 1:
            # Return invalid JSON first to verify repair loop
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "not json at all"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer": "ok", "score": 7}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            },
        )

    prof = ModelProfile(
        provider="openai_compat",
        model="local-qwen",
        base_url="http://127.0.0.1:1234/v1",
        api_key_env=None,
        max_tokens_param="max_tokens",
        json_mode="json_object",
        max_retries=2,
    )
    adapter = OpenAICompatAdapter()
    with _patch_httpx_transport(_handler):
        res = await adapter.complete_json(
            prof,
            None,
            system_prompt="Return JSON",
            user_prompt="Hi",
            response_model=_SampleOut,
        )

    assert res.parsed == _SampleOut(answer="ok", score=7)
    assert res.usage.prompt_tokens == 22
    assert res.usage.completion_tokens == 13
    assert "authorization" not in {k.lower() for k in seen_headers[0]}
    assert "max_tokens" in seen_bodies[0]
    assert "max_completion_tokens" not in seen_bodies[0]
    assert seen_bodies[0]["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_openai_compat_streaming_with_tool_calls() -> None:
    sse_payload = (
        'data: {"choices":[{"delta":{"reasoning_content":"think..."}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_1",'
        '"function":{"name":"search_log","arguments":"{\\"q\\":"}}]}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
        '"function":{"arguments":"\\"test\\"}"}}]}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":15}}\n\n'
        "data: [DONE]\n\n"
    )

    def _handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )

    prof = ModelProfile(
        provider="openai_compat",
        model="gpt-4.1-mini",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        max_tokens_param="max_completion_tokens",
    )
    deltas: list[str] = []
    reasonings: list[str] = []
    adapter = OpenAICompatAdapter()
    with _patch_httpx_transport(_handler):
        turn = await adapter.chat_turn(
            prof,
            "sk-test",
            messages=[{"role": "user", "content": "hi"}],
            on_text_delta=deltas.append,
            on_reasoning_delta=reasonings.append,
        )

    assert turn.content == "Hello world"
    assert deltas == ["Hello ", "world"]
    assert reasonings == ["think..."]
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "tc_1"
    assert turn.tool_calls[0].name == "search_log"
    assert json.loads(turn.tool_calls[0].arguments_json) == {"q": "test"}
    assert turn.usage.prompt_tokens == 30


@pytest.mark.asyncio
async def test_ollama_native_adapter_json_and_ndjson_streaming() -> None:
    seen_urls: list[str] = []
    seen_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        body = json.loads(request.content.decode("utf-8"))
        seen_bodies.append(body)
        if not body.get("stream"):
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": '{"answer":"local","score":9}'},
                    "prompt_eval_count": 40,
                    "eval_count": 12,
                },
            )
        ndjson = (
            json.dumps({"message": {"thinking": "hmm"}, "done": False}) + "\n"
            + json.dumps({"message": {"content": "Hi "}, "done": False}) + "\n"
            + json.dumps(
                {
                    "message": {
                        "content": "there",
                        "tool_calls": [
                            {"function": {"name": "read_wiki", "arguments": {"path": "a.md"}}}
                        ],
                    },
                    "done": True,
                    "prompt_eval_count": 25,
                    "eval_count": 9,
                }
            )
            + "\n"
        )
        return httpx.Response(200, content=ndjson.encode("utf-8"))

    prof = ModelProfile(
        provider="ollama",
        model="qwen2.5:14b",
        json_mode="json_object",
    )
    adapter = OllamaAdapter()
    with _patch_httpx_transport(_handler):
        res = await adapter.complete_json(
            prof,
            None,
            system_prompt="sys",
            user_prompt="usr",
            response_model=_SampleOut,
        )
        deltas: list[str] = []
        thoughts: list[str] = []
        turn = await adapter.chat_turn(
            prof,
            None,
            messages=[{"role": "user", "content": "hi"}],
            on_text_delta=deltas.append,
            on_reasoning_delta=thoughts.append,
        )

    assert seen_urls[0] == "http://127.0.0.1:11434/api/chat"
    assert seen_bodies[0]["format"] == "json"
    assert res.parsed == _SampleOut(answer="local", score=9)
    assert turn.content == "Hi there"
    assert deltas == ["Hi ", "there"]
    assert thoughts == ["hmm"]
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "read_wiki"
    assert json.loads(turn.tool_calls[0].arguments_json) == {"path": "a.md"}


@pytest.mark.asyncio
async def test_anthropic_adapter_tool_translation_and_sse() -> None:
    seen_headers: dict[str, str] = {}
    seen_body: dict[str, Any] = {}

    sse = (
        'data: {"type":"message_start","message":{"usage":{"input_tokens":50}}}\n\n'
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"thinking_delta","thinking":"plan"}}\n\n'
        'data: {"type":"content_block_delta","index":1,'
        '"delta":{"type":"text_delta","text":"Done."}}\n\n'
        'data: {"type":"content_block_start","index":2,'
        '"content_block":{"type":"tool_use","id":"toolu_1","name":"search_log"}}\n\n'
        'data: {"type":"content_block_delta","index":2,'
        '"delta":{"type":"input_json_delta","partial_json":"{\\"query\\":\\"x\\"}"}}\n\n'
        'data: {"type":"message_delta","usage":{"output_tokens":20}}\n\n'
        'data: {"type":"message_stop"}\n\n'
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        seen_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=sse.encode("utf-8"))

    prof = ModelProfile(
        provider="anthropic",
        model="claude-sonnet-4-6",
        api_key_env="ANTHROPIC_API_KEY",
    )
    adapter = AnthropicAdapter()
    deltas: list[str] = []
    thoughts: list[str] = []
    with _patch_httpx_transport(_handler):
        turn = await adapter.chat_turn(
            prof,
            "ant-secret",
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "check logs"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "search_log", "arguments": '{"query":"a"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": "found 1"},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "search_log",
                        "description": "Search WAL",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                        },
                    },
                }
            ],
            on_text_delta=deltas.append,
            on_reasoning_delta=thoughts.append,
        )

    assert seen_headers.get("x-api-key") == "ant-secret"
    assert seen_body["system"] == "Be concise."
    assert seen_body["tools"][0]["name"] == "search_log"
    assert "input_schema" in seen_body["tools"][0]
    assert seen_body["messages"][-1]["role"] == "user"
    assert seen_body["messages"][-1]["content"][0]["type"] == "tool_result"
    assert turn.content == "Done."
    assert thoughts == ["plan"]
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "toolu_1"
    assert turn.usage.prompt_tokens == 50
    assert turn.usage.completion_tokens == 20


@pytest.mark.asyncio
async def test_gemini_adapter_header_auth_and_json_and_tools() -> None:
    seen_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if "generateContent" in str(request.url) and "stream" not in str(request.url):
            body = json.loads(request.content.decode("utf-8"))
            if body.get("generationConfig", {}).get("responseMimeType") == "application/json":
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "parts": [{"text": '{"answer":"gem","score":10}'}]
                                }
                            }
                        ],
                        "usageMetadata": {"promptTokenCount": 14, "candidatesTokenCount": 6},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "Calling tool"},
                                    {"functionCall": {"name": "read_wiki", "args": {"path": "x"}}},
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10},
                },
            )
        return httpx.Response(404)

    prof = ModelProfile(
        provider="gemini",
        model="gemini-2.5-flash",
        api_key_env="GEMINI_API_KEY",
        json_mode="json_object",
        supports_streaming=False,
    )
    adapter = GeminiAdapter()
    with _patch_httpx_transport(_handler):
        res = await adapter.complete_json(
            prof,
            "gem-secret-key",
            system_prompt="Return JSON",
            user_prompt="ping",
            response_model=_SampleOut,
        )
        turn = await adapter.chat_turn(
            prof,
            "gem-secret-key",
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "read_wiki",
                        "description": "Read file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                        },
                    },
                }
            ],
        )

    assert res.parsed == _SampleOut(answer="gem", score=10)
    # Security invariant: API key MUST be in header, NEVER in URL query!
    for req in seen_requests:
        assert "gem-secret-key" not in str(req.url)
        assert req.headers.get("x-goog-api-key") == "gem-secret-key"
    assert turn.content == "Calling tool"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "read_wiki"
    assert json.loads(turn.tool_calls[0].arguments_json) == {"path": "x"}


# ---------------------------------------------------------------------------
# 4. Registry Store, TOML Round-trip & Local Discovery
# ---------------------------------------------------------------------------


def test_registry_store_roundtrip_and_legacy_fallback(tmp_path: Path) -> None:
    store = ModelRegistryStore(tmp_path / "models.toml")

    # 1. Starter template parses cleanly
    starter = render_default_models_toml()
    (tmp_path / "starter.toml").write_text(starter, encoding="utf-8")
    starter_reg = ModelRegistryStore(tmp_path / "starter.toml").load()
    assert starter_reg.active == "local_ollama"
    assert starter_reg.profiles["local_ollama"].is_local() is True

    # 2. Legacy fallback when models.toml does not exist
    legacy = LLMProviderConfig(
        base_url="https://api.example.com/v1",
        model="legacy-v1",
        api_key_env="LEGACY_KEY",
    )
    fallback_reg = store.load(legacy_default=legacy)
    assert fallback_reg.active == "default"
    assert fallback_reg.profiles["default"].model == "legacy-v1"

    # 3. CRUD + TOML roundtrip
    store.upsert_profile(
        "qwen_local",
        ModelProfile(provider="ollama", model="qwen2.5:14b"),
        set_active=True,
    )
    store.upsert_profile(
        "claude",
        ModelProfile(
            provider="anthropic",
            model="claude-sonnet-4-6",
            api_key_env="ANTHROPIC_API_KEY",
            extra_headers={"X-Custom": "1"},
            input_cost_per_1m_usd=3.0,
            output_cost_per_1m_usd=15.0,
        ),
    )
    store.set_route("distiller", "claude")
    loaded = store.load()
    assert loaded.active == "qwen_local"
    assert loaded.routes == {"distiller": "claude"}
    assert loaded.profiles["claude"].extra_headers == {"X-Custom": "1"}
    assert "qwen_local" in dump_models_toml(loaded)

    # Cannot remove active profile
    with pytest.raises(ConfigError, match="Cannot remove active"):
        store.remove_profile("qwen_local")

    # Removing routed profile cleans dangling routes
    after_rm = store.remove_profile("claude")
    assert "claude" not in after_rm.profiles
    assert "distiller" not in after_rm.routes


@pytest.mark.asyncio
async def test_discover_local_models_mocked() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/api/tags"):
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:14b"}]})
        if str(request.url).endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "deepseek-r1-distill"}]})
        return httpx.Response(404)

    with _patch_httpx_transport(_handler):
        found = await discover_local_models()

    assert len(found) == 2
    assert {f.engine_name for f in found} == {"ollama", "lmstudio"}
    assert found[0].suggested_profile == "ollama_qwen2.5_14b"
    assert found[1].suggested_profile == "lmstudio_deepseek-r1-distill"


# ---------------------------------------------------------------------------
# 5. ModelRouter: Per-Role Routing, Hot-Switch, Privacy-Preserving Fallback
# ---------------------------------------------------------------------------


class _StubAdapter:
    def __init__(self, *, fail_models: set[str] | None = None, stream_partial_fail: bool = False):
        self.fail_models = fail_models or set()
        self.stream_partial_fail = stream_partial_fail
        self.called_models: list[str] = []

    async def complete_json(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[Any],
        temperature: float = 0.0,
    ) -> LLMResult[Any]:
        self.called_models.append(profile.model)
        if profile.model in self.fail_models:
            raise LLMProjectionError(f"{profile.model} failed")
        if response_model.__name__ == "_PingDraft":
            return LLMResult(
                parsed=response_model.model_validate({"status": "ok"}),
                raw_text='{"status":"ok"}',
                usage=LLMUsage(prompt_tokens=1, completion_tokens=1, latency_ms=2),
            )
        return LLMResult(
            parsed=response_model.model_validate({"answer": profile.model, "score": 1}),
            raw_text="{}",
            usage=LLMUsage(prompt_tokens=1, completion_tokens=1, latency_ms=2),
        )

    async def chat_turn(
        self,
        profile: ModelProfile,
        api_key: str | None,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        on_text_delta: Any = None,
        on_reasoning_delta: Any = None,
    ) -> ChatTurnResult:
        self.called_models.append(profile.model)
        if profile.model in self.fail_models:
            if self.stream_partial_fail and on_text_delta is not None:
                on_text_delta("partial...")
            raise LLMProjectionError(f"{profile.model} failed")
        return ChatTurnResult(
            content=f"from:{profile.model}",
            usage=LLMUsage(prompt_tokens=2, completion_tokens=2, latency_ms=3),
        )


@pytest.mark.asyncio
async def test_model_router_hot_switch_and_privacy_firewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLOUD_KEY", "sk-cloud")
    local_prof = ModelProfile(provider="ollama", model="local-qwen")
    cloud_prof = ModelProfile(
        provider="openai_compat",
        model="cloud-gpt",
        base_url="https://api.openai.com/v1",
        api_key_env="CLOUD_KEY",
    )
    reg = ModelsRegistryConfig(
        active="local",
        routes={"distiller": "cloud"},
        fallback_order=["cloud", "local"],
        profiles={"local": local_prof, "cloud": cloud_prof},
    )
    stub_ol = _StubAdapter(fail_models={"local-qwen"})
    stub_oa = _StubAdapter()
    store = ModelRegistryStore(tmp_path / "models.toml")
    router = ModelRouter(
        registry=reg,
        secret_resolver=SecretResolver(env_file=tmp_path / ".env"),
        store=store,
        adapters={"ollama": stub_ol, "openai_compat": stub_oa},
    )

    # 1. Privacy Firewall: active=local fails -> MUST NOT fallback to cloud!
    chat_client = router.for_role("chat")
    with pytest.raises(LLMProjectionError, match="local-qwen failed"):
        await chat_client.complete_json(
            system_prompt="s", user_prompt="u", response_model=_SampleOut
        )
    assert stub_ol.called_models == ["local-qwen"]
    assert stub_oa.called_models == []

    # 2. Hot-switch active to cloud -> SAME RoleBoundLLMClient immediately uses cloud!
    router.switch_active("cloud", persist=True)
    res = await chat_client.complete_json(
        system_prompt="s", user_prompt="u", response_model=_SampleOut
    )
    assert res.parsed.answer == "cloud-gpt"
    assert store.load().active == "cloud"

    # 3. Cloud -> local fallback IS permitted when cloud fails
    stub_ol2 = _StubAdapter()
    stub_oa2 = _StubAdapter(fail_models={"cloud-gpt"})
    router2 = ModelRouter(
        registry=reg.model_copy(update={"active": "cloud"}),
        secret_resolver=SecretResolver(env_file=tmp_path / ".env"),
        adapters={"ollama": stub_ol2, "openai_compat": stub_oa2},
    )
    res2 = await router2.for_role("chat").complete_json(
        system_prompt="s", user_prompt="u", response_model=_SampleOut
    )
    assert res2.parsed.answer == "local-qwen"
    assert stub_oa2.called_models == ["cloud-gpt"]
    assert stub_ol2.called_models == ["local-qwen"]

    # 4. Mid-stream partial emission MUST NOT fallback
    stub_oa_stream = _StubAdapter(fail_models={"cloud-gpt"}, stream_partial_fail=True)
    stub_ol_stream = _StubAdapter()
    router3 = ModelRouter(
        registry=reg.model_copy(update={"active": "cloud"}),
        secret_resolver=SecretResolver(env_file=tmp_path / ".env"),
        adapters={"ollama": stub_ol_stream, "openai_compat": stub_oa_stream},
    )
    chunks: list[str] = []
    with pytest.raises(LLMProjectionError):
        await router3.for_role("chat").chat_turn(
            messages=[{"role": "user", "content": "hi"}],
            on_text_delta=chunks.append,
        )
    assert chunks == ["partial..."]
    assert stub_ol_stream.called_models == []

    # 5. Live probe_profile
    probe = await router.probe_profile("cloud")
    assert probe.ok is True
    assert probe.json_ok is True


# ---------------------------------------------------------------------------
# 6. ChannelRouter /model Hot-Switch & CLI `praxis model` End-to-End
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_channel_router_model_list_and_hot_switch(tmp_path: Path) -> None:
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    wiki_dir.mkdir()
    log_dir.mkdir()
    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    tz = cfg.timezone.zoneinfo()
    log_store = LogStore(log_dir, tz)
    log_store.ensure_dirs()
    index_db = IndexDB(log_dir)
    wiki_reader = WikiReader(wiki_dir)
    state_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill-queue.json")

    store = ModelRegistryStore(tmp_path / "models.toml")
    reg = ModelsRegistryConfig(
        active="qwen",
        profiles={
            "qwen": ModelProfile(provider="ollama", model="qwen2.5:14b"),
            "gpt": ModelProfile(
                provider="openai_compat",
                model="gpt-4.1-mini",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
            ),
        },
    )
    store.save(reg)
    mrouter = ModelRouter(
        registry=reg,
        store=store,
        secret_resolver=SecretResolver(tmp_path / ".env"),
    )
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=index_db,
        wiki_reader=wiki_reader,
        state_store=state_store,
        llm_client=mrouter.for_role("chat"),
        projector=Projector(cfg, log_store, state_store, mrouter.for_role("projector")),
        model_router=mrouter,
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(tmp_path / "blobs"), home=tmp_path)
    meta = ChannelMeta(
        channel_id="cli",
        security_tier="local_trusted",
        owner_verified=True,
    )

    ev_list = ChannelInboundEnvelope(meta=meta, event=ControlActionEvent(action="list_models"))
    out_list = await crouter.handle_envelope(ev_list)
    assert isinstance(out_list[0], DigestNoticeEvent)
    assert any(item.startswith("* qwen:") for item in out_list[0].items)

    ev_sw = ChannelInboundEnvelope(
        meta=meta,
        event=ControlActionEvent(action="switch_model", args={"profile": "gpt"}),
    )
    out_sw = await crouter.handle_envelope(ev_sw)
    assert isinstance(out_sw[0], DigestNoticeEvent)
    assert mrouter.registry.active == "gpt"
    assert store.load().active == "gpt"


def test_cli_model_commands_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "praxis_home"
    home.mkdir()
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    wiki_dir.mkdir()
    log_dir.mkdir()
    config_path_for(home).write_text(
        render_default_config_toml(wiki_dir, log_dir), encoding="utf-8"
    )
    monkeypatch.setenv("PRAXIS_HOME", str(home))

    runner = CliRunner()

    # Add local ollama profile and activate it
    r1 = runner.invoke(
        app,
        [
            "model",
            "add",
            "local_qwen",
            "--provider",
            "ollama",
            "--model",
            "qwen2.5:14b",
            "--use",
        ],
    )
    assert r1.exit_code == 0, r1.output
    assert "local_qwen" in r1.output
    assert models_path_for(home).is_file()

    # Add deepseek cloud profile
    r2 = runner.invoke(
        app,
        [
            "model",
            "add",
            "deepseek",
            "--provider",
            "openai_compat",
            "--base-url",
            "https://api.deepseek.com/v1",
            "--model",
            "deepseek-chat",
            "--api-key-env",
            "DEEPSEEK_API_KEY",
        ],
    )
    assert r2.exit_code == 0, r2.output

    # Bind distiller role to deepseek
    r3 = runner.invoke(app, ["model", "use", "deepseek", "--role", "distiller"])
    assert r3.exit_code == 0, r3.output

    # List profiles
    r4 = runner.invoke(app, ["model", "list"], env={"COLUMNS": "140"})
    assert r4.exit_code == 0, r4.output
    assert "local_qwen" in r4.output
    assert "deepseek" in r4.output

    # Remove inactive deepseek profile
    r5 = runner.invoke(app, ["model", "remove", "deepseek"])
    assert r5.exit_code == 0, r5.output
    assert "deepseek" not in ModelRegistryStore(models_path_for(home)).load().profiles


# ---------------------------------------------------------------------------
# 7. Audit & Network Hardening Regression Tests (B1-B4, H1-H7, M2, httpx)
# ---------------------------------------------------------------------------


def test_security_hardening_tls_locality_headers_and_dotenv() -> None:
    # H2: Cloud URL cannot be spoofed as locality="local"
    with pytest.raises(ValueError, match="locality='local'"):
        ModelProfile(
            provider="openai_compat",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            locality="local",
        )

    # httpx hardening: Cloud profile MUST use https:// (never plaintext HTTP)
    with pytest.raises(ValueError, match="https://"):
        ModelProfile(
            provider="openai_compat",
            model="gpt-4.1-mini",
            base_url="http://api.openai.com/v1",
            api_key_env="OPENAI_API_KEY",
        )

    # H2: Link-local cloud metadata IP 169.254.169.254 is NOT local
    assert infer_locality("ollama", "http://169.254.169.254/latest") == "cloud"
    assert infer_locality("ollama", "http://0.0.0.0:11434") == "cloud"

    # H7: Reserved headers and CRLF rejected in extra_headers
    with pytest.raises(ValueError, match="reserved"):
        ModelProfile(
            provider="ollama",
            model="qwen2.5:7b",
            extra_headers={"authorization": "Bearer leaked"},
        )
    with pytest.raises(ValueError, match="control characters"):
        ModelProfile(
            provider="ollama",
            model="qwen2.5:7b",
            extra_headers={"X-Custom": "ok\r\nEvil: 1"},
        )

    # M2: Quoted .env values with inline comments parse cleanly
    parsed = parse_dotenv_text('OPENAI_API_KEY="sk-quoted-123" # prod key\n')
    assert parsed["OPENAI_API_KEY"] == "sk-quoted-123"


@pytest.mark.asyncio
async def test_audit_b1_b2_b3_b4_h5_h6_h7_wire_regressions() -> None:
    # B1: Anthropic coalesces parallel tool_result blocks into ONE user message
    _, anth_msgs = AnthropicAdapter._translate_messages(  # pyright: ignore[reportPrivateUsage]
        [
            {"role": "user", "content": "run two tools"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t1", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "t2", "function": {"name": "b", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "r1"},
            {"role": "tool", "tool_call_id": "t2", "content": "r2"},
        ]
    )
    assert len(anth_msgs) == 3
    assert anth_msgs[2]["role"] == "user"
    assert len(anth_msgs[2]["content"]) == 2
    assert anth_msgs[2]["content"][0]["type"] == "tool_result"
    assert anth_msgs[2]["content"][1]["type"] == "tool_result"

    # B2 & B4: Gemini coalesces parallel functionResponses + recursively strips additionalProperties
    _, gem_contents = GeminiAdapter._translate_messages(  # pyright: ignore[reportPrivateUsage]
        [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "g1", "function": {"name": "f1", "arguments": "null"}},
                    {"id": "g2", "function": {"name": "f2", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "g1", "content": "res1"},
            {"role": "tool", "tool_call_id": "g2", "content": "res2"},
        ]
    )
    assert len(gem_contents) == 3
    assert gem_contents[1]["parts"][0]["functionCall"]["args"] == {}
    assert gem_contents[2]["role"] == "user"
    assert len(gem_contents[2]["parts"]) == 2

    translated_tools = GeminiAdapter._translate_tools(  # pyright: ignore[reportPrivateUsage]
        [
            {
                "type": "function",
                "function": {
                    "name": "run_host",
                    "description": "run",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "args": {
                                "type": "object",
                                "additionalProperties": {"type": "string"},
                            }
                        },
                    },
                },
            }
        ]
    )
    assert "additionalProperties" not in json.dumps(translated_tools)

    # B3: Gemini separates thought:true parts from content and complete_json
    text, thought, _tcs, _u, fin = GeminiAdapter._parse_gemini_payload(  # pyright: ignore[reportPrivateUsage]
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": '{"noise": 1}', "thought": True},
                            {"text": '{"answer": "clean", "score": 5}'},
                        ]
                    },
                }
            ]
        },
        10,
    )
    assert thought == '{"noise": 1}'
    assert text == '{"answer": "clean", "score": 5}'
    assert fin is True

    # H5: Ollama attaches tool_name on tool messages
    ol_msgs = OllamaAdapter._translate_messages(  # pyright: ignore[reportPrivateUsage]
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "search_log", "arguments": "null"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "hits"},
        ]
    )
    assert ol_msgs[0]["tool_calls"][0]["function"]["arguments"] == {}
    assert ol_msgs[1]["tool_name"] == "search_log"

    # H6 & H7: OpenAI streaming retries without stream_options on 400 AND scrubs secrets from errors
    calls = 0

    def _stream_400_then_401(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls == 1:
            assert "stream_options" in body
            return httpx.Response(400, text="unsupported stream_options")
        assert "stream_options" not in body
        return httpx.Response(401, text="Invalid token sk-super-secret-xyz")

    cloud_prof = ModelProfile(
        provider="openai_compat",
        model="gpt-4.1-mini",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        max_retries=1,
    )
    with (
        _patch_httpx_transport(_stream_400_then_401),
        pytest.raises(LLMProjectionError) as exc_info,
    ):
        await OpenAICompatAdapter().chat_turn(
            cloud_prof,
            "sk-super-secret-xyz",
            messages=[{"role": "user", "content": "hi"}],
            on_text_delta=lambda _s: None,
        )
    assert "sk-super-secret-xyz" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)

    # H2 / SSRF: discover_local_models rejects public URLs
    with pytest.raises(ValueError, match="loopback or private"):
        await discover_local_models(ollama_url="https://evil.example.com")


@pytest.mark.asyncio
async def test_h1_remote_relayed_switch_model_blocked(tmp_path: Path) -> None:
    wiki_dir = tmp_path / "wiki"
    log_dir = tmp_path / "log"
    wiki_dir.mkdir()
    log_dir.mkdir()
    cfg = PraxisConfig.model_validate(
        {"paths": {"wiki_dir": str(wiki_dir), "log_dir": str(log_dir)}}
    )
    log_store = LogStore(log_dir, cfg.timezone.zoneinfo())
    log_store.ensure_dirs()
    store = ModelRegistryStore(tmp_path / "models.toml")
    reg = ModelsRegistryConfig(
        active="local",
        profiles={
            "local": ModelProfile(provider="ollama", model="qwen2.5:14b"),
            "cloud": ModelProfile(
                provider="openai_compat",
                model="gpt-4.1-mini",
                base_url="https://api.openai.com/v1",
                api_key_env="OPENAI_API_KEY",
            ),
        },
    )
    store.save(reg)
    mrouter = ModelRouter(
        registry=reg,
        store=store,
        secret_resolver=SecretResolver(tmp_path / ".env"),
    )
    st_store = StateStore(tmp_path / "active-state.yaml", tmp_path / "distill-queue.json")
    engine = ChatEngine(
        config=cfg,
        log_store=log_store,
        index_db=IndexDB(log_dir),
        wiki_reader=WikiReader(wiki_dir),
        state_store=st_store,
        llm_client=mrouter.for_role("chat"),
        projector=Projector(cfg, log_store, st_store, mrouter.for_role("projector")),
        model_router=mrouter,
    )
    crouter = ChannelRouter(engine=engine, blob_store=BlobStore(tmp_path / "blobs"), home=tmp_path)
    remote_meta = ChannelMeta(
        channel_id="mobile",
        security_tier="remote_relayed",
        owner_verified=True,
    )
    out = await crouter.handle_envelope(
        ChannelInboundEnvelope(
            meta=remote_meta,
            event=ControlActionEvent(action="switch_model", args={"profile": "cloud"}),
        )
    )
    assert isinstance(out[0], DigestNoticeEvent)
    assert "Denied" in out[0].title
    assert mrouter.registry.active == "local"
    assert store.load().active == "local"


@pytest.mark.asyncio
async def test_extra_body_validation_toml_roundtrip_and_keepalive_pool(tmp_path: Path) -> None:
    """extra_body blocks reserved keys, round-trips via models.toml, and reuses pooled client."""
    with pytest.raises(ValueError, match="is reserved and cannot be overridden"):
        ModelProfile(
            provider="openai_compat",
            model="mimo-v2.6-flash",
            base_url="https://api.example.com/v1",
            extra_body={"messages": []},
        )

    prof = ModelProfile(
        provider="openai_compat",
        model="mimo-v2.6-flash",
        base_url="https://api.example.com/v1",
        api_key_env="MIMO_API_KEY",
        extra_body={"thinking": {"type": "disabled"}},
    )
    store = ModelRegistryStore(tmp_path / "models.toml")
    reg = ModelsRegistryConfig(active="fast", profiles={"fast": prof})
    store.save(reg)
    reloaded = store.load()
    assert reloaded.profiles["fast"].extra_body == {"thinking": {"type": "disabled"}}

    seen_bodies: list[dict[str, Any]] = []
    created_clients = 0
    real_async_client = httpx.AsyncClient
    sse = (
        'data: {"choices":[{"delta":{"content":"fast"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    transport = httpx.MockTransport(_handler)

    def _counting_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        nonlocal created_clients
        created_clients += 1
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    adapter = OpenAICompatAdapter()
    with patch("httpx.AsyncClient", side_effect=_counting_factory):
        r1 = await adapter.chat_turn(
            prof,
            "sk-test-key",
            messages=[{"role": "user", "content": "turn 1"}],
            on_text_delta=lambda _d: None,
        )
        r2 = await adapter.chat_turn(
            prof,
            "sk-test-key",
            messages=[{"role": "user", "content": "turn 2"}],
            on_text_delta=lambda _d: None,
        )

    assert r1.content == "fast"
    assert r2.content == "fast"
    assert created_clients == 1
    assert seen_bodies[0]["thinking"] == {"type": "disabled"}
    assert seen_bodies[1]["thinking"] == {"type": "disabled"}


