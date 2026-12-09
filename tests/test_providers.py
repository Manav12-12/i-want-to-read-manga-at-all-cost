from __future__ import annotations

import base64
import json

import httpx
import pytest

from manga_agent.providers import (
    GeminiProvider,
    LLMProvider,
    LLMResponse,
    MockLLMProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderToolCall,
    build_provider_from_env,
)


def test_build_provider_from_env_selects_mock_and_validates_missing_keys():
    provider = build_provider_from_env({"MANGA_AGENT_PROVIDER": "mock"})
    assert isinstance(provider, MockLLMProvider)
    assert isinstance(provider, LLMProvider)
    resp = provider.complete([{"role": "user", "content": "hello"}])
    assert isinstance(resp, LLMResponse)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_provider_from_env({"MANGA_AGENT_PROVIDER": "openai"})

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_provider_from_env({"MANGA_AGENT_PROVIDER": "gemini"})

    with pytest.raises(ValueError, match="MANGA_AGENT_PROVIDER"):
        build_provider_from_env({})

    with pytest.raises(ValueError, match="Unsupported"):
        build_provider_from_env({"MANGA_AGENT_PROVIDER": "unknown-provider"})


def test_build_provider_from_env_configures_openai_gemini_and_ollama():
    openai_p = build_provider_from_env(
        {
            "MANGA_AGENT_PROVIDER": " OpenAI ",
            "OPENAI_API_KEY": "sk-test-123",
            "OPENAI_BASE_URL": "https://proxy.example.local/v1",
            "MANGA_AGENT_MODEL": "gpt-4.1-mini",
        }
    )
    assert isinstance(openai_p, OpenAICompatibleProvider)
    assert openai_p.model == "gpt-4.1-mini"
    assert openai_p.base_url == "https://proxy.example.local/v1"
    openai_p.close()

    gemini_p = build_provider_from_env(
        {
            "MANGA_AGENT_PROVIDER": "GEMINI",
            "GEMINI_API_KEY": "gem-key-456",
            "MANGA_AGENT_MODEL": "gemini-2.5-pro",
        }
    )
    assert isinstance(gemini_p, GeminiProvider)
    assert gemini_p.model == "gemini-2.5-pro"
    gemini_p.close()

    ollama_p = build_provider_from_env(
        {
            "MANGA_AGENT_PROVIDER": "ollama",
            "OLLAMA_BASE_URL": "http://127.0.0.1:11435",
            "MANGA_AGENT_MODEL": "qwen2.5vl:14b",
        }
    )
    assert isinstance(ollama_p, OllamaProvider)
    assert ollama_p.base_url == "http://127.0.0.1:11435"
    assert ollama_p.model == "qwen2.5vl:14b"
    ollama_p.close()


def test_mock_provider_replays_tool_calls_and_final_response():
    scripted = [
        LLMResponse("", [ProviderToolCall("c1", "jmdict_lookup", {"word": "先輩"})], 40, 12),
        LLMResponse('{"translations": [{"bubble_id": "b1", "text": "Senpai!"}]}', [], 80, 20),
    ]
    mock = MockLLMProvider(scripted)
    first = mock.complete([{"role": "user", "content": "translate"}])
    second = mock.complete([{"role": "user", "content": "continue"}])
    assert first.tool_calls[0].name == "jmdict_lookup"
    assert first.tool_calls[0].arguments == {"word": "先輩"}
    assert "Senpai!" in second.content
    assert len(mock.calls) == 2
    assert mock.calls[0]["messages"][0]["content"] == "translate"

    # Exhausted mock falls back cleanly without crashing
    third = mock.complete([{"role": "user", "content": "extra"}])
    assert isinstance(third, LLMResponse)
    assert third.tool_calls == []

    # repeat_last keeps replaying the final scripted response
    looping = MockLLMProvider(
        [LLMResponse("", [ProviderToolCall("c1", "glossary_lookup", {"query": "剣"})], 10, 5)],
        repeat_last=True,
    )
    assert looping.complete([{"role": "user", "content": "1"}]).tool_calls[0].name == "glossary_lookup"
    assert looping.complete([{"role": "user", "content": "2"}]).tool_calls[0].name == "glossary_lookup"


def test_openai_provider_formats_tools_images_and_parses_tool_calls():
    captured: list[tuple[str, dict[str, str], dict]] = []
    png_b64 = base64.b64encode(b"fake-png-bytes").decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "jmdict_lookup",
                                        "arguments": '{"word": "先輩"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 111, "completion_tokens": 22},
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="sk-secret",
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        transport=httpx.MockTransport(handler),
    )
    try:
        tools = [
            {
                "name": "jmdict_lookup",
                "description": "Look up a Japanese term",
                "parameters": {
                    "type": "object",
                    "properties": {"word": {"type": "string"}},
                    "required": ["word"],
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are a manga translator."},
            {"role": "user", "content": "Translate bubble b1."},
        ]
        images = [{"mime_type": "image/png", "data": png_b64}]

        resp = provider.complete(messages, tools=tools, images=images)
        assert resp.raw_error is None
        assert resp.prompt_tokens == 111
        assert resp.completion_tokens == 22
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0] == ProviderToolCall("call_1", "jmdict_lookup", {"word": "先輩"})

        url, headers, payload = captured[0]
        assert url == "https://api.openai.com/v1/chat/completions"
        assert headers["authorization"] == "Bearer sk-secret"
        assert payload["model"] == "gpt-4o-mini"
        assert payload["tools"][0]["type"] == "function"
        assert payload["tools"][0]["function"]["name"] == "jmdict_lookup"
        user_content = payload["messages"][1]["content"]
        assert isinstance(user_content, list)
        assert user_content[0] == {"type": "text", "text": "Translate bubble b1."}
        assert user_content[1] == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{png_b64}"},
        }
    finally:
        provider.close()


def test_openai_provider_handles_malformed_tool_json_and_http_errors():
    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_bad",
                                    "type": "function",
                                    "function": {
                                        "name": "check_bubble_fit",
                                        "arguments": "{not valid json",
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="sk-test",
        transport=httpx.MockTransport(bad_json_handler),
    )
    try:
        resp = provider.complete([{"role": "user", "content": "hi"}])
        assert resp.raw_error is None
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "check_bubble_fit"
        assert resp.tool_calls[0].arguments == {}
        assert resp.tool_calls[0].parse_error is not None
        assert resp.tool_calls[0].raw_arguments == "{not valid json"
    finally:
        provider.close()

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "service unavailable"}})

    err_provider = OpenAICompatibleProvider(
        api_key="sk-test",
        transport=httpx.MockTransport(error_handler),
    )
    try:
        resp = err_provider.complete([{"role": "user", "content": "hi"}])
        assert resp.raw_error is not None
        assert "503" in resp.raw_error
        assert resp.tool_calls == []
    finally:
        err_provider.close()


def test_gemini_provider_formats_declarations_inline_images_and_parses_calls():
    captured: list[tuple[str, dict[str, str], dict]] = []
    png_bytes = b"png-crop"
    expected_b64 = base64.b64encode(png_bytes).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "Checking crop."},
                                {
                                    "functionCall": {
                                        "name": "inspect_panel_crop",
                                        "args": {"bubble_id": "b2", "context_margin_px": 24},
                                    }
                                },
                            ],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 200,
                    "candidatesTokenCount": 35,
                },
            },
        )

    provider = GeminiProvider(
        api_key="gem-secret",
        model="gemini-2.5-flash",
        transport=httpx.MockTransport(handler),
    )
    try:
        tools = [
            {
                "name": "inspect_panel_crop",
                "description": "Inspect bubble image crop",
                "parameters": {
                    "type": "object",
                    "properties": {"bubble_id": {"type": "string"}},
                    "required": ["bubble_id"],
                    "additionalProperties": False,
                },
            }
        ]
        messages = [
            {"role": "system", "content": "Translate manga naturally."},
            {"role": "user", "content": "Inspect b2."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [ProviderToolCall("g0", "glossary_lookup", {"query": "鬼"})],
            },
            {
                "role": "tool",
                "tool_call_id": "g0",
                "name": "glossary_lookup",
                "content": '{"hits": []}',
            },
        ]
        images = [{"mime_type": "image/png", "data": png_bytes}]

        resp = provider.complete(messages, tools=tools, images=images)
        assert resp.raw_error is None
        assert resp.content == "Checking crop."
        assert resp.prompt_tokens == 200
        assert resp.completion_tokens == 35
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "inspect_panel_crop"
        assert resp.tool_calls[0].arguments == {"bubble_id": "b2", "context_margin_px": 24}

        url, headers, payload = captured[0]
        assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        assert headers["x-goog-api-key"] == "gem-secret"
        assert payload["systemInstruction"] == {"parts": [{"text": "Translate manga naturally."}]}
        decls = payload["tools"][0]["functionDeclarations"]
        assert decls[0]["name"] == "inspect_panel_crop"
        assert "additionalProperties" not in decls[0]["parameters"]

        # Inline image attached on final user turn
        last_parts = payload["contents"][-1]["parts"]
        assert any(
            p.get("inlineData") == {"mimeType": "image/png", "data": expected_b64}
            for p in last_parts
        )
        assert any("functionResponse" in p for p in last_parts)
    finally:
        provider.close()


def test_ollama_provider_formats_tools_images_and_parses_response():
    captured: list[tuple[str, dict]] = []
    png_b64 = base64.b64encode(b"ollama-img").decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), body))
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Using tool.",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "check_bubble_fit",
                                "arguments": {"bubble_id": "b1", "english_text": "Run!"},
                            }
                        }
                    ],
                },
                "prompt_eval_count": 90,
                "eval_count": 18,
            },
        )

    provider = OllamaProvider(
        model="qwen2.5vl:7b",
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    try:
        tools = [
            {
                "name": "check_bubble_fit",
                "description": "Check English text fit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "bubble_id": {"type": "string"},
                        "english_text": {"type": "string"},
                    },
                    "required": ["bubble_id", "english_text"],
                },
            }
        ]
        resp = provider.complete(
            [{"role": "user", "content": "Check fit"}],
            tools=tools,
            images=[{"mime_type": "image/png", "base64": png_b64}],
        )
        assert resp.raw_error is None
        assert resp.content == "Using tool."
        assert resp.prompt_tokens == 90
        assert resp.completion_tokens == 18
        assert len(resp.tool_calls) == 1
        assert resp.tool_calls[0].name == "check_bubble_fit"
        assert resp.tool_calls[0].arguments == {"bubble_id": "b1", "english_text": "Run!"}

        url, payload = captured[0]
        assert url == "http://127.0.0.1:11434/api/chat"
        assert payload["stream"] is False
        assert payload["model"] == "qwen2.5vl:7b"
        assert payload["messages"][0]["images"] == [png_b64]
        assert payload["tools"][0]["function"]["name"] == "check_bubble_fit"
    finally:
        provider.close()


def test_ollama_and_gemini_handle_network_errors_without_raising():
    def fail_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    ollama = OllamaProvider(transport=httpx.MockTransport(fail_transport))
    gemini = GeminiProvider(api_key="k", transport=httpx.MockTransport(fail_transport))
    try:
        o_resp = ollama.complete([{"role": "user", "content": "ping"}])
        g_resp = gemini.complete([{"role": "user", "content": "ping"}])
        assert o_resp.raw_error is not None and "connection refused" in o_resp.raw_error
        assert g_resp.raw_error is not None and "connection refused" in g_resp.raw_error
    finally:
        ollama.close()
        gemini.close()


@pytest.mark.parametrize(("factory", "path"), [
    (lambda transport: OpenAICompatibleProvider("offline", transport=transport),
     ("max_completion_tokens",)),
    (lambda transport: GeminiProvider("offline", transport=transport),
     ("generationConfig", "maxOutputTokens")),
    (lambda transport: OllamaProvider(transport=transport), ("options", "num_predict")),
])
def test_provider_output_limit_is_optional_and_forwarded(factory, path):
    payloads = []

    def handle(request):
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={})

    with factory(httpx.MockTransport(handle)) as provider:
        messages = [{"role": "user", "content": "Translate."}]
        provider.complete(messages)
        provider.complete(messages, max_output_tokens=17)

    assert path[0] not in payloads[0]
    value = payloads[1]
    for key in path:
        value = value[key]
    assert value == 17


def test_gemini_reports_thought_tokens_even_without_candidates():
    def handle(request):
        return httpx.Response(200, json={"usageMetadata": {
            "promptTokenCount": 12, "thoughtsTokenCount": 8, "totalTokenCount": 20,
        }})

    with GeminiProvider("offline", transport=httpx.MockTransport(handle)) as provider:
        response = provider.complete([{"role": "user", "content": "Translate."}])
    assert response.raw_error
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 8
