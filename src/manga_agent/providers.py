from __future__ import annotations

import base64
import copy
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, TypedDict, runtime_checkable
from urllib.parse import urlparse

import httpx

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:7b"


@dataclass(slots=True)
class ProviderToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = None
    parse_error: str | None = None


@dataclass(slots=True)
class LLMResponse:
    content: str = ""
    tool_calls: list[ProviderToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_error: str | None = None
    # Keep numeric counters for callers and distinguish an explicit zero from missing usage.
    prompt_usage_missing: bool = True
    completion_usage_missing: bool = True


@runtime_checkable
class LLMProvider(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> LLMResponse: ...


def _usage_count(value: Any) -> int | None:
    if type(value) is int:
        return value if value >= 0 else None
    if isinstance(value, str):
        try:
            count = int(value)
        except ValueError:
            return None
        return count if count >= 0 else None
    return None


class _TokenUsage(TypedDict):
    prompt_tokens: int
    completion_tokens: int
    prompt_usage_missing: bool
    completion_usage_missing: bool


def _token_usage(prompt: int | None, completion: int | None) -> _TokenUsage:
    return {
        "prompt_tokens": prompt or 0,
        "completion_tokens": completion or 0,
        "prompt_usage_missing": prompt is None,
        "completion_usage_missing": completion is None,
    }


def _truncate_error(text: str, limit: int = 500) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 3]}..."


def _parse_tool_arguments(raw: Any) -> tuple[dict[str, Any], str | None, str | None]:
    if raw is None:
        return {}, None, None
    if isinstance(raw, Mapping):
        return dict(raw), None, None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}, None, None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return {}, raw, f"Malformed JSON tool arguments: {exc.msg}"
        if not isinstance(parsed, dict):
            return {}, raw, "Tool arguments must be a JSON object"
        return parsed, None, None
    return {}, str(raw), f"Unsupported tool arguments type: {type(raw).__name__}"


def _normalize_tool_schema(tool: Mapping[str, Any]) -> dict[str, Any]:
    raw_fn = tool.get("function")
    fn = raw_fn if isinstance(raw_fn, Mapping) else tool
    name = str(fn.get("name", "")).strip()
    if not name:
        raise ValueError("Tool schema must include a non-empty 'name'")
    description = str(fn.get("description", ""))
    parameters = fn.get("parameters")
    if isinstance(parameters, Mapping):
        params_dict = copy.deepcopy(dict(parameters))
    else:
        params_dict = {"type": "object", "properties": {}}
    return {
        "name": name,
        "description": description,
        "parameters": params_dict,
    }


def _sanitize_gemini_schema(node: Any) -> Any:
    if isinstance(node, Mapping):
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key in {"additionalProperties", "$schema"}:
                continue
            cleaned[key] = _sanitize_gemini_schema(value)
        return cleaned
    if isinstance(node, list):
        return [_sanitize_gemini_schema(item) for item in node]
    return node


def _extract_image_attachment(image: Mapping[str, Any]) -> tuple[str, str]:
    mime_type = str(image.get("mime_type") or image.get("media_type") or "image/png")
    raw_payload: Any = None
    for key in ("data", "base64", "data_base64", "image_base64", "bytes"):
        if key in image and image[key] is not None:
            raw_payload = image[key]
            break

    if isinstance(raw_payload, (bytes, bytearray)):
        return mime_type, base64.b64encode(bytes(raw_payload)).decode("ascii")
    if isinstance(raw_payload, str):
        text = raw_payload.strip()
        if text.startswith("data:") and ";base64," in text:
            header, b64_part = text.split(";base64,", 1)
            inferred_mime = header[5:].strip()
            if inferred_mime and "mime_type" not in image and "media_type" not in image:
                mime_type = inferred_mime
            return mime_type, b64_part.strip()
        if text:
            return mime_type, text

    raise ValueError("Image attachment must provide base64 string or bytes payload")


def _normalize_history_tool_call(tc: Any, fallback_id: str) -> tuple[str, str, dict[str, Any]]:
    if isinstance(tc, ProviderToolCall):
        return tc.call_id or fallback_id, tc.name, dict(tc.arguments)
    if isinstance(tc, Mapping):
        call_id = str(tc.get("id") or tc.get("call_id") or fallback_id)
        fn = tc.get("function")
        if isinstance(fn, Mapping):
            name = str(fn.get("name", ""))
            args, _, _ = _parse_tool_arguments(fn.get("arguments"))
            return call_id, name, args
        name = str(tc.get("name", ""))
        args, _, _ = _parse_tool_arguments(tc.get("arguments"))
        return call_id, name, args
    return fallback_id, "", {}


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _clone_response(resp: LLMResponse) -> LLMResponse:
    return LLMResponse(
        content=resp.content,
        tool_calls=[
            ProviderToolCall(
                call_id=tc.call_id,
                name=tc.name,
                arguments=copy.deepcopy(tc.arguments),
                raw_arguments=tc.raw_arguments,
                parse_error=tc.parse_error,
            )
            for tc in resp.tool_calls
        ],
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        raw_error=resp.raw_error,
        prompt_usage_missing=resp.prompt_usage_missing,
        completion_usage_missing=resp.completion_usage_missing,
    )


class _BaseHttpProvider:
    def __init__(
        self,
        *,
        timeout: float,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            self._client = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> _BaseHttpProvider:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[dict[str, Any] | None, str | None]:
        try:
            response = self._client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            return None, f"HTTP request failed: {exc}"

        if response.status_code < 200 or response.status_code >= 300:
            body_preview = _truncate_error(response.text)
            return None, f"HTTP {response.status_code}: {body_preview}"

        try:
            data = response.json()
        except ValueError as exc:
            return None, f"Invalid JSON response: {exc}"

        if not isinstance(data, dict):
            return None, "Expected JSON object response from provider"
        return data, None


class OpenAICompatibleProvider(_BaseHttpProvider):
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(timeout=timeout, client=client, transport=transport)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        parsed = urlparse(self.base_url)
        if parsed.path in ("", "/"):
            return f"{self.base_url}/v1/chat/completions"
        return f"{self.base_url}/chat/completions"

    def _format_messages(
        self,
        messages: list[dict[str, Any]],
        images: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if role == "assistant":
                entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": _extract_text_content(content),
                }
                raw_calls = msg.get("tool_calls")
                if raw_calls:
                    entry["tool_calls"] = [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(args, ensure_ascii=False),
                            },
                        }
                        for call_idx, raw_tc in enumerate(raw_calls)
                        for cid, name, args in [
                            _normalize_history_tool_call(raw_tc, f"call_{idx}_{call_idx}")
                        ]
                    ]
                formatted.append(entry)
            elif role == "tool":
                tool_entry: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": str(msg.get("tool_call_id") or msg.get("call_id") or ""),
                    "content": _extract_text_content(content),
                }
                if msg.get("name"):
                    tool_entry["name"] = str(msg["name"])
                formatted.append(tool_entry)
            else:
                if isinstance(content, list):
                    formatted.append({"role": role, "content": copy.deepcopy(content)})
                else:
                    formatted.append({"role": role, "content": _extract_text_content(content)})

        if images:
            image_parts: list[dict[str, Any]] = []
            for img in images:
                mime_type, b64_data = _extract_image_attachment(img)
                image_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64_data}"},
                    }
                )
            if formatted and formatted[-1]["role"] == "user":
                existing = formatted[-1]["content"]
                if isinstance(existing, list):
                    formatted[-1]["content"] = [*existing, *image_parts]
                else:
                    parts: list[dict[str, Any]] = []
                    if existing:
                        parts.append({"type": "text", "text": str(existing)})
                    parts.extend(image_parts)
                    formatted[-1]["content"] = parts
            else:
                formatted.append({"role": "user", "content": image_parts})

        return formatted

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._format_messages(messages, images),
        }
        if max_output_tokens is not None:
            payload["max_completion_tokens"] = max_output_tokens
        if tools:
            payload["tools"] = [
                {"type": "function", "function": _normalize_tool_schema(tool)} for tool in tools
            ]
            payload["tool_choice"] = "auto"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data, err = self._post_json(self._endpoint_url(), payload, headers)
        if err is not None or data is None:
            return LLMResponse(raw_error=err or "Unknown OpenAI provider error")

        usage = data.get("usage") if isinstance(data.get("usage"), Mapping) else {}
        token_usage = _token_usage(
            _usage_count(usage.get("prompt_tokens")), _usage_count(usage.get("completion_tokens")),
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return LLMResponse(raw_error="OpenAI response missing 'choices'", **token_usage)
        first_choice = choices[0]
        message = first_choice.get("message") if isinstance(first_choice, Mapping) else None
        if not isinstance(message, Mapping):
            return LLMResponse(raw_error="OpenAI response missing choice message", **token_usage)

        content = _extract_text_content(message.get("content"))
        tool_calls: list[ProviderToolCall] = []
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list):
            for idx, item in enumerate(raw_calls):
                if not isinstance(item, Mapping):
                    continue
                fn = item.get("function")
                if not isinstance(fn, Mapping):
                    continue
                call_id = str(item.get("id") or f"openai_call_{idx}")
                name = str(fn.get("name") or "")
                args, raw_args, parse_err = _parse_tool_arguments(fn.get("arguments"))
                tool_calls.append(
                    ProviderToolCall(
                        call_id=call_id,
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                        parse_error=parse_err,
                    )
                )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            **token_usage,
        )


class GeminiProvider(_BaseHttpProvider):
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_GEMINI_MODEL,
        base_url: str = DEFAULT_GEMINI_BASE_URL,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(timeout=timeout, client=client, transport=transport)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _endpoint_url(self) -> str:
        return f"{self.base_url}/models/{self.model}:generateContent"

    def _format_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        images: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []

        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user"))
            text = _extract_text_content(msg.get("content"))

            if role == "system":
                if text:
                    system_texts.append(text)
                continue

            if role == "assistant":
                parts: list[dict[str, Any]] = []
                if text:
                    parts.append({"text": text})
                raw_calls = msg.get("tool_calls") or []
                for call_idx, raw_tc in enumerate(raw_calls):
                    _, name, args = _normalize_history_tool_call(
                        raw_tc, f"gemini_hist_{idx}_{call_idx}"
                    )
                    if name:
                        parts.append({"functionCall": {"name": name, "args": args}})
                if parts:
                    contents.append({"role": "model", "parts": parts})
                continue

            if role == "tool":
                tool_name = str(msg.get("name") or "tool")
                response_obj: dict[str, Any]
                try:
                    parsed = json.loads(text) if text.strip() else {}
                    response_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
                except json.JSONDecodeError:
                    response_obj = {"result": text}
                part = {"functionResponse": {"name": tool_name, "response": response_obj}}
                if contents and contents[-1]["role"] == "user":
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})
                continue

            user_parts: list[dict[str, Any]] = []
            if text:
                user_parts.append({"text": text})
            if contents and contents[-1]["role"] == "user":
                contents[-1]["parts"].extend(user_parts)
            else:
                contents.append({"role": "user", "parts": user_parts or [{"text": ""}]})

        if images:
            image_parts: list[dict[str, Any]] = []
            for img in images:
                mime_type, b64_data = _extract_image_attachment(img)
                image_parts.append({"inlineData": {"mimeType": mime_type, "data": b64_data}})
            if contents and contents[-1]["role"] == "user":
                contents[-1]["parts"].extend(image_parts)
            else:
                contents.append({"role": "user", "parts": image_parts})

        payload: dict[str, Any] = {"contents": contents}
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_texts)}]}
        if tools:
            declarations: list[dict[str, Any]] = []
            for tool in tools:
                norm = _normalize_tool_schema(tool)
                declarations.append(
                    {
                        "name": norm["name"],
                        "description": norm["description"],
                        "parameters": _sanitize_gemini_schema(norm["parameters"]),
                    }
                )
            payload["tools"] = [{"functionDeclarations": declarations}]
        return payload

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        payload = self._format_request(messages, tools, images)
        if max_output_tokens is not None:
            payload["generationConfig"] = {"maxOutputTokens": max_output_tokens}
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        data, err = self._post_json(self._endpoint_url(), payload, headers)
        if err is not None or data is None:
            return LLMResponse(raw_error=err or "Unknown Gemini provider error")

        usage = data.get("usageMetadata")
        usage = usage if isinstance(usage, Mapping) else {}
        completion_tokens = _usage_count(usage.get("candidatesTokenCount"))
        thoughts = _usage_count(usage.get("thoughtsTokenCount"))
        if thoughts is not None:
            completion_tokens = (completion_tokens or 0) + thoughts
        total = _usage_count(usage.get("totalTokenCount"))
        prompt = _usage_count(usage.get("promptTokenCount"))
        if total is not None and prompt is not None and total >= prompt:
            completion_tokens = max(completion_tokens or 0, total - prompt)
        token_usage = _token_usage(prompt, completion_tokens)
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return LLMResponse(raw_error="Gemini response missing 'candidates'", **token_usage)
        first = candidates[0]
        content_obj = first.get("content") if isinstance(first, Mapping) else None
        parts = content_obj.get("parts") if isinstance(content_obj, Mapping) else None
        if not isinstance(parts, list):
            parts = []

        text_chunks: list[str] = []
        tool_calls: list[ProviderToolCall] = []
        for idx, part in enumerate(parts):
            if not isinstance(part, Mapping):
                continue
            if isinstance(part.get("text"), str):
                text_chunks.append(part["text"])
            fc = part.get("functionCall")
            if isinstance(fc, Mapping):
                call_id = str(fc.get("id") or f"gemini_call_{idx}")
                name = str(fc.get("name") or "")
                args, raw_args, parse_err = _parse_tool_arguments(fc.get("args"))
                tool_calls.append(
                    ProviderToolCall(
                        call_id=call_id,
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                        parse_error=parse_err,
                    )
                )

        return LLMResponse(
            content="".join(text_chunks),
            tool_calls=tool_calls,
            **token_usage,
        )


class OllamaProvider(_BaseHttpProvider):
    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(timeout=timeout, client=client, transport=transport)
        self.model = model
        self.base_url = base_url.rstrip("/")

    def _endpoint_url(self) -> str:
        if self.base_url.endswith("/api/chat"):
            return self.base_url
        return f"{self.base_url}/api/chat"

    def _format_messages(
        self,
        messages: list[dict[str, Any]],
        images: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user"))
            entry: dict[str, Any] = {
                "role": role,
                "content": _extract_text_content(msg.get("content")),
            }
            if role == "assistant" and msg.get("tool_calls"):
                entry["tool_calls"] = [
                    {
                        "function": {
                            "name": name,
                            "arguments": args,
                        }
                    }
                    for call_idx, raw_tc in enumerate(msg["tool_calls"])
                    for _, name, args in [
                        _normalize_history_tool_call(raw_tc, f"ollama_hist_{idx}_{call_idx}")
                    ]
                ]
            elif role == "tool" and msg.get("name"):
                entry["tool_name"] = str(msg["name"])
            formatted.append(entry)

        if images:
            encoded_images = [_extract_image_attachment(img)[1] for img in images]
            if formatted and formatted[-1]["role"] == "user":
                existing = list(formatted[-1].get("images", []))
                formatted[-1]["images"] = [*existing, *encoded_images]
            else:
                formatted.append({"role": "user", "content": "", "images": encoded_images})

        return formatted

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._format_messages(messages, images),
            "stream": False,
        }
        if max_output_tokens is not None:
            payload["options"] = {"num_predict": max_output_tokens}
        if tools:
            payload["tools"] = [
                {"type": "function", "function": _normalize_tool_schema(tool)} for tool in tools
            ]

        headers = {"Content-Type": "application/json"}
        data, err = self._post_json(self._endpoint_url(), payload, headers)
        if err is not None or data is None:
            return LLMResponse(raw_error=err or "Unknown Ollama provider error")

        token_usage = _token_usage(
            _usage_count(data.get("prompt_eval_count")), _usage_count(data.get("eval_count")),
        )
        message = data.get("message")
        if not isinstance(message, Mapping):
            return LLMResponse(raw_error="Ollama response missing 'message'", **token_usage)

        content = _extract_text_content(message.get("content"))
        tool_calls: list[ProviderToolCall] = []
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list):
            for idx, item in enumerate(raw_calls):
                if not isinstance(item, Mapping):
                    continue
                fn = item.get("function")
                if not isinstance(fn, Mapping):
                    continue
                call_id = str(item.get("id") or f"ollama_call_{idx}")
                name = str(fn.get("name") or "")
                args, raw_args, parse_err = _parse_tool_arguments(fn.get("arguments"))
                tool_calls.append(
                    ProviderToolCall(
                        call_id=call_id,
                        name=name,
                        arguments=args,
                        raw_arguments=raw_args,
                        parse_error=parse_err,
                    )
                )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            **token_usage,
        )


class MockLLMProvider:
    def __init__(
        self,
        responses: Sequence[LLMResponse] | None = None,
        *,
        default_response: LLMResponse | None = None,
        repeat_last: bool = False,
        responder: Callable[
            [list[dict[str, Any]], list[dict[str, Any]] | None, list[dict[str, Any]] | None],
            LLMResponse,
        ]
        | None = None,
    ) -> None:
        self._responses: list[LLMResponse] = list(responses) if responses is not None else []
        self._default_response = default_response
        self._repeat_last = repeat_last
        self._responder = responder
        self._index = 0
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        *,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "images": copy.deepcopy(images),
                "max_output_tokens": max_output_tokens,
            }
        )
        if self._responder is not None:
            return _clone_response(self._responder(messages, tools, images))
        if self._index < len(self._responses):
            resp = self._responses[self._index]
            self._index += 1
            return _clone_response(resp)
        if self._repeat_last and self._responses:
            return _clone_response(self._responses[-1])
        if self._default_response is not None:
            return _clone_response(self._default_response)
        return LLMResponse(
            content='{"translations": []}',
        )


def build_provider_from_env(env: Mapping[str, str] | None = None) -> LLMProvider:
    source = os.environ if env is None else env
    provider_name = str(source.get("MANGA_AGENT_PROVIDER", "")).strip().lower()
    if not provider_name:
        raise ValueError(
            "MANGA_AGENT_PROVIDER must be set to one of: openai, gemini, ollama, mock"
        )

    model_override = str(source.get("MANGA_AGENT_MODEL", "")).strip()

    if provider_name == "mock":
        return MockLLMProvider()

    if provider_name == "openai":
        api_key = str(source.get("OPENAI_API_KEY", "")).strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when MANGA_AGENT_PROVIDER=openai")
        base_url = str(source.get("OPENAI_BASE_URL", "")).strip() or DEFAULT_OPENAI_BASE_URL
        model = model_override or DEFAULT_OPENAI_MODEL
        return OpenAICompatibleProvider(api_key=api_key, model=model, base_url=base_url)

    if provider_name == "gemini":
        api_key = str(source.get("GEMINI_API_KEY", "")).strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when MANGA_AGENT_PROVIDER=gemini")
        base_url = str(source.get("GEMINI_BASE_URL", "")).strip() or DEFAULT_GEMINI_BASE_URL
        model = model_override or DEFAULT_GEMINI_MODEL
        return GeminiProvider(api_key=api_key, model=model, base_url=base_url)

    if provider_name == "ollama":
        base_url = str(source.get("OLLAMA_BASE_URL", "")).strip() or DEFAULT_OLLAMA_BASE_URL
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"Invalid OLLAMA_BASE_URL: {base_url!r}")
        model = model_override or DEFAULT_OLLAMA_MODEL
        return OllamaProvider(model=model, base_url=base_url)

    raise ValueError(
        f"Unsupported MANGA_AGENT_PROVIDER: {provider_name!r} "
        "(expected one of: openai, gemini, ollama, mock)"
    )


__all__ = [
    "DEFAULT_GEMINI_BASE_URL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "GeminiProvider",
    "LLMProvider",
    "LLMResponse",
    "MockLLMProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ProviderToolCall",
    "build_provider_from_env",
]
