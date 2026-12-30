"""Native Google Gemini generateContent API adapter with thinkingConfig & function calling."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import httpx

from harness.llm.base import DeltaCallback, LLMError, LLMProvider, ToolSpec, with_http_retries
from harness.schemas import ChatMessage, LLMResponse, TokenUsage, ToolCall


class GeminiProvider(LLMProvider):
    """Adapter for Google Gemini models (gemini-2.5-pro, gemini-2.5-flash, etc.)."""

    provider_name = "gemini"

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        self.base_url = (
            base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")

    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")

        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if thinking_budget_tokens > 0:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget_tokens}

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": self._convert_messages(messages),
            "generationConfig": gen_cfg,
        }

        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": _sanitize_schema_for_gemini(t.parameters),
                        }
                        for t in tools
                    ]
                }
            ]

        url = f"{self.base_url}/models/{self.model_name}:generateContent"

        async def _call() -> dict[str, Any]:
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(
                    url,
                    headers={"x-goog-api-key": self.api_key, "content-type": "application/json"},
                    json=payload,
                )
                resp.raise_for_status()
                return resp.json()

        data = await with_http_retries(_call)
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMError(f"Gemini returned no candidates: {data}")

        parts = candidates[0].get("content", {}).get("parts", [])
        text_parts: list[str] = []
        thought_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for part in parts:
            if part.get("thought") and part.get("text"):
                thought_parts.append(part["text"])
            elif "text" in part and part["text"]:
                text_parts.append(part["text"])
            if "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCall(
                        id=f"call_{uuid.uuid4().hex[:10]}",
                        name=fc["name"],
                        arguments=fc.get("args") or {},
                    )
                )

        usage_meta = data.get("usageMetadata", {})
        usage = TokenUsage(
            input_tokens=usage_meta.get("promptTokenCount", 0),
            output_tokens=usage_meta.get("candidatesTokenCount", 0),
            thinking_tokens=usage_meta.get("thoughtsTokenCount", 0),
            cached_input_tokens=usage_meta.get("cachedContentTokenCount", 0),
        )

        return LLMResponse(
            content="\n".join(text_parts).strip(),
            thinking="\n".join(thought_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason="tool_use" if tool_calls else "end_turn",
            raw_model=self.model_name,
        )

    async def generate_stream(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
        *,
        on_text_delta: DeltaCallback | None = None,
        on_thinking_delta: DeltaCallback | None = None,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.")

        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if thinking_budget_tokens > 0:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget_tokens}

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": self._convert_messages(messages),
            "generationConfig": gen_cfg,
        }
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": _sanitize_schema_for_gemini(t.parameters),
                        }
                        for t in tools
                    ]
                }
            ]

        url = f"{self.base_url}/models/{self.model_name}:streamGenerateContent?alt=sse"
        text_parts: list[str] = []
        thought_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        usage_meta: dict[str, Any] = {}

        async with httpx.AsyncClient(timeout=180.0) as client:
            async with client.stream(
                "POST",
                url,
                headers={"x-goog-api-key": self.api_key, "content-type": "application/json"},
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:600]
                    raise LLMError(f"HTTP {resp.status_code} from Gemini API: {err_body}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_data = line[5:].strip()
                    if not raw_data or raw_data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usageMetadata"):
                        usage_meta = chunk["usageMetadata"]
                    candidates = chunk.get("candidates") or []
                    if not candidates:
                        continue
                    for part in candidates[0].get("content", {}).get("parts", []):
                        if part.get("thought") and part.get("text"):
                            piece = part["text"]
                            thought_parts.append(piece)
                            if on_thinking_delta is not None:
                                on_thinking_delta(piece)
                        elif part.get("text"):
                            piece = part["text"]
                            text_parts.append(piece)
                            if on_text_delta is not None:
                                on_text_delta(piece)
                        if "functionCall" in part:
                            fc = part["functionCall"]
                            tool_calls.append(
                                ToolCall(
                                    id=f"call_{uuid.uuid4().hex[:10]}",
                                    name=fc["name"],
                                    arguments=fc.get("args") or {},
                                )
                            )

        usage = TokenUsage(
            input_tokens=int(usage_meta.get("promptTokenCount", 0)),
            output_tokens=int(usage_meta.get("candidatesTokenCount", 0)),
            thinking_tokens=int(usage_meta.get("thoughtsTokenCount", 0)),
            cached_input_tokens=int(usage_meta.get("cachedContentTokenCount", 0)),
        )
        return LLMResponse(
            content="".join(text_parts).strip(),
            thinking="".join(thought_parts).strip(),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason="tool_use" if tool_calls else "end_turn",
            raw_model=self.model_name,
        )

    @staticmethod
    def _convert_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        contents: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "user":
                if not msg.attachments:
                    contents.append({"role": "user", "parts": [{"text": msg.content}]})
                else:
                    user_parts: list[dict[str, Any]] = []
                    extra_texts: list[str] = []
                    for att in msg.attachments:
                        if (att.media_type.startswith("image/") or att.media_type == "application/pdf") and att.data_base64:
                            user_parts.append(
                                {
                                    "inlineData": {
                                        "mimeType": att.media_type,
                                        "data": att.data_base64,
                                    }
                                }
                            )
                        elif att.text_content is not None:
                            extra_texts.append(f"[Attached File: {att.name}]\n{att.text_content}")
                    text_body = msg.content
                    if extra_texts:
                        joined = "\n\n".join(extra_texts)
                        text_body = f"{text_body}\n\n{joined}".strip() if text_body else joined
                    if text_body:
                        user_parts.insert(0, {"text": text_body})
                    contents.append({"role": "user", "parts": user_parts or [{"text": "..."}]})
            elif msg.role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.content:
                    parts.append({"text": msg.content})
                for tc in msg.tool_calls:
                    parts.append({"functionCall": {"name": tc.name, "args": tc.arguments}})
                contents.append({"role": "model", "parts": parts or [{"text": "..."}]})
            elif msg.role == "tool":
                parts = [
                    {
                        "functionResponse": {
                            "name": tr.name,
                            "response": {"result": tr.output, "is_error": tr.is_error},
                        }
                    }
                    for tr in msg.tool_results
                ]
                contents.append({"role": "user", "parts": parts})
        return contents


def _sanitize_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip JSON Schema keys unsupported by Gemini functionDeclarations."""
    disallowed = {"additionalProperties", "$schema", "title", "default"}
    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in disallowed:
            continue
        if isinstance(v, dict):
            cleaned[k] = _sanitize_schema_for_gemini(v)
        elif isinstance(v, list):
            cleaned[k] = [_sanitize_schema_for_gemini(i) if isinstance(i, dict) else i for i in v]
        else:
            cleaned[k] = v
    return cleaned
