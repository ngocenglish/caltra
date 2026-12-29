"""OpenAI & Local LLM (Ollama, vLLM, LM Studio, OpenRouter) adapter with reasoning_effort."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import httpx

from harness.llm.base import LLMError, LLMProvider, ToolSpec, with_http_retries
from harness.schemas import ChatMessage, LLMResponse, TokenUsage, ToolCall


class OpenAICompatibleProvider(LLMProvider):
    """Adapter for OpenAI API and any OpenAI-compatible server (Ollama, vLLM, OpenRouter)."""

    def __init__(
        self,
        model: str = "gpt-4.1",
        api_key: str | None = None,
        base_url: str | None = None,
        is_local: bool = False,
    ) -> None:
        self.provider_name = "ollama" if is_local else "openai"
        self.model_name = model
        self.is_local = is_local
        if is_local:
            self.base_url = (
                base_url or os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
            ).rstrip("/")
            self.api_key = api_key or os.getenv("OLLAMA_API_KEY", "ollama")
        else:
            self.base_url = (
                base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
            ).rstrip("/")
            self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")

    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
    ) -> LLMResponse:
        if not self.is_local and not self.api_key:
            raise LLMError("Missing OPENAI_API_KEY environment variable.")

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": self._convert_messages(system_prompt, messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if thinking_budget_tokens > 0 and any(
            tag in self.model_name.lower() for tag in ("o1", "o3", "o4", "gpt-5", "r1", "qwq")
        ):
            effort = "high" if thinking_budget_tokens >= 8192 else ("medium" if thinking_budget_tokens >= 2048 else "low")
            payload["reasoning_effort"] = effort

        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]

        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"

        async def _call() -> dict[str, Any]:
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions", headers=headers, json=payload
                )
                resp.raise_for_status()
                return resp.json()

        data = await with_http_retries(_call)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {})

        tool_calls: list[ToolCall] = []
        for raw_tc in msg.get("tool_calls") or []:
            fn = raw_tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                parsed_args = {"_raw": raw_args}
            tool_calls.append(
                ToolCall(
                    id=raw_tc.get("id") or f"call_{uuid.uuid4().hex[:10]}",
                    name=fn.get("name", ""),
                    arguments=parsed_args if isinstance(parsed_args, dict) else {},
                )
            )

        usage_raw = data.get("usage") or {}
        comp_details = usage_raw.get("completion_tokens_details") or {}
        usage = TokenUsage(
            input_tokens=usage_raw.get("prompt_tokens", 0),
            output_tokens=usage_raw.get("completion_tokens", 0),
            thinking_tokens=comp_details.get("reasoning_tokens", 0),
        )

        return LLMResponse(
            content=(msg.get("content") or "").strip(),
            thinking=(msg.get("reasoning_content") or "").strip(),
            tool_calls=tool_calls,
            usage=usage,
            stop_reason="tool_use" if tool_calls else (choice.get("finish_reason") or "end_turn"),
            raw_model=data.get("model", self.model_name),
        )

    @staticmethod
    def _convert_messages(
        system_prompt: str, messages: list[ChatMessage]
    ) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg.role == "user":
                if not msg.attachments:
                    converted.append({"role": "user", "content": msg.content})
                else:
                    user_content: list[dict[str, Any]] = []
                    extra_texts: list[str] = []
                    for att in msg.attachments:
                        if att.media_type.startswith("image/") and att.data_base64:
                            user_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:{att.media_type};base64,{att.data_base64}"
                                    },
                                }
                            )
                        elif att.text_content is not None:
                            extra_texts.append(f"[Attached File: {att.name}]\n{att.text_content}")
                    text_body = msg.content
                    if extra_texts:
                        joined = "\n\n".join(extra_texts)
                        text_body = f"{text_body}\n\n{joined}".strip() if text_body else joined
                    if text_body:
                        user_content.insert(0, {"type": "text", "text": text_body})
                    converted.append(
                        {"role": "user", "content": user_content or [{"type": "text", "text": "..."}]}
                    )
            elif msg.role == "assistant":
                entry: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
                if msg.tool_calls:
                    entry["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in msg.tool_calls
                    ]
                converted.append(entry)
            elif msg.role == "tool":
                for tr in msg.tool_results:
                    converted.append(
                        {
                            "role": "tool",
                            "tool_call_id": tr.tool_call_id,
                            "content": tr.output,
                        }
                    )
        return converted
