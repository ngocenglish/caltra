"""Native Anthropic Claude Messages API adapter with Prompt Caching, Extended Thinking & Tool Use."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from harness.llm.base import DeltaCallback, LLMError, LLMProvider, ToolSpec, with_http_retries
from harness.schemas import ChatMessage, LLMResponse, TokenUsage, ToolCall


class AnthropicProvider(LLMProvider):
    """Adapter for Anthropic Claude models (Claude Opus/Sonnet/Haiku 4.x)."""

    provider_name = "anthropic"

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        self.model_name = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.base_url = (
            base_url or os.getenv("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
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
            raise LLMError("Missing ANTHROPIC_API_KEY environment variable.")

        effective_max_tokens = max_tokens
        effective_temp = temperature
        thinking_cfg: dict[str, Any] | None = None

        if thinking_budget_tokens >= 1024:
            effective_temp = 1.0  # Required by Anthropic Extended Thinking API
            if effective_max_tokens <= thinking_budget_tokens:
                effective_max_tokens = thinking_budget_tokens + 4096
            thinking_cfg = {"type": "enabled", "budget_tokens": thinking_budget_tokens}

        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": effective_max_tokens,
            "temperature": effective_temp,
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": self._convert_messages(messages, preserve_thinking=bool(thinking_cfg)),
        }
        if thinking_cfg:
            payload["thinking"] = thinking_cfg

        if tools:
            tool_defs = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]
            # Cache the final tool schema block for multi-turn efficiency!
            tool_defs[-1]["cache_control"] = {"type": "ephemeral"}
            payload["tools"] = tool_defs

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        async def _call() -> dict[str, Any]:
            async with httpx.AsyncClient(timeout=180.0) as client:
                resp = await client.post(
                    f"{self.base_url}/v1/messages", headers=headers, json=payload
                )
                resp.raise_for_status()
                return resp.json()

        data = await with_http_retries(_call)
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        thinking_sig: str | None = None
        tool_calls: list[ToolCall] = []

        for block in data.get("content", []):
            btype = block.get("type")
            if btype == "thinking":
                thinking_parts.append(block.get("thinking", ""))
                thinking_sig = block.get("signature") or thinking_sig
            elif btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block["id"],
                        name=block["name"],
                        arguments=block.get("input") or {},
                    )
                )

        usage_raw = data.get("usage", {})
        cached_read = usage_raw.get("cache_read_input_tokens", 0)
        usage = TokenUsage(
            input_tokens=usage_raw.get("input_tokens", 0)
            + usage_raw.get("cache_creation_input_tokens", 0)
            + cached_read,
            output_tokens=usage_raw.get("output_tokens", 0),
            cached_input_tokens=cached_read,
        )

        return LLMResponse(
            content="\n".join(p for p in text_parts if p).strip(),
            thinking="\n".join(t for t in thinking_parts if t).strip(),
            thinking_signature=thinking_sig,
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=data.get("stop_reason") or "end_turn",
            raw_model=data.get("model", self.model_name),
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
            raise LLMError("Missing ANTHROPIC_API_KEY environment variable.")

        effective_max_tokens = max_tokens
        effective_temp = temperature
        thinking_cfg: dict[str, Any] | None = None

        if thinking_budget_tokens >= 1024:
            effective_temp = 1.0
            if effective_max_tokens <= thinking_budget_tokens:
                effective_max_tokens = thinking_budget_tokens + 4096
            thinking_cfg = {"type": "enabled", "budget_tokens": thinking_budget_tokens}

        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": effective_max_tokens,
            "temperature": effective_temp,
            "stream": True,
            "system": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": self._convert_messages(messages, preserve_thinking=bool(thinking_cfg)),
        }
        if thinking_cfg:
            payload["thinking"] = thinking_cfg

        if tools:
            tool_defs = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters,
                }
                for t in tools
            ]
            tool_defs[-1]["cache_control"] = {"type": "ephemeral"}
            payload["tools"] = tool_defs

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        blocks: dict[int, dict[str, Any]] = {}
        input_tokens = 0
        cache_create = 0
        cache_read = 0
        output_tokens = 0
        stop_reason = "end_turn"
        raw_model = self.model_name

        async with httpx.AsyncClient(timeout=180.0) as client:
            async with client.stream(
                "POST", f"{self.base_url}/v1/messages", headers=headers, json=payload
            ) as resp:
                if resp.status_code >= 400:
                    err_body = (await resp.aread()).decode("utf-8", errors="replace")[:600]
                    raise LLMError(f"HTTP {resp.status_code} from Anthropic API: {err_body}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_data = line[5:].strip()
                    if not raw_data or raw_data == "[DONE]":
                        continue
                    try:
                        evt = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    etype = evt.get("type")
                    if etype == "message_start":
                        msg_obj = evt.get("message") or {}
                        raw_model = msg_obj.get("model") or raw_model
                        u = msg_obj.get("usage") or {}
                        input_tokens = int(u.get("input_tokens", 0))
                        cache_create = int(u.get("cache_creation_input_tokens", 0))
                        cache_read = int(u.get("cache_read_input_tokens", 0))
                    elif etype == "content_block_start":
                        idx = int(evt.get("index", len(blocks)))
                        cb = dict(evt.get("content_block") or {})
                        cb.setdefault("text", "")
                        cb.setdefault("thinking", "")
                        cb.setdefault("signature", "")
                        cb["input_json_parts"] = []
                        blocks[idx] = cb
                    elif etype == "content_block_delta":
                        idx = int(evt.get("index", 0))
                        cb = blocks.setdefault(
                            idx, {"type": "text", "text": "", "thinking": "", "signature": "", "input_json_parts": []}
                        )
                        delta = evt.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta":
                            piece = str(delta.get("text") or "")
                            cb["text"] += piece
                            if piece and on_text_delta is not None:
                                on_text_delta(piece)
                        elif dtype == "thinking_delta":
                            piece = str(delta.get("thinking") or "")
                            cb["thinking"] += piece
                            if piece and on_thinking_delta is not None:
                                on_thinking_delta(piece)
                        elif dtype == "signature_delta":
                            cb["signature"] += str(delta.get("signature") or "")
                        elif dtype == "input_json_delta":
                            cb["input_json_parts"].append(str(delta.get("partial_json") or ""))
                    elif etype == "message_delta":
                        delta = evt.get("delta") or {}
                        stop_reason = delta.get("stop_reason") or stop_reason
                        u = evt.get("usage") or {}
                        if "output_tokens" in u:
                            output_tokens = int(u["output_tokens"])

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        thinking_sig: str | None = None
        tool_calls: list[ToolCall] = []

        for idx in sorted(blocks):
            cb = blocks[idx]
            btype = cb.get("type")
            if btype == "thinking":
                thinking_parts.append(cb.get("thinking", ""))
                thinking_sig = cb.get("signature") or thinking_sig
            elif btype == "text":
                text_parts.append(cb.get("text", ""))
            elif btype == "tool_use":
                raw_json = "".join(cb.get("input_json_parts") or [])
                args = cb.get("input") or {}
                if raw_json:
                    try:
                        parsed = json.loads(raw_json)
                        if isinstance(parsed, dict):
                            args = parsed
                    except json.JSONDecodeError:
                        args = {"_raw": raw_json}
                tool_calls.append(
                    ToolCall(id=cb["id"], name=cb["name"], arguments=args)
                )

        usage = TokenUsage(
            input_tokens=input_tokens + cache_create + cache_read,
            output_tokens=output_tokens,
            cached_input_tokens=cache_read,
        )
        return LLMResponse(
            content="\n".join(p for p in text_parts if p).strip(),
            thinking="\n".join(t for t in thinking_parts if t).strip(),
            thinking_signature=thinking_sig,
            tool_calls=tool_calls,
            usage=usage,
            stop_reason=stop_reason,
            raw_model=raw_model,
        )

    @staticmethod
    def _convert_messages(
        messages: list[ChatMessage], preserve_thinking: bool = False
    ) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "user":
                if not msg.attachments:
                    converted.append({"role": "user", "content": msg.content})
                else:
                    user_blocks: list[dict[str, Any]] = []
                    extra_texts: list[str] = []
                    for att in msg.attachments:
                        if (att.media_type.startswith("image/") or att.media_type == "application/pdf") and att.data_base64:
                            block_type = "document" if att.media_type == "application/pdf" else "image"
                            user_blocks.append(
                                {
                                    "type": block_type,
                                    "source": {
                                        "type": "base64",
                                        "media_type": att.media_type,
                                        "data": att.data_base64,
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
                        user_blocks.append({"type": "text", "text": text_body})
                    converted.append(
                        {"role": "user", "content": user_blocks or [{"type": "text", "text": "..."}]}
                    )
            elif msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if preserve_thinking and msg.thinking and msg.thinking_signature:
                    blocks.append(
                        {
                            "type": "thinking",
                            "thinking": msg.thinking,
                            "signature": msg.thinking_signature,
                        }
                    )
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for tc in msg.tool_calls:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                converted.append(
                    {"role": "assistant", "content": blocks or [{"type": "text", "text": "..."}]}
                )
            elif msg.role == "tool":
                result_blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": tr.tool_call_id,
                        "content": tr.output,
                        "is_error": tr.is_error,
                    }
                    for tr in msg.tool_results
                ]
                converted.append({"role": "user", "content": result_blocks})

        # Multi-turn prompt caching breakpoint on prior context boundary
        if len(converted) >= 2:
            target = converted[-2]
            c = target.get("content")
            if isinstance(c, str):
                target["content"] = [
                    {"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}
                ]
            elif isinstance(c, list) and c and isinstance(c[-1], dict):
                c[-1]["cache_control"] = {"type": "ephemeral"}
        return converted
