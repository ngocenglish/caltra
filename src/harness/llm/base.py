"""Abstract LLMProvider interface with Extended Thinking support and retry helpers."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, TypeVar

import httpx
from pydantic import BaseModel

from harness.schemas import ChatMessage, LLMResponse

T = TypeVar("T")
DeltaCallback = Callable[[str], None]


class ToolSpec(BaseModel):
    """Vendor-neutral JSON Schema specification for a tool."""

    name: str
    description: str
    parameters: dict[str, Any]


class LLMError(RuntimeError):
    """Raised when an LLM API call fails after retries."""


class LLMProvider(ABC):
    """Model-agnostic brain interface for the Agent Harness."""

    provider_name: str = "base"
    model_name: str = ""

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
    ) -> LLMResponse:
        """Send conversation state and available tools to the underlying model."""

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
        """Stream response deltas when supported by provider, defaulting to generate()."""
        resp = await self.generate(
            system_prompt=system_prompt,
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_budget_tokens=thinking_budget_tokens,
        )
        if resp.thinking and on_thinking_delta is not None:
            on_thinking_delta(resp.thinking)
        if resp.content and on_text_delta is not None:
            on_text_delta(resp.content)
        return resp


async def with_http_retries(
    fn: Callable[[], Awaitable[T]],
    max_attempts: int = 3,
    base_delay: float = 1.0,
) -> T:
    """Retry transient HTTP 429/5xx and network timeouts with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            status = exc.response.status_code
            if status not in (408, 429, 500, 502, 503, 504, 529) or attempt == max_attempts:
                body = exc.response.text[:600]
                raise LLMError(f"HTTP {status} from LLM API: {body}") from exc
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_exc = exc
            if attempt == max_attempts:
                raise LLMError(f"Network error contacting LLM API: {exc}") from exc
        await asyncio.sleep(base_delay * (2 ** (attempt - 1)))
    raise LLMError(f"LLM call failed: {last_exc}")
