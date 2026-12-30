"""Automatic multi-provider failover with per-provider circuit breaker."""

from __future__ import annotations

import time

from harness.llm.base import DeltaCallback, LLMError, LLMProvider, ToolSpec
from harness.schemas import ChatMessage, LLMResponse


class FallbackLLMProvider(LLMProvider):
    """Wraps ordered LLMProviders and automatically fails over on LLMError."""

    def __init__(
        self,
        providers: list[LLMProvider],
        *,
        failure_threshold: int = 2,
        cooldown_sec: float = 60.0,
    ) -> None:
        if not providers:
            raise ValueError("FallbackLLMProvider requires at least one LLMProvider.")
        self.providers = providers
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_sec = max(1.0, cooldown_sec)
        self._failures = [0 for _ in providers]
        self._open_until = [0.0 for _ in providers]
        self.active_index = 0
        self.provider_name = providers[0].provider_name
        self.model_name = providers[0].model_name

    def _candidate_indices(self) -> list[int]:
        now = time.monotonic()
        healthy = [i for i, until in enumerate(self._open_until) if now >= until]
        return healthy if healthy else list(range(len(self.providers)))

    def _record_success(self, idx: int) -> None:
        self._failures[idx] = 0
        self._open_until[idx] = 0.0
        self.active_index = idx
        self.provider_name = self.providers[idx].provider_name
        self.model_name = self.providers[idx].model_name

    def _record_failure(self, idx: int) -> None:
        self._failures[idx] += 1
        if self._failures[idx] >= self.failure_threshold:
            self._open_until[idx] = time.monotonic() + self.cooldown_sec

    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
    ) -> LLMResponse:
        last_exc: Exception | None = None
        for idx in self._candidate_indices():
            prov = self.providers[idx]
            try:
                resp = await prov.generate(
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    thinking_budget_tokens=thinking_budget_tokens,
                )
                self._record_success(idx)
                return resp
            except LLMError as exc:
                last_exc = exc
                self._record_failure(idx)
        raise LLMError(f"All {len(self.providers)} providers failed; last error: {last_exc}")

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
        last_exc: Exception | None = None
        for idx in self._candidate_indices():
            prov = self.providers[idx]
            try:
                resp = await prov.generate_stream(
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    thinking_budget_tokens=thinking_budget_tokens,
                    on_text_delta=on_text_delta,
                    on_thinking_delta=on_thinking_delta,
                )
                self._record_success(idx)
                return resp
            except LLMError as exc:
                last_exc = exc
                self._record_failure(idx)
        raise LLMError(f"All {len(self.providers)} providers failed; last error: {last_exc}")
