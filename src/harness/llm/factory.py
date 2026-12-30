"""Factory mapping RoleModelConfig (plus optional fallbacks) to LLMProvider instances."""

from __future__ import annotations

import os

from harness.config import FallbackProviderConfig, ProviderType, RoleModelConfig
from harness.llm.anthropic import AnthropicProvider
from harness.llm.base import LLMProvider
from harness.llm.fallback import FallbackLLMProvider
from harness.llm.gemini import GeminiProvider
from harness.llm.mock import ScriptedMockProvider
from harness.llm.openai_compat import OpenAICompatibleProvider


def _build_single_provider(
    provider: ProviderType,
    model: str,
    api_key_env: str | None = None,
    base_url: str | None = None,
    shared_mock: ScriptedMockProvider | None = None,
) -> LLMProvider:
    api_key = os.getenv(api_key_env) if api_key_env else None
    if provider == "anthropic":
        return AnthropicProvider(model=model, api_key=api_key, base_url=base_url)
    if provider == "gemini":
        return GeminiProvider(model=model, api_key=api_key, base_url=base_url)
    if provider == "openai":
        return OpenAICompatibleProvider(
            model=model, api_key=api_key, base_url=base_url, is_local=False
        )
    if provider == "ollama":
        return OpenAICompatibleProvider(
            model=model, api_key=api_key, base_url=base_url, is_local=True
        )
    if provider == "mock":
        return shared_mock or ScriptedMockProvider(model=model)
    raise ValueError(f"Unsupported LLM provider: {provider}")


def create_provider(
    cfg: RoleModelConfig, shared_mock: ScriptedMockProvider | None = None
) -> LLMProvider:
    """Instantiate the configured LLMProvider (wrapping fallbacks when specified)."""
    primary = _build_single_provider(
        cfg.provider,
        cfg.model,
        api_key_env=cfg.api_key_env,
        base_url=cfg.base_url,
        shared_mock=shared_mock,
    )
    if not cfg.fallbacks:
        return primary

    chain: list[LLMProvider] = [primary]
    for fb in cfg.fallbacks:
        if isinstance(fb, FallbackProviderConfig):
            chain.append(
                _build_single_provider(
                    fb.provider,
                    fb.model,
                    api_key_env=fb.api_key_env,
                    base_url=fb.base_url,
                    shared_mock=shared_mock,
                )
            )
    return FallbackLLMProvider(chain)
