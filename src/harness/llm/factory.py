"""Factory mapping RoleModelConfig to concrete LLMProvider instances."""

from __future__ import annotations

import os

from harness.config import RoleModelConfig
from harness.llm.anthropic import AnthropicProvider
from harness.llm.base import LLMProvider
from harness.llm.gemini import GeminiProvider
from harness.llm.mock import ScriptedMockProvider
from harness.llm.openai_compat import OpenAICompatibleProvider


def create_provider(cfg: RoleModelConfig, shared_mock: ScriptedMockProvider | None = None) -> LLMProvider:
    """Instantiate the configured LLMProvider for a role."""
    api_key = os.getenv(cfg.api_key_env) if cfg.api_key_env else None

    if cfg.provider == "anthropic":
        return AnthropicProvider(model=cfg.model, api_key=api_key, base_url=cfg.base_url)
    if cfg.provider == "gemini":
        return GeminiProvider(model=cfg.model, api_key=api_key, base_url=cfg.base_url)
    if cfg.provider == "openai":
        return OpenAICompatibleProvider(
            model=cfg.model, api_key=api_key, base_url=cfg.base_url, is_local=False
        )
    if cfg.provider == "ollama":
        return OpenAICompatibleProvider(
            model=cfg.model, api_key=api_key, base_url=cfg.base_url, is_local=True
        )
    if cfg.provider == "mock":
        return shared_mock or ScriptedMockProvider(model=cfg.model)

    raise ValueError(f"Unsupported LLM provider: {cfg.provider}")
