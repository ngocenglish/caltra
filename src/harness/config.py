"""
Full Anthropic-grade Configuration System:
- Per-role LLM routing + Extended Thinking + Dynamic Complexity Router
- Adaptive Context Strategy (fresh_reset vs hybrid_compaction)
- Toggleable Harness Scaffolding (Sprint Contract Negotiation, Multi-Evaluator Voting, Parallel Worktrees)
- Credential-scrubbed Sandbox + Dev-Server settings
- Deterministic Lifecycle Hooks (PreToolUse, PostToolUse, PreSprint, PostSprint, OnStop)
- External MCP (Model Context Protocol) Stdio Server connections
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ProviderType = Literal["anthropic", "gemini", "openai", "ollama", "mock"]
ContextStrategy = Literal["fresh_reset", "hybrid_compaction"]


class FallbackProviderConfig(BaseModel):
    """Backup provider/model tried automatically if the primary provider fails repeatedly."""

    provider: ProviderType = "openai"
    model: str = "gpt-4.1-mini"
    api_key_env: str | None = None
    base_url: str | None = None


class RoleModelConfig(BaseModel):
    """LLM settings for a specific agent role in the harness."""

    provider: ProviderType = "anthropic"
    model: str = "claude-sonnet-4-6"
    fast_model: str | None = None  # Used by ComplexityRouter / lightweight subagents
    temperature: float = 0.2
    max_tokens: int = 8192
    thinking_budget_tokens: int = 0  # >0 enables Anthropic Extended Thinking / Gemini thinkingBudget / OpenAI reasoning
    api_key_env: str | None = None
    base_url: str | None = None
    fallbacks: list[FallbackProviderConfig] = Field(default_factory=list)


class LoopConfig(BaseModel):
    """Controls the deterministic agentic loop, compaction, and subagents."""

    max_turns_per_session: int = 35
    max_context_tokens: int = 140_000
    compaction_trigger_tokens: int = 80_000
    context_strategy: ContextStrategy = "hybrid_compaction"
    keep_recent_messages_on_compact: int = 6
    max_identical_tool_calls: int = 3
    tool_output_max_chars: int = 16_000
    enable_subagents: bool = True
    max_subagent_turns: int = 12
    max_session_cost_usd: float = 0.0
    max_session_total_tokens: int = 0


class SandboxConfig(BaseModel):
    """Hands plane isolation: workspace jail, credential scrubbing, shell & dev-server limits."""

    allow_shell: bool = True
    scrub_secret_env_vars: bool = True
    extra_scrubbed_env_patterns: list[str] = Field(
        default_factory=lambda: ["_API_KEY", "_SECRET", "_TOKEN", "_PASSWORD", "AWS_SECRET"]
    )
    command_timeout_sec: int = 45
    max_background_servers: int = 2
    use_docker_sandbox: bool = False
    docker_image: str = "python:3.12-slim"
    docker_network_disabled: bool = True
    docker_memory_limit: str = "1g"
    docker_cpu_limit: str = "2.0"
    use_os_sandbox: bool = False
    os_sandbox_block_network: bool = True
    blocked_patterns: list[str] = Field(
        default_factory=lambda: [
            "rm -rf /",
            "Remove-Item -Recurse -Force C:\\",
            "shutdown ",
            "format ",
            "mkfs",
            "git push --force",
            "git reset --hard origin",
        ]
    )


class RubricThresholdsConfig(BaseModel):
    """Hard per-dimension minimum scores (if ANY dimension < floor, the entire sprint fails)."""

    weighted_pass_threshold: float = 7.5
    min_functional_correctness: float = 7.0
    min_acceptance_criteria: float = 7.5
    min_verification_evidence: float = 7.0
    min_code_quality_and_safety: float = 6.5
    min_product_depth_and_ux: float = 6.5


class ShellHookRule(BaseModel):
    """Claude-Code-style deterministic shell hook triggered on lifecycle events."""

    event: Literal["PreToolUse", "PostToolUse", "PreSprint", "PostSprint", "OnStop"]
    matcher: str = "*"  # Tool name glob/regex (e.g., "write_file|edit_file" or "*")
    command: str  # Shell command executed; exit code 2 blocks PreToolUse!
    timeout_sec: int = 20


class MCPServerConfig(BaseModel):
    """Configuration for an external Model Context Protocol (MCP) stdio or Streamable HTTP server."""

    name: str
    transport: Literal["stdio", "http"] = "stdio"
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    bearer_token_env: str | None = None
    enabled: bool = True


class TelemetryConfig(BaseModel):
    """Optional OpenTelemetry (OTLP/HTTP JSON) exporter configuration."""

    otlp_endpoint: str | None = None
    otlp_headers: dict[str, str] = Field(default_factory=dict)
    service_name: str = "caltra-harness"


class RolesConfig(BaseModel):
    """Allows routing different models (and Extended Thinking budgets) per role."""

    planner: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(
            provider="anthropic", model="claude-opus-4-6", thinking_budget_tokens=4096
        )
    )
    initializer: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(provider="anthropic", model="claude-sonnet-4-6")
    )
    generator: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(
            provider="anthropic", model="claude-sonnet-4-6", fast_model="claude-haiku-4-5"
        )
    )
    evaluator: RoleModelConfig = Field(
        default_factory=lambda: RoleModelConfig(
            provider="anthropic",
            model="claude-opus-4-6",
            temperature=0.1,
            thinking_budget_tokens=2048,
        )
    )


class HarnessSettings(BaseModel):
    """
    Top-level orchestration settings.
    Note Anthropic's principle: 'Every piece of scaffolding encodes an assumption about model limitations.'
    All scaffolding features below can be toggled on/off as underlying models evolve!
    """

    max_sprints: int = 30
    max_retries_per_feature: int = 3
    auto_git_commit: bool = True
    rollback_on_hard_failure: bool = False
    verification_timeout_sec: int = 60

    # Anthropic Advanced Scaffolding Toggles:
    negotiate_sprint_contracts: bool = True
    enable_complexity_routing: bool = True
    evaluator_voting_judges: int = 1  # Set >=2 (e.g. 3) for Parallel Voting QA panel
    parallel_worktree_workers: int = 1  # Set >=2 to execute independent features concurrently in Git Worktrees
    enable_browser_qa_tools: bool = True
    enable_web_tools: bool = True
    load_project_rules_md: bool = True  # Auto-load HARNESS.md / CLAUDE.md / .harness/rules/*.md

    # Legacy alias kept compatible alongside granular rubric_thresholds
    pass_score_threshold: float = 7.5


class HarnessConfig(BaseModel):
    """Complete configuration for the Anthropic-style Agent Harness Engine."""

    harness: HarnessSettings = Field(default_factory=HarnessSettings)
    rubric: RubricThresholdsConfig = Field(default_factory=RubricThresholdsConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    roles: RolesConfig = Field(default_factory=RolesConfig)
    hooks: list[ShellHookRule] = Field(default_factory=list)
    mcp_servers: list[MCPServerConfig] = Field(default_factory=list)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)

    @classmethod
    def load(cls, config_path: Path | None = None) -> HarnessConfig:
        """Load configuration from TOML file and environment variables."""
        _load_dotenv_if_present(Path(".env"))
        if config_path and config_path.exists():
            with config_path.open("rb") as f:
                raw = tomllib.load(f)
            return cls.model_validate(raw)

        default_toml = Path("harness.toml")
        if default_toml.exists():
            with default_toml.open("rb") as f:
                raw = tomllib.load(f)
            return cls.model_validate(raw)

        return cls.from_env_defaults()

    @classmethod
    def from_env_defaults(cls) -> HarnessConfig:
        """Auto-detect available API key in environment for zero-config startup."""
        if os.getenv("ANTHROPIC_API_KEY"):
            role = RoleModelConfig(provider="anthropic", model="claude-sonnet-4-6")
        elif os.getenv("GEMINI_API_KEY"):
            role = RoleModelConfig(provider="gemini", model="gemini-2.5-pro")
        elif os.getenv("OPENAI_API_KEY"):
            role = RoleModelConfig(provider="openai", model="gpt-4.1")
        else:
            role = RoleModelConfig(provider="ollama", model="qwen2.5-coder:14b")

        return cls(
            roles=RolesConfig(
                planner=role.model_copy(),
                initializer=role.model_copy(),
                generator=role.model_copy(),
                evaluator=role.model_copy(update={"temperature": 0.1}),
            )
        )

    def with_single_provider(self, provider: ProviderType, model: str) -> HarnessConfig:
        """Override all 4 roles to use a single provider/model."""
        base = RoleModelConfig(provider=provider, model=model)
        return self.model_copy(
            update={
                "roles": RolesConfig(
                    planner=base.model_copy(),
                    initializer=base.model_copy(),
                    generator=base.model_copy(),
                    evaluator=base.model_copy(update={"temperature": 0.1}),
                )
            }
        )


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """Lightweight .env loader without external dependencies."""
    if not dotenv_path.exists():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, val = stripped.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
