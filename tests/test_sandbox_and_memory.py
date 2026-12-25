"""Unit tests for workspace sandbox boundaries, out-of-context memory guardrails, and loop controls."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.config import LoopConfig, SandboxConfig
from harness.core.loop import AgentLoop
from harness.llm.mock import ScriptedMockProvider
from harness.memory.store import FeatureIntegrityError, OutOfContextMemory
from harness.schemas import (
    ChatMessage,
    FeatureItem,
    FeatureListArtifact,
    LLMResponse,
    TokenUsage,
    ToolCall,
)
from harness.tools.base import SandboxViolationError, ToolRegistry, resolve_jailed_path
from harness.tools.filesystem import register_filesystem_tools
from harness.tools.shell import execute_guarded_command


def test_path_jail_blocks_traversal_and_protected_harness_files(tmp_path: Path) -> None:
    # Valid workspace file passes
    ok_path = resolve_jailed_path(tmp_path, "src/app.py", for_write=True)
    assert ok_path == (tmp_path / "src" / "app.py").resolve()

    # Escaping workspace via .. is blocked
    with pytest.raises(SandboxViolationError, match="outside workspace root"):
        resolve_jailed_path(tmp_path, "../outside.txt", for_write=False)

    # Reading .harness/feature_list.json is allowed, writing is strictly blocked!
    read_path = resolve_jailed_path(tmp_path, ".harness/feature_list.json", for_write=False)
    assert read_path.name == "feature_list.json"

    with pytest.raises(SandboxViolationError, match="Direct modification"):
        resolve_jailed_path(tmp_path, ".harness/feature_list.json", for_write=True)


@pytest.mark.asyncio
async def test_shell_blocks_dangerous_commands_and_feature_list_tampering(tmp_path: Path) -> None:
    sandbox_cfg = SandboxConfig()

    with pytest.raises(SandboxViolationError, match="blocked by security policy"):
        await execute_guarded_command("rm -rf /", tmp_path, sandbox_cfg)

    with pytest.raises(SandboxViolationError, match="feature_list.json"):
        await execute_guarded_command("echo {} > .harness/feature_list.json", tmp_path, sandbox_cfg)


def test_out_of_context_memory_restores_tampered_feature_specs(tmp_path: Path) -> None:
    memory = OutOfContextMemory(tmp_path)
    baseline = FeatureListArtifact(
        project_name="demo",
        goal="Build demo",
        features=[
            FeatureItem(
                id="F-001",
                title="Auth login",
                description="Login endpoint",
                acceptance_criteria=["Returns 200 JWT", "Rejects bad password with 401"],
            )
        ],
    )
    memory.save_feature_list(baseline)

    # Simulate external tampering attempting to self-mark status='passing'
    tampered = memory.load_feature_list()
    tampered.features[0].status = "passing"
    memory.save_feature_list(tampered)

    with pytest.raises(FeatureIntegrityError):
        memory.enforce_immutable_specs(baseline)

    # Verify baseline was automatically restored to 'failing'!
    restored = memory.load_feature_list()
    assert restored.features[0].status == "failing"


@pytest.mark.asyncio
async def test_agent_loop_detects_identical_tool_thrashing(tmp_path: Path) -> None:
    registry = ToolRegistry()
    register_filesystem_tools(registry, tmp_path, read_only=True)

    call_counter = 0

    def _thrashing_responder(
        _sys: str, messages: list[ChatMessage], _tools: object
    ) -> LLMResponse:
        nonlocal call_counter
        call_counter += 1
        # Check if guardrail warning was injected after 2 identical calls
        if any("[HARNESS GUARDRAIL]" in m.content for m in messages if m.role == "user"):
            return LLMResponse(content="Acknowledged guardrail; stopping repetition.")
        return LLMResponse(
            content="Listing root repeatedly",
            tool_calls=[ToolCall(id=f"c_{call_counter}", name="list_dir", arguments={"path": "."})],
            usage=TokenUsage(input_tokens=100, output_tokens=30),
        )

    provider = ScriptedMockProvider(responder=_thrashing_responder)
    loop = AgentLoop(
        role_name="generator",
        provider=provider,
        registry=registry,
        loop_cfg=LoopConfig(max_turns_per_session=6, max_identical_tool_calls=2),
        logs_dir=tmp_path / ".harness" / "logs",
    )
    res = await loop.run(system_prompt="test", initial_user_prompt="start")
    assert "Acknowledged guardrail" in res.final_text
    assert res.turns_used == 3
    assert res.log_file is not None and res.log_file.exists()
