"""
Subagent Delegation Tool (`delegate_subagent`) — Anthropic Orchestrator-Workers & Claude Code Subagent Pattern.

Allows a parent agent (Planner, Generator, or Evaluator) to delegate codebase exploration
or targeted verification to a short-lived child `AgentLoop` running in an isolated context window!
The parent agent receives ONLY the subagent's concise synthesized answer, preventing raw grep/file
dumps from polluting the primary context window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.config import HarnessConfig
from harness.core.loop import AgentLoop, EventCallback
from harness.llm.base import LLMProvider
from harness.tools.base import ToolRegistry
from harness.tools.filesystem import register_filesystem_tools
from harness.tools.shell import register_execution_tools

SUBAGENT_SYSTEM_PROMPT = """ROLE: SUBAGENT ({subagent_type})
You are a focused, short-lived subagent delegated a narrow investigation or verification sub-task.
Use your read-only tools efficiently, gather exact file paths, line numbers, and facts, and reply
with a concise, high-signal technical report for your parent agent. Do NOT speculate.
"""


def register_subagent_tool(
    registry: ToolRegistry,
    *,
    workspace_root: Path,
    provider: LLMProvider,
    cfg: HarnessConfig,
    logs_dir: Path | None = None,
    verification_command: str | None = None,
    on_event: EventCallback | None = None,
) -> None:
    """Mount `delegate_subagent` tool into a parent agent's ToolRegistry."""
    if not cfg.loop.enable_subagents:
        return

    async def _delegate(args: dict[str, Any]) -> str:
        sub_type = str(args.get("subagent_type") or "explorer")
        task_prompt = str(args["task"])

        child_registry = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
        register_filesystem_tools(child_registry, workspace_root, read_only=True)
        if sub_type == "verifier":
            register_execution_tools(
                child_registry,
                workspace_root,
                cfg.sandbox,
                default_verify_command=verification_command,
                verification_timeout_sec=cfg.harness.verification_timeout_sec,
            )

        child_loop_cfg = cfg.loop.model_copy(
            update={
                "max_turns_per_session": cfg.loop.max_subagent_turns,
                "enable_subagents": False,  # Prevent recursive subagent bombs
            }
        )
        child_loop = AgentLoop(
            role_name=f"subagent_{sub_type}",
            provider=provider,
            registry=child_registry,
            loop_cfg=child_loop_cfg,
            logs_dir=logs_dir,
            on_event=on_event,
        )
        res = await child_loop.run(
            system_prompt=SUBAGENT_SYSTEM_PROMPT.format(subagent_type=sub_type.upper()),
            initial_user_prompt=task_prompt,
            session_tag="sub",
            temperature=0.1,
            max_tokens=4096,
        )
        return (
            f"[Subagent ({sub_type}) Report | turns={res.turns_used}]\n"
            f"{res.final_text or '(subagent finished without summary)'}"
        )

    registry.register(
        name="delegate_subagent",
        description=(
            "Spawn an isolated child subagent in a fresh context window to search/explore the codebase "
            "(`subagent_type='explorer'`) or run read-only test diagnostics (`subagent_type='verifier'`). "
            "Returns only a concise summary so your own context stays clean."
        ),
        parameters={
            "type": "object",
            "properties": {
                "subagent_type": {
                    "type": "string",
                    "enum": ["explorer", "verifier"],
                    "description": "Type of isolated subagent to launch",
                },
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained question or diagnostic task including what to return",
                },
            },
            "required": ["task"],
        },
        handler=_delegate,
    )
