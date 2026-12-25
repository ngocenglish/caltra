"""Sandboxed tool registry, workspace path jail, and output truncation guardrails."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness.llm.base import ToolSpec
from harness.schemas import ToolCall, ToolResult

ToolHandler = Callable[[dict[str, Any]], Awaitable[str]]

# Protected harness control files that Agents may READ,
# but are strictly FORBIDDEN from mutating via filesystem tools.
PROTECTED_HARNESS_RELPATHS = frozenset(
    {
        ".harness/feature_list.json",
        ".harness/sprint_contract.json",
        ".harness/spec.md",
        ".harness/progress.md",
    }
)


class SandboxViolationError(PermissionError):
    """Raised when an agent attempts to escape workspace boundaries or mutate protected state."""


def resolve_jailed_path(
    workspace_root: Path,
    raw_path: str,
    *,
    for_write: bool = False,
) -> Path:
    """
    Resolve a user/agent-supplied path strictly within workspace_root.
    Blocks `..` escapes, absolute outside paths, and writes to protected `.harness` artifacts.
    """
    root = workspace_root.resolve()
    candidate = (root / raw_path).resolve() if not Path(raw_path).is_absolute() else Path(raw_path).resolve()

    if not candidate.is_relative_to(root):
        raise SandboxViolationError(
            f"Access denied: '{raw_path}' resolves outside workspace root '{root}'."
        )

    if for_write:
        rel_posix = candidate.relative_to(root).as_posix()
        if rel_posix in PROTECTED_HARNESS_RELPATHS or rel_posix.startswith(".harness/logs/"):
            raise SandboxViolationError(
                f"Guardrail violation: Direct modification of '{rel_posix}' is forbidden. "
                "Only the deterministic Harness Orchestrator manages out-of-context state files."
            )
    return candidate


def truncate_output(text: str, max_chars: int = 16_000) -> str:
    """Keep head and tail of huge tool outputs to prevent single-turn context pollution."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - max_chars
    return (
        f"{text[:half]}\n\n"
        f"... [HARNESS TRUNCATED {omitted} CHARACTERS TO PROTECT CONTEXT WINDOW] ...\n\n"
        f"{text[-half:]}"
    )


@dataclass
class RegisteredTool:
    spec: ToolSpec
    handler: ToolHandler
    is_terminal: bool = False


class ToolRegistry:
    """Deterministic registry dispatching LLM tool calls with error containment."""

    def __init__(self, max_output_chars: int = 16_000) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._max_output_chars = max_output_chars

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
        *,
        is_terminal: bool = False,
    ) -> None:
        self._tools[name] = RegisteredTool(
            spec=ToolSpec(name=name, description=description, parameters=parameters),
            handler=handler,
            is_terminal=is_terminal,
        )

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def is_terminal_tool(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.is_terminal)

    async def execute(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            available = ", ".join(sorted(self._tools))
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Error: Unknown tool '{call.name}'. Available tools: {available}",
                is_error=True,
            )
        try:
            raw_out = await tool.handler(call.arguments)
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=truncate_output(raw_out, self._max_output_chars),
                is_error=False,
            )
        except SandboxViolationError as exc:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"SANDBOX_GUARDRAIL_BLOCKED: {exc}",
                is_error=True,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                output=f"Tool execution error ({type(exc).__name__}): {exc}",
                is_error=True,
            )
