"""
Adaptive In-Session Context Compactor.

While sprint-to-sprint transitions use strict Fresh Context Resets (Out-of-Context Memory),
a single complex sprint with many file reads/test runs can still approach context anxiety.
When `input_tokens >= compaction_trigger_tokens`, ContextCompactor summarizes middle exploration
turns into a structured state block while preserving:
  1. `messages[0]` (the authoritative Shift Briefing & Sprint Contract)
  2. The most recent `keep_recent` conversation turns (preserving valid tool_call <-> tool_result pairs)
"""

from __future__ import annotations

from harness.llm.base import LLMProvider
from harness.schemas import ChatMessage

COMPACTION_SYSTEM_PROMPT = """You are a deterministic Context State Compactor inside an AI Agent Harness.
Summarize the agent's intermediate exploration and tool execution trace concisely WITHOUT losing concrete technical facts.

Preserve verbatim:
1. Exact file paths created, edited, or inspected and key code findings.
2. Commands/tests executed, exact failure tracebacks, and root causes identified.
3. Decisions made and remaining steps needed to satisfy the Sprint Contract.
"""


class ContextCompactor:
    """Compacts intermediate session turns when approaching token ceiling."""

    def __init__(self, provider: LLMProvider, keep_recent: int = 6) -> None:
        self.provider = provider
        self.keep_recent = max(2, keep_recent)

    async def compact_if_needed(
        self, messages: list[ChatMessage]
    ) -> tuple[list[ChatMessage], bool]:
        # Need at least initial briefing + 2 middle turns + keep_recent tail
        if len(messages) <= self.keep_recent + 3:
            return messages, False

        briefing = messages[0]
        split_idx = len(messages) - self.keep_recent

        # Ensure we don't split right in the middle of an assistant(tool_calls) -> tool(tool_results) pair!
        if messages[split_idx].role == "tool" and split_idx > 1:
            split_idx -= 1

        middle = messages[1:split_idx]
        if len(middle) < 2:
            return messages, False

        tail = messages[split_idx:]
        serialized_middle = _serialize_turns_for_summary(middle)

        try:
            resp = await self.provider.generate(
                system_prompt=COMPACTION_SYSTEM_PROMPT,
                messages=[
                    ChatMessage(
                        role="user",
                        content=f"Compact these intermediate session turns into a structured technical checkpoint:\n\n{serialized_middle}",
                    )
                ],
                tools=None,
                temperature=0.0,
                max_tokens=2048,
            )
            summary_body = resp.content.strip() or _deterministic_fallback_summary(middle)
        except Exception:  # noqa: BLE001
            summary_body = _deterministic_fallback_summary(middle)

        compacted_msg = ChatMessage(
            role="user",
            content=(
                "<compacted_session_checkpoint>\n"
                "The harness compacted earlier exploration turns to keep your context sharp:\n\n"
                f"{summary_body}\n"
                "</compacted_session_checkpoint>"
            ),
            is_compacted_summary=True,
        )
        return [briefing, compacted_msg, *tail], True


def _serialize_turns_for_summary(turns: list[ChatMessage]) -> str:
    chunks: list[str] = []
    for idx, msg in enumerate(turns, 1):
        if msg.role == "assistant":
            tcalls = ", ".join(f"{tc.name}({list(tc.arguments.keys())})" for tc in msg.tool_calls)
            chunks.append(f"[Turn {idx} Assistant] {msg.content[:600]} | tools: {tcalls}")
        elif msg.role == "tool":
            for tr in msg.tool_results:
                chunks.append(
                    f"[Turn {idx} ToolResult {tr.name} err={tr.is_error}] {tr.output[:800]}"
                )
        else:
            chunks.append(f"[Turn {idx} User] {msg.content[:600]}")
    return "\n".join(chunks)[:24_000]


def _deterministic_fallback_summary(turns: list[ChatMessage]) -> str:
    tools_run: list[str] = []
    errors: list[str] = []
    for msg in turns:
        for tc in msg.tool_calls:
            path_hint = tc.arguments.get("path") or tc.arguments.get("command") or ""
            tools_run.append(f"- `{tc.name}` ({str(path_hint)[:80]})")
        for tr in msg.tool_results:
            if tr.is_error:
                errors.append(f"- `{tr.name}` error: {tr.output[:200]}")
    return (
        "### Tools Executed Earlier in This Shift\n"
        + ("\n".join(tools_run[-25:]) or "- (none)")
        + "\n\n### Earlier Tool Errors\n"
        + ("\n".join(errors[-10:]) or "- (none)")
    )
