"""
Deterministic Agentic Loop Engine (Full Managed Agents Edition).

Implements Anthropic's runtime controls:
1. Decoupled DurableSessionLog (`.harness/logs/*.jsonl`) with monotonic sequence IDs & Crash-Recovery Replay!
2. Deterministic Lifecycle Hooks (`PreToolUse` blocking via exit code 2, `PostToolUse` linter feedback, `OnStop`).
3. Adaptive In-Session Context Compaction (`hybrid_compaction`) + hard Context Ceiling stop.
4. Extended Thinking (`thinking_budget_tokens`) propagation and telemetry tracking.
5. Identical tool-call thrashing detector.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.config import LoopConfig
from harness.core.approvals import ApprovalGate
from harness.core.compaction import ContextCompactor
from harness.core.hooks import HookEngine
from harness.llm.base import LLMProvider
from harness.schemas import Attachment, ChatMessage, TokenUsage, ToolResult
from harness.session.events import DurableSessionLog, estimate_cost_usd
from harness.tools.base import ToolRegistry

EventCallback = Callable[[str, dict[str, Any]], None]


@dataclass
class SessionResult:
    """Outcome of a single isolated context-window execution."""

    role_name: str
    session_id: str
    completed_via_terminal_tool: bool
    terminal_tool_name: str | None = None
    terminal_payload: dict[str, Any] | None = None
    final_text: str = ""
    turns_used: int = 0
    compactions_performed: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_thinking_tokens: int = 0
    total_cached_input_tokens: int = 0
    avg_ttft_ms: float = 0.0
    avg_tps: float = 0.0
    duration_ms: int = 0
    stopped_reason: str = "completed"
    log_file: Path | None = None
    transcript: list[ChatMessage] = field(default_factory=list)


class AgentLoop:
    """Executes an isolated agent session with hooks, compaction, and durable replayable event logging."""

    def __init__(
        self,
        *,
        role_name: str,
        provider: LLMProvider,
        registry: ToolRegistry,
        loop_cfg: LoopConfig,
        logs_dir: Path | None = None,
        hook_engine: HookEngine | None = None,
        approval_gate: ApprovalGate | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.role_name = role_name
        self.provider = provider
        self.registry = registry
        self.loop_cfg = loop_cfg
        self.logs_dir = logs_dir
        self.hook_engine = hook_engine
        self.approval_gate = approval_gate
        self.on_event = on_event

    async def run(
        self,
        *,
        system_prompt: str,
        initial_user_prompt: str,
        session_tag: str = "run",
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
        resume_log_file: Path | None = None,
        initial_attachments: list[Attachment] | None = None,
        existing_messages: list[ChatMessage] | None = None,
    ) -> SessionResult:
        if resume_log_file is not None and resume_log_file.exists():
            session_id = resume_log_file.stem
            meta, messages = DurableSessionLog.reconstruct_messages(resume_log_file)
            system_prompt = str(meta.get("system_prompt") or system_prompt)
            durable_log = (
                DurableSessionLog(resume_log_file.parent, session_id, self.role_name)
                if self.logs_dir or resume_log_file.parent
                else None
            )
        else:
            ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
            session_id = f"{ts}_{uuid.uuid4().hex[:4]}_{self.role_name}_{session_tag}"
            durable_log = (
                DurableSessionLog(self.logs_dir, session_id, self.role_name)
                if self.logs_dir is not None
                else None
            )
            first_msg = ChatMessage(
                role="user",
                content=initial_user_prompt,
                attachments=list(initial_attachments or []),
            )
            messages = [*existing_messages, first_msg] if existing_messages else [first_msg]
            if durable_log:
                durable_log.append(
                    "session_start",
                    {
                        "role": self.role_name,
                        "model": self.provider.model_name,
                        "system_prompt": system_prompt,
                    },
                )
                durable_log.append("user_message", {"message": first_msg.model_dump()})

        compactor = ContextCompactor(
            self.provider, keep_recent=self.loop_cfg.keep_recent_messages_on_compact
        )
        cumulative_in = 0
        cumulative_out = 0
        cumulative_think = 0
        cumulative_cached = 0
        compactions = 0
        recent_signatures: list[str] = []
        session_started = time.perf_counter()
        ttft_samples: list[float] = []
        tps_samples: list[float] = []

        async def _complete(
            *,
            completed: bool,
            turns: int,
            reason: str,
            terminal_name: str | None = None,
            terminal_payload: dict[str, Any] | None = None,
            final_text: str = "",
        ) -> SessionResult:
            return await self._finish(
                durable_log=durable_log,
                session_id=session_id,
                completed=completed,
                turns=turns,
                compactions=compactions,
                in_tok=cumulative_in,
                out_tok=cumulative_out,
                think_tok=cumulative_think,
                cached_tok=cumulative_cached,
                avg_ttft_ms=round(sum(ttft_samples) / len(ttft_samples), 1) if ttft_samples else 0.0,
                avg_tps=round(sum(tps_samples) / len(tps_samples), 1) if tps_samples else 0.0,
                duration_ms=int((time.perf_counter() - session_started) * 1000),
                reason=reason,
                messages=messages,
                terminal_name=terminal_name,
                terminal_payload=terminal_payload,
                final_text=final_text,
            )

        for turn in range(1, self.loop_cfg.max_turns_per_session + 1):
            self._emit("turn_start", {"role": self.role_name, "turn": turn})
            turn_started = time.perf_counter()
            first_delta_at: list[float] = []

            def _on_text(piece: str) -> None:
                if not first_delta_at and piece:
                    first_delta_at.append(time.perf_counter())
                if self.role_name == "chat":
                    self._emit("assistant_delta", {"delta": piece})

            def _on_thinking(piece: str) -> None:
                if not first_delta_at and piece:
                    first_delta_at.append(time.perf_counter())
                self._emit("thinking_delta", {"role": self.role_name, "delta": piece})

            response = await self.provider.generate_stream(
                system_prompt=system_prompt,
                messages=messages,
                tools=self.registry.specs(),
                temperature=temperature,
                max_tokens=max_tokens,
                thinking_budget_tokens=thinking_budget_tokens,
                on_text_delta=_on_text,
                on_thinking_delta=_on_thinking,
            )
            turn_elapsed = max(0.001, time.perf_counter() - turn_started)
            ttft_ms = (
                (first_delta_at[0] - turn_started) * 1000.0
                if first_delta_at
                else turn_elapsed * 1000.0
            )
            ttft_samples.append(max(0.1, round(ttft_ms, 1)))
            if response.usage.output_tokens > 0:
                tps_samples.append(round(response.usage.output_tokens / turn_elapsed, 1))

            cumulative_in += response.usage.input_tokens
            cumulative_out += response.usage.output_tokens
            cumulative_think += response.usage.thinking_tokens
            cumulative_cached += response.usage.cached_input_tokens

            assistant_msg = ChatMessage(
                role="assistant",
                content=response.content,
                thinking=response.thinking,
                thinking_signature=response.thinking_signature,
                tool_calls=response.tool_calls,
            )
            messages.append(assistant_msg)
            if durable_log:
                durable_log.append(
                    "assistant_turn",
                    {
                        "turn": turn,
                        "message": assistant_msg.model_dump(),
                        "usage": response.usage.model_dump(),
                    },
                )

            if response.thinking:
                self._emit(
                    "assistant_thinking",
                    {"role": self.role_name, "turn": turn, "thinking": response.thinking[:300]},
                )
            if response.content:
                self._emit(
                    "assistant_message",
                    {"role": self.role_name, "turn": turn, "content": response.content},
                )

            # Guardrail 0: Hard Budget Cap (Cost USD / Total Tokens)
            total_tok_now = cumulative_in + cumulative_out + cumulative_think
            est_cost_now = estimate_cost_usd(
                self.provider.model_name,
                TokenUsage(
                    input_tokens=cumulative_in,
                    output_tokens=cumulative_out,
                    cached_input_tokens=cumulative_cached,
                    thinking_tokens=cumulative_think,
                ),
            )
            cost_cap = self.loop_cfg.max_session_cost_usd
            tok_cap = self.loop_cfg.max_session_total_tokens
            if (cost_cap > 0 and est_cost_now >= cost_cap) or (
                tok_cap > 0 and total_tok_now >= tok_cap
            ):
                self._emit(
                    "budget_exceeded",
                    {
                        "role": self.role_name,
                        "estimated_cost_usd": est_cost_now,
                        "total_tokens": total_tok_now,
                        "max_session_cost_usd": cost_cap,
                        "max_session_total_tokens": tok_cap,
                    },
                )
                return await _complete(
                    completed=False,
                    final_text=response.content,
                    turns=turn,
                    reason="budget_cap_reached",
                )

            if not response.tool_calls:
                return await _complete(
                    completed=False,
                    final_text=response.content,
                    turns=turn,
                    reason="end_turn_without_submission",
                )

            tool_results: list[ToolResult] = []
            terminal_name: str | None = None
            terminal_payload: dict[str, Any] | None = None

            for call in response.tool_calls:
                # 1. PreToolUse Hook (can block execution!)
                if self.hook_engine is not None:
                    pre_dec = await self.hook_engine.dispatch(
                        "PreToolUse",
                        {"role": self.role_name, "tool": call.name, "arguments": call.arguments},
                        target_name=call.name,
                    )
                    if pre_dec.blocked:
                        self._emit(
                            "hook_blocked",
                            {"role": self.role_name, "tool": call.name, "reason": pre_dec.feedback},
                        )
                        tool_results.append(
                            ToolResult(
                                tool_call_id=call.id,
                                name=call.name,
                                output=f"HOOK_BLOCKED: {pre_dec.feedback}",
                                is_error=True,
                            )
                        )
                        continue

                # 1b. Human-in-the-Loop Approval Gate
                if self.approval_gate is not None and self.approval_gate.needs_approval(
                    call.name, call.arguments
                ):
                    approved, note = await self.approval_gate.request_approval(
                        self.role_name, call.name, call.arguments
                    )
                    if not approved:
                        tool_results.append(
                            ToolResult(
                                tool_call_id=call.id,
                                name=call.name,
                                output=f"USER_DENIED: {note or 'User rejected tool execution.'}",
                                is_error=True,
                            )
                        )
                        continue

                self._emit(
                    "tool_call",
                    {"role": self.role_name, "turn": turn, "tool": call.name, "args": call.arguments},
                )
                result = await self.registry.execute(call)

                # 2. PostToolUse Hook (e.g. auto-linter / formatter feedback)
                if self.hook_engine is not None and not self.registry.is_terminal_tool(call.name):
                    post_dec = await self.hook_engine.dispatch(
                        "PostToolUse",
                        {
                            "role": self.role_name,
                            "tool": call.name,
                            "arguments": call.arguments,
                            "is_error": result.is_error,
                        },
                        target_name=call.name,
                    )
                    if post_dec.feedback:
                        result = result.model_copy(
                            update={"output": f"{result.output}\n\n[POST_HOOK_FEEDBACK]\n{post_dec.feedback}"}
                        )

                tool_results.append(result)
                self._emit(
                    "tool_result",
                    {
                        "role": self.role_name,
                        "turn": turn,
                        "tool": call.name,
                        "is_error": result.is_error,
                    },
                )

                sig = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
                recent_signatures.append(sig)

                if not result.is_error and self.registry.is_terminal_tool(call.name):
                    terminal_name = call.name
                    terminal_payload = call.arguments

            tool_msg = ChatMessage(role="tool", tool_results=tool_results)
            messages.append(tool_msg)
            if durable_log:
                durable_log.append("tool_results", {"turn": turn, "message": tool_msg.model_dump()})

            if terminal_name is not None and terminal_payload is not None:
                return await _complete(
                    completed=True,
                    terminal_name=terminal_name,
                    terminal_payload=terminal_payload,
                    final_text=response.content,
                    turns=turn,
                    reason="terminal_submission",
                )

            # Guardrail A: Thrashing loop detector
            max_rep = self.loop_cfg.max_identical_tool_calls
            if len(recent_signatures) >= max_rep and len(set(recent_signatures[-max_rep:])) == 1:
                warn_msg = ChatMessage(
                    role="user",
                    content=(
                        "[HARNESS GUARDRAIL]: You have invoked the exact same tool with identical "
                        f"arguments {max_rep} times in a row. Stop repeating it—change strategy, "
                        "inspect the error carefully, or submit your handoff report."
                    ),
                )
                messages.append(warn_msg)
                if durable_log:
                    durable_log.append("user_message", {"message": warn_msg.model_dump()})

            # Guardrail B: Adaptive In-Session Context Compaction before hitting hard ceiling
            if (
                self.loop_cfg.context_strategy == "hybrid_compaction"
                and response.usage.input_tokens >= self.loop_cfg.compaction_trigger_tokens
            ):
                messages, did_compact = await compactor.compact_if_needed(messages)
                if did_compact:
                    compactions += 1
                    self._emit(
                        "context_compacted",
                        {"role": self.role_name, "turn": turn, "compactions": compactions},
                    )
                    if durable_log:
                        durable_log.append(
                            "compaction",
                            {"compacted_messages": [m.model_dump() for m in messages]},
                        )
                    continue

            # Guardrail C: Hard Context Ceiling (forces clean shift handoff before context rot)
            if response.usage.input_tokens >= self.loop_cfg.max_context_tokens:
                self._emit(
                    "context_ceiling_reached",
                    {"role": self.role_name, "input_tokens": response.usage.input_tokens},
                )
                return await _complete(
                    completed=False,
                    final_text=response.content,
                    turns=turn,
                    reason="context_ceiling_reached",
                )

        return await _complete(
            completed=False,
            turns=self.loop_cfg.max_turns_per_session,
            reason="max_turns_exceeded",
        )

    async def _finish(
        self,
        *,
        durable_log: DurableSessionLog | None,
        session_id: str,
        completed: bool,
        turns: int,
        compactions: int,
        in_tok: int,
        out_tok: int,
        think_tok: int,
        cached_tok: int = 0,
        avg_ttft_ms: float = 0.0,
        avg_tps: float = 0.0,
        duration_ms: int = 0,
        reason: str,
        messages: list[ChatMessage],
        terminal_name: str | None = None,
        terminal_payload: dict[str, Any] | None = None,
        final_text: str = "",
    ) -> SessionResult:
        if self.hook_engine is not None:
            await self.hook_engine.dispatch(
                "OnStop",
                {"role": self.role_name, "session_id": session_id, "reason": reason},
            )
        if durable_log:
            durable_log.append(
                "session_end",
                {"reason": reason, "turns": turns, "compactions": compactions},
            )
        return SessionResult(
            role_name=self.role_name,
            session_id=session_id,
            completed_via_terminal_tool=completed,
            terminal_tool_name=terminal_name,
            terminal_payload=terminal_payload,
            final_text=final_text,
            turns_used=turns,
            compactions_performed=compactions,
            total_input_tokens=in_tok,
            total_output_tokens=out_tok,
            total_thinking_tokens=think_tok,
            total_cached_input_tokens=cached_tok,
            avg_ttft_ms=avg_ttft_ms,
            avg_tps=avg_tps,
            duration_ms=duration_ms,
            stopped_reason=reason,
            log_file=durable_log.path if durable_log else None,
            transcript=messages,
        )

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event, data)
