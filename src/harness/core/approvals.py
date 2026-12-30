"""
Human-in-the-Loop Approval Gate & Interactive User Question Bridge.

Brings DeepSeek Harness's permission presets (`auto`, `ask_dangerous`, `ask_all`) and
mid-turn clarifying questions (`ask_user`) to Caltra's AgentLoop without blocking
headless CLI runs (when `ApprovalGate` is omitted or set to `auto`).
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from typing import Any, Literal

PermissionMode = Literal["auto", "ask_dangerous", "ask_all"]

DANGEROUS_TOOLS = frozenset(
    {"run_command", "write_file", "edit_file", "start_dev_server", "github_create_pr"}
)

SAFE_EXEMPT_TOOLS = frozenset(
    {
        "read_file",
        "list_dir",
        "search_files",
        "find_symbol",
        "run_diagnostics",
        "lsp_query",
        "repo_map",
        "semantic_search",
        "github_pr_status",
        "list_memories",
        "remember_fact",
        "forget_fact",
        "ask_user",
        "submit_plan",
        "submit_initialization",
        "submit_contract_proposal",
        "submit_contract_review",
        "submit_sprint",
        "submit_evaluation",
    }
)

EventEmitter = Callable[[str, dict[str, Any]], None]


class ApprovalGate:
    """Coordinates interactive tool approvals and clarifying questions via asyncio Futures."""

    def __init__(
        self,
        mode: PermissionMode = "auto",
        on_event: EventEmitter | None = None,
    ) -> None:
        self.mode: PermissionMode = mode
        self.on_event = on_event
        self._session_allowed_tools: set[str] = set()
        self._pending_approvals: dict[str, asyncio.Future[tuple[bool, str]]] = {}
        self._pending_approval_tools: dict[str, str] = {}
        self._pending_questions: dict[str, asyncio.Future[str]] = {}

    def needs_approval(self, tool_name: str, arguments: dict[str, Any] | None = None) -> bool:
        if self.mode == "auto":
            return False
        if tool_name == "delegate_subagent":
            sub_type = str((arguments or {}).get("subagent_type") or "explorer").lower()
            if sub_type == "worker":
                return "delegate_subagent" not in self._session_allowed_tools
            return self.mode == "ask_all" and "delegate_subagent" not in self._session_allowed_tools
        if tool_name == "delegate_parallel_subagents":
            tasks = (arguments or {}).get("tasks") or []
            has_worker = any(
                isinstance(t, dict) and str(t.get("subagent_type") or "").lower() == "worker"
                for t in tasks
            )
            if has_worker:
                return "delegate_parallel_subagents" not in self._session_allowed_tools
            return (
                self.mode == "ask_all"
                and "delegate_parallel_subagents" not in self._session_allowed_tools
            )
        if tool_name in self._session_allowed_tools or tool_name in SAFE_EXEMPT_TOOLS:
            return False
        if self.mode == "ask_dangerous":
            return tool_name in DANGEROUS_TOOLS
        return True  # ask_all

    async def request_approval(
        self,
        role: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[bool, str]:
        approval_id = f"apr_{uuid.uuid4().hex[:10]}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[tuple[bool, str]] = loop.create_future()
        self._pending_approvals[approval_id] = fut
        self._pending_approval_tools[approval_id] = tool_name

        self._emit(
            "approval_required",
            {
                "id": approval_id,
                "role": role,
                "tool": tool_name,
                "arguments": arguments,
            },
        )
        try:
            return await fut
        finally:
            self._pending_approvals.pop(approval_id, None)
            self._pending_approval_tools.pop(approval_id, None)

    def resolve_approval(self, approval_id: str, decision: str, note: str = "") -> bool:
        fut = self._pending_approvals.get(approval_id)
        if fut is None or fut.done():
            return False

        tool_name = self._pending_approval_tools.get(approval_id, "")
        normalized = decision.strip().lower()
        if normalized == "allow_session" and tool_name:
            self._session_allowed_tools.add(tool_name)
            approved = True
        elif normalized in ("allow", "approve", "yes"):
            approved = True
        else:
            approved = False

        fut.set_result((approved, note))
        self._emit(
            "approval_resolved",
            {
                "id": approval_id,
                "tool": tool_name,
                "decision": normalized,
                "approved": approved,
                "note": note,
            },
        )
        return True

    async def ask_user(self, question: str, options: list[str] | None = None) -> str:
        question_id = f"q_{uuid.uuid4().hex[:10]}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()
        self._pending_questions[question_id] = fut

        self._emit(
            "user_question_required",
            {
                "id": question_id,
                "question": question,
                "options": options or [],
            },
        )
        try:
            return await fut
        finally:
            self._pending_questions.pop(question_id, None)

    def resolve_question(self, question_id: str, answer: str) -> bool:
        fut = self._pending_questions.get(question_id)
        if fut is None or fut.done():
            return False
        fut.set_result(answer)
        self._emit(
            "user_question_resolved",
            {"id": question_id, "answer": answer},
        )
        return True

    def cancel_all(self) -> None:
        for fut in list(self._pending_approvals.values()):
            if not fut.done():
                fut.cancel()
        for fut in list(self._pending_questions.values()):
            if not fut.done():
                fut.cancel()
        self._pending_approvals.clear()
        self._pending_approval_tools.clear()
        self._pending_questions.clear()

    def _emit(self, event: str, data: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event, data)
