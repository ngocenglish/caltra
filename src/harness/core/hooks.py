"""
Deterministic Lifecycle Hooks Engine (Claude Code Hooks Architecture).

Events supported:
- `PreToolUse`: Runs before tool execution. Exit code `2` deterministically BLOCKS the tool call
  and feeds the hook's message back to the LLM.
- `PostToolUse`: Runs after tool execution (e.g., auto-running `ruff` / `prettier` / typecheck after
  `write_file` or `edit_file` and appending lint diagnostics to the tool result!).
- `PreSprint`, `PostSprint`, `OnStop`: Orchestration lifecycle hooks.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import re
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from harness.config import SandboxConfig, ShellHookRule
from harness.tools.shell import build_scrubbed_env

HookEventType = Literal["PreToolUse", "PostToolUse", "PreSprint", "PostSprint", "OnStop"]


@dataclass
class HookDecision:
    blocked: bool = False
    feedback: str = ""


PythonHookCallback = Callable[[HookEventType, dict[str, Any]], Awaitable[HookDecision]]


class HookEngine:
    """Executes configured TOML shell hooks and programmatic Python hooks."""

    def __init__(
        self,
        workspace_root: Path,
        rules: list[ShellHookRule] | None = None,
        sandbox_cfg: SandboxConfig | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.rules = list(rules or [])
        self.sandbox_cfg = sandbox_cfg or SandboxConfig()
        self._callbacks: list[tuple[HookEventType, str, PythonHookCallback]] = []

    def add_callback(
        self, event: HookEventType, matcher: str, callback: PythonHookCallback
    ) -> None:
        self._callbacks.append((event, matcher, callback))

    async def dispatch(
        self,
        event: HookEventType,
        payload: dict[str, Any],
        target_name: str = "*",
    ) -> HookDecision:
        feedbacks: list[str] = []

        # 1. Programmatic callbacks
        for cb_event, matcher, cb in self._callbacks:
            if cb_event == event and _matches(matcher, target_name):
                dec = await cb(event, payload)
                if dec.blocked:
                    return HookDecision(blocked=True, feedback=dec.feedback or "Blocked by hook.")
                if dec.feedback:
                    feedbacks.append(dec.feedback)

        # 2. Shell hook rules from harness.toml
        for rule in self.rules:
            if rule.event == event and _matches(rule.matcher, target_name):
                code, out = await self._run_shell_hook(rule, payload, target_name)
                if event == "PreToolUse" and code == 2:
                    return HookDecision(
                        blocked=True,
                        feedback=out or f"Blocked by PreToolUse hook `{rule.command}` (exit code 2).",
                    )
                if out and (code != 0 or event == "PostToolUse"):
                    feedbacks.append(f"[hook:{rule.event}:{rule.command} exit={code}]\n{out}")

        return HookDecision(blocked=False, feedback="\n".join(feedbacks).strip())

    async def _run_shell_hook(
        self, rule: ShellHookRule, payload: dict[str, Any], target_name: str
    ) -> tuple[int, str]:
        env = build_scrubbed_env(self.sandbox_cfg)
        env["HARNESS_HOOK_EVENT"] = rule.event
        env["HARNESS_TOOL_NAME"] = target_name
        stdin_json = json.dumps(payload, ensure_ascii=False)

        def _sync() -> tuple[int, str]:
            proc = subprocess.run(
                rule.command,
                cwd=str(self.workspace_root),
                env=env,
                input=stdin_json,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=rule.timeout_sec,
            )
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            return proc.returncode, combined

        try:
            return await asyncio.to_thread(_sync)
        except subprocess.TimeoutExpired:
            return 124, f"Hook timed out after {rule.timeout_sec}s"


def _matches(matcher: str, target_name: str) -> bool:
    if matcher in ("*", ""):
        return True
    if "|" in matcher:
        return bool(re.fullmatch(matcher, target_name))
    return fnmatch.fnmatch(target_name, matcher)
