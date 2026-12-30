"""
Subagent Delegation Tools (`delegate_subagent`, `delegate_parallel_subagents`).

Supports:
- `explorer`: read-only codebase research in an isolated context window
- `verifier`: read-only test/diagnostic verification in an isolated context window
- `worker`: read-write implementation subagent executing in an isolated `git worktree`
  so parallel subagents never clobber each other or the primary workspace, optionally
  committing & merging verified changes back (`auto_merge=True`).
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from harness.config import HarnessConfig
from harness.core.loop import AgentLoop, EventCallback
from harness.llm.base import LLMProvider
from harness.memory.git_ops import GitCheckpointManager
from harness.tools.base import ToolRegistry
from harness.tools.code_intel import register_code_intel_tools
from harness.tools.filesystem import register_filesystem_tools
from harness.tools.shell import register_execution_tools

SUBAGENT_SYSTEM_PROMPT = """ROLE: SUBAGENT ({subagent_type})
You are a focused, short-lived subagent delegated a narrow investigation, verification, or implementation sub-task.
Use your tools efficiently, gather exact file paths, line numbers, and observed command outputs, and reply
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
    """Mount `delegate_subagent` and `delegate_parallel_subagents` tools into a parent ToolRegistry."""
    if not cfg.loop.enable_subagents:
        return

    root = workspace_root.resolve()
    merge_lock = asyncio.Lock()

    async def _run_single(
        *,
        sub_type: str,
        task_prompt: str,
        use_worktree: bool,
        auto_merge: bool,
    ) -> str:
        is_worker = sub_type == "worker"
        target_root = root
        worktree_path: Path | None = None
        branch_name: str | None = None
        root_git = GitCheckpointManager(root)

        if is_worker and use_worktree:
            if not (root / ".git").exists():
                return (
                    f"[Subagent ({sub_type}) Blocked] Isolated git worktree requires a `.git` repository "
                    f"at {root}. Pass `use_worktree=false` or initialize git first."
                )
            uid = uuid.uuid4().hex[:8]
            branch_name = f"caltra/sub-{uid}"
            worktree_path = root / ".harness" / "worktrees" / f"sub-{uid}"
            try:
                root_git.create_worktree(branch_name, worktree_path)
                target_root = worktree_path
            except Exception as exc:  # noqa: BLE001
                return f"[Subagent ({sub_type}) Worktree Error] {exc}"

        try:
            child_registry = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
            register_filesystem_tools(child_registry, target_root, read_only=not is_worker)
            register_code_intel_tools(child_registry, target_root, cfg.sandbox)
            if sub_type in ("verifier", "worker"):
                register_execution_tools(
                    child_registry,
                    target_root,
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
            summary = res.final_text or "(subagent finished without summary)"
            extra_notes: list[str] = []

            if is_worker and worktree_path is not None and branch_name is not None:
                wt_git = GitCheckpointManager(worktree_path)
                status = wt_git.status_short()
                diff = wt_git.diff_summary(max_chars=6000)
                extra_notes.append(f"Worktree status:\n{status}")
                if auto_merge and status != "(clean working tree)":
                    wt_git._git("add", "-A")
                    c_res = wt_git._git("commit", "-m", f"subagent({branch_name}): {task_prompt[:60]}")
                    sha = (
                        wt_git._git("rev-parse", "--short", "HEAD").stdout.strip()
                        if c_res.returncode == 0
                        else ""
                    )
                    if sha:
                        async with merge_lock:
                            ok, merge_info = root_git.merge_worktree_branch(
                                branch_name, f"Merge isolated subagent {branch_name}"
                            )
                        if ok:
                            extra_notes.append(f"Auto-merged worktree branch `{branch_name}` -> commit {merge_info}")
                        else:
                            extra_notes.append(
                                f"Auto-merge conflict on `{branch_name}`: {merge_info}\nDiff:\n{diff}"
                            )
                    else:
                        extra_notes.append("No new changes committed in worktree.")
                elif status != "(clean working tree)":
                    extra_notes.append(f"Diff preview:\n{diff}")

            footer = ("\n\n" + "\n\n".join(extra_notes)) if extra_notes else ""
            return f"[Subagent ({sub_type}) Report | turns={res.turns_used}]\n{summary}{footer}"
        finally:
            if worktree_path is not None:
                try:
                    root_git.remove_worktree(worktree_path, branch_name)
                except Exception:  # noqa: BLE001
                    pass

    async def _delegate(args: dict[str, Any]) -> str:
        sub_type = str(args.get("subagent_type") or "explorer").lower()
        if sub_type not in ("explorer", "verifier", "worker"):
            sub_type = "explorer"
        task_prompt = str(args["task"])
        use_wt = bool(args.get("use_worktree", True)) if sub_type == "worker" else False
        auto_merge = bool(args.get("auto_merge", False)) if sub_type == "worker" else False
        return await _run_single(
            sub_type=sub_type,
            task_prompt=task_prompt,
            use_worktree=use_wt,
            auto_merge=auto_merge,
        )

    registry.register(
        name="delegate_subagent",
        description=(
            "Spawn an isolated child subagent in a fresh context window: "
            "`explorer` (read-only search), `verifier` (read-only tests/diagnostics), or "
            "`worker` (read-write implementation in an isolated git worktree with optional auto_merge)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "subagent_type": {
                    "type": "string",
                    "enum": ["explorer", "verifier", "worker"],
                    "description": "Type of isolated subagent to launch",
                },
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained task description including what to return",
                },
                "use_worktree": {
                    "type": "boolean",
                    "description": "For worker: isolate changes in a temporary git worktree (default true)",
                },
                "auto_merge": {
                    "type": "boolean",
                    "description": "For worker: automatically commit & merge worktree changes into main workspace (default false)",
                },
            },
            "required": ["task"],
        },
        handler=_delegate,
    )

    async def _delegate_parallel(args: dict[str, Any]) -> str:
        raw_tasks = args.get("tasks") or []
        if not isinstance(raw_tasks, list) or not raw_tasks:
            return "No tasks supplied to delegate_parallel_subagents."
        capped = raw_tasks[:4]

        async def _invoke_one(idx: int, item: dict[str, Any]) -> str:
            sub_type = str(item.get("subagent_type") or "explorer").lower()
            if sub_type not in ("explorer", "verifier", "worker"):
                sub_type = "explorer"
            use_wt = bool(item.get("use_worktree", True)) if sub_type == "worker" else False
            auto_merge = bool(item.get("auto_merge", False)) if sub_type == "worker" else False
            out = await _run_single(
                sub_type=sub_type,
                task_prompt=str(item.get("task") or ""),
                use_worktree=use_wt,
                auto_merge=auto_merge,
            )
            return f"=== Parallel Task #{idx + 1} ({sub_type}) ===\n{out}"

        results = await asyncio.gather(
            *[_invoke_one(i, t) for i, t in enumerate(capped) if isinstance(t, dict)],
            return_exceptions=True,
        )
        formatted = [
            f"=== Parallel Task Error ===\n{r}" if isinstance(r, BaseException) else r
            for r in results
        ]
        return "\n\n".join(formatted)

    registry.register(
        name="delegate_parallel_subagents",
        description=(
            "Run up to 4 independent subagents concurrently (each in a fresh context window, "
            "and each `worker` in its own isolated git worktree with serialized merges)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "description": "Up to 4 independent subagent task specifications",
                    "items": {
                        "type": "object",
                        "properties": {
                            "subagent_type": {
                                "type": "string",
                                "enum": ["explorer", "verifier", "worker"],
                            },
                            "task": {"type": "string"},
                            "use_worktree": {"type": "boolean"},
                            "auto_merge": {"type": "boolean"},
                        },
                        "required": ["task"],
                    },
                }
            },
            "required": ["tasks"],
        },
        handler=_delegate_parallel,
    )
