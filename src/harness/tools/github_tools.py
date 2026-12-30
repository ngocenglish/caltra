"""
GitHub Pull Request Tools (`github_pr_status`, `github_create_pr`) powered by the `gh` CLI
with argument-array execution and ApprovalGate gating.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path
from typing import Any

from harness.config import SandboxConfig
from harness.tools.base import ToolRegistry
from harness.tools.shell import build_scrubbed_env, execute_guarded_command


def register_github_tools(
    registry: ToolRegistry, workspace_root: Path, sandbox_cfg: SandboxConfig
) -> None:
    """Register `github_pr_status` and `github_create_pr` tools wrapping GitHub CLI `gh`."""
    root = workspace_root.resolve()

    async def _github_pr_status(_args: dict[str, Any]) -> str:
        if not shutil.which("gh"):
            return "GitHub CLI (`gh`) is not installed or not on PATH."
        rc, out = await execute_guarded_command(
            "gh pr view --json number,title,state,url,reviewDecision,comments",
            root,
            sandbox_cfg,
            timeout_override=20,
        )
        if rc != 0:
            return f"gh pr view (exit {rc}): {out}"
        return out

    registry.register(
        name="github_pr_status",
        description="Inspect current branch GitHub Pull Request status, URL, review decision, and comments via `gh`.",
        parameters={"type": "object", "properties": {}},
        handler=_github_pr_status,
    )

    async def _github_create_pr(args: dict[str, Any]) -> str:
        if not shutil.which("gh"):
            return "GitHub CLI (`gh`) is not installed or not on PATH."
        title = str(args["title"]).strip()
        body = str(args["body"]).strip()
        base = str(args.get("base") or "main").strip()
        draft = bool(args.get("draft", True))

        env = build_scrubbed_env(sandbox_cfg)

        def _run() -> str:
            # Push current HEAD branch first
            push_res = subprocess.run(
                ["git", "push", "-u", "origin", "HEAD"],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if push_res.returncode != 0:
                return f"git push failed ({push_res.returncode}): {push_res.stderr or push_res.stdout}"

            cmd = ["gh", "pr", "create", "--base", base, "--title", title, "--body", body]
            if draft:
                cmd.append("--draft")
            pr_res = subprocess.run(
                cmd,
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            if pr_res.returncode != 0:
                return f"gh pr create failed ({pr_res.returncode}): {pr_res.stderr or pr_res.stdout}"
            return (pr_res.stdout or "Pull Request created.").strip()

        return await asyncio.to_thread(_run)

    registry.register(
        name="github_create_pr",
        description="Push the current branch and open a GitHub Pull Request (requires ApprovalGate when enabled).",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "PR title"},
                "body": {"type": "string", "description": "PR description in Markdown"},
                "base": {"type": "string", "description": "Target base branch (default 'main')"},
                "draft": {"type": "boolean", "description": "Create as draft PR (default true)"},
            },
            "required": ["title", "body"],
        },
        handler=_github_create_pr,
    )
