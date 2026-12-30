"""
Interactive Multi-Turn Chat Agent for Caltra (DeepSeek-Harness-style conversational mode).

Supports:
- Multi-turn persistent conversation history inside a workspace
- Multimodal attachments (images + code/text snippets)
- Mid-turn clarifying questions via `ask_user` (bridged to `ApprovalGate`)
- Human-in-the-Loop approvals for dangerous tools (`run_command`, `write_file`, `edit_file`, `start_dev_server`)
- Dynamic `PluginManager` prompt addons & custom tools + `HARNESS.md` / `.harness/rules/*.md`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.config import HarnessConfig
from harness.core.approvals import ApprovalGate
from harness.core.hooks import HookEngine
from harness.core.loop import AgentLoop, EventCallback, SessionResult
from harness.llm.base import LLMProvider
from harness.mcp.client import MCPManager
from harness.memory.auto_memory import AutoMemoryStore
from harness.memory.git_ops import GitCheckpointManager
from harness.memory.project_rules import load_project_rules
from harness.memory.store import OutOfContextMemory
from harness.plugins.manager import PluginManager
from harness.schemas import Attachment, ChatMessage
from harness.tools.base import ToolRegistry
from harness.tools.browser import register_browser_qa_tools
from harness.tools.code_intel import register_code_intel_tools
from harness.tools.filesystem import register_filesystem_tools
from harness.tools.github_tools import register_github_tools
from harness.tools.shell import DevServerManager, register_execution_tools
from harness.tools.subagent import register_subagent_tool
from harness.tools.web_tools import register_web_tools

INTERACTIVE_CHAT_SYSTEM_PROMPT = """ROLE: INTERACTIVE CHAT AGENT
You are Caltra, an interactive software engineering assistant working directly inside the user's workspace.

Guidelines:
1. Inspect files (`list_dir`, `read_file`, `search_files`) before claiming anything about the codebase.
2. When modifying files or running commands, keep changes focused, clean, and verified (`run_verification` or tests).
3. If requirements are genuinely ambiguous or need a user design decision, invoke `ask_user` with clear options instead of guessing.
4. Keep responses concise, accurate, and grounded only in observed files and tool output.
"""


async def run_interactive_chat_turn(
    *,
    message: str,
    attachments: list[Attachment] | None = None,
    conversation_history: list[ChatMessage] | None = None,
    workspace_root: Path,
    provider: LLMProvider,
    cfg: HarnessConfig,
    logs_dir: Path,
    screenshots_dir: Path,
    hook_engine: HookEngine | None = None,
    approval_gate: ApprovalGate | None = None,
    disabled_plugins: set[str] | None = None,
    global_memory_dir: Path | None = None,
    on_event: EventCallback | None = None,
) -> tuple[list[ChatMessage], SessionResult]:
    """Execute one interactive user turn while preserving multi-turn conversation history."""
    registry = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
    dev_servers = DevServerManager(workspace_root, cfg.sandbox, logs_dir)
    mcp_manager = MCPManager(cfg.mcp_servers)
    plugin_mgr = PluginManager(workspace_root, disabled_ids=disabled_plugins)
    auto_mem = AutoMemoryStore(workspace_root, global_memory_dir)

    memory = OutOfContextMemory(workspace_root)
    verify_cmd = "pytest"
    if memory.features_path.is_file():
        try:
            verify_cmd = memory.load_feature_list().verification_command
        except Exception:  # noqa: BLE001
            pass

    register_filesystem_tools(registry, workspace_root, read_only=False)
    register_execution_tools(
        registry,
        workspace_root,
        cfg.sandbox,
        default_verify_command=verify_cmd,
        verification_timeout_sec=cfg.harness.verification_timeout_sec,
        dev_server_manager=dev_servers,
    )
    register_code_intel_tools(registry, workspace_root, cfg.sandbox)
    register_github_tools(registry, workspace_root, cfg.sandbox)
    if cfg.harness.enable_web_tools:
        register_web_tools(registry)
    if cfg.harness.enable_browser_qa_tools:
        register_browser_qa_tools(registry, screenshots_dir)
    register_subagent_tool(
        registry,
        workspace_root=workspace_root,
        provider=provider,
        cfg=cfg,
        logs_dir=logs_dir,
        verification_command=verify_cmd,
        on_event=on_event,
    )
    plugin_mgr.mount_tools(registry, cfg.sandbox)

    async def _remember_fact(args: dict[str, Any]) -> str:
        content = str(args["content"])
        category = str(args.get("category") or "convention")
        scope_raw = str(args.get("scope") or "workspace")
        scope = "global" if scope_raw == "global" else "workspace"
        entry = auto_mem.add_memory(content, category=category, scope=scope, source="agent")
        return f"Saved memory ({entry.id}, scope={entry.scope}, category={entry.category}): {entry.content}"

    async def _list_memories(args: dict[str, Any]) -> str:
        scope = str(args.get("scope") or "all")
        items = auto_mem.list_memories(scope=scope)
        if not items:
            return "(no saved memories)"
        return "\n".join(
            f"- [{m.id}] ({m.scope}/{m.category}) {m.content}" for m in items
        )

    async def _forget_fact(args: dict[str, Any]) -> str:
        mid = str(args["memory_id"])
        ok = auto_mem.delete_memory(mid)
        return f"Deleted memory '{mid}'." if ok else f"Memory '{mid}' not found."

    registry.register(
        name="remember_fact",
        description="Save a durable convention, build/test command, or user preference across future chat threads.",
        parameters={
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Concise fact or convention to remember"},
                "category": {"type": "string", "description": "convention | preference | architecture | command"},
                "scope": {"type": "string", "enum": ["workspace", "global"]},
            },
            "required": ["content"],
        },
        handler=_remember_fact,
    )
    registry.register(
        name="list_memories",
        description="List persisted Auto-Memory facts for this workspace and global profile.",
        parameters={
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["all", "workspace", "global"]},
            },
        },
        handler=_list_memories,
    )
    registry.register(
        name="forget_fact",
        description="Delete an obsolete Auto-Memory entry by ID.",
        parameters={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "8-char ID of memory to remove"},
            },
            "required": ["memory_id"],
        },
        handler=_forget_fact,
    )

    if approval_gate is not None:

        async def _ask_user(args: dict[str, Any]) -> str:
            q = str(args["question"])
            opts = [str(o) for o in (args.get("options") or [])]
            answer = await approval_gate.ask_user(q, opts)
            return f"User answered: {answer}"

        registry.register(
            name="ask_user",
            description="Ask the user a clarifying question (with optional quick-choice options) and wait for their answer.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "Clear question for the user"},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional suggested answers",
                    },
                },
                "required": ["question"],
            },
            handler=_ask_user,
        )

    try:
        if cfg.mcp_servers:
            await mcp_manager.mount_into_registry(registry)

        sys_prompt = INTERACTIVE_CHAT_SYSTEM_PROMPT
        if cfg.harness.load_project_rules_md:
            sys_prompt += load_project_rules(workspace_root)
        sys_prompt += auto_mem.render_for_prompt()
        sys_prompt += plugin_mgr.collect_prompt_addons()

        # Enrich first turn with brief workspace context if history is empty
        prompt_text = message
        if not conversation_history:
            git = GitCheckpointManager(workspace_root)
            git_hint = git.status_short() if (workspace_root / ".git").exists() else "(not a git repo)"
            prompt_text = (
                f"{message}\n\n"
                f"<!-- Workspace: {workspace_root.resolve()} | Git status: {git_hint} -->"
            )

        loop = AgentLoop(
            role_name="chat",
            provider=provider,
            registry=registry,
            loop_cfg=cfg.loop,
            logs_dir=logs_dir,
            hook_engine=hook_engine,
            approval_gate=approval_gate,
            on_event=on_event,
        )

        result = await loop.run(
            system_prompt=sys_prompt,
            initial_user_prompt=prompt_text,
            initial_attachments=attachments,
            existing_messages=conversation_history,
            session_tag="chat",
            temperature=cfg.roles.generator.temperature,
            max_tokens=cfg.roles.generator.max_tokens,
            thinking_budget_tokens=cfg.roles.generator.thinking_budget_tokens,
        )
        return result.transcript, result
    finally:
        await dev_servers.stop_all()
        await mcp_manager.close_all()
