"""
Headless Agent Client Protocol (ACP) JSON-RPC 2.0 Server over newline-delimited stdio.
Allows external IDEs (VS Code, Zed, Neovim) and automation harnesses to control Caltra:
- `initialize`
- `session/new`, `session/list`
- `session/prompt` (emits streaming `session/update` notifications)
- `session/rewind`
- `shutdown`
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.agents.chat_agent import run_interactive_chat_turn
from harness.config import HarnessConfig
from harness.core.hooks import HookEngine
from harness.llm.base import LLMProvider
from harness.llm.factory import create_provider
from harness.memory.chat_db import ChatThreadStore, capture_workspace_snapshot


class ACPServer:
    """Line-delimited JSON-RPC 2.0 server exposing Caltra's interactive harness."""

    def __init__(
        self,
        workspace_root: Path,
        cfg: HarnessConfig | None = None,
        *,
        provider: LLMProvider | None = None,
        notify_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or HarnessConfig.load()
        self._provider = provider
        self.store = ChatThreadStore(self.workspace_root)
        self._notify_cb = notify_cb
        self._shutdown_requested = False

    def _emit_notification(self, method: str, params: dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        if self._notify_cb is not None:
            self._notify_cb(payload)
        else:
            sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
            sys.stdout.flush()

    async def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        req_id = msg.get("id")
        method = str(msg.get("method") or "")
        params = msg.get("params") or {}

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": "1.0",
                    "serverInfo": {"name": "caltra-acp", "version": "0.5.0"},
                    "capabilities": {
                        "streaming": True,
                        "multiThread": True,
                        "rewind": True,
                    },
                }
            elif method == "session/new":
                title = str(params.get("title") or "ACP Session")
                result = self.store.create_thread(title=title)
            elif method == "session/list":
                q = str(params.get("query") or "")
                result = {"sessions": self.store.list_threads(query=q)}
            elif method == "session/prompt":
                result = await self._handle_prompt(params)
            elif method == "session/rewind":
                sid = str(params.get("sessionId") or "")
                turn_idx = params.get("turnIndex")
                if not sid:
                    raise ValueError("sessionId is required.")
                rewound = self.store.rewind_thread(
                    sid, int(turn_idx) if turn_idx is not None else None
                )
                result = {
                    "rewoundToTurn": rewound["rewound_to_turn"],
                    "restoredFiles": rewound["restored_files"],
                }
            elif method == "shutdown":
                self._shutdown_requested = True
                result = {"ok": True}
            else:
                if req_id is None:
                    return None
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
        except Exception as exc:  # noqa: BLE001
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    async def _handle_prompt(self, params: dict[str, Any]) -> dict[str, Any]:
        sid = str(params.get("sessionId") or "").strip()
        prompt = str(params.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty.")
        if not sid:
            sid = self.store.create_thread(title=prompt[:60])["id"]

        data = self.store.get_thread(sid)
        if data is None:
            sid = self.store.create_thread(title=prompt[:60])["id"]
            prior_msgs = []
        else:
            prior_msgs = data["messages"]

        provider = self._provider or create_provider(self.cfg.roles.generator)
        logs_dir = self.workspace_root / ".harness" / "logs"
        screenshots_dir = self.workspace_root / ".harness" / "screenshots"
        hook_engine = HookEngine(self.workspace_root, self.cfg.hooks, self.cfg.sandbox)
        pre_snap = capture_workspace_snapshot(self.workspace_root)

        def _on_evt(evt: str, payload: dict[str, Any]) -> None:
            if evt in ("assistant_delta", "tool_call", "tool_result", "assistant_thinking"):
                self._emit_notification(
                    "session/update",
                    {"sessionId": sid, "event": evt, "data": payload},
                )

        updated_history, res = await run_interactive_chat_turn(
            message=prompt,
            conversation_history=prior_msgs,
            workspace_root=self.workspace_root,
            provider=provider,
            cfg=self.cfg,
            logs_dir=logs_dir,
            screenshots_dir=screenshots_dir,
            hook_engine=hook_engine,
            on_event=_on_evt,
        )
        turn_idx = self.store.append_turn(
            sid,
            user_text=prompt,
            assistant_text=res.final_text,
            messages=updated_history,
            ui_events=[],
            pre_snapshot=pre_snap,
        )
        return {
            "sessionId": sid,
            "turnIndex": turn_idx,
            "text": res.final_text,
            "tokensUsed": res.total_input_tokens + res.total_output_tokens + res.total_thinking_tokens,
            "stopReason": res.stopped_reason,
        }

    async def serve_stdio(self) -> None:
        """Read JSON-RPC 2.0 requests line-by-line from stdin until EOF or `shutdown`."""
        loop = asyncio.get_running_loop()
        while not self._shutdown_requested:
            raw_line = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.stdout.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
                continue
            response = await self.handle_message(msg)
            if response is not None:
                sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
                sys.stdout.flush()
