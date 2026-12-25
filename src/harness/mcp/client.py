"""
Zero-Dependency Native Model Context Protocol (MCP) Stdio Client.

Connects the Agent Harness to any external MCP server (such as `@playwright/mcp`,
`@modelcontextprotocol/server-sqlite`, `@modelcontextprotocol/server-postgres`, etc.)
over JSON-RPC 2.0 stdio and mounts discovered tools directly into `ToolRegistry`!
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

from harness.config import MCPServerConfig
from harness.tools.base import ToolRegistry


class MCPStdioClient:
    """Async JSON-RPC 2.0 stdio transport for Model Context Protocol servers."""

    def __init__(self, cfg: MCPServerConfig) -> None:
        self.cfg = cfg
        self._proc: asyncio.subprocess.Process | None = None
        self._req_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task[None] | None = None

    async def connect(self) -> None:
        env = {**os.environ, **self.cfg.env}
        self._proc = await asyncio.create_subprocess_exec(
            self.cfg.command,
            *self.cfg.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        self._reader_task = asyncio.create_task(self._read_stdout_loop())
        await self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "agent-harness", "version": "0.2.0"},
            },
        )
        await self.notify("notifications/initialized", {})

    async def _read_stdout_loop(self) -> None:
        assert self._proc and self._proc.stdout
        while True:
            line = await self._proc.stdout.readline()
            if not line:
                break
            decoded = line.decode("utf-8", errors="replace").strip()
            if not decoded:
                continue
            try:
                msg = json.loads(decoded)
            except json.JSONDecodeError:
                continue
            msg_id = msg.get("id")
            if isinstance(msg_id, int) and msg_id in self._pending:
                fut = self._pending.pop(msg_id)
                if not fut.done():
                    fut.set_result(msg)

    async def request(self, method: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        if not self._proc or not self._proc.stdin:
            raise RuntimeError(f"MCP server '{self.cfg.name}' is not connected.")
        self._req_id += 1
        req_id = self._req_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut

        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}) + "\n"
        self._proc.stdin.write(payload.encode("utf-8"))
        await self._proc.stdin.drain()

        resp = await asyncio.wait_for(fut, timeout=timeout)
        if "error" in resp:
            raise RuntimeError(f"MCP error from '{self.cfg.name}': {resp['error']}")
        return resp.get("result") or {}

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        if not self._proc or not self._proc.stdin:
            return
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n"
        self._proc.stdin.write(payload.encode("utf-8"))
        await self._proc.stdin.drain()

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self.request("tools/list", {})
        return list(result.get("tools") or [])

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self.request("tools/call", {"name": name, "arguments": arguments}, timeout=60.0)
        parts: list[str] = []
        for item in result.get("content") or []:
            if item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item))
        return "\n".join(parts) if parts else json.dumps(result)

    async def close(self) -> None:
        if self._reader_task:
            self._reader_task.cancel()
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except TimeoutError:
                self._proc.kill()


class MCPManager:
    """Connects all enabled MCP servers for a session and registers their tools."""

    def __init__(self, server_configs: list[MCPServerConfig]) -> None:
        self.configs = [c for c in server_configs if c.enabled]
        self._clients: list[MCPStdioClient] = []

    async def mount_into_registry(self, registry: ToolRegistry) -> int:
        mounted = 0
        for cfg in self.configs:
            client = MCPStdioClient(cfg)
            await client.connect()
            self._clients.append(client)
            tools = await client.list_tools()
            for t in tools:
                raw_name = str(t["name"])
                namespaced = f"mcp__{cfg.name}__{raw_name}"

                async def _invoke(
                    args: dict[str, Any], _c: MCPStdioClient = client, _n: str = raw_name
                ) -> str:
                    return await _c.call_tool(_n, args)

                registry.register(
                    name=namespaced,
                    description=f"[MCP:{cfg.name}] {t.get('description', raw_name)}",
                    parameters=t.get("inputSchema") or {"type": "object", "properties": {}},
                    handler=_invoke,
                )
                mounted += 1
        return mounted

    async def close_all(self) -> None:
        for client in self._clients:
            await client.close()
        self._clients.clear()
