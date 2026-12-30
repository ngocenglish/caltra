"""
Zero-Dependency Native Model Context Protocol (MCP) Stdio & Streamable HTTP/SSE Client.

Supports:
- Local stdio MCP subprocesses (`transport="stdio"`)
- Remote Streamable HTTP/SSE MCP endpoints (`transport="http"`, `Mcp-Session-Id`, Bearer token env)
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import httpx

from harness.config import MCPServerConfig
from harness.tools.base import ToolRegistry

MCP_CLIENT_VERSION = "0.7.0"


class MCPStdioClient:
    """Async JSON-RPC 2.0 stdio transport for local Model Context Protocol servers."""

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
                "clientInfo": {"name": "caltra", "version": MCP_CLIENT_VERSION},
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
        return _format_mcp_tool_result(result)

    async def close(self) -> None:
        if self._reader_task:
            self._reader_task.cancel()
        if self._proc and self._proc.returncode is None:
            self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except TimeoutError:
                self._proc.kill()


class MCPHttpClient:
    """Async Streamable HTTP + SSE transport for remote MCP servers."""

    def __init__(
        self,
        cfg: MCPServerConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.cfg = cfg
        if not cfg.url:
            raise ValueError(f"Remote MCP server '{cfg.name}' requires `url`.")
        self.url = cfg.url
        self._req_id = 0
        self.session_id: str | None = None
        self._client = httpx.AsyncClient(timeout=60.0, transport=transport)

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            **self.cfg.headers,
        }
        if self.cfg.bearer_token_env:
            tok = os.getenv(self.cfg.bearer_token_env, "").strip()
            if tok and "Authorization" not in headers:
                headers["Authorization"] = f"Bearer {tok}"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    @staticmethod
    def _parse_response(resp: httpx.Response, expected_id: int | None = None) -> dict[str, Any]:
        ctype = (resp.headers.get("content-type") or "").lower()
        if "text/event-stream" in ctype:
            last_obj: dict[str, Any] = {}
            for line in resp.text.splitlines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    last_obj = parsed
                    if expected_id is not None and parsed.get("id") == expected_id:
                        return parsed
            return last_obj
        if not resp.text.strip():
            return {}
        data = resp.json()
        return data if isinstance(data, dict) else {}

    async def connect(self) -> None:
        await self.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "caltra", "version": MCP_CLIENT_VERSION},
            },
        )
        await self.notify("notifications/initialized", {})

    async def request(self, method: str, params: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        self._req_id += 1
        req_id = self._req_id
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        resp = await self._client.post(
            self.url, headers=self._build_headers(), json=payload, timeout=timeout
        )
        resp.raise_for_status()
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid
        msg = self._parse_response(resp, expected_id=req_id)
        if "error" in msg:
            raise RuntimeError(f"MCP error from '{self.cfg.name}': {msg['error']}")
        return msg.get("result") or {}

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        resp = await self._client.post(self.url, headers=self._build_headers(), json=payload)
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid

    async def list_tools(self) -> list[dict[str, Any]]:
        result = await self.request("tools/list", {})
        return list(result.get("tools") or [])

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self.request("tools/call", {"name": name, "arguments": arguments}, timeout=60.0)
        return _format_mcp_tool_result(result)

    async def close(self) -> None:
        await self._client.aclose()


def _format_mcp_tool_result(result: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in result.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
        else:
            parts.append(json.dumps(item))
    return "\n".join(parts) if parts else json.dumps(result)


class MCPManager:
    """Connects all enabled stdio & remote HTTP MCP servers and registers their tools."""

    def __init__(self, server_configs: list[MCPServerConfig]) -> None:
        self.configs = [c for c in server_configs if c.enabled]
        self._clients: list[MCPStdioClient | MCPHttpClient] = []

    async def mount_into_registry(self, registry: ToolRegistry) -> int:
        mounted = 0
        for cfg in self.configs:
            is_http = cfg.transport == "http" or (not cfg.command and bool(cfg.url))
            client: MCPStdioClient | MCPHttpClient = (
                MCPHttpClient(cfg) if is_http else MCPStdioClient(cfg)
            )
            await client.connect()
            self._clients.append(client)
            tools = await client.list_tools()
            for t in tools:
                raw_name = str(t["name"])
                namespaced = f"mcp__{cfg.name}__{raw_name}"

                async def _invoke(
                    args: dict[str, Any], _c: MCPStdioClient | MCPHttpClient = client, _n: str = raw_name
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
