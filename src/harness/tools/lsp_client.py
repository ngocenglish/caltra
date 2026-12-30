"""
Multi-Language LSP (Language Server Protocol) Client over JSON-RPC 2.0 Stdio.

Detects installed language servers (`pyright-langserver`, `pylsp`,
`typescript-language-server`, `rust-analyzer`, `gopls`, `clangd`) and queries
semantic `definition`, `hover`, and `references` using standard `Content-Length` framing.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

LSP_SERVER_CONFIGS: dict[str, dict[str, Any]] = {
    "python": {
        "extensions": (".py",),
        "language_id": "python",
        "commands": (["pyright-langserver", "--stdio"], ["pylsp"]),
    },
    "typescript": {
        "extensions": (".ts", ".tsx", ".js", ".jsx"),
        "language_id": "typescript",
        "commands": (["typescript-language-server", "--stdio"],),
    },
    "rust": {
        "extensions": (".rs",),
        "language_id": "rust",
        "commands": (["rust-analyzer"],),
    },
    "go": {
        "extensions": (".go",),
        "language_id": "go",
        "commands": (["gopls"],),
    },
    "cpp": {
        "extensions": (".c", ".cpp", ".cc", ".h", ".hpp"),
        "language_id": "cpp",
        "commands": (["clangd"],),
    },
}


def detect_available_lsp_servers() -> dict[str, str | None]:
    """Return mapping of language -> discovered LSP binary path (or None if missing)."""
    found: dict[str, str | None] = {}
    for lang, cfg in LSP_SERVER_CONFIGS.items():
        binary = None
        for cmd in cfg["commands"]:
            path = shutil.which(cmd[0])
            if path:
                binary = path
                break
        found[lang] = binary
    return found


def resolve_lsp_command_for_file(file_path: Path) -> tuple[str, str, list[str]] | None:
    """Resolve `(language_name, language_id, command)` for a source file extension."""
    ext = file_path.suffix.lower()
    for lang, cfg in LSP_SERVER_CONFIGS.items():
        if ext in cfg["extensions"]:
            for cmd in cfg["commands"]:
                if shutil.which(cmd[0]):
                    return lang, str(cfg["language_id"]), list(cmd)
    return None


class LSPClient:
    """Lightweight async JSON-RPC 2.0 Language Server Protocol stdio client."""

    def __init__(self, command: list[str], cwd: Path) -> None:
        self.command = command
        self.cwd = cwd.resolve()
        self.proc: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._reader_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "LSPClient":
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def start(self) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self.proc = await asyncio.create_subprocess_exec(
            *self.command,
            cwd=str(self.cwd),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=flags,
        )
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _send_frame(self, payload: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise RuntimeError("LSP process is not started.")
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        self.proc.stdin.write(header + body)
        await self.proc.stdin.drain()

    async def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        stdout = self.proc.stdout
        try:
            while True:
                content_length = 0
                while True:
                    raw_line = await stdout.readline()
                    if not raw_line:
                        return
                    line = raw_line.decode("ascii", errors="ignore").strip()
                    if not line:
                        break
                    if line.lower().startswith("content-length:"):
                        try:
                            content_length = int(line.split(":", 1)[1].strip())
                        except ValueError:
                            content_length = 0
                if content_length <= 0:
                    continue
                body_bytes = await stdout.readexactly(content_length)
                msg = json.loads(body_bytes.decode("utf-8", errors="replace"))
                if "id" in msg and msg["id"] in self._pending:
                    fut = self._pending.pop(msg["id"])
                    if not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(str(msg["error"])))
                        else:
                            fut.set_result(msg.get("result"))
        except (asyncio.CancelledError, asyncio.IncompleteReadError, EOFError):
            pass
        finally:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(RuntimeError("LSP connection closed"))
            self._pending.clear()

    async def request(self, method: str, params: dict[str, Any] | None = None, timeout: float = 10.0) -> Any:
        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut
        await self._send_frame({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(req_id, None)

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        await self._send_frame({"jsonrpc": "2.0", "method": method, "params": params or {}})

    async def initialize(self, workspace_root: Path) -> dict[str, Any]:
        root_uri = workspace_root.resolve().as_uri()
        res = await self.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": root_uri,
                "capabilities": {
                    "textDocument": {
                        "hover": {"contentFormat": ["markdown", "plaintext"]},
                        "definition": {"linkSupport": False},
                        "references": {},
                    }
                },
            },
        )
        await self.notify("initialized", {})
        return res if isinstance(res, dict) else {}

    async def did_open(self, file_path: Path, language_id: str, text: str) -> None:
        await self.notify(
            "textDocument/didOpen",
            {
                "textDocument": {
                    "uri": file_path.resolve().as_uri(),
                    "languageId": language_id,
                    "version": 1,
                    "text": text,
                }
            },
        )

    async def definition(self, file_path: Path, line_zero_idx: int, character: int) -> Any:
        return await self.request(
            "textDocument/definition",
            {
                "textDocument": {"uri": file_path.resolve().as_uri()},
                "position": {"line": max(0, line_zero_idx), "character": max(0, character)},
            },
        )

    async def hover(self, file_path: Path, line_zero_idx: int, character: int) -> Any:
        return await self.request(
            "textDocument/hover",
            {
                "textDocument": {"uri": file_path.resolve().as_uri()},
                "position": {"line": max(0, line_zero_idx), "character": max(0, character)},
            },
        )

    async def references(self, file_path: Path, line_zero_idx: int, character: int) -> Any:
        return await self.request(
            "textDocument/references",
            {
                "textDocument": {"uri": file_path.resolve().as_uri()},
                "position": {"line": max(0, line_zero_idx), "character": max(0, character)},
                "context": {"includeDeclaration": True},
            },
        )

    async def close(self) -> None:
        if self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(Exception):
                await self.request("shutdown", {}, timeout=1.5)
            with contextlib.suppress(Exception):
                await self.notify("exit", {})
        if self._reader_task is not None:
            self._reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reader_task
            self._reader_task = None
        if self.proc is not None:
            if self.proc.stdin is not None:
                with contextlib.suppress(Exception):
                    self.proc.stdin.close()
            if self.proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), timeout=1.5)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        self.proc.kill()
                    with contextlib.suppress(Exception):
                        await self.proc.wait()
            for pipe_name in ("stdout", "stderr"):
                pipe = getattr(self.proc, pipe_name, None)
                transport = getattr(pipe, "_transport", None) if pipe else None
                if transport is not None:
                    with contextlib.suppress(Exception):
                        transport.close()
            self.proc = None
