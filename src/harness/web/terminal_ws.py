"""
Persistent Interactive Shell Session over WebSocket for Caltra's Embedded Terminal.
Maintains working directory/environment state across commands with credential scrubbing
and sandbox validation (`validate_shell_command`).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path

from harness.config import SandboxConfig
from harness.tools.base import SandboxViolationError
from harness.tools.shell import build_scrubbed_env, validate_shell_command


class PersistentShellSession:
    """Async persistent shell subprocess streaming stdout/stderr to a WebSocket callback."""

    def __init__(
        self,
        workspace_root: Path,
        sandbox_cfg: SandboxConfig,
        on_output: Callable[[str], Awaitable[None]],
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.sandbox_cfg = sandbox_cfg
        self.on_output = on_output
        self.proc: asyncio.subprocess.Process | None = None
        self._reader_tasks: list[asyncio.Task[None]] = []
        self._closed = False

    async def start(self) -> None:
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        env = build_scrubbed_env(self.sandbox_cfg)
        if os.name == "nt":
            cmd = ["powershell.exe", "-NoLogo", "-NoProfile", "-NoExit", "-Command", "-"]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            cmd = ["/bin/sh"]
            flags = 0

        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(self.workspace_root),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            creationflags=flags,
        )
        self._reader_tasks = [
            asyncio.create_task(self._pump_stream(self.proc.stdout, is_err=False)),
            asyncio.create_task(self._pump_stream(self.proc.stderr, is_err=True)),
        ]

    async def _pump_stream(self, stream: asyncio.StreamReader | None, *, is_err: bool) -> None:
        if stream is None:
            return
        try:
            while not self._closed:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace")
                if is_err and text.strip():
                    await self.on_output(f"[stderr] {text}")
                else:
                    await self.on_output(text)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            pass

    async def send_command(self, command: str) -> None:
        cmd = command.rstrip("\r\n")
        if not cmd.strip():
            return
        try:
            validate_shell_command(cmd, self.sandbox_cfg)
        except SandboxViolationError as exc:
            await self.on_output(f"[SANDBOX BLOCKED] {exc}\n")
            return

        if self.proc is None or self.proc.stdin is None or self.proc.returncode is not None:
            await self.start()

        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write((cmd + "\n").encode("utf-8"))
        await self.proc.stdin.drain()

    async def close(self) -> None:
        self._closed = True
        for t in self._reader_tasks:
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        self._reader_tasks.clear()
        if self.proc is not None:
            if self.proc.stdin is not None:
                with contextlib.suppress(Exception):
                    self.proc.stdin.close()
            if self.proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), timeout=2.0)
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
