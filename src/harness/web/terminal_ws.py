"""
Persistent Interactive Shell Session over WebSocket for Caltra's Embedded Terminal.

- On POSIX (macOS / Linux): allocates a real kernel pseudo-terminal (`pty.openpty`) with
  `TIOCSWINSZ` resize and `^C` (`\x03`) interrupt support, falling back to pipes if headless.
- On Windows (or pipe fallback): uses persistent PowerShell subprocess pipes with
  credential scrubbing, `validate_shell_command`, and interrupt restart handling.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import struct
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path

from harness.config import SandboxConfig
from harness.tools.base import SandboxViolationError
from harness.tools.shell import build_scrubbed_env, validate_shell_command

try:
    import fcntl
    import pty
    import termios
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
    pty = None  # type: ignore[assignment]
    termios = None  # type: ignore[assignment]


class PersistentShellSession:
    """Async persistent shell subprocess streaming output to a WebSocket callback."""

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
        self._pty_proc: subprocess.Popen[bytes] | None = None
        self._master_fd: int | None = None
        self._reader_tasks: list[asyncio.Task[None]] = []
        self._closed = False
        self.cols: int = 100
        self.rows: int = 28
        self.mode: str = "pipe"

    async def start(self) -> None:
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self._closed = False
        env = build_scrubbed_env(self.sandbox_cfg)

        # Try real POSIX PTY when available on Linux / macOS
        if os.name != "nt" and pty is not None and fcntl is not None and termios is not None:
            try:
                master_fd, slave_fd = pty.openpty()
                winsize = struct.pack("HHHH", self.rows, self.cols, 0, 0)
                with contextlib.suppress(OSError):
                    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)
                shell_bin = env.get("SHELL") or "/bin/sh"
                env.setdefault("TERM", "xterm-256color")
                self._pty_proc = subprocess.Popen(
                    [shell_bin, "-i"] if shell_bin.endswith("bash") else [shell_bin],
                    cwd=str(self.workspace_root),
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    env=env,
                    preexec_fn=os.setsid,
                    close_fds=True,
                )
                os.close(slave_fd)
                self._master_fd = master_fd
                self.mode = "pty"
                self._reader_tasks = [asyncio.create_task(self._pump_pty_fd(master_fd))]
                return
            except OSError:
                self._master_fd = None
                self._pty_proc = None

        self.mode = "pipe"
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

    async def _pump_pty_fd(self, master_fd: int) -> None:
        loop = asyncio.get_running_loop()
        try:
            while not self._closed:
                data = await loop.run_in_executor(None, os.read, master_fd, 4096)
                if not data:
                    break
                await self.on_output(data.decode("utf-8", errors="replace"))
        except (asyncio.CancelledError, OSError):
            pass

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

    async def resize(self, cols: int, rows: int) -> None:
        self.cols = max(20, min(300, int(cols)))
        self.rows = max(5, min(120, int(rows)))
        if (
            self.mode == "pty"
            and self._master_fd is not None
            and fcntl is not None
            and termios is not None
        ):
            winsize = struct.pack("HHHH", self.rows, self.cols, 0, 0)
            with contextlib.suppress(OSError):
                fcntl.ioctl(self._master_fd, termios.TIOCSWINSZ, winsize)

    async def send_interrupt(self) -> None:
        """Send SIGINT / Ctrl+C to interactive PTY or restart stuck pipe process."""
        if self.mode == "pty" and self._master_fd is not None:
            with contextlib.suppress(OSError):
                os.write(self._master_fd, b"\x03")
            return
        await self.close()
        await self.on_output("^C\n")
        await self.start()

    async def send_command(self, command: str) -> None:
        cmd = command.rstrip("\r\n")
        if not cmd.strip():
            return
        try:
            validate_shell_command(cmd, self.sandbox_cfg)
        except SandboxViolationError as exc:
            await self.on_output(f"[SANDBOX BLOCKED] {exc}\n")
            return

        if self.mode == "pty" and self._master_fd is not None and self._pty_proc is not None:
            if self._pty_proc.poll() is not None:
                await self.close()
                await self.start()
            assert self._master_fd is not None
            os.write(self._master_fd, (cmd + "\n").encode("utf-8"))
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

        if self._master_fd is not None:
            with contextlib.suppress(OSError):
                os.close(self._master_fd)
            self._master_fd = None
        if self._pty_proc is not None:
            if self._pty_proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    self._pty_proc.terminate()
                with contextlib.suppress(Exception):
                    self._pty_proc.wait(timeout=1.5)
                if self._pty_proc.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        self._pty_proc.kill()
            self._pty_proc = None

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
