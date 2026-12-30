"""
Managed Agents Hands Plane:
- Credential-scrubbed subprocess execution (prevents untrusted code from exfiltrating API keys)
- Background Dev-Server Lifecycle Manager (start_dev_server, check_dev_server, stop_dev_server)
- Verification suite runner & HTTP probe
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import httpx

from harness.config import SandboxConfig
from harness.tools.base import SandboxViolationError, ToolRegistry

EXPLICIT_SECRET_KEYS = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "CALTRA_SECRET_KEY",
    }
)


def build_scrubbed_env(sandbox_cfg: SandboxConfig) -> dict[str, str]:
    """
    Create a child process environment stripped of LLM/cloud credentials.
    Directly implements Anthropic's 'Scaling Managed Agents' isolation boundary.
    """
    env = dict(os.environ)
    if not sandbox_cfg.scrub_secret_env_vars:
        return env

    patterns = tuple(p.upper() for p in sandbox_cfg.extra_scrubbed_env_patterns)
    keys_to_strip = [
        k
        for k in env
        if k.upper() in EXPLICIT_SECRET_KEYS or any(pat in k.upper() for pat in patterns)
    ]
    for k in keys_to_strip:
        env.pop(k, None)
    return env


def validate_shell_command(command: str, sandbox_cfg: SandboxConfig) -> None:
    """Enforce security blocklist and protected .harness state file immutability."""
    if not sandbox_cfg.allow_shell:
        raise SandboxViolationError("Shell execution is disabled by sandbox policy.")

    cmd_lower = command.lower()
    for pattern in sandbox_cfg.blocked_patterns:
        if pattern.lower() in cmd_lower:
            raise SandboxViolationError(
                f"Command blocked by security policy (matched '{pattern}'): {command}"
            )

    if any(name in cmd_lower for name in ("feature_list.json", "sprint_contract.json")) and any(
        tok in cmd_lower
        for tok in (">", "set-content", "out-file", "rm ", "del ", "remove-item", "mv ", "move-item")
    ):
        raise SandboxViolationError(
            "Shell command may not overwrite, move, or delete protected .harness control files (feature_list.json / sprint_contract.json)."
        )


def is_docker_available() -> bool:
    """Return True if the Docker CLI is installed on PATH."""
    return shutil.which("docker") is not None


def detect_os_sandbox_backend() -> str:
    """Return native OS sandbox backend available without Docker."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "macos-seatbelt"
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "linux-bwrap"
    if os.name == "nt":
        return "windows-job-object"
    return "none"


def build_os_sandbox_command(
    command: str,
    workspace_root: Path,
    sandbox_cfg: SandboxConfig,
    *,
    platform_override: str | None = None,
) -> list[str] | None:
    """Construct OS-native sandbox wrapper command for macOS Seatbelt or Linux bubblewrap."""
    ws = str(workspace_root.resolve())
    plat = platform_override or sys.platform
    if plat == "darwin":
        net_rule = "(deny network*)" if sandbox_cfg.os_sandbox_block_network else ""
        escaped_ws = ws.replace('"', '\\"')
        profile = (
            f'(version 1) (allow default) (deny file-write*) '
            f'(allow file-write* (subpath "{escaped_ws}") (subpath "/private/tmp") (subpath "/tmp")) '
            f'{net_rule}'
        ).strip()
        return ["sandbox-exec", "-p", profile, "sh", "-lc", command]
    if plat.startswith("linux"):
        args = [
            "bwrap",
            "--ro-bind",
            "/",
            "/",
            "--bind",
            ws,
            ws,
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--die-with-parent",
        ]
        if sandbox_cfg.os_sandbox_block_network:
            args.append("--unshare-net")
        args.extend(["--", "sh", "-lc", command])
        return args
    return None


def _run_windows_job_subprocess(
    command: str, cwd: str, env: dict[str, str], timeout: int
) -> tuple[int, str, str]:
    """Execute command inside a Windows Job Object with KILL_ON_JOB_CLOSE limit."""
    from ctypes import wintypes

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    job = kernel32.CreateJobObjectW(None, None)
    if job:
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))

    proc = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        if job:
            with contextlib.suppress(Exception):
                kernel32.AssignProcessToJobObject(job, int(proc._handle))  # type: ignore[attr-defined]
        stdout_s, stderr_s = proc.communicate(timeout=timeout)
        return proc.returncode, stdout_s or "", stderr_s or ""
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(Exception):
            proc.communicate(timeout=2)
        raise
    finally:
        if job:
            kernel32.CloseHandle(job)


def build_docker_command(
    command: str, workspace_root: Path, sandbox_cfg: SandboxConfig
) -> list[str]:
    """Construct an isolated `docker run --rm` command mounting workspace_root."""
    args = [
        "docker",
        "run",
        "--rm",
        "--init",
        "-w",
        "/workspace",
        "-v",
        f"{workspace_root.resolve()}:/workspace",
        "--memory",
        sandbox_cfg.docker_memory_limit,
        "--cpus",
        sandbox_cfg.docker_cpu_limit,
    ]
    if sandbox_cfg.docker_network_disabled:
        args.append("--network=none")
    args.extend([sandbox_cfg.docker_image, "sh", "-lc", command])
    return args


async def execute_guarded_command(
    command: str,
    workspace_root: Path,
    sandbox_cfg: SandboxConfig,
    timeout_override: int | None = None,
) -> tuple[int, str]:
    """Execute a shell command inside workspace_root with credential scrubbing and timeout."""
    validate_shell_command(command, sandbox_cfg)
    timeout = timeout_override or sandbox_cfg.command_timeout_sec
    child_env = build_scrubbed_env(sandbox_cfg)

    use_docker = bool(sandbox_cfg.use_docker_sandbox)
    use_os = bool(sandbox_cfg.use_os_sandbox) and not use_docker
    os_backend = detect_os_sandbox_backend() if use_os else "none"

    if use_docker:
        if not is_docker_available():
            raise SandboxViolationError(
                "Docker Sandbox đang bật nhưng chưa tìm thấy lệnh `docker` trên PATH."
            )
        docker_cmd = build_docker_command(command, workspace_root, sandbox_cfg)

        def _run_sync() -> tuple[int, str]:
            completed = subprocess.run(
                docker_cmd,
                cwd=str(workspace_root.resolve()),
                env=child_env,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            combined = ""
            if completed.stdout:
                combined += completed.stdout
            if completed.stderr:
                combined += ("\n" if combined else "") + f"[stderr]\n{completed.stderr}"
            return completed.returncode, combined.strip() or "(no output)"
    elif use_os and os_backend in ("macos-seatbelt", "linux-bwrap"):
        os_cmd = build_os_sandbox_command(command, workspace_root, sandbox_cfg)
        assert os_cmd is not None

        def _run_sync() -> tuple[int, str]:
            completed = subprocess.run(
                os_cmd,
                cwd=str(workspace_root.resolve()),
                env=child_env,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            combined = ""
            if completed.stdout:
                combined += completed.stdout
            if completed.stderr:
                combined += ("\n" if combined else "") + f"[stderr]\n{completed.stderr}"
            return completed.returncode, combined.strip() or "(no output)"
    elif use_os and os_backend == "windows-job-object":

        def _run_sync() -> tuple[int, str]:
            rc, out_s, err_s = _run_windows_job_subprocess(
                command, str(workspace_root.resolve()), child_env, timeout
            )
            combined = out_s
            if err_s:
                combined += ("\n" if combined else "") + f"[stderr]\n{err_s}"
            return rc, combined.strip() or "(no output)"
    else:

        def _run_sync() -> tuple[int, str]:
            completed = subprocess.run(
                command,
                cwd=str(workspace_root.resolve()),
                env=child_env,
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            combined = ""
            if completed.stdout:
                combined += completed.stdout
            if completed.stderr:
                combined += ("\n" if combined else "") + f"[stderr]\n{completed.stderr}"
            return completed.returncode, combined.strip() or "(no output)"

    try:
        return await asyncio.to_thread(_run_sync)
    except subprocess.TimeoutExpired:
        return 124, f"Command timed out after {timeout}s: {command}"


@dataclass
class ManagedProcess:
    server_id: str
    command: str
    process: subprocess.Popen[str]
    log_path: Path
    log_handle: Any
    started_at: float = field(default_factory=time.time)


class DevServerManager:
    """
    Manages background web/API servers during Generator & Evaluator shifts so agents can run
    live HTTP and Playwright E2E checks without hanging the synchronous tool call or leaking processes.
    """

    def __init__(self, workspace_root: Path, sandbox_cfg: SandboxConfig, logs_dir: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.sandbox_cfg = sandbox_cfg
        self.logs_dir = logs_dir
        self._servers: dict[str, ManagedProcess] = {}

    async def start(
        self,
        server_id: str,
        command: str,
        ready_url: str | None = None,
        wait_ready_sec: float = 10.0,
    ) -> str:
        validate_shell_command(command, self.sandbox_cfg)
        if server_id in self._servers:
            await self.stop(server_id)
        if len(self._servers) >= self.sandbox_cfg.max_background_servers:
            raise SandboxViolationError(
                f"Maximum background servers ({self.sandbox_cfg.max_background_servers}) reached."
            )

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_dir / f"devserver_{server_id}.log"
        log_handle = log_path.open("w", encoding="utf-8")

        proc = subprocess.Popen(
            command,
            cwd=str(self.workspace_root),
            env=build_scrubbed_env(self.sandbox_cfg),
            shell=True,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        self._servers[server_id] = ManagedProcess(
            server_id=server_id,
            command=command,
            process=proc,
            log_path=log_path,
            log_handle=log_handle,
        )

        if ready_url:
            deadline = time.time() + wait_ready_sec
            async with httpx.AsyncClient(timeout=2.0) as client:
                while time.time() < deadline:
                    if proc.poll() is not None:
                        break
                    try:
                        resp = await client.get(ready_url)
                        if resp.status_code < 500:
                            return (
                                f"Started dev server '{server_id}' (pid={proc.pid}) and confirmed "
                                f"{ready_url} responded HTTP {resp.status_code}."
                            )
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.4)

        await asyncio.sleep(0.5)
        if proc.poll() is not None:
            logs = self.read_logs(server_id)
            await self.stop(server_id)
            return f"Dev server '{server_id}' exited immediately (code={proc.returncode}):\n{logs}"

        return f"Started background dev server '{server_id}' (pid={proc.pid})."

    def read_logs(self, server_id: str, max_chars: int = 6000) -> str:
        managed = self._servers.get(server_id)
        if managed is None:
            return f"No active server with id '{server_id}'."
        managed.log_handle.flush()
        text = (
            managed.log_path.read_text(encoding="utf-8", errors="replace")
            if managed.log_path.exists()
            else ""
        )
        status = "running" if managed.process.poll() is None else f"exited({managed.process.returncode})"
        return f"[server={server_id} status={status}]\n{text[-max_chars:] or '(no log output yet)'}"

    async def stop(self, server_id: str) -> str:
        managed = self._servers.pop(server_id, None)
        if managed is None:
            return f"Server '{server_id}' was not running."
        _terminate_process_tree(managed.process)
        try:
            managed.log_handle.close()
        except OSError:
            pass
        return f"Stopped dev server '{server_id}'."

    async def stop_all(self) -> None:
        for sid in list(self._servers):
            await self.stop(sid)


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


def register_execution_tools(
    registry: ToolRegistry,
    workspace_root: Path,
    sandbox_cfg: SandboxConfig,
    default_verify_command: str | None = None,
    verification_timeout_sec: int = 60,
    dev_server_manager: DevServerManager | None = None,
) -> None:
    """Register run_command, run_verification, http_probe, and dev-server lifecycle tools."""

    async def _run_command(args: dict[str, Any]) -> str:
        cmd = str(args["command"])
        code, output = await execute_guarded_command(cmd, workspace_root, sandbox_cfg)
        return f"[exit_code={code}]\n{output}"

    async def _run_verification(args: dict[str, Any]) -> str:
        cmd = str(args.get("command") or default_verify_command or "pytest")
        code, output = await execute_guarded_command(
            cmd,
            workspace_root,
            sandbox_cfg,
            timeout_override=verification_timeout_sec,
        )
        status = "PASSED" if code == 0 else "FAILED"
        return f"[verification={status} exit_code={code} command={cmd!r}]\n{output}"

    async def _http_probe(args: dict[str, Any]) -> str:
        url = str(args["url"])
        method = str(args.get("method") or "GET").upper()
        body = args.get("json_body")
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            resp = await client.request(method, url, json=body)
            snippet = resp.text[:4000]
            return f"[HTTP {resp.status_code} {method} {url}]\n{snippet}"

    registry.register(
        name="run_command",
        description="Run a credential-scrubbed shell command inside the workspace root with timeout & safety checks.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute"}
            },
            "required": ["command"],
        },
        handler=_run_command,
    )

    registry.register(
        name="run_verification",
        description="Execute the project test/verification suite to validate real runtime behavior.",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Optional verification command override",
                }
            },
        },
        handler=_run_verification,
    )

    registry.register(
        name="http_probe",
        description="Send an HTTP GET/POST/PUT/DELETE probe (with optional JSON body) to test live local endpoints.",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Target HTTP URL, e.g. http://127.0.0.1:8000/api/items"},
                "method": {"type": "string", "description": "HTTP method (GET, POST, PUT, DELETE)"},
                "json_body": {"type": "object", "description": "Optional JSON request payload"},
            },
            "required": ["url"],
        },
        handler=_http_probe,
    )

    if dev_server_manager is not None:

        async def _start_server(args: dict[str, Any]) -> str:
            return await dev_server_manager.start(
                server_id=str(args.get("server_id") or "app"),
                command=str(args["command"]),
                ready_url=args.get("ready_url"),
                wait_ready_sec=float(args.get("wait_ready_sec") or 10.0),
            )

        async def _check_server(args: dict[str, Any]) -> str:
            return dev_server_manager.read_logs(str(args.get("server_id") or "app"))

        async def _stop_server(args: dict[str, Any]) -> str:
            return await dev_server_manager.stop(str(args.get("server_id") or "app"))

        registry.register(
            name="start_dev_server",
            description="Launch a background dev/API server (e.g., uvicorn, vite, npm run dev) and optionally wait for ready_url.",
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command to launch server"},
                    "server_id": {"type": "string", "description": "Identifier (default 'app')"},
                    "ready_url": {"type": "string", "description": "Optional URL to poll until HTTP <500"},
                    "wait_ready_sec": {"type": "number", "description": "Seconds to wait for ready_url"},
                },
                "required": ["command"],
            },
            handler=_start_server,
        )

        registry.register(
            name="check_dev_server",
            description="Read recent stdout/stderr logs and running status of a background dev server.",
            parameters={
                "type": "object",
                "properties": {
                    "server_id": {"type": "string", "description": "Identifier (default 'app')"}
                },
            },
            handler=_check_server,
        )

        registry.register(
            name="stop_dev_server",
            description="Terminate a background dev server cleanly.",
            parameters={
                "type": "object",
                "properties": {
                    "server_id": {"type": "string", "description": "Identifier (default 'app')"}
                },
            },
            handler=_stop_server,
        )
