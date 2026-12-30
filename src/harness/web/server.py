"""
FastAPI Backend + Real-Time SSE Streaming Server for Harness Studio Web UI.
Provides a DeepSeek-Harness-style effortless local experience:
- Workspace switcher & health checks
- Hot-reloadable Settings (API keys masked, multi-model routing, rubric hard floors, toggles)
- Real-time Server-Sent Events stream of every agent turn, thinking block, tool call, contract, and QA score
- `@` file / feature / rule autocomplete and jailed file preview
- Plugins & Skills Hub browsing installed skills (`~/.gemini/config/skills/`) & editing `.harness/rules/*.md`
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sys
import time
import zlib
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from harness.agents.chat_agent import run_interactive_chat_turn
from harness.config import HarnessConfig
from harness.core.approvals import ApprovalGate, PermissionMode
from harness.core.hooks import HookEngine
from harness.core.scheduler import BackgroundScheduler, ScheduledJob
from harness.llm.factory import create_provider
from harness.memory.auto_memory import AutoMemoryStore
from harness.memory.chat_db import ChatThreadStore, capture_workspace_snapshot
from harness.memory.git_ops import (
    GitCheckpointManager,
    apply_hunk_action,
    parse_unified_diff_hunks,
)
from harness.memory.project_rules import load_project_rules
from harness.memory.repo_index import RepoIndex
from harness.memory.store import OutOfContextMemory
from harness.orchestrator import HarnessOrchestrator
from harness.plugins.manager import PluginManager, PluginManifest, PluginToolSpec
from harness.schemas import Attachment, ChatMessage, TokenUsage
from harness.session.events import (
    DurableSessionLog,
    TelemetryEntry,
    TelemetryLedger,
    estimate_cost_usd,
)
from harness.session.otlp import OTLPTraceExporter
from harness.tools.base import SandboxViolationError, resolve_jailed_path
from harness.tools.lsp_client import detect_available_lsp_servers
from harness.tools.shell import execute_guarded_command
from harness.web.registry import StudioRegistry, _normalize_base_url
from harness.web.terminal_ws import PersistentShellSession

APP_VERSION = "0.7.0"
STATIC_DIR = Path(__file__).parent / "static"
IGNORED_TREE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "worktrees"}


MAX_ATTACHMENTS_PER_TURN = 6
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024


def extract_pdf_text_from_base64(data_base64: str, max_chars: int = 24_000) -> str:
    """Best-effort pure-Python text extraction from base64-encoded PDF streams."""
    if not data_base64:
        return ""
    try:
        raw = base64.b64decode(data_base64.encode("ascii"), validate=False)
    except Exception:  # noqa: BLE001
        return ""

    chunks: list[str] = []
    # Decompress /Inspect PDF stream payloads
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\n?endstream", raw, flags=re.DOTALL):
        body = match.group(1)
        decoded = body
        try:
            decoded = zlib.decompress(body)
        except zlib.error:
            pass
        # Extract literal strings inside PDF text operators: (Hello) Tj or [(Hello) -20 (World)] TJ
        for txt_match in re.finditer(rb"\(((?:\\.|[^\\)]){1,500})\)", decoded):
            token = txt_match.group(1)
            token = (
                token.replace(rb"\(", b"(")
                .replace(rb"\)", b")")
                .replace(rb"\\", b"\\")
                .replace(rb"\n", b"\n")
                .replace(rb"\r", b"\r")
                .replace(rb"\t", b"\t")
            )
            text = token.decode("utf-8", errors="ignore").strip()
            if text and any(ch.isalnum() for ch in text):
                chunks.append(text)
        if sum(len(c) for c in chunks) >= max_chars:
            break

    merged = " ".join(chunks).strip()
    return merged[:max_chars]


class AttachmentPayload(BaseModel):
    name: str
    media_type: str = "text/plain"
    data_base64: str = ""
    text_content: str = ""


class RunStartRequest(BaseModel):
    workspace_id: str | None = None
    thread_id: str | None = None
    mode: str = "chat"  # chat | run | plan | bootstrap | step | evaluate
    goal: str = ""
    feature_id: str | None = None
    parallel: int | None = None
    judges: int | None = None
    attachments: list[AttachmentPayload] = Field(default_factory=list)
    permission_mode: str | None = None


class ThreadCreateRequest(BaseModel):
    title: str = "Cuộc trò chuyện mới"


class ThreadRewindRequest(BaseModel):
    turn_index: int | None = None


class ApprovalDecisionRequest(BaseModel):
    decision: str  # allow | allow_session | deny
    note: str = ""


class QuestionAnswerRequest(BaseModel):
    answer: str


class TerminalExecRequest(BaseModel):
    command: str


class PluginToggleRequest(BaseModel):
    enabled: bool


class PluginCreateRequest(BaseModel):
    id: str
    name: str
    description: str
    system_prompt_addon: str = ""
    tools: list[PluginToolSpec] = Field(default_factory=list)


class WorkspaceCreateRequest(BaseModel):
    path: str
    name: str | None = None
    create_if_missing: bool = False


class WorkspaceUpdateRequest(BaseModel):
    name: str | None = None
    path: str | None = None
    set_active: bool = False


class RuleWriteRequest(BaseModel):
    filename: str
    content: str


class MemoryCreateRequest(BaseModel):
    content: str
    category: str = "convention"
    scope: str = "workspace"


class ProviderTestRequest(BaseModel):
    base_url: str
    api_key: str = ""


class HunkActionRequest(BaseModel):
    path: str
    hunk_index: int
    action: Literal["stage", "discard"]


class ScheduleCreateRequest(BaseModel):
    name: str
    workspace_id: str
    prompt: str
    mode: Literal["chat", "run", "evaluate"] = "chat"
    interval_minutes: int = 60


class LiveRunHub:
    """Manages active asynchronous Harness run and broadcasts live SSE events to connected clients."""

    def __init__(self) -> None:
        self.running: bool = False
        self.active_mode: str | None = None
        self.active_workspace_id: str | None = None
        self.events_history: list[dict[str, Any]] = []
        self.approval_gate: ApprovalGate | None = None
        self.chat_histories: dict[tuple[str, str], list[ChatMessage]] = {}
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._task: asyncio.Task[None] | None = None
        self._seq: int = 0

    def publish(self, event_type: str, data: dict[str, Any], *, store: bool = True) -> None:
        self._seq += 1
        envelope = {
            "seq": self._seq,
            "ts": datetime.now(UTC).isoformat(),
            "event": event_type,
            "data": data,
        }
        if store:
            self.events_history.append(envelope)
            if len(self.events_history) > 1200:
                self.events_history = self.events_history[-800:]
        for q in list(self._subscribers):
            try:
                q.put_nowait(envelope)
            except asyncio.QueueFull:
                pass

    def mark_gate_resolved(self, event_type: str, gate_id: str, meta: dict[str, Any]) -> None:
        for env in reversed(self.events_history):
            if env.get("event") == event_type and env.get("data", {}).get("id") == gate_id:
                env["data"]["resolved"] = True
                env["data"].update(meta)
                break
        resolved_evt = "approval_resolved" if event_type == "approval_required" else "question_resolved"
        self.publish(resolved_evt, {"id": gate_id, **meta}, store=False)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=300)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def clear_history(self) -> None:
        self.events_history.clear()
        self._seq = 0

    def status_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "mode": self.active_mode,
            "workspace_id": self.active_workspace_id,
            "event_count": len(self.events_history),
        }

    async def stop(self) -> bool:
        if self.approval_gate is not None:
            self.approval_gate.cancel_all()
        for env in self.events_history:
            if env.get("event") in ("approval_required", "user_question_required") and not env.get("data", {}).get("resolved"):
                env["data"]["resolved"] = True
                env["data"]["cancelled"] = True
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self.publish("run_stopped", {"message": "Người dùng đã dừng phiên chạy."})
            return True
        return False


def create_app(base_dir: Path | None = None, default_config: HarnessConfig | None = None) -> FastAPI:
    app_root = (base_dir or Path.cwd()).resolve()
    registry = StudioRegistry(app_root)
    if default_config is not None:
        registry.config = default_config
    hub = LiveRunHub()
    scheduler = BackgroundScheduler(app_root / ".harness" / "schedules.json")

    async def _run_scheduled_job(job: ScheduledJob) -> str:
        if hub.running:
            return "skipped_busy"
        ws = registry.get_workspace(job.workspace_id) or registry.active_workspace()
        if ws is None or not ws.exists:
            return "skipped_missing_workspace"
        cfg = registry.config.model_copy(deep=True)
        provider = create_provider(cfg.roles.generator)
        logs_dir = ws.resolved_path / ".harness" / "logs"
        screenshots_dir = ws.resolved_path / ".harness" / "screenshots"
        await run_interactive_chat_turn(
            message=job.prompt,
            workspace_root=ws.resolved_path,
            provider=provider,
            cfg=cfg,
            logs_dir=logs_dir,
            screenshots_dir=screenshots_dir,
            approval_gate=ApprovalGate(mode="auto"),
            disabled_plugins=set(registry.state.disabled_plugins),
            global_memory_dir=registry.base_dir / ".harness",
        )
        return "completed"

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        scheduler.start(_run_scheduled_job, poll_interval_sec=15.0)
        try:
            yield
        finally:
            await scheduler.stop()

    app = FastAPI(title="Caltra", version=APP_VERSION, lifespan=_lifespan)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.svg")
    @app.get("/favicon.ico")
    async def favicon() -> Response:
        icon_file = STATIC_DIR / "caltra-icon.png"
        if icon_file.is_file():
            return FileResponse(icon_file, media_type="image/png")
        return Response(status_code=204)

    # ------------------------------------------------------------------
    # State & Workspace Management
    # ------------------------------------------------------------------
    @app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        active = registry.active_workspace()
        return {
            "version": APP_VERSION,
            "app_root": str(app_root),
            "active_workspace_id": active.id if active else None,
            "workspaces": registry.list_workspaces(),
            "run_status": hub.status_dict(),
            "settings": registry.public_settings(),
            "permission_mode": registry.state.permission_mode,
            "disabled_plugins": list(registry.state.disabled_plugins),
            "slash_commands": _slash_commands_catalog(),
        }

    @app.get("/api/updates/check")
    async def check_for_updates() -> dict[str, Any]:
        url = "https://api.github.com/repos/ngocenglish/caltra/releases/latest"
        try:
            async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
                resp = await client.get(url, headers={"Accept": "application/vnd.github+json"})
            if resp.status_code != 200:
                return {
                    "current_version": APP_VERSION,
                    "latest_version": APP_VERSION,
                    "update_available": False,
                    "release_url": "",
                    "checked": False,
                }
            data = resp.json()
            latest = str(data.get("tag_name") or "").lstrip("v").strip() or APP_VERSION
            rel_url = str(data.get("html_url") or "")
            return {
                "current_version": APP_VERSION,
                "latest_version": latest,
                "update_available": _is_newer_version(latest, APP_VERSION),
                "release_url": rel_url,
                "checked": True,
            }
        except Exception:  # noqa: BLE001
            return {
                "current_version": APP_VERSION,
                "latest_version": APP_VERSION,
                "update_available": False,
                "release_url": "",
                "checked": False,
            }

    @app.get("/api/license")
    async def get_license_info() -> dict[str, Any]:
        return {
            "spdx": "MIT",
            "version": APP_VERSION,
            "license_text": _read_license_file("LICENSE"),
            "third_party_text": _read_license_file("THIRD_PARTY_LICENSES.md"),
        }

    @app.post("/api/workspaces")
    async def add_workspace(req: WorkspaceCreateRequest) -> dict[str, Any]:
        try:
            ws = registry.add_workspace(req.path, req.name, create_if_missing=req.create_if_missing)
            return ws.to_public_dict()
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/workspaces/{workspace_id}")
    async def update_workspace(workspace_id: str, req: WorkspaceUpdateRequest) -> dict[str, Any]:
        try:
            ws = registry.update_workspace(
                workspace_id, name=req.name, path=req.path, set_active=req.set_active
            )
            return ws.to_public_dict()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/workspaces/{workspace_id}")
    async def delete_workspace(workspace_id: str) -> dict[str, Any]:
        registry.remove_workspace(workspace_id)
        return {"ok": True, "active_workspace_id": registry.state.active_workspace_id}

    # ------------------------------------------------------------------
    # Workspace Snapshot (Features, Spec, Contract, Git, Telemetry, Files, Logs)
    # ------------------------------------------------------------------
    @app.get("/api/workspaces/{workspace_id}/snapshot")
    async def get_workspace_snapshot(workspace_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        if not ws.exists:
            return {
                "workspace": ws.to_public_dict(),
                "initialized": False,
                "features": [],
                "counts": {"total": 0, "passing": 0, "failing": 0, "blocked": 0, "other": 0},
                "spec": "",
                "progress": "",
                "sprint_contract": None,
                "git_log": "(thư mục không tồn tại)",
                "git_status": "",
                "telemetry": TelemetryLedger(ws.resolved_path / ".harness").summary(),
                "files": [],
                "logs": [],
                "rules": [],
            }

        root = ws.resolved_path
        memory = OutOfContextMemory(root)
        git = GitCheckpointManager(root)
        initialized = memory.is_initialized()
        features: list[dict[str, Any]] = []
        counts = {"total": 0, "passing": 0, "failing": 0, "blocked": 0, "other": 0}
        project_name = ws.name
        verification_command = ""
        if initialized:
            try:
                artifact = memory.load_feature_list()
                project_name = artifact.project_name
                verification_command = artifact.verification_command
                features = [f.model_dump(mode="json") for f in artifact.features]
                counts = artifact.summary_counts()
            except Exception:  # noqa: BLE001
                pass

        contract = memory.read_sprint_contract()
        logs_list: list[dict[str, Any]] = []
        if memory.logs_dir.is_dir():
            for lf in sorted(memory.logs_dir.glob("*.jsonl"), reverse=True)[:50]:
                logs_list.append(
                    {"name": lf.name, "size": lf.stat().st_size, "mtime": lf.stat().st_mtime}
                )

        return {
            "workspace": ws.to_public_dict(),
            "project_name": project_name,
            "verification_command": verification_command,
            "initialized": initialized,
            "features": features,
            "counts": counts,
            "spec": memory.read_spec() if memory.spec_path.exists() else "",
            "progress": memory.read_recent_progress(max_chars=12_000)
            if memory.progress_path.exists()
            else "",
            "sprint_contract": contract.model_dump(mode="json") if contract else None,
            "git_log": git.recent_log(limit=12) if (root / ".git").exists() else "(chưa khởi tạo Git)",
            "git_status": git.status_short() if (root / ".git").exists() else "",
            "telemetry": TelemetryLedger(memory.harness_dir).summary(),
            "telemetry_entries": [
                e.model_dump(mode="json") for e in TelemetryLedger(memory.harness_dir).load_all()[-40:]
            ],
            "files": _list_workspace_files(root, max_files=220),
            "logs": logs_list,
            "rules": _list_rule_files(root),
            "has_project_rules": bool(load_project_rules(root)),
            "lsp_servers": detect_available_lsp_servers(),
            "memories": [
                m.model_dump(mode="json")
                for m in AutoMemoryStore(root, registry.base_dir / ".harness").list_memories()
            ],
        }

    @app.get("/api/workspaces/{workspace_id}/file")
    async def read_workspace_file(workspace_id: str, path: str = Query(...)) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        try:
            target = resolve_jailed_path(ws.resolved_path, path, for_write=False)
        except SandboxViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Không tìm thấy file.")
        content = target.read_text(encoding="utf-8", errors="replace")
        truncated = len(content) > 80_000
        return {
            "path": path,
            "content": content[:80_000],
            "truncated": truncated,
            "size": target.stat().st_size,
        }

    @app.get("/api/workspaces/{workspace_id}/logs/{log_name}")
    async def inspect_log_file(workspace_id: str, log_name: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        if "/" in log_name or "\\" in log_name or ".." in log_name or not log_name.endswith(".jsonl"):
            raise HTTPException(status_code=400, detail="Tên file log không hợp lệ.")
        log_path = ws.resolved_path / ".harness" / "logs" / log_name
        if not log_path.is_file():
            raise HTTPException(status_code=404, detail="Không tìm thấy session log.")
        events = DurableSessionLog.load_events(log_path)
        meta, reconstructed = DurableSessionLog.reconstruct_messages(log_path)
        return {
            "log_name": log_name,
            "model": meta.get("model", ""),
            "role": meta.get("role", ""),
            "events": [e.model_dump(mode="json") for e in events],
            "reconstructed_count": len(reconstructed),
        }

    # ------------------------------------------------------------------
    # Project Rules ("Creator Mode" for `.harness/rules/*.md`)
    # ------------------------------------------------------------------
    @app.get("/api/workspaces/{workspace_id}/rules")
    async def list_rules(workspace_id: str) -> list[dict[str, Any]]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            return []
        return _list_rule_files(ws.resolved_path)

    @app.post("/api/workspaces/{workspace_id}/rules")
    async def save_rule(workspace_id: str, req: RuleWriteRequest) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "-", req.filename.strip())
        if not safe_name.endswith(".md"):
            safe_name += ".md"
        rules_dir = ws.resolved_path / ".harness" / "rules"
        rules_dir.mkdir(parents=True, exist_ok=True)
        target = rules_dir / safe_name
        target.write_text(req.content.strip() + "\n", encoding="utf-8")
        return {"ok": True, "filename": safe_name, "path": f".harness/rules/{safe_name}"}

    @app.delete("/api/workspaces/{workspace_id}/rules/{filename}")
    async def delete_rule(workspace_id: str, filename: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        if "/" in filename or "\\" in filename or ".." in filename:
            raise HTTPException(status_code=400, detail="Tên file không hợp lệ.")
        target = ws.resolved_path / ".harness" / "rules" / filename
        if target.is_file():
            target.unlink()
        return {"ok": True}

    # ------------------------------------------------------------------
    # Persistent Auto-Memory API (Workspace + Global)
    # ------------------------------------------------------------------
    @app.get("/api/workspaces/{workspace_id}/memories")
    async def list_workspace_memories(workspace_id: str) -> list[dict[str, Any]]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        store = AutoMemoryStore(ws.resolved_path, registry.base_dir / ".harness")
        return [m.model_dump(mode="json") for m in store.list_memories()]

    @app.post("/api/workspaces/{workspace_id}/memories")
    async def add_workspace_memory(workspace_id: str, req: MemoryCreateRequest) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        scope = "global" if req.scope == "global" else "workspace"
        store = AutoMemoryStore(ws.resolved_path, registry.base_dir / ".harness")
        try:
            entry = store.add_memory(
                req.content, category=req.category or "convention", scope=scope, source="manual"
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "memory": entry.model_dump(mode="json")}

    @app.delete("/api/workspaces/{workspace_id}/memories/{memory_id}")
    async def delete_workspace_memory(workspace_id: str, memory_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        store = AutoMemoryStore(ws.resolved_path, registry.base_dir / ".harness")
        deleted = store.delete_memory(memory_id)
        return {"ok": True, "deleted": deleted}

    # ------------------------------------------------------------------
    # Repo Map, Eval Reports & Recurring Task Scheduler API
    # ------------------------------------------------------------------
    @app.get("/api/workspaces/{workspace_id}/repo-map")
    async def get_workspace_repo_map(workspace_id: str, max_files: int = 25) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        idx = RepoIndex(ws.resolved_path)
        return {"workspace_id": ws.id, "repo_map": idx.build_repo_map(max_files=max_files)}

    @app.get("/api/workspaces/{workspace_id}/evals")
    async def list_workspace_evals(workspace_id: str) -> list[dict[str, Any]]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            return []
        eval_dir = ws.resolved_path / ".harness" / "evals"
        if not eval_dir.is_dir():
            return []
        reports: list[dict[str, Any]] = []
        for fp in sorted(eval_dir.glob("*.json"), reverse=True)[:30]:
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                data["_file"] = fp.name
                reports.append(data)
            except Exception:  # noqa: BLE001
                continue
        return reports

    @app.get("/api/schedules")
    async def list_schedules() -> list[dict[str, Any]]:
        return [j.model_dump(mode="json") for j in scheduler.list_jobs()]

    @app.post("/api/schedules")
    async def create_schedule(req: ScheduleCreateRequest) -> dict[str, Any]:
        if not req.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt tác vụ định kỳ không được trống.")
        job = scheduler.add_job(
            name=req.name,
            workspace_id=req.workspace_id,
            prompt=req.prompt,
            mode=req.mode,
            interval_minutes=req.interval_minutes,
        )
        return {"ok": True, "job": job.model_dump(mode="json")}

    @app.post("/api/schedules/{job_id}/toggle")
    async def toggle_schedule(job_id: str) -> dict[str, Any]:
        job = scheduler.toggle_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy lịch chạy.")
        return {"ok": True, "job": job.model_dump(mode="json")}

    @app.delete("/api/schedules/{job_id}")
    async def delete_schedule(job_id: str) -> dict[str, Any]:
        return {"ok": True, "deleted": scheduler.delete_job(job_id)}

    # ------------------------------------------------------------------
    # Settings (Hot-Reloadable, Zero Server Restart!)
    # ------------------------------------------------------------------
    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return registry.public_settings()

    @app.post("/api/settings")
    async def update_settings(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            updated = registry.apply_settings_update(payload)
            return {"ok": True, "settings": updated}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/providers/test-openai")
    async def test_openai_endpoint(req: ProviderTestRequest) -> dict[str, Any]:
        normalized = _normalize_base_url(req.base_url)
        if not normalized:
            raise HTTPException(status_code=400, detail="Hãy nhập Base URL của endpoint.")

        api_key = req.api_key.strip() or os.getenv("OPENAI_API_KEY", "").strip()
        headers: dict[str, str] = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        models_url = f"{normalized}/models"
        started = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
                resp = await client.get(models_url, headers=headers)
            latency_ms = int((time.perf_counter() - started) * 1000)
            if resp.status_code >= 400:
                snippet = resp.text[:200].replace(api_key, "***") if api_key else resp.text[:200]
                return {
                    "ok": False,
                    "base_url": normalized,
                    "status_code": resp.status_code,
                    "latency_ms": latency_ms,
                    "models": [],
                    "error": f"HTTP {resp.status_code}: {snippet}",
                }
            payload = resp.json() if resp.content else {}
            found: list[str] = []
            for item in payload.get("data") or []:
                if isinstance(item, dict) and item.get("id"):
                    found.append(str(item["id"]))
            for item in payload.get("models") or []:
                if isinstance(item, dict) and (item.get("id") or item.get("name")):
                    found.append(str(item.get("id") or item.get("name")))
            unique_models = sorted(dict.fromkeys(found))
            return {
                "ok": True,
                "base_url": normalized,
                "status_code": resp.status_code,
                "latency_ms": latency_ms,
                "models": unique_models,
            }
        except Exception as exc:  # noqa: BLE001
            latency_ms = int((time.perf_counter() - started) * 1000)
            msg = str(exc)
            if api_key:
                msg = msg.replace(api_key, "***")
            return {
                "ok": False,
                "base_url": normalized,
                "status_code": 0,
                "latency_ms": latency_ms,
                "models": [],
                "error": msg,
            }

    # ------------------------------------------------------------------
    # Installed Skills Catalog (Plugins & Skills Hub)
    # ------------------------------------------------------------------
    @app.get("/api/skills")
    async def list_installed_skills(q: str = Query(default="")) -> dict[str, Any]:
        skills = _discover_installed_skills(app_root)
        query = q.strip().lower()
        if query:
            skills = [
                s
                for s in skills
                if query in s["name"].lower()
                or query in s["description"].lower()
                or query in s["category"].lower()
            ]
        return {"total": len(skills), "skills": skills[:180]}

    # ------------------------------------------------------------------
    # Run Execution & Live SSE Stream
    # ------------------------------------------------------------------
    @app.get("/api/runs/events")
    async def get_run_events() -> dict[str, Any]:
        return {"status": hub.status_dict(), "events": hub.events_history[-250:]}

    @app.get("/api/workspaces/{workspace_id}/threads")
    async def list_workspace_threads(
        workspace_id: str, q: str = Query(default="")
    ) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        store = ChatThreadStore(ws.resolved_path)
        return {"threads": store.list_threads(query=q)}

    @app.post("/api/workspaces/{workspace_id}/threads")
    async def create_workspace_thread(
        workspace_id: str, req: ThreadCreateRequest
    ) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        store = ChatThreadStore(ws.resolved_path)
        thread = store.create_thread(title=req.title)
        return {"thread": thread}

    @app.get("/api/workspaces/{workspace_id}/threads/{thread_id}")
    async def get_workspace_thread(workspace_id: str, thread_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        store = ChatThreadStore(ws.resolved_path)
        data = store.get_thread(thread_id)
        if data is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy cuộc trò chuyện.")
        hub.chat_histories[(workspace_id, thread_id)] = data["messages"]
        return {
            "workspace_id": workspace_id,
            "thread": data["thread"],
            "events": data["events"],
            "turns": data["turns"],
            "message_count": len(data["messages"]),
        }

    @app.delete("/api/workspaces/{workspace_id}/threads/{thread_id}")
    async def delete_workspace_thread(workspace_id: str, thread_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        store = ChatThreadStore(ws.resolved_path)
        deleted = store.delete_thread(thread_id)
        hub.chat_histories.pop((workspace_id, thread_id), None)
        return {"ok": True, "deleted": deleted}

    @app.post("/api/workspaces/{workspace_id}/threads/{thread_id}/rewind")
    async def rewind_workspace_thread(
        workspace_id: str, thread_id: str, req: ThreadRewindRequest
    ) -> dict[str, Any]:
        if hub.running:
            raise HTTPException(status_code=409, detail="Không thể hoàn tác khi tác vụ đang chạy.")
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        store = ChatThreadStore(ws.resolved_path)
        try:
            rewound = store.rewind_thread(thread_id, req.turn_index)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        hub.chat_histories[(workspace_id, thread_id)] = rewound["messages"]
        hub.clear_history()
        return {
            "ok": True,
            "thread_id": thread_id,
            "rewound_to_turn": rewound["rewound_to_turn"],
            "restored_files": rewound["restored_files"],
            "events": rewound["events"],
            "turns": rewound["turns"],
        }

    @app.get("/api/workspaces/{workspace_id}/chat")
    async def get_workspace_chat(workspace_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        store = ChatThreadStore(ws.resolved_path)
        threads = store.list_threads()
        if not threads:
            return {"workspace_id": workspace_id, "thread_id": None, "events": [], "turns": [], "message_count": 0}
        tid = threads[0]["id"]
        data = store.get_thread(tid) or {"messages": [], "events": [], "turns": []}
        if data["messages"]:
            hub.chat_histories[(workspace_id, tid)] = data["messages"]
        return {
            "workspace_id": workspace_id,
            "thread_id": tid,
            "events": data["events"],
            "turns": data["turns"],
            "message_count": len(data["messages"]),
        }

    @app.post("/api/runs/clear")
    async def clear_run_events(
        workspace_id: str | None = Query(default=None),
        thread_id: str | None = Query(default=None),
        clear_chat: bool = Query(default=False),
    ) -> dict[str, Any]:
        if hub.running:
            raise HTTPException(status_code=409, detail="Không thể xoá log khi đang chạy.")
        hub.clear_history()
        if clear_chat:
            targets: list[Any] = []
            if workspace_id:
                ws = registry.get_workspace(workspace_id)
                if ws is not None:
                    targets.append(ws)
            else:
                targets = list(registry.state.workspaces)
            for ws_entry in targets:
                store = ChatThreadStore(ws_entry.resolved_path)
                if thread_id:
                    store.delete_thread(thread_id)
                    hub.chat_histories.pop((ws_entry.id, thread_id), None)
                else:
                    for t in store.list_threads():
                        store.delete_thread(t["id"])
                        hub.chat_histories.pop((ws_entry.id, t["id"]), None)
                _clear_chat_store(ws_entry.resolved_path)
        return {"ok": True}

    @app.post("/api/runs/stop")
    async def stop_run() -> dict[str, Any]:
        stopped = await hub.stop()
        return {"stopped": stopped, "status": hub.status_dict()}

    @app.post("/api/runs/approvals/{approval_id}")
    async def resolve_run_approval(approval_id: str, req: ApprovalDecisionRequest) -> dict[str, Any]:
        if hub.approval_gate is None:
            raise HTTPException(status_code=404, detail="Không có phiên chờ phê duyệt.")
        ok = hub.approval_gate.resolve_approval(approval_id, req.decision, req.note)
        if not ok:
            raise HTTPException(status_code=404, detail="Yêu cầu phê duyệt đã hết hạn hoặc không tồn tại.")
        hub.mark_gate_resolved("approval_required", approval_id, {"decision": req.decision, "note": req.note})
        return {"ok": True, "approval_id": approval_id, "decision": req.decision}

    @app.post("/api/runs/questions/{question_id}")
    async def resolve_run_question(question_id: str, req: QuestionAnswerRequest) -> dict[str, Any]:
        if hub.approval_gate is None:
            raise HTTPException(status_code=404, detail="Không có câu hỏi đang chờ trả lời.")
        ok = hub.approval_gate.resolve_question(question_id, req.answer)
        if not ok:
            raise HTTPException(status_code=404, detail="Câu hỏi đã hết hạn hoặc không tồn tại.")
        hub.mark_gate_resolved("user_question_required", question_id, {"answer": req.answer})
        return {"ok": True, "question_id": question_id}

    @app.post("/api/runs/start")
    async def start_run(req: RunStartRequest) -> dict[str, Any]:
        if hub.running:
            raise HTTPException(status_code=409, detail="Một tác vụ Harness khác đang chạy.")

        ws = registry.get_workspace(req.workspace_id) or registry.active_workspace()
        if ws is None:
            raise HTTPException(status_code=400, detail="Hãy chọn hoặc thêm một Workspace trước.")

        mode = req.mode.lower().strip()
        if mode not in ("chat", "run", "plan", "bootstrap", "step", "evaluate"):
            raise HTTPException(status_code=400, detail=f"Chế độ không hỗ trợ: {mode}")
        goal = req.goal.strip()
        if mode in ("run", "plan") and not goal:
            raise HTTPException(status_code=400, detail="Hãy nhập mô tả mục tiêu cần xây dựng.")
        if mode == "chat" and not goal and not req.attachments:
            raise HTTPException(status_code=400, detail="Hãy nhập tin nhắn hoặc đính kèm tệp để Chat.")

        perm_mode_str = (req.permission_mode or registry.state.permission_mode or "ask_dangerous").strip()
        if perm_mode_str not in ("auto", "ask_dangerous", "ask_all"):
            perm_mode_str = "ask_dangerous"
        if req.permission_mode:
            registry.set_permission_mode(perm_mode_str)
        perm_mode: PermissionMode = perm_mode_str  # type: ignore[assignment]

        if mode != "chat":
            hub.clear_history()
        hub.running = True
        hub.active_mode = mode
        hub.active_workspace_id = ws.id
        gate = ApprovalGate(mode=perm_mode, on_event=lambda evt, data: hub.publish(evt, data))
        hub.approval_gate = gate

        if len(req.attachments) > MAX_ATTACHMENTS_PER_TURN:
            raise HTTPException(
                status_code=400,
                detail=f"Tối đa {MAX_ATTACHMENTS_PER_TURN} tệp đính kèm mỗi lượt.",
            )

        attachments: list[Attachment] = []
        for a in req.attachments:
            if a.data_base64:
                approx_bytes = (len(a.data_base64) * 3) // 4
                if approx_bytes > MAX_ATTACHMENT_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Tệp '{a.name}' vượt quá giới hạn 10MB.",
                    )
            extracted_txt = a.text_content
            if a.media_type == "application/pdf" and a.data_base64 and not extracted_txt:
                extracted_txt = extract_pdf_text_from_base64(a.data_base64)
            attachments.append(
                Attachment(
                    name=a.name,
                    media_type=a.media_type,
                    data_base64=a.data_base64,
                    text_content=extracted_txt,
                )
            )

        async def _execute_job() -> None:
            try:
                cfg = registry.config.model_copy(deep=True)
                goal_text = goal

                if req.parallel is not None:
                    cfg.harness.parallel_worktree_workers = max(1, req.parallel)
                if req.judges is not None:
                    cfg.harness.evaluator_voting_judges = max(1, req.judges)

                disabled_plugins = set(registry.state.disabled_plugins)

                hub.publish(
                    "run_started",
                    {
                        "mode": mode,
                        "workspace_id": ws.id,
                        "workspace_name": ws.name,
                        "workspace_path": str(ws.resolved_path),
                        "goal": goal_text,
                        "permission_mode": perm_mode,
                    },
                )

                if mode == "chat":
                    ws.resolved_path.mkdir(parents=True, exist_ok=True)
                    provider = create_provider(cfg.roles.generator)
                    logs_dir = ws.resolved_path / ".harness" / "logs"
                    screenshots_dir = ws.resolved_path / ".harness" / "screenshots"
                    hook_engine = HookEngine(ws.resolved_path, cfg.hooks, cfg.sandbox)

                    store = ChatThreadStore(ws.resolved_path)
                    tid = req.thread_id
                    thread_data = store.get_thread(tid) if tid else None
                    if thread_data is None:
                        existing_threads = store.list_threads()
                        if tid is None and existing_threads:
                            tid = existing_threads[0]["id"]
                            thread_data = store.get_thread(tid)
                        else:
                            created = store.create_thread(title=goal_text[:64] or "Cuộc trò chuyện mới")
                            tid = created["id"]
                            thread_data = store.get_thread(tid)
                    assert tid is not None
                    prior_msgs = hub.chat_histories.get((ws.id, tid))
                    if prior_msgs is None and thread_data is not None:
                        prior_msgs = thread_data["messages"]
                    next_turn_idx = len(thread_data["turns"]) + 1 if thread_data else 1
                    pre_snapshot = capture_workspace_snapshot(ws.resolved_path)

                    turn_start_idx = len(hub.events_history)
                    hub.publish(
                        "user_turn",
                        {
                            "workspace_id": ws.id,
                            "thread_id": tid,
                            "turn_index": next_turn_idx,
                            "text": goal_text,
                            "attachments": [
                                {
                                    "name": a.name,
                                    "media_type": a.media_type,
                                    "data_base64": a.data_base64 if a.media_type.startswith("image/") else "",
                                }
                                for a in attachments
                            ],
                        },
                    )

                    def _on_chat_event(evt: str, data: dict[str, Any]) -> None:
                        is_delta = evt in ("assistant_delta", "thinking_delta")
                        hub.publish(evt, data, store=not is_delta)

                    auto_saved = AutoMemoryStore(
                        ws.resolved_path, registry.base_dir / ".harness"
                    ).extract_from_user_message(goal_text)
                    if auto_saved:
                        hub.publish(
                            "memory_saved",
                            {"entries": [m.model_dump(mode="json") for m in auto_saved]},
                        )

                    updated_history, result = await run_interactive_chat_turn(
                        message=goal_text,
                        attachments=attachments,
                        conversation_history=prior_msgs,
                        workspace_root=ws.resolved_path,
                        provider=provider,
                        cfg=cfg,
                        logs_dir=logs_dir,
                        screenshots_dir=screenshots_dir,
                        hook_engine=hook_engine,
                        approval_gate=gate,
                        disabled_plugins=disabled_plugins,
                        global_memory_dir=registry.base_dir / ".harness",
                        on_event=_on_chat_event,
                    )
                    hub.chat_histories[(ws.id, tid)] = updated_history

                    reply_text = result.final_text or ""
                    usage_obj = TokenUsage(
                        input_tokens=result.total_input_tokens,
                        output_tokens=result.total_output_tokens,
                        thinking_tokens=result.total_thinking_tokens,
                        cached_input_tokens=result.total_cached_input_tokens,
                    )
                    total_tokens = (
                        result.total_input_tokens
                        + result.total_output_tokens
                        + result.total_thinking_tokens
                    )
                    cost = estimate_cost_usd(cfg.roles.generator.model, usage_obj)
                    entry = TelemetryEntry(
                        session_id=result.session_id,
                        role="chat",
                        feature_id="CHAT",
                        model=cfg.roles.generator.model,
                        input_tokens=result.total_input_tokens,
                        output_tokens=result.total_output_tokens,
                        thinking_tokens=result.total_thinking_tokens,
                        cached_input_tokens=result.total_cached_input_tokens,
                        compactions=result.compactions_performed,
                        avg_ttft_ms=result.avg_ttft_ms,
                        avg_tps=result.avg_tps,
                        duration_ms=result.duration_ms,
                        estimated_cost_usd=cost,
                        turns=result.turns_used,
                    )
                    TelemetryLedger(ws.resolved_path / ".harness").record(entry)
                    if cfg.telemetry.otlp_endpoint:
                        exporter = OTLPTraceExporter(
                            cfg.telemetry.otlp_endpoint,
                            headers=cfg.telemetry.otlp_headers,
                            service_name=cfg.telemetry.service_name,
                        )
                        asyncio.create_task(exporter.export_entry(entry))
                    hub.publish(
                        "assistant_reply",
                        {
                            "workspace_id": ws.id,
                            "thread_id": tid,
                            "turn_index": next_turn_idx,
                            "text": reply_text,
                            "tokens_used": total_tokens,
                            "cached_tokens": result.total_cached_input_tokens,
                            "turns": result.turns_used,
                        },
                    )
                    hub.publish(
                        "run_complete",
                        {
                            "mode": "chat",
                            "thread_id": tid,
                            "total_tokens_used": total_tokens,
                            "estimated_cost_usd": cost,
                            "turns": result.turns_used,
                            "summary": reply_text,
                        },
                    )
                    new_turn_events = [
                        e
                        for e in hub.events_history[turn_start_idx:]
                        if e.get("event") not in ("run_started", "run_complete")
                    ]
                    store.append_turn(
                        tid,
                        user_text=goal_text,
                        assistant_text=reply_text,
                        messages=updated_history,
                        ui_events=new_turn_events,
                        pre_snapshot=pre_snapshot,
                    )
                    return

                orch = HarnessOrchestrator(
                    ws.resolved_path,
                    cfg,
                    on_event=lambda evt, data: hub.publish(evt, data),
                    approval_gate=gate,
                    disabled_plugins=disabled_plugins,
                )

                if mode == "run":
                    report = await orch.run_full_pipeline(
                        goal_text,
                        initial_attachments=attachments or None,
                    )
                    hub.publish(
                        "run_complete",
                        {
                            "mode": mode,
                            "project_name": report.project_name,
                            "completed_all": report.completed_all,
                            "passing_features": report.passing_features,
                            "total_features": report.total_features,
                            "sprints_executed": report.sprints_executed,
                            "total_tokens_used": report.total_tokens_used,
                            "estimated_cost_usd": report.estimated_cost_usd,
                        },
                    )
                elif mode == "plan":
                    artifact, toks = await orch.run_planning_phase(
                        goal_text,
                        initial_attachments=attachments or None,
                    )
                    hub.publish(
                        "run_complete",
                        {
                            "mode": "plan",
                            "project_name": artifact.project_name,
                            "completed_all": False,
                            "passing_features": 0,
                            "total_features": len(artifact.features),
                            "sprints_executed": 0,
                            "total_tokens_used": toks,
                            "estimated_cost_usd": 0.0,
                        },
                    )
                elif mode == "bootstrap":
                    toks = await orch.run_initialization_phase()
                    hub.publish(
                        "run_complete",
                        {
                            "mode": "bootstrap",
                            "total_tokens_used": toks,
                        },
                    )
                elif mode == "step":
                    outcome = await orch.run_next_sprint()
                    hub.publish(
                        "run_complete",
                        {
                            "mode": "step",
                            "outcome": outcome.__dict__ if outcome else None,
                        },
                    )
                elif mode == "evaluate":
                    verdict = await orch.evaluate_feature_now(req.feature_id)
                    hub.publish(
                        "run_complete",
                        {
                            "mode": "evaluate",
                            "verdict": verdict.model_dump(mode="json"),
                        },
                    )
                else:
                    raise ValueError(f"Chế độ không hỗ trợ: {mode}")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                hub.publish("run_error", {"message": str(exc)})
            finally:
                gate.cancel_all()
                hub.approval_gate = None
                hub.running = False
                hub.active_mode = None

        hub._task = asyncio.create_task(_execute_job())
        return {"started": True, "status": hub.status_dict(), "workspace_id": ws.id}

    # ------------------------------------------------------------------
    # Diff Viewer, Embedded Terminal & Dynamic Plugins
    # ------------------------------------------------------------------
    @app.get("/api/workspaces/{workspace_id}/diff")
    async def get_workspace_diff(workspace_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        return _collect_workspace_diff(ws.resolved_path)

    @app.post("/api/workspaces/{workspace_id}/diff/hunk")
    async def handle_workspace_diff_hunk(
        workspace_id: str, req: HunkActionRequest
    ) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None or not ws.exists:
            raise HTTPException(status_code=404, detail="Workspace không tồn tại.")
        try:
            resolve_jailed_path(ws.resolved_path, req.path, for_write=False)
        except SandboxViolationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        ok, detail = apply_hunk_action(
            ws.resolved_path, req.path, req.hunk_index, req.action
        )
        if not ok:
            raise HTTPException(status_code=400, detail=detail)
        return {"ok": True, "detail": detail, "diff": _collect_workspace_diff(ws.resolved_path)}

    @app.post("/api/workspaces/{workspace_id}/terminal/exec")
    async def exec_workspace_terminal(workspace_id: str, req: TerminalExecRequest) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        cmd = req.command.strip()
        if not cmd:
            raise HTTPException(status_code=400, detail="Lệnh không được để trống.")
        ws.resolved_path.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        code, output = await execute_guarded_command(cmd, ws.resolved_path, registry.config.sandbox)
        duration_ms = int((time.perf_counter() - started) * 1000)
        return {
            "exit_code": code,
            "output": output,
            "cwd": str(ws.resolved_path),
            "duration_ms": duration_ms,
        }

    @app.get("/api/workspaces/{workspace_id}/plugins")
    async def list_workspace_plugins(workspace_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        mgr = PluginManager(ws.resolved_path, disabled_ids=set(registry.state.disabled_plugins))
        return {"plugins": mgr.list_plugins()}

    @app.post("/api/workspaces/{workspace_id}/plugins/{plugin_id}/toggle")
    async def toggle_workspace_plugin(
        workspace_id: str, plugin_id: str, req: PluginToggleRequest
    ) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        registry.set_plugin_enabled(plugin_id, req.enabled)
        mgr = PluginManager(ws.resolved_path, disabled_ids=set(registry.state.disabled_plugins))
        return {"ok": True, "plugins": mgr.list_plugins()}

    @app.post("/api/workspaces/{workspace_id}/plugins")
    async def create_workspace_plugin(workspace_id: str, req: PluginCreateRequest) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        mgr = PluginManager(ws.resolved_path, disabled_ids=set(registry.state.disabled_plugins))
        try:
            saved = mgr.create_plugin(
                PluginManifest(
                    id=req.id,
                    name=req.name,
                    description=req.description,
                    system_prompt_addon=req.system_prompt_addon,
                    tools=req.tools,
                    builtin=False,
                    enabled=True,
                )
            )
            return {"plugin": saved.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/workspaces/{workspace_id}/plugins/{plugin_id}")
    async def delete_workspace_plugin(workspace_id: str, plugin_id: str) -> dict[str, Any]:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy workspace.")
        mgr = PluginManager(ws.resolved_path, disabled_ids=set(registry.state.disabled_plugins))
        try:
            deleted = mgr.delete_plugin(plugin_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Không tìm thấy plugin tùy chỉnh để xóa.")
        return {"ok": True, "deleted": plugin_id}

    @app.websocket("/ws/workspaces/{workspace_id}/terminal")
    async def ws_workspace_terminal(websocket: WebSocket, workspace_id: str) -> None:
        ws = registry.get_workspace(workspace_id)
        if ws is None:
            await websocket.close(code=4404)
            return
        await websocket.accept()

        async def _send_out(chunk: str) -> None:
            await websocket.send_json({"type": "output", "data": chunk})

        session = PersistentShellSession(
            ws.resolved_path, registry.config.sandbox, on_output=_send_out
        )
        try:
            await session.start()
            await websocket.send_json(
                {"type": "ready", "cwd": str(ws.resolved_path), "mode": session.mode}
            )
            while True:
                msg = await websocket.receive_json()
                mtype = str(msg.get("type") or "input")
                if mtype == "reset":
                    await session.close()
                    session = PersistentShellSession(
                        ws.resolved_path, registry.config.sandbox, on_output=_send_out
                    )
                    await session.start()
                    await websocket.send_json(
                        {"type": "ready", "cwd": str(ws.resolved_path), "mode": session.mode}
                    )
                elif mtype == "resize":
                    await session.resize(int(msg.get("cols") or 100), int(msg.get("rows") or 28))
                elif mtype == "interrupt":
                    await session.send_interrupt()
                elif mtype == "input":
                    await session.send_command(str(msg.get("command") or ""))
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()

    @app.get("/api/runs/stream")
    async def stream_events() -> StreamingResponse:
        q = hub.subscribe()

        async def _gen():
            try:
                # Immediately push initial snapshot + recent history for seamless reconnect
                init_payload = json.dumps(
                    {"status": hub.status_dict(), "replay_count": len(hub.events_history)},
                    ensure_ascii=False,
                )
                yield f"event: hello\ndata: {init_payload}\n\n"
                while True:
                    try:
                        envelope = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"event: harness\ndata: {json.dumps(envelope, ensure_ascii=False)}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                hub.unsubscribe(q)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


def _list_workspace_files(root: Path, max_files: int = 200) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*"), key=lambda x: x.as_posix().lower()):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in IGNORED_TREE_DIRS for part in rel_parts):
            continue
        items.append({"path": p.relative_to(root).as_posix(), "size": p.stat().st_size})
        if len(items) >= max_files:
            break
    return items


def _list_rule_files(root: Path) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for root_file in ("HARNESS.md", "CLAUDE.md", "AGENTS.md"):
        fp = root / root_file
        if fp.is_file():
            rules.append(
                {
                    "filename": root_file,
                    "path": root_file,
                    "editable": False,
                    "content": fp.read_text(encoding="utf-8", errors="replace"),
                }
            )
    rules_dir = root / ".harness" / "rules"
    if rules_dir.is_dir():
        for rp in sorted(rules_dir.glob("*.md")):
            rules.append(
                {
                    "filename": rp.name,
                    "path": f".harness/rules/{rp.name}",
                    "editable": True,
                    "content": rp.read_text(encoding="utf-8", errors="replace"),
                }
            )
    return rules


def _discover_installed_skills(app_root: Path) -> list[dict[str, Any]]:
    """Scan local global & workspace SKILL.md directories to power the Plugins & Skills Hub."""
    search_roots = [
        ("global", Path.home() / ".gemini" / "config" / "skills"),
        ("agents", Path.home() / ".agents" / "skills"),
        ("workspace", app_root / ".agents" / "skills"),
    ]
    seen: set[str] = set()
    skills: list[dict[str, Any]] = []
    for source_label, sroot in search_roots:
        if not sroot.is_dir():
            continue
        for skill_dir in sorted(sroot.iterdir()):
            if not skill_dir.is_dir():
                continue
            md_path = skill_dir / "SKILL.md"
            if not md_path.is_file():
                continue
            name, desc = _parse_skill_frontmatter(md_path, fallback_name=skill_dir.name)
            if name in seen:
                continue
            seen.add(name)
            skills.append(
                {
                    "name": name,
                    "description": desc,
                    "source": source_label,
                    "category": _infer_skill_category(name, desc),
                    "path": str(md_path),
                }
            )
    return skills


def _parse_skill_frontmatter(md_path: Path, fallback_name: str) -> tuple[str, str]:
    try:
        head = md_path.read_text(encoding="utf-8", errors="replace")[:1800]
    except OSError:
        return fallback_name, ""
    name = fallback_name
    desc = ""
    if head.startswith("---"):
        parts = head.split("---", 2)
        if len(parts) >= 3:
            fm = parts[1]
            m_name = re.search(r"^name:\s*(.+)$", fm, re.MULTILINE)
            if m_name:
                name = m_name.group(1).strip().strip('"').strip("'")
            m_desc = re.search(r"^description:\s*(?:>-?|\|)?\s*(.+)", fm, re.MULTILINE)
            if m_desc:
                desc = m_desc.group(1).strip().strip('"').strip("'")
                if len(desc) < 20:
                    # Handle YAML multi-line folded description
                    lines = fm.splitlines()
                    for idx, ln in enumerate(lines):
                        if ln.startswith("description:"):
                            desc = " ".join(l.strip() for l in lines[idx + 1 : idx + 4]).strip()
                            break
    return name, desc[:240]


def _infer_skill_category(name: str, desc: str) -> str:
    text = f"{name} {desc}".lower()
    if any(k in text for k in ("android", "kotlin", "compose", "expo", "react-native", "flutter", "dart", "ios")):
        return "Mobile"
    if any(k in text for k in ("win", "windbg", "dotnet", "maui", "wpf", "csharp", "winforms", "msbuild")):
        return "Windows / .NET"
    if any(k in text for k in ("design", "ui", "ux", "tailwind", "shadcn", "css", "brand", "taste", "stitch", "impeccable")):
        return "UI & Design"
    if any(k in text for k in ("react", "next", "vue", "nuxt", "vite", "cloudflare", "supabase", "playwright", "web")):
        return "Web"
    return "Engineering"


def _collect_workspace_diff(root: Path) -> dict[str, Any]:
    """Return structured git status and unified diff patches for the workspace."""
    git_mgr = GitCheckpointManager(root)
    if not (root / ".git").exists():
        return {"has_git": False, "branch": None, "files": [], "summary": {"files": 0, "added": 0, "removed": 0}}

    br_res = git_mgr._git("rev-parse", "--abbrev-ref", "HEAD")
    branch = br_res.stdout.strip() if br_res.returncode == 0 and br_res.stdout.strip() else "HEAD"

    st_res = git_mgr._git("status", "--porcelain")
    if st_res.returncode != 0:
        return {"has_git": False, "branch": branch, "files": [], "summary": {"files": 0, "added": 0, "removed": 0}}
    status_out = st_res.stdout

    entries: list[dict[str, Any]] = []
    total_added = 0
    total_removed = 0

    for line in status_out.splitlines():
        if len(line) < 4:
            continue
        code = line[:2].strip() or "M"
        rel_path = line[3:].strip().strip('"')
        if " -> " in rel_path:
            rel_path = rel_path.split(" -> ", 1)[1].strip('"')

        patch = ""
        if code == "??":
            fp = root / rel_path
            if fp.is_file():
                try:
                    raw = fp.read_text(encoding="utf-8", errors="replace")
                    lines = raw.splitlines()[:200]
                    patch_lines = [f"--- /dev/null", f"+++ b/{rel_path}", f"@@ -0,0 +1,{len(lines)} @@"]
                    patch_lines.extend(f"+{ln}" for ln in lines)
                    patch = "\n".join(patch_lines)
                except OSError:
                    patch = "(Binary or unreadable untracked file)"
        else:
            d_res = git_mgr._git("diff", "HEAD", "--", rel_path)
            if d_res.returncode != 0 or not d_res.stdout.strip():
                d_res = git_mgr._git("diff", "--", rel_path)
            patch = d_res.stdout

        added = 0
        removed = 0
        for pline in patch.splitlines():
            if pline.startswith("+") and not pline.startswith("+++"):
                added += 1
            elif pline.startswith("-") and not pline.startswith("---"):
                removed += 1
        total_added += added
        total_removed += removed
        entries.append(
            {
                "path": rel_path,
                "status": code,
                "added": added,
                "removed": removed,
                "patch": patch[:24000],
                "hunks": parse_unified_diff_hunks(patch),
            }
        )

    return {
        "has_git": True,
        "branch": branch,
        "files": entries,
        "summary": {"files": len(entries), "added": total_added, "removed": total_removed},
    }


def _chat_store_path(root: Path) -> Path:
    return root / ".harness" / "chat_history.json"


def _load_chat_store(root: Path) -> tuple[list[ChatMessage], list[dict[str, Any]]]:
    fp = _chat_store_path(root)
    if not fp.is_file():
        return [], []
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
        msgs = [ChatMessage.model_validate(m) for m in (raw.get("messages") or [])]
        events = list(raw.get("events") or [])
        return msgs, events
    except Exception:  # noqa: BLE001
        return [], []


def _save_chat_store(root: Path, messages: list[ChatMessage], ui_events: list[dict[str, Any]]) -> None:
    fp = _chat_store_path(root)
    fp.parent.mkdir(parents=True, exist_ok=True)
    trimmed_events = ui_events[-200:]
    # Strip very large base64 payloads from persisted UI cards while keeping metadata
    safe_events: list[dict[str, Any]] = []
    for env in trimmed_events:
        copied = json.loads(json.dumps(env, ensure_ascii=False))
        atts = copied.get("data", {}).get("attachments")
        if isinstance(atts, list):
            for att in atts:
                if isinstance(att, dict) and len(str(att.get("data_base64") or "")) > 400_000:
                    att["data_base64"] = ""
        safe_events.append(copied)
    payload = {
        "updated_at": datetime.now(UTC).isoformat(),
        "messages": [m.model_dump(mode="json") for m in messages[-80:]],
        "events": safe_events,
    }
    fp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _clear_chat_store(root: Path) -> None:
    fp = _chat_store_path(root)
    if fp.is_file():
        try:
            fp.unlink()
        except OSError:
            pass


def _read_license_file(filename: str) -> str:
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "harness" / "licenses" / filename)
    candidates.append(Path(__file__).resolve().parents[3] / filename)
    for path in candidates:
        if path.is_file():
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return ""


def _is_newer_version(latest: str, current: str) -> bool:
    def _parse(v: str) -> tuple[int, ...]:
        parts = re.findall(r"\d+", v.lstrip("vV"))
        return tuple(int(p) for p in parts[:4]) if parts else (0,)

    return _parse(latest) > _parse(current)


def _slash_commands_catalog() -> list[dict[str, str]]:
    return [
        {"cmd": "/chat", "label": "Chat tương tác nhiều lượt (đính kèm ảnh/tệp, phê duyệt tool)", "mode": "chat"},
        {"cmd": "/rewind", "label": "Hoàn tác lượt chat gần nhất (khôi phục cả code & hội thoại)", "mode": "rewind"},
        {"cmd": "/run", "label": "Chạy tự động toàn bộ Pipeline", "mode": "run"},
        {"cmd": "/plan", "label": "Chỉ lập kế hoạch (Planner -> spec.md & feature_list.json)", "mode": "plan"},
        {"cmd": "/bootstrap", "label": "Khởi tạo khung dự án (Initializer)", "mode": "bootstrap"},
        {"cmd": "/step", "label": "Chạy 1 ca Shift-Change (Contract + Gen + QA)", "mode": "step"},
        {"cmd": "/evaluate", "label": "Gọi riêng Adversarial Evaluator kiểm tra git diff", "mode": "evaluate"},
    ]
