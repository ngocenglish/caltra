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
import json
import os
import re
import shutil
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from harness.config import HarnessConfig
from harness.memory.git_ops import GitCheckpointManager
from harness.memory.project_rules import load_project_rules
from harness.memory.store import OutOfContextMemory
from harness.orchestrator import HarnessOrchestrator
from harness.session.events import DurableSessionLog, TelemetryLedger
from harness.tools.base import SandboxViolationError, resolve_jailed_path
from harness.web.registry import StudioRegistry

STATIC_DIR = Path(__file__).parent / "static"
IGNORED_TREE_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "worktrees"}


class RunStartRequest(BaseModel):
    workspace_id: str | None = None
    mode: str = "run"  # demo | run | plan | bootstrap | step | evaluate
    goal: str = ""
    feature_id: str | None = None
    parallel: int | None = None
    judges: int | None = None
    clean_demo: bool = True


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


class LiveRunHub:
    """Manages active asynchronous Harness run and broadcasts live SSE events to connected clients."""

    def __init__(self) -> None:
        self.running: bool = False
        self.active_mode: str | None = None
        self.active_workspace_id: str | None = None
        self.events_history: list[dict[str, Any]] = []
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._task: asyncio.Task[None] | None = None
        self._seq: int = 0

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        self._seq += 1
        envelope = {
            "seq": self._seq,
            "ts": datetime.now(UTC).isoformat(),
            "event": event_type,
            "data": data,
        }
        self.events_history.append(envelope)
        if len(self.events_history) > 1200:
            self.events_history = self.events_history[-800:]
        for q in list(self._subscribers):
            try:
                q.put_nowait(envelope)
            except asyncio.QueueFull:
                pass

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

    app = FastAPI(title="Caltra", version="0.3.1")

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
            "app_root": str(app_root),
            "active_workspace_id": active.id if active else None,
            "workspaces": registry.list_workspaces(),
            "run_status": hub.status_dict(),
            "settings": registry.public_settings(),
            "slash_commands": _slash_commands_catalog(),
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

    @app.post("/api/runs/clear")
    async def clear_run_events() -> dict[str, Any]:
        if hub.running:
            raise HTTPException(status_code=409, detail="Không thể xoá log khi đang chạy.")
        hub.clear_history()
        return {"ok": True}

    @app.post("/api/runs/stop")
    async def stop_run() -> dict[str, Any]:
        stopped = await hub.stop()
        return {"stopped": stopped, "status": hub.status_dict()}

    @app.post("/api/runs/start")
    async def start_run(req: RunStartRequest) -> dict[str, Any]:
        if hub.running:
            raise HTTPException(status_code=409, detail="Một tác vụ Harness khác đang chạy.")

        ws = registry.get_workspace(req.workspace_id) or registry.active_workspace()
        if req.mode == "demo" and (ws is None or ws.name == "demo_workspace" or not req.workspace_id):
            demo_path = app_root / "demo_workspace"
            ws = registry.add_workspace(str(demo_path), "demo_workspace", create_if_missing=True)
        if ws is None:
            raise HTTPException(status_code=400, detail="Hãy chọn hoặc thêm một Workspace trước.")

        mode = req.mode.lower().strip()
        goal = req.goal.strip()
        if mode in ("run", "plan") and not goal:
            raise HTTPException(status_code=400, detail="Hãy nhập mô tả mục tiêu cần xây dựng.")

        hub.clear_history()
        hub.running = True
        hub.active_mode = mode
        hub.active_workspace_id = ws.id

        async def _execute_job() -> None:
            try:
                cfg = registry.config.model_copy(deep=True)
                if mode == "demo":
                    if req.clean_demo and ws.resolved_path.exists():
                        _rmtree_safe(ws.resolved_path)
                    ws.resolved_path.mkdir(parents=True, exist_ok=True)
                    cfg = cfg.with_single_provider("mock", "mock-harness-demo")
                    cfg.harness.negotiate_sprint_contracts = True
                    goal_text = (
                        goal
                        or "Build a Safe Arithmetic & Transaction Ledger Python library with pytest verification."
                    )
                else:
                    goal_text = goal

                if req.parallel is not None:
                    cfg.harness.parallel_worktree_workers = max(1, req.parallel)
                if req.judges is not None:
                    cfg.harness.evaluator_voting_judges = max(1, req.judges)

                hub.publish(
                    "run_started",
                    {
                        "mode": mode,
                        "workspace_id": ws.id,
                        "workspace_name": ws.name,
                        "workspace_path": str(ws.resolved_path),
                        "goal": goal_text,
                    },
                )

                orch = HarnessOrchestrator(
                    ws.resolved_path,
                    cfg,
                    on_event=lambda evt, data: hub.publish(evt, data),
                )

                if mode in ("demo", "run"):
                    report = await orch.run_full_pipeline(goal_text)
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
                    artifact, toks = await orch.run_planning_phase(goal_text)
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
                hub.running = False
                hub.active_mode = None

        hub._task = asyncio.create_task(_execute_job())
        return {"started": True, "status": hub.status_dict(), "workspace_id": ws.id}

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


def _rmtree_safe(path: Path) -> None:
    def _on_err(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_on_err)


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


def _slash_commands_catalog() -> list[dict[str, str]]:
    return [
        {"cmd": "/demo", "label": "Chạy Demo 4-Role (không cần API key)", "mode": "demo"},
        {"cmd": "/run", "label": "Chạy tự động toàn bộ Pipeline", "mode": "run"},
        {"cmd": "/plan", "label": "Chỉ lập kế hoạch (Planner -> spec.md & feature_list.json)", "mode": "plan"},
        {"cmd": "/bootstrap", "label": "Khởi tạo khung dự án (Initializer)", "mode": "bootstrap"},
        {"cmd": "/step", "label": "Chạy 1 ca Shift-Change (Contract + Gen + QA)", "mode": "step"},
        {"cmd": "/evaluate", "label": "Gọi riêng Adversarial Evaluator kiểm tra git diff", "mode": "evaluate"},
    ]
