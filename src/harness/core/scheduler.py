"""
Persistent Background Task Scheduler (`BackgroundScheduler`).

Supports recurring interval-based automation tasks stored in `.harness/schedules.json`,
checked periodically by the Caltra server loop (or CLI `harness schedule`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ScheduledJob(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str
    workspace_id: str
    prompt: str
    mode: Literal["chat", "run", "evaluate"] = "chat"
    interval_minutes: int = Field(default=60, ge=1)
    enabled: bool = True
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    last_run_at: str | None = None
    next_run_at: str | None = None
    last_status: str = "idle"


class BackgroundScheduler:
    """JSON-backed recurring task manager + non-blocking asyncio ticker."""

    def __init__(self, storage_path: Path) -> None:
        self.storage_path = storage_path.resolve()
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    def _load(self) -> list[ScheduledJob]:
        if not self.storage_path.is_file():
            return []
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [ScheduledJob.model_validate(item) for item in raw]
        except Exception:  # noqa: BLE001
            pass
        return []

    def _save(self, jobs: list[ScheduledJob]) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(
            json.dumps([j.model_dump(mode="json") for j in jobs], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def list_jobs(self) -> list[ScheduledJob]:
        return self._load()

    def add_job(
        self,
        *,
        name: str,
        workspace_id: str,
        prompt: str,
        mode: Literal["chat", "run", "evaluate"] = "chat",
        interval_minutes: int = 60,
    ) -> ScheduledJob:
        jobs = self._load()
        now = datetime.now(UTC)
        job = ScheduledJob(
            name=name.strip() or "Scheduled Task",
            workspace_id=workspace_id,
            prompt=prompt.strip(),
            mode=mode,
            interval_minutes=max(1, int(interval_minutes)),
            enabled=True,
            next_run_at=(now + timedelta(minutes=max(1, int(interval_minutes)))).isoformat(),
        )
        jobs.append(job)
        self._save(jobs)
        return job

    def toggle_job(self, job_id: str, enabled: bool | None = None) -> ScheduledJob | None:
        jobs = self._load()
        for j in jobs:
            if j.id == job_id:
                j.enabled = (not j.enabled) if enabled is None else bool(enabled)
                if j.enabled and not j.next_run_at:
                    j.next_run_at = (
                        datetime.now(UTC) + timedelta(minutes=j.interval_minutes)
                    ).isoformat()
                self._save(jobs)
                return j
        return None

    def delete_job(self, job_id: str) -> bool:
        jobs = self._load()
        kept = [j for j in jobs if j.id != job_id]
        if len(kept) == len(jobs):
            return False
        self._save(kept)
        return True

    def due_jobs(self, now: datetime | None = None) -> list[ScheduledJob]:
        ref = now or datetime.now(UTC)
        due: list[ScheduledJob] = []
        for j in self._load():
            if not j.enabled:
                continue
            if not j.next_run_at:
                due.append(j)
                continue
            try:
                nxt = datetime.fromisoformat(j.next_run_at)
                if nxt.tzinfo is None:
                    nxt = nxt.replace(tzinfo=UTC)
                if nxt <= ref:
                    due.append(j)
            except ValueError:
                due.append(j)
        return due

    def mark_executed(self, job_id: str, status: str = "completed") -> None:
        now = datetime.now(UTC)
        jobs = self._load()
        for j in jobs:
            if j.id == job_id:
                j.last_run_at = now.isoformat()
                j.next_run_at = (now + timedelta(minutes=j.interval_minutes)).isoformat()
                j.last_status = status
                self._save(jobs)
                return

    def start(
        self,
        on_trigger: Callable[[ScheduledJob], Awaitable[str]],
        *,
        poll_interval_sec: float = 15.0,
    ) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()

        async def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    for job in self.due_jobs():
                        try:
                            status = await on_trigger(job)
                            self.mark_executed(job.id, status)
                        except Exception as exc:  # noqa: BLE001
                            self.mark_executed(job.id, f"error:{str(exc)[:60]}")
                except Exception:  # noqa: BLE001
                    pass
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=poll_interval_sec)

        self._task = asyncio.create_task(_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
