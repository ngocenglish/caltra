"""
Cross-Thread Persistent Auto-Memory (`AutoMemoryStore` + `.harness/MEMORY.md`).

Captures user preferences, architectural decisions, and recurring build/test conventions
across separate threads (workspace-scoped and optional global-scoped) and injects them
into system prompts for Chat, Planner, Generator, and Evaluator agents.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

MemoryScope = Literal["workspace", "global"]

MEMORY_CUE_PATTERNS = (
    re.compile(
        r"(?:^|[.!?\n]\s*)(?:hãy\s+nhớ|nhớ\s+rằng|từ\s+giờ\s+(?:trở\s+đi\s+)?luôn|luôn\s+dùng|luôn\s+sử\s+dụng)[:,\s]+([^\n.!?]{6,220})",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[.!?\n]\s*)(?:remember\s+that|from\s+now\s+on|always\s+use|always\s+prefer|please\s+remember)[:,\s]+([^\n.!?]{6,220})",
        re.IGNORECASE,
    ),
)


class MemoryEntry(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    content: str
    category: str = "convention"
    scope: MemoryScope = "workspace"
    source: str = "manual"  # manual | auto | agent
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class AutoMemoryStore:
    """Manages persistent workspace + global memories and renders `.harness/MEMORY.md`."""

    def __init__(self, workspace_root: Path, global_dir: Path | None = None) -> None:
        self.workspace_root = workspace_root.resolve()
        self.harness_dir = self.workspace_root / ".harness"
        self.workspace_json = self.harness_dir / "memories.json"
        self.memory_md_path = self.harness_dir / "MEMORY.md"
        self.global_json = (global_dir.resolve() / "global_memories.json") if global_dir else None

    def _load_file(self, path: Path | None) -> list[MemoryEntry]:
        if path is None or not path.is_file():
            return []
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [MemoryEntry.model_validate(item) for item in raw]
        except Exception:  # noqa: BLE001
            pass
        return []

    def _save_file(self, path: Path, entries: list[MemoryEntry]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([e.model_dump(mode="json") for e in entries], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _sync_markdown(self, entries: list[MemoryEntry]) -> None:
        self.harness_dir.mkdir(parents=True, exist_ok=True)
        if not entries:
            if self.memory_md_path.is_file():
                self.memory_md_path.write_text("# Workspace Memory\n\n(No saved memories yet)\n", encoding="utf-8")
            return
        lines = ["# Workspace Auto-Memory", ""]
        for e in entries:
            lines.append(f"- [{e.category}] ({e.id}) {e.content}")
        self.memory_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def list_memories(self, scope: str = "all") -> list[MemoryEntry]:
        entries: list[MemoryEntry] = []
        if scope in ("all", "workspace"):
            entries.extend(self._load_file(self.workspace_json))
        if scope in ("all", "global") and self.global_json is not None:
            entries.extend(self._load_file(self.global_json))
        return entries

    def add_memory(
        self,
        content: str,
        *,
        category: str = "convention",
        scope: MemoryScope = "workspace",
        source: str = "manual",
    ) -> MemoryEntry:
        cleaned = " ".join(content.strip().split())
        if not cleaned:
            raise ValueError("Memory content cannot be empty.")

        target_scope: MemoryScope = "global" if (scope == "global" and self.global_json is not None) else "workspace"
        target_path = self.global_json if (target_scope == "global" and self.global_json is not None) else self.workspace_json
        assert target_path is not None

        existing = self._load_file(target_path)
        norm = cleaned.lower()
        for item in existing:
            if item.content.strip().lower() == norm:
                return item

        entry = MemoryEntry(
            content=cleaned,
            category=category.strip() or "convention",
            scope=target_scope,
            source=source,
        )
        existing.append(entry)
        self._save_file(target_path, existing)
        if target_scope == "workspace":
            self._sync_markdown(existing)
        return entry

    def delete_memory(self, memory_id: str) -> bool:
        ws_entries = self._load_file(self.workspace_json)
        ws_kept = [e for e in ws_entries if e.id != memory_id]
        if len(ws_kept) != len(ws_entries):
            self._save_file(self.workspace_json, ws_kept)
            self._sync_markdown(ws_kept)
            return True

        if self.global_json is not None:
            gl_entries = self._load_file(self.global_json)
            gl_kept = [e for e in gl_entries if e.id != memory_id]
            if len(gl_kept) != len(gl_entries):
                self._save_file(self.global_json, gl_kept)
                return True
        return False

    def extract_from_user_message(self, message: str) -> list[MemoryEntry]:
        """Extract explicit long-term preferences stated by the user in chat."""
        text = (message or "").strip()
        if not text:
            return []
        saved: list[MemoryEntry] = []
        seen: set[str] = set()
        for pat in MEMORY_CUE_PATTERNS:
            for m in pat.finditer(text):
                fact = m.group(1).strip(" .,:;\"'")
                if len(fact) < 6 or fact.lower() in seen:
                    continue
                seen.add(fact.lower())
                saved.append(self.add_memory(fact, category="preference", scope="workspace", source="auto"))
        return saved

    def render_for_prompt(self, max_chars: int = 4000) -> str:
        ws_items = self._load_file(self.workspace_json)
        gl_items = self._load_file(self.global_json)
        if not ws_items and not gl_items:
            return ""
        lines: list[str] = []
        if gl_items:
            lines.append("### Global User Preferences")
            for item in gl_items[-20:]:
                lines.append(f"- [{item.category}] {item.content}")
        if ws_items:
            lines.append("### Workspace Learned Conventions")
            for item in ws_items[-30:]:
                lines.append(f"- [{item.category}] {item.content}")
        merged = "\n".join(lines)
        if len(merged) > max_chars:
            merged = merged[:max_chars] + "\n... [memories truncated]"
        return f"\n\n## AUTO-MEMORY (CROSS-THREAD PERSISTENT CONTEXT)\n{merged}\n"
