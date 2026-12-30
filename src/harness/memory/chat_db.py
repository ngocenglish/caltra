"""
SQLite Multi-Thread Chat Store with Full-Text Search & Per-Turn Workspace Checkpoints (`/rewind`).
Stores threads, turns, and pre-turn file snapshots in `<workspace>/.harness/chat.db`.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.schemas import ChatMessage

IGNORED_SNAPSHOT_DIRS = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".harness", "dist", "build"}
)
MAX_SNAPSHOT_FILES = 200
MAX_SNAPSHOT_FILE_BYTES = 256_000


def capture_workspace_snapshot(workspace_root: Path) -> dict[str, Any]:
    """Capture text contents and tracked paths of workspace files before a chat turn."""
    root = workspace_root.resolve()
    files: dict[str, str] = {}
    all_paths: list[str] = []
    if not root.is_dir():
        return {"files": files, "all_paths": all_paths}

    for p in sorted(root.rglob("*"), key=lambda x: x.as_posix().lower()):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in IGNORED_SNAPSHOT_DIRS for part in rel_parts):
            continue
        rel = p.relative_to(root).as_posix()
        all_paths.append(rel)
        if len(files) >= MAX_SNAPSHOT_FILES:
            continue
        try:
            if p.stat().st_size > MAX_SNAPSHOT_FILE_BYTES:
                continue
            raw = p.read_bytes()
            if b"\x00" in raw:
                continue
            files[rel] = raw.decode("utf-8", errors="replace")
        except OSError:
            continue
    return {"files": files, "all_paths": all_paths}


def restore_workspace_snapshot(workspace_root: Path, snapshot: dict[str, Any]) -> list[str]:
    """Restore workspace files to a prior snapshot and remove newly created files."""
    root = workspace_root.resolve()
    saved_files: dict[str, str] = dict(snapshot.get("files") or {})
    known_paths: set[str] = set(snapshot.get("all_paths") or []) | set(saved_files.keys())
    changed: list[str] = []

    if root.is_dir():
        # Remove untracked files created after snapshot (within text/ignored rules)
        for p in sorted(root.rglob("*"), key=lambda x: x.as_posix().lower()):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(root).parts
            if any(part in IGNORED_SNAPSHOT_DIRS for part in rel_parts):
                continue
            rel = p.relative_to(root).as_posix()
            if rel not in known_paths:
                try:
                    p.unlink()
                    changed.append(f"- {rel}")
                except OSError:
                    pass

    for rel, content in saved_files.items():
        target = (root / rel).resolve()
        if not str(target).startswith(str(root)):
            continue
        existing = None
        if target.is_file():
            try:
                existing = target.read_bytes().decode("utf-8", errors="replace")
            except OSError:
                existing = None
        if existing != content:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode("utf-8"))
            changed.append(rel)

    return changed


class ChatThreadStore:
    """Persistent multi-thread chat store backed by SQLite + FTS5 (with LIKE fallback)."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.db_path = self.workspace_root / ".harness" / "chat.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._has_fts5 = False
        self._init_schema()
        self.migrate_legacy_json_if_needed()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS threads (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    message_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
                    turn_index INTEGER NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    checkpoint_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(thread_id, turn_index)
                );
                """
            )
            try:
                conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5("
                    "thread_id UNINDEXED, user_text, assistant_text)"
                )
                self._has_fts5 = True
            except sqlite3.OperationalError:
                self._has_fts5 = False

    def migrate_legacy_json_if_needed(self) -> None:
        """One-time migration from v0.4.x `.harness/chat_history.json` into SQLite."""
        legacy = self.workspace_root / ".harness" / "chat_history.json"
        if not legacy.is_file():
            return
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM threads").fetchone()[0]
        if count > 0:
            return
        try:
            raw = json.loads(legacy.read_text(encoding="utf-8"))
            msgs = [ChatMessage.model_validate(m) for m in (raw.get("messages") or [])]
            events = list(raw.get("events") or [])
            if not msgs and not events:
                return
            first_user = next((m.content for m in msgs if m.role == "user" and m.content), "Phiên chat cũ")
            tid = self.create_thread(title=first_user[:60])["id"]
            self.append_turn(
                tid,
                user_text=first_user,
                assistant_text=next(
                    (m.content for m in reversed(msgs) if m.role == "assistant" and m.content), ""
                ),
                messages=msgs,
                ui_events=events,
                pre_snapshot={"files": {}, "all_paths": []},
            )
        except Exception:  # noqa: BLE001
            pass

    def create_thread(self, title: str = "Cuộc trò chuyện mới") -> dict[str, Any]:
        tid = f"thr_{uuid.uuid4().hex[:10]}"
        now = datetime.now(UTC).isoformat()
        clean_title = (title or "Cuộc trò chuyện mới").strip()[:80]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, created_at, updated_at, message_count) VALUES (?, ?, ?, ?, 0)",
                (tid, clean_title, now, now),
            )
        return {
            "id": tid,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "turn_count": 0,
        }

    def list_threads(self, query: str = "") -> list[dict[str, Any]]:
        q = query.strip()
        with self._connect() as conn:
            if not q:
                rows = conn.execute(
                    """
                    SELECT t.*, COALESCE(MAX(u.turn_index), 0) AS turn_count
                    FROM threads t
                    LEFT JOIN turns u ON u.thread_id = t.id
                    GROUP BY t.id
                    ORDER BY t.updated_at DESC
                    """
                ).fetchall()
            else:
                matched_ids: set[str] = set()
                if self._has_fts5:
                    fts_q = " ".join(
                        f'"{tok.replace(chr(34), "")}"*'
                        for tok in q.split()
                        if tok.strip()
                    )
                    if fts_q:
                        try:
                            for r in conn.execute(
                                "SELECT DISTINCT thread_id FROM turns_fts WHERE turns_fts MATCH ?",
                                (fts_q,),
                            ).fetchall():
                                matched_ids.add(str(r["thread_id"]))
                        except sqlite3.OperationalError:
                            pass
                like_pat = f"%{q}%"
                for r in conn.execute(
                    "SELECT id AS tid FROM threads WHERE title LIKE ? "
                    "UNION SELECT DISTINCT thread_id AS tid FROM turns WHERE user_text LIKE ? OR assistant_text LIKE ?",
                    (like_pat, like_pat, like_pat),
                ).fetchall():
                    matched_ids.add(str(r["tid"]))

                if not matched_ids:
                    return []
                placeholders = ",".join("?" for _ in matched_ids)
                rows = conn.execute(
                    f"""
                    SELECT t.*, COALESCE(MAX(u.turn_index), 0) AS turn_count
                    FROM threads t
                    LEFT JOIN turns u ON u.thread_id = t.id
                    WHERE t.id IN ({placeholders})
                    GROUP BY t.id
                    ORDER BY t.updated_at DESC
                    """,
                    tuple(matched_ids),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
            if row is None:
                return None
            turn_rows = conn.execute(
                "SELECT * FROM turns WHERE thread_id = ? ORDER BY turn_index ASC",
                (thread_id,),
            ).fetchall()

        all_events: list[dict[str, Any]] = []
        last_messages: list[ChatMessage] = []
        turns_summary: list[dict[str, Any]] = []
        for tr in turn_rows:
            evts = json.loads(tr["events_json"])
            all_events.extend(evts)
            last_messages = [ChatMessage.model_validate(m) for m in json.loads(tr["messages_json"])]
            turns_summary.append(
                {
                    "turn_index": tr["turn_index"],
                    "user_text": tr["user_text"],
                    "created_at": tr["created_at"],
                }
            )
        return {
            "thread": dict(row),
            "messages": last_messages,
            "events": all_events,
            "turns": turns_summary,
        }

    def append_turn(
        self,
        thread_id: str,
        *,
        user_text: str,
        assistant_text: str,
        messages: list[ChatMessage],
        ui_events: list[dict[str, Any]],
        pre_snapshot: dict[str, Any],
    ) -> int:
        now = datetime.now(UTC).isoformat()
        safe_events = _sanitize_events(ui_events)
        msgs_json = json.dumps([m.model_dump(mode="json") for m in messages[-120:]], ensure_ascii=False)
        events_json = json.dumps(safe_events[-120:], ensure_ascii=False)
        snap_json = json.dumps(pre_snapshot, ensure_ascii=False)

        with self._connect() as conn:
            cur_max = conn.execute(
                "SELECT COALESCE(MAX(turn_index), 0) FROM turns WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()[0]
            next_idx = int(cur_max) + 1
            for ev in safe_events:
                if ev.get("event") == "user_turn" and isinstance(ev.get("data"), dict):
                    ev["data"]["turn_index"] = next_idx
                    ev["data"]["thread_id"] = thread_id
            events_json = json.dumps(safe_events[-120:], ensure_ascii=False)

            conn.execute(
                """
                INSERT INTO turns (
                    thread_id, turn_index, user_text, assistant_text,
                    messages_json, events_json, checkpoint_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (thread_id, next_idx, user_text, assistant_text, msgs_json, events_json, snap_json, now),
            )
            if self._has_fts5:
                conn.execute(
                    "INSERT INTO turns_fts (thread_id, user_text, assistant_text) VALUES (?, ?, ?)",
                    (thread_id, user_text, assistant_text),
                )
            t_row = conn.execute("SELECT title FROM threads WHERE id = ?", (thread_id,)).fetchone()
            new_title = t_row["title"] if t_row else "Cuộc trò chuyện mới"
            if next_idx == 1 and user_text.strip() and new_title == "Cuộc trò chuyện mới":
                new_title = user_text.strip().splitlines()[0][:64]
            conn.execute(
                "UPDATE threads SET title = ?, updated_at = ?, message_count = ? WHERE id = ?",
                (new_title, now, len(messages), thread_id),
            )
        return next_idx

    def rewind_thread(self, thread_id: str, turn_index: int | None = None) -> dict[str, Any]:
        """Restore workspace to pre-turn snapshot and truncate the turn & subsequent turns."""
        with self._connect() as conn:
            turn_rows = conn.execute(
                "SELECT * FROM turns WHERE thread_id = ? ORDER BY turn_index ASC",
                (thread_id,),
            ).fetchall()
            if not turn_rows:
                raise KeyError("Không có lượt nào để hoàn tác.")

            target_idx = turn_index if turn_index is not None else int(turn_rows[-1]["turn_index"])
            target_row = next((r for r in turn_rows if int(r["turn_index"]) == target_idx), None)
            if target_row is None:
                raise KeyError(f"Không tìm thấy lượt #{target_idx}.")

            snapshot = json.loads(target_row["checkpoint_json"])
            restored_files = restore_workspace_snapshot(self.workspace_root, snapshot)

            conn.execute(
                "DELETE FROM turns WHERE thread_id = ? AND turn_index >= ?",
                (thread_id, target_idx),
            )
            kept_rows = [r for r in turn_rows if int(r["turn_index"]) < target_idx]
            if self._has_fts5:
                conn.execute("DELETE FROM turns_fts WHERE thread_id = ?", (thread_id,))
                for kr in kept_rows:
                    conn.execute(
                        "INSERT INTO turns_fts (thread_id, user_text, assistant_text) VALUES (?, ?, ?)",
                        (thread_id, kr["user_text"], kr["assistant_text"]),
                    )
            now = datetime.now(UTC).isoformat()
            last_msgs = (
                json.loads(kept_rows[-1]["messages_json"]) if kept_rows else []
            )
            conn.execute(
                "UPDATE threads SET updated_at = ?, message_count = ? WHERE id = ?",
                (now, len(last_msgs), thread_id),
            )

        data = self.get_thread(thread_id) or {"messages": [], "events": [], "turns": []}
        return {
            "rewound_to_turn": target_idx,
            "restored_files": restored_files,
            "messages": data["messages"],
            "events": data["events"],
            "turns": data["turns"],
        }

    def delete_thread(self, thread_id: str) -> bool:
        with self._connect() as conn:
            if self._has_fts5:
                conn.execute("DELETE FROM turns_fts WHERE thread_id = ?", (thread_id,))
            cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0


def _sanitize_events(ui_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe_events: list[dict[str, Any]] = []
    for env in ui_events:
        copied = json.loads(json.dumps(env, ensure_ascii=False))
        atts = copied.get("data", {}).get("attachments")
        if isinstance(atts, list):
            for att in atts:
                if isinstance(att, dict) and len(str(att.get("data_base64") or "")) > 400_000:
                    att["data_base64"] = ""
        safe_events.append(copied)
    return safe_events
