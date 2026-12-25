"""Sandboxed filesystem tools (read_file, write_file, edit_file, list_dir, search_files)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from harness.tools.base import ToolRegistry, resolve_jailed_path

IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}


def register_filesystem_tools(
    registry: ToolRegistry,
    workspace_root: Path,
    *,
    read_only: bool = False,
) -> None:
    """Register jailed workspace file tools. Evaluators & Planners can run with read_only=True."""

    async def _read_file(args: dict[str, Any]) -> str:
        target = resolve_jailed_path(workspace_root, str(args["path"]), for_write=False)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {args['path']}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory, use list_dir instead: {args['path']}")

        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line") or 1))
        end = min(len(lines), int(args.get("end_line") or len(lines)))
        numbered = [f"{idx:4d} | {lines[idx - 1]}" for idx in range(start, end + 1)]
        return "\n".join(numbered) if numbered else "(empty file)"

    async def _list_dir(args: dict[str, Any]) -> str:
        rel = str(args.get("path") or ".")
        target = resolve_jailed_path(workspace_root, rel, for_write=False)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {rel}")

        entries: list[str] = []
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if item.name in IGNORED_DIRS:
                continue
            rel_item = item.relative_to(workspace_root.resolve()).as_posix()
            suffix = "/" if item.is_dir() else f" ({item.stat().st_size} B)"
            entries.append(f"{rel_item}{suffix}")
        return "\n".join(entries) if entries else "(empty directory)"

    async def _search_files(args: dict[str, Any]) -> str:
        pattern = re.compile(str(args["pattern"]))
        root = workspace_root.resolve()
        matches: list[str] = []
        for file_path in root.rglob("*"):
            if not file_path.is_file():
                continue
            if any(part in IGNORED_DIRS for part in file_path.relative_to(root).parts):
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel_str = file_path.relative_to(root).as_posix()
            for lineno, line in enumerate(text.splitlines(), start=1):
                if pattern.search(line):
                    matches.append(f"{rel_str}:{lineno}: {line.strip()}")
                    if len(matches) >= 150:
                        matches.append("... (truncated at 150 matches)")
                        return "\n".join(matches)
        return "\n".join(matches) if matches else "No matches found."

    registry.register(
        name="read_file",
        description="Read UTF-8 text file contents with line numbers inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside workspace"},
                "start_line": {"type": "integer", "description": "Optional 1-indexed start line"},
                "end_line": {"type": "integer", "description": "Optional 1-indexed end line"},
            },
            "required": ["path"],
        },
        handler=_read_file,
    )

    registry.register(
        name="list_dir",
        description="List files and subdirectories at a relative path inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative directory path (default '.')"}
            },
        },
        handler=_list_dir,
    )

    registry.register(
        name="search_files",
        description="Search workspace text files using a regular expression.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex pattern to search for"}
            },
            "required": ["pattern"],
        },
        handler=_search_files,
    )

    if read_only:
        return

    async def _write_file(args: dict[str, Any]) -> str:
        target = resolve_jailed_path(workspace_root, str(args["path"]), for_write=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = str(args["content"])
        target.write_text(content, encoding="utf-8")
        rel = target.relative_to(workspace_root.resolve()).as_posix()
        return f"Wrote {len(content)} chars to {rel}"

    async def _edit_file(args: dict[str, Any]) -> str:
        target = resolve_jailed_path(workspace_root, str(args["path"]), for_write=True)
        if not target.exists():
            raise FileNotFoundError(f"Cannot edit non-existent file: {args['path']}")
        current = target.read_text(encoding="utf-8")
        old_text = str(args["old_text"])
        new_text = str(args["new_text"])
        if old_text not in current:
            raise ValueError("old_text was not found verbatim in file; read_file first to verify exact text.")
        count = current.count(old_text)
        if count > 1 and not args.get("replace_all", False):
            raise ValueError(
                f"old_text matched {count} times. Include more surrounding context or set replace_all=true."
            )
        updated = current.replace(old_text, new_text) if args.get("replace_all") else current.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        rel = target.relative_to(workspace_root.resolve()).as_posix()
        return f"Edited {rel} successfully."

    registry.register(
        name="write_file",
        description="Create or overwrite a file inside the workspace (protected .harness state files cannot be modified).",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside workspace"},
                "content": {"type": "string", "description": "Complete file contents to write"},
            },
            "required": ["path", "content"],
        },
        handler=_write_file,
    )

    registry.register(
        name="edit_file",
        description="Replace exact text in an existing workspace file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside workspace"},
                "old_text": {"type": "string", "description": "Exact existing snippet to replace"},
                "new_text": {"type": "string", "description": "Replacement snippet"},
                "replace_all": {"type": "boolean", "description": "Replace all occurrences if true"},
            },
            "required": ["path", "old_text", "new_text"],
        },
        handler=_edit_file,
    )
