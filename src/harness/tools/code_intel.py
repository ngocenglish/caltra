"""
Code Intelligence Tools (`run_diagnostics` + `find_symbol`) using Python AST,
Jailed Paths, and optional local linters/typecheckers (ruff, pyright, tsc).
"""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path
from typing import Any

from harness.config import SandboxConfig
from harness.memory.repo_index import RepoIndex
from harness.tools.base import SandboxViolationError, ToolRegistry, resolve_jailed_path
from harness.tools.lsp_client import (
    LSPClient,
    detect_available_lsp_servers,
    resolve_lsp_command_for_file,
)
from harness.tools.shell import execute_guarded_command

IGNORED_INTEL_DIRS = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".harness", "dist", "build"}
)


def _iter_source_files(root: Path, target: Path, suffix: str) -> list[Path]:
    if target.is_file():
        return [target] if target.suffix == suffix else []
    results: list[Path] = []
    for p in sorted(target.rglob(f"*{suffix}"), key=lambda x: x.as_posix().lower()):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in IGNORED_INTEL_DIRS for part in rel_parts):
            continue
        results.append(p)
        if len(results) >= 300:
            break
    return results


def analyze_python_syntax(workspace_root: Path, target: Path) -> list[str]:
    """Check Python files cleanly via stdlib `ast.parse` for instant syntax diagnostics."""
    root = workspace_root.resolve()
    errors: list[str] = []
    for py_file in _iter_source_files(root, target, ".py"):
        try:
            src = py_file.read_text(encoding="utf-8", errors="replace")
            ast.parse(src, filename=str(py_file))
        except SyntaxError as exc:
            rel = py_file.relative_to(root).as_posix()
            errors.append(f"{rel}:{exc.lineno or 1}:{exc.offset or 1}: SyntaxError: {exc.msg}")
        except OSError as exc:
            rel = py_file.relative_to(root).as_posix()
            errors.append(f"{rel}:1:1: OSError: {exc}")
    return errors


def find_symbol_occurrences(workspace_root: Path, target: Path, symbol: str) -> list[str]:
    """Locate definitions and references of `symbol` across Python (AST) and JS/TS files."""
    root = workspace_root.resolve()
    sym = symbol.strip()
    if not sym:
        return []

    hits: list[str] = []
    for py_file in _iter_source_files(root, target, ".py"):
        try:
            src = py_file.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src, filename=str(py_file))
        except (SyntaxError, OSError):
            continue
        lines = src.splitlines()
        rel = py_file.relative_to(root).as_posix()
        file_hits: list[tuple[int, str]] = []

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == sym:
                    file_hits.append((node.lineno, "DEF"))
            elif isinstance(node, ast.Name) and node.id == sym:
                file_hits.append((node.lineno, "REF"))
            elif isinstance(node, ast.Attribute) and node.attr == sym:
                file_hits.append((node.lineno, "REF"))

        seen_pairs: set[tuple[int, str]] = set()
        for lineno, kind in sorted(file_hits):
            if (lineno, kind) in seen_pairs:
                continue
            seen_pairs.add((lineno, kind))
            snippet = lines[lineno - 1].strip()[:120] if 1 <= lineno <= len(lines) else ""
            hits.append(f"{rel}:{lineno}: [{kind}] {snippet}")
            if len(hits) >= 80:
                return hits

    # Regex fallback for JS/TS files
    def_re = re.compile(rf"\b(?:function|class|const|let|var|type|interface)\s+{re.escape(sym)}\b")
    ref_re = re.compile(rf"\b{re.escape(sym)}\b")
    for ext in (".ts", ".tsx", ".js", ".jsx"):
        for fp in _iter_source_files(root, target, ext):
            try:
                lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            rel = fp.relative_to(root).as_posix()
            for idx, ln in enumerate(lines, start=1):
                if def_re.search(ln):
                    hits.append(f"{rel}:{idx}: [DEF] {ln.strip()[:120]}")
                elif ref_re.search(ln):
                    hits.append(f"{rel}:{idx}: [REF] {ln.strip()[:120]}")
                if len(hits) >= 80:
                    return hits

    return hits


def register_code_intel_tools(
    registry: ToolRegistry, workspace_root: Path, sandbox_cfg: SandboxConfig
) -> None:
    """Register AST-backed `run_diagnostics` and `find_symbol` tools."""
    root = workspace_root.resolve()

    async def _run_diagnostics(args: dict[str, Any]) -> str:
        rel = str(args.get("path") or ".")
        try:
            target = resolve_jailed_path(root, rel, for_write=False)
        except SandboxViolationError as exc:
            return f"SANDBOX_ERROR: {exc}"

        sections: list[str] = []
        ast_errs = analyze_python_syntax(root, target)
        if ast_errs:
            sections.append("[Python AST Syntax]\n" + "\n".join(ast_errs))
        else:
            sections.append("[Python AST Syntax]\nNo syntax errors.")

        rel_arg = "." if target == root else target.relative_to(root).as_posix()
        if sandbox_cfg.allow_shell:
            if shutil.which("ruff"):
                rc, out = await execute_guarded_command(
                    f'ruff check --output-format=concise "{rel_arg}"', root, sandbox_cfg, timeout_override=20
                )
                sections.append(f"[ruff (exit {rc})]\n{out}")
            if shutil.which("pyright"):
                rc, out = await execute_guarded_command(
                    f'pyright "{rel_arg}"', root, sandbox_cfg, timeout_override=30
                )
                sections.append(f"[pyright (exit {rc})]\n{out}")
            if (root / "tsconfig.json").is_file() and shutil.which("npx"):
                rc, out = await execute_guarded_command(
                    "npx --no-install tsc --noEmit", root, sandbox_cfg, timeout_override=30
                )
                sections.append(f"[tsc (exit {rc})]\n{out}")

        return "\n\n".join(sections)

    registry.register(
        name="run_diagnostics",
        description="Run syntax (Python AST) and available linter/typechecker diagnostics (ruff, pyright, tsc) on a file or directory.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file or directory path (default '.')"}
            },
        },
        handler=_run_diagnostics,
    )

    async def _find_symbol(args: dict[str, Any]) -> str:
        symbol = str(args["symbol"])
        rel = str(args.get("path") or ".")
        try:
            target = resolve_jailed_path(root, rel, for_write=False)
        except SandboxViolationError as exc:
            return f"SANDBOX_ERROR: {exc}"
        hits = find_symbol_occurrences(root, target, symbol)
        if not hits:
            return f"No definitions or references found for '{symbol}'."
        return "\n".join(hits)

    registry.register(
        name="find_symbol",
        description="Find AST definitions [DEF] and references [REF] for a function, class, or variable across workspace source files.",
        parameters={
            "type": "object",
            "properties": {
                "symbol": {"type": "string", "description": "Exact symbol name to locate"},
                "path": {"type": "string", "description": "Optional relative directory or file to narrow search"},
            },
            "required": ["symbol"],
        },
        handler=_find_symbol,
    )

    def _identifier_at(text: str, line_one_idx: int, character: int) -> str:
        lines = text.splitlines()
        if not (1 <= line_one_idx <= len(lines)):
            return ""
        ln = lines[line_one_idx - 1]
        if not ln:
            return ""
        col = max(0, min(len(ln) - 1, character))
        start = col
        while start > 0 and (ln[start - 1].isalnum() or ln[start - 1] == "_"):
            start -= 1
        end = col
        while end < len(ln) and (ln[end].isalnum() or ln[end] == "_"):
            end += 1
        return ln[start:end].strip("_") or ln[start:end]

    async def _lsp_query(args: dict[str, Any]) -> str:
        action = str(args.get("action") or "status").lower()
        if action == "status":
            servers = detect_available_lsp_servers()
            lines = [
                f"- {lang}: {path or '(not installed)'}" for lang, path in servers.items()
            ]
            return "[Available LSP Servers]\n" + "\n".join(lines)

        rel = str(args.get("path") or "")
        if not rel:
            return "LSP_ERROR: `path` is required for definition, hover, and references actions."
        try:
            target = resolve_jailed_path(root, rel, for_write=False)
        except SandboxViolationError as exc:
            return f"SANDBOX_ERROR: {exc}"
        if not target.is_file():
            return f"LSP_ERROR: File not found: {rel}"

        line_num = max(1, int(args.get("line") or 1))
        char_num = max(0, int(args.get("character") or 0))
        resolved = resolve_lsp_command_for_file(target)
        if resolved is None:
            text = target.read_text(encoding="utf-8", errors="replace")
            ident = _identifier_at(text, line_num, char_num)
            fallback_hits = find_symbol_occurrences(root, root, ident) if ident else []
            hint = ", ".join(f"{k}={'OK' if v else 'missing'}" for k, v in detect_available_lsp_servers().items())
            if fallback_hits:
                return (
                    f"[LSP Fallback via AST/Regex for '{ident}' ({hint})]\n"
                    + "\n".join(fallback_hits[:25])
                )
            return f"No LSP server installed for `{target.suffix}` ({hint}) and no symbol found at line {line_num}:{char_num}."

        lang, lang_id, cmd = resolved
        text = target.read_text(encoding="utf-8", errors="replace")
        try:
            async with LSPClient(cmd, root) as client:
                await client.initialize(root)
                await client.did_open(target, lang_id, text)
                if action == "definition":
                    res = await client.definition(target, line_num - 1, char_num)
                elif action == "hover":
                    res = await client.hover(target, line_num - 1, char_num)
                elif action == "references":
                    res = await client.references(target, line_num - 1, char_num)
                else:
                    return f"Unsupported LSP action: {action}"
            if not res:
                return f"[LSP {lang}] No results at {rel}:{line_num}:{char_num}."
            return f"[LSP {lang} ({action})]\n{res}"
        except Exception as exc:  # noqa: BLE001
            return f"LSP_ERROR ({lang}): {exc}"

    registry.register(
        name="lsp_query",
        description=(
            "Query semantic Language Server Protocol intelligence (`status`, `definition`, `hover`, `references`) "
            "using installed Python/TS/Rust/Go/C++ language servers with automatic AST/regex fallback."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["status", "definition", "hover", "references"],
                    "description": "LSP query action to run",
                },
                "path": {"type": "string", "description": "Relative file path for symbol lookup"},
                "line": {"type": "integer", "description": "1-indexed line number"},
                "character": {"type": "integer", "description": "0-indexed column offset"},
            },
            "required": ["action"],
        },
        handler=_lsp_query,
    )

    async def _repo_map(args: dict[str, Any]) -> str:
        max_files = max(1, min(100, int(args.get("max_files") or 25)))
        return RepoIndex(root).build_repo_map(max_files=max_files)

    registry.register(
        name="repo_map",
        description=(
            "Build/refresh the SQLite AST symbol graph and return the top PageRank-ranked "
            "source files with their exported classes/functions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "max_files": {"type": "integer", "description": "Maximum ranked files to show (default 25)"}
            },
        },
        handler=_repo_map,
    )

    async def _semantic_search(args: dict[str, Any]) -> str:
        query = str(args["query"])
        top_k = max(1, min(30, int(args.get("top_k") or 8)))
        hits = RepoIndex(root).hybrid_search(query, top_k=top_k)
        if not hits:
            return f"No relevant files matched '{query}'."
        lines = [
            f"- {h['path']} (score={h['score']} | syms={', '.join(h['symbols'][:5]) or '-'}): {h['snippet']}"
            for h in hits
        ]
        return "\n".join(lines)

    registry.register(
        name="semantic_search",
        description=(
            "Hybrid codebase search blending FTS5 BM25, TF-IDF cosine similarity, and PageRank centrality "
            "to locate relevant modules and symbols quickly."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language or symbol query"},
                "top_k": {"type": "integer", "description": "Maximum results (default 8)"},
            },
            "required": ["query"],
        },
        handler=_semantic_search,
    )
