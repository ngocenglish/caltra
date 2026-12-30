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
from harness.tools.base import SandboxViolationError, ToolRegistry, resolve_jailed_path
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
