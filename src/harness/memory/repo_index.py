"""
SQLite-Backed AST Repo Map (PageRank Symbol Graph) & Hybrid Search (FTS5 BM25 + TF-IDF).

Indexes workspace source files incrementally into `.harness/repo_index.db`, constructs a
directed file import/symbol-reference graph scored with PageRank, and blends lexical BM25
with TF-IDF cosine similarity + PageRank centrality for fast context localization.
"""

from __future__ import annotations

import ast
import contextlib
import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

IGNORED_REPO_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".harness",
        "dist",
        "build",
    }
)

SOURCE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".c": "cpp",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
}

_GENERIC_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|const|fn|struct|enum|trait|func)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_GENERIC_IMPORT_RE = re.compile(
    r"""(?:from\s+['"]([^'"]+)['"]|import\s+(?:[^'"]+\s+from\s+)?['"]([^'"]+)['"])"""
)
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


def _extract_symbols_and_imports(lang: str, text: str) -> tuple[list[str], list[str]]:
    if lang == "python":
        symbols: list[str] = []
        imports: list[str] = []
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    if not node.name.startswith("_"):
                        symbols.append(node.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
        except SyntaxError:
            pass
        return list(dict.fromkeys(symbols)), list(dict.fromkeys(imports))

    defs = [m.group(1) for m in _GENERIC_DEF_RE.finditer(text)]
    imps: list[str] = []
    for m in _GENERIC_IMPORT_RE.finditer(text):
        mod = m.group(1) or m.group(2)
        if mod:
            imps.append(mod)
    return list(dict.fromkeys(defs)), list(dict.fromkeys(imps))


def _compute_pagerank(
    nodes: list[str], edges: dict[str, set[str]], iterations: int = 15, damping: float = 0.85
) -> dict[str, float]:
    n = len(nodes)
    if n == 0:
        return {}
    ranks = {u: 1.0 / n for u in nodes}
    inbound: dict[str, list[str]] = {u: [] for u in nodes}
    for u, nbrs in edges.items():
        for v in nbrs:
            if v in inbound and v != u:
                inbound[v].append(u)

    for _ in range(iterations):
        dangling_sum = sum(ranks[u] for u in nodes if not edges.get(u))
        new_ranks: dict[str, float] = {}
        for v in nodes:
            in_sum = sum(ranks[u] / max(1, len(edges[u])) for u in inbound[v])
            new_ranks[v] = (1.0 - damping) / n + damping * (in_sum + dangling_sum / n)
        ranks = new_ranks
    return ranks


class RepoIndex:
    """Incremental SQLite AST & FTS5 repository index with PageRank symbol ranking."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.db_path = self.workspace_root / ".harness" / "repo_index.db"
        self.fts_enabled = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with contextlib.closing(self._connect()) as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS files (
                        path TEXT PRIMARY KEY,
                        mtime REAL NOT NULL,
                        size INTEGER NOT NULL,
                        language TEXT NOT NULL,
                        symbols_json TEXT NOT NULL,
                        imports_json TEXT NOT NULL,
                        content TEXT NOT NULL
                    );
                    """
                )
                try:
                    conn.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS files_fts
                        USING fts5(path, symbols_text, content)
                        """
                    )
                    self.fts_enabled = True
                except sqlite3.OperationalError:
                    self.fts_enabled = False

    def refresh(self, max_files: int = 500) -> dict[str, int]:
        """Incrementally index modified/added files and prune deleted files."""
        on_disk: dict[str, tuple[Path, str, float, int]] = {}
        for p in sorted(self.workspace_root.rglob("*"), key=lambda x: x.as_posix().lower()):
            if not p.is_file():
                continue
            lang = SOURCE_EXTENSIONS.get(p.suffix.lower())
            if not lang:
                continue
            rel_parts = p.relative_to(self.workspace_root).parts
            if any(part in IGNORED_REPO_DIRS for part in rel_parts):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size > 262_144:
                continue
            rel = p.relative_to(self.workspace_root).as_posix()
            on_disk[rel] = (p, lang, st.st_mtime, st.st_size)
            if len(on_disk) >= max_files:
                break

        updated = 0
        removed = 0
        with contextlib.closing(self._connect()) as conn:
            with conn:
                existing_rows = {
                    r["path"]: (float(r["mtime"]), int(r["size"]))
                    for r in conn.execute("SELECT path, mtime, size FROM files").fetchall()
                }
                for stale_path in set(existing_rows) - set(on_disk):
                    conn.execute("DELETE FROM files WHERE path = ?", (stale_path,))
                    if self.fts_enabled:
                        conn.execute("DELETE FROM files_fts WHERE path = ?", (stale_path,))
                    removed += 1

                for rel, (fp, lang, mtime, size) in on_disk.items():
                    prev = existing_rows.get(rel)
                    if prev is not None and abs(prev[0] - mtime) < 1e-6 and prev[1] == size:
                        continue
                    try:
                        text = fp.read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        continue
                    symbols, imports = _extract_symbols_and_imports(lang, text)
                    sym_json = json.dumps(symbols, ensure_ascii=False)
                    imp_json = json.dumps(imports, ensure_ascii=False)
                    conn.execute(
                        """
                        INSERT INTO files(path, mtime, size, language, symbols_json, imports_json, content)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(path) DO UPDATE SET
                            mtime=excluded.mtime,
                            size=excluded.size,
                            language=excluded.language,
                            symbols_json=excluded.symbols_json,
                            imports_json=excluded.imports_json,
                            content=excluded.content
                        """,
                        (rel, mtime, size, lang, sym_json, imp_json, text),
                    )
                    if self.fts_enabled:
                        conn.execute("DELETE FROM files_fts WHERE path = ?", (rel,))
                        conn.execute(
                            "INSERT INTO files_fts(path, symbols_text, content) VALUES (?, ?, ?)",
                            (rel, " ".join(symbols), text),
                        )
                    updated += 1
        return {"indexed_files": len(on_disk), "updated": updated, "removed": removed}

    def _dependency_ranks(self) -> tuple[list[dict[str, Any]], dict[str, float]]:
        with contextlib.closing(self._connect()) as conn:
            rows = [dict(r) for r in conn.execute("SELECT path, language, symbols_json, imports_json, content FROM files").fetchall()]
        if not rows:
            return [], {}

        nodes = [r["path"] for r in rows]
        stem_to_paths: dict[str, list[str]] = {}
        sym_to_paths: dict[str, list[str]] = {}
        for r in rows:
            p = r["path"]
            stem = Path(p).stem
            stem_to_paths.setdefault(stem, []).append(p)
            for sym in json.loads(r["symbols_json"]):
                if len(sym) >= 4:
                    sym_to_paths.setdefault(sym, []).append(p)

        edges: dict[str, set[str]] = {u: set() for u in nodes}
        for r in rows:
            u = r["path"]
            imports = json.loads(r["imports_json"])
            for imp in imports:
                tail = imp.replace("/", ".").split(".")[-1]
                for target in stem_to_paths.get(tail, []):
                    if target != u:
                        edges[u].add(target)
            # Also capture lightweight symbol mentions across files
            tokens = set(_TOKEN_RE.findall(r["content"]))
            for tok in tokens:
                for target in sym_to_paths.get(tok, []):
                    if target != u:
                        edges[u].add(target)

        ranks = _compute_pagerank(nodes, edges)
        return rows, ranks

    def build_repo_map(self, max_files: int = 25, max_chars: int = 5000) -> str:
        """Render a concise PageRank-ordered Repo Map of important files and symbols."""
        self.refresh()
        rows, ranks = self._dependency_ranks()
        if not rows:
            return "(repo index empty — no indexed source files found)"

        ranked = sorted(rows, key=lambda r: ranks.get(r["path"], 0.0), reverse=True)[:max(1, max_files)]
        lines: list[str] = [f"# Repo Map ({len(rows)} indexed files, top {len(ranked)} by centrality)"]
        for r in ranked:
            syms = json.loads(r["symbols_json"])[:10]
            sym_str = ", ".join(syms) if syms else "(module)"
            score = ranks.get(r["path"], 0.0)
            lines.append(f"- {r['path']} [rank={score:.4f}]: {sym_str}")

        out = "\n".join(lines)
        return out[:max_chars]

    def hybrid_search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        """Rank files combining FTS5 BM25 + TF-IDF token similarity + PageRank centrality."""
        self.refresh()
        rows, ranks = self._dependency_ranks()
        if not rows:
            return []

        q_tokens = [t.lower() for t in _TOKEN_RE.findall(query)]
        if not q_tokens:
            return []
        q_counts = Counter(q_tokens)

        # Optional FTS5 BM25 score map (lower sqlite bm25 = more relevant)
        bm25_scores: dict[str, float] = {}
        if self.fts_enabled:
            fts_query = " OR ".join(f'"{t}"' for t in dict.fromkeys(q_tokens[:10]))
            try:
                with contextlib.closing(self._connect()) as conn:
                    for row in conn.execute(
                        "SELECT path, bm25(files_fts) AS rank FROM files_fts WHERE files_fts MATCH ? LIMIT 40",
                        (fts_query,),
                    ).fetchall():
                        bm25_scores[row["path"]] = 1.0 / (1.0 + max(0.0, float(row["rank"])))
            except sqlite3.OperationalError:
                pass

        # Compute TF-IDF cosine across indexed corpus
        n_docs = len(rows)
        doc_tokens: dict[str, Counter[str]] = {}
        df: Counter[str] = Counter()
        for r in rows:
            syms = " ".join(json.loads(r["symbols_json"]))
            toks = [t.lower() for t in _TOKEN_RE.findall(f"{r['path']} {syms} {r['content'][:12000]}")]
            cnt = Counter(toks)
            doc_tokens[r["path"]] = cnt
            for qt in q_counts:
                if cnt.get(qt, 0) > 0:
                    df[qt] += 1

        max_pr = max(ranks.values(), default=1.0) or 1.0
        scored: list[dict[str, Any]] = []
        for r in rows:
            p = r["path"]
            cnt = doc_tokens[p]
            dot = 0.0
            q_norm = 0.0
            for qt, qc in q_counts.items():
                idf = math.log(1.0 + n_docs / (1.0 + df[qt]))
                qw = qc * idf
                dw = (cnt.get(qt, 0)) * idf
                dot += qw * dw
                q_norm += qw * qw
            d_norm = math.sqrt(sum(c * c for c in cnt.values())) or 1.0
            tfidf = dot / ((math.sqrt(q_norm) or 1.0) * d_norm)
            lexical = bm25_scores.get(p, 0.0)
            pr_norm = ranks.get(p, 0.0) / max_pr

            total = 0.55 * tfidf + 0.30 * lexical + 0.15 * pr_norm
            if tfidf == 0.0 and lexical == 0.0:
                continue

            snippet = ""
            for ln in r["content"].splitlines():
                low = ln.lower()
                if any(qt in low for qt in q_counts):
                    snippet = ln.strip()[:160]
                    break
            if not snippet:
                snippet = r["content"].splitlines()[0].strip()[:160] if r["content"].splitlines() else ""

            scored.append(
                {
                    "path": p,
                    "language": r["language"],
                    "score": round(total, 4),
                    "symbols": json.loads(r["symbols_json"])[:8],
                    "snippet": snippet,
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[: max(1, top_k)]
