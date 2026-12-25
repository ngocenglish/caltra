"""
Hierarchical Project Rules Loader (Claude Code `CLAUDE.md` / `HARNESS.md` Pattern).

Automatically discovers project-level instruction files so engineering conventions,
architectural boundaries, and test standards persist cleanly across every agent role.
"""

from __future__ import annotations

from pathlib import Path

CANDIDATE_RULE_FILES = ("HARNESS.md", "CLAUDE.md", "AGENTS.md")


def load_project_rules(workspace_root: Path, max_chars: int = 12_000) -> str:
    """Discover and concatenate HARNESS.md / CLAUDE.md / AGENTS.md + .harness/rules/*.md."""
    root = workspace_root.resolve()
    sections: list[str] = []

    for fname in CANDIDATE_RULE_FILES:
        fpath = root / fname
        if fpath.is_file():
            content = fpath.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                sections.append(f"### Project Rules (`{fname}`)\n{content}")

    rules_dir = root / ".harness" / "rules"
    if rules_dir.is_dir():
        for rule_file in sorted(rules_dir.glob("*.md")):
            content = rule_file.read_text(encoding="utf-8", errors="replace").strip()
            if content:
                rel = rule_file.relative_to(root).as_posix()
                sections.append(f"### Modular Rule (`{rel}`)\n{content}")

    if not sections:
        return ""

    merged = "\n\n".join(sections)
    if len(merged) > max_chars:
        merged = merged[:max_chars] + "\n... [project rules truncated]"
    return f"\n\n## WORKSPACE PROJECT INSTRUCTIONS (MANDATORY)\n{merged}\n"
