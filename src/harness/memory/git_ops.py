"""Git baseline, diff inspection, checkpoint commits, rollback, and Parallel Git Worktrees."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any, Literal


class GitCheckpointManager:
    """Uses Git as deterministic baseline memory and isolated worktree provider between shifts."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()

    def _git(self, *args: str, check: bool = False) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.workspace_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=check,
        )

    def ensure_repo(self) -> None:
        """Initialize Git repo and ensure local identity + .gitignore exist."""
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        if not (self.workspace_root / ".git").exists():
            self._git("init")

        name_res = self._git("config", "user.name")
        if not name_res.stdout.strip():
            self._git("config", "user.name", "Agent Harness")
        email_res = self._git("config", "user.email")
        if not email_res.stdout.strip():
            self._git("config", "user.email", "harness@local.agent")

        gitignore = self.workspace_root / ".gitignore"
        required_ignores = [".harness/logs/", ".harness/worktrees/", ".harness/screenshots/"]
        if not gitignore.exists():
            gitignore.write_text(
                "\n".join([*required_ignores, "__pycache__/", ".pytest_cache/", ".venv/"]) + "\n",
                encoding="utf-8",
            )
        else:
            existing = gitignore.read_text(encoding="utf-8")
            missing = [rule for rule in required_ignores if rule not in existing]
            if missing:
                gitignore.write_text(
                    existing.rstrip() + "\n" + "\n".join(missing) + "\n",
                    encoding="utf-8",
                )

    def recent_log(self, limit: int = 8) -> str:
        res = self._git("log", f"-n{limit}", "--oneline")
        if res.returncode != 0 or not res.stdout.strip():
            return "(no git commits yet)"
        return res.stdout.strip()

    def status_short(self) -> str:
        res = self._git("status", "--short")
        return res.stdout.strip() or "(clean working tree)"

    def diff_summary(self, max_chars: int = 14_000) -> str:
        """Return staged + unstaged diff + untracked file list for the Adversarial Evaluator."""
        diff_head = self._git("diff", "HEAD")
        diff_text = diff_head.stdout.strip()
        if not diff_text:
            diff_text = self._git("diff").stdout.strip()

        untracked_res = self._git("ls-files", "--others", "--exclude-standard")
        untracked = [line.strip() for line in untracked_res.stdout.splitlines() if line.strip()]

        parts: list[str] = []
        if diff_text:
            parts.append(diff_text)
        if untracked:
            parts.append("Untracked new files:\n" + "\n".join(f"  + {u}" for u in untracked))

        combined = "\n\n".join(parts) if parts else "(no file changes relative to HEAD)"
        if len(combined) > max_chars:
            return combined[:max_chars] + "\n... [diff truncated]"
        return combined

    def commit_checkpoint(self, message: str) -> str | None:
        """Stage all workspace + .harness state changes and create an atomic checkpoint commit."""
        self.ensure_repo()
        self._git("add", "-A")
        status = self._git("status", "--porcelain")
        if not status.stdout.strip():
            head = self._git("rev-parse", "--short", "HEAD")
            return head.stdout.strip() or None

        commit_res = self._git("commit", "-m", message)
        if commit_res.returncode != 0:
            return None
        sha_res = self._git("rev-parse", "--short", "HEAD")
        return sha_res.stdout.strip() or None

    def rollback_to_head(self) -> None:
        """Revert tracked modifications and clean untracked app files (preserving .harness/)."""
        self._git("checkout", "--", ".")
        self._git("clean", "-fd", "-e", ".harness")

    # ------------------------------------------------------------------
    # Parallel Git Worktree Isolation (Claude Code Parallel Agents Pattern)
    # ------------------------------------------------------------------
    def create_worktree(self, branch_name: str, worktree_path: Path) -> Path:
        """Create an isolated Git worktree branched from HEAD for parallel feature execution."""
        self.ensure_repo()
        if worktree_path.exists():
            self.remove_worktree(worktree_path, branch_name)
        worktree_path.parent.mkdir(parents=True, exist_ok=True)
        self._git("branch", "-D", branch_name)
        res = self._git("worktree", "add", "-b", branch_name, str(worktree_path), "HEAD")
        if res.returncode != 0:
            raise RuntimeError(f"Failed to create git worktree: {res.stderr}")
        return worktree_path

    def merge_worktree_branch(self, branch_name: str, commit_message: str) -> tuple[bool, str]:
        """Merge a verified worktree branch back into the main workspace branch."""
        res = self._git("merge", "--no-ff", "-m", commit_message, branch_name)
        if res.returncode != 0:
            self._git("merge", "--abort")
            return False, res.stderr.strip() or res.stdout.strip()
        sha = self._git("rev-parse", "--short", "HEAD").stdout.strip()
        return True, sha

    def remove_worktree(self, worktree_path: Path, branch_name: str | None = None) -> None:
        """Cleanly detach and delete a temporary Git worktree."""
        self._git("worktree", "remove", "--force", str(worktree_path))
        if worktree_path.exists():
            shutil.rmtree(
                worktree_path,
                onexc=lambda fn, p, _e: (os.chmod(p, stat.S_IWRITE), fn(p)),
            )
        self._git("worktree", "prune")
        if branch_name:
            self._git("branch", "-D", branch_name)


def parse_unified_diff_hunks(patch_text: str) -> list[dict[str, Any]]:
    """Split a file unified diff into independently applicable single-hunk patches.

    Preserves exact CRLF/LF line endings in each hunk's `patch` field while returning
    stripped `lines` for clean UI rendering.
    """
    raw_lines = patch_text.split("\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines.pop()

    file_headers: list[str] = []
    hunks: list[dict[str, Any]] = []
    current_lines: list[str] | None = None
    current_header = ""

    for ln in raw_lines:
        if ln.startswith("@@ "):
            if current_lines is not None:
                hunks.append(_finalize_hunk(len(hunks), current_header, file_headers, current_lines))
            current_header = ln.rstrip("\r")
            current_lines = [ln]
        elif current_lines is not None:
            current_lines.append(ln)
        else:
            file_headers.append(ln)

    if current_lines is not None:
        hunks.append(_finalize_hunk(len(hunks), current_header, file_headers, current_lines))
    return hunks


def _finalize_hunk(
    idx: int, header: str, file_headers: list[str], hunk_lines: list[str]
) -> dict[str, Any]:
    display_lines = [ln.rstrip("\r") for ln in hunk_lines]
    added = sum(1 for ln in display_lines if ln.startswith("+") and not ln.startswith("+++"))
    removed = sum(1 for ln in display_lines if ln.startswith("-") and not ln.startswith("---"))
    patch_body = "\n".join([*file_headers, *hunk_lines]) + "\n"
    return {
        "index": idx,
        "header": header,
        "added": added,
        "removed": removed,
        "lines": display_lines,
        "patch": patch_body,
    }


def apply_hunk_action(
    workspace_root: Path, rel_path: str, hunk_index: int, action: Literal["stage", "discard"]
) -> tuple[bool, str]:
    """Accept (`stage`) or reject (`discard`) a single unified-diff hunk for `rel_path`."""
    root = workspace_root.resolve()
    diff_res = subprocess.run(
        ["git", "diff", "--no-color", "--", rel_path],
        cwd=str(root),
        capture_output=True,
    )
    diff_text = diff_res.stdout.decode("utf-8", errors="replace")
    if diff_res.returncode != 0 or not diff_text.strip():
        return False, f"No unstaged diff found for '{rel_path}'."

    hunks = parse_unified_diff_hunks(diff_text)
    if not (0 <= hunk_index < len(hunks)):
        return False, f"Hunk index {hunk_index} out of range (0..{max(0, len(hunks) - 1)})."

    patch = hunks[hunk_index]["patch"]
    apply_cmd = ["git", "apply"]
    if action == "stage":
        apply_cmd.append("--cached")
    else:
        apply_cmd.append("-R")
    apply_cmd.append("-")

    res = subprocess.run(
        apply_cmd,
        cwd=str(root),
        input=patch.encode("utf-8"),
        capture_output=True,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        out = res.stdout.decode("utf-8", errors="replace").strip()
        return False, err or out or "git apply failed"
    return True, f"{action}:{rel_path}#hunk-{hunk_index}"
