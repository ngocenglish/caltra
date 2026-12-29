"""
Lightweight Dynamic Plugin System for Caltra (inspired by DeepSeek Harness's modular plugin tree).

Plugins can be:
1. Built-in toggleable capabilities (`git-inspector`, `strict-security`, `ui-craft`, `test-first-tdd`)
2. Custom JSON manifests persisted in `<workspace>/.harness/plugins/*.json` or `<id>/plugin.json`,
   injecting prompt instructions AND sandboxed shell tools safely into any AgentLoop.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from harness.config import SandboxConfig
from harness.tools.base import ToolRegistry
from harness.tools.shell import execute_guarded_command


class PluginToolSpec(BaseModel):
    """Sandboxed shell tool contributed by a plugin."""

    name: str
    description: str
    command_template: str


class PluginManifest(BaseModel):
    """Declarative plugin definition supporting prompt addons and custom tools."""

    id: str
    name: str
    version: str = "1.0.0"
    description: str
    builtin: bool = False
    enabled: bool = True
    system_prompt_addon: str = ""
    tools: list[PluginToolSpec] = Field(default_factory=list)


BUILTIN_PLUGINS: tuple[PluginManifest, ...] = (
    PluginManifest(
        id="git-inspector",
        name="Git Diff & Status Helper",
        description="Cung cấp công cụ `plugin_git_status` và hướng dẫn kiểm tra diff sạch trước khi kết thúc ca.",
        builtin=True,
        system_prompt_addon=(
            "[Plugin: git-inspector] Before concluding any coding task, inspect modified files with "
            "`plugin_git_status` to verify no stray temporary files or debug prints remain."
        ),
        tools=[
            PluginToolSpec(
                name="plugin_git_status",
                description="Inspect concise git status and diff stat in the workspace.",
                command_template="git status --short && git diff --stat",
            )
        ],
    ),
    PluginManifest(
        id="strict-security",
        name="Strict Security & Secret Guard",
        description="Ép kiểm tra input validation, chống SQL injection, path-traversal và không hardcode secret.",
        builtin=True,
        system_prompt_addon=(
            "[Plugin: strict-security] Enforce strict boundary validation on all external inputs, "
            "use parameterized SQL queries, never log or hardcode credentials, and verify path containment."
        ),
    ),
    PluginManifest(
        id="ui-craft",
        name="DeepSeek-Grade UI/UX Craft",
        description="Hướng dẫn thiết kế giao diện monochrome gọn sạch, chuẩn WCAG 2.2 AA và responsive.",
        builtin=True,
        system_prompt_addon=(
            "[Plugin: ui-craft] Design clean, calm interfaces with cohesive CSS tokens, semantic HTML, "
            "visible focus states, WCAG AA contrast, responsive mobile layouts, and zero placeholder slop."
        ),
    ),
    PluginManifest(
        id="test-first-tdd",
        name="Test-First TDD Discipline",
        description="Ưu tiên viết test cho happy path và edge cases trước hoặc song song khi sửa code.",
        builtin=True,
        system_prompt_addon=(
            "[Plugin: test-first-tdd] Write or update focused automated tests covering acceptance criteria "
            "and failure/edge cases, then run verification and observe exit code 0 before reporting done."
        ),
    ),
)


class PluginManager:
    """Discovers built-in + workspace JSON plugins, collects prompt addons, and mounts tools."""

    def __init__(self, workspace_root: Path, disabled_ids: set[str] | None = None) -> None:
        self.workspace_root = workspace_root.resolve()
        self.plugins_dir = self.workspace_root / ".harness" / "plugins"
        self.disabled_ids = set(disabled_ids or ())

    def discover_all(self) -> list[PluginManifest]:
        manifests: dict[str, PluginManifest] = {}
        for builtin in BUILTIN_PLUGINS:
            manifests[builtin.id] = builtin.model_copy(
                update={"enabled": builtin.id not in self.disabled_ids}
            )

        if self.plugins_dir.is_dir():
            candidates: list[Path] = list(sorted(self.plugins_dir.glob("*.json")))
            for sub in sorted(self.plugins_dir.iterdir()):
                if sub.is_dir() and (sub / "plugin.json").is_file():
                    candidates.append(sub / "plugin.json")

            for pfile in candidates:
                try:
                    raw = json.loads(pfile.read_text(encoding="utf-8"))
                    manifest = PluginManifest.model_validate(raw)
                    manifest.builtin = False
                    manifest.enabled = manifest.id not in self.disabled_ids and manifest.enabled
                    manifests[manifest.id] = manifest
                except Exception:  # noqa: BLE001
                    continue

        return list(manifests.values())

    def list_plugins(self) -> list[dict[str, Any]]:
        return [m.model_dump(mode="json") for m in self.discover_all()]

    def create_plugin(self, manifest: PluginManifest) -> PluginManifest:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "-", manifest.id.strip().lower()).strip("-")
        if not safe_id:
            raise ValueError("ID plugin không hợp lệ.")
        if any(b.id == safe_id for b in BUILTIN_PLUGINS):
            raise ValueError(f"ID '{safe_id}' trùng với plugin có sẵn.")

        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        clean = manifest.model_copy(update={"id": safe_id, "builtin": False})
        target = self.plugins_dir / f"{safe_id}.json"
        target.write_text(clean.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return clean

    def delete_plugin(self, plugin_id: str) -> bool:
        if any(b.id == plugin_id for b in BUILTIN_PLUGINS):
            raise ValueError("Không thể xoá plugin mặc định (chỉ có thể tắt).")
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "-", plugin_id.strip().lower())
        removed = False
        single = self.plugins_dir / f"{safe_id}.json"
        if single.is_file():
            single.unlink()
            removed = True
        folder_json = self.plugins_dir / safe_id / "plugin.json"
        if folder_json.is_file():
            folder_json.unlink()
            removed = True
        return removed

    def collect_prompt_addons(self) -> str:
        addons = [
            m.system_prompt_addon.strip()
            for m in self.discover_all()
            if m.enabled and m.system_prompt_addon.strip()
        ]
        if not addons:
            return ""
        return "\n\n## ACTIVE HARNESS PLUGINS\n" + "\n".join(f"- {a}" for a in addons) + "\n"

    def mount_tools(self, registry: ToolRegistry, sandbox_cfg: SandboxConfig) -> int:
        mounted = 0
        for manifest in self.discover_all():
            if not manifest.enabled:
                continue
            for spec in manifest.tools:
                cmd_tpl = spec.command_template
                tool_name = spec.name

                async def _run_plugin_tool(
                    args: dict[str, Any],
                    _tpl: str = cmd_tpl,
                    _ws: Path = self.workspace_root,
                    _sb: SandboxConfig = sandbox_cfg,
                ) -> str:
                    arg_str = str(args.get("args") or "").strip()
                    full_cmd = f"{_tpl} {arg_str}".strip() if arg_str else _tpl
                    code, out = await execute_guarded_command(full_cmd, _ws, _sb)
                    return f"[exit_code={code}]\n{out}"

                registry.register(
                    name=tool_name,
                    description=f"[Plugin:{manifest.id}] {spec.description}",
                    parameters={
                        "type": "object",
                        "properties": {
                            "args": {
                                "type": "string",
                                "description": "Optional CLI arguments appended safely",
                            }
                        },
                    },
                    handler=_run_plugin_tool,
                )
                mounted += 1
        return mounted
