"""
Workspace, Hot-Reloadable Settings, and Masked Credentials Registry for Harness Studio Web UI.
Stores studio metadata under `<app_home>/studio_state.json` (default: `c:/harness/.harness/studio_state.json`
or caller-supplied path) so workspaces, active selection, and sessions persist across restarts.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from harness.config import HarnessConfig, RoleModelConfig, _load_dotenv_if_present
from harness.tools.shell import detect_os_sandbox_backend, is_docker_available
from harness.web.secrets import active_secret_backend, decrypt_secret, encrypt_secret

PROVIDER_ENV_KEYS: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class WorkspaceEntry(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    name: str
    path: str
    added_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def resolved_path(self) -> Path:
        return Path(self.path).resolve()

    @property
    def exists(self) -> bool:
        return Path(self.path).is_dir()

    def to_public_dict(self) -> dict[str, Any]:
        p = Path(self.path)
        exists = p.is_dir()
        has_harness = (p / ".harness" / "feature_list.json").is_file() if exists else False
        return {
            "id": self.id,
            "name": self.name,
            "path": str(p),
            "exists": exists,
            "initialized": has_harness,
            "added_at": self.added_at,
        }


class StudioPersistedState(BaseModel):
    active_workspace_id: str | None = None
    workspaces: list[WorkspaceEntry] = Field(default_factory=list)
    disabled_plugins: list[str] = Field(default_factory=list)
    permission_mode: str = "ask_dangerous"
    config_overrides: dict[str, Any] = Field(default_factory=dict)


class StudioRegistry:
    """Manages persistent workspaces, live HarnessConfig updates, and safe `.env` secret writes."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.state_path = self.base_dir / ".harness" / "studio_state.json"
        self.secrets_path = self.base_dir / ".harness" / "secrets.json"
        self.config_path = self.base_dir / "harness.toml"
        self.env_path = self.base_dir / ".env"
        _load_dotenv_if_present(self.env_path)
        self._load_and_migrate_secrets()
        self.config: HarnessConfig = HarnessConfig.load(
            self.config_path if self.config_path.exists() else None
        )
        self.state: StudioPersistedState = self._load_state()
        self._apply_saved_config_overrides()
        self._bootstrap_default_workspaces()

    def _read_secrets_map(self) -> dict[str, str]:
        if not self.secrets_path.is_file():
            return {}
        try:
            raw = json.loads(self.secrets_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
        except Exception:  # noqa: BLE001
            pass
        return {}

    def _write_secrets_map(self, data: dict[str, str]) -> None:
        self.secrets_path.parent.mkdir(parents=True, exist_ok=True)
        self.secrets_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _load_and_migrate_secrets(self) -> None:
        stored = self._read_secrets_map()
        for env_name, enc_val in stored.items():
            if os.getenv(env_name, "").strip():
                continue
            try:
                plain = decrypt_secret(enc_val)
                if plain:
                    os.environ[env_name] = plain
            except Exception:  # noqa: BLE001
                pass

        # Migrate legacy plaintext API keys from .env into encrypted secrets.json when possible
        if self.env_path.is_file() and active_secret_backend() != "plaintext":
            env_lines = self.env_path.read_text(encoding="utf-8").splitlines()
            provider_envs = set(PROVIDER_ENV_KEYS.values())
            kept_lines: list[str] = []
            changed = False
            for line in env_lines:
                stripped = line.strip()
                matched_key = None
                if stripped and not stripped.startswith("#") and "=" in stripped:
                    k, v = stripped.split("=", 1)
                    k_clean = k.strip()
                    v_clean = v.strip().strip('"').strip("'")
                    if k_clean in provider_envs:
                        matched_key = k_clean
                        if v_clean and k_clean not in stored:
                            stored[k_clean] = encrypt_secret(v_clean)
                        changed = True
                if matched_key is None:
                    kept_lines.append(line)
            if changed:
                self._write_secrets_map(stored)
                new_env = "\n".join(kept_lines).strip()
                self.env_path.write_text((new_env + "\n") if new_env else "", encoding="utf-8")

    def _upsert_secret(self, env_name: str, plaintext: str | None) -> None:
        stored = self._read_secrets_map()
        if plaintext is None:
            stored.pop(env_name, None)
        else:
            stored[env_name] = encrypt_secret(plaintext)
        self._write_secrets_map(stored)
        # Ensure plaintext key is not left behind in .env
        if self.env_path.is_file():
            self._upsert_dotenv(env_name, None)

    def _apply_saved_config_overrides(self) -> None:
        overrides = self.state.config_overrides
        if not isinstance(overrides, dict) or not overrides:
            return
        try:
            if isinstance(overrides.get("roles"), dict):
                for role_name in ("planner", "initializer", "generator", "evaluator"):
                    if role_name in overrides["roles"]:
                        rcfg = RoleModelConfig.model_validate(overrides["roles"][role_name])
                        setattr(self.config.roles, role_name, rcfg)
            if isinstance(overrides.get("harness"), dict):
                merged_h = {**self.config.harness.model_dump(), **overrides["harness"]}
                self.config.harness = self.config.harness.__class__.model_validate(merged_h)
            if isinstance(overrides.get("rubric"), dict):
                merged_r = {**self.config.rubric.model_dump(), **overrides["rubric"]}
                self.config.rubric = self.config.rubric.__class__.model_validate(merged_r)
            if isinstance(overrides.get("loop"), dict):
                merged_l = {**self.config.loop.model_dump(), **overrides["loop"]}
                self.config.loop = self.config.loop.__class__.model_validate(merged_l)
            if isinstance(overrides.get("sandbox"), dict):
                merged_s = {**self.config.sandbox.model_dump(), **overrides["sandbox"]}
                self.config.sandbox = self.config.sandbox.__class__.model_validate(merged_s)
        except Exception:  # noqa: BLE001
            pass

    def _load_state(self) -> StudioPersistedState:
        if self.state_path.exists():
            try:
                return StudioPersistedState.model_validate_json(
                    self.state_path.read_text(encoding="utf-8")
                )
            except Exception:  # noqa: BLE001
                pass
        return StudioPersistedState()

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            self.state.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    def _bootstrap_default_workspaces(self) -> None:
        changed = False
        if not self.state.workspaces:
            entry = WorkspaceEntry(name=self.base_dir.name, path=str(self.base_dir))
            self.state.workspaces.append(entry)
            self.state.active_workspace_id = entry.id
            changed = True
        if self.state.active_workspace_id is None and self.state.workspaces:
            self.state.active_workspace_id = self.state.workspaces[0].id
            changed = True
        if changed:
            self._save_state()

    # ------------------------------------------------------------------
    # Workspace CRUD (deleting a workspace never deletes files on disk!)
    # ------------------------------------------------------------------
    def list_workspaces(self) -> list[dict[str, Any]]:
        return [w.to_public_dict() for w in self.state.workspaces]

    def get_workspace(self, workspace_id: str | None) -> WorkspaceEntry | None:
        if not workspace_id:
            return None
        return next((w for w in self.state.workspaces if w.id == workspace_id), None)

    def active_workspace(self) -> WorkspaceEntry | None:
        ws = self.get_workspace(self.state.active_workspace_id)
        if ws is None and self.state.workspaces:
            ws = self.state.workspaces[0]
            self.state.active_workspace_id = ws.id
            self._save_state()
        return ws

    def add_workspace(self, raw_path: str, name: str | None = None, create_if_missing: bool = False) -> WorkspaceEntry:
        candidate = Path(raw_path).expanduser().resolve()
        if not candidate.exists():
            if create_if_missing:
                candidate.mkdir(parents=True, exist_ok=True)
            else:
                raise FileNotFoundError(f"Thư mục không tồn tại: {candidate}")
        if not candidate.is_dir():
            raise NotADirectoryError(f"Đường dẫn không phải thư mục: {candidate}")

        # Reuse existing entry if path matches (just like DeepSeek Harness!)
        for existing in self.state.workspaces:
            if Path(existing.path).resolve() == candidate:
                self.state.active_workspace_id = existing.id
                self._save_state()
                return existing

        entry = WorkspaceEntry(
            name=(name or candidate.name or "workspace").strip(),
            path=str(candidate),
        )
        self.state.workspaces.insert(0, entry)
        self.state.active_workspace_id = entry.id
        self._save_state()
        return entry

    def update_workspace(
        self, workspace_id: str, *, name: str | None = None, path: str | None = None, set_active: bool = False
    ) -> WorkspaceEntry:
        ws = self.get_workspace(workspace_id)
        if ws is None:
            raise KeyError("Không tìm thấy workspace.")
        if path is not None:
            p = Path(path).expanduser().resolve()
            if not p.is_dir():
                raise FileNotFoundError(f"Thư mục không tồn tại hoặc không hợp lệ: {p}")
            ws.path = str(p)
        if name is not None and name.strip():
            ws.name = name.strip()
        if set_active:
            self.state.active_workspace_id = ws.id
        self._save_state()
        return ws

    def remove_workspace(self, workspace_id: str) -> None:
        self.state.workspaces = [w for w in self.state.workspaces if w.id != workspace_id]
        if self.state.active_workspace_id == workspace_id:
            self.state.active_workspace_id = (
                self.state.workspaces[0].id if self.state.workspaces else None
            )
        self._save_state()

    def set_plugin_enabled(self, plugin_id: str, enabled: bool) -> None:
        disabled = set(self.state.disabled_plugins)
        if enabled:
            disabled.discard(plugin_id)
        else:
            disabled.add(plugin_id)
        self.state.disabled_plugins = sorted(disabled)
        self._save_state()

    def set_permission_mode(self, mode: str) -> str:
        if mode not in ("auto", "ask_dangerous", "ask_all"):
            raise ValueError(f"Unsupported permission_mode: {mode}")
        self.state.permission_mode = mode
        self._save_state()
        return mode

    # ------------------------------------------------------------------
    # Hot-Reloadable Settings & Masked API Key Management
    # ------------------------------------------------------------------
    def public_settings(self) -> dict[str, Any]:
        keys_status: dict[str, dict[str, Any]] = {}
        for provider, env_name in PROVIDER_ENV_KEYS.items():
            val = os.getenv(env_name, "").strip()
            keys_status[provider] = {
                "env_var": env_name,
                "configured": bool(val),
                "masked": f"••••{val[-4:]}" if len(val) >= 6 else ("••••" if val else ""),
            }
        return {
            "roles": self.config.roles.model_dump(),
            "harness": self.config.harness.model_dump(),
            "rubric": self.config.rubric.model_dump(),
            "loop": self.config.loop.model_dump(),
            "sandbox": {
                "allow_shell": self.config.sandbox.allow_shell,
                "scrub_secret_env_vars": self.config.sandbox.scrub_secret_env_vars,
                "command_timeout_sec": self.config.sandbox.command_timeout_sec,
                "use_docker_sandbox": self.config.sandbox.use_docker_sandbox,
                "docker_image": self.config.sandbox.docker_image,
                "docker_network_disabled": self.config.sandbox.docker_network_disabled,
                "docker_memory_limit": self.config.sandbox.docker_memory_limit,
                "docker_cpu_limit": self.config.sandbox.docker_cpu_limit,
                "docker_available": is_docker_available(),
                "use_os_sandbox": self.config.sandbox.use_os_sandbox,
                "os_sandbox_block_network": self.config.sandbox.os_sandbox_block_network,
                "os_sandbox_backend": detect_os_sandbox_backend(),
            },
            "hooks": [h.model_dump() for h in self.config.hooks],
            "mcp_servers": [m.model_dump() for m in self.config.mcp_servers],
            "api_keys": keys_status,
            "secret_storage_backend": active_secret_backend(),
            "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            "openai_base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        }

    def apply_settings_update(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Update live config + encrypted API keys cleanly without restarting server."""
        api_keys = payload.get("api_keys") or {}
        if isinstance(api_keys, dict):
            for provider, raw_key in api_keys.items():
                env_name = PROVIDER_ENV_KEYS.get(provider)
                if not env_name or raw_key is None:
                    continue
                cleaned = str(raw_key).strip()
                if cleaned == "__CLEAR__":
                    os.environ.pop(env_name, None)
                    self._upsert_secret(env_name, None)
                elif cleaned:
                    os.environ[env_name] = cleaned
                    self._upsert_secret(env_name, cleaned)

        if "ollama_base_url" in payload and str(payload["ollama_base_url"]).strip():
            url = _normalize_base_url(str(payload["ollama_base_url"]))
            os.environ["OLLAMA_BASE_URL"] = url
            self._upsert_dotenv("OLLAMA_BASE_URL", url)

        if "openai_base_url" in payload and str(payload["openai_base_url"]).strip():
            url = _normalize_base_url(str(payload["openai_base_url"]))
            os.environ["OPENAI_BASE_URL"] = url
            self._upsert_dotenv("OPENAI_BASE_URL", url)

        if isinstance(payload.get("roles"), dict):
            for role_name in ("planner", "initializer", "generator", "evaluator"):
                if role_name in payload["roles"]:
                    rcfg = RoleModelConfig.model_validate(payload["roles"][role_name])
                    setattr(self.config.roles, role_name, rcfg)

        if isinstance(payload.get("harness"), dict):
            merged_h = {**self.config.harness.model_dump(), **payload["harness"]}
            self.config.harness = self.config.harness.__class__.model_validate(merged_h)

        if isinstance(payload.get("rubric"), dict):
            merged_r = {**self.config.rubric.model_dump(), **payload["rubric"]}
            self.config.rubric = self.config.rubric.__class__.model_validate(merged_r)

        if isinstance(payload.get("loop"), dict):
            merged_l = {**self.config.loop.model_dump(), **payload["loop"]}
            self.config.loop = self.config.loop.__class__.model_validate(merged_l)

        if isinstance(payload.get("sandbox"), dict):
            merged_s = {**self.config.sandbox.model_dump(), **payload["sandbox"]}
            self.config.sandbox = self.config.sandbox.__class__.model_validate(merged_s)

        if "permission_mode" in payload and str(payload["permission_mode"]).strip() in (
            "auto",
            "ask_dangerous",
            "ask_all",
        ):
            self.state.permission_mode = str(payload["permission_mode"]).strip()

        self.state.config_overrides = {
            "roles": self.config.roles.model_dump(),
            "harness": self.config.harness.model_dump(),
            "rubric": self.config.rubric.model_dump(),
            "loop": self.config.loop.model_dump(),
            "sandbox": self.config.sandbox.model_dump(),
        }
        self._save_state()

        return self.public_settings()

    def _upsert_dotenv(self, key: str, value: str | None) -> None:
        lines: list[str] = []
        if self.env_path.exists():
            lines = self.env_path.read_text(encoding="utf-8").splitlines()
        pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
        found = False
        new_lines: list[str] = []
        for line in lines:
            if pattern.match(line):
                found = True
                if value is not None:
                    new_lines.append(f"{key}={value}")
            else:
                new_lines.append(line)
        if not found and value is not None:
            new_lines.append(f"{key}={value}")
        self.env_path.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")


def _normalize_base_url(raw: str) -> str:
    """Trim whitespace/trailing slashes and prepend https:// (or http:// for localhost) if missing."""
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        return ""
    if not cleaned.startswith(("http://", "https://")):
        low = cleaned.lower()
        scheme = "http://" if low.startswith(("localhost", "127.0.0.1", "0.0.0.0", "[::1]")) else "https://"
        cleaned = f"{scheme}{cleaned}"
    return cleaned
