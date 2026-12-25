"""
Standalone PyInstaller entrypoint for the embedded Harness Studio Desktop backend.
Spawned by the Electron Desktop shell on a loopback ephemeral port; stores user data
in `--data-dir` (OS app data directory, never inside read-only Program Files / .app bundle).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

from harness.web.server import create_app


def _ensure_valid_stdio(data_dir: Path) -> None:
    """Prevent Uvicorn/logging crashes when launched by PyInstaller --noconsole on Windows."""
    if sys.stdout is None or sys.stderr is None:
        log_path = data_dir / "backend.log"
        log_handle = log_path.open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_handle
        if sys.stderr is None:
            sys.stderr = log_handle


def _default_data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.getenv("APPDATA") or Path.home() / "AppData" / "Roaming")
        return base / "Caltra"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Caltra"
    return Path.home() / ".local" / "share" / "caltra"


def main() -> None:
    parser = argparse.ArgumentParser(description="Caltra Desktop Backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3080)
    parser.add_argument("--data-dir", default=str(_default_data_dir()))
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    _ensure_valid_stdio(data_dir)
    app = create_app(base_dir=data_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_config=None, access_log=False)


if __name__ == "__main__":
    main()
