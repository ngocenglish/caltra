"""Bundle the Python Harness Studio backend into a standalone binary via PyInstaller."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    static_src = repo_root / "src" / "harness" / "web" / "static"
    out_dir = repo_root / "apps" / "desktop" / "resources" / "backend"
    dist_tmp = repo_root / "build" / "pyinstaller_dist"
    work_tmp = repo_root / "build" / "pyinstaller_work"

    sep = ";" if os.name == "nt" else ":"
    add_static = f"{static_src}{sep}harness/web/static"
    extra_datas: list[str] = ["--add-data", add_static]
    for doc_name in ("LICENSE", "THIRD_PARTY_LICENSES.md"):
        doc_path = repo_root / doc_name
        if doc_path.is_file():
            extra_datas.extend(["--add-data", f"{doc_path}{sep}harness/licenses"])

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        "harness-backend",
        "--distpath",
        str(dist_tmp),
        "--workpath",
        str(work_tmp),
        "--specpath",
        str(work_tmp),
        "--paths",
        str(repo_root / "src"),
        *extra_datas,
        "--collect-submodules",
        "uvicorn",
        "--collect-submodules",
        "fastapi",
        "--collect-submodules",
        "starlette",
        "--collect-submodules",
        "harness",
        "--hidden-import",
        "harness.web.server",
        "--hidden-import",
        "harness.orchestrator",
        "--hidden-import",
        "harness.plugins.manager",
        "--hidden-import",
        "harness.core.approvals",
        "--hidden-import",
        "harness.agents.chat_agent",
        "--hidden-import",
        "httpx",
        "--hidden-import",
        "pydantic",
        str(repo_root / "src" / "harness" / "desktop_backend.py"),
    ]
    if os.name == "nt":
        cmd.append("--noconsole")

    print("Running PyInstaller:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(repo_root), check=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exe_name = "harness-backend.exe" if os.name == "nt" else "harness-backend"
    built = dist_tmp / exe_name
    if not built.exists():
        raise FileNotFoundError(f"Expected PyInstaller binary at {built}")
    dest = out_dir / exe_name
    shutil.copy2(built, dest)
    if os.name != "nt":
        dest.chmod(0o755)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"[OK] Bundled backend binary: {dest} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
