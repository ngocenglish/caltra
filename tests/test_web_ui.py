"""Tests for the DeepSeek-Harness-inspired Web UI Studio FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from harness.web.server import create_app


def test_web_ui_serves_index_and_state_without_leaking_keys(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret-value-9999")
    app = create_app(base_dir=tmp_path)
    client = TestClient(app)

    html = client.get("/")
    assert html.status_code == 200
    assert "Caltra" in html.text
    assert client.get("/favicon.ico").status_code == 200
    assert client.get("/favicon.svg").status_code == 200

    bg_svg = client.get("/static/trong-dong-bg.svg")
    assert bg_svg.status_code == 200
    assert "svg" in bg_svg.headers.get("content-type", "").lower()
    assert "<svg" in bg_svg.text

    lic_res = client.get("/api/license")
    assert lic_res.status_code == 200
    lic = lic_res.json()
    assert lic["spdx"] == "MIT"
    assert "Permission is hereby granted, free of charge" in lic["license_text"]
    assert "Electron" in lic["third_party_text"]
    assert "FastAPI" in lic["third_party_text"]

    state_res = client.get("/api/state")
    assert state_res.status_code == 200
    body = state_res.json()
    assert body["active_workspace_id"] is not None
    assert len(body["slash_commands"]) >= 5
    # Secret API key must NEVER appear in plaintext!
    assert "sk-ant-super-secret-value-9999" not in state_res.text
    assert body["settings"]["api_keys"]["anthropic"]["configured"] is True
    assert body["settings"]["api_keys"]["anthropic"]["masked"] == "••••9999"


def test_workspace_crud_and_jailed_file_access(tmp_path: Path) -> None:
    project = tmp_path / "sample_app"
    project.mkdir()
    (project / "app.py").write_text("print('hello')\n", encoding="utf-8")

    app = create_app(base_dir=tmp_path)
    client = TestClient(app)

    added = client.post("/api/workspaces", json={"path": str(project), "name": "Sample App"})
    assert added.status_code == 200
    ws_id = added.json()["id"]

    # Valid workspace file read succeeds
    ok_file = client.get(f"/api/workspaces/{ws_id}/file", params={"path": "app.py"})
    assert ok_file.status_code == 200
    assert "hello" in ok_file.json()["content"]

    # Path traversal outside workspace is blocked (HTTP 403)
    bad_file = client.get(f"/api/workspaces/{ws_id}/file", params={"path": "../secret.txt"})
    assert bad_file.status_code == 403

    # Removing workspace keeps files safe on disk
    del_res = client.delete(f"/api/workspaces/{ws_id}")
    assert del_res.status_code == 200
    assert (project / "app.py").exists()


def test_rules_creator_mode_and_hot_reload_settings(tmp_path: Path) -> None:
    app = create_app(base_dir=tmp_path)
    client = TestClient(app)
    ws_id = client.get("/api/state").json()["active_workspace_id"]

    # Create a custom rule via Creator Mode API
    r_save = client.post(
        f"/api/workspaces/{ws_id}/rules",
        json={"filename": "ui-check.md", "content": "# UI Rule\nUse clear Vietnamese labels."},
    )
    assert r_save.status_code == 200
    rules_list = client.get(f"/api/workspaces/{ws_id}/rules").json()
    assert any(r["filename"] == "ui-check.md" for r in rules_list)

    # Hot-reload rubric floor & toggle without restart
    upd = client.post(
        "/api/settings",
        json={
            "harness": {"negotiate_sprint_contracts": False},
            "rubric": {"min_product_depth_and_ux": 8.0},
        },
    )
    assert upd.status_code == 200
    assert upd.json()["settings"]["harness"]["negotiate_sprint_contracts"] is False
    assert upd.json()["settings"]["rubric"]["min_product_depth_and_ux"] == 8.0

    # Delete rule
    assert client.delete(f"/api/workspaces/{ws_id}/rules/ui-check.md").status_code == 200


def test_skills_discovery_endpoint(tmp_path: Path) -> None:
    local_skill = tmp_path / ".agents" / "skills" / "demo-web-skill"
    local_skill.mkdir(parents=True)
    (local_skill / "SKILL.md").write_text(
        "---\nname: demo-web-skill\ndescription: Builds clean responsive React dashboards.\n---\n# Body\n",
        encoding="utf-8",
    )

    app = create_app(base_dir=tmp_path)
    client = TestClient(app)
    res = client.get("/api/skills", params={"q": "demo-web-skill"})
    assert res.status_code == 200
    data = res.json()
    assert data["total"] >= 1
    assert any(s["name"] == "demo-web-skill" for s in data["skills"])
