"""Tests for Caltra v0.4.1 polish: persisted settings/.env, chat history, resolved gates & updates."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from harness.config import HarnessConfig
from harness.web.registry import StudioRegistry
from harness.web.server import LiveRunHub, _is_newer_version, create_app


def test_registry_persists_settings_roles_rubric_and_env_across_restarts(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-initial-0000")

    reg1 = StudioRegistry(tmp_path)
    updated = reg1.apply_settings_update(
        {
            "api_keys": {"gemini": "AIza-persisted-key-1234"},
            "permission_mode": "ask_all",
            "roles": {
                "generator": {
                    "provider": "gemini",
                    "model": "gemini-2.5-pro",
                    "temperature": 0.15,
                    "thinking_budget_tokens": 1024,
                }
            },
            "harness": {"negotiate_sprint_contracts": False},
            "rubric": {"min_product_depth_and_ux": 8.5},
        }
    )
    assert updated["roles"]["generator"]["provider"] == "gemini"
    assert updated["api_keys"]["gemini"]["configured"] is True

    # Simulate process restart where GEMINI_API_KEY is no longer in parent env
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reg2 = StudioRegistry(tmp_path)
    pub = reg2.public_settings()
    assert reg2.state.permission_mode == "ask_all"
    assert pub["roles"]["generator"]["provider"] == "gemini"
    assert pub["roles"]["generator"]["model"] == "gemini-2.5-pro"
    assert pub["harness"]["negotiate_sprint_contracts"] is False
    assert pub["rubric"]["min_product_depth_and_ux"] == 8.5
    assert pub["api_keys"]["gemini"]["configured"] is True
    assert pub["api_keys"]["gemini"]["masked"] == "••••1234"


def test_chat_history_persists_across_app_restarts_and_clears(tmp_path: Path) -> None:
    ws_dir = tmp_path / "chat_ws"
    ws_dir.mkdir()
    cfg = HarnessConfig().with_single_provider("mock", "mock-chat")

    app1 = create_app(base_dir=tmp_path, default_config=cfg)
    c1 = TestClient(app1)
    ws_id = c1.post("/api/workspaces", json={"path": str(ws_dir), "name": "ChatWS"}).json()["id"]

    start_res = c1.post(
        "/api/runs/start",
        json={"workspace_id": ws_id, "mode": "chat", "goal": "Inspect this workspace", "permission_mode": "auto"},
    )
    assert start_res.status_code == 200

    deadline = time.time() + 5.0
    while time.time() < deadline:
        evts = c1.get("/api/runs/events").json()["events"]
        if any(e["event"] == "run_complete" for e in evts):
            break
        time.sleep(0.05)

    assert (ws_dir / ".harness" / "chat_history.json").is_file()

    # Fresh app instance simulating restart
    app2 = create_app(base_dir=tmp_path, default_config=cfg)
    c2 = TestClient(app2)
    restored = c2.get(f"/api/workspaces/{ws_id}/chat")
    assert restored.status_code == 200
    body = restored.json()
    assert body["message_count"] >= 2
    evt_names = [e["event"] for e in body["events"]]
    assert "user_turn" in evt_names
    assert "assistant_reply" in evt_names

    # Clearing chat removes persisted file
    clr = c2.post(f"/api/runs/clear?workspace_id={ws_id}&clear_chat=true")
    assert clr.status_code == 200
    assert not (ws_dir / ".harness" / "chat_history.json").exists()


def test_hub_marks_replayed_gates_resolved() -> None:
    hub = LiveRunHub()
    hub.publish("approval_required", {"id": "apr_1", "role": "chat", "tool": "write_file", "arguments": {}})
    hub.publish("user_question_required", {"id": "q_1", "question": "Pick one", "options": ["A", "B"]})

    hub.mark_gate_resolved("approval_required", "apr_1", {"decision": "allow_session", "note": ""})
    hub.mark_gate_resolved("user_question_required", "q_1", {"answer": "A"})

    apr_evt = [e for e in hub.events_history if e["event"] == "approval_required"][0]
    q_evt = [e for e in hub.events_history if e["event"] == "user_question_required"][0]
    assert apr_evt["data"]["resolved"] is True
    assert apr_evt["data"]["decision"] == "allow_session"
    assert q_evt["data"]["resolved"] is True
    assert q_evt["data"]["answer"] == "A"


def test_semver_comparison_and_update_endpoint(tmp_path: Path) -> None:
    assert _is_newer_version("0.4.4", "0.4.3") is True
    assert _is_newer_version("v0.5.0", "0.4.3") is True
    assert _is_newer_version("0.4.3", "0.4.3") is False
    assert _is_newer_version("0.3.9", "0.4.3") is False

    app = create_app(base_dir=tmp_path)
    client = TestClient(app)

    html = client.get("/").text
    assert "btn-quick-demo" not in html
    assert 'data-mode="demo"' not in html

    state = client.get("/api/state").json()
    assert state["version"] == "0.4.3"
    assert all(c["mode"] != "demo" for c in state["slash_commands"])

    bad_demo = client.post("/api/runs/start", json={"mode": "demo", "goal": "anything"})
    assert bad_demo.status_code == 400

    upd = client.get("/api/updates/check")
    assert upd.status_code == 200
    assert upd.json()["current_version"] == "0.4.3"
