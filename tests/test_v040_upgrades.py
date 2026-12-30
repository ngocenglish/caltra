"""Tests for Caltra v0.4.0 upgrades: ApprovalGate, Interactive Chat, Multimodal, Diff, Terminal & Plugins."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from harness.agents.chat_agent import run_interactive_chat_turn
from harness.config import HarnessConfig
from harness.core.approvals import ApprovalGate
from harness.llm.anthropic import AnthropicProvider
from harness.llm.gemini import GeminiProvider
from harness.llm.mock import ScriptedMockProvider
from harness.llm.openai_compat import OpenAICompatibleProvider
from harness.schemas import Attachment, ChatMessage
from harness.web.server import create_app


@pytest.mark.asyncio
async def test_approval_gate_decisions_and_questions() -> None:
    events: list[tuple[str, dict]] = []
    gate = ApprovalGate(mode="ask_dangerous", on_event=lambda e, d: events.append((e, d)))

    assert gate.needs_approval("read_file") is False
    assert gate.needs_approval("write_file") is True
    assert gate.needs_approval("run_command") is True

    async def _trigger_approval() -> tuple[bool, str]:
        return await gate.request_approval("chat", "write_file", {"path": "a.py"})

    task = asyncio.create_task(_trigger_approval())
    await asyncio.sleep(0.02)
    apr_evt = [d for e, d in events if e == "approval_required"][0]
    assert gate.resolve_approval(apr_evt["id"], "allow_session") is True
    approved, _ = await task
    assert approved is True
    # Allowed for session now
    assert gate.needs_approval("write_file") is False

    # Test ask_user question resolution
    async def _ask() -> str:
        return await gate.ask_user("Which DB?", ["SQLite", "Postgres"])

    q_task = asyncio.create_task(_ask())
    await asyncio.sleep(0.02)
    q_evt = [d for e, d in events if e == "user_question_required"][0]
    assert gate.resolve_question(q_evt["id"], "SQLite") is True
    assert await q_task == "SQLite"


def test_multimodal_conversion_across_providers() -> None:
    att_img = Attachment(
        name="ui.png",
        media_type="image/png",
        data_base64="iVBORw0KGgo=",
    )
    att_txt = Attachment(
        name="notes.txt",
        media_type="text/plain",
        text_content="check header spacing",
    )
    msgs = [
        ChatMessage(role="user", content="Inspect this", attachments=[att_img, att_txt]),
    ]

    # Anthropic
    ant_msgs = AnthropicProvider._convert_messages(msgs)
    assert len(ant_msgs) == 1
    ant_blocks = ant_msgs[0]["content"]
    assert any(b.get("type") == "image" and b["source"]["data"] == "iVBORw0KGgo=" for b in ant_blocks)
    assert any(b.get("type") == "text" and "check header spacing" in b.get("text", "") for b in ant_blocks)

    # Gemini
    gem_msgs = GeminiProvider._convert_messages(msgs)
    assert len(gem_msgs) == 1
    gem_parts = gem_msgs[0]["parts"]
    assert any(p.get("inlineData", {}).get("data") == "iVBORw0KGgo=" for p in gem_parts)
    assert any("check header spacing" in p.get("text", "") for p in gem_parts)

    # OpenAI compat
    oai_msgs = OpenAICompatibleProvider._convert_messages("sys", msgs)
    user_oai = [m for m in oai_msgs if m["role"] == "user"][0]
    assert isinstance(user_oai["content"], list)
    assert any(
        b.get("type") == "image_url" and "data:image/png;base64,iVBORw0KGgo=" in b["image_url"]["url"]
        for b in user_oai["content"]
    )
    assert any(b.get("type") == "text" and "check header spacing" in b.get("text", "") for b in user_oai["content"])


@pytest.mark.asyncio
async def test_interactive_chat_turn_multiturn_and_attachments(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    cfg = HarnessConfig().with_single_provider("mock", "mock-chat")
    mock = ScriptedMockProvider()

    att = Attachment(name="mock.png", media_type="image/png", data_base64="AAAA")
    history, res1 = await run_interactive_chat_turn(
        message="Inspect files please",
        attachments=[att],
        conversation_history=None,
        workspace_root=tmp_path,
        provider=mock,
        cfg=cfg,
        logs_dir=tmp_path / ".harness" / "logs",
        screenshots_dir=tmp_path / ".harness" / "screenshots",
    )
    assert res1.stopped_reason == "end_turn_without_submission"
    assert "đã nhận 1 tệp đính kèm" in res1.final_text
    assert any(
        tr.name == "list_dir" and "app.py" in tr.output
        for m in history
        for tr in m.tool_results
    )

    # Follow-up turn preserves prior history
    history2, res2 = await run_interactive_chat_turn(
        message="Follow up question",
        conversation_history=history,
        workspace_root=tmp_path,
        provider=mock,
        cfg=cfg,
        logs_dir=tmp_path / ".harness" / "logs",
        screenshots_dir=tmp_path / ".harness" / "screenshots",
    )
    assert res2.stopped_reason == "end_turn_without_submission"
    assert len(history2) > len(history)


def test_web_diff_terminal_and_plugins_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-top-secret-terminal-1234")
    project = tmp_path / "git_proj"
    project.mkdir()
    subprocess.run(["git", "init"], cwd=str(project), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@caltra.local"], cwd=str(project), check=True)
    subprocess.run(["git", "config", "user.name", "Caltra"], cwd=str(project), check=True)
    (project / "main.py").write_text("a = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(project), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(project), check=True, capture_output=True)

    # Modify tracked file and add untracked file
    (project / "main.py").write_text("a = 1\nb = 2\n", encoding="utf-8")
    (project / "new_mod.py").write_text("def hi():\n    return 'caltra'\n", encoding="utf-8")

    cfg = HarnessConfig().with_single_provider("mock", "mock-chat")
    app = create_app(base_dir=tmp_path, default_config=cfg)
    client = TestClient(app)

    state = client.get("/api/state").json()
    assert state["version"] >= "0.4.0"
    assert any(c["mode"] == "chat" for c in state["slash_commands"])

    ws_id = client.post("/api/workspaces", json={"path": str(project), "name": "GitProj"}).json()["id"]

    # 1. Diff endpoint
    diff_res = client.get(f"/api/workspaces/{ws_id}/diff")
    assert diff_res.status_code == 200
    diff = diff_res.json()
    assert diff["has_git"] is True
    assert diff["summary"]["files"] == 2
    assert diff["summary"]["added"] >= 3
    paths = {f["path"] for f in diff["files"]}
    assert {"main.py", "new_mod.py"}.issubset(paths)

    # 2. Embedded terminal scrubs secret env vars
    term_res = client.post(
        f"/api/workspaces/{ws_id}/terminal/exec",
        json={"command": f'"{sys.executable}" -c "import os; print(os.getenv(\'ANTHROPIC_API_KEY\', \'SCRUBBED\'))"'},
    )
    assert term_res.status_code == 200
    term_body = term_res.json()
    assert term_body["exit_code"] == 0
    assert "sk-ant-top-secret-terminal-1234" not in term_body["output"]
    assert "SCRUBBED" in term_body["output"]

    # 3. Plugins list, toggle, create, delete
    plug_list = client.get(f"/api/workspaces/{ws_id}/plugins").json()["plugins"]
    assert any(p["id"] == "git-inspector" and p["enabled"] is True for p in plug_list)

    toggled = client.post(
        f"/api/workspaces/{ws_id}/plugins/git-inspector/toggle",
        json={"enabled": False},
    ).json()["plugins"]
    assert any(p["id"] == "git-inspector" and p["enabled"] is False for p in toggled)

    created = client.post(
        f"/api/workspaces/{ws_id}/plugins",
        json={
            "id": "custom-checker",
            "name": "Custom Checker",
            "description": "Custom v0.4.0 plugin",
            "system_prompt_addon": "Always check custom rules.",
        },
    )
    assert created.status_code == 200
    plug_list2 = client.get(f"/api/workspaces/{ws_id}/plugins").json()["plugins"]
    assert any(p["id"] == "custom-checker" and p["builtin"] is False for p in plug_list2)

    assert client.delete(f"/api/workspaces/{ws_id}/plugins/custom-checker").status_code == 200

    # 4. Interactive chat run via web API
    start_res = client.post(
        "/api/runs/start",
        json={
            "workspace_id": ws_id,
            "mode": "chat",
            "goal": "List workspace files",
            "permission_mode": "auto",
            "attachments": [{"name": "screen.png", "media_type": "image/png", "data_base64": "AAAA"}],
        },
    )
    assert start_res.status_code == 200

    deadline = time.time() + 5.0
    evts = []
    while time.time() < deadline:
        evts = client.get("/api/runs/events").json()["events"]
        if any(e["event"] == "run_complete" for e in evts):
            break
        time.sleep(0.05)

    evt_names = [e["event"] for e in evts]
    assert "user_turn" in evt_names
    assert "assistant_reply" in evt_names
    assert "run_complete" in evt_names
