"""Tests for Caltra v0.5.0 frontier capabilities across all 5 upgrade phases."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from harness.acp.server import ACPServer
from harness.config import HarnessConfig, SandboxConfig
from harness.core.approvals import ApprovalGate
from harness.llm.anthropic import AnthropicProvider
from harness.llm.mock import ScriptedMockProvider
from harness.llm.openai_compat import OpenAICompatibleProvider
from harness.memory.chat_db import ChatThreadStore, capture_workspace_snapshot
from harness.schemas import ChatMessage, TokenUsage, ToolCall
from harness.session.events import estimate_cost_usd
from harness.tools.base import SandboxViolationError, ToolRegistry
from harness.tools.code_intel import register_code_intel_tools
from harness.tools.github_tools import register_github_tools
from harness.tools.shell import build_docker_command, execute_guarded_command
from harness.tools.web_tools import register_web_tools, validate_public_url
from harness.web.registry import StudioRegistry
from harness.web.server import create_app


# ---------------------------------------------------------------------------
# Phase 1: Prompt Caching Pricing, Breakpoints & Live SSE Provider Streaming
# ---------------------------------------------------------------------------
def test_prompt_caching_discount_and_anthropic_multi_turn_breakpoint() -> None:
    uncached_cost = estimate_cost_usd(
        "claude-sonnet-4-6",
        TokenUsage(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=0),
    )
    cached_cost = estimate_cost_usd(
        "claude-sonnet-4-6",
        TokenUsage(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=900_000),
    )
    assert uncached_cost == pytest.approx(3.0, rel=1e-4)
    # 100k uncached ($0.30) + 900k cached at 10% ($0.27) = $0.57
    assert cached_cost == pytest.approx(0.57, rel=1e-4)

    msgs = [
        ChatMessage(role="user", content="Turn 1 question"),
        ChatMessage(role="assistant", content="Turn 1 answer"),
        ChatMessage(role="user", content="Turn 2 follow-up"),
    ]
    converted = AnthropicProvider._convert_messages(msgs)
    # Second-to-last message gets ephemeral cache breakpoint
    assert converted[-2]["content"][-1]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_openai_compat_generate_stream_emits_deltas_and_tool_calls(monkeypatch) -> None:
    sse_lines = [
        'data: {"model":"qwen-test","choices":[{"delta":{"reasoning_content":"Think step 1 "},"finish_reason":null}]}',
        'data: {"model":"qwen-test","choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}',
        'data: {"model":"qwen-test","choices":[{"delta":{"content":"world!"},"finish_reason":null}]}',
        'data: {"model":"qwen-test","choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc_1","function":{"name":"read_file","arguments":"{\\"path\\":"}}]},"finish_reason":null}]}',
        'data: {"model":"qwen-test","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"a.py\\"}"}}]},"finish_reason":"tool_calls"}]}',
        'data: {"model":"qwen-test","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":80}}}',
        "data: [DONE]",
    ]

    class _FakeStreamResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in sse_lines:
                yield ln

    def _fake_stream(self, method, url, **kwargs):
        return _FakeStreamResp()

    monkeypatch.setattr(httpx.AsyncClient, "stream", _fake_stream)

    provider = OpenAICompatibleProvider(model="qwen-test", api_key="sk-test", base_url="https://example.com/v1")
    text_deltas: list[str] = []
    think_deltas: list[str] = []
    resp = await provider.generate_stream(
        system_prompt="sys",
        messages=[ChatMessage(role="user", content="hi")],
        on_text_delta=text_deltas.append,
        on_thinking_delta=think_deltas.append,
    )
    assert think_deltas == ["Think step 1 "]
    assert text_deltas == ["Hello ", "world!"]
    assert resp.content == "Hello world!"
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "a.py"}
    assert resp.usage.cached_input_tokens == 80


# ---------------------------------------------------------------------------
# Phase 2: SQLite Multi-Thread Chat Store, FTS Search & File Snapshot Rewind
# ---------------------------------------------------------------------------
def test_sqlite_multithread_fts_and_rewind_restores_files(tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "app.py").write_text("v = 1\n", encoding="utf-8")

    store = ChatThreadStore(ws)
    t1 = store.create_thread("Fix Auth Bug")
    t2 = store.create_thread("Build Dashboard")

    snap1 = capture_workspace_snapshot(ws)
    (ws / "app.py").write_text("v = 2\n", encoding="utf-8")
    (ws / "extra_created.py").write_text("new_file = True\n", encoding="utf-8")

    store.append_turn(
        t1["id"],
        user_text="Refactor OAuth token refresh",
        assistant_text="Updated app.py and added extra_created.py",
        messages=[ChatMessage(role="user", content="Refactor OAuth token refresh")],
        ui_events=[{"event": "user_turn", "data": {"text": "Refactor OAuth token refresh"}}],
        pre_snapshot=snap1,
    )
    store.append_turn(
        t2["id"],
        user_text="Create CSS tokens for charts",
        assistant_text="Styled charts cleanly.",
        messages=[ChatMessage(role="user", content="Create CSS tokens for charts")],
        ui_events=[],
        pre_snapshot=capture_workspace_snapshot(ws),
    )

    # Full-text search narrows to OAuth thread
    hits = store.list_threads(query="OAuth")
    assert [h["id"] for h in hits] == [t1["id"]]

    # Rewind restores app.py back to v=1 and deletes extra_created.py
    rewound = store.rewind_thread(t1["id"], 1)
    assert rewound["rewound_to_turn"] == 1
    assert (ws / "app.py").read_text(encoding="utf-8") == "v = 1\n"
    assert not (ws / "extra_created.py").exists()

    # Verify HTTP routes for multi-thread & rewind
    app = create_app(base_dir=tmp_path)
    client = TestClient(app)
    ws_id = client.post("/api/workspaces", json={"path": str(ws), "name": "Proj"}).json()["id"]
    thr_list = client.get(f"/api/workspaces/{ws_id}/threads", params={"q": "charts"}).json()["threads"]
    assert len(thr_list) == 1
    assert thr_list[0]["id"] == t2["id"]


# ---------------------------------------------------------------------------
# Phase 3: Optional Docker Container Sandbox
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_docker_sandbox_command_builder_and_persisted_toggle(tmp_path: Path, monkeypatch) -> None:
    cfg = SandboxConfig(
        use_docker_sandbox=True,
        docker_image="python:3.12-slim",
        docker_network_disabled=True,
        docker_memory_limit="512m",
        docker_cpu_limit="1.5",
    )
    cmd_args = build_docker_command("pytest -q", tmp_path, cfg)
    assert cmd_args[:4] == ["docker", "run", "--rm", "--init"]
    assert "--network=none" in cmd_args
    assert "python:3.12-slim" in cmd_args
    assert cmd_args[-3:] == ["sh", "-lc", "pytest -q"]

    # Missing docker binary raises explicit SandboxViolationError
    monkeypatch.setattr("harness.tools.shell.is_docker_available", lambda: False)
    with pytest.raises(SandboxViolationError):
        await execute_guarded_command("echo hi", tmp_path, cfg)

    # StudioRegistry persists sandbox toggles across restart
    reg1 = StudioRegistry(tmp_path)
    reg1.apply_settings_update(
        {"sandbox": {"use_docker_sandbox": True, "docker_image": "node:22-alpine", "docker_network_disabled": False}}
    )
    reg2 = StudioRegistry(tmp_path)
    s2 = reg2.public_settings()["sandbox"]
    assert s2["use_docker_sandbox"] is True
    assert s2["docker_image"] == "node:22-alpine"
    assert s2["docker_network_disabled"] is False


# ---------------------------------------------------------------------------
# Phase 4: AST Code Intelligence & Persistent WebSocket Terminal
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_code_intelligence_diagnostics_and_symbol_search(tmp_path: Path) -> None:
    (tmp_path / "good.py").write_text("class Ledger:\n    def credit(self, x):\n        return x\n", encoding="utf-8")
    (tmp_path / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")

    reg = ToolRegistry()
    register_code_intel_tools(reg, tmp_path, SandboxConfig(allow_shell=False))

    diag_res = await reg.execute(ToolCall(id="d1", name="run_diagnostics", arguments={"path": "."}))
    assert not diag_res.is_error
    assert "broken.py:1:" in diag_res.output
    assert "SyntaxError" in diag_res.output

    sym_res = await reg.execute(ToolCall(id="s1", name="find_symbol", arguments={"symbol": "Ledger"}))
    assert not sym_res.is_error
    assert "good.py:1: [DEF] class Ledger:" in sym_res.output


def test_websocket_terminal_interactive_session(tmp_path: Path) -> None:
    ws_dir = tmp_path / "term_ws"
    ws_dir.mkdir()
    app = create_app(base_dir=tmp_path)
    client = TestClient(app)
    ws_id = client.post("/api/workspaces", json={"path": str(ws_dir), "name": "TermWS"}).json()["id"]

    with client.websocket_connect(f"/ws/workspaces/{ws_id}/terminal") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        ws.send_json({"type": "input", "command": "echo CALTRA_WS_OK"})
        collected = ""
        for _ in range(15):
            msg = ws.receive_json()
            if msg.get("type") == "output":
                collected += msg.get("data", "")
                if "CALTRA_WS_OK" in collected:
                    break
        assert "CALTRA_WS_OK" in collected


# ---------------------------------------------------------------------------
# Phase 5: Web SSRF Protection, GitHub PR Gate & Headless ACP JSON-RPC Server
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_web_tools_ssrf_guard_github_pr_gate_and_acp_server(tmp_path: Path, monkeypatch) -> None:
    for bad in ("http://localhost:3080", "http://127.0.0.1:8000", "http://169.254.169.254/latest", "file:///etc/passwd"):
        with pytest.raises(SandboxViolationError):
            validate_public_url(bad)

    assert validate_public_url("https://example.com/docs") == "https://example.com/docs"

    reg = ToolRegistry()
    register_web_tools(reg)
    blocked = await reg.execute(ToolCall(id="w1", name="web_fetch", arguments={"url": "http://127.0.0.1:80"}))
    assert "SSRF_BLOCKED" in blocked.output

    # GitHub PR creation requires ApprovalGate under ask_dangerous
    gate = ApprovalGate(mode="ask_dangerous")
    assert gate.needs_approval("github_create_pr") is True
    assert gate.needs_approval("github_pr_status") is False

    gh_reg = ToolRegistry()
    register_github_tools(gh_reg, tmp_path, SandboxConfig())
    monkeypatch.setattr("shutil.which", lambda name: None if name == "gh" else name)
    gh_res = await gh_reg.execute(ToolCall(id="g1", name="github_pr_status", arguments={}))
    assert "not installed" in gh_res.output

    # ACP JSON-RPC server round-trip
    cfg = HarnessConfig().with_single_provider("mock", "mock-acp")
    notifications: list[dict[str, Any]] = []
    acp = ACPServer(tmp_path / "acp_ws", cfg, provider=ScriptedMockProvider(), notify_cb=notifications.append)

    init_resp = await acp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp["result"]["serverInfo"]["name"] == "caltra-acp"
    assert init_resp["result"]["serverInfo"]["version"] == "0.6.0"

    sess_resp = await acp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"title": "IDE"}})
    sid = sess_resp["result"]["id"]

    prompt_resp = await acp.handle_message(
        {"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": sid, "prompt": "Inspect files"}}
    )
    assert prompt_resp["result"]["sessionId"] == sid
    assert prompt_resp["result"]["turnIndex"] == 1
    assert any(n["method"] == "session/update" for n in notifications)

    rewind_resp = await acp.handle_message(
        {"jsonrpc": "2.0", "id": 4, "method": "session/rewind", "params": {"sessionId": sid, "turnIndex": 1}}
    )
    assert rewind_resp["result"]["rewoundToTurn"] == 1
