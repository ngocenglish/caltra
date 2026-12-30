"""Tests for Caltra v0.6.0 production desktop & frontier agent upgrades."""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from harness.config import HarnessConfig, SandboxConfig
from harness.core.approvals import ApprovalGate
from harness.llm.anthropic import AnthropicProvider
from harness.llm.base import LLMProvider, ToolSpec
from harness.llm.gemini import GeminiProvider
from harness.llm.openai_compat import OpenAICompatibleProvider
from harness.memory.auto_memory import AutoMemoryStore
from harness.schemas import Attachment, ChatMessage, LLMResponse, TokenUsage, ToolCall
from harness.tools.base import ToolRegistry
from harness.tools.code_intel import register_code_intel_tools
from harness.tools.shell import build_scrubbed_env
from harness.tools.subagent import register_subagent_tool
from harness.web.registry import StudioRegistry
from harness.web.secrets import (
    active_secret_backend,
    decrypt_secret,
    encrypt_secret,
    is_encrypted_secret,
)
from harness.web.server import create_app, extract_pdf_text_from_base64


class _WorktreeWorkerMockProvider(LLMProvider):
    """Deterministic mock provider: edits a target file on turn 1, summarizes on turn 2."""

    provider_name = "mock"
    model_name = "mock-worker"

    def __init__(self, target_file: str = "hello.txt", content: str = "updated-by-worker") -> None:
        self.target_file = target_file
        self.content = content

    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
    ) -> LLMResponse:
        # Check last user/tool message to decide whether write already happened
        last_user = ""
        has_tool_result = False
        for m in messages:
            if m.role == "user":
                last_user = m.content
            elif m.role == "tool":
                has_tool_result = True
        if not has_tool_result:
            fname = self.target_file
            if "file_b" in last_user:
                fname = "file_b.txt"
            elif "file_a" in last_user:
                fname = "file_a.txt"
            return LLMResponse(
                content="Writing file in worktree.",
                tool_calls=[
                    ToolCall(
                        id="tc_1",
                        name="write_file",
                        arguments={"path": fname, "content": f"{self.content}:{fname}\n"},
                    )
                ],
                usage=TokenUsage(input_tokens=10, output_tokens=10),
            )
        return LLMResponse(
            content=f"Completed task cleanly ({len(messages)} messages).",
            usage=TokenUsage(input_tokens=10, output_tokens=10),
        )


def test_encrypted_secrets_keychain_and_dpapi_and_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Electron safeStorage master key path (enc:v1:)
    monkeypatch.setenv("CALTRA_SECRET_KEY", "a" * 64)
    assert active_secret_backend() == "electron-keychain"
    token = encrypt_secret("sk-ant-top-secret-9999")
    assert token.startswith("enc:v1:")
    assert is_encrypted_secret(token) is True
    assert decrypt_secret(token) == "sk-ant-top-secret-9999"

    # Tamper detection
    bad_raw = bytearray(base64.b64decode(token[len("enc:v1:") :]))
    bad_raw[-1] ^= 0xFF
    tampered = "enc:v1:" + base64.b64encode(bytes(bad_raw)).decode("ascii")
    with pytest.raises(ValueError, match="integrity"):
        decrypt_secret(tampered)

    # CALTRA_SECRET_KEY must be stripped from child shell env
    scrubbed = build_scrubbed_env(SandboxConfig())
    assert "CALTRA_SECRET_KEY" not in scrubbed

    # 2. Windows DPAPI path when CALTRA_SECRET_KEY is absent
    monkeypatch.delenv("CALTRA_SECRET_KEY", raising=False)
    if os.name == "nt":
        assert active_secret_backend() == "windows-dpapi"
        dpapi_tok = encrypt_secret("AIza-win-dpapi-secret")
        assert dpapi_tok.startswith("dpapi:v1:")
        assert decrypt_secret(dpapi_tok) == "AIza-win-dpapi-secret"

    # 3. StudioRegistry auto-migrates plaintext .env API keys into encrypted secrets.json
    studio_dir = tmp_path / "studio"
    studio_dir.mkdir()
    (studio_dir / ".env").write_text(
        "OPENAI_API_KEY=sk-legacy-plaintext\nOPENAI_BASE_URL=https://llm.example.com/v1\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("CALTRA_SECRET_KEY", "b" * 64)

    reg = StudioRegistry(studio_dir)
    assert os.getenv("OPENAI_API_KEY") == "sk-legacy-plaintext"
    assert reg.secrets_path.is_file()
    secrets_json = reg.secrets_path.read_text(encoding="utf-8")
    assert "sk-legacy-plaintext" not in secrets_json
    assert "enc:v1:" in secrets_json

    env_after = (studio_dir / ".env").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY" not in env_after
    assert "OPENAI_BASE_URL=https://llm.example.com/v1" in env_after

    # Re-instantiate after clearing env -> restores decrypted secret
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reg2 = StudioRegistry(studio_dir)
    assert os.getenv("OPENAI_API_KEY") == "sk-legacy-plaintext"
    assert reg2.public_settings()["secret_storage_backend"] == "electron-keychain"


def test_multimodal_pdf_conversion_and_text_extraction() -> None:
    stream_text = zlib.compress(b"BT /F1 12 Tf 72 720 Td (Caltra Invoice #2026) Tj ET")
    pdf_bytes = (
        b"%PDF-1.4\n1 0 obj << /Length "
        + str(len(stream_text)).encode("ascii")
        + b" >>\nstream\n"
        + stream_text
        + b"\nendstream\n%%EOF"
    )
    pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")
    extracted = extract_pdf_text_from_base64(pdf_b64)
    assert "Caltra Invoice #2026" in extracted

    att = Attachment(
        name="spec.pdf",
        media_type="application/pdf",
        data_base64=pdf_b64,
        text_content=extracted,
    )
    msgs = [ChatMessage(role="user", content="Read this", attachments=[att])]

    ant_msgs = AnthropicProvider._convert_messages(msgs)
    assert ant_msgs[0]["content"][0]["type"] == "document"
    assert ant_msgs[0]["content"][0]["source"]["media_type"] == "application/pdf"

    gem_msgs = GeminiProvider._convert_messages(msgs)
    assert gem_msgs[0]["parts"][1]["inlineData"]["mimeType"] == "application/pdf"

    oai_msgs = OpenAICompatibleProvider._convert_messages("sys", msgs)
    assert "[Attached PDF: spec.pdf]" in oai_msgs[1]["content"][0]["text"]
    assert "Caltra Invoice #2026" in oai_msgs[1]["content"][0]["text"]


@pytest.mark.asyncio
async def test_isolated_worktree_worker_and_parallel_fanout(tmp_path: Path) -> None:
    ws = tmp_path / "git_ws"
    ws.mkdir()
    subprocess.run(["git", "init"], cwd=ws, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=ws, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=ws, check=True)
    (ws / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=ws, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=ws, check=True, capture_output=True)

    cfg = HarnessConfig().with_single_provider("mock", "mock-worker")
    reg = ToolRegistry()
    register_subagent_tool(
        reg,
        workspace_root=ws,
        provider=_WorktreeWorkerMockProvider(),
        cfg=cfg,
    )

    # ApprovalGate gates worker subagents while keeping explorer exempt under ask_dangerous
    gate = ApprovalGate(mode="ask_dangerous")
    assert gate.needs_approval("delegate_subagent", {"subagent_type": "explorer"}) is False
    assert gate.needs_approval("delegate_subagent", {"subagent_type": "worker"}) is True
    assert (
        gate.needs_approval(
            "delegate_parallel_subagents",
            {"tasks": [{"subagent_type": "worker", "task": "edit"}]},
        )
        is True
    )

    # Run two concurrent worker tasks in isolated worktrees with serialized auto_merge=True
    res = await reg.execute(
        ToolCall(
            id="par_1",
            name="delegate_parallel_subagents",
            arguments={
                "tasks": [
                    {
                        "subagent_type": "worker",
                        "task": "Write file_a",
                        "use_worktree": True,
                        "auto_merge": True,
                    },
                    {
                        "subagent_type": "worker",
                        "task": "Write file_b",
                        "use_worktree": True,
                        "auto_merge": True,
                    },
                ]
            },
        )
    )
    assert res.is_error is False
    assert "Auto-merged worktree branch" in res.output
    assert (ws / "file_a.txt").read_text(encoding="utf-8").strip() == "updated-by-worker:file_a.txt"
    assert (ws / "file_b.txt").read_text(encoding="utf-8").strip() == "updated-by-worker:file_b.txt"


@pytest.mark.asyncio
async def test_lsp_client_handshake_and_code_intel_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from harness.tools.lsp_client import LSPClient, detect_available_lsp_servers

    servers = detect_available_lsp_servers()
    assert set(servers.keys()) == {"python", "typescript", "rust", "go", "cpp"}

    # Mock stdio LSP server script using pure stdlib Python
    lsp_srv = tmp_path / "mock_lsp.py"
    lsp_srv.write_text(
        '''
import json, sys

def send(obj):
    data = json.dumps(obj).encode("utf-8")
    sys.stdout.buffer.write(f"Content-Length: {len(data)}\\r\\n\\r\\n".encode("ascii") + data)
    sys.stdout.buffer.flush()

while True:
    length = 0
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            sys.exit(0)
        s = line.decode("ascii").strip()
        if not s:
            break
        if s.lower().startswith("content-length:"):
            length = int(s.split(":", 1)[1].strip())
    msg = json.loads(sys.stdin.buffer.read(length).decode("utf-8"))
    mid = msg.get("id")
    method = msg.get("method")
    if mid is None:
        if method == "exit":
            sys.exit(0)
        continue
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"capabilities": {"hoverProvider": True}}})
    elif method == "textDocument/definition":
        send({"jsonrpc": "2.0", "id": mid, "result": [{"uri": "file:///demo.py", "range": {"start": {"line": 2, "character": 4}}}]})
    elif method == "textDocument/hover":
        send({"jsonrpc": "2.0", "id": mid, "result": {"contents": "def greet() -> str"}})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": mid, "result": None})
''',
        encoding="utf-8",
    )

    sample = tmp_path / "demo.py"
    sample.write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    async with LSPClient([sys.executable, str(lsp_srv)], tmp_path) as client:
        init_res = await client.initialize(tmp_path)
        assert init_res["capabilities"]["hoverProvider"] is True
        await client.did_open(sample, "python", sample.read_text(encoding="utf-8"))
        defs = await client.definition(sample, 0, 4)
        assert defs[0]["uri"] == "file:///demo.py"
        hov = await client.hover(sample, 0, 4)
        assert "def greet()" in hov["contents"]

    # lsp_query falls back gracefully when no language server binary exists on PATH
    monkeypatch.setattr("shutil.which", lambda _name: None)
    reg = ToolRegistry()
    register_code_intel_tools(reg, tmp_path, SandboxConfig())
    fb = await reg.execute(
        ToolCall(
            id="l1",
            name="lsp_query",
            arguments={"action": "definition", "path": "demo.py", "line": 1, "character": 5},
        )
    )
    assert "LSP Fallback" in fb.output
    assert "[DEF]" in fb.output


def test_auto_memory_store_extraction_markdown_and_web_api(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    global_dir = tmp_path / "global_harness"
    store = AutoMemoryStore(ws, global_dir)

    saved = store.extract_from_user_message("Nhớ rằng luôn chạy pytest -q trước khi commit.")
    assert len(saved) == 1
    assert (ws / ".harness" / "MEMORY.md").is_file()
    md = (ws / ".harness" / "MEMORY.md").read_text(encoding="utf-8")
    assert "luôn chạy pytest -q trước khi commit" in md

    rendered = store.render_for_prompt()
    assert "AUTO-MEMORY" in rendered

    # FastAPI endpoints for memories + WebSocket terminal ready mode
    studio = tmp_path / "studio_home"
    app = create_app(base_dir=studio)
    client = TestClient(app)
    created = client.post("/api/workspaces", json={"path": str(ws), "name": "memws"}).json()
    ws_id = created["id"]

    add_resp = client.post(
        f"/api/workspaces/{ws_id}/memories",
        json={"content": "Use strict type hints", "category": "convention", "scope": "workspace"},
    )
    assert add_resp.status_code == 200
    mem_id = add_resp.json()["memory"]["id"]

    listed = client.get(f"/api/workspaces/{ws_id}/memories").json()
    assert any(m["id"] == mem_id for m in listed)

    snap = client.get(f"/api/workspaces/{ws_id}/snapshot").json()
    assert "lsp_servers" in snap
    assert any(m["id"] == mem_id for m in snap["memories"])

    del_resp = client.delete(f"/api/workspaces/{ws_id}/memories/{mem_id}")
    assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True

    with client.websocket_connect(f"/ws/workspaces/{ws_id}/terminal") as sock:
        ready = sock.receive_json()
        assert ready["type"] == "ready"
        assert ready["mode"] in ("pty", "pipe")
        sock.send_json({"type": "resize", "cols": 90, "rows": 24})
        sock.send_json({"type": "input", "command": "echo caltra-v060"})
        chunks = []
        for _ in range(40):
            msg = sock.receive_json()
            if msg.get("type") == "output":
                chunks.append(msg["data"])
                if "caltra-v060" in "".join(chunks):
                    break
        assert "caltra-v060" in "".join(chunks)
