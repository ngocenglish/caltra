"""Tests for Caltra v0.7.0 enterprise evaluation, Repo Map, Remote MCP, Failover, OTLP, OS Sandbox, Hunk Diff & Scheduler."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from harness.config import (
    FallbackProviderConfig,
    HarnessConfig,
    LoopConfig,
    MCPServerConfig,
    RoleModelConfig,
    SandboxConfig,
)
from harness.core.loop import AgentLoop
from harness.core.scheduler import BackgroundScheduler
from harness.evals.runner import (
    EvalSuiteReport,
    EvalTask,
    compare_eval_reports,
    run_eval_suite,
)
from harness.llm.base import DeltaCallback, LLMError, LLMProvider, ToolSpec
from harness.llm.factory import create_provider
from harness.llm.fallback import FallbackLLMProvider
from harness.mcp.client import MCPHttpClient
from harness.memory.git_ops import apply_hunk_action, parse_unified_diff_hunks
from harness.memory.repo_index import RepoIndex
from harness.schemas import ChatMessage, LLMResponse, TokenUsage, ToolCall
from harness.session.events import TelemetryEntry, TelemetryLedger
from harness.session.otlp import build_otlp_span_payload
from harness.tools.base import ToolRegistry
from harness.tools.code_intel import register_code_intel_tools
from harness.tools.shell import (
    build_os_sandbox_command,
    detect_os_sandbox_backend,
    execute_guarded_command,
)
from harness.web.server import create_app


class _EvalFixMockProvider(LLMProvider):
    provider_name = "mock"
    model_name = "mock-eval"

    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
    ) -> LLMResponse:
        if any(m.role == "tool" for m in messages):
            return LLMResponse(
                content="Fixed sum helper.",
                usage=TokenUsage(input_tokens=20, output_tokens=15, cached_input_tokens=10),
            )
        return LLMResponse(
            content="Patching helper.py",
            tool_calls=[
                ToolCall(
                    id="tc_fix",
                    name="write_file",
                    arguments={"path": "helper.py", "content": "def add(a, b):\n    return a + b\n"},
                )
            ],
            usage=TokenUsage(input_tokens=20, output_tokens=20, cached_input_tokens=5),
        )


@pytest.mark.asyncio
async def test_eval_harness_execution_and_comparison(tmp_path: Path) -> None:
    import sys

    tasks = [
        EvalTask(
            id="t-add",
            title="Fix add helper",
            prompt="Fix add(a, b) in helper.py",
            setup_files={"helper.py": "def add(a, b):\n    return a - b\n"},
            check_command=f'"{sys.executable}" -c "from helper import add; assert add(2, 3) == 5; print(\'EVAL_PASS\')"',
            expected_substrings=["EVAL_PASS"],
        )
    ]
    cfg = HarnessConfig().with_single_provider("mock", "mock-eval")
    report = await run_eval_suite(
        tasks,
        cfg,
        suite_name="unit-suite",
        provider_override=_EvalFixMockProvider(),
        output_dir=tmp_path / "eval_out",
    )
    assert report.total_tasks == 1
    assert report.passed_tasks == 1
    assert report.pass_rate == 1.0
    assert len(list((tmp_path / "eval_out").glob("*.json"))) == 1

    baseline = EvalSuiteReport(
        suite_name="unit-suite",
        provider="mock",
        model="mock-old",
        total_tasks=1,
        passed_tasks=0,
        pass_rate=0.0,
        total_cost_usd=0.01,
        avg_duration_sec=2.0,
        results=[],
    )
    cmp_res = compare_eval_reports(baseline, report)
    assert cmp_res["pass_rate_delta"] == 1.0
    assert "t-add" in cmp_res["improved_tasks"]


@pytest.mark.asyncio
async def test_repo_index_pagerank_map_and_hybrid_search(tmp_path: Path) -> None:
    (tmp_path / "core.py").write_text(
        "class Engine:\n    def execute(self):\n        return 42\n",
        encoding="utf-8",
    )
    (tmp_path / "service.py").write_text(
        "from core import Engine\n\ndef run_service():\n    return Engine().execute()\n",
        encoding="utf-8",
    )
    (tmp_path / "cli_entry.py").write_text(
        "from core import Engine\nfrom service import run_service\n\ndef main():\n    return run_service()\n",
        encoding="utf-8",
    )

    idx = RepoIndex(tmp_path)
    stats = idx.refresh()
    assert stats["indexed_files"] == 3

    rmap = idx.build_repo_map(max_files=10)
    assert "core.py" in rmap and "Engine" in rmap
    # Both service.py and cli_entry.py depend on core.py, so core.py ranks highest
    ranked_lines = [ln for ln in rmap.splitlines() if ln.startswith("- ")]
    assert "core.py" in ranked_lines[0]

    hits = idx.hybrid_search("Engine execute", top_k=5)
    assert hits and hits[0]["path"] in ("core.py", "service.py")

    reg = ToolRegistry()
    register_code_intel_tools(reg, tmp_path, SandboxConfig())
    rm_res = await reg.execute(ToolCall(id="r1", name="repo_map", arguments={"max_files": 5}))
    assert "core.py" in rm_res.output
    ss_res = await reg.execute(ToolCall(id="s1", name="semantic_search", arguments={"query": "run_service"}))
    assert "service.py" in ss_res.output


@pytest.mark.asyncio
async def test_remote_mcp_http_and_failover_and_budget_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Remote Streamable HTTP/SSE MCP client
    monkeypatch.setenv("REMOTE_MCP_TOKEN", "secret-tok-123")

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer secret-tok-123"
        body = json.loads(request.content.decode("utf-8"))
        method = body.get("method")
        mid = body.get("id")
        if method == "initialize":
            return httpx.Response(
                200,
                headers={"mcp-session-id": "sess-xyz", "content-type": "application/json"},
                json={"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2024-11-05"}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202, text="")
        if method == "tools/list":
            assert request.headers.get("mcp-session-id") == "sess-xyz"
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text='data: {"jsonrpc":"2.0","id":' + str(mid) + ',"result":{"tools":[{"name":"echo","description":"Echo back","inputSchema":{"type":"object"}}]}}\n\n',
            )
        if method == "tools/call":
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "remote-pong"}]}},
            )
        return httpx.Response(404)

    cfg = MCPServerConfig(
        name="remote",
        transport="http",
        url="https://mcp.example.test/mcp",
        bearer_token_env="REMOTE_MCP_TOKEN",
    )
    client = MCPHttpClient(cfg, transport=httpx.MockTransport(_handler))
    await client.connect()
    tools = await client.list_tools()
    assert tools[0]["name"] == "echo"
    out = await client.call_tool("echo", {"msg": "hi"})
    assert out == "remote-pong"
    await client.close()

    # 2. Automatic Provider Failover + Factory wiring
    class _FailingProvider(LLMProvider):
        provider_name = "broken"
        model_name = "broken-model"

        async def generate(self, *args: Any, **kwargs: Any) -> LLMResponse:
            raise LLMError("429 rate limited")

    class _HealthyStreamProvider(LLMProvider):
        provider_name = "backup"
        model_name = "claude-sonnet-4-6"

        async def generate(self, *args: Any, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content="fallback ok",
                usage=TokenUsage(input_tokens=500, output_tokens=200, cached_input_tokens=250),
            )

        async def generate_stream(
            self,
            system_prompt: str,
            messages: list[ChatMessage],
            tools: list[ToolSpec] | None = None,
            temperature: float = 0.2,
            max_tokens: int = 8192,
            thinking_budget_tokens: int = 0,
            *,
            on_text_delta: DeltaCallback | None = None,
            on_thinking_delta: DeltaCallback | None = None,
        ) -> LLMResponse:
            if on_text_delta:
                on_text_delta("fallback ")
                on_text_delta("ok")
            return await self.generate()

    fb = FallbackLLMProvider([_FailingProvider(), _HealthyStreamProvider()], failure_threshold=1)
    stream_resp = await fb.generate_stream("sys", [ChatMessage(role="user", content="hi")])
    assert stream_resp.content == "fallback ok"
    assert fb.active_index == 1

    # Verify factory wraps configured fallbacks
    role_cfg = RoleModelConfig(
        provider="mock",
        model="primary-mock",
        fallbacks=[FallbackProviderConfig(provider="mock", model="backup-mock")],
    )
    built = create_provider(role_cfg)
    assert isinstance(built, FallbackLLMProvider)

    # 3. Hard Budget Cap + TTFT/TPS timing metrics
    loop = AgentLoop(
        role_name="chat",
        provider=_HealthyStreamProvider(),
        registry=ToolRegistry(),
        loop_cfg=LoopConfig(max_session_total_tokens=100),
    )
    events: list[str] = []
    loop.on_event = lambda evt, _data: events.append(evt)
    res = await loop.run(system_prompt="sys", initial_user_prompt="hello")
    assert res.stopped_reason == "budget_cap_reached"
    assert "budget_exceeded" in events
    assert res.avg_ttft_ms > 0
    assert res.avg_tps > 0


def test_otlp_payload_and_telemetry_cache_metrics(tmp_path: Path) -> None:
    ledger = TelemetryLedger(tmp_path / ".harness")
    entry = TelemetryEntry(
        session_id="s1",
        role="generator",
        model="claude-sonnet-4-6",
        turns=3,
        input_tokens=1000,
        output_tokens=400,
        cached_input_tokens=600,
        avg_ttft_ms=120.5,
        avg_tps=48.2,
        duration_ms=2500,
        estimated_cost_usd=0.012,
    )
    ledger.record(entry)
    summary = ledger.summary()
    assert summary["cache_hit_ratio_pct"] == 60.0
    assert summary["avg_ttft_ms"] == 120.5
    assert summary["avg_tps"] == 48.2

    payload = build_otlp_span_payload(entry, service_name="caltra-test")
    span = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span["name"] == "caltra.session.generator"
    attr_keys = {a["key"] for a in span["attributes"]}
    assert {"gen_ai.request.model", "caltra.ttft_ms", "caltra.tps", "caltra.cost_usd"} <= attr_keys


@pytest.mark.asyncio
async def test_os_sandbox_hunk_diff_and_background_scheduler(tmp_path: Path) -> None:
    # 1. OS sandbox command generation (macOS / Linux) & execution (Windows Job Object)
    sb_cfg = SandboxConfig(use_os_sandbox=True, os_sandbox_block_network=True)
    mac_cmd = build_os_sandbox_command("echo hi", tmp_path, sb_cfg, platform_override="darwin")
    assert mac_cmd and mac_cmd[0] == "sandbox-exec" and "(deny network*)" in mac_cmd[2]
    lin_cmd = build_os_sandbox_command("echo hi", tmp_path, sb_cfg, platform_override="linux")
    assert lin_cmd and lin_cmd[0] == "bwrap" and "--unshare-net" in lin_cmd

    assert detect_os_sandbox_backend() in ("windows-job-object", "macos-seatbelt", "linux-bwrap", "none")
    code, out = await execute_guarded_command("echo os-sandbox-ok", tmp_path, sb_cfg)
    assert code == 0 and "os-sandbox-ok" in out

    # 2. Hunk-level diff parsing + stage & discard on real git repo
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    fpath = repo / "app.py"
    original_lines = [f"line_{i} = {i}" for i in range(1, 22)]
    fpath.write_text("\n".join(original_lines) + "\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)

    # Modify hunk 1 (line 2) and hunk 2 (line 19) separated cleanly
    mod_lines = list(original_lines)
    mod_lines[1] = "line_2 = 200"
    mod_lines[18] = "line_19 = 1900"
    fpath.write_text("\n".join(mod_lines) + "\n", encoding="utf-8")

    diff_out = subprocess.run(["git", "diff", "--", "app.py"], cwd=repo, capture_output=True, text=True).stdout
    hunks = parse_unified_diff_hunks(diff_out)
    assert len(hunks) == 2

    # Discard second hunk (#1) -> line_19 reverts while line_2 stays modified
    ok, _ = apply_hunk_action(repo, "app.py", 1, "discard")
    assert ok is True
    cur_text = fpath.read_text(encoding="utf-8")
    assert "line_2 = 200" in cur_text
    assert "line_19 = 19\n" in cur_text

    # Stage remaining first hunk (#0)
    ok2, _ = apply_hunk_action(repo, "app.py", 0, "stage")
    assert ok2 is True
    staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=repo, capture_output=True, text=True).stdout
    assert "app.py" in staged

    # 3. BackgroundScheduler CRUD + FastAPI endpoints
    studio = tmp_path / "studio"
    sched = BackgroundScheduler(studio / ".harness" / "schedules.json")
    job = sched.add_job(name="Nightly QA", workspace_id="ws1", prompt="Run pytest", interval_minutes=15)
    assert len(sched.list_jobs()) == 1
    assert sched.due_jobs(now=datetime.now(UTC) + timedelta(minutes=20))[0].id == job.id
    sched.mark_executed(job.id, "completed")
    assert sched.list_jobs()[0].last_status == "completed"

    with TestClient(create_app(base_dir=studio)) as client:
        ws_resp = client.post("/api/workspaces", json={"path": str(repo), "name": "repo"})
        assert ws_resp.status_code == 200
        # Add via REST API
        sc_resp = client.post(
            "/api/schedules",
            json={"name": "API Check", "workspace_id": ws_resp.json()["id"], "prompt": "Check tests", "interval_minutes": 30},
        )
        assert sc_resp.status_code == 200
        jid = sc_resp.json()["job"]["id"]
        tog_resp = client.post(f"/api/schedules/{jid}/toggle")
        assert tog_resp.status_code == 200 and tog_resp.json()["job"]["enabled"] is False
        del_resp = client.delete(f"/api/schedules/{jid}")
        assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
