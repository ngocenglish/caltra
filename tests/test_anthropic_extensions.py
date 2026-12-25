"""
Comprehensive tests verifying all advanced Anthropic Harness Engineering extensions:
1. Managed Agents Credential Scrubbing (API keys stripped from child shell env)
2. Managed Agents DurableSessionLog replay & crash-recovery reconstruction
3. Claude Code Lifecycle Hooks (PreToolUse exit-code-2 block & PostToolUse lint injection)
4. Hierarchical Project Rules loader (HARNESS.md / CLAUDE.md / .harness/rules/*.md)
5. Adaptive In-Session Context Compaction
6. 5-Dimensional Hard Rubric Floors (failing 1 floor rejects sprint despite high weighted average)
7. Building Effective Agents Workflows (ComplexityRouter, Multi-Judge Voting, EvaluatorOptimizer)
8. DevServerManager + Browser E2E DOM Audit against a live local HTTP server
9. Parallel Git Worktree Execution (2 independent features built concurrently & merged cleanly!)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from harness.config import (
    HarnessConfig,
    LoopConfig,
    RoleModelConfig,
    RubricThresholdsConfig,
    SandboxConfig,
    ShellHookRule,
)
from harness.core.hooks import HookEngine
from harness.core.loop import AgentLoop
from harness.llm.mock import ScriptedMockProvider
from harness.memory.project_rules import load_project_rules
from harness.orchestrator import HarnessOrchestrator
from harness.schemas import (
    ChatMessage,
    EvaluationVerdict,
    FeatureItem,
    LLMResponse,
    RubricScores,
    TokenUsage,
    ToolCall,
)
from harness.session.events import DurableSessionLog
from harness.tools.base import ToolRegistry
from harness.tools.browser import inspect_web_ui
from harness.tools.filesystem import register_filesystem_tools
from harness.tools.shell import DevServerManager, execute_guarded_command
from harness.workflows.patterns import (
    ComplexityRouter,
    run_evaluator_optimizer_loop,
    run_voting_evaluators,
)


@pytest.mark.asyncio
async def test_credential_scrubbing_strips_secret_api_keys_from_child_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-super-secret-leak-test")
    monkeypatch.setenv("CUSTOM_DB_PASSWORD", "top-secret-db-pass")
    monkeypatch.setenv("SAFE_PUBLIC_FLAG", "visible_ok")

    cmd = (
        f'"{sys.executable}" -c "import os; '
        "print('ANT=' + os.getenv('ANTHROPIC_API_KEY', 'SCRUBBED')); "
        "print('PWD=' + os.getenv('CUSTOM_DB_PASSWORD', 'SCRUBBED')); "
        "print('SAFE=' + os.getenv('SAFE_PUBLIC_FLAG', 'MISSING'))\""
    )
    code, out = await execute_guarded_command(cmd, tmp_path, SandboxConfig())
    assert code == 0
    assert "ANT=SCRUBBED" in out
    assert "PWD=SCRUBBED" in out
    assert "SAFE=visible_ok" in out
    assert "sk-ant-super-secret-leak-test" not in out


@pytest.mark.asyncio
async def test_lifecycle_hooks_pretool_block_and_posttool_feedback(tmp_path: Path) -> None:
    rules = [
        ShellHookRule(
            event="PreToolUse",
            matcher="write_file",
            command=f'"{sys.executable}" -c "import sys, json; d=json.load(sys.stdin); '
            "print('Forbidden filename!', file=sys.stderr) or sys.exit(2) if 'forbidden' in d['arguments']['path'] else sys.exit(0)\"",
        ),
        ShellHookRule(
            event="PostToolUse",
            matcher="write_file",
            command=f'"{sys.executable}" -c "print(\'LINTER_OK: 0 warnings\')"',
        ),
    ]
    hook_engine = HookEngine(tmp_path, rules=rules)
    registry = ToolRegistry()
    register_filesystem_tools(registry, tmp_path, read_only=False)

    turn = 0

    def _responder(_sys: str, messages: list[ChatMessage], _tools: object) -> LLMResponse:
        nonlocal turn
        turn += 1
        if turn == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="write_file",
                        arguments={"path": "forbidden.py", "content": "x = 1\n"},
                    )
                ]
            )
        if turn == 2:
            # Verify first call was blocked by PreToolUse hook!
            assert "HOOK_BLOCKED" in messages[-1].tool_results[0].output
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="t2",
                        name="write_file",
                        arguments={"path": "allowed.py", "content": "x = 2\n"},
                    )
                ]
            )
        # Verify second call received PostToolUse linter feedback!
        assert "LINTER_OK: 0 warnings" in messages[-1].tool_results[0].output
        return LLMResponse(content="Done testing hooks.")

    loop = AgentLoop(
        role_name="generator",
        provider=ScriptedMockProvider(responder=_responder),
        registry=registry,
        loop_cfg=LoopConfig(max_turns_per_session=5),
        hook_engine=hook_engine,
    )
    res = await loop.run(system_prompt="sys", initial_user_prompt="go")
    assert not (tmp_path / "forbidden.py").exists()
    assert (tmp_path / "allowed.py").exists()
    assert "Done testing hooks" in res.final_text


@pytest.mark.asyncio
async def test_context_compaction_and_durable_session_log_replay(tmp_path: Path) -> None:
    registry = ToolRegistry()
    register_filesystem_tools(registry, tmp_path, read_only=True)
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")

    step = 0

    def _responder(sys_prompt: str, messages: list[ChatMessage], _tools: object) -> LLMResponse:
        nonlocal step
        if "Context State Compactor" in sys_prompt:
            return LLMResponse(content="Compacted checkpoint: read a.txt multiple times.")
        step += 1
        if step <= 4:
            # Report high input_tokens on step 4 to trigger hybrid_compaction
            in_tok = 90_000 if step == 4 else 1_000
            return LLMResponse(
                content=f"Exploration turn {step}",
                tool_calls=[
                    ToolCall(
                        id=f"r_{step}",
                        name="read_file",
                        arguments={"path": "a.txt", "start_line": step},
                    )
                ],
                usage=TokenUsage(input_tokens=in_tok, output_tokens=50),
            )
        return LLMResponse(content="Finished after compaction.", usage=TokenUsage(input_tokens=2000, output_tokens=40))

    loop = AgentLoop(
        role_name="generator",
        provider=ScriptedMockProvider(responder=_responder),
        registry=registry,
        loop_cfg=LoopConfig(
            max_turns_per_session=8,
            compaction_trigger_tokens=80_000,
            keep_recent_messages_on_compact=2,
            max_identical_tool_calls=10,
        ),
        logs_dir=tmp_path / "logs",
    )
    res = await loop.run(system_prompt="ROLE: TEST", initial_user_prompt="Initial Shift Briefing")
    assert res.compactions_performed == 1
    assert any(m.is_compacted_summary for m in res.transcript)
    assert res.log_file is not None

    # Replay durable session log and verify reconstructed transcript matches live compacted transcript!
    meta, replayed = DurableSessionLog.reconstruct_messages(res.log_file)
    assert meta["role"] == "generator"
    assert len(replayed) == len(res.transcript)
    assert any("<compacted_session_checkpoint>" in m.content for m in replayed)


def test_hierarchical_project_rules_and_5d_hard_rubric_floors(tmp_path: Path) -> None:
    (tmp_path / "HARNESS.md").write_text("Always use strict type annotations.", encoding="utf-8")
    rules_dir = tmp_path / ".harness" / "rules"
    rules_dir.mkdir(parents=True)
    (rules_dir / "security.md").write_text("Never use eval().", encoding="utf-8")

    loaded = load_project_rules(tmp_path)
    assert "Always use strict type annotations." in loaded
    assert "Never use eval()." in loaded

    # Even with 10/10 on 4 dimensions (weighted avg = 8.90), a 4.5 on product_depth_and_ux MUST fail hard floor!
    scores = RubricScores(
        functional_correctness=10.0,
        acceptance_criteria_coverage=10.0,
        verification_evidence=10.0,
        code_quality_and_safety=10.0,
        product_depth_and_ux=4.5,
    )
    assert scores.weighted_average >= 8.0
    violations = scores.check_hard_thresholds(RubricThresholdsConfig(min_product_depth_and_ux=6.5))
    assert len(violations) == 1
    assert "product_depth_and_ux" in violations[0]


@pytest.mark.asyncio
async def test_workflows_router_voting_and_evaluator_optimizer() -> None:
    cfg = RoleModelConfig(provider="mock", model="frontier-m", fast_model="fast-haiku-m")
    router = ComplexityRouter(cfg, enabled=True)

    low_feat = FeatureItem(id="F-1", complexity="low", title="T", description="D", acceptance_criteria=["A"])
    high_feat = FeatureItem(id="F-2", complexity="high", title="T", description="D", acceptance_criteria=["A"])
    retried_low = low_feat.model_copy(update={"attempts": 1})

    assert router.select_for_feature(low_feat).model_name == "fast-haiku-m"
    assert router.select_for_feature(high_feat).model_name == "frontier-m"
    assert router.select_for_feature(retried_low).model_name == "frontier-m"

    # Multi-judge voting (2 PASS vs 1 FAIL -> majority PASS if average clears hard floors)
    async def _judge(idx: int) -> tuple[EvaluationVerdict, int]:
        passed = idx != 2
        sc = 9.0 if passed else 7.5
        return (
            EvaluationVerdict(
                feature_id="F-1",
                passed=passed,
                scores=RubricScores(
                    functional_correctness=sc,
                    acceptance_criteria_coverage=sc,
                    verification_evidence=sc,
                    code_quality_and_safety=sc,
                    product_depth_and_ux=sc,
                ),
                defects_found=[] if passed else ["Minor style nit"],
                actionable_feedback=f"Judge {idx} note",
            ),
            500,
        )

    consensus, tok = await run_voting_evaluators(_judge, 3, RubricThresholdsConfig())
    assert consensus.passed is True
    assert tok == 1500
    assert "2/3 judges voted PASS" in consensus.actionable_feedback

    # Evaluator-Optimizer loop
    opt = await run_evaluator_optimizer_loop(
        generate_fn=lambda fb: _async_val("v2_clean" if fb else "v1_rough"),
        evaluate_fn=lambda art: _async_val((art == "v2_clean", "Add polish")),
        max_iterations=3,
    )
    assert opt.approved is True
    assert opt.iterations == 2


async def _async_val(val: object) -> Any:
    return val


@pytest.mark.asyncio
async def test_dev_server_lifecycle_and_browser_dom_audit(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text(
        "<html><head><title>Harness App</title></head>"
        "<body><h1>Dashboard Ready</h1><button>Save</button></body></html>",
        encoding="utf-8",
    )
    mgr = DevServerManager(tmp_path, SandboxConfig(), tmp_path / "logs")
    try:
        start_msg = await mgr.start(
            server_id="web",
            command=f'"{sys.executable}" -m http.server 18765 --bind 127.0.0.1',
            ready_url="http://127.0.0.1:18765/index.html",
            wait_ready_sec=8.0,
        )
        assert "HTTP 200" in start_msg
        audit = await inspect_web_ui(
            "http://127.0.0.1:18765/index.html",
            screenshots_dir=tmp_path / "shots",
            take_screenshot=False,
        )
        assert "Harness App" in audit
        assert "Dashboard Ready" in audit or "HTTP 200" in audit
    finally:
        await mgr.stop_all()


@pytest.mark.asyncio
async def test_parallel_git_worktree_execution_merges_independent_features(tmp_path: Path) -> None:
    """Verify two independent features (no mutual dependency) execute concurrently in Git Worktrees and merge!"""
    workspace = tmp_path / "parallel_proj"
    py_cmd = f'"{sys.executable}" -m pytest -q'

    def _parallel_responder(sys_prompt: str, messages: list[ChatMessage], _tools: object) -> LLMResponse:
        tcalls = sum(len(m.tool_calls) for m in messages if m.role == "assistant")
        uctx = messages[0].content if messages else ""

        if "ROLE: PLANNER AGENT" in sys_prompt:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="p1",
                        name="submit_plan",
                        arguments={
                            "project_name": "parallel-utils",
                            "architecture_markdown": "# Parallel Utils\nTwo independent modules.",
                            "tech_stack": ["Python", "pytest"],
                            "verification_command": py_cmd,
                            "proposed_features": [
                                {
                                    "id": "F-001",
                                    "title": "String utilities",
                                    "description": "Create str_utils.py",
                                    "acceptance_criteria": ["slugify works"],
                                    "dependencies": [],
                                    "priority": 1,
                                },
                                {
                                    "id": "F-002",
                                    "title": "Math utilities",
                                    "description": "Create math_utils.py",
                                    "acceptance_criteria": ["clamp works"],
                                    "dependencies": [],
                                    "priority": 1,
                                },
                            ],
                        },
                    )
                ]
            )

        if "ROLE: INITIALIZER AGENT" in sys_prompt:
            if tcalls == 0:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="i1",
                            name="write_file",
                            arguments={"path": "tests/test_init.py", "content": "def test_ok(): assert True\n"},
                        )
                    ]
                )
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="i2",
                        name="submit_initialization",
                        arguments={
                            "environment_ready": True,
                            "verification_command": py_cmd,
                            "scaffolded_files": ["tests/test_init.py"],
                            "initial_notes": "Ready",
                        },
                    )
                ]
            )

        if "ROLE: GENERATOR AGENT" in sys_prompt:
            is_f1 = "Feature F-001:" in uctx
            fname = "str_utils.py" if is_f1 else "math_utils.py"
            code = "def slugify(s: str) -> str: return s.lower().replace(' ', '-')\n" if is_f1 else "def clamp(x: int, lo: int, hi: int) -> int: return max(lo, min(hi, x))\n"
            fid = "F-001" if is_f1 else "F-002"
            if tcalls == 0:
                return LLMResponse(
                    tool_calls=[ToolCall(id=f"w_{fid}", name="write_file", arguments={"path": fname, "content": code})]
                )
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=f"s_{fid}",
                        name="submit_sprint",
                        arguments={
                            "feature_id": fid,
                            "ready_for_qa": True,
                            "summary_of_changes": f"Created {fname}",
                            "files_modified": [fname],
                            "verification_passed_locally": True,
                        },
                    )
                ]
            )

        if "ROLE: ADVERSARIAL EVALUATOR AGENT" in sys_prompt:
            fid = "F-001" if "Feature F-001:" in uctx else "F-002"
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=f"e_{fid}",
                        name="submit_evaluation",
                        arguments={
                            "feature_id": fid,
                            "passed": True,
                            "scores": {
                                "functional_correctness": 9.0,
                                "acceptance_criteria_coverage": 9.0,
                                "verification_evidence": 9.0,
                                "code_quality_and_safety": 9.0,
                                "product_depth_and_ux": 9.0,
                            },
                            "defects_found": [],
                            "actionable_feedback": "Approved",
                        },
                    )
                ]
            )
        return LLMResponse(content="ok")

    cfg = HarnessConfig().with_single_provider("mock", "mock-parallel")
    cfg.harness.parallel_worktree_workers = 2
    cfg.harness.negotiate_sprint_contracts = False

    orch = HarnessOrchestrator(
        workspace,
        cfg,
        shared_mock=ScriptedMockProvider(responder=_parallel_responder),
    )
    report = await orch.run_full_pipeline("Build parallel string and math utilities.")
    assert report.completed_all is True
    assert report.passing_features == 2
    # Both files from separate parallel Git worktrees must now exist merged in the main workspace!
    assert (workspace / "str_utils.py").exists()
    assert (workspace / "math_utils.py").exists()
