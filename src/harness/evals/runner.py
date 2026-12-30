"""
Evaluation Harness & A/B Model Benchmarking Engine (`harness eval`).

Runs isolated coding/bugfix tasks in temporary workspaces, verifies outcomes via
deterministic shell checks, measures latency, token consumption, cache hits & cost,
and compares candidate reports against baselines (`compare_eval_reports`).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from harness.config import HarnessConfig, ProviderType
from harness.core.loop import AgentLoop
from harness.llm.base import LLMProvider
from harness.llm.factory import create_provider
from harness.session.events import estimate_cost_usd
from harness.tools.base import ToolRegistry
from harness.tools.filesystem import register_filesystem_tools
from harness.tools.shell import execute_guarded_command, register_execution_tools


class EvalTask(BaseModel):
    id: str
    title: str
    prompt: str
    setup_files: dict[str, str] = Field(default_factory=dict)
    check_command: str
    expected_substrings: list[str] = Field(default_factory=list)
    max_turns: int = 8


class EvalTaskResult(BaseModel):
    task_id: str
    title: str
    passed: bool
    duration_sec: float = 0.0
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    estimated_cost_usd: float = 0.0
    check_exit_code: int = -1
    check_output: str = ""
    error: str = ""


class EvalSuiteReport(BaseModel):
    suite_name: str
    provider: str
    model: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    total_tasks: int = 0
    passed_tasks: int = 0
    pass_rate: float = 0.0
    total_cost_usd: float = 0.0
    avg_duration_sec: float = 0.0
    results: list[EvalTaskResult] = Field(default_factory=list)


BUILTIN_EVAL_TASKS: list[EvalTask] = [
    EvalTask(
        id="eval-01-bugfix",
        title="Fix off-by-one pagination slice",
        prompt=(
            "Fix the off-by-one bug in `paginate.py` so `paginate(items, page=2, page_size=3)` "
            "returns the 2nd page cleanly and passes `python test_paginate.py`."
        ),
        setup_files={
            "paginate.py": (
                "def paginate(items: list, page: int, page_size: int) -> list:\n"
                "    start = page * page_size  # BUG: should be (page - 1) * page_size\n"
                "    return items[start : start + page_size]\n"
            ),
            "test_paginate.py": (
                "from paginate import paginate\n"
                "assert paginate([1,2,3,4,5,6,7], 1, 3) == [1,2,3]\n"
                "assert paginate([1,2,3,4,5,6,7], 2, 3) == [4,5,6]\n"
                "print('PAGINATE_OK')\n"
            ),
        },
        check_command=f'"{sys.executable}" test_paginate.py',
        expected_substrings=["PAGINATE_OK"],
    ),
    EvalTask(
        id="eval-02-slugify",
        title="Implement clean slugify helper",
        prompt=(
            "Implement `slugify(text: str) -> str` in `slug.py` converting text to lowercase hyphen-separated "
            "ASCII alphanumeric tokens (collapsing repeated separators). Verify with `python -c`."
        ),
        setup_files={
            "slug.py": "def slugify(text: str) -> str:\n    raise NotImplementedError\n",
        },
        check_command=f'"{sys.executable}" -c "from slug import slugify; assert slugify(\'Hello,  World! 2026\') == \'hello-world-2026\'; print(\'SLUG_OK\')"',
        expected_substrings=["SLUG_OK"],
    ),
    EvalTask(
        id="eval-03-refactor",
        title="Deduplicate config loader defaults",
        prompt=(
            "Update `cfg.py` so `load_port(env)` strips whitespace, handles empty strings, and returns 8080 by default "
            "or int(val) when valid. Make `python -c` check pass."
        ),
        setup_files={
            "cfg.py": "def load_port(env: dict) -> int:\n    return int(env.get('PORT', 8080))\n",
        },
        check_command=f'"{sys.executable}" -c "from cfg import load_port; assert load_port({{\'PORT\': \'  \'}}) == 8080; assert load_port({{\'PORT\': \'9000\'}}) == 9000; print(\'CFG_OK\')"',
        expected_substrings=["CFG_OK"],
    ),
]


def load_eval_suite(path: Path) -> tuple[str, list[EvalTask]]:
    """Load an evaluation suite from `.json` or `.toml`."""
    resolved = path.resolve()
    if resolved.suffix.lower() == ".toml":
        raw = tomllib.loads(resolved.read_text(encoding="utf-8"))
    else:
        raw = json.loads(resolved.read_text(encoding="utf-8"))

    if isinstance(raw, list):
        return resolved.stem, [EvalTask.model_validate(item) for item in raw]
    suite_name = str(raw.get("name") or resolved.stem)
    tasks = [EvalTask.model_validate(item) for item in (raw.get("tasks") or [])]
    return suite_name, tasks


async def run_eval_suite(
    tasks: list[EvalTask],
    cfg: HarnessConfig,
    *,
    suite_name: str = "builtin",
    provider_override: LLMProvider | None = None,
    output_dir: Path | None = None,
) -> EvalSuiteReport:
    """Execute all EvalTasks sequentially in fresh temporary workspaces."""
    role_cfg = cfg.roles.generator
    provider = provider_override or create_provider(role_cfg)
    results: list[EvalTaskResult] = []

    for task in tasks:
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f"caltra-eval-{task.id}-") as tmp_dir:
            ws = Path(tmp_dir)
            for rel_path, content in task.setup_files.items():
                dest = (ws / rel_path).resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            reg = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
            register_filesystem_tools(reg, ws, read_only=False)
            register_execution_tools(
                reg,
                ws,
                cfg.sandbox,
                default_verify_command=task.check_command,
                verification_timeout_sec=cfg.harness.verification_timeout_sec,
            )

            loop_cfg = cfg.loop.model_copy(
                update={
                    "max_turns_per_session": max(1, task.max_turns),
                    "enable_subagents": False,
                }
            )
            loop = AgentLoop(
                role_name="eval",
                provider=provider,
                registry=reg,
                loop_cfg=loop_cfg,
            )
            error_msg = ""
            turns = 0
            in_tok = out_tok = cached_tok = 0
            try:
                res = await loop.run(
                    system_prompt=(
                        "You are evaluated on a benchmark coding task. Inspect files, apply clean edits, "
                        "verify with `run_verification`, and keep answers concise."
                    ),
                    initial_user_prompt=task.prompt,
                    session_tag=task.id,
                    temperature=role_cfg.temperature,
                    max_tokens=role_cfg.max_tokens,
                )
                turns = res.turns_used
                in_tok = res.total_input_tokens
                out_tok = res.total_output_tokens
                cached_tok = res.total_cached_input_tokens
            except Exception as exc:  # noqa: BLE001
                error_msg = str(exc)

            check_code, check_out = await execute_guarded_command(
                task.check_command, ws, cfg.sandbox, timeout_override=30
            )
            sub_ok = all(sub in check_out for sub in task.expected_substrings)
            passed = (check_code == 0) and sub_ok and not error_msg
            duration = round(time.perf_counter() - t0, 3)

            from harness.schemas import TokenUsage

            cost = estimate_cost_usd(
                provider.model_name,
                TokenUsage(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_input_tokens=cached_tok,
                ),
            )
            results.append(
                EvalTaskResult(
                    task_id=task.id,
                    title=task.title,
                    passed=passed,
                    duration_sec=duration,
                    turns=turns,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_input_tokens=cached_tok,
                    estimated_cost_usd=cost,
                    check_exit_code=check_code,
                    check_output=check_out[:1500],
                    error=error_msg,
                )
            )

    total = len(results)
    passed_cnt = sum(1 for r in results if r.passed)
    pass_rate = round((passed_cnt / total) if total else 0.0, 4)
    total_cost = round(sum(r.estimated_cost_usd for r in results), 6)
    avg_dur = round((sum(r.duration_sec for r in results) / total) if total else 0.0, 3)

    report = EvalSuiteReport(
        suite_name=suite_name,
        provider=provider.provider_name,
        model=provider.model_name,
        total_tasks=total,
        passed_tasks=passed_cnt,
        pass_rate=pass_rate,
        total_cost_usd=total_cost,
        avg_duration_sec=avg_dur,
        results=results,
    )
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        safe_model = "".join(c if c.isalnum() or c in "-_." else "_" for c in provider.model_name)
        out_path = output_dir / f"{ts}_{safe_model}.json"
        out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def compare_eval_reports(
    baseline: EvalSuiteReport, candidate: EvalSuiteReport
) -> dict[str, Any]:
    """Compare two EvalSuiteReports for A/B prompt or model regression analysis."""
    base_map = {r.task_id: r.passed for r in baseline.results}
    cand_map = {r.task_id: r.passed for r in candidate.results}
    all_ids = sorted(set(base_map) | set(cand_map))
    improved = [tid for tid in all_ids if not base_map.get(tid, False) and cand_map.get(tid, False)]
    regressed = [tid for tid in all_ids if base_map.get(tid, False) and not cand_map.get(tid, False)]
    return {
        "baseline_model": baseline.model,
        "candidate_model": candidate.model,
        "pass_rate_delta": round(candidate.pass_rate - baseline.pass_rate, 4),
        "cost_delta_usd": round(candidate.total_cost_usd - baseline.total_cost_usd, 6),
        "avg_duration_delta_sec": round(candidate.avg_duration_sec - baseline.avg_duration_sec, 3),
        "improved_tasks": improved,
        "regressed_tasks": regressed,
    }
