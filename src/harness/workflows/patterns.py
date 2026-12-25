"""
Anthropic's 5 Canonical Composable Workflow Patterns ('Building Effective Agents'):

1. PromptChaining     — Sequential LLM steps with programmatic Python gate validations
2. ComplexityRouter   — Routes low-complexity tasks to fast models (Haiku/Flash) & high-complexity/retries to frontier models
3. ParallelSectioning — Concurrent execution across independent subtasks/shards
4. ParallelVoting     — Multi-Judge Panel consensus voting (e.g., running 3 Adversarial Evaluators in parallel!)
5. EvaluatorOptimizer — Iterative generate -> critique refinement loop
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from harness.config import RoleModelConfig, RubricThresholdsConfig
from harness.llm.base import LLMProvider
from harness.llm.factory import create_provider
from harness.llm.mock import ScriptedMockProvider
from harness.schemas import (
    ChatMessage,
    EvaluationVerdict,
    FeatureItem,
    RubricScores,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 1. Routing Pattern: Dynamic Model Complexity Router
# ---------------------------------------------------------------------------


class ComplexityRouter:
    """
    Routes tasks dynamically between fast/cost-efficient models and frontier models.
    Rules:
      - If a feature failed QA on a prior attempt (`attempts > 0`), ALWAYS escalate to the primary/frontier model.
      - If `complexity == 'low'` and `role_cfg.fast_model` is configured, route to `fast_model`.
      - Otherwise use primary `role_cfg.model`.
    """

    def __init__(
        self,
        role_cfg: RoleModelConfig,
        enabled: bool = True,
        shared_mock: ScriptedMockProvider | None = None,
    ) -> None:
        self.role_cfg = role_cfg
        self.enabled = enabled
        self.shared_mock = shared_mock
        self._primary = create_provider(role_cfg, shared_mock=shared_mock)
        self._fast: LLMProvider | None = (
            create_provider(
                role_cfg.model_copy(update={"model": role_cfg.fast_model, "thinking_budget_tokens": 0}),
                shared_mock=shared_mock,
            )
            if role_cfg.fast_model
            else None
        )

    def select_for_feature(self, feature: FeatureItem) -> LLMProvider:
        if not self.enabled or self._fast is None:
            return self._primary
        if feature.attempts > 0 or feature.complexity in ("medium", "high"):
            return self._primary
        return self._fast

    @property
    def primary(self) -> LLMProvider:
        return self._primary

    @property
    def fast_or_primary(self) -> LLMProvider:
        return self._fast or self._primary


# ---------------------------------------------------------------------------
# 2. Prompt Chaining Pattern (with Programmatic Gate Checks)
# ---------------------------------------------------------------------------


@dataclass
class ChainStep:
    name: str
    system_prompt: str
    build_prompt: Callable[[str], str]
    gate_check: Callable[[str], tuple[bool, str]] | None = None


class PromptChain:
    """Executes a deterministic chain of LLM calls gated by programmatic validation."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    async def execute(self, initial_input: str, steps: list[ChainStep]) -> list[str]:
        outputs: list[str] = []
        current = initial_input
        for step in steps:
            resp = await self.provider.generate(
                system_prompt=step.system_prompt,
                messages=[ChatMessage(role="user", content=step.build_prompt(current))],
            )
            text = resp.content
            if step.gate_check is not None:
                ok, reason = step.gate_check(text)
                if not ok:
                    raise ValueError(f"PromptChain gate failed at step '{step.name}': {reason}")
            outputs.append(text)
            current = text
        return outputs


# ---------------------------------------------------------------------------
# 3. Parallelization Pattern A: Sectioning
# ---------------------------------------------------------------------------


async def run_parallel_sectioning(
    items: list[T],
    worker_fn: Callable[[T], Awaitable[str]],
    max_concurrency: int = 4,
) -> list[str]:
    """Run independent subtasks concurrently bounded by an asyncio Semaphore."""
    sem = asyncio.Semaphore(max(1, max_concurrency))

    async def _guarded(item: T) -> str:
        async with sem:
            return await worker_fn(item)

    return list(await asyncio.gather(*(_guarded(i) for i in items)))


# ---------------------------------------------------------------------------
# 4. Parallelization Pattern B: Multi-Judge Voting Panel
# ---------------------------------------------------------------------------


async def run_voting_evaluators(
    judge_runner: Callable[[int], Awaitable[tuple[EvaluationVerdict, int]]],
    num_judges: int,
    thresholds: RubricThresholdsConfig,
) -> tuple[EvaluationVerdict, int]:
    """
    Execute `num_judges` independent Adversarial Evaluators in parallel and synthesize
    their scores & defects via conservative consensus voting!
    """
    if num_judges <= 1:
        return await judge_runner(1)

    results = await asyncio.gather(*(judge_runner(i) for i in range(1, num_judges + 1)))
    verdicts = [r[0] for r in results]
    total_tokens = sum(r[1] for r in results)

    # Aggregate rubric scores by taking the mean across judges, while collecting union of concrete defects
    n = len(verdicts)
    avg_scores = RubricScores(
        functional_correctness=round(sum(v.scores.functional_correctness for v in verdicts) / n, 2),
        acceptance_criteria_coverage=round(
            sum(v.scores.acceptance_criteria_coverage for v in verdicts) / n, 2
        ),
        verification_evidence=round(sum(v.scores.verification_evidence for v in verdicts) / n, 2),
        code_quality_and_safety=round(sum(v.scores.code_quality_and_safety for v in verdicts) / n, 2),
        product_depth_and_ux=round(sum(v.scores.product_depth_and_ux for v in verdicts) / n, 2),
    )

    pass_votes = sum(1 for v in verdicts if v.passed)
    majority_passed = pass_votes > (n // 2)
    floor_violations = avg_scores.check_hard_thresholds(thresholds)

    all_defects: list[str] = []
    for v in verdicts:
        for d in v.defects_found:
            if d not in all_defects:
                all_defects.append(d)
    for fv in floor_violations:
        if fv not in all_defects:
            all_defects.append(f"Hard threshold violation: {fv}")

    all_cmds = list(
        dict.fromkeys(cmd for v in verdicts for cmd in v.independent_commands_executed)
    )
    feedback = f"[Voting Panel: {pass_votes}/{n} judges voted PASS] " + " | ".join(
        f"Judge#{idx}: {v.actionable_feedback}" for idx, v in enumerate(verdicts, 1)
    )

    return (
        EvaluationVerdict(
            feature_id=verdicts[0].feature_id,
            passed=(majority_passed and not floor_violations),
            scores=avg_scores,
            independent_commands_executed=all_cmds,
            defects_found=all_defects,
            actionable_feedback=feedback,
        ),
        total_tokens,
    )


# ---------------------------------------------------------------------------
# 5. Evaluator-Optimizer Pattern (Generic Closed-Loop Refinement)
# ---------------------------------------------------------------------------


@dataclass
class OptimizationResult(Generic[T]):
    artifact: T
    iterations: int
    approved: bool
    final_critique: str


async def run_evaluator_optimizer_loop(
    *,
    generate_fn: Callable[[str | None], Awaitable[T]],
    evaluate_fn: Callable[[T], Awaitable[tuple[bool, str]]],
    max_iterations: int = 3,
) -> OptimizationResult[T]:
    """Generic Anthropic Evaluator-Optimizer loop for refining any artifact against a critic."""
    feedback: str | None = None
    last_artifact: T | None = None
    last_critique = ""

    for iteration in range(1, max_iterations + 1):
        artifact = await generate_fn(feedback)
        last_artifact = artifact
        approved, critique = await evaluate_fn(artifact)
        last_critique = critique
        if approved:
            return OptimizationResult(
                artifact=artifact,
                iterations=iteration,
                approved=True,
                final_critique=critique,
            )
        feedback = critique

    assert last_artifact is not None
    return OptimizationResult(
        artifact=last_artifact,
        iterations=max_iterations,
        approved=False,
        final_critique=last_critique,
    )
