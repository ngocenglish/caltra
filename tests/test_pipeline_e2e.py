"""End-to-end test of the 4-Role Pipeline including Adversarial QA rejection & self-healing."""

from __future__ import annotations

from pathlib import Path

import pytest

from harness.config import HarnessConfig
from harness.orchestrator import HarnessOrchestrator


@pytest.mark.asyncio
async def test_full_4_role_pipeline_with_qa_rejection_and_self_healing(tmp_path: Path) -> None:
    workspace = tmp_path / "ledger_project"
    cfg = HarnessConfig().with_single_provider("mock", "mock-harness-demo")

    events: list[str] = []
    orchestrator = HarnessOrchestrator(
        workspace,
        cfg,
        on_event=lambda evt, _data: events.append(evt),
    )

    report = await orchestrator.run_full_pipeline(
        "Build a Safe Arithmetic & Transaction Ledger Python library."
    )

    # Pipeline should execute 3 sprints:
    #   Sprint 1: F-001 Attempt 1 -> REJECTED by Adversarial Evaluator (div by zero returned None)
    #   Sprint 2: F-001 Attempt 2 -> APPROVED by Adversarial Evaluator (raises ValueError)
    #   Sprint 3: F-002 Attempt 1 -> APPROVED by Adversarial Evaluator
    assert report.completed_all is True
    assert report.total_features == 2
    assert report.passing_features == 2
    assert report.sprints_executed == 3

    assert report.outcomes[0].feature_id == "F-001"
    assert report.outcomes[0].passed is False
    assert any("Division by zero" in d for d in report.outcomes[0].defects)

    assert report.outcomes[1].feature_id == "F-001"
    assert report.outcomes[1].passed is True
    assert report.outcomes[1].commit_sha is not None

    assert report.outcomes[2].feature_id == "F-002"
    assert report.outcomes[2].passed is True
    assert report.outcomes[2].commit_sha is not None

    # Verify generated software artifacts & out-of-context memory on disk
    assert (workspace / "ledger" / "calc.py").exists()
    assert (workspace / "ledger" / "book.py").exists()
    assert (workspace / "tests" / "test_calc.py").exists()
    assert (workspace / "tests" / "test_book.py").exists()
    assert (workspace / ".harness" / "spec.md").exists()
    assert (workspace / ".harness" / "feature_list.json").exists()
    assert (workspace / ".harness" / "sprint_contract.json").exists()
    progress_text = (workspace / ".harness" / "progress.md").read_text(encoding="utf-8")
    assert "REJECTED BY QA" in progress_text
    assert "PASSED" in progress_text

    # Verify decoupled JSONL trajectory logs exist for planner, initializer, contract negotiation, generator, evaluator
    assert all(o.negotiated_contract is True for o in report.outcomes)
    log_files = list((workspace / ".harness" / "logs").glob("*.jsonl"))
    assert len(log_files) == 14  # 1 plan + 1 init + 3 sprints * (2 contract + 1 gen + 1 eval)
