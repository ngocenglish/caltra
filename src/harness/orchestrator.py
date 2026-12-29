"""
Full Anthropic Shift-Change & Managed Agents Orchestrator:
  1. Planner               -> Out-of-Context Blueprint (.harness/spec.md + feature_list.json)
  2. Initializer           -> Baseline scaffolding + smoke-tested runner + Git root checkpoint
  3. Sprint Contract       -> Bidirectional Generator <-> Evaluator contract negotiation
  4. Generator (Routed)    -> ComplexityRouter selects fast vs frontier model in fresh context
  5. Adversarial Evaluator -> 5D Hard-Floor Rubric + Multi-Judge Voting + Playwright/Runtime QA
  6. Parallel Worktrees    -> Concurrent execution of independent features in isolated Git Worktrees
  7. Telemetry & Hooks     -> Durable event logs, USD cost ledger, PreSprint/PostSprint hooks
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from harness.agents.roles import (
    negotiate_sprint_contract,
    run_evaluator_session,
    run_generator_session,
    run_initializer_session,
    run_planner_session,
)
from harness.config import HarnessConfig
from harness.core.approvals import ApprovalGate
from harness.core.hooks import HookEngine
from harness.core.loop import EventCallback, SessionResult
from harness.llm.factory import create_provider
from harness.llm.mock import ScriptedMockProvider
from harness.memory.git_ops import GitCheckpointManager
from harness.memory.store import FeatureIntegrityError, OutOfContextMemory
from harness.schemas import (
    Attachment,
    EvaluationVerdict,
    FeatureItem,
    FeatureListArtifact,
    GeneratorSubmission,
    SprintContract,
    TokenUsage,
)
from harness.session.events import TelemetryEntry, TelemetryLedger, estimate_cost_usd
from harness.workflows.patterns import ComplexityRouter, run_voting_evaluators


@dataclass
class SprintOutcome:
    sprint_number: int
    feature_id: str
    feature_title: str
    passed: bool
    weighted_score: float
    hard_floor_violations: list[str] = field(default_factory=list)
    defects: list[str] = field(default_factory=list)
    commit_sha: str | None = None
    tokens_used: int = 0
    model_used: str = ""
    negotiated_contract: bool = False


@dataclass
class PipelineReport:
    project_name: str
    workspace: Path
    completed_all: bool
    sprints_executed: int
    passing_features: int
    total_features: int
    total_tokens_used: int
    estimated_cost_usd: float = 0.0
    outcomes: list[SprintOutcome] = field(default_factory=list)


class HarnessOrchestrator:
    """Deterministic Governance Layer driving isolated LLM shifts over persistent state."""

    def __init__(
        self,
        workspace_root: Path,
        config: HarnessConfig,
        *,
        on_event: EventCallback | None = None,
        shared_mock: ScriptedMockProvider | None = None,
        approval_gate: ApprovalGate | None = None,
        disabled_plugins: set[str] | None = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.config = config
        self.on_event = on_event
        self.approval_gate = approval_gate
        self.disabled_plugins = set(disabled_plugins or ())
        self.memory = OutOfContextMemory(self.workspace_root)
        self.git = GitCheckpointManager(self.workspace_root)
        self.telemetry = TelemetryLedger(self.memory.harness_dir)
        self.hook_engine = HookEngine(self.workspace_root, config.hooks, config.sandbox)
        self.screenshots_dir = self.memory.harness_dir / "screenshots"

        # Keep legacy `pass_score_threshold` synced if caller customized it
        if config.harness.pass_score_threshold != 7.5 and config.rubric.weighted_pass_threshold == 7.5:
            config.rubric.weighted_pass_threshold = config.harness.pass_score_threshold

        mock_instance = shared_mock or ScriptedMockProvider()
        self.planner_llm = create_provider(config.roles.planner, shared_mock=mock_instance)
        self.initializer_llm = create_provider(config.roles.initializer, shared_mock=mock_instance)
        self.generator_router = ComplexityRouter(
            config.roles.generator,
            enabled=config.harness.enable_complexity_routing,
            shared_mock=mock_instance,
        )
        self.evaluator_llm = create_provider(config.roles.evaluator, shared_mock=mock_instance)

    # ------------------------------------------------------------------
    # Phase 1: Planning
    # ------------------------------------------------------------------
    async def run_planning_phase(
        self,
        goal: str,
        initial_attachments: list[Attachment] | None = None,
    ) -> tuple[FeatureListArtifact, int]:
        self.memory.ensure_dirs()
        self.git.ensure_repo()
        self._emit("phase_start", {"phase": "planner", "model": self.planner_llm.model_name})

        plan, session = await run_planner_session(
            goal=goal,
            workspace_root=self.workspace_root,
            provider=self.planner_llm,
            cfg=self.config,
            logs_dir=self.memory.logs_dir,
            hook_engine=self.hook_engine,
            approval_gate=self.approval_gate,
            initial_attachments=initial_attachments,
            disabled_plugins=self.disabled_plugins,
            on_event=self.on_event,
        )
        self._record_telemetry(session, self.planner_llm.model_name)

        normalized_features: list[FeatureItem] = []
        for idx, feat in enumerate(plan.proposed_features, start=1):
            fid = feat.id or f"F-{idx:03d}"
            normalized_features.append(
                feat.model_copy(
                    update={
                        "id": fid,
                        "status": "failing",
                        "attempts": 0,
                        "last_evaluator_feedback": None,
                        "commit_sha": None,
                    }
                )
            )

        artifact = FeatureListArtifact(
            project_name=plan.project_name,
            goal=goal,
            verification_command=plan.verification_command,
            dev_server_command=plan.dev_server_command,
            dev_server_url=plan.dev_server_url,
            features=normalized_features,
        )
        self.memory.write_spec(plan.architecture_markdown)
        self.memory.save_feature_list(artifact)
        self.memory.append_progress(
            "Phase 1: Architecture & Feature Plan Created",
            f"- **Project:** `{plan.project_name}`\n"
            f"- **Tech Stack:** {', '.join(plan.tech_stack)}\n"
            f"- **Verification Command:** `{plan.verification_command}`\n"
            f"- **Atomic Features Planned:** {len(normalized_features)}",
        )

        tokens = session.total_input_tokens + session.total_output_tokens
        self._emit(
            "phase_complete",
            {
                "phase": "planner",
                "project_name": plan.project_name,
                "feature_count": len(normalized_features),
                "tokens": tokens,
            },
        )
        return artifact, tokens

    # ------------------------------------------------------------------
    # Phase 2: Workspace Initialization
    # ------------------------------------------------------------------
    async def run_initialization_phase(self) -> int:
        artifact = self.memory.load_feature_list()
        spec_md = self.memory.read_spec()
        self._emit("phase_start", {"phase": "initializer", "model": self.initializer_llm.model_name})

        submission, session = await run_initializer_session(
            goal=artifact.goal,
            spec_markdown=spec_md,
            verification_command=artifact.verification_command,
            features=artifact.features,
            workspace_root=self.workspace_root,
            provider=self.initializer_llm,
            cfg=self.config,
            logs_dir=self.memory.logs_dir,
            hook_engine=self.hook_engine,
            approval_gate=self.approval_gate,
            disabled_plugins=self.disabled_plugins,
            on_event=self.on_event,
        )
        self._record_telemetry(session, self.initializer_llm.model_name)

        if submission.verification_command and submission.verification_command != artifact.verification_command:
            artifact.verification_command = submission.verification_command
            self.memory.save_feature_list(artifact)

        self.memory.append_progress(
            "Phase 2: Workspace Bootstrapped by Initializer",
            f"- **Environment Ready:** `{submission.environment_ready}`\n"
            f"- **Verification Command:** `{artifact.verification_command}`\n"
            f"- **Scaffolded Files:** {', '.join(submission.scaffolded_files) or '(none)'}\n"
            f"- **Notes:** {submission.initial_notes}",
        )

        sha = None
        if self.config.harness.auto_git_commit:
            sha = self.git.commit_checkpoint("chore(harness): bootstrap workspace and feature_list")

        tokens = session.total_input_tokens + session.total_output_tokens
        self._emit(
            "phase_complete",
            {"phase": "initializer", "commit_sha": sha, "tokens": tokens},
        )
        return tokens

    # ------------------------------------------------------------------
    # Phase 3 & 4: Single Shift-Change Sprint (Contract -> Generator -> Evaluator)
    # ------------------------------------------------------------------
    async def run_next_sprint(self, sprint_number: int = 1) -> SprintOutcome | None:
        artifact = self.memory.load_feature_list()
        feature = artifact.next_runnable_feature()
        if feature is None:
            return None
        return await self._execute_feature_sprint(
            sprint_number=sprint_number,
            feature=feature,
            artifact=artifact,
            target_workspace=self.workspace_root,
            target_git=self.git,
            is_worktree=False,
        )

    async def _execute_feature_sprint(
        self,
        *,
        sprint_number: int,
        feature: FeatureItem,
        artifact: FeatureListArtifact,
        target_workspace: Path,
        target_git: GitCheckpointManager,
        is_worktree: bool,
    ) -> SprintOutcome:
        await self.hook_engine.dispatch(
            "PreSprint", {"sprint": sprint_number, "feature_id": feature.id}
        )

        selected_gen_llm = self.generator_router.select_for_feature(feature)
        sprint_tokens = 0

        # Step A: Bidirectional Sprint Contract Negotiation (or static contract if disabled)
        if self.config.harness.negotiate_sprint_contracts:
            self._emit(
                "contract_negotiation",
                {"sprint": sprint_number, "feature_id": feature.id},
            )
            contract, neg_sessions = await negotiate_sprint_contract(
                sprint_number=sprint_number,
                feature=feature,
                spec_markdown=self.memory.read_spec(),
                verification_command=artifact.verification_command,
                workspace_root=target_workspace,
                generator_provider=selected_gen_llm,
                evaluator_provider=self.evaluator_llm,
                cfg=self.config,
                logs_dir=self.memory.logs_dir,
                on_event=self.on_event,
            )
            for ns in neg_sessions:
                sprint_tokens += ns.total_input_tokens + ns.total_output_tokens
                self._record_telemetry(ns, selected_gen_llm.model_name, feature.id)
        else:
            contract = self._build_static_sprint_contract(
                sprint_number, feature, artifact.verification_command
            )

        if not is_worktree:
            self.memory.write_sprint_contract(contract)

        pre_generator_snapshot = self.memory.load_feature_list()

        # Step B: Isolated Fresh-Context Generator Shift
        self._emit(
            "sprint_start",
            {
                "sprint": sprint_number,
                "feature_id": feature.id,
                "title": feature.title,
                "attempt": feature.attempts + 1,
                "generator_model": selected_gen_llm.model_name,
                "negotiated": contract.negotiated,
                "worktree": is_worktree,
            },
        )

        gen_sub, gen_session = await run_generator_session(
            feature=feature,
            contract=contract,
            spec_markdown=self.memory.read_spec(),
            recent_progress=self.memory.read_recent_progress(),
            git_log=target_git.recent_log(),
            verification_command=artifact.verification_command,
            workspace_root=target_workspace,
            provider=selected_gen_llm,
            subagent_provider=self.generator_router.fast_or_primary,
            cfg=self.config,
            logs_dir=self.memory.logs_dir,
            screenshots_dir=self.screenshots_dir,
            hook_engine=self.hook_engine,
            approval_gate=self.approval_gate,
            disabled_plugins=self.disabled_plugins,
            on_event=self.on_event,
        )
        sprint_tokens += gen_session.total_input_tokens + gen_session.total_output_tokens
        self._record_telemetry(gen_session, selected_gen_llm.model_name, feature.id)

        tamper_warning = ""
        if not is_worktree:
            try:
                self.memory.enforce_immutable_specs(pre_generator_snapshot)
            except FeatureIntegrityError as exc:
                tamper_warning = f"\n[GUARDRAIL RESTORED TAMPERED STATE]: {exc}"

        git_diff = target_git.diff_summary()

        # Step C: Isolated Read-Only Adversarial Evaluator (Single Judge or Multi-Judge Voting Panel!)
        self._emit(
            "evaluation_start",
            {
                "sprint": sprint_number,
                "feature_id": feature.id,
                "evaluator_model": self.evaluator_llm.model_name,
                "judges": self.config.harness.evaluator_voting_judges,
            },
        )

        async def _run_single_judge(j_idx: int) -> tuple[EvaluationVerdict, int]:
            v, es = await run_evaluator_session(
                feature=feature,
                contract=contract,
                generator_submission=gen_sub,
                git_diff=git_diff,
                spec_markdown=self.memory.read_spec(),
                verification_command=artifact.verification_command,
                workspace_root=target_workspace,
                provider=self.evaluator_llm,
                cfg=self.config,
                logs_dir=self.memory.logs_dir,
                screenshots_dir=self.screenshots_dir,
                hook_engine=self.hook_engine,
                on_event=self.on_event,
                judge_index=j_idx,
            )
            self._record_telemetry(es, self.evaluator_llm.model_name, feature.id)
            return v, (es.total_input_tokens + es.total_output_tokens)

        verdict, eval_tokens = await run_voting_evaluators(
            _run_single_judge,
            num_judges=self.config.harness.evaluator_voting_judges,
            thresholds=self.config.rubric,
        )
        sprint_tokens += eval_tokens

        # Step D: Enforce Hard Per-Dimension Rubric Floors Deterministically!
        floor_violations = verdict.scores.check_hard_thresholds(self.config.rubric)
        weighted = verdict.scores.weighted_average
        approved = verdict.passed and len(floor_violations) == 0

        if is_worktree:
            # In worktree mode, commit on worktree branch if approved; main repo merge happens in wave coordinator
            wt_sha = None
            if approved:
                wt_sha = target_git.commit_checkpoint(
                    f"feat({feature.id.lower()}): {feature.title} [qa={weighted}/10]"
                )
            await self.hook_engine.dispatch(
                "PostSprint", {"sprint": sprint_number, "feature_id": feature.id, "passed": approved}
            )
            return SprintOutcome(
                sprint_number=sprint_number,
                feature_id=feature.id,
                feature_title=feature.title,
                passed=approved,
                weighted_score=weighted,
                hard_floor_violations=floor_violations,
                defects=[*verdict.defects_found, *(f"Floor: {v}" for v in floor_violations)],
                commit_sha=wt_sha,
                tokens_used=sprint_tokens,
                model_used=selected_gen_llm.model_name,
                negotiated_contract=contract.negotiated,
            )

        if approved:
            outcome = self._finalize_approved_sprint(
                sprint_number=sprint_number,
                feature=feature,
                gen_summary=gen_sub.summary_of_changes,
                handoff_notes=gen_sub.handoff_notes_for_next_shift,
                verdict=verdict,
                weighted_score=weighted,
                sprint_tokens=sprint_tokens,
                model_used=selected_gen_llm.model_name,
                negotiated=contract.negotiated,
            )
        else:
            outcome = self._finalize_rejected_sprint(
                sprint_number=sprint_number,
                feature=feature,
                verdict=verdict,
                floor_violations=floor_violations,
                weighted_score=weighted,
                tamper_warning=tamper_warning,
                sprint_tokens=sprint_tokens,
                model_used=selected_gen_llm.model_name,
                negotiated=contract.negotiated,
            )

        await self.hook_engine.dispatch(
            "PostSprint", {"sprint": sprint_number, "feature_id": feature.id, "passed": approved}
        )
        return outcome

    # ------------------------------------------------------------------
    # Parallel Git Worktree Wave Execution (for 2+ Independent Features)
    # ------------------------------------------------------------------
    async def _run_parallel_worktree_wave(
        self, start_sprint_num: int, batch: list[FeatureItem]
    ) -> list[SprintOutcome]:
        artifact = self.memory.load_feature_list()
        wt_root = self.memory.harness_dir / "worktrees"
        worktree_specs: list[tuple[int, FeatureItem, str, Path, GitCheckpointManager]] = []

        for offset, feat in enumerate(batch):
            s_num = start_sprint_num + offset
            branch = f"harness-{feat.id.lower()}-s{s_num}"
            wt_path = wt_root / f"wt_{feat.id.lower()}"
            self.git.create_worktree(branch, wt_path)
            worktree_specs.append((s_num, feat, branch, wt_path, GitCheckpointManager(wt_path)))

        try:
            raw_outcomes = await asyncio.gather(
                *(
                    self._execute_feature_sprint(
                        sprint_number=s_num,
                        feature=feat,
                        artifact=artifact,
                        target_workspace=wt_path,
                        target_git=wt_git,
                        is_worktree=True,
                    )
                    for s_num, feat, _br, wt_path, wt_git in worktree_specs
                )
            )

            final_outcomes: list[SprintOutcome] = []
            for (s_num, feat, branch, _wt_path, _wt_git), out in zip(
                worktree_specs, raw_outcomes, strict=True
            ):
                if out.passed:
                    merged_ok, sha_or_err = self.git.merge_worktree_branch(
                        branch, f"Merge parallel worktree {feat.id}: {feat.title}"
                    )
                    if merged_ok:
                        self.memory.update_feature_state(
                            feat.id,
                            status="passing",
                            increment_attempt=True,
                            evaluator_feedback=f"PASSED in parallel worktree ({out.weighted_score}/10)",
                            commit_sha=sha_or_err,
                        )
                        self.memory.append_progress(
                            f"Parallel Sprint #{s_num} — {feat.id} PASSED & MERGED ({out.weighted_score}/10)",
                            f"- **Branch Merged:** `{branch}` -> `{sha_or_err}`",
                        )
                        if self.config.harness.auto_git_commit:
                            self.git.commit_checkpoint(f"chore(harness): record parallel pass for {feat.id}")
                        out.commit_sha = sha_or_err
                        self._emit(
                            "sprint_passed",
                            {"sprint": s_num, "feature_id": feat.id, "score": out.weighted_score, "commit_sha": sha_or_err},
                        )
                    else:
                        out.passed = False
                        out.defects.append(f"Git merge conflict with sibling feature: {sha_or_err}")
                        self.memory.update_feature_state(
                            feat.id,
                            status="failing",
                            increment_attempt=False,
                            evaluator_feedback=f"Merge conflict after parallel sprint; re-run sequentially on updated HEAD:\n{sha_or_err}",
                        )
                else:
                    next_tries = feat.attempts + 1
                    next_st = "blocked" if next_tries >= self.config.harness.max_retries_per_feature else "failing"
                    self.memory.update_feature_state(
                        feat.id,
                        status=next_st,
                        increment_attempt=True,
                        evaluator_feedback="\n".join(out.defects),
                    )
                    self._emit(
                        "sprint_rejected",
                        {"sprint": s_num, "feature_id": feat.id, "score": out.weighted_score, "next_status": next_st, "defects": out.defects},
                    )
                final_outcomes.append(out)
            return final_outcomes
        finally:
            for _s, _f, branch, wt_path, _wg in worktree_specs:
                self.git.remove_worktree(wt_path, branch)

    # ------------------------------------------------------------------
    # Full End-to-End Autonomous Execution
    # ------------------------------------------------------------------
    async def run_full_pipeline(
        self,
        goal: str,
        initial_attachments: list[Attachment] | None = None,
    ) -> PipelineReport:
        total_tokens = 0
        if not self.memory.is_initialized():
            _, plan_tokens = await self.run_planning_phase(
                goal, initial_attachments=initial_attachments
            )
            total_tokens += plan_tokens
            init_tokens = await self.run_initialization_phase()
            total_tokens += init_tokens

        outcomes: list[SprintOutcome] = []
        sprint_cursor = 1
        max_workers = max(1, self.config.harness.parallel_worktree_workers)

        while sprint_cursor <= self.config.harness.max_sprints:
            artifact = self.memory.load_feature_list()
            runnable = artifact.runnable_features()
            if not runnable:
                break

            if max_workers >= 2 and len(runnable) >= 2:
                batch = runnable[: min(max_workers, self.config.harness.max_sprints - sprint_cursor + 1)]
                wave_outcomes = await self._run_parallel_worktree_wave(sprint_cursor, batch)
                outcomes.extend(wave_outcomes)
                total_tokens += sum(o.tokens_used for o in wave_outcomes)
                sprint_cursor += len(wave_outcomes)
            else:
                outcome = await self.run_next_sprint(sprint_number=sprint_cursor)
                if outcome is None:
                    break
                outcomes.append(outcome)
                total_tokens += outcome.tokens_used
                sprint_cursor += 1

        final_artifact = self.memory.load_feature_list()
        counts = final_artifact.summary_counts()
        telem = self.telemetry.summary()
        return PipelineReport(
            project_name=final_artifact.project_name,
            workspace=self.workspace_root,
            completed_all=(counts["passing"] == counts["total"] and counts["total"] > 0),
            sprints_executed=len(outcomes),
            passing_features=counts["passing"],
            total_features=counts["total"],
            total_tokens_used=total_tokens,
            estimated_cost_usd=float(telem["total_estimated_cost_usd"]),
            outcomes=outcomes,
        )

    # ------------------------------------------------------------------
    # Standalone Adversarial QA Audit on Current Working Tree
    # ------------------------------------------------------------------
    async def evaluate_feature_now(self, feature_id: str | None = None) -> EvaluationVerdict:
        artifact = self.memory.load_feature_list()
        target = (
            next((f for f in artifact.features if f.id == feature_id), None)
            if feature_id
            else artifact.next_runnable_feature() or artifact.features[0]
        )
        if target is None:
            raise ValueError(f"Feature '{feature_id}' not found.")

        contract = self._build_static_sprint_contract(0, target, artifact.verification_command)
        placeholder_sub = GeneratorSubmission(
            feature_id=target.id,
            ready_for_qa=True,
            summary_of_changes="Manual / standalone evaluation requested via CLI.",
        )
        verdict, es = await run_evaluator_session(
            feature=target,
            contract=contract,
            generator_submission=placeholder_sub,
            git_diff=self.git.diff_summary(),
            spec_markdown=self.memory.read_spec(),
            verification_command=artifact.verification_command,
            workspace_root=self.workspace_root,
            provider=self.evaluator_llm,
            cfg=self.config,
            logs_dir=self.memory.logs_dir,
            screenshots_dir=self.screenshots_dir,
            hook_engine=self.hook_engine,
            on_event=self.on_event,
        )
        self._record_telemetry(es, self.evaluator_llm.model_name, target.id)
        return verdict

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    def _record_telemetry(
        self, session: SessionResult, model: str, feature_id: str | None = None
    ) -> None:
        usage = TokenUsage(
            input_tokens=session.total_input_tokens,
            output_tokens=session.total_output_tokens,
            thinking_tokens=session.total_thinking_tokens,
        )
        self.telemetry.record(
            TelemetryEntry(
                session_id=session.session_id,
                role=session.role_name,
                model=model,
                feature_id=feature_id,
                turns=session.turns_used,
                input_tokens=session.total_input_tokens,
                output_tokens=session.total_output_tokens,
                thinking_tokens=session.total_thinking_tokens,
                compactions=session.compactions_performed,
                estimated_cost_usd=estimate_cost_usd(model, usage),
            )
        )

    @staticmethod
    def _build_static_sprint_contract(
        sprint_number: int, feature: FeatureItem, verification_command: str
    ) -> SprintContract:
        verify_cmds = list(dict.fromkeys([verification_command, *feature.verification_steps]))
        return SprintContract(
            sprint_number=sprint_number,
            feature_id=feature.id,
            feature_title=feature.title,
            negotiated=False,
            scope_boundaries=[
                f"Implement ONLY feature {feature.id} ({feature.title}).",
                "Do NOT implement unscheduled downstream features.",
                "Do NOT break existing tests from previously passing features.",
                "Do NOT modify .harness/ control artifacts directly.",
            ],
            required_verification_commands=verify_cmds,
            definition_of_done=[
                *feature.acceptance_criteria,
                f"Automated verification command `{verification_command}` exits with code 0.",
            ],
        )

    def _finalize_approved_sprint(
        self,
        *,
        sprint_number: int,
        feature: FeatureItem,
        gen_summary: str,
        handoff_notes: str,
        verdict: EvaluationVerdict,
        weighted_score: float,
        sprint_tokens: int,
        model_used: str,
        negotiated: bool,
    ) -> SprintOutcome:
        self.memory.update_feature_state(
            feature.id,
            status="passing",
            increment_attempt=True,
            evaluator_feedback=f"PASSED ({weighted_score}/10): {verdict.actionable_feedback}",
        )
        self.memory.append_progress(
            f"Sprint #{sprint_number} — {feature.id} PASSED ({weighted_score}/10)",
            f"- **Feature:** {feature.title} (model=`{model_used}`)\n"
            f"- **Summary:** {gen_summary}\n"
            f"- **QA Verdict:** {verdict.actionable_feedback}\n"
            f"- **Handoff Notes:** {handoff_notes or 'None'}",
        )

        sha = None
        if self.config.harness.auto_git_commit:
            sha = self.git.commit_checkpoint(
                f"feat({feature.id.lower()}): {feature.title} [qa={weighted_score}/10]"
            )
            if sha:
                self.memory.update_feature_state(feature.id, status="passing", commit_sha=sha)
                self.git.commit_checkpoint(f"chore(harness): record commit sha for {feature.id}")

        self._emit(
            "sprint_passed",
            {
                "sprint": sprint_number,
                "feature_id": feature.id,
                "score": weighted_score,
                "commit_sha": sha,
            },
        )
        return SprintOutcome(
            sprint_number=sprint_number,
            feature_id=feature.id,
            feature_title=feature.title,
            passed=True,
            weighted_score=weighted_score,
            commit_sha=sha,
            tokens_used=sprint_tokens,
            model_used=model_used,
            negotiated_contract=negotiated,
        )

    def _finalize_rejected_sprint(
        self,
        *,
        sprint_number: int,
        feature: FeatureItem,
        verdict: EvaluationVerdict,
        floor_violations: list[str],
        weighted_score: float,
        tamper_warning: str,
        sprint_tokens: int,
        model_used: str,
        negotiated: bool,
    ) -> SprintOutcome:
        next_attempt_count = feature.attempts + 1
        exhausted = next_attempt_count >= self.config.harness.max_retries_per_feature
        next_status = "blocked" if exhausted else "failing"

        combined_defects = list(verdict.defects_found)
        for fv in floor_violations:
            msg = f"Hard Rubric Floor Violation: {fv}"
            if msg not in combined_defects:
                combined_defects.append(msg)

        defects_bullet = "\n".join(f"  - {d}" for d in combined_defects) or "  - Score below threshold"
        consolidated_feedback = (
            f"QA Score: {weighted_score}/10 (threshold {self.config.rubric.weighted_pass_threshold}).\n"
            f"Defects & Floor Violations:\n{defects_bullet}\n"
            f"Required Fixes: {verdict.actionable_feedback}{tamper_warning}"
        )

        if self.config.harness.rollback_on_hard_failure:
            self.git.rollback_to_head()

        self.memory.update_feature_state(
            feature.id,
            status=next_status,
            increment_attempt=True,
            evaluator_feedback=consolidated_feedback,
        )
        self.memory.append_progress(
            f"Sprint #{sprint_number} — {feature.id} REJECTED BY QA ({weighted_score}/10, attempt {next_attempt_count})",
            f"- **Next Status:** `{next_status}`\n"
            f"- **Defects Found:**\n{defects_bullet}\n"
            f"- **Actionable Fixes for Next Shift:** {verdict.actionable_feedback}",
        )

        self._emit(
            "sprint_rejected",
            {
                "sprint": sprint_number,
                "feature_id": feature.id,
                "score": weighted_score,
                "next_status": next_status,
                "defects": combined_defects,
            },
        )
        return SprintOutcome(
            sprint_number=sprint_number,
            feature_id=feature.id,
            feature_title=feature.title,
            passed=False,
            weighted_score=weighted_score,
            hard_floor_violations=floor_violations,
            defects=combined_defects,
            tokens_used=sprint_tokens,
            model_used=model_used,
            negotiated_contract=negotiated,
        )

    def _emit(self, event: str, data: dict[str, object]) -> None:
        if self.on_event is not None:
            self.on_event(event, data)
