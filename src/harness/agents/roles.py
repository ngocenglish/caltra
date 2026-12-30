"""
Concrete runners for the 4 Anthropic Harness roles + Bidirectional Sprint Contract Negotiation.
Automatically wires:
- Hierarchical project rules (`HARNESS.md` / `CLAUDE.md` / `.harness/rules/*.md`)
- Least-privilege filesystem tools (`read_only=True` for Planner & Adversarial Evaluator)
- Credential-scrubbed shell, managed `DevServerManager`, `browser_e2e_audit`, `delegate_subagent`
- External `MCPManager` (`[[mcp_servers]]`) and `HookEngine` (`PreToolUse`, `PostToolUse`, `OnStop`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from harness.agents.prompts import (
    CONTRACT_PROPOSER_SYSTEM_PROMPT,
    CONTRACT_REVIEWER_SYSTEM_PROMPT,
    EVALUATOR_SYSTEM_PROMPT,
    GENERATOR_SYSTEM_PROMPT,
    INITIALIZER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
)
from harness.config import HarnessConfig
from harness.core.approvals import ApprovalGate
from harness.core.hooks import HookEngine
from harness.core.loop import AgentLoop, EventCallback, SessionResult
from harness.llm.base import LLMProvider
from harness.mcp.client import MCPManager
from harness.memory.auto_memory import AutoMemoryStore
from harness.memory.project_rules import load_project_rules
from harness.plugins.manager import PluginManager
from harness.schemas import (
    Attachment,
    EvaluationVerdict,
    FeatureItem,
    GeneratorSubmission,
    InitializerSubmission,
    PlannerOutput,
    SprintContract,
    SprintContractProposal,
    SprintContractReview,
)
from harness.tools.base import ToolRegistry
from harness.tools.browser import register_browser_qa_tools
from harness.tools.code_intel import register_code_intel_tools
from harness.tools.filesystem import register_filesystem_tools
from harness.tools.shell import DevServerManager, register_execution_tools
from harness.tools.subagent import register_subagent_tool
from harness.tools.web_tools import register_web_tools


def _register_pydantic_terminal_tool(
    registry: ToolRegistry,
    *,
    name: str,
    description: str,
    schema_cls: type[Any],
) -> None:
    """Register a terminal submission tool backed by Pydantic validation."""

    async def _validate_and_accept(args: dict[str, Any]) -> str:
        schema_cls.model_validate(args)
        return f"Accepted structured submission via {name}."

    json_schema = _inline_json_schema_defs(schema_cls.model_json_schema())
    registry.register(
        name=name,
        description=description,
        parameters=json_schema,
        handler=_validate_and_accept,
        is_terminal=True,
    )


def _inline_json_schema_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline Pydantic `$defs` / `$ref` references for universal LLM tool-calling compatibility."""
    defs = schema.get("$defs", {})

    def _resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = str(node["$ref"]).split("/")[-1]
                return _resolve(defs.get(ref_name, {}))
            return {k: _resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [_resolve(item) for item in node]
        return node

    resolved = _resolve(schema)
    if isinstance(resolved, dict):
        resolved.setdefault("type", "object")
    return resolved


def _with_project_rules(
    base_prompt: str,
    workspace_root: Path,
    cfg: HarnessConfig,
    disabled_plugins: set[str] | None = None,
) -> str:
    out = base_prompt
    if cfg.harness.load_project_rules_md:
        out += load_project_rules(workspace_root)
    out += AutoMemoryStore(workspace_root).render_for_prompt()
    out += PluginManager(workspace_root, disabled_ids=disabled_plugins).collect_prompt_addons()
    return out


# ---------------------------------------------------------------------------
# Role 1: Planner Agent
# ---------------------------------------------------------------------------


async def run_planner_session(
    *,
    goal: str,
    workspace_root: Path,
    provider: LLMProvider,
    cfg: HarnessConfig,
    logs_dir: Path,
    hook_engine: HookEngine | None = None,
    approval_gate: ApprovalGate | None = None,
    initial_attachments: list[Attachment] | None = None,
    disabled_plugins: set[str] | None = None,
    on_event: EventCallback | None = None,
) -> tuple[PlannerOutput, SessionResult]:
    registry = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
    register_filesystem_tools(registry, workspace_root, read_only=True)
    register_code_intel_tools(registry, workspace_root, cfg.sandbox)
    if cfg.harness.enable_web_tools:
        register_web_tools(registry)
    PluginManager(workspace_root, disabled_ids=disabled_plugins).mount_tools(registry, cfg.sandbox)
    register_subagent_tool(
        registry,
        workspace_root=workspace_root,
        provider=provider,
        cfg=cfg,
        logs_dir=logs_dir,
        on_event=on_event,
    )
    _register_pydantic_terminal_tool(
        registry,
        name="submit_plan",
        description="Submit the architectural blueprint, verification command, and atomic feature list.",
        schema_cls=PlannerOutput,
    )

    loop = AgentLoop(
        role_name="planner",
        provider=provider,
        registry=registry,
        loop_cfg=cfg.loop,
        logs_dir=logs_dir,
        hook_engine=hook_engine,
        approval_gate=approval_gate,
        on_event=on_event,
    )

    prompt = (
        f"## Project Goal\n{goal}\n\n"
        f"## Target Workspace\n`{workspace_root.resolve()}`\n\n"
        "Inspect existing files if any, design a clean architecture, pick a deterministic automated "
        "`verification_command`, break the work into atomic dependency-ordered features (`F-001`, `F-002`, ...), "
        "and invoke `submit_plan`."
    )

    result = await loop.run(
        system_prompt=_with_project_rules(PLANNER_SYSTEM_PROMPT, workspace_root, cfg, disabled_plugins),
        initial_user_prompt=prompt,
        initial_attachments=initial_attachments,
        session_tag="plan",
        temperature=cfg.roles.planner.temperature,
        max_tokens=cfg.roles.planner.max_tokens,
        thinking_budget_tokens=cfg.roles.planner.thinking_budget_tokens,
    )
    if not result.completed_via_terminal_tool or not result.terminal_payload:
        raise RuntimeError(
            f"Planner session ended without calling submit_plan (reason={result.stopped_reason})."
        )
    return PlannerOutput.model_validate(result.terminal_payload), result


# ---------------------------------------------------------------------------
# Role 2: Initializer Agent
# ---------------------------------------------------------------------------


async def run_initializer_session(
    *,
    goal: str,
    spec_markdown: str,
    verification_command: str,
    features: list[FeatureItem],
    workspace_root: Path,
    provider: LLMProvider,
    cfg: HarnessConfig,
    logs_dir: Path,
    hook_engine: HookEngine | None = None,
    approval_gate: ApprovalGate | None = None,
    disabled_plugins: set[str] | None = None,
    on_event: EventCallback | None = None,
) -> tuple[InitializerSubmission, SessionResult]:
    registry = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
    register_filesystem_tools(registry, workspace_root, read_only=False)
    register_execution_tools(
        registry,
        workspace_root,
        cfg.sandbox,
        default_verify_command=verification_command,
        verification_timeout_sec=cfg.harness.verification_timeout_sec,
    )
    _register_pydantic_terminal_tool(
        registry,
        name="submit_initialization",
        description="Confirm workspace scaffolding and baseline verification runner are operational.",
        schema_cls=InitializerSubmission,
    )

    loop = AgentLoop(
        role_name="initializer",
        provider=provider,
        registry=registry,
        loop_cfg=cfg.loop,
        logs_dir=logs_dir,
        hook_engine=hook_engine,
        approval_gate=approval_gate,
        on_event=on_event,
    )

    feature_titles = "\n".join(f"- {f.id}: {f.title}" for f in features)
    prompt = (
        f"## Project Goal\n{goal}\n\n"
        f"## Architecture Specification\n{spec_markdown}\n\n"
        f"## Planned Verification Command\n`{verification_command}`\n\n"
        f"## Upcoming Feature Roadmap (DO NOT implement features yet, only scaffold baseline!)\n{feature_titles}\n\n"
        "Scaffold the base repository structure and smoke test, verify `run_verification` passes with exit code 0, "
        "and call `submit_initialization`."
    )

    result = await loop.run(
        system_prompt=_with_project_rules(INITIALIZER_SYSTEM_PROMPT, workspace_root, cfg, disabled_plugins),
        initial_user_prompt=prompt,
        session_tag="init",
        temperature=cfg.roles.initializer.temperature,
        max_tokens=cfg.roles.initializer.max_tokens,
        thinking_budget_tokens=cfg.roles.initializer.thinking_budget_tokens,
    )
    if not result.completed_via_terminal_tool or not result.terminal_payload:
        raise RuntimeError(
            f"Initializer session ended without calling submit_initialization (reason={result.stopped_reason})."
        )
    return InitializerSubmission.model_validate(result.terminal_payload), result


# ---------------------------------------------------------------------------
# Phase 2.5: Bidirectional Sprint Contract Negotiation (Generator <-> Evaluator)
# ---------------------------------------------------------------------------


async def negotiate_sprint_contract(
    *,
    sprint_number: int,
    feature: FeatureItem,
    spec_markdown: str,
    verification_command: str,
    workspace_root: Path,
    generator_provider: LLMProvider,
    evaluator_provider: LLMProvider,
    cfg: HarnessConfig,
    logs_dir: Path,
    on_event: EventCallback | None = None,
    max_rounds: int = 2,
) -> tuple[SprintContract, list[SessionResult]]:
    """
    Generator proposes a SprintContractProposal; Evaluator reviews via SprintContractReview.
    Iterates up to `max_rounds` until mutually signed off.
    """
    sessions: list[SessionResult] = []
    reviewer_feedback = ""
    last_proposal: SprintContractProposal | None = None
    last_review: SprintContractReview | None = None

    short_loop_cfg = cfg.loop.model_copy(update={"max_turns_per_session": 8, "enable_subagents": False})
    criteria_md = "\n".join(f"  {i}. {c}" for i, c in enumerate(feature.acceptance_criteria, 1))

    for round_idx in range(1, max_rounds + 1):
        # 1. Generator Proposes Contract
        prop_reg = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
        register_filesystem_tools(prop_reg, workspace_root, read_only=True)
        _register_pydantic_terminal_tool(
            prop_reg,
            name="submit_contract_proposal",
            description="Submit proposed implementation plan, target files, and test checks for this sprint.",
            schema_cls=SprintContractProposal,
        )
        prop_loop = AgentLoop(
            role_name="contract_proposer",
            provider=generator_provider,
            registry=prop_reg,
            loop_cfg=short_loop_cfg,
            logs_dir=logs_dir,
            on_event=on_event,
        )
        amend_note = f"\n## Evaluator Amendments Required\n{reviewer_feedback}\n" if reviewer_feedback else ""
        prop_res = await prop_loop.run(
            system_prompt=CONTRACT_PROPOSER_SYSTEM_PROMPT,
            initial_user_prompt=(
                f"Propose a Sprint Contract for Feature {feature.id}: {feature.title}\n"
                f"Description: {feature.description}\n"
                f"Acceptance Criteria:\n{criteria_md}\n"
                f"Canonical Verification Command: `{verification_command}`\n"
                f"{amend_note}\n"
                f"Architecture Spec:\n{spec_markdown}"
            ),
            session_tag=f"contract_prop_{feature.id.lower()}_r{round_idx}",
            temperature=0.1,
            max_tokens=4096,
        )
        sessions.append(prop_res)
        if not prop_res.completed_via_terminal_tool or not prop_res.terminal_payload:
            break
        last_proposal = SprintContractProposal.model_validate(prop_res.terminal_payload)

        # 2. Evaluator Reviews Contract
        rev_reg = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
        _register_pydantic_terminal_tool(
            rev_reg,
            name="submit_contract_review",
            description="Approve or request amendments on the Generator's proposed Sprint Contract.",
            schema_cls=SprintContractReview,
        )
        rev_loop = AgentLoop(
            role_name="contract_reviewer",
            provider=evaluator_provider,
            registry=rev_reg,
            loop_cfg=short_loop_cfg,
            logs_dir=logs_dir,
            on_event=on_event,
        )
        rev_res = await rev_loop.run(
            system_prompt=CONTRACT_REVIEWER_SYSTEM_PROMPT,
            initial_user_prompt=(
                f"Review Sprint Contract Proposal for Feature {feature.id}: {feature.title}\n"
                f"Acceptance Criteria:\n{criteria_md}\n\n"
                f"Generator Proposal:\n```json\n{last_proposal.model_dump_json(indent=2)}\n```"
            ),
            session_tag=f"contract_rev_{feature.id.lower()}_r{round_idx}",
            temperature=0.1,
            max_tokens=4096,
        )
        sessions.append(rev_res)
        if not rev_res.completed_via_terminal_tool or not rev_res.terminal_payload:
            break
        last_review = SprintContractReview.model_validate(rev_res.terminal_payload)
        if last_review.approved:
            break
        reviewer_feedback = "\n".join(f"- {a}" for a in last_review.amendments_required)

    verify_cmds = list(
        dict.fromkeys(
            [
                verification_command,
                *feature.verification_steps,
                *(last_proposal.planned_tests_and_e2e_checks if last_proposal else []),
                *(last_review.additional_verification_checks if last_review else []),
            ]
        )
    )
    dod = [
        *feature.acceptance_criteria,
        *(last_review.amendments_required if last_review else []),
        f"Automated verification command `{verification_command}` exits with code 0.",
    ]
    return (
        SprintContract(
            sprint_number=sprint_number,
            feature_id=feature.id,
            feature_title=feature.title,
            negotiated=(last_proposal is not None),
            implementation_plan=(last_proposal.implementation_plan if last_proposal else []),
            scope_boundaries=[
                f"Implement ONLY feature {feature.id} ({feature.title}).",
                "Do NOT implement unscheduled downstream features.",
                "Do NOT break existing tests from previously passing features.",
                "Do NOT modify .harness/ control artifacts directly.",
            ],
            target_files_hint=(last_proposal.files_to_create_or_modify if last_proposal else []),
            required_verification_commands=verify_cmds,
            definition_of_done=dod,
            evaluator_signoff_notes=(last_review.reviewer_notes if last_review else ""),
        ),
        sessions,
    )


# ---------------------------------------------------------------------------
# Role 3: Generator (Coding) Agent — Isolated Fresh Context per Shift
# ---------------------------------------------------------------------------


async def run_generator_session(
    *,
    feature: FeatureItem,
    contract: SprintContract,
    spec_markdown: str,
    recent_progress: str,
    git_log: str,
    verification_command: str,
    workspace_root: Path,
    provider: LLMProvider,
    subagent_provider: LLMProvider | None = None,
    cfg: HarnessConfig,
    logs_dir: Path,
    screenshots_dir: Path,
    hook_engine: HookEngine | None = None,
    approval_gate: ApprovalGate | None = None,
    disabled_plugins: set[str] | None = None,
    on_event: EventCallback | None = None,
) -> tuple[GeneratorSubmission, SessionResult]:
    registry = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
    dev_servers = DevServerManager(workspace_root, cfg.sandbox, logs_dir)
    mcp_manager = MCPManager(cfg.mcp_servers)

    register_filesystem_tools(registry, workspace_root, read_only=False)
    register_execution_tools(
        registry,
        workspace_root,
        cfg.sandbox,
        default_verify_command=verification_command,
        verification_timeout_sec=cfg.harness.verification_timeout_sec,
        dev_server_manager=dev_servers,
    )
    register_code_intel_tools(registry, workspace_root, cfg.sandbox)
    if cfg.harness.enable_web_tools:
        register_web_tools(registry)
    PluginManager(workspace_root, disabled_ids=disabled_plugins).mount_tools(registry, cfg.sandbox)
    if cfg.harness.enable_browser_qa_tools:
        register_browser_qa_tools(registry, screenshots_dir)
    register_subagent_tool(
        registry,
        workspace_root=workspace_root,
        provider=subagent_provider or provider,
        cfg=cfg,
        logs_dir=logs_dir,
        verification_command=verification_command,
        on_event=on_event,
    )
    _register_pydantic_terminal_tool(
        registry,
        name="submit_sprint",
        description="Submit completed implementation and test verification evidence for QA evaluation.",
        schema_cls=GeneratorSubmission,
    )

    try:
        if cfg.mcp_servers:
            await mcp_manager.mount_into_registry(registry)

        loop = AgentLoop(
            role_name="generator",
            provider=provider,
            registry=registry,
            loop_cfg=cfg.loop,
            logs_dir=logs_dir,
            hook_engine=hook_engine,
            approval_gate=approval_gate,
            on_event=on_event,
        )

        qa_section = ""
        if feature.last_evaluator_feedback:
            qa_section = (
                f"\n## Prior Adversarial Evaluator Feedback (Attempt #{feature.attempts} REJECTED — FIX THESE DEFECTS!)\n"
                f"{feature.last_evaluator_feedback}\n"
            )

        criteria_md = "\n".join(f"  {i}. {c}" for i, c in enumerate(feature.acceptance_criteria, 1))
        prompt = (
            f"# SHIFT BRIEFING — Sprint #{contract.sprint_number} | Feature {feature.id}: {feature.title}\n\n"
            f"## Assigned Feature\n"
            f"- **ID:** {feature.id}\n"
            f"- **Category:** {feature.category} | **Complexity:** {feature.complexity}\n"
            f"- **Description:** {feature.description}\n"
            f"- **Acceptance Criteria:**\n{criteria_md}\n"
            f"{qa_section}\n"
            f"## Signed Sprint Contract\n```json\n{contract.model_dump_json(indent=2)}\n```\n\n"
            f"## Recent Git Checkpoints\n```\n{git_log}\n```\n\n"
            f"## Recent Shift-Change Handoff Log (`.harness/progress.md`)\n{recent_progress}\n\n"
            f"## Architecture Specification (`.harness/spec.md`)\n{spec_markdown}\n\n"
            "Execute your Shift-Startup Ritual, implement ONLY this feature + thorough automated tests, "
            "run `run_verification` to prove exit_code=0, and call `submit_sprint`."
        )

        result = await loop.run(
            system_prompt=_with_project_rules(GENERATOR_SYSTEM_PROMPT, workspace_root, cfg, disabled_plugins),
            initial_user_prompt=prompt,
            session_tag=f"{feature.id.lower()}_try{feature.attempts + 1}",
            temperature=cfg.roles.generator.temperature,
            max_tokens=cfg.roles.generator.max_tokens,
            thinking_budget_tokens=cfg.roles.generator.thinking_budget_tokens,
        )
        if not result.completed_via_terminal_tool or not result.terminal_payload:
            return (
                GeneratorSubmission(
                    feature_id=feature.id,
                    ready_for_qa=False,
                    summary_of_changes=f"Session stopped early ({result.stopped_reason}): {result.final_text[:400]}",
                    verification_passed_locally=False,
                ),
                result,
            )
        return GeneratorSubmission.model_validate(result.terminal_payload), result
    finally:
        await dev_servers.stop_all()
        await mcp_manager.close_all()


# ---------------------------------------------------------------------------
# Role 4: Adversarial Evaluator Agent — Isolated Read-Only QA Context
# ---------------------------------------------------------------------------


async def run_evaluator_session(
    *,
    feature: FeatureItem,
    contract: SprintContract,
    generator_submission: GeneratorSubmission,
    git_diff: str,
    spec_markdown: str,
    verification_command: str,
    workspace_root: Path,
    provider: LLMProvider,
    cfg: HarnessConfig,
    logs_dir: Path,
    screenshots_dir: Path,
    hook_engine: HookEngine | None = None,
    on_event: EventCallback | None = None,
    judge_index: int = 1,
) -> tuple[EvaluationVerdict, SessionResult]:
    registry = ToolRegistry(max_output_chars=cfg.loop.tool_output_max_chars)
    dev_servers = DevServerManager(workspace_root, cfg.sandbox, logs_dir)
    mcp_manager = MCPManager(cfg.mcp_servers)

    # CRITICAL: Read-only filesystem tools so Evaluator acts strictly as an independent discriminator!
    register_filesystem_tools(registry, workspace_root, read_only=True)
    register_execution_tools(
        registry,
        workspace_root,
        cfg.sandbox,
        default_verify_command=verification_command,
        verification_timeout_sec=cfg.harness.verification_timeout_sec,
        dev_server_manager=dev_servers,
    )
    register_code_intel_tools(registry, workspace_root, cfg.sandbox)
    if cfg.harness.enable_browser_qa_tools:
        register_browser_qa_tools(registry, screenshots_dir)
    _register_pydantic_terminal_tool(
        registry,
        name="submit_evaluation",
        description="Submit the independent 5D QA grading rubric and pass/fail verdict.",
        schema_cls=EvaluationVerdict,
    )

    try:
        if cfg.mcp_servers:
            await mcp_manager.mount_into_registry(registry)

        loop = AgentLoop(
            role_name="evaluator" if judge_index == 1 else f"evaluator_j{judge_index}",
            provider=provider,
            registry=registry,
            loop_cfg=cfg.loop,
            logs_dir=logs_dir,
            hook_engine=hook_engine,
            on_event=on_event,
        )

        criteria_md = "\n".join(f"  {i}. {c}" for i, c in enumerate(feature.acceptance_criteria, 1))
        floors = cfg.rubric
        prompt = (
            f"# ADVERSARIAL QA AUDIT — Feature {feature.id}: {feature.title} (Judge #{judge_index})\n\n"
            f"## Feature Requirements & Acceptance Criteria\n"
            f"- **Description:** {feature.description}\n"
            f"- **Mandatory Acceptance Criteria:**\n{criteria_md}\n\n"
            f"## Hard Minimum Rubric Floors (Failing ANY floor rejects the entire sprint!)\n"
            f"- `functional_correctness` >= {floors.min_functional_correctness}\n"
            f"- `acceptance_criteria_coverage` >= {floors.min_acceptance_criteria}\n"
            f"- `verification_evidence` >= {floors.min_verification_evidence}\n"
            f"- `code_quality_and_safety` >= {floors.min_code_quality_and_safety}\n"
            f"- `product_depth_and_ux` >= {floors.min_product_depth_and_ux}\n"
            f"- `weighted_average` >= {floors.weighted_pass_threshold}\n\n"
            f"## Signed Sprint Contract\n```json\n{contract.model_dump_json(indent=2)}\n```\n\n"
            f"## Generator Claimed Handoff (DO NOT TRUST BLINDLY — VERIFY ON DISK & RUNTIME!)\n"
            f"```json\n{generator_submission.model_dump_json(indent=2)}\n```\n\n"
            f"## Working Tree Git Diff\n```diff\n{git_diff}\n```\n\n"
            f"## Architecture Specification\n{spec_markdown}\n\n"
            "Read the modified source and test files directly, run `run_verification` (and live server/browser checks "
            "if applicable) independently, grade strictly against all 5 rubric dimensions, and call `submit_evaluation`."
        )

        result = await loop.run(
            system_prompt=_with_project_rules(EVALUATOR_SYSTEM_PROMPT, workspace_root, cfg),
            initial_user_prompt=prompt,
            session_tag=f"qa_{feature.id.lower()}_j{judge_index}",
            temperature=cfg.roles.evaluator.temperature,
            max_tokens=cfg.roles.evaluator.max_tokens,
            thinking_budget_tokens=cfg.roles.evaluator.thinking_budget_tokens,
        )
        if not result.completed_via_terminal_tool or not result.terminal_payload:
            raise RuntimeError(
                f"Evaluator session ended without calling submit_evaluation (reason={result.stopped_reason})."
            )
        return EvaluationVerdict.model_validate(result.terminal_payload), result
    finally:
        await dev_servers.stop_all()
        await mcp_manager.close_all()
