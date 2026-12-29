"""Core Pydantic schemas for messages, Extended Thinking, Sprint Negotiation, Hard Rubrics, and Telemetry."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from harness.config import RubricThresholdsConfig

# ---------------------------------------------------------------------------
# LLM Conversation, Extended Thinking & Tool Calling Primitives
# ---------------------------------------------------------------------------

MessageRole = Literal["user", "assistant", "tool"]


class ToolCall(BaseModel):
    """Unified representation of an LLM tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Unified representation of a deterministic tool execution output."""

    tool_call_id: str
    name: str
    output: str
    is_error: bool = False


class Attachment(BaseModel):
    """Image or text file attached by a user in a multimodal prompt."""

    name: str
    media_type: str = "text/plain"
    data_base64: str | None = None
    text_content: str | None = None


class ChatMessage(BaseModel):
    """Canonical conversation turn supporting Extended Thinking, attachments & compaction markers."""

    role: MessageRole
    content: str = ""
    attachments: list[Attachment] = Field(default_factory=list)
    thinking: str = ""
    thinking_signature: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    is_compacted_summary: bool = False


class TokenUsage(BaseModel):
    """Tracks input, output, cached, and thinking token consumption."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    thinking_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMResponse(BaseModel):
    """Standardized response returned by any LLMProvider adapter."""

    content: str = ""
    thinking: str = ""
    thinking_signature: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    stop_reason: str = "end_turn"
    raw_model: str = ""


# ---------------------------------------------------------------------------
# Out-of-Context Memory Schemas (.harness/feature_list.json & sprint_contract)
# ---------------------------------------------------------------------------

FeatureStatus = Literal["failing", "in_progress", "awaiting_qa", "passing", "blocked"]
FeatureComplexity = Literal["low", "medium", "high"]


class FeatureItem(BaseModel):
    """
    Atomic unit of work in Anthropic's long-running harness architecture.
    Guardrail: Generators CANNOT delete features, alter acceptance_criteria,
    or self-mark status='passing' without Adversarial Evaluator approval.
    """

    id: str = Field(..., description="Stable identifier, e.g. 'F-001'")
    category: str = Field(
        default="functional", description="functional | api | ui | security | infra"
    )
    complexity: FeatureComplexity = Field(
        default="medium", description="Used by ComplexityRouter (low -> fast model, high -> frontier)"
    )
    title: str
    description: str
    acceptance_criteria: list[str] = Field(min_length=1)
    verification_steps: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    priority: int = Field(default=1, ge=1, le=5)

    # Mutable state managed strictly by the Harness Orchestrator
    status: FeatureStatus = "failing"
    attempts: int = 0
    last_evaluator_feedback: str | None = None
    commit_sha: str | None = None
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class FeatureListArtifact(BaseModel):
    """Root structure persisted at .harness/feature_list.json."""

    project_name: str
    goal: str
    verification_command: str = "pytest"
    dev_server_command: str | None = None
    dev_server_url: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    features: list[FeatureItem] = Field(default_factory=list)

    def runnable_features(self) -> list[FeatureItem]:
        """Return all non-passing features whose dependencies are all passing, sorted by priority."""
        passing_ids = {f.id for f in self.features if f.status == "passing"}
        candidates = [
            f
            for f in self.features
            if f.status in ("failing", "in_progress")
            and all(dep in passing_ids for dep in f.dependencies)
        ]
        candidates.sort(key=lambda f: (f.priority, f.id))
        return candidates

    def next_runnable_feature(self) -> FeatureItem | None:
        """Select the highest-priority runnable feature."""
        candidates = self.runnable_features()
        return candidates[0] if candidates else None

    def summary_counts(self) -> dict[str, int]:
        counts = {"total": len(self.features), "passing": 0, "failing": 0, "blocked": 0, "other": 0}
        for feat in self.features:
            if feat.status == "passing":
                counts["passing"] += 1
            elif feat.status == "failing":
                counts["failing"] += 1
            elif feat.status == "blocked":
                counts["blocked"] += 1
            else:
                counts["other"] += 1
        return counts


# ---------------------------------------------------------------------------
# Bidirectional Sprint Contract Negotiation Schemas (Anthropic Labs Design)
# ---------------------------------------------------------------------------


class SprintContractProposal(BaseModel):
    """Proposed by the Generator before writing code for a sprint."""

    feature_id: str
    implementation_plan: list[str] = Field(min_length=1)
    files_to_create_or_modify: list[str] = Field(default_factory=list)
    planned_tests_and_e2e_checks: list[str] = Field(min_length=1)
    edge_cases_covered: list[str] = Field(default_factory=list)


class SprintContractReview(BaseModel):
    """Reviewed by the Adversarial Evaluator to ensure strict alignment with spec before coding."""

    approved: bool
    amendments_required: list[str] = Field(default_factory=list)
    additional_verification_checks: list[str] = Field(default_factory=list)
    reviewer_notes: str = ""


class SprintContract(BaseModel):
    """
    Mutually agreed contract persisted at .harness/sprint_contract.json before coding begins.
    """

    sprint_number: int
    feature_id: str
    feature_title: str
    negotiated: bool = False
    implementation_plan: list[str] = Field(default_factory=list)
    scope_boundaries: list[str] = Field(
        description="What the Generator MUST do and MUST NOT touch in this single shift."
    )
    target_files_hint: list[str] = Field(default_factory=list)
    required_verification_commands: list[str] = Field(default_factory=list)
    definition_of_done: list[str] = Field(min_length=1)
    evaluator_signoff_notes: str = ""


# ---------------------------------------------------------------------------
# Structured Agent Submissions (Planner, Initializer, Generator, Evaluator)
# ---------------------------------------------------------------------------


class PlannerOutput(BaseModel):
    """Structured blueprint emitted by the Planner Agent."""

    project_name: str
    architecture_markdown: str
    tech_stack: list[str]
    verification_command: str
    dev_server_command: str | None = None
    dev_server_url: str | None = None
    proposed_features: list[FeatureItem]


class InitializerSubmission(BaseModel):
    """Structured completion payload emitted by the Initializer Agent."""

    environment_ready: bool
    verification_command: str
    boot_script_created: str | None = None
    scaffolded_files: list[str]
    initial_notes: str


class GeneratorSubmission(BaseModel):
    """Structured shift handoff emitted by the Generator Agent at end of sprint."""

    feature_id: str
    ready_for_qa: bool = True
    summary_of_changes: str
    files_modified: list[str] = Field(default_factory=list)
    verification_commands_run: list[str] = Field(default_factory=list)
    verification_passed_locally: bool = False
    handoff_notes_for_next_shift: str = ""


class RubricScores(BaseModel):
    """
    5-Dimensional Anthropic Grading Rubric with Hard Per-Criterion Floors:
    Covers objective backend correctness AND subjective UX/Product depth!
    """

    functional_correctness: float = Field(ge=0.0, le=10.0)
    acceptance_criteria_coverage: float = Field(ge=0.0, le=10.0)
    verification_evidence: float = Field(ge=0.0, le=10.0)
    code_quality_and_safety: float = Field(ge=0.0, le=10.0)
    product_depth_and_ux: float = Field(
        default=8.5,
        ge=0.0,
        le=10.0,
        description="API ergonomics, UI/UX polish, helpful error messages, absence of placeholder/stub slop",
    )

    @property
    def weighted_average(self) -> float:
        return round(
            0.30 * self.functional_correctness
            + 0.25 * self.acceptance_criteria_coverage
            + 0.20 * self.verification_evidence
            + 0.15 * self.code_quality_and_safety
            + 0.10 * self.product_depth_and_ux,
            2,
        )

    def check_hard_thresholds(self, thresholds: RubricThresholdsConfig) -> list[str]:
        """Return list of hard floor violations. If ANY single criterion falls short, sprint FAILS."""
        violations: list[str] = []
        checks = [
            ("functional_correctness", self.functional_correctness, thresholds.min_functional_correctness),
            ("acceptance_criteria_coverage", self.acceptance_criteria_coverage, thresholds.min_acceptance_criteria),
            ("verification_evidence", self.verification_evidence, thresholds.min_verification_evidence),
            ("code_quality_and_safety", self.code_quality_and_safety, thresholds.min_code_quality_and_safety),
            ("product_depth_and_ux", self.product_depth_and_ux, thresholds.min_product_depth_and_ux),
            ("weighted_average", self.weighted_average, thresholds.weighted_pass_threshold),
        ]
        for dim_name, actual, minimum in checks:
            if actual < minimum:
                violations.append(f"{dim_name}={actual:.2f} < hard_floor({minimum:.2f})")
        return violations


class EvaluationVerdict(BaseModel):
    """Adversarial QA verdict deciding whether a feature passes or returns for rework."""

    feature_id: str
    passed: bool
    scores: RubricScores
    independent_commands_executed: list[str] = Field(default_factory=list)
    browser_or_http_checks_run: list[str] = Field(default_factory=list)
    defects_found: list[str] = Field(default_factory=list)
    actionable_feedback: str
