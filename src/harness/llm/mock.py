"""Deterministic Mock & Demo LLM Provider supporting Contract Negotiation, Subagents & 5D Rubrics."""

from __future__ import annotations

import sys
from collections.abc import Callable

from harness.llm.base import LLMProvider, ToolSpec
from harness.schemas import ChatMessage, LLMResponse, TokenUsage, ToolCall

ResponderFn = Callable[[str, list[ChatMessage], list[ToolSpec] | None], LLMResponse]


class ScriptedMockProvider(LLMProvider):
    """
    Deterministic LLM provider executing a full Anthropic Harness simulation:
    Planner -> Initializer -> Bidirectional Sprint Contract Negotiation -> Generator (buggy try 1)
    -> Adversarial Evaluator 5D Hard-Floor Rejection -> Fresh-Context Generator (fix try 2)
    -> Adversarial Evaluator Approval -> Atomic Git Checkpoints!
    """

    provider_name = "mock"

    def __init__(self, model: str = "mock-harness-demo", responder: ResponderFn | None = None) -> None:
        self.model_name = model
        self._responder = responder
        self._generator_f1_attempts = 0

    async def generate(
        self,
        system_prompt: str,
        messages: list[ChatMessage],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 8192,
        thinking_budget_tokens: int = 0,
    ) -> LLMResponse:
        if self._responder is not None:
            return self._responder(system_prompt, messages, tools)
        return self._builtin_demo_response(system_prompt, messages)

    def _builtin_demo_response(
        self, system_prompt: str, messages: list[ChatMessage]
    ) -> LLMResponse:
        py_cmd = f'"{sys.executable}" -m pytest -q'
        tool_calls_made = sum(len(m.tool_calls) for m in messages if m.role == "assistant")
        user_ctx = messages[0].content if messages else ""

        # ------------------------------------------------------------------
        # SUBAGENT / COMPACTION HELPERS
        # ------------------------------------------------------------------
        if "Context State Compactor" in system_prompt:
            return LLMResponse(
                content="- Compacted summary: inspected workspace files and ran intermediate verification.",
                usage=TokenUsage(input_tokens=300, output_tokens=60),
            )

        if "ROLE: SUBAGENT" in system_prompt:
            return LLMResponse(
                content="Subagent exploration complete: package root is `ledger/` with `pytest` configured.",
                usage=TokenUsage(input_tokens=250, output_tokens=70),
            )

        # ------------------------------------------------------------------
        # SPRINT CONTRACT NEGOTIATION (GENERATOR PROPOSAL & EVALUATOR REVIEW)
        # ------------------------------------------------------------------
        if "PHASE: SPRINT CONTRACT PROPOSAL" in system_prompt:
            fid = "F-001" if "Feature F-001:" in user_ctx else "F-002"
            target = "ledger/calc.py" if fid == "F-001" else "ledger/book.py"
            return LLMResponse(
                content=f"Proposing Sprint Contract for {fid}.",
                thinking=f"Analyzing {fid} acceptance criteria and test boundaries.",
                tool_calls=[
                    ToolCall(
                        id=f"prop_{fid}",
                        name="submit_contract_proposal",
                        arguments={
                            "feature_id": fid,
                            "implementation_plan": [
                                f"Implement core logic in {target}",
                                "Add unit & edge-case pytest tests",
                            ],
                            "files_to_create_or_modify": [target, f"tests/test_{target.split('/')[-1]}"],
                            "planned_tests_and_e2e_checks": [py_cmd],
                            "edge_cases_covered": ["zero division", "negative/NaN inputs"],
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=600, output_tokens=160, thinking_tokens=120),
            )

        if "PHASE: SPRINT CONTRACT REVIEW" in system_prompt:
            return LLMResponse(
                content="Reviewing and signing off on Sprint Contract.",
                thinking="Checking proposed verification plan against product spec.",
                tool_calls=[
                    ToolCall(
                        id="rev_ok",
                        name="submit_contract_review",
                        arguments={
                            "approved": True,
                            "amendments_required": [],
                            "additional_verification_checks": [py_cmd],
                            "reviewer_notes": "Contract approved: ensure explicit pytest.raises checks on error paths.",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=650, output_tokens=120, thinking_tokens=90),
            )

        # ------------------------------------------------------------------
        # ROLE 1: PLANNER
        # ------------------------------------------------------------------
        if "ROLE: PLANNER AGENT" in system_prompt:
            return LLMResponse(
                content="Submitting structured architectural specification and atomic feature list.",
                thinking="Decomposing ledger domain into two atomic, testable increments.",
                tool_calls=[
                    ToolCall(
                        id="plan_1",
                        name="submit_plan",
                        arguments={
                            "project_name": "safe-expr-ledger",
                            "architecture_markdown": (
                                "# Safe Expression & Ledger Engine\n\n"
                                "## Architecture\n"
                                "- `ledger/calc.py`: Pure arithmetic evaluator with zero-division protection.\n"
                                "- `ledger/book.py`: Immutable transaction ledger computing balances & summaries.\n"
                                "- `tests/`: Automated pytest verification suite.\n"
                            ),
                            "tech_stack": ["Python 3.11+", "pytest"],
                            "verification_command": py_cmd,
                            "proposed_features": [
                                {
                                    "id": "F-001",
                                    "category": "functional",
                                    "complexity": "low",
                                    "title": "Safe arithmetic calculator module",
                                    "description": "Implement add, subtract, multiply, and safe divide raising ValueError on zero.",
                                    "acceptance_criteria": [
                                        "ledger/calc.py exposes add, sub, mul, div functions",
                                        "div(a, 0) raises ValueError('Division by zero')",
                                        "Unit tests cover positive, negative, float, and zero-division edge cases",
                                    ],
                                    "verification_steps": [py_cmd],
                                    "dependencies": [],
                                    "priority": 1,
                                },
                                {
                                    "id": "F-002",
                                    "category": "functional",
                                    "complexity": "medium",
                                    "title": "Transaction ledger with balance summary",
                                    "description": "Build LedgerBook supporting credit/debit entries and net balance calculation using calc module.",
                                    "acceptance_criteria": [
                                        "ledger/book.py defines LedgerBook with record(amount, note) and balance()",
                                        "Rejects NaN or infinite amounts with ValueError",
                                        "All pytest tests in tests/ pass",
                                    ],
                                    "verification_steps": [py_cmd],
                                    "dependencies": ["F-001"],
                                    "priority": 2,
                                },
                            ],
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=850, output_tokens=420, thinking_tokens=200),
            )

        # ------------------------------------------------------------------
        # ROLE 2: INITIALIZER
        # ------------------------------------------------------------------
        if "ROLE: INITIALIZER AGENT" in system_prompt:
            if tool_calls_made == 0:
                return LLMResponse(
                    content="Scaffolding package skeleton, init script, and baseline pytest smoke test.",
                    tool_calls=[
                        ToolCall(
                            id="init_w1",
                            name="write_file",
                            arguments={
                                "path": "ledger/__init__.py",
                                "content": '"""Safe Expression & Ledger package."""\n',
                            },
                        ),
                        ToolCall(
                            id="init_w2",
                            name="write_file",
                            arguments={
                                "path": "tests/test_smoke.py",
                                "content": "import ledger\n\ndef test_package_imports():\n    assert ledger is not None\n",
                            },
                        ),
                        ToolCall(
                            id="init_w3",
                            name="write_file",
                            arguments={
                                "path": "pyproject.toml",
                                "content": '[tool.pytest.ini_options]\npythonpath = ["."]\n',
                            },
                        ),
                    ],
                    usage=TokenUsage(input_tokens=900, output_tokens=260),
                )
            if tool_calls_made == 3:
                return LLMResponse(
                    content="Verifying baseline test suite executes cleanly.",
                    tool_calls=[
                        ToolCall(
                            id="init_verify",
                            name="run_verification",
                            arguments={"command": py_cmd},
                        )
                    ],
                    usage=TokenUsage(input_tokens=1100, output_tokens=90),
                )
            return LLMResponse(
                content="Environment initialized and smoke-tested.",
                tool_calls=[
                    ToolCall(
                        id="init_done",
                        name="submit_initialization",
                        arguments={
                            "environment_ready": True,
                            "verification_command": py_cmd,
                            "scaffolded_files": [
                                "pyproject.toml",
                                "ledger/__init__.py",
                                "tests/test_smoke.py",
                            ],
                            "initial_notes": "Baseline Python package and pytest smoke test passing.",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=1250, output_tokens=140),
            )

        # ------------------------------------------------------------------
        # ROLE 3: GENERATOR (CODING AGENT)
        # ------------------------------------------------------------------
        if "ROLE: GENERATOR AGENT" in system_prompt:
            is_f1 = "Feature F-001:" in user_ctx

            if is_f1:
                has_qa_rejection = "Division by zero" in user_ctx and "Evaluator Feedback" in user_ctx
                if not has_qa_rejection and self._generator_f1_attempts == 0:
                    if tool_calls_made == 0:
                        return LLMResponse(
                            content="Implementing ledger/calc.py and basic unit tests.",
                            tool_calls=[
                                ToolCall(
                                    id="gen_f1_a1_w1",
                                    name="write_file",
                                    arguments={
                                        "path": "ledger/calc.py",
                                        "content": (
                                            "def add(a: float, b: float) -> float:\n    return a + b\n\n"
                                            "def sub(a: float, b: float) -> float:\n    return a - b\n\n"
                                            "def mul(a: float, b: float) -> float:\n    return a * b\n\n"
                                            "def div(a: float, b: float) -> float | None:\n"
                                            "    if b == 0:\n        return None\n    return a / b\n"
                                        ),
                                    },
                                ),
                                ToolCall(
                                    id="gen_f1_a1_w2",
                                    name="write_file",
                                    arguments={
                                        "path": "tests/test_calc.py",
                                        "content": (
                                            "from ledger.calc import add, sub, mul, div\n\n"
                                            "def test_basic_ops():\n"
                                            "    assert add(2, 3) == 5\n"
                                            "    assert sub(5, 2) == 3\n"
                                            "    assert mul(3, 4) == 12\n"
                                            "    assert div(10, 2) == 5\n"
                                        ),
                                    },
                                ),
                            ],
                            usage=TokenUsage(input_tokens=1400, output_tokens=310),
                        )
                    self._generator_f1_attempts += 1
                    return LLMResponse(
                        content="Submitting F-001 attempt 1 for QA review.",
                        tool_calls=[
                            ToolCall(
                                id="gen_f1_a1_sub",
                                name="submit_sprint",
                                arguments={
                                    "feature_id": "F-001",
                                    "ready_for_qa": True,
                                    "summary_of_changes": "Added add, sub, mul, div in ledger/calc.py with basic tests.",
                                    "files_modified": ["ledger/calc.py", "tests/test_calc.py"],
                                    "verification_commands_run": [py_cmd],
                                    "verification_passed_locally": True,
                                    "handoff_notes_for_next_shift": "Calculator ready for LedgerBook.",
                                },
                            )
                        ],
                        usage=TokenUsage(input_tokens=1600, output_tokens=180),
                    )
                else:
                    if tool_calls_made == 0:
                        return LLMResponse(
                            content="Fixing zero-division defect reported by Adversarial Evaluator and adding negative/zero tests.",
                            tool_calls=[
                                ToolCall(
                                    id="gen_f1_a2_w1",
                                    name="write_file",
                                    arguments={
                                        "path": "ledger/calc.py",
                                        "content": (
                                            "def add(a: float, b: float) -> float:\n    return a + b\n\n"
                                            "def sub(a: float, b: float) -> float:\n    return a - b\n\n"
                                            "def mul(a: float, b: float) -> float:\n    return a * b\n\n"
                                            "def div(a: float, b: float) -> float:\n"
                                            "    if b == 0:\n"
                                            "        raise ValueError('Division by zero')\n"
                                            "    return a / b\n"
                                        ),
                                    },
                                ),
                                ToolCall(
                                    id="gen_f1_a2_w2",
                                    name="write_file",
                                    arguments={
                                        "path": "tests/test_calc.py",
                                        "content": (
                                            "import pytest\n"
                                            "from ledger.calc import add, sub, mul, div\n\n"
                                            "def test_basic_and_edge_ops():\n"
                                            "    assert add(2.5, -1.5) == 1.0\n"
                                            "    assert sub(-5, -2) == -3\n"
                                            "    assert mul(-3, 4) == -12\n"
                                            "    assert div(10, 4) == 2.5\n\n"
                                            "def test_div_by_zero_raises():\n"
                                            "    with pytest.raises(ValueError, match='Division by zero'):\n"
                                            "        div(9, 0)\n"
                                        ),
                                    },
                                ),
                            ],
                            usage=TokenUsage(input_tokens=1650, output_tokens=340),
                        )
                    if tool_calls_made == 2:
                        return LLMResponse(
                            content="Running pytest verification after fixing zero-division behavior.",
                            tool_calls=[
                                ToolCall(
                                    id="gen_f1_a2_v",
                                    name="run_verification",
                                    arguments={"command": py_cmd},
                                )
                            ],
                            usage=TokenUsage(input_tokens=1800, output_tokens=95),
                        )
                    return LLMResponse(
                        content="Submitting fixed F-001 implementation.",
                        tool_calls=[
                            ToolCall(
                                id="gen_f1_a2_sub",
                                name="submit_sprint",
                                arguments={
                                    "feature_id": "F-001",
                                    "ready_for_qa": True,
                                    "summary_of_changes": "Fixed div(a, 0) to raise ValueError('Division by zero') and added comprehensive edge-case pytest coverage.",
                                    "files_modified": ["ledger/calc.py", "tests/test_calc.py"],
                                    "verification_commands_run": [py_cmd],
                                    "verification_passed_locally": True,
                                    "handoff_notes_for_next_shift": "ledger/calc.py verified with ValueError on zero division.",
                                },
                            )
                        ],
                        usage=TokenUsage(input_tokens=1950, output_tokens=190),
                    )

            # Feature F-002
            if tool_calls_made == 0:
                return LLMResponse(
                    content="Implementing LedgerBook in ledger/book.py and tests/test_book.py.",
                    tool_calls=[
                        ToolCall(
                            id="gen_f2_w1",
                            name="write_file",
                            arguments={
                                "path": "ledger/book.py",
                                "content": (
                                    "import math\n"
                                    "from dataclasses import dataclass\n"
                                    "from ledger.calc import add\n\n"
                                    "@dataclass(frozen=True)\n"
                                    "class Entry:\n"
                                    "    amount: float\n"
                                    "    note: str\n\n"
                                    "class LedgerBook:\n"
                                    "    def __init__(self) -> None:\n"
                                    "        self._entries: list[Entry] = []\n\n"
                                    "    def record(self, amount: float, note: str = '') -> None:\n"
                                    "        if not math.isfinite(amount):\n"
                                    "            raise ValueError('Amount must be finite')\n"
                                    "        self._entries.append(Entry(amount=float(amount), note=note))\n\n"
                                    "    def balance(self) -> float:\n"
                                    "        total = 0.0\n"
                                    "        for entry in self._entries:\n"
                                    "            total = add(total, entry.amount)\n"
                                    "        return total\n"
                                ),
                            },
                        ),
                        ToolCall(
                            id="gen_f2_w2",
                            name="write_file",
                            arguments={
                                "path": "tests/test_book.py",
                                "content": (
                                    "import pytest\n"
                                    "from ledger.book import LedgerBook\n\n"
                                    "def test_ledger_balance():\n"
                                    "    book = LedgerBook()\n"
                                    "    book.record(100.0, 'deposit')\n"
                                    "    book.record(-35.5, 'expense')\n"
                                    "    assert book.balance() == 64.5\n\n"
                                    "def test_rejects_nan_and_inf():\n"
                                    "    book = LedgerBook()\n"
                                    "    with pytest.raises(ValueError):\n"
                                    "        book.record(float('nan'), 'bad')\n"
                                    "    with pytest.raises(ValueError):\n"
                                    "        book.record(float('inf'), 'bad')\n"
                                ),
                            },
                        ),
                    ],
                    usage=TokenUsage(input_tokens=1500, output_tokens=380),
                )
            if tool_calls_made == 2:
                return LLMResponse(
                    content="Running full test suite before handoff.",
                    tool_calls=[
                        ToolCall(
                            id="gen_f2_v",
                            name="run_verification",
                            arguments={"command": py_cmd},
                        )
                    ],
                    usage=TokenUsage(input_tokens=1750, output_tokens=90),
                )
            return LLMResponse(
                content="Submitting F-002 for Adversarial QA.",
                tool_calls=[
                    ToolCall(
                        id="gen_f2_sub",
                        name="submit_sprint",
                        arguments={
                            "feature_id": "F-002",
                            "ready_for_qa": True,
                            "summary_of_changes": "Implemented LedgerBook with finite-number validation and pytest suite.",
                            "files_modified": ["ledger/book.py", "tests/test_book.py"],
                            "verification_commands_run": [py_cmd],
                            "verification_passed_locally": True,
                            "handoff_notes_for_next_shift": "All features implemented and passing.",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=1900, output_tokens=160),
            )

        # ------------------------------------------------------------------
        # ROLE 4: ADVERSARIAL EVALUATOR
        # ------------------------------------------------------------------
        if "ROLE: ADVERSARIAL EVALUATOR AGENT" in system_prompt:
            is_f1 = "Feature F-001:" in user_ctx

            if tool_calls_made == 0:
                target_file = "ledger/calc.py" if is_f1 else "ledger/book.py"
                return LLMResponse(
                    content="Inspecting implementation directly and executing verification suite independently.",
                    thinking="Checking source implementation against every acceptance criterion and hard floor.",
                    tool_calls=[
                        ToolCall(id="eval_r1", name="read_file", arguments={"path": target_file}),
                        ToolCall(
                            id="eval_v1",
                            name="run_verification",
                            arguments={"command": py_cmd},
                        ),
                    ],
                    usage=TokenUsage(input_tokens=1500, output_tokens=140, thinking_tokens=150),
                )

            tool_outputs = "\n".join(
                tr.output for m in messages if m.role == "tool" for tr in m.tool_results
            )
            if is_f1 and "return None" in tool_outputs:
                return LLMResponse(
                    content="Rejecting F-001 due to acceptance criteria violation on zero division.",
                    tool_calls=[
                        ToolCall(
                            id="eval_verdict_fail",
                            name="submit_evaluation",
                            arguments={
                                "feature_id": "F-001",
                                "passed": False,
                                "scores": {
                                    "functional_correctness": 5.0,
                                    "acceptance_criteria_coverage": 4.5,
                                    "verification_evidence": 6.0,
                                    "code_quality_and_safety": 7.0,
                                    "product_depth_and_ux": 7.0,
                                },
                                "independent_commands_executed": [py_cmd],
                                "defects_found": [
                                    "div(a, 0) returns None instead of raising ValueError('Division by zero') as mandated by acceptance criteria #2.",
                                    "tests/test_calc.py lacks negative number and zero-division test cases.",
                                ],
                                "actionable_feedback": "Update div() in ledger/calc.py to raise ValueError('Division by zero') when b == 0, and add pytest.raises(ValueError) test in tests/test_calc.py.",
                            },
                        )
                    ],
                    usage=TokenUsage(input_tokens=1850, output_tokens=260),
                )

            feat_id = "F-001" if is_f1 else "F-002"
            return LLMResponse(
                content=f"All acceptance criteria, hard floors, and live pytest checks verified for {feat_id}.",
                tool_calls=[
                    ToolCall(
                        id="eval_verdict_pass",
                        name="submit_evaluation",
                        arguments={
                            "feature_id": feat_id,
                            "passed": True,
                            "scores": {
                                "functional_correctness": 9.5,
                                "acceptance_criteria_coverage": 9.5,
                                "verification_evidence": 9.0,
                                "code_quality_and_safety": 9.0,
                                "product_depth_and_ux": 9.0,
                            },
                            "independent_commands_executed": [py_cmd],
                            "defects_found": [],
                            "actionable_feedback": "Clean implementation meeting all acceptance criteria, hard floors, and independent test checks.",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=1850, output_tokens=210),
            )

        # ------------------------------------------------------------------
        # INTERACTIVE CHAT AGENT
        # ------------------------------------------------------------------
        if "ROLE: INTERACTIVE CHAT AGENT" in system_prompt:
            last_msg = messages[-1] if messages else None
            if last_msg and last_msg.role == "user":
                if "ask" in last_msg.content.lower() and "clarify" in last_msg.content.lower():
                    return LLMResponse(
                        content="Let me clarify one detail first.",
                        tool_calls=[
                            ToolCall(
                                id="chat_ask_1",
                                name="ask_user",
                                arguments={
                                    "question": "Bạn muốn lưu dữ liệu ở định dạng JSON hay SQLite?",
                                    "options": ["SQLite", "JSON"],
                                },
                            )
                        ],
                        usage=TokenUsage(input_tokens=300, output_tokens=80),
                    )
                return LLMResponse(
                    content="Inspecting the workspace before replying.",
                    tool_calls=[
                        ToolCall(id="chat_list_1", name="list_dir", arguments={"path": "."})
                    ],
                    usage=TokenUsage(input_tokens=320, output_tokens=60),
                )
            att_count = sum(len(m.attachments) for m in messages if m.role == "user")
            att_note = f" (đã nhận {att_count} tệp đính kèm)" if att_count else ""
            return LLMResponse(
                content=f"Đã kiểm tra workspace{att_note}. Mọi thứ sẵn sàng — bạn muốn tôi chỉnh sửa phần nào tiếp theo?",
                usage=TokenUsage(input_tokens=450, output_tokens=90),
            )

        return LLMResponse(content="Mock fallback response.")
