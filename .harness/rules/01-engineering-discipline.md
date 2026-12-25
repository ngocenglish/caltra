# Engineering Discipline & Workflow Rules
> Distilled from top-starred repos: `mattpocock/skills`, `obra/superpowers`, `multica-ai/andrej-karpathy-skills`, `DietrichGebert/ponytail`, `addyosmani/agent-skills`.

1. **Think Before Coding & Surface Assumptions**: State assumptions explicitly; clarify ambiguous requirements before writing code. Do not silently invent architecture or business logic.
2. **Minimum Viable Complexity (YAGNI)**: Write the simplest, smallest correct solution that solves the task. Avoid speculative abstractions, premature factories, and dead code—without cutting tests or security checks.
3. **Surgical Changes**: Touch only files and lines required by the active Sprint Contract. Match existing conventions and never reformat unrelated code.
4. **Test-Driven Verification (TDD)**: Write failing or targeted tests covering happy path, boundary, and error paths; run the real test runner and confirm `exit_code=0` before claiming completion.
5. **Systematic Debugging**: Reproduce the failure, read the exact stack trace/logs, isolate root cause before editing, and verify the fix with a regression test.
6. **Clean Handoffs**: Leave working code, clean diffs, and concise factual handoff notes for the next shift or reviewer.
