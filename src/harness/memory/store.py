"""Out-of-Context Memory Store (.harness/ artifacts) solving multi-session context decay."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from harness.schemas import FeatureItem, FeatureListArtifact, FeatureStatus, SprintContract


class FeatureIntegrityError(RuntimeError):
    """Raised if immutable feature definitions or acceptance criteria were tampered with."""


class OutOfContextMemory:
    """
    Manages deterministic state externalized to disk across isolated context windows:
      - .harness/spec.md              (Architectural blueprint)
      - .harness/feature_list.json    (Immutable specs + harness-controlled status)
      - .harness/sprint_contract.json (Per-shift scope & verification contract)
      - .harness/progress.md          (Shift-change handoff log, akin to claude-progress.txt)
      - .harness/logs/*.jsonl         (Decoupled session trajectory logs)
    """

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self.harness_dir = self.workspace_root / ".harness"
        self.logs_dir = self.harness_dir / "logs"
        self.spec_path = self.harness_dir / "spec.md"
        self.features_path = self.harness_dir / "feature_list.json"
        self.contract_path = self.harness_dir / "sprint_contract.json"
        self.progress_path = self.harness_dir / "progress.md"

    def ensure_dirs(self) -> None:
        self.workspace_root.mkdir(parents=True, exist_ok=True)
        self.harness_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def is_initialized(self) -> bool:
        return self.spec_path.exists() and self.features_path.exists()

    # ------------------------------------------------------------------
    # Specification (.harness/spec.md)
    # ------------------------------------------------------------------
    def write_spec(self, markdown: str) -> None:
        self.ensure_dirs()
        self.spec_path.write_text(markdown.strip() + "\n", encoding="utf-8")

    def read_spec(self) -> str:
        if not self.spec_path.exists():
            return "(no specification written yet)"
        return self.spec_path.read_text(encoding="utf-8")

    # ------------------------------------------------------------------
    # Feature List (.harness/feature_list.json) + Immutable Spec Guardrail
    # ------------------------------------------------------------------
    def save_feature_list(self, artifact: FeatureListArtifact) -> None:
        self.ensure_dirs()
        # Force deterministic JSON formatting for clean git diffs
        self.features_path.write_text(
            json.dumps(artifact.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def load_feature_list(self) -> FeatureListArtifact:
        if not self.features_path.exists():
            raise FileNotFoundError(f"Missing feature tracker: {self.features_path}")
        raw = json.loads(self.features_path.read_text(encoding="utf-8"))
        return FeatureListArtifact.model_validate(raw)

    def enforce_immutable_specs(self, baseline: FeatureListArtifact) -> FeatureListArtifact:
        """
        Verify that a Generator/Evaluator session did not delete features or weaken
        acceptance criteria on disk. If tampered with, restore baseline and raise/warn.
        """
        if not self.features_path.exists():
            self.save_feature_list(baseline)
            raise FeatureIntegrityError("feature_list.json was deleted during session; restored baseline.")

        current = self.load_feature_list()
        base_map = {f.id: f for f in baseline.features}
        curr_map = {f.id: f for f in current.features}

        if set(base_map) != set(curr_map):
            self.save_feature_list(baseline)
            raise FeatureIntegrityError("Feature IDs were added or removed illegally; restored baseline.")

        for fid, b_feat in base_map.items():
            c_feat = curr_map[fid]
            if (
                b_feat.acceptance_criteria != c_feat.acceptance_criteria
                or b_feat.title != c_feat.title
                or b_feat.status != c_feat.status
            ):
                self.save_feature_list(baseline)
                raise FeatureIntegrityError(
                    f"Feature {fid} specification or status was mutated outside Harness control; restored baseline."
                )
        return current

    def update_feature_state(
        self,
        feature_id: str,
        *,
        status: FeatureStatus,
        increment_attempt: bool = False,
        evaluator_feedback: str | None = None,
        commit_sha: str | None = None,
    ) -> FeatureItem:
        artifact = self.load_feature_list()
        for feat in artifact.features:
            if feat.id == feature_id:
                feat.status = status
                if increment_attempt:
                    feat.attempts += 1
                if evaluator_feedback is not None:
                    feat.last_evaluator_feedback = evaluator_feedback
                if commit_sha is not None:
                    feat.commit_sha = commit_sha
                feat.updated_at = datetime.now(UTC).isoformat()
                self.save_feature_list(artifact)
                return feat
        raise KeyError(f"Feature ID '{feature_id}' not found in feature_list.json")

    # ------------------------------------------------------------------
    # Sprint Contract (.harness/sprint_contract.json)
    # ------------------------------------------------------------------
    def write_sprint_contract(self, contract: SprintContract) -> None:
        self.ensure_dirs()
        self.contract_path.write_text(
            json.dumps(contract.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def read_sprint_contract(self) -> SprintContract | None:
        if not self.contract_path.exists():
            return None
        return SprintContract.model_validate_json(self.contract_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Shift-Change Progress Log (.harness/progress.md)
    # ------------------------------------------------------------------
    def append_progress(self, heading: str, body: str) -> None:
        self.ensure_dirs()
        ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        entry = f"## [{ts}] {heading}\n\n{body.strip()}\n\n---\n\n"
        if not self.progress_path.exists():
            header = "# Agent Harness Shift-Change Progress Log\n\n"
            self.progress_path.write_text(header + entry, encoding="utf-8")
        else:
            with self.progress_path.open("a", encoding="utf-8") as f:
                f.write(entry)

    def read_recent_progress(self, max_chars: int = 8_000) -> str:
        if not self.progress_path.exists():
            return "(no prior shift entries)"
        text = self.progress_path.read_text(encoding="utf-8")
        if len(text) <= max_chars:
            return text
        return "... [older shifts omitted] ...\n\n" + text[-max_chars:]
