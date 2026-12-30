"""
Managed Agents Session Plane:
- Durable Append-Only Event Stream (`session_id`, monotonic `seq`, `event_type`, `payload`)
- Session Checkpoint & Crash-Recovery / Replay (`reconstruct_messages`)
- Token & Estimated USD Cost Telemetry Ledger (`.harness/telemetry.json`)
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from harness.schemas import ChatMessage, TokenUsage

# Approximate per-1M-token USD pricing table for cost awareness in telemetry
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude-opus-4-6": (15.0, 75.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (0.80, 4.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash": (0.15, 0.60),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.40, 1.60),
}


def estimate_cost_usd(model: str, usage: TokenUsage) -> float:
    """Estimate USD cost for a single LLM call (0.0 for local Ollama / Mock)."""
    rates = None
    for prefix, pair in MODEL_PRICING_PER_1M.items():
        if prefix in model:
            rates = pair
            break
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    cached_in = max(0, usage.cached_input_tokens)
    uncached_in = max(0, usage.input_tokens - cached_in)
    return round(
        (uncached_in / 1_000_000.0) * in_rate
        + (cached_in / 1_000_000.0) * (in_rate * 0.1)
        + (usage.output_tokens / 1_000_000.0) * out_rate,
        6,
    )


class SessionEvent(BaseModel):
    """Immutable record in the decoupled Managed Agents Session Plane."""

    session_id: str
    seq: int
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    role_name: str
    event_type: str  # session_start | user_message | assistant_turn | tool_results | compaction | session_end
    payload: dict[str, Any] = Field(default_factory=dict)


class DurableSessionLog:
    """
    Decouples conversation & event history from in-memory container state.
    If a process crashes mid-sprint, `reconstruct_messages()` restores exact conversation state!
    """

    def __init__(self, logs_dir: Path, session_id: str, role_name: str) -> None:
        self.logs_dir = logs_dir
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.role_name = role_name
        self.path = self.logs_dir / f"{session_id}.jsonl"
        self._seq = self._read_last_seq()

    def _read_last_seq(self) -> int:
        if not self.path.exists():
            return 0
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return 0
        try:
            return int(json.loads(lines[-1]).get("seq", len(lines)))
        except (ValueError, json.JSONDecodeError):
            return len(lines)

    def append(self, event_type: str, payload: dict[str, Any]) -> SessionEvent:
        self._seq += 1
        evt = SessionEvent(
            session_id=self.session_id,
            seq=self._seq,
            role_name=self.role_name,
            event_type=event_type,
            payload=payload,
        )
        with self.path.open("a", encoding="utf-8") as f:
            f.write(evt.model_dump_json() + "\n")
        return evt

    @classmethod
    def load_events(cls, log_file: Path) -> list[SessionEvent]:
        if not log_file.exists():
            return []
        events: list[SessionEvent] = []
        for line in log_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(SessionEvent.model_validate_json(line))
        return events

    @classmethod
    def reconstruct_messages(cls, log_file: Path) -> tuple[dict[str, Any], list[ChatMessage]]:
        """Replay durable event log to rebuild the exact ChatMessage state for crash recovery."""
        events = cls.load_events(log_file)
        metadata: dict[str, Any] = {}
        messages: list[ChatMessage] = []

        for evt in events:
            if evt.event_type == "session_start":
                metadata = evt.payload
            elif evt.event_type == "user_message":
                messages.append(ChatMessage.model_validate(evt.payload["message"]))
            elif evt.event_type == "assistant_turn":
                messages.append(ChatMessage.model_validate(evt.payload["message"]))
            elif evt.event_type == "tool_results":
                messages.append(ChatMessage.model_validate(evt.payload["message"]))
            elif evt.event_type == "compaction":
                messages = [ChatMessage.model_validate(m) for m in evt.payload["compacted_messages"]]

        return metadata, messages


class TelemetryEntry(BaseModel):
    ts: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    session_id: str
    role: str
    model: str
    feature_id: str | None = None
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cached_input_tokens: int = 0
    compactions: int = 0
    avg_ttft_ms: float = 0.0
    avg_tps: float = 0.0
    duration_ms: int = 0
    estimated_cost_usd: float = 0.0


class TelemetryLedger:
    """Tracks cumulative token usage, compactions, and USD costs across multi-hour runs."""

    def __init__(self, harness_dir: Path) -> None:
        self.path = harness_dir / "telemetry.json"

    def record(self, entry: TelemetryEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = self.load_all()
        data.append(entry)
        self.path.write_text(
            json.dumps([e.model_dump(mode="json") for e in data], indent=2) + "\n",
            encoding="utf-8",
        )

    def load_all(self) -> list[TelemetryEntry]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return [TelemetryEntry.model_validate(item) for item in raw]

    def summary(self) -> dict[str, Any]:
        entries = self.load_all()
        total_in = sum(e.input_tokens for e in entries)
        total_cached = sum(e.cached_input_tokens for e in entries)
        ttfts = [e.avg_ttft_ms for e in entries if e.avg_ttft_ms > 0]
        tpss = [e.avg_tps for e in entries if e.avg_tps > 0]
        cache_hit_ratio = round((total_cached / total_in) * 100.0, 2) if total_in > 0 else 0.0
        return {
            "sessions": len(entries),
            "total_input_tokens": total_in,
            "total_output_tokens": sum(e.output_tokens for e in entries),
            "total_thinking_tokens": sum(e.thinking_tokens for e in entries),
            "total_cached_input_tokens": total_cached,
            "cache_hit_ratio_pct": cache_hit_ratio,
            "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
            "avg_tps": round(sum(tpss) / len(tpss), 1) if tpss else 0.0,
            "total_compactions": sum(e.compactions for e in entries),
            "total_estimated_cost_usd": round(sum(e.estimated_cost_usd for e in entries), 4),
        }
