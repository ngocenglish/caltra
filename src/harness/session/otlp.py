"""
Lightweight Pure-Python OpenTelemetry (OTLP/HTTP JSON) Trace Exporter for Caltra.

Emits GenAI semantic spans (`gen_ai.request.model`, `gen_ai.usage.*`, TTFT, TPS, USD cost)
without requiring heavy external `opentelemetry-sdk` packages.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from harness.session.events import TelemetryEntry


def build_otlp_span_payload(
    entry: TelemetryEntry,
    *,
    service_name: str = "caltra-harness",
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> dict[str, Any]:
    """Build a valid OTLP/HTTP `ExportTraceServiceRequest` JSON payload for one session."""
    now_ns = end_ns if end_ns is not None else time.time_ns()
    dur_ns = max(1_000_000, int(entry.duration_ms or 0) * 1_000_000)
    begin_ns = start_ns if start_ns is not None else (now_ns - dur_ns)
    trace_id = os.urandom(16).hex()
    span_id = os.urandom(8).hex()

    attrs = [
        {"key": "gen_ai.request.model", "value": {"stringValue": entry.model}},
        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": str(entry.input_tokens)}},
        {"key": "gen_ai.usage.output_tokens", "value": {"intValue": str(entry.output_tokens)}},
        {"key": "gen_ai.usage.cached_input_tokens", "value": {"intValue": str(entry.cached_input_tokens)}},
        {"key": "caltra.role", "value": {"stringValue": entry.role}},
        {"key": "caltra.session_id", "value": {"stringValue": entry.session_id}},
        {"key": "caltra.turns", "value": {"intValue": str(entry.turns)}},
        {"key": "caltra.ttft_ms", "value": {"doubleValue": float(entry.avg_ttft_ms)}},
        {"key": "caltra.tps", "value": {"doubleValue": float(entry.avg_tps)}},
        {"key": "caltra.cost_usd", "value": {"doubleValue": float(entry.estimated_cost_usd)}},
    ]
    if entry.feature_id:
        attrs.append({"key": "caltra.feature_id", "value": {"stringValue": entry.feature_id}})

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": service_name}},
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "caltra.session", "version": "0.7.0"},
                        "spans": [
                            {
                                "traceId": trace_id,
                                "spanId": span_id,
                                "name": f"caltra.session.{entry.role}",
                                "kind": 1,
                                "startTimeUnixNano": str(begin_ns),
                                "endTimeUnixNano": str(now_ns),
                                "attributes": attrs,
                            }
                        ],
                    }
                ],
            }
        ]
    }


class OTLPTraceExporter:
    """Best-effort async OTLP/HTTP JSON exporter that never breaks agent runs on network errors."""

    def __init__(
        self,
        endpoint: str,
        *,
        headers: dict[str, str] | None = None,
        service_name: str = "caltra-harness",
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        self.service_name = service_name

    async def export_entry(self, entry: TelemetryEntry) -> bool:
        payload = build_otlp_span_payload(entry, service_name=self.service_name)
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(self.endpoint, headers=self.headers, json=payload)
                return resp.status_code < 400
        except Exception:  # noqa: BLE001
            return False
