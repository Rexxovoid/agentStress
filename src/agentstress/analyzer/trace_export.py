"""Chrome Trace Event Format & Perfetto UI exporter for agentStress runs.

Generates standards-compliant JSON traces loadable directly in ``chrome://tracing``
and ``https://ui.perfetto.dev``, with one named horizontal lane per Virtual User
(``VU-0``, ``VU-1``, ...), color-coded request spans, nested server-stage
waterfall decomposition, and strict secret redaction.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, quote, urlsplit, urlunsplit

from agentstress.models import RequestRecord, RunSummary, StageTimings

TraceColorName = Literal["good", "terrible", "rail_response"]

_SENSITIVE_QUERY_TOKENS = (
    "key",
    "token",
    "secret",
    "pass",
    "pwd",
    "auth",
    "cookie",
    "csrf",
    "session",
    "jwt",
    "sig",
    "credential",
)

_BEARER_RE = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}")
_API_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{10,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{20,})\b"
)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"password|passwd|pwd|secret|authorization|cookie|set-cookie|"
    r"csrf[_-]?token|x-csrf-token|session[_-]?id)\s*([=:])\s*(['\"]?)([^\s,&;'\"}\]]+)\3"
)


def _sanitize_text(value: str) -> str:
    """Redact credentials, API keys, JWTs, and sensitive key-value pairs from text."""
    text = _BEARER_RE.sub(r"\1 [REDACTED]", value)
    text = _JWT_RE.sub("[REDACTED_JWT]", text)
    text = _API_KEY_RE.sub("[REDACTED_KEY]", text)
    text = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", text)
    return text


def _is_sensitive_key(key: str) -> bool:
    key_l = key.strip().lower()
    return any(tok in key_l for tok in _SENSITIVE_QUERY_TOKENS)


def _sanitize_url(raw_url: str) -> str:
    """Strip embedded URL credentials and redact sensitive query parameter values."""
    if not raw_url:
        return ""
    try:
        parts = urlsplit(raw_url)
    except ValueError:
        return _sanitize_text(raw_url)

    netloc = parts.netloc
    if "@" in netloc:
        netloc = netloc.rsplit("@", 1)[1]

    sanitized_query = ""
    if parts.query:
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        encoded_pairs: list[str] = []
        for k, v in pairs:
            if _is_sensitive_key(k):
                encoded_pairs.append(f"{quote(k, safe='')}=[REDACTED]")
            else:
                safe_v = _sanitize_text(v)
                encoded_pairs.append(f"{quote(k, safe='')}={quote(safe_v, safe='[]_-.:/')}")
        sanitized_query = "&".join(encoded_pairs)

    rebuilt = urlunsplit((parts.scheme, netloc, parts.path, sanitized_query, ""))
    return _sanitize_text(rebuilt)


def _sanitize_stage_timings(timings: StageTimings) -> dict[str, Any]:
    """Extract sanitized numeric and diagnostic fields from StageTimings."""
    result: dict[str, Any] = {}
    numeric_fields = (
        "binding_ms",
        "retrieval_ms",
        "selection_ms",
        "rag_total_ms",
        "tool_ms",
        "server_turn_ms",
        "client_overhead_ms",
    )
    for field_name in numeric_fields:
        val = getattr(timings, field_name)
        if val is not None:
            result[field_name] = round(float(val), 3)

    text_fields = (
        "answer_source",
        "decision_scope",
        "server_error_code",
        "skip_reason",
    )
    for field_name in text_fields:
        val = getattr(timings, field_name)
        if val is not None:
            result[field_name] = _sanitize_text(str(val))
    return result


def _select_cname(rec: RequestRecord, p95_ms: float) -> TraceColorName:
    """Choose Chrome Trace reserved color name for a request span."""
    if not rec.success or rec.error_category != "none":
        return "terrible"
    slow_threshold = max(p95_ms, 1000.0) if p95_ms > 0 else 1000.0
    if rec.latency_ms >= slow_threshold or rec.streaming is not None:
        return "rail_response"
    return "good"


def _record_span_us(rec: RequestRecord, base_started_at: float) -> tuple[int, int]:
    """Compute microsecond timestamp relative to run start and duration in microseconds."""
    ts_us = max(0, round((rec.started_at - base_started_at) * 1_000_000))
    if rec.latency_ms > 0:
        dur_us = max(1, round(rec.latency_ms * 1_000))
    else:
        dur_us = max(0, round((rec.ended_at - rec.started_at) * 1_000_000))
    return ts_us, dur_us


def _build_stage_child_events(
    *,
    rec: RequestRecord,
    ts_us: int,
    dur_us: int,
    sanitized_request_id: str | None,
    sanitized_scenario: str,
    sanitized_step: str,
) -> list[dict[str, Any]]:
    """Build strictly nested server-stage child X events inside a parent request span."""
    timings = rec.stage_timings
    if timings is None or dur_us <= 0:
        return []

    ordered_stages: list[tuple[str, float | None]] = [
        ("binding", timings.binding_ms),
        ("retrieval", timings.retrieval_ms),
        ("selection", timings.selection_ms),
        ("tool", timings.tool_ms),
    ]
    positive_stages: list[tuple[str, float, int]] = [
        (name, float(ms), max(1, round(float(ms) * 1_000)))
        for name, ms in ordered_stages
        if ms is not None and ms > 0
    ]
    if not positive_stages:
        return []

    total_raw_us = sum(stage_us for _, _, stage_us in positive_stages)
    if total_raw_us > dur_us:
        scale = dur_us / total_raw_us
        scaled_stages: list[tuple[str, float, int]] = [
            (name, raw_ms, max(1, int(stage_us * scale)))
            for name, raw_ms, stage_us in positive_stages
        ]
    else:
        scaled_stages = positive_stages

    scaled_total_us = sum(stage_us for _, _, stage_us in scaled_stages)
    slack_us = max(0, dur_us - scaled_total_us)
    if timings.client_overhead_ms is not None and timings.client_overhead_ms > 0:
        lead_us = min(slack_us, round((timings.client_overhead_ms / 2.0) * 1_000))
    else:
        lead_us = 0

    parent_end = ts_us + dur_us
    cursor = ts_us + lead_us
    child_events: list[dict[str, Any]] = []

    for stage_name, raw_ms, stage_dur_us in scaled_stages:
        remaining = parent_end - cursor
        if remaining <= 0:
            break
        bounded_dur = min(stage_dur_us, remaining)
        if bounded_dur <= 0:
            continue

        child_args: dict[str, Any] = {
            "stage": stage_name,
            "duration_ms": round(raw_ms, 3),
            "parent_step": sanitized_step,
        }
        if sanitized_request_id is not None:
            child_args["request_id"] = sanitized_request_id

        child_events.append(
            {
                "name": f"stage:{stage_name}",
                "cat": f"{sanitized_scenario}.stage",
                "ph": "X",
                "ts": cursor,
                "dur": bounded_dur,
                "pid": 1,
                "tid": rec.vu_id,
                "cname": "rail_response",
                "args": child_args,
            }
        )
        cursor += bounded_dur

    return child_events


def _build_streaming_child_events(
    *,
    rec: RequestRecord,
    ts_us: int,
    dur_us: int,
    sanitized_request_id: str | None,
    sanitized_scenario: str,
    sanitized_step: str,
) -> list[dict[str, Any]]:
    """Decompose streaming LLM requests into TTFT prefill and decode child spans."""
    streaming = rec.streaming
    if streaming is None or streaming.ttft_ms is None or streaming.ttft_ms <= 0 or dur_us <= 0:
        return []

    ttft_us = min(dur_us, max(1, round(streaming.ttft_ms * 1_000)))
    decode_us = dur_us - ttft_us
    children: list[dict[str, Any]] = []

    base_args: dict[str, Any] = {"parent_step": sanitized_step}
    if sanitized_request_id is not None:
        base_args["request_id"] = sanitized_request_id

    children.append(
        {
            "name": "ttft_prefill",
            "cat": f"{sanitized_scenario}.streaming",
            "ph": "X",
            "ts": ts_us,
            "dur": ttft_us,
            "pid": 1,
            "tid": rec.vu_id,
            "cname": "rail_response",
            "args": {**base_args, "ttft_ms": round(streaming.ttft_ms, 3)},
        }
    )

    if decode_us > 0:
        decode_args: dict[str, Any] = {
            **base_args,
            "decode_ms": round(decode_us / 1_000.0, 3),
        }
        if streaming.tokens_per_second is not None:
            decode_args["tokens_per_second"] = round(streaming.tokens_per_second, 3)
        children.append(
            {
                "name": "token_decode",
                "cat": f"{sanitized_scenario}.streaming",
                "ph": "X",
                "ts": ts_us + ttft_us,
                "dur": decode_us,
                "pid": 1,
                "tid": rec.vu_id,
                "cname": "good" if rec.success else "terrible",
                "args": decode_args,
            }
        )

    return children


def export_perfetto_trace(
    summary: RunSummary,
    records: list[RequestRecord],
    output_path: str | Path,
) -> Path:
    """Export a stress-test run as Chrome Trace Event JSON for Perfetto / chrome://tracing.

    Args:
        summary: Completed benchmark ``RunSummary``.
        records: Per-request ``RequestRecord`` telemetry samples.
        output_path: Destination file path for the ``.json`` trace artifact.

    Returns:
        Resolved ``Path`` to the written UTF-8 JSON trace file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    trace_events: list[dict[str, Any]] = [
        {
            "name": "process_name",
            "ph": "M",
            "pid": 1,
            "tid": 0,
            "args": {"name": _sanitize_text(f"agentStress: {summary.name}")},
        }
    ]

    vu_ids = sorted({rec.vu_id for rec in records})
    for vu_id in vu_ids:
        trace_events.append(
            {
                "name": "thread_name",
                "ph": "M",
                "pid": 1,
                "tid": vu_id,
                "args": {"name": f"VU-{vu_id}"},
            }
        )
        trace_events.append(
            {
                "name": "thread_sort_index",
                "ph": "M",
                "pid": 1,
                "tid": vu_id,
                "args": {"sort_index": vu_id},
            }
        )

    if records:
        ordered_records = sorted(
            records,
            key=lambda r: (r.started_at, r.vu_id, r.iteration),
        )
        base_started_at = ordered_records[0].started_at
        p95_ms = summary.latency.p95_ms

        for rec in ordered_records:
            ts_us, dur_us = _record_span_us(rec, base_started_at)
            sanitized_scenario = _sanitize_text(rec.scenario)
            sanitized_step = _sanitize_text(rec.step)
            sanitized_endpoint = _sanitize_url(rec.endpoint)
            sanitized_request_id = (
                _sanitize_text(rec.request_id) if rec.request_id is not None else None
            )

            args: dict[str, Any] = {
                "endpoint": sanitized_endpoint,
                "method": rec.method,
                "latency_ms": round(float(rec.latency_ms), 3),
            }
            if sanitized_request_id is not None:
                args["request_id"] = sanitized_request_id
            if rec.status_code is not None:
                args["status_code"] = rec.status_code
            if rec.error_category != "none":
                args["error_category"] = rec.error_category
            if rec.streaming is not None and rec.streaming.ttft_ms is not None:
                args["ttft_ms"] = round(float(rec.streaming.ttft_ms), 3)
            if rec.streaming is not None and rec.streaming.tokens_per_second is not None:
                args["tokens_per_second"] = round(float(rec.streaming.tokens_per_second), 3)
            if rec.stage_timings is not None:
                sanitized_timings = _sanitize_stage_timings(rec.stage_timings)
                if sanitized_timings:
                    args["stage_timings"] = sanitized_timings

            event_name = f"{sanitized_step} [{rec.status_code or rec.error_category}]"
            trace_events.append(
                {
                    "name": event_name,
                    "cat": sanitized_scenario,
                    "ph": "X",
                    "ts": ts_us,
                    "dur": dur_us,
                    "pid": 1,
                    "tid": rec.vu_id,
                    "cname": _select_cname(rec, p95_ms),
                    "args": args,
                }
            )

            stage_children = _build_stage_child_events(
                rec=rec,
                ts_us=ts_us,
                dur_us=dur_us,
                sanitized_request_id=sanitized_request_id,
                sanitized_scenario=sanitized_scenario,
                sanitized_step=sanitized_step,
            )
            if stage_children:
                trace_events.extend(stage_children)
            else:
                streaming_children = _build_streaming_child_events(
                    rec=rec,
                    ts_us=ts_us,
                    dur_us=dur_us,
                    sanitized_request_id=sanitized_request_id,
                    sanitized_scenario=sanitized_scenario,
                    sanitized_step=sanitized_step,
                )
                trace_events.extend(streaming_children)

    payload: dict[str, Any] = {
        "traceEvents": trace_events,
        "displayTimeUnit": "ms",
        "metadata": {
            "generator": "agentstress",
            "run_id": _sanitize_text(summary.run_id),
            "name": _sanitize_text(summary.name),
            "target_kind": summary.target_kind,
            "target_url": _sanitize_url(summary.target_url),
            "load_model": summary.load_model,
            "load_shape": summary.load_shape,
            "started_at_iso": summary.started_at_iso,
            "ended_at_iso": summary.ended_at_iso,
            "duration_seconds": round(float(summary.duration_seconds), 3),
            "peak_vus": summary.peak_vus,
            "total_requests": summary.total_requests,
            "overall_rps": round(float(summary.overall_rps), 4),
            "error_rate": round(float(summary.error_rate), 6),
        },
    }

    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
