"""Artifact writers for JSON summaries, CSV telemetry tables, Markdown, and HTML reports."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentstress.models import ComparisonReport, RequestRecord, RunSummary, TimeSeriesBucket
from agentstress.reporting.html_report import render_html_report
from agentstress.reporting.markdown_report import (
    render_comparison_markdown,
    render_markdown_report,
)

REQUEST_CSV_HEADERS: tuple[str, ...] = (
    "run_id",
    "vu_id",
    "iteration",
    "scenario",
    "step",
    "method",
    "endpoint",
    "started_at",
    "ended_at",
    "latency_ms",
    "status_code",
    "success",
    "expected_status",
    "error_category",
    "error_detail",
    "request_id",
    "conversation_id",
    "bytes_sent",
    "bytes_received",
    "binding_ms",
    "retrieval_ms",
    "selection_ms",
    "rag_total_ms",
    "tool_ms",
    "server_turn_ms",
    "client_overhead_ms",
    "answer_source",
    "decision_scope",
    "server_error_code",
    "skip_reason",
    "ttft_ms",
    "tpot_ms",
    "itl_p50_ms",
    "itl_p95_ms",
    "prompt_tokens",
    "completion_tokens",
    "tokens_per_second",
    "tags_json",
)

TIMESERIES_CSV_HEADERS: tuple[str, ...] = (
    "second_offset",
    "timestamp_iso",
    "active_vus",
    "target_load",
    "requests",
    "successes",
    "errors",
    "rps",
    "error_rate",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "avg_ttft_ms",
)


def _cell(value: Any) -> str | int | float | bool:
    return "" if value is None else value


def write_summary_json(summary: RunSummary, path: str | Path) -> Path:
    """Serialize a RunSummary to pretty-printed UTF-8 JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return out


def write_requests_csv(records: Sequence[RequestRecord], path: str | Path) -> Path:
    """Write per-request telemetry records (including flattened stage & streaming fields) to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(REQUEST_CSV_HEADERS)
        for rec in records:
            st = rec.stage_timings
            sm = rec.streaming
            tags_str = json.dumps(rec.tags, ensure_ascii=False, sort_keys=True) if rec.tags else ""
            writer.writerow(
                [
                    rec.run_id,
                    rec.vu_id,
                    rec.iteration,
                    rec.scenario,
                    rec.step,
                    rec.method,
                    rec.endpoint,
                    rec.started_at,
                    rec.ended_at,
                    rec.latency_ms,
                    _cell(rec.status_code),
                    rec.success,
                    rec.expected_status,
                    rec.error_category,
                    _cell(rec.error_detail),
                    _cell(rec.request_id),
                    _cell(rec.conversation_id),
                    rec.bytes_sent,
                    rec.bytes_received,
                    _cell(st.binding_ms if st else None),
                    _cell(st.retrieval_ms if st else None),
                    _cell(st.selection_ms if st else None),
                    _cell(st.rag_total_ms if st else None),
                    _cell(st.tool_ms if st else None),
                    _cell(st.server_turn_ms if st else None),
                    _cell(st.client_overhead_ms if st else None),
                    _cell(st.answer_source if st else None),
                    _cell(st.decision_scope if st else None),
                    _cell(st.server_error_code if st else None),
                    _cell(st.skip_reason if st else None),
                    _cell(sm.ttft_ms if sm else None),
                    _cell(sm.tpot_ms if sm else None),
                    _cell(sm.itl_p50_ms if sm else None),
                    _cell(sm.itl_p95_ms if sm else None),
                    _cell(sm.prompt_tokens if sm else None),
                    _cell(sm.completion_tokens if sm else None),
                    _cell(sm.tokens_per_second if sm else None),
                    tags_str,
                ]
            )
    return out


def write_timeseries_csv(buckets: Sequence[TimeSeriesBucket], path: str | Path) -> Path:
    """Write 1-second aggregated TimeSeriesBucket rows to CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(TIMESERIES_CSV_HEADERS)
        for bucket in buckets:
            writer.writerow(
                [
                    bucket.second_offset,
                    bucket.timestamp_iso,
                    bucket.active_vus,
                    bucket.target_load,
                    bucket.requests,
                    bucket.successes,
                    bucket.errors,
                    bucket.rps,
                    bucket.error_rate,
                    bucket.p50_ms,
                    bucket.p95_ms,
                    bucket.p99_ms,
                    _cell(bucket.avg_ttft_ms),
                ]
            )
    return out


def write_comparison_markdown(comparison: ComparisonReport, output_path: str | Path) -> Path:
    """Render and write an A/B comparison Markdown report to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_comparison_markdown(comparison), encoding="utf-8")
    return out


def write_all_reports(
    summary: RunSummary,
    records: list[RequestRecord],
    output_dir: str | Path,
    *,
    write_json: bool = True,
    write_csv: bool = True,
    write_markdown: bool = True,
    write_html: bool = True,
) -> dict[str, Path]:
    """Create `<output_dir>/<run_id>/` and write all requested report artifacts.

    Returns a dictionary mapping artifact filename (`summary.json`, `requests.csv`,
    `timeseries.csv`, `report.md`, `report.html`) to its written `Path`.
    """
    run_dir = Path(output_dir) / summary.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, Path] = {}

    if write_json:
        artifacts["summary.json"] = write_summary_json(summary, run_dir / "summary.json")

    if write_csv:
        artifacts["requests.csv"] = write_requests_csv(records, run_dir / "requests.csv")
        artifacts["timeseries.csv"] = write_timeseries_csv(
            summary.timeseries, run_dir / "timeseries.csv"
        )

    if write_markdown:
        md_path = run_dir / "report.md"
        md_path.write_text(render_markdown_report(summary), encoding="utf-8")
        artifacts["report.md"] = md_path

    if write_html:
        html_path = run_dir / "report.html"
        html_path.write_text(render_html_report(summary), encoding="utf-8")
        artifacts["report.html"] = html_path

    return artifacts
