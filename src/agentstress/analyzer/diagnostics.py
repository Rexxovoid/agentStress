"""Deep performance diagnostics engine for agentStress benchmark runs.

Applies queuing theory (Little's Law), tail-latency amplification analysis,
error-signature fingerprinting, white-box server-stage decomposition, LLM
streaming telemetry analysis, and step-load saturation capacity modeling to
produce actionable findings and a transparent 0-100 health score.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, Field

from agentstress.models import (
    CorrelatedBreakdown,
    LatencyStats,
    RequestRecord,
    RunSummary,
    StepStagePoint,
)

Severity = Literal["info", "warning", "critical"]
HealthGrade = Literal["A", "B", "C", "D", "F"]

_SEVERITY_ORDER: dict[Severity, int] = {
    "critical": 0,
    "warning": 1,
    "info": 2,
}

_STAGE_RECOMMENDATIONS: dict[str, str] = {
    "llm_selection": (
        "Trim system/RAG prompt context, enable prompt caching, lower max_tokens, "
        "route simple intents to a faster model tier, or raise LLM concurrency."
    ),
    "rag_retrieval": (
        "Tune vector/BM25 retrieval parameters, cache hot query embeddings, "
        "reduce top_k, and inspect storage/index I/O contention."
    ),
    "rag_binding": (
        "Pre-warm RAG retriever and embedding bindings during application startup "
        "and reuse initialized instances across requests instead of cold re-binding."
    ),
    "tool_execution": (
        "Profile OrderAgent tool/database queries, add connection pooling or read "
        "caching, and verify SQLite WAL mode and lock wait durations."
    ),
    "client_overhead": (
        "Verify HTTP keep-alive connection pooling (max_connections/keepalive), "
        "TLS session reuse, DNS caching, and client-side serialization overhead."
    ),
}


class DiagnosticFinding(BaseModel):
    """Single actionable diagnostic finding backed by quantitative evidence."""

    severity: Severity
    code: str
    title: str
    evidence: str
    recommendation: str


class CapacityEstimate(BaseModel):
    """Queuing-theory concurrency and safe-throughput capacity assessment."""

    observed_peak_vus: int
    observed_rps: float
    littles_law_expected_concurrency: float
    concurrency_efficiency: float
    tail_amplification_ratio: float
    estimated_safe_rps: float | None = None
    saturation_detected: bool
    bottleneck_summary: str


class DiagnosticInsights(BaseModel):
    """Complete diagnostic report, capacity model, and health score for a run."""

    run_id: str
    health_score: int = Field(ge=0, le=100)
    grade: HealthGrade
    capacity: CapacityEstimate
    findings: list[DiagnosticFinding] = Field(default_factory=list)


def _safe_int(value: object) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float):
        return max(0, int(value))
    if isinstance(value, str):
        try:
            return max(0, int(float(value.strip())))
        except ValueError:
            return 0
    return 0


def _count_cross_user_leaks(summary: RunSummary, records: list[RequestRecord]) -> int:
    """Reconcile cross-user data leak counts across metadata, SLO checks, and records."""
    meta_leaks = max(
        _safe_int(summary.metadata.get("cross_user_leaks", 0)),
        _safe_int(summary.metadata.get("cross_user_leak_count", 0)),
        _safe_int(summary.error_categories.get("cross_user_leak", 0)),
    )

    slo_leaks = 0
    for check in summary.slo_checks:
        metric_l = check.metric.lower()
        name_l = check.name.lower()
        if "cross_user_leak" in metric_l or "cross_user_leak" in name_l:
            if check.actual is not None:
                slo_leaks = max(slo_leaks, _safe_int(check.actual))

    record_leaks = 0
    for rec in records:
        tag_flag = rec.tags.get("cross_user_leak", "").strip().lower()
        sec_flag = rec.tags.get("security_violation", "").strip().lower()
        detail_l = (rec.error_detail or "").lower()
        is_tag_leak = tag_flag in {"1", "true", "yes"} or sec_flag == "cross_user_leak"
        is_assert_leak = rec.error_category == "assertion_failed" and any(
            marker in detail_l for marker in ("cross_user", "cross-user", "cross user", "leak")
        )
        if is_tag_leak or is_assert_leak:
            record_leaks += 1

    return max(meta_leaks, slo_leaks, record_leaks)


def _count_unexpected_category(
    summary: RunSummary,
    records: list[RequestRecord],
    category: str,
    status_code: int | None = None,
) -> int:
    """Count unexpected errors for a specific error category without counting expected statuses."""
    from_summary = max(0, summary.error_categories.get(category, 0))
    from_records = 0
    for rec in records:
        if rec.success and rec.expected_status:
            continue
        if rec.error_category == category or (
            status_code is not None and rec.status_code == status_code and not rec.expected_status
        ):
            from_records += 1
    return max(from_summary, from_records)


def _stage_representative_ms(stats: LatencyStats) -> float:
    """Return additive mean latency in ms, falling back to p50 when mean is unset."""
    if stats.mean_ms > 0:
        return stats.mean_ms
    if stats.p50_ms > 0:
        return stats.p50_ms
    return 0.0


def _analyze_correlation(
    corr: CorrelatedBreakdown,
) -> tuple[str | None, float, float, dict[str, tuple[float, float]]]:
    """Compute exact stage latency shares across white-box OrderAgent stages.

    Returns ``(dominant_stage, dominant_ms, dominant_pct, stage_breakdown)`` where
    ``stage_breakdown`` maps stage name to ``(ms, pct_share)``.
    """
    raw_stages: dict[str, float] = {
        "llm_selection": _stage_representative_ms(corr.selection_ms),
        "rag_retrieval": _stage_representative_ms(corr.retrieval_ms),
        "rag_binding": _stage_representative_ms(corr.binding_ms),
        "tool_execution": _stage_representative_ms(corr.tool_ms),
        "client_overhead": _stage_representative_ms(corr.client_overhead_ms),
    }
    total_accounted_ms = sum(ms for ms in raw_stages.values() if ms > 0)
    if total_accounted_ms <= 0:
        return None, 0.0, 0.0, {}

    breakdown: dict[str, tuple[float, float]] = {
        name: (ms, (ms / total_accounted_ms) * 100.0)
        for name, ms in raw_stages.items()
        if ms > 0
    }
    dominant_stage, (dominant_ms, dominant_pct) = max(
        breakdown.items(),
        key=lambda item: item[1][0],
    )
    return dominant_stage, dominant_ms, dominant_pct, breakdown


def _find_effective_saturation(
    summary: RunSummary,
) -> tuple[StepStagePoint | None, StepStagePoint | None]:
    """Identify the saturation stage and the last unsaturated stage preceding it."""
    sorted_steps = sorted(summary.step_profile, key=lambda stage: stage.stage_index)
    sat_point = summary.saturation_point
    if sat_point is None:
        for stage in sorted_steps:
            if stage.saturated:
                sat_point = stage
                break

    if sat_point is None:
        unsaturated = [s for s in sorted_steps if not s.saturated and s.rps > 0]
        last_safe = unsaturated[-1] if unsaturated else None
        return None, last_safe

    preceding_safe = [
        s
        for s in sorted_steps
        if s.stage_index < sat_point.stage_index and not s.saturated and s.rps > 0
    ]
    last_safe = preceding_safe[-1] if preceding_safe else None
    return sat_point, last_safe


def _top_endpoints_for_error(
    records: Iterable[RequestRecord],
    categories: set[str],
    status_codes: set[int] | None = None,
    limit: int = 3,
) -> str:
    """Summarize top endpoints exhibiting the target failure categories."""
    counts: dict[str, int] = {}
    for rec in records:
        if rec.success and rec.expected_status:
            continue
        matched_cat = rec.error_category in categories
        matched_code = status_codes is not None and rec.status_code in status_codes
        if matched_cat or matched_code:
            counts[rec.endpoint] = counts.get(rec.endpoint, 0) + 1
    if not counts:
        return ""
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    return ", ".join(f"{ep} ({cnt})" for ep, cnt in ranked)


def _score_to_grade(score: int) -> HealthGrade:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def analyze_run(summary: RunSummary, records: list[RequestRecord]) -> DiagnosticInsights:
    """Analyze a completed stress run and produce structured diagnostics & capacity estimates.

    Args:
        summary: Aggregated benchmark run summary.
        records: Per-request telemetry records (may be empty if analyzing summary-only).

    Returns:
        ``DiagnosticInsights`` containing Little's Law capacity estimates, ranked
        findings, and a calibrated 0-100 health score & letter grade.
    """
    findings: list[DiagnosticFinding] = []
    score = 100.0

    total_requests = max(summary.total_requests, len(records))
    denom_requests = max(total_requests, 1)

    # 1. Little's Law & Tail Amplification
    observed_peak_vus = max(0, summary.peak_vus)
    observed_rps = max(0.0, summary.overall_rps)
    mean_s = max(0.0, summary.latency.mean_ms) / 1000.0
    littles_l = round(observed_rps * mean_s, 4)
    concurrency_efficiency = (
        round(littles_l / observed_peak_vus, 4) if observed_peak_vus > 0 else 0.0
    )
    tail_ratio = round(summary.latency.p99_ms / max(summary.latency.p50_ms, 0.001), 4)

    if total_requests == 0:
        findings.append(
            DiagnosticFinding(
                severity="info",
                code="EMPTY_RUN",
                title="No Requests Recorded",
                evidence="total_requests=0; latency, throughput, and error diagnostics skipped.",
                recommendation="Verify target connectivity, credentials, and run duration.",
            )
        )

    # 2. Error-rate baseline deduction
    error_rate = max(0.0, min(1.0, summary.error_rate))
    if error_rate > 0.0:
        if error_rate <= 0.01:
            score -= error_rate * 500.0
        elif error_rate <= 0.05:
            score -= 5.0 + (error_rate - 0.01) * 375.0
        else:
            score -= 20.0 + min(25.0, (error_rate - 0.05) * 125.0)

    # 3. Security: Cross-User Isolation Leak
    cross_user_leaks = _count_cross_user_leaks(summary, records)
    if cross_user_leaks > 0:
        score -= 45.0
        leaked_ids = [
            rec.request_id
            for rec in records
            if rec.request_id
            and (
                rec.tags.get("cross_user_leak", "").strip().lower() in {"1", "true", "yes"}
                or rec.tags.get("security_violation", "").strip().lower() == "cross_user_leak"
            )
        ][:5]
        req_suffix = f" (sample request_ids: {', '.join(leaked_ids)})" if leaked_ids else ""
        findings.append(
            DiagnosticFinding(
                severity="critical",
                code="SECURITY_CROSS_USER_LEAK",
                title="Cross-User Data Isolation Leak Detected",
                evidence=(
                    f"Detected {cross_user_leaks} cross-user isolation leak(s) across "
                    f"{total_requests} requests{req_suffix}."
                ),
                recommendation=(
                    "Block release immediately. Audit per-user session/cookie isolation, "
                    "conversation ownership enforcement, async contextvars, and shared "
                    "memory/cache keys across concurrent virtual users."
                ),
            )
        )

    # 4. Tail Amplification Diagnosis
    if total_requests > 0:
        if tail_ratio >= 6.0:
            score -= 15.0 + min(10.0, (tail_ratio - 6.0) * 1.5)
            findings.append(
                DiagnosticFinding(
                    severity="critical",
                    code="TAIL_AMPLIFICATION_CRITICAL",
                    title="Severe Tail-Latency Amplification (P99/P50 >= 6x)",
                    evidence=(
                        f"P99/P50 ratio is {tail_ratio:.2f}x "
                        f"(P50={summary.latency.p50_ms:.1f}ms, P99={summary.latency.p99_ms:.1f}ms, "
                        f"max={summary.latency.max_ms:.1f}ms)."
                    ),
                    recommendation=(
                        "Investigate bimodal latency causes such as cold RAG retriever binding, "
                        "SQLite write-lock stalls, LLM long-generation token spikes, or worker "
                        "event-loop blocking."
                    ),
                )
            )
        elif tail_ratio >= 3.0:
            score -= 8.0 + ((tail_ratio - 3.0) / 3.0) * 6.0
            findings.append(
                DiagnosticFinding(
                    severity="warning",
                    code="TAIL_AMPLIFICATION_HIGH",
                    title="Elevated Tail-Latency Amplification (P99/P50 >= 3x)",
                    evidence=(
                        f"P99/P50 ratio is {tail_ratio:.2f}x "
                        f"(P50={summary.latency.p50_ms:.1f}ms, P99={summary.latency.p99_ms:.1f}ms)."
                    ),
                    recommendation=(
                        "Check for sporadic cold-start RAG binding, intermittent lock waits, "
                        "or variable LLM response lengths inflating tail latency."
                    ),
                )
            )

    # 5. Error-Signature Fingerprinting
    unexpected_409 = _count_unexpected_category(summary, records, "http_409", status_code=409)
    if unexpected_409 > 0:
        rate_409 = unexpected_409 / denom_requests
        sev_409: Severity = "critical" if (rate_409 >= 0.05 or unexpected_409 >= 20) else "warning"
        score -= 10.0 if sev_409 == "critical" else 5.0
        ep_hint = _top_endpoints_for_error(records, {"http_409"}, {409})
        ep_clause = f"; top endpoints: {ep_hint}" if ep_hint else ""
        findings.append(
            DiagnosticFinding(
                severity=sev_409,
                code="HTTP_409_LOCK_CONTENTION",
                title="Unexpected HTTP 409 Session Lock / Write Contention",
                evidence=(
                    f"{unexpected_409} unexpected HTTP 409 conflict(s) "
                    f"({rate_409 * 100:.2f}% of requests){ep_clause}."
                ),
                recommendation=(
                    "Inspect OrderAgent conversation lock granularity and SQLite write "
                    "contention (enable WAL mode, tune busy_timeout, shorten write "
                    "transactions, and ensure clients serialize turns per conversation)."
                ),
            )
        )

    count_429 = _count_unexpected_category(summary, records, "http_429", status_code=429)
    if count_429 > 0:
        rate_429 = count_429 / denom_requests
        sev_429: Severity = "critical" if rate_429 >= 0.05 else "warning"
        score -= 10.0 if sev_429 == "critical" else 5.0
        if summary.target_kind == "llm_gateway":
            limiter_scope = "LLM Gateway RPM/TPM quota or concurrency cap"
            rec_429 = (
                "Reduce request/token arrival rate, add exponential backoff with jitter, "
                "distribute traffic across API keys/deployments, or raise gateway RPM/TPM limits."
            )
        else:
            limiter_scope = "OrderAgent auth/API rate-limiting threshold"
            rec_429 = (
                "Review OrderAgent per-IP/per-account rate-limit rules, expand virtual-user "
                "account pools, or increase rate-limit burst ceilings for load capacity."
            )
        findings.append(
            DiagnosticFinding(
                severity=sev_429,
                code="HTTP_429_RATE_LIMITED",
                title="Rate Limit Threshold Exceeded (HTTP 429)",
                evidence=(
                    f"{count_429} HTTP 429 response(s) ({rate_429 * 100:.2f}% of requests) "
                    f"indicating {limiter_scope} was hit."
                ),
                recommendation=rec_429,
            )
        )

    count_502 = _count_unexpected_category(summary, records, "http_502", status_code=502)
    count_503 = _count_unexpected_category(summary, records, "http_503", status_code=503)
    count_timeout = _count_unexpected_category(summary, records, "timeout")
    count_connect = _count_unexpected_category(summary, records, "connect_error")
    count_5xx = _count_unexpected_category(summary, records, "http_5xx")
    upstream_errors = count_502 + count_503 + count_timeout + count_connect

    if upstream_errors > 0:
        upstream_rate = upstream_errors / denom_requests
        sev_up: Severity = (
            "critical" if (upstream_rate >= 0.05 or upstream_errors >= 10) else "warning"
        )
        score -= 10.0 if sev_up == "critical" else 5.0
        parts = [
            f"{label}={cnt}"
            for label, cnt in (
                ("http_502", count_502),
                ("http_503", count_503),
                ("timeout", count_timeout),
                ("connect_error", count_connect),
            )
            if cnt > 0
        ]
        ep_hint = _top_endpoints_for_error(
            records,
            {"http_502", "http_503", "timeout", "connect_error"},
            {502, 503},
        )
        ep_clause = f"; affected endpoints: {ep_hint}" if ep_hint else ""
        findings.append(
            DiagnosticFinding(
                severity=sev_up,
                code="UPSTREAM_SATURATION_OR_TIMEOUT",
                title="Upstream Saturation, Timeouts, or Connection Pool Exhaustion",
                evidence=(
                    f"{upstream_errors} upstream/availability failure(s) "
                    f"({upstream_rate * 100:.2f}% of requests: {', '.join(parts)}){ep_clause}."
                ),
                recommendation=(
                    "Check upstream LLM/RAG provider saturation, server worker concurrency, "
                    "HTTP connection pool ceilings (max_connections/keepalive), and request "
                    "timeout budgets."
                ),
            )
        )
    elif count_5xx > 0:
        rate_5xx = count_5xx / denom_requests
        sev_5xx: Severity = "critical" if rate_5xx >= 0.05 else "warning"
        score -= 8.0 if sev_5xx == "critical" else 4.0
        findings.append(
            DiagnosticFinding(
                severity=sev_5xx,
                code="HTTP_5XX_SERVER_ERRORS",
                title="Unhandled Server 5xx Errors Detected",
                evidence=f"{count_5xx} HTTP 5xx error(s) ({rate_5xx * 100:.2f}% of requests).",
                recommendation=(
                    "Inspect server application tracebacks and resource limits for unhandled "
                    "exceptions under concurrent load."
                ),
            )
        )

    # 6. White-Box Correlation Stage Breakdown
    dominant_stage: str | None = None
    dominant_ms = 0.0
    dominant_pct = 0.0
    if summary.correlation is not None and summary.correlation.matched_requests > 0:
        corr = summary.correlation
        dominant_stage, dominant_ms, dominant_pct, stage_breakdown = _analyze_correlation(corr)
        if dominant_stage is not None:
            ranked_stages = sorted(
                stage_breakdown.items(),
                key=lambda item: item[1][0],
                reverse=True,
            )
            breakdown_str = ", ".join(
                f"{name}={ms:.1f}ms ({pct:.1f}%)" for name, (ms, pct) in ranked_stages
            )
            is_actionable_bottleneck = dominant_pct >= 45.0 and (
                dominant_ms >= 800.0
                or summary.latency.p95_ms >= 1500.0
                or tail_ratio >= 3.0
                or (dominant_stage == "rag_binding" and dominant_ms >= 250.0)
            )
            sev_stage: Severity = "warning" if is_actionable_bottleneck else "info"
            if sev_stage == "warning":
                score -= 5.0
            findings.append(
                DiagnosticFinding(
                    severity=sev_stage,
                    code=f"BOTTLENECK_{dominant_stage.upper()}",
                    title=f"Dominant Latency Stage: {dominant_stage} ({dominant_pct:.1f}%)",
                    evidence=(
                        f"Matched {corr.matched_requests}/{corr.total_chat_requests} chat "
                        f"requests (match_rate={corr.match_rate * 100:.1f}%). "
                        f"Stage shares: {breakdown_str}."
                    ),
                    recommendation=_STAGE_RECOMMENDATIONS.get(
                        dominant_stage,
                        "Profile the dominant server execution stage to reduce latency.",
                    ),
                )
            )
        if corr.total_chat_requests > 0 and corr.match_rate < 0.5:
            findings.append(
                DiagnosticFinding(
                    severity="info",
                    code="LOW_CORRELATION_MATCH_RATE",
                    title="Low White-Box Log Correlation Match Rate",
                    evidence=(
                        f"Only {corr.matched_requests}/{corr.total_chat_requests} chat requests "
                        f"({corr.match_rate * 100:.1f}%) matched server diagnostics."
                    ),
                    recommendation=(
                        "Verify X-Request-ID header propagation and ensure orderagent_log_dir "
                        "points to the active server JSONL diagnostic log directory."
                    ),
                )
            )

    # 7. LLM Gateway Streaming Metrics (TTFT / Decode Throughput)
    streaming_bottleneck = False
    if summary.streaming_ttft is not None and (
        summary.streaming_ttft.count > 0
        or summary.streaming_ttft.p95_ms > 0
        or summary.streaming_ttft.mean_ms > 0
    ):
        ttft = summary.streaming_ttft
        ttft_p95 = ttft.p95_ms if ttft.p95_ms > 0 else ttft.mean_ms
        if ttft_p95 >= 5000.0:
            streaming_bottleneck = True
            score -= 12.0
            findings.append(
                DiagnosticFinding(
                    severity="critical",
                    code="LLM_TTFT_CRITICAL",
                    title="Critical Streaming Time-To-First-Token (TTFT)",
                    evidence=(
                        f"Streaming TTFT P95={ttft_p95:.1f}ms (P50={ttft.p50_ms:.1f}ms, "
                        f"mean={ttft.mean_ms:.1f}ms) exceeds 5000ms threshold."
                    ),
                    recommendation=(
                        "Reduce prompt length, enable prefix/KV caching, lower concurrent "
                        "prefill pressure, or scale upstream LLM inference capacity."
                    ),
                )
            )
        elif ttft_p95 >= 2000.0:
            streaming_bottleneck = True
            score -= 6.0
            findings.append(
                DiagnosticFinding(
                    severity="warning",
                    code="LLM_TTFT_HIGH",
                    title="Elevated Streaming Time-To-First-Token (TTFT)",
                    evidence=(
                        f"Streaming TTFT P95={ttft_p95:.1f}ms (P50={ttft.p50_ms:.1f}ms, "
                        f"mean={ttft.mean_ms:.1f}ms) exceeds 2000ms threshold."
                    ),
                    recommendation=(
                        "Monitor upstream prefill queuing, optimize prompt size, and verify "
                        "streaming chunk flushing along proxy hops."
                    ),
                )
            )

    if summary.avg_tokens_per_second is not None and summary.avg_tokens_per_second > 0:
        tps = summary.avg_tokens_per_second
        if tps < 10.0:
            streaming_bottleneck = True
            score -= 10.0
            findings.append(
                DiagnosticFinding(
                    severity="critical",
                    code="LLM_THROUGHPUT_CRITICAL",
                    title="Critically Low Streaming Decode Throughput",
                    evidence=f"Average decode speed is {tps:.2f} tokens/sec (< 10 tok/s).",
                    recommendation=(
                        "Check LLM Gateway GPU KV-cache saturation, batch contention, "
                        "or upstream token-rate throttling."
                    ),
                )
            )
        elif tps < 25.0:
            streaming_bottleneck = True
            score -= 5.0
            findings.append(
                DiagnosticFinding(
                    severity="warning",
                    code="LLM_THROUGHPUT_LOW",
                    title="Sub-Optimal Streaming Decode Throughput",
                    evidence=f"Average decode speed is {tps:.2f} tokens/sec (< 25 tok/s).",
                    recommendation=(
                        "Benchmark lower concurrency levels or faster model endpoints to "
                        "maintain responsive streaming output."
                    ),
                )
            )

    # 8. Step-Load Saturation & Safe RPS Capacity Estimation
    sat_point, last_safe_stage = _find_effective_saturation(summary)
    estimated_safe_rps: float | None = None
    saturation_detected = sat_point is not None

    if sat_point is not None:
        if last_safe_stage is not None:
            estimated_safe_rps = round(last_safe_stage.rps * 0.8, 3)
            safe_evidence = (
                f"Last unsaturated stage '{last_safe_stage.stage_label}' sustained "
                f"{last_safe_stage.rps:.2f} RPS (P95={last_safe_stage.p95_ms:.1f}ms, "
                f"error_rate={last_safe_stage.error_rate * 100:.2f}%); recommended safe "
                f"ceiling (80% headroom) is {estimated_safe_rps:.2f} RPS."
            )
        else:
            base_rps = sat_point.rps if sat_point.rps > 0 else observed_rps
            estimated_safe_rps = round(base_rps * 0.6, 3) if base_rps > 0 else None
            safe_evidence = (
                "Saturation occurred at the initial tested stage; conservative safe RPS "
                f"estimate is {estimated_safe_rps:.2f} RPS (re-run with lower starting load)."
                if estimated_safe_rps is not None
                else "Saturation occurred at the initial tested stage with zero throughput."
            )

        sev_sat: Severity = "critical" if sat_point.error_rate >= 0.10 else "warning"
        score -= 12.0 if sev_sat == "critical" else 8.0
        findings.append(
            DiagnosticFinding(
                severity=sev_sat,
                code="STEP_SATURATION_DETECTED",
                title=f"Capacity Saturation Detected at Stage '{sat_point.stage_label}'",
                evidence=(
                    f"Stage {sat_point.stage_index} ('{sat_point.stage_label}', "
                    f"target={sat_point.target_load}) saturated at {sat_point.rps:.2f} RPS "
                    f"(P95={sat_point.p95_ms:.1f}ms, P99={sat_point.p99_ms:.1f}ms, "
                    f"error_rate={sat_point.error_rate * 100:.2f}%). {safe_evidence}"
                ),
                recommendation=(
                    f"Set production autoscaling and rate-limit targets near "
                    f"{estimated_safe_rps:.2f} RPS to preserve a 20% safety margin below "
                    "the saturation knee."
                    if estimated_safe_rps is not None
                    else "Lower initial load and isolate the bottleneck before scaling traffic."
                ),
            )
        )
    elif last_safe_stage is not None:
        estimated_safe_rps = round(last_safe_stage.rps * 0.8, 3)
        findings.append(
            DiagnosticFinding(
                severity="info",
                code="STEP_NO_SATURATION_REACHED",
                title="No Saturation Reached Across Step Stages",
                evidence=(
                    f"Highest tested stage '{last_safe_stage.stage_label}' remained unsaturated "
                    f"at {last_safe_stage.rps:.2f} RPS (P95={last_safe_stage.p95_ms:.1f}ms). "
                    f"Proven conservative safe ceiling: {estimated_safe_rps:.2f} RPS."
                ),
                recommendation=(
                    "Extend the step-load profile to higher concurrency/RPS targets if you "
                    "want to discover the true upper capacity knee."
                ),
            )
        )

    # 9. Little's Law Queuing vs Think-Time Classification
    queuing_saturated = (
        total_requests > 0
        and observed_peak_vus > 0
        and concurrency_efficiency >= 0.90
        and (
            tail_ratio >= 3.0
            or error_rate >= 0.02
            or saturation_detected
            or summary.latency.mean_ms >= 1000.0
        )
    )
    if queuing_saturated:
        saturation_detected = True
        score -= 6.0
        findings.append(
            DiagnosticFinding(
                severity="warning",
                code="QUEUING_SATURATION",
                title="Queuing-Dominated Concurrency Saturation (Little's Law)",
                evidence=(
                    f"Little's Law L = {observed_rps:.2f} RPS * {mean_s:.3f}s = {littles_l:.2f} "
                    f"in-flight requests vs peak_vus={observed_peak_vus} "
                    f"(efficiency={concurrency_efficiency * 100:.1f}%)."
                ),
                recommendation=(
                    "Virtual users are continuously blocked waiting on server responses. "
                    "Scale server workers/upstream concurrency or reduce per-request service time."
                ),
            )
        )
    elif (
        total_requests > 0
        and observed_peak_vus >= 2
        and concurrency_efficiency < 0.30
        and summary.load_model == "closed_vu"
        and not saturation_detected
        and error_rate < 0.02
    ):
        findings.append(
            DiagnosticFinding(
                severity="info",
                code="THINK_TIME_DOMINATED",
                title="Think-Time Dominated Workload Profile",
                evidence=(
                    f"Little's Law L = {littles_l:.2f} average in-flight requests vs "
                    f"peak_vus={observed_peak_vus} "
                    f"(efficiency={concurrency_efficiency * 100:.1f}%)."
                ),
                recommendation=(
                    "Virtual users spend most time in think time rather than server execution. "
                    "To stress server capacity further, reduce think time, raise VUs, or "
                    "switch to open_rps arrivals."
                ),
            )
        )

    if not saturation_detected and (
        error_rate >= 0.10 or (upstream_errors / denom_requests) >= 0.05
    ):
        saturation_detected = True

    # 10. SLO Gate Failures
    failed_slos = [chk for chk in summary.slo_checks if not chk.passed]
    if not summary.slo_passed or failed_slos:
        slo_penalty = min(15.0, max(6.0, len(failed_slos) * 4.0)) if failed_slos else 8.0
        score -= slo_penalty
        slo_summary = (
            "; ".join(f"{chk.name}: {chk.message}" for chk in failed_slos[:4])
            if failed_slos
            else "summary.slo_passed=False"
        )
        findings.append(
            DiagnosticFinding(
                severity="warning",
                code="SLO_GATE_FAILED",
                title=f"SLO Gate Failed ({len(failed_slos) or 1} violation(s))",
                evidence=slo_summary,
                recommendation=(
                    "Resolve the failing SLO metrics above before promoting this build "
                    "to production."
                ),
            )
        )

    # 11. Bottleneck Summary Synthesis
    bottleneck_summary = _build_bottleneck_summary(
        cross_user_leaks=cross_user_leaks,
        dominant_stage=dominant_stage,
        dominant_ms=dominant_ms,
        dominant_pct=dominant_pct,
        count_429=count_429,
        unexpected_409=unexpected_409,
        upstream_errors=upstream_errors,
        streaming_bottleneck=streaming_bottleneck,
        tail_ratio=tail_ratio,
        saturation_detected=saturation_detected,
        sat_point=sat_point,
        concurrency_efficiency=concurrency_efficiency,
        load_model=summary.load_model,
        total_requests=total_requests,
    )

    # Final Score & Grade
    health_score = max(0, min(100, round(score)))
    if cross_user_leaks > 0:
        health_score = min(health_score, 49)
    grade = _score_to_grade(health_score)

    findings.sort(key=lambda f: (_SEVERITY_ORDER[f.severity], f.code))

    capacity = CapacityEstimate(
        observed_peak_vus=observed_peak_vus,
        observed_rps=round(observed_rps, 4),
        littles_law_expected_concurrency=littles_l,
        concurrency_efficiency=concurrency_efficiency,
        tail_amplification_ratio=tail_ratio,
        estimated_safe_rps=estimated_safe_rps,
        saturation_detected=saturation_detected,
        bottleneck_summary=bottleneck_summary,
    )

    return DiagnosticInsights(
        run_id=summary.run_id,
        health_score=health_score,
        grade=grade,
        capacity=capacity,
        findings=findings,
    )


def _build_bottleneck_summary(
    *,
    cross_user_leaks: int,
    dominant_stage: str | None,
    dominant_ms: float,
    dominant_pct: float,
    count_429: int,
    unexpected_409: int,
    upstream_errors: int,
    streaming_bottleneck: bool,
    tail_ratio: float,
    saturation_detected: bool,
    sat_point: StepStagePoint | None,
    concurrency_efficiency: float,
    load_model: str,
    total_requests: int,
) -> str:
    if total_requests == 0:
        return "No requests recorded; bottleneck cannot be determined."
    if cross_user_leaks > 0:
        return (
            f"CRITICAL security isolation breach ({cross_user_leaks} cross-user leak(s)); "
            "remediate before capacity tuning."
        )
    if dominant_stage is not None and dominant_pct >= 40.0:
        extra = f"; tail amplification {tail_ratio:.2f}x" if tail_ratio >= 3.0 else ""
        return (
            f"Primary server stage bottleneck: {dominant_stage} "
            f"({dominant_pct:.1f}% of correlated latency, ~{dominant_ms:.1f}ms){extra}."
        )
    if count_429 > 0 and count_429 >= max(unexpected_409, upstream_errors):
        return f"Rate limiting (HTTP 429 x{count_429}) capping effective throughput."
    if unexpected_409 > 0 and unexpected_409 >= upstream_errors:
        return f"Session lock / SQLite write contention (HTTP 409 x{unexpected_409})."
    if upstream_errors > 0:
        return (
            f"Upstream saturation or connection timeouts ({upstream_errors} failures) "
            "constraining throughput."
        )
    if streaming_bottleneck:
        return "LLM Gateway streaming bottleneck (elevated TTFT or low token decode speed)."
    if tail_ratio >= 3.0:
        return f"High tail-latency amplification (P99/P50 = {tail_ratio:.2f}x)."
    if saturation_detected:
        if sat_point is not None:
            return (
                f"Throughput saturation detected at stage '{sat_point.stage_label}' "
                f"({sat_point.rps:.2f} RPS)."
            )
        return "System saturation detected under observed load."
    if load_model == "closed_vu" and concurrency_efficiency < 0.30:
        return "No bottleneck detected; workload is think-time dominated with spare capacity."
    return "Healthy performance profile; no dominant bottleneck detected."
