"""Shared domain models, telemetry records, SLO definitions, and adapter contracts."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TargetKind = Literal["orderagent", "llm_gateway"]
LoadModel = Literal["closed_vu", "open_rps"]
LoadShape = Literal["constant", "ramp", "step", "spike", "soak"]
ErrorCategory = Literal[
    "none",
    "http_401",
    "http_403",
    "http_404",
    "http_409",
    "http_422",
    "http_429",
    "http_502",
    "http_503",
    "http_5xx",
    "http_4xx",
    "timeout",
    "connect_error",
    "protocol_error",
    "assertion_failed",
    "unknown_error",
]


class StageTimings(BaseModel):
    """Server-side per-stage timing breakdown correlated from OrderAgent diagnostics."""

    model_config = ConfigDict(extra="ignore")

    binding_ms: float | None = None
    retrieval_ms: float | None = None
    selection_ms: float | None = None
    rag_total_ms: float | None = None
    tool_ms: float | None = None
    server_turn_ms: float | None = None
    client_overhead_ms: float | None = None
    answer_source: str | None = None
    decision_scope: str | None = None
    server_error_code: str | None = None
    skip_reason: str | None = None


class StreamingMetrics(BaseModel):
    """LLM Gateway SSE streaming token-level latency metrics."""

    model_config = ConfigDict(extra="ignore")

    ttft_ms: float | None = None
    tpot_ms: float | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_second: float | None = None


class RequestRecord(BaseModel):
    """Single atomic HTTP/Agent operation telemetry sample."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    vu_id: int
    iteration: int
    scenario: str
    step: str
    method: str
    endpoint: str
    started_at: float
    ended_at: float
    latency_ms: float
    status_code: int | None = None
    success: bool
    expected_status: bool = True
    error_category: ErrorCategory = "none"
    error_detail: str | None = None
    request_id: str | None = None
    conversation_id: str | None = None
    bytes_sent: int = 0
    bytes_received: int = 0
    stage_timings: StageTimings | None = None
    streaming: StreamingMetrics | None = None
    tags: dict[str, str] = Field(default_factory=dict)


class LatencyStats(BaseModel):
    """Exact latency distribution summary in milliseconds."""

    count: int = 0
    min_ms: float = 0.0
    max_ms: float = 0.0
    mean_ms: float = 0.0
    stddev_ms: float = 0.0
    p50_ms: float = 0.0
    p75_ms: float = 0.0
    p90_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    p999_ms: float = 0.0


class TimeSeriesBucket(BaseModel):
    """1-second aggregated telemetry bucket for time-series visualization."""

    second_offset: int
    timestamp_iso: str
    active_vus: int
    target_load: float
    requests: int
    successes: int
    errors: int
    rps: float
    error_rate: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    avg_ttft_ms: float | None = None


class StepStagePoint(BaseModel):
    """Per-stage summary for step-load breakpoint & saturation analysis."""

    stage_index: int
    stage_label: str
    target_load: float
    duration_seconds: float
    requests: int
    rps: float
    error_rate: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    saturated: bool = False


class SLOCheckResult(BaseModel):
    """Single SLO gate evaluation result."""

    name: str
    metric: str
    actual: float | None
    threshold: float
    comparator: Literal["<=", ">=", "=="]
    passed: bool
    message: str


class GroupStats(BaseModel):
    """Per-scenario or per-endpoint metrics breakdown."""

    name: str
    requests: int
    successes: int
    errors: int
    error_rate: float
    rps: float
    latency: LatencyStats
    status_counts: dict[str, int] = Field(default_factory=dict)
    error_categories: dict[str, int] = Field(default_factory=dict)
    avg_ttft_ms: float | None = None
    avg_tokens_per_second: float | None = None


class CorrelatedBreakdown(BaseModel):
    """Aggregated server-side stage decomposition across matched request_ids."""

    matched_requests: int = 0
    total_chat_requests: int = 0
    match_rate: float = 0.0
    binding_ms: LatencyStats = Field(default_factory=LatencyStats)
    retrieval_ms: LatencyStats = Field(default_factory=LatencyStats)
    selection_ms: LatencyStats = Field(default_factory=LatencyStats)
    rag_total_ms: LatencyStats = Field(default_factory=LatencyStats)
    tool_ms: LatencyStats = Field(default_factory=LatencyStats)
    server_turn_ms: LatencyStats = Field(default_factory=LatencyStats)
    client_overhead_ms: LatencyStats = Field(default_factory=LatencyStats)
    answer_sources: dict[str, int] = Field(default_factory=dict)
    decision_scopes: dict[str, int] = Field(default_factory=dict)
    server_error_codes: dict[str, int] = Field(default_factory=dict)
    skip_reasons: dict[str, int] = Field(default_factory=dict)
    primary_bottleneck: str = "unknown"


class RunSummary(BaseModel):
    """Complete immutable benchmark run report summary."""

    run_id: str
    name: str
    target_kind: TargetKind
    target_url: str
    load_model: LoadModel
    load_shape: LoadShape
    started_at_iso: str
    ended_at_iso: str
    duration_seconds: float
    peak_vus: int
    total_requests: int
    total_successes: int
    total_errors: int
    overall_rps: float
    error_rate: float
    total_bytes_sent: int = 0
    total_bytes_received: int = 0
    latency: LatencyStats
    streaming_ttft: LatencyStats | None = None
    streaming_tpot: LatencyStats | None = None
    avg_tokens_per_second: float | None = None
    status_counts: dict[str, int] = Field(default_factory=dict)
    error_categories: dict[str, int] = Field(default_factory=dict)
    by_scenario: list[GroupStats] = Field(default_factory=list)
    by_endpoint: list[GroupStats] = Field(default_factory=list)
    timeseries: list[TimeSeriesBucket] = Field(default_factory=list)
    step_profile: list[StepStagePoint] = Field(default_factory=list)
    saturation_point: StepStagePoint | None = None
    slo_checks: list[SLOCheckResult] = Field(default_factory=list)
    slo_passed: bool = True
    correlation: CorrelatedBreakdown | None = None
    health_samples: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def now_iso(cls) -> str:
        return datetime.now(UTC).isoformat()


class MetricDelta(BaseModel):
    """Delta comparison between baseline and candidate benchmark runs."""

    metric: str
    baseline: float | None
    candidate: float | None
    abs_delta: float | None
    pct_delta: float | None
    improved: bool | None = None


class ComparisonReport(BaseModel):
    """Structured A/B benchmark diff report."""

    baseline_run_id: str
    candidate_run_id: str
    baseline_name: str
    candidate_name: str
    deltas: list[MetricDelta] = Field(default_factory=list)
    scenario_deltas: dict[str, list[MetricDelta]] = Field(default_factory=dict)
    verdict: Literal["improved", "regressed", "neutral"] = "neutral"
    summary_notes: list[str] = Field(default_factory=list)
