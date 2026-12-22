"""Exact latency distribution statistics, saturation detection, SLO gates, and A/B diffing."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from agentstress.config import SLOThresholdsConfig, StressPlanConfig
from agentstress.models import (
    ComparisonReport,
    CorrelatedBreakdown,
    GroupStats,
    LatencyStats,
    MetricDelta,
    RequestRecord,
    RunSummary,
    SLOCheckResult,
    StepStagePoint,
    TimeSeriesBucket,
)

_HTTP_5XX_CATEGORIES = ("http_502", "http_503", "http_5xx")


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (Type 7) on a non-empty sorted sequence."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    rank = (q / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def compute_latency_stats(values_ms: Sequence[float]) -> LatencyStats:
    """Compute exact sorted latency statistics (percentiles via linear interpolation)."""
    if not values_ms:
        return LatencyStats()

    ordered = sorted(float(v) for v in values_ms)
    n = len(ordered)
    mean = math.fsum(ordered) / n
    if n > 1:
        variance = math.fsum((x - mean) ** 2 for x in ordered) / n
        stddev = math.sqrt(max(variance, 0.0))
    else:
        stddev = 0.0

    return LatencyStats(
        count=n,
        min_ms=ordered[0],
        max_ms=ordered[-1],
        mean_ms=mean,
        stddev_ms=stddev,
        p50_ms=_percentile(ordered, 50.0),
        p75_ms=_percentile(ordered, 75.0),
        p90_ms=_percentile(ordered, 90.0),
        p95_ms=_percentile(ordered, 95.0),
        p99_ms=_percentile(ordered, 99.0),
        p999_ms=_percentile(ordered, 99.9),
    )


def detect_saturation_point(step_profile: list[StepStagePoint]) -> StepStagePoint | None:
    """Identify the first saturation breakpoint in an ordered step-load profile.

    Marks ``saturated = True`` on the first stage (after index 0) matching any of:
    (a) error-rate cliff: ``error_rate > 0.05`` while previous stage was ``<= 0.02``;
    (b) latency knee + throughput plateau: ``p95_ms >= baseline_p95 * 2.5`` (with
        ``baseline_p95 > 0``) and ``rps <= prev.rps * 1.05``;
    (c) throughput collapse: ``rps < prev.rps * 0.90`` despite higher ``target_load``.
    """
    for stage in step_profile:
        stage.saturated = False

    if len(step_profile) < 2:
        return None

    baseline_p95 = step_profile[0].p95_ms

    for idx in range(1, len(step_profile)):
        prev = step_profile[idx - 1]
        curr = step_profile[idx]

        error_cliff = curr.error_rate > 0.05 and prev.error_rate <= 0.02
        latency_knee = (
            baseline_p95 > 0.0
            and curr.p95_ms >= baseline_p95 * 2.5
            and curr.rps <= prev.rps * 1.05
        )
        throughput_drop = curr.target_load > prev.target_load and curr.rps < prev.rps * 0.90

        if error_cliff or latency_knee or throughput_drop:
            curr.saturated = True
            return curr

    return None


def evaluate_slo(summary: RunSummary, slo: SLOThresholdsConfig) -> list[SLOCheckResult]:
    """Evaluate all configured (non-None) SLO thresholds against a RunSummary."""
    checks: list[SLOCheckResult] = []

    if slo.max_error_rate is not None:
        actual = summary.error_rate
        passed = actual <= slo.max_error_rate
        checks.append(
            SLOCheckResult(
                name="max_error_rate",
                metric="error_rate",
                actual=actual,
                threshold=slo.max_error_rate,
                comparator="<=",
                passed=passed,
                message=(
                    f"error_rate={actual:.4f} <= {slo.max_error_rate:.4f}"
                    if passed
                    else f"error_rate={actual:.4f} exceeded max_error_rate={slo.max_error_rate:.4f}"
                ),
            )
        )

    if slo.max_p95_ms is not None:
        actual = summary.latency.p95_ms
        passed = actual <= slo.max_p95_ms
        checks.append(
            SLOCheckResult(
                name="max_p95_ms",
                metric="latency.p95_ms",
                actual=actual,
                threshold=slo.max_p95_ms,
                comparator="<=",
                passed=passed,
                message=(
                    f"p95={actual:.2f}ms <= {slo.max_p95_ms:.2f}ms"
                    if passed
                    else f"p95={actual:.2f}ms exceeded max_p95_ms={slo.max_p95_ms:.2f}ms"
                ),
            )
        )

    if slo.max_p99_ms is not None:
        actual = summary.latency.p99_ms
        passed = actual <= slo.max_p99_ms
        checks.append(
            SLOCheckResult(
                name="max_p99_ms",
                metric="latency.p99_ms",
                actual=actual,
                threshold=slo.max_p99_ms,
                comparator="<=",
                passed=passed,
                message=(
                    f"p99={actual:.2f}ms <= {slo.max_p99_ms:.2f}ms"
                    if passed
                    else f"p99={actual:.2f}ms exceeded max_p99_ms={slo.max_p99_ms:.2f}ms"
                ),
            )
        )

    if slo.max_ttft_p95_ms is not None and summary.streaming_ttft is not None:
        actual = summary.streaming_ttft.p95_ms
        passed = actual <= slo.max_ttft_p95_ms
        checks.append(
            SLOCheckResult(
                name="max_ttft_p95_ms",
                metric="streaming_ttft.p95_ms",
                actual=actual,
                threshold=slo.max_ttft_p95_ms,
                comparator="<=",
                passed=passed,
                message=(
                    f"ttft_p95={actual:.2f}ms <= {slo.max_ttft_p95_ms:.2f}ms"
                    if passed
                    else (
                        f"ttft_p95={actual:.2f}ms exceeded "
                        f"max_ttft_p95_ms={slo.max_ttft_p95_ms:.2f}ms"
                    )
                ),
            )
        )

    if slo.min_rps is not None:
        actual = summary.overall_rps
        passed = actual >= slo.min_rps
        checks.append(
            SLOCheckResult(
                name="min_rps",
                metric="overall_rps",
                actual=actual,
                threshold=slo.min_rps,
                comparator=">=",
                passed=passed,
                message=(
                    f"overall_rps={actual:.2f} >= {slo.min_rps:.2f}"
                    if passed
                    else f"overall_rps={actual:.2f} below min_rps={slo.min_rps:.2f}"
                ),
            )
        )

    if slo.max_cross_user_leaks is not None:
        raw_leaks = summary.metadata.get("cross_user_leaks", 0)
        leaks = float(raw_leaks)
        threshold = float(slo.max_cross_user_leaks)
        passed = leaks <= threshold
        checks.append(
            SLOCheckResult(
                name="max_cross_user_leaks",
                metric="cross_user_leaks",
                actual=leaks,
                threshold=threshold,
                comparator="<=",
                passed=passed,
                message=(
                    f"cross_user_leaks={int(leaks)} <= {slo.max_cross_user_leaks}"
                    if passed
                    else (
                        f"cross_user_leaks={int(leaks)} exceeded "
                        f"max_cross_user_leaks={slo.max_cross_user_leaks}"
                    )
                ),
            )
        )

    if slo.max_5xx_rate is not None:
        count_5xx = sum(summary.error_categories.get(cat, 0) for cat in _HTTP_5XX_CATEGORIES)
        rate_5xx = (count_5xx / summary.total_requests) if summary.total_requests > 0 else 0.0
        passed = rate_5xx <= slo.max_5xx_rate
        checks.append(
            SLOCheckResult(
                name="max_5xx_rate",
                metric="5xx_rate",
                actual=rate_5xx,
                threshold=slo.max_5xx_rate,
                comparator="<=",
                passed=passed,
                message=(
                    f"5xx_rate={rate_5xx:.4f} <= {slo.max_5xx_rate:.4f}"
                    if passed
                    else f"5xx_rate={rate_5xx:.4f} exceeded max_5xx_rate={slo.max_5xx_rate:.4f}"
                ),
            )
        )

    return checks


def _build_delta(
    metric: str,
    baseline: float | None,
    candidate: float | None,
    *,
    higher_is_better: bool,
) -> MetricDelta:
    """Build a MetricDelta entry with absolute/percentage diff and improvement flag."""
    if baseline is None or candidate is None:
        return MetricDelta(
            metric=metric,
            baseline=baseline,
            candidate=candidate,
            abs_delta=None,
            pct_delta=None,
            improved=None,
        )

    abs_delta = candidate - baseline
    if baseline != 0.0:
        pct_delta: float | None = (abs_delta / abs(baseline)) * 100.0
    elif candidate == 0.0:
        pct_delta = 0.0
    else:
        pct_delta = None

    if abs(abs_delta) <= 1e-12:
        improved: bool | None = None
    elif higher_is_better:
        improved = candidate > baseline
    else:
        improved = candidate < baseline

    return MetricDelta(
        metric=metric,
        baseline=baseline,
        candidate=candidate,
        abs_delta=abs_delta,
        pct_delta=pct_delta,
        improved=improved,
    )


def compare_runs(baseline: RunSummary, candidate: RunSummary) -> ComparisonReport:
    """Compute a structured A/B benchmark diff report between two RunSummaries."""
    deltas: list[MetricDelta] = [
        _build_delta(
            "overall_rps",
            baseline.overall_rps,
            candidate.overall_rps,
            higher_is_better=True,
        ),
        _build_delta(
            "error_rate",
            baseline.error_rate,
            candidate.error_rate,
            higher_is_better=False,
        ),
        _build_delta(
            "latency.p50_ms",
            baseline.latency.p50_ms,
            candidate.latency.p50_ms,
            higher_is_better=False,
        ),
        _build_delta(
            "latency.p90_ms",
            baseline.latency.p90_ms,
            candidate.latency.p90_ms,
            higher_is_better=False,
        ),
        _build_delta(
            "latency.p95_ms",
            baseline.latency.p95_ms,
            candidate.latency.p95_ms,
            higher_is_better=False,
        ),
        _build_delta(
            "latency.p99_ms",
            baseline.latency.p99_ms,
            candidate.latency.p99_ms,
            higher_is_better=False,
        ),
    ]

    if baseline.streaming_ttft is not None or candidate.streaming_ttft is not None:
        deltas.append(
            _build_delta(
                "streaming_ttft.p95_ms",
                baseline.streaming_ttft.p95_ms if baseline.streaming_ttft is not None else None,
                candidate.streaming_ttft.p95_ms if candidate.streaming_ttft is not None else None,
                higher_is_better=False,
            )
        )

    if baseline.avg_tokens_per_second is not None or candidate.avg_tokens_per_second is not None:
        deltas.append(
            _build_delta(
                "avg_tokens_per_second",
                baseline.avg_tokens_per_second,
                candidate.avg_tokens_per_second,
                higher_is_better=True,
            )
        )

    base_scenarios = {s.name: s for s in baseline.by_scenario}
    cand_scenarios = {s.name: s for s in candidate.by_scenario}
    all_scenario_names = sorted(set(base_scenarios) | set(cand_scenarios))

    scenario_deltas: dict[str, list[MetricDelta]] = {}
    for name in all_scenario_names:
        b_sc = base_scenarios.get(name)
        c_sc = cand_scenarios.get(name)
        sc_list = [
            _build_delta(
                "rps",
                b_sc.rps if b_sc is not None else None,
                c_sc.rps if c_sc is not None else None,
                higher_is_better=True,
            ),
            _build_delta(
                "error_rate",
                b_sc.error_rate if b_sc is not None else None,
                c_sc.error_rate if c_sc is not None else None,
                higher_is_better=False,
            ),
            _build_delta(
                "latency.p50_ms",
                b_sc.latency.p50_ms if b_sc is not None else None,
                c_sc.latency.p50_ms if c_sc is not None else None,
                higher_is_better=False,
            ),
            _build_delta(
                "latency.p95_ms",
                b_sc.latency.p95_ms if b_sc is not None else None,
                c_sc.latency.p95_ms if c_sc is not None else None,
                higher_is_better=False,
            ),
            _build_delta(
                "latency.p99_ms",
                b_sc.latency.p99_ms if b_sc is not None else None,
                c_sc.latency.p99_ms if c_sc is not None else None,
                higher_is_better=False,
            ),
        ]
        b_ttft = b_sc.avg_ttft_ms if b_sc is not None else None
        c_ttft = c_sc.avg_ttft_ms if c_sc is not None else None
        if b_ttft is not None or c_ttft is not None:
            sc_list.append(_build_delta("avg_ttft_ms", b_ttft, c_ttft, higher_is_better=False))

        b_tps = b_sc.avg_tokens_per_second if b_sc is not None else None
        c_tps = c_sc.avg_tokens_per_second if c_sc is not None else None
        if b_tps is not None or c_tps is not None:
            sc_list.append(
                _build_delta("avg_tokens_per_second", b_tps, c_tps, higher_is_better=True)
            )
        scenario_deltas[name] = sc_list

    delta_map = {d.metric: d for d in deltas}
    score = 0
    severe_error_regression = False

    err_d = delta_map["error_rate"]
    if err_d.abs_delta is not None:
        if err_d.abs_delta >= 0.02:
            score -= 3
            severe_error_regression = True
        elif err_d.abs_delta <= -0.02:
            score += 3
        elif err_d.abs_delta >= 0.005:
            score -= 1
        elif err_d.abs_delta <= -0.005:
            score += 1

    rps_d = delta_map["overall_rps"]
    if rps_d.pct_delta is not None:
        if rps_d.pct_delta >= 5.0:
            score += 2
        elif rps_d.pct_delta <= -5.0:
            score -= 2

    p95_d = delta_map["latency.p95_ms"]
    if p95_d.pct_delta is not None:
        if p95_d.pct_delta <= -5.0:
            score += 2
        elif p95_d.pct_delta >= 5.0:
            score -= 2

    p99_d = delta_map["latency.p99_ms"]
    if p99_d.pct_delta is not None:
        if p99_d.pct_delta <= -5.0:
            score += 1
        elif p99_d.pct_delta >= 5.0:
            score -= 1

    ttft_d = delta_map.get("streaming_ttft.p95_ms")
    if ttft_d is not None and ttft_d.pct_delta is not None:
        if ttft_d.pct_delta <= -5.0:
            score += 1
        elif ttft_d.pct_delta >= 5.0:
            score -= 1

    tps_d = delta_map.get("avg_tokens_per_second")
    if tps_d is not None and tps_d.pct_delta is not None:
        if tps_d.pct_delta >= 5.0:
            score += 1
        elif tps_d.pct_delta <= -5.0:
            score -= 1

    verdict: Literal["improved", "regressed", "neutral"]
    if severe_error_regression or score < 0:
        verdict = "regressed"
    elif score > 0:
        verdict = "improved"
    else:
        verdict = "neutral"

    notes: list[str] = []
    verdict_cn = {
        "improved": "整体性能提升 (improved)",
        "regressed": "整体性能退化 (regressed)",
        "neutral": "整体性能持平 (neutral)",
    }[verdict]
    notes.append(f"综合结论 / Verdict: {verdict_cn}")

    if rps_d.baseline is not None and rps_d.candidate is not None:
        pct_str = f" ({rps_d.pct_delta:+.1f}%)" if rps_d.pct_delta is not None else ""
        notes.append(
            f"吞吐量 / RPS: {rps_d.baseline:.2f} -> {rps_d.candidate:.2f} req/s{pct_str}"
        )

    if p95_d.baseline is not None and p95_d.candidate is not None:
        pct_str = f" ({p95_d.pct_delta:+.1f}%)" if p95_d.pct_delta is not None else ""
        notes.append(
            f"P95 延迟 / P95 Latency: {p95_d.baseline:.1f}ms -> {p95_d.candidate:.1f}ms{pct_str}"
        )

    if err_d.baseline is not None and err_d.candidate is not None and err_d.abs_delta is not None:
        notes.append(
            f"错误率 / Error Rate: {err_d.baseline * 100:.2f}% -> "
            f"{err_d.candidate * 100:.2f}% ({err_d.abs_delta * 100:+.2f}pp)"
        )
        if severe_error_regression:
            notes.append(
                "警告 / Warning: 候选版本错误率显著上升，"
                "即使延迟降低也可能属于快速失败 (fast-fail)。"
            )

    if ttft_d is not None and ttft_d.baseline is not None and ttft_d.candidate is not None:
        pct_str = f" ({ttft_d.pct_delta:+.1f}%)" if ttft_d.pct_delta is not None else ""
        notes.append(
            f"首字延迟 / TTFT P95: {ttft_d.baseline:.1f}ms -> {ttft_d.candidate:.1f}ms{pct_str}"
        )

    if tps_d is not None and tps_d.baseline is not None and tps_d.candidate is not None:
        pct_str = f" ({tps_d.pct_delta:+.1f}%)" if tps_d.pct_delta is not None else ""
        notes.append(
            f"生成速率 / Tokens/s: {tps_d.baseline:.2f} -> {tps_d.candidate:.2f} tok/s{pct_str}"
        )

    return ComparisonReport(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        deltas=deltas,
        scenario_deltas=scenario_deltas,
        verdict=verdict,
        summary_notes=notes,
    )


@dataclass(slots=True)
class _StageWindow:
    stage_index: int
    label: str
    target_load: float
    start_ts: float
    end_ts: float


def _count_statuses_and_errors(
    records: Sequence[RequestRecord],
) -> tuple[dict[str, int], dict[str, int]]:
    status_counter: Counter[str] = Counter()
    error_counter: Counter[str] = Counter()
    for rec in records:
        status_key = str(rec.status_code) if rec.status_code is not None else "none"
        status_counter[status_key] += 1
        if rec.error_category != "none":
            error_counter[rec.error_category] += 1
        elif not rec.success:
            error_counter["unknown_error"] += 1
    return (
        dict(sorted(status_counter.items())),
        dict(sorted(error_counter.items())),
    )


def _build_group_stats(
    grouped: dict[str, list[RequestRecord]],
    duration_seconds: float,
) -> list[GroupStats]:
    result: list[GroupStats] = []
    for name in sorted(grouped):
        recs = grouped[name]
        req_count = len(recs)
        successes = sum(1 for r in recs if r.success)
        errors = req_count - successes
        error_rate = errors / req_count if req_count > 0 else 0.0
        rps = req_count / duration_seconds if duration_seconds > 0 else 0.0
        latency = compute_latency_stats([r.latency_ms for r in recs])
        status_counts, error_categories = _count_statuses_and_errors(recs)

        ttfts = [
            r.streaming.ttft_ms
            for r in recs
            if r.streaming is not None and r.streaming.ttft_ms is not None
        ]
        tps_vals = [
            r.streaming.tokens_per_second
            for r in recs
            if r.streaming is not None and r.streaming.tokens_per_second is not None
        ]

        result.append(
            GroupStats(
                name=name,
                requests=req_count,
                successes=successes,
                errors=errors,
                error_rate=error_rate,
                rps=rps,
                latency=latency,
                status_counts=status_counts,
                error_categories=error_categories,
                avg_ttft_ms=(math.fsum(ttfts) / len(ttfts)) if ttfts else None,
                avg_tokens_per_second=(math.fsum(tps_vals) / len(tps_vals)) if tps_vals else None,
            )
        )
    return result


class MetricsAggregator:
    """Streaming telemetry collector that finalizes an immutable RunSummary."""

    def __init__(self, run_id: str, plan: StressPlanConfig, started_at: float) -> None:
        self._run_id = run_id
        self._plan = plan
        self._started_at = started_at
        self._records: list[RequestRecord] = []
        self._total_successes = 0
        self._total_errors = 0
        self._vu_samples: dict[int, tuple[int, float]] = {}
        self._stage_windows: list[_StageWindow] = []
        self._health_samples: list[dict[str, Any]] = []
        self._notes: list[str] = []
        self._metadata: dict[str, Any] = {}

    @property
    def total_requests(self) -> int:
        return len(self._records)

    @property
    def total_successes(self) -> int:
        return self._total_successes

    @property
    def total_errors(self) -> int:
        return self._total_errors

    @property
    def current_error_rate(self) -> float:
        total = len(self._records)
        return (self._total_errors / total) if total > 0 else 0.0

    def add(self, record: RequestRecord) -> None:
        """Append a single RequestRecord telemetry sample."""
        self._records.append(record)
        if record.success:
            self._total_successes += 1
        else:
            self._total_errors += 1

    def record_active_vus(self, second_offset: int, active_vus: int, target_load: float) -> None:
        """Record active VU/in-flight count and target load at a 1-second offset."""
        offset = max(0, int(second_offset))
        self._vu_samples[offset] = (max(0, int(active_vus)), float(target_load))

    def record_stage_window(
        self,
        stage_index: int,
        label: str,
        target_load: float,
        start_ts: float,
        end_ts: float,
    ) -> None:
        """Record a load-stage wall-clock execution window for step-profile analysis."""
        window = _StageWindow(
            stage_index=stage_index,
            label=label or f"stage-{stage_index}",
            target_load=float(target_load),
            start_ts=float(start_ts),
            end_ts=float(end_ts),
        )
        for idx, existing in enumerate(self._stage_windows):
            if existing.stage_index == stage_index:
                self._stage_windows[idx] = window
                return
        self._stage_windows.append(window)

    def add_health_sample(self, sample: dict[str, Any]) -> None:
        """Record a target health-probe snapshot."""
        self._health_samples.append(dict(sample))

    def add_note(self, note: str) -> None:
        """Append a human-readable diagnostic note to the run summary."""
        self._notes.append(note)

    def set_metadata(self, key: str, value: Any) -> None:
        """Attach auxiliary metadata to the finalized RunSummary."""
        self._metadata[key] = value

    def _build_timeseries(self, duration_seconds: float) -> list[TimeSeriesBucket]:
        bucket_records: dict[int, list[RequestRecord]] = defaultdict(list)
        for rec in self._records:
            sec = max(0, int(rec.ended_at - self._started_at))
            bucket_records[sec].append(rec)

        if not bucket_records and not self._vu_samples and duration_seconds <= 0.0:
            return []

        candidates = [0]
        if duration_seconds > 0.0:
            candidates.append(max(0, int(math.ceil(duration_seconds)) - 1))
        if bucket_records:
            candidates.append(max(bucket_records))
        if self._vu_samples:
            candidates.append(max(self._vu_samples))
        max_sec = max(candidates)

        series: list[TimeSeriesBucket] = []
        last_vus = 0
        last_target = 0.0

        for sec in range(0, max_sec + 1):
            if sec in self._vu_samples:
                last_vus, last_target = self._vu_samples[sec]

            recs = bucket_records.get(sec, [])
            req_count = len(recs)
            successes = sum(1 for r in recs if r.success)
            errors = req_count - successes
            err_rate = errors / req_count if req_count > 0 else 0.0
            lat = compute_latency_stats([r.latency_ms for r in recs])
            ttfts = [
                r.streaming.ttft_ms
                for r in recs
                if r.streaming is not None and r.streaming.ttft_ms is not None
            ]
            avg_ttft = (math.fsum(ttfts) / len(ttfts)) if ttfts else None

            ts_iso = datetime.fromtimestamp(self._started_at + sec, tz=UTC).isoformat()
            series.append(
                TimeSeriesBucket(
                    second_offset=sec,
                    timestamp_iso=ts_iso,
                    active_vus=last_vus,
                    target_load=last_target,
                    requests=req_count,
                    successes=successes,
                    errors=errors,
                    rps=float(req_count),
                    error_rate=err_rate,
                    p50_ms=lat.p50_ms,
                    p95_ms=lat.p95_ms,
                    p99_ms=lat.p99_ms,
                    avg_ttft_ms=avg_ttft,
                )
            )

        return series

    def _build_step_profile(self) -> tuple[list[StepStagePoint], StepStagePoint | None]:
        if not self._stage_windows:
            return [], None

        ordered_windows = sorted(self._stage_windows, key=lambda w: w.stage_index)
        points: list[StepStagePoint] = []
        last_idx = len(ordered_windows) - 1

        for idx, win in enumerate(ordered_windows):
            is_last = idx == last_idx
            if is_last:
                stage_recs = [
                    r for r in self._records if win.start_ts <= r.started_at <= win.end_ts
                ]
            else:
                stage_recs = [
                    r for r in self._records if win.start_ts <= r.started_at < win.end_ts
                ]

            stage_dur = max(win.end_ts - win.start_ts, 0.0)
            req_count = len(stage_recs)
            errors = sum(1 for r in stage_recs if not r.success)
            rps = req_count / stage_dur if stage_dur > 0.0 else 0.0
            err_rate = errors / req_count if req_count > 0 else 0.0
            lat = compute_latency_stats([r.latency_ms for r in stage_recs])

            points.append(
                StepStagePoint(
                    stage_index=win.stage_index,
                    stage_label=win.label,
                    target_load=win.target_load,
                    duration_seconds=stage_dur,
                    requests=req_count,
                    rps=rps,
                    error_rate=err_rate,
                    p50_ms=lat.p50_ms,
                    p95_ms=lat.p95_ms,
                    p99_ms=lat.p99_ms,
                    saturated=False,
                )
            )

        saturation = detect_saturation_point(points)
        return points, saturation

    def finalize(
        self,
        ended_at: float,
        correlation: CorrelatedBreakdown | None = None,
    ) -> RunSummary:
        """Compute all summary distributions, breakdowns, step profile, and SLO checks."""
        duration_seconds = max(float(ended_at) - self._started_at, 0.0)
        total_requests = len(self._records)
        total_successes = self._total_successes
        total_errors = self._total_errors
        overall_rps = total_requests / duration_seconds if duration_seconds > 0.0 else 0.0
        error_rate = total_errors / total_requests if total_requests > 0 else 0.0

        if self._vu_samples:
            peak_vus = max(v for v, _ in self._vu_samples.values())
        else:
            peak_vus = len({r.vu_id for r in self._records})

        total_bytes_sent = sum(r.bytes_sent for r in self._records)
        total_bytes_received = sum(r.bytes_received for r in self._records)

        latency = compute_latency_stats([r.latency_ms for r in self._records])

        ttft_vals = [
            r.streaming.ttft_ms
            for r in self._records
            if r.streaming is not None and r.streaming.ttft_ms is not None
        ]
        tpot_vals = [
            r.streaming.tpot_ms
            for r in self._records
            if r.streaming is not None and r.streaming.tpot_ms is not None
        ]
        tps_vals = [
            r.streaming.tokens_per_second
            for r in self._records
            if r.streaming is not None and r.streaming.tokens_per_second is not None
        ]

        streaming_ttft = compute_latency_stats(ttft_vals) if ttft_vals else None
        streaming_tpot = compute_latency_stats(tpot_vals) if tpot_vals else None
        avg_tokens_per_second = (math.fsum(tps_vals) / len(tps_vals)) if tps_vals else None

        status_counts, error_categories = _count_statuses_and_errors(self._records)

        by_scenario_map: dict[str, list[RequestRecord]] = defaultdict(list)
        by_endpoint_map: dict[str, list[RequestRecord]] = defaultdict(list)
        cross_user_leaks = 0

        for rec in self._records:
            by_scenario_map[rec.scenario].append(rec)
            ep_key = f"{rec.method.upper()} {rec.endpoint}" if rec.method else rec.endpoint
            by_endpoint_map[ep_key].append(rec)
            if rec.tags.get("cross_user_leak") == "true":
                cross_user_leaks += 1

        by_scenario = _build_group_stats(by_scenario_map, duration_seconds)
        by_endpoint = _build_group_stats(by_endpoint_map, duration_seconds)
        timeseries = self._build_timeseries(duration_seconds)
        step_profile, saturation_point = self._build_step_profile()

        metadata = dict(self._metadata)
        metadata["cross_user_leaks"] = cross_user_leaks

        summary = RunSummary(
            run_id=self._run_id,
            name=self._plan.name,
            target_kind=self._plan.target.kind,
            target_url=self._plan.target.base_url,
            load_model=self._plan.load.model,
            load_shape=self._plan.load.shape,
            started_at_iso=datetime.fromtimestamp(self._started_at, tz=UTC).isoformat(),
            ended_at_iso=datetime.fromtimestamp(ended_at, tz=UTC).isoformat(),
            duration_seconds=duration_seconds,
            peak_vus=peak_vus,
            total_requests=total_requests,
            total_successes=total_successes,
            total_errors=total_errors,
            overall_rps=overall_rps,
            error_rate=error_rate,
            total_bytes_sent=total_bytes_sent,
            total_bytes_received=total_bytes_received,
            latency=latency,
            streaming_ttft=streaming_ttft,
            streaming_tpot=streaming_tpot,
            avg_tokens_per_second=avg_tokens_per_second,
            status_counts=status_counts,
            error_categories=error_categories,
            by_scenario=by_scenario,
            by_endpoint=by_endpoint,
            timeseries=timeseries,
            step_profile=step_profile,
            saturation_point=saturation_point,
            slo_checks=[],
            slo_passed=True,
            correlation=correlation,
            health_samples=list(self._health_samples),
            notes=list(self._notes),
            metadata=metadata,
        )

        slo_checks = evaluate_slo(summary, self._plan.slo)
        summary.slo_checks = slo_checks
        summary.slo_passed = all(c.passed for c in slo_checks)
        return summary
