"""Unit tests for precision latency stats, saturation detection, SLO gates, and A/B diffing."""

from __future__ import annotations

import math

import pytest

from agentstress.config import (
    LoadProfileConfig,
    ScenarioWeightConfig,
    SLOThresholdsConfig,
    StressPlanConfig,
    TargetConfig,
)
from agentstress.metrics import (
    MetricsAggregator,
    compare_runs,
    compute_latency_stats,
    detect_saturation_point,
    evaluate_slo,
)
from agentstress.models import (
    CorrelatedBreakdown,
    GroupStats,
    LatencyStats,
    RequestRecord,
    RunSummary,
    StepStagePoint,
    StreamingMetrics,
)


def _make_summary(
    *,
    run_id: str = "run-1",
    name: str = "orderagent-baseline",
    total_requests: int = 100,
    total_errors: int = 0,
    overall_rps: float = 20.0,
    p50_ms: float = 50.0,
    p90_ms: float = 90.0,
    p95_ms: float = 100.0,
    p99_ms: float = 150.0,
    ttft_p95_ms: float | None = None,
    avg_tps: float | None = None,
    error_categories: dict[str, int] | None = None,
    cross_user_leaks: int = 0,
    by_scenario: list[GroupStats] | None = None,
) -> RunSummary:
    total_successes = total_requests - total_errors
    error_rate = total_errors / total_requests if total_requests > 0 else 0.0
    return RunSummary(
        run_id=run_id,
        name=name,
        target_kind="orderagent",
        target_url="http://127.0.0.1:8000",
        load_model="closed_vu",
        load_shape="constant",
        started_at_iso="2026-01-01T00:00:00+00:00",
        ended_at_iso="2026-01-01T00:00:05+00:00",
        duration_seconds=5.0,
        peak_vus=5,
        total_requests=total_requests,
        total_successes=total_successes,
        total_errors=total_errors,
        overall_rps=overall_rps,
        error_rate=error_rate,
        latency=LatencyStats(
            count=total_requests,
            min_ms=10.0,
            max_ms=p99_ms + 20.0,
            mean_ms=p50_ms,
            stddev_ms=15.0,
            p50_ms=p50_ms,
            p75_ms=(p50_ms + p90_ms) / 2.0,
            p90_ms=p90_ms,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            p999_ms=p99_ms + 10.0,
        ),
        streaming_ttft=(
            LatencyStats(count=total_requests, p50_ms=ttft_p95_ms * 0.5, p95_ms=ttft_p95_ms)
            if ttft_p95_ms is not None
            else None
        ),
        avg_tokens_per_second=avg_tps,
        error_categories=error_categories or {},
        by_scenario=by_scenario or [],
        metadata={"cross_user_leaks": cross_user_leaks},
    )


class TestComputeLatencyStats:
    def test_empty_sequence(self) -> None:
        stats = compute_latency_stats([])
        assert stats.count == 0
        assert stats.min_ms == 0.0
        assert stats.max_ms == 0.0
        assert stats.mean_ms == 0.0
        assert stats.stddev_ms == 0.0
        assert stats.p50_ms == 0.0
        assert stats.p95_ms == 0.0
        assert stats.p999_ms == 0.0

    def test_single_item(self) -> None:
        stats = compute_latency_stats([42.5])
        assert stats.count == 1
        assert stats.min_ms == 42.5
        assert stats.max_ms == 42.5
        assert stats.mean_ms == 42.5
        assert stats.stddev_ms == 0.0
        assert stats.p50_ms == 42.5
        assert stats.p75_ms == 42.5
        assert stats.p90_ms == 42.5
        assert stats.p95_ms == 42.5
        assert stats.p99_ms == 42.5
        assert stats.p999_ms == 42.5

    def test_linear_interpolation_small_unsorted(self) -> None:
        stats = compute_latency_stats([40.0, 10.0, 30.0, 20.0])
        assert stats.count == 4
        assert stats.min_ms == 10.0
        assert stats.max_ms == 40.0
        assert stats.mean_ms == pytest.approx(25.0)
        assert stats.stddev_ms == pytest.approx(math.sqrt(125.0))
        assert stats.p50_ms == pytest.approx(25.0)
        assert stats.p75_ms == pytest.approx(32.5)
        assert stats.p90_ms == pytest.approx(37.0)
        assert stats.p95_ms == pytest.approx(38.5)
        assert stats.p99_ms == pytest.approx(39.7)
        assert stats.p999_ms == pytest.approx(39.97)

    def test_exact_percentiles_0_to_100(self) -> None:
        values = [float(i) for i in range(101)]
        stats = compute_latency_stats(list(reversed(values)))
        assert stats.count == 101
        assert stats.min_ms == 0.0
        assert stats.max_ms == 100.0
        assert stats.mean_ms == pytest.approx(50.0)
        assert stats.p50_ms == pytest.approx(50.0)
        assert stats.p75_ms == pytest.approx(75.0)
        assert stats.p90_ms == pytest.approx(90.0)
        assert stats.p95_ms == pytest.approx(95.0)
        assert stats.p99_ms == pytest.approx(99.0)
        assert stats.p999_ms == pytest.approx(99.9)


class TestDetectSaturationPoint:
    def _stage(
        self,
        idx: int,
        target: float,
        rps: float,
        p95: float,
        err: float = 0.0,
    ) -> StepStagePoint:
        return StepStagePoint(
            stage_index=idx,
            stage_label=f"step-{idx + 1}",
            target_load=target,
            duration_seconds=10.0,
            requests=int(rps * 10),
            rps=rps,
            error_rate=err,
            p50_ms=p95 * 0.5,
            p95_ms=p95,
            p99_ms=p95 * 1.3,
        )

    def test_empty_and_single_stage(self) -> None:
        assert detect_saturation_point([]) is None
        single = [self._stage(0, 5, 10.0, 50.0, 0.1)]
        assert detect_saturation_point(single) is None
        assert single[0].saturated is False

    def test_healthy_scaling_no_saturation(self) -> None:
        profile = [
            self._stage(0, 5, 10.0, 80.0, 0.0),
            self._stage(1, 10, 19.5, 100.0, 0.005),
            self._stage(2, 20, 38.0, 140.0, 0.01),
            self._stage(3, 30, 52.0, 180.0, 0.015),
        ]
        assert detect_saturation_point(profile) is None
        assert all(not s.saturated for s in profile)

    def test_error_rate_cliff_triggers_condition_a(self) -> None:
        profile = [
            self._stage(0, 5, 10.0, 80.0, 0.0),
            self._stage(1, 10, 20.0, 90.0, 0.015),
            self._stage(2, 20, 35.0, 110.0, 0.08),
            self._stage(3, 30, 30.0, 300.0, 0.25),
        ]
        sat = detect_saturation_point(profile)
        assert sat is not None
        assert sat.stage_index == 2
        assert sat.saturated is True
        assert profile[2].saturated is True
        assert profile[3].saturated is False

    def test_latency_knee_and_plateau_triggers_condition_b(self) -> None:
        profile = [
            self._stage(0, 5, 15.0, 100.0, 0.0),
            self._stage(1, 10, 28.0, 140.0, 0.0),
            self._stage(2, 20, 29.0, 260.0, 0.01),  # p95>=250 and rps<=28*1.05 (29.4)
            self._stage(3, 30, 25.0, 450.0, 0.02),
        ]
        sat = detect_saturation_point(profile)
        assert sat is not None
        assert sat.stage_index == 2
        assert profile[2].saturated is True

    def test_latency_increase_without_plateau_does_not_trigger_b(self) -> None:
        profile = [
            self._stage(0, 5, 10.0, 100.0, 0.0),
            self._stage(1, 20, 35.0, 260.0, 0.0),  # rps jumped 3.5x (> 1.05x)
        ]
        assert detect_saturation_point(profile) is None

    def test_throughput_drop_despite_higher_load_triggers_condition_c(self) -> None:
        profile = [
            self._stage(0, 5, 20.0, 60.0, 0.0),
            self._stage(1, 10, 38.0, 80.0, 0.0),
            self._stage(2, 20, 32.0, 110.0, 0.01),  # 32 < 38 * 0.90 (34.2) with target 20 > 10
        ]
        sat = detect_saturation_point(profile)
        assert sat is not None
        assert sat.stage_index == 2
        assert profile[2].saturated is True

    def test_cooldown_lower_load_does_not_falsely_trigger_c(self) -> None:
        profile = [
            self._stage(0, 10, 30.0, 60.0, 0.0),
            self._stage(1, 20, 55.0, 80.0, 0.0),
            self._stage(2, 5, 15.0, 55.0, 0.0),  # cooldown: target_load decreased
        ]
        assert detect_saturation_point(profile) is None

    def test_re_running_resets_stale_saturated_flag(self) -> None:
        profile = [
            self._stage(0, 5, 10.0, 60.0, 0.0),
            self._stage(1, 10, 20.0, 70.0, 0.0),
        ]
        profile[0].saturated = True
        profile[1].saturated = True
        assert detect_saturation_point(profile) is None
        assert profile[0].saturated is False
        assert profile[1].saturated is False


class TestEvaluateSLO:
    def test_all_thresholds_pass(self) -> None:
        summary = _make_summary(
            total_requests=200,
            total_errors=2,
            overall_rps=40.0,
            p95_ms=180.0,
            p99_ms=320.0,
            ttft_p95_ms=120.0,
            error_categories={"http_502": 1, "http_429": 1},
            cross_user_leaks=0,
        )
        slo = SLOThresholdsConfig(
            max_error_rate=0.05,
            max_p95_ms=250.0,
            max_p99_ms=500.0,
            max_ttft_p95_ms=200.0,
            min_rps=30.0,
            max_cross_user_leaks=0,
            max_5xx_rate=0.02,
        )
        checks = evaluate_slo(summary, slo)
        assert len(checks) == 7
        assert all(c.passed for c in checks)
        by_name = {c.name: c for c in checks}
        assert by_name["max_5xx_rate"].actual == pytest.approx(1 / 200)
        assert by_name["min_rps"].comparator == ">="

    def test_all_thresholds_fail_including_leaks_and_5xx(self) -> None:
        summary = _make_summary(
            total_requests=100,
            total_errors=10,
            overall_rps=8.0,
            p95_ms=650.0,
            p99_ms=1200.0,
            ttft_p95_ms=450.0,
            error_categories={"http_502": 2, "http_503": 2, "http_5xx": 1, "http_429": 5},
            cross_user_leaks=2,
        )
        slo = SLOThresholdsConfig(
            max_error_rate=0.05,
            max_p95_ms=500.0,
            max_p99_ms=1000.0,
            max_ttft_p95_ms=300.0,
            min_rps=15.0,
            max_cross_user_leaks=0,
            max_5xx_rate=0.03,
        )
        checks = evaluate_slo(summary, slo)
        assert len(checks) == 7
        assert all(not c.passed for c in checks)
        by_name = {c.name: c for c in checks}
        assert by_name["max_5xx_rate"].actual == pytest.approx(0.05)
        assert by_name["max_cross_user_leaks"].actual == 2.0

    def test_ttft_check_omitted_when_no_streaming_metrics(self) -> None:
        summary = _make_summary(total_requests=0, total_errors=0, ttft_p95_ms=None)
        slo = SLOThresholdsConfig(max_ttft_p95_ms=200.0)
        checks = evaluate_slo(summary, slo)
        names = [c.name for c in checks]
        assert "max_ttft_p95_ms" not in names
        assert "max_5xx_rate" in names
        assert all(c.passed for c in checks)


class TestCompareRuns:
    def _scenario_group(
        self,
        name: str,
        rps: float,
        p95: float,
        err: float = 0.0,
        ttft: float | None = None,
        tps: float | None = None,
    ) -> GroupStats:
        return GroupStats(
            name=name,
            requests=100,
            successes=int(100 * (1 - err)),
            errors=int(100 * err),
            error_rate=err,
            rps=rps,
            latency=LatencyStats(
                count=100,
                p50_ms=p95 * 0.5,
                p95_ms=p95,
                p99_ms=p95 * 1.4,
            ),
            avg_ttft_ms=ttft,
            avg_tokens_per_second=tps,
        )

    def test_improved_verdict_and_streaming_deltas(self) -> None:
        base = _make_summary(
            run_id="base-1",
            name="v1",
            overall_rps=20.0,
            p50_ms=100.0,
            p90_ms=180.0,
            p95_ms=200.0,
            p99_ms=300.0,
            ttft_p95_ms=160.0,
            avg_tps=35.0,
            by_scenario=[self._scenario_group("chat_rag_query", 20.0, 200.0, ttft=120.0, tps=35.0)],
        )
        cand = _make_summary(
            run_id="cand-1",
            name="v2",
            overall_rps=28.0,
            p50_ms=70.0,
            p90_ms=130.0,
            p95_ms=140.0,
            p99_ms=210.0,
            ttft_p95_ms=110.0,
            avg_tps=48.0,
            by_scenario=[
                self._scenario_group("chat_rag_query", 28.0, 140.0, ttft=85.0, tps=48.0),
                self._scenario_group("order_lookup", 10.0, 60.0),
            ],
        )

        report = compare_runs(base, cand)
        assert report.verdict == "improved"
        delta_map = {d.metric: d for d in report.deltas}
        assert delta_map["overall_rps"].pct_delta == pytest.approx(40.0)
        assert delta_map["overall_rps"].improved is True
        assert delta_map["latency.p95_ms"].pct_delta == pytest.approx(-30.0)
        assert delta_map["latency.p95_ms"].improved is True
        assert delta_map["streaming_ttft.p95_ms"].improved is True
        assert delta_map["avg_tokens_per_second"].improved is True
        assert "chat_rag_query" in report.scenario_deltas
        assert "order_lookup" in report.scenario_deltas
        assert any("improved" in note for note in report.summary_notes)

    def test_fast_fail_error_spike_forces_regressed_verdict(self) -> None:
        base = _make_summary(
            run_id="base-2",
            overall_rps=20.0,
            total_errors=0,
            p95_ms=200.0,
            p99_ms=300.0,
        )
        cand = _make_summary(
            run_id="cand-2",
            overall_rps=25.0,
            total_errors=8,  # 8% error rate jump while latency looks faster
            p95_ms=150.0,
            p99_ms=220.0,
        )
        report = compare_runs(base, cand)
        assert report.verdict == "regressed"
        delta_map = {d.metric: d for d in report.deltas}
        assert delta_map["error_rate"].pct_delta is None  # baseline was 0.0
        assert delta_map["error_rate"].improved is False
        assert any("fast-fail" in note for note in report.summary_notes)

    def test_neutral_verdict_within_noise(self) -> None:
        base = _make_summary(overall_rps=20.0, p95_ms=100.0, p99_ms=150.0)
        cand = _make_summary(overall_rps=20.4, p95_ms=101.0, p99_ms=152.0)
        report = compare_runs(base, cand)
        assert report.verdict == "neutral"


class TestMetricsAggregator:
    def test_full_aggregation_pipeline(self) -> None:
        plan = StressPlanConfig(
            name="orderagent-colloquial-stress",
            target=TargetConfig(kind="orderagent", base_url="http://127.0.0.1:8000"),
            load=LoadProfileConfig(model="closed_vu", shape="step", duration_seconds=4.0, vus=4),
            scenarios=[
                ScenarioWeightConfig(name="earbud_support", weight=0.6),
                ScenarioWeightConfig(name="order_check", weight=0.4),
            ],
            slo=SLOThresholdsConfig(
                max_error_rate=0.5,
                max_p95_ms=500.0,
                max_ttft_p95_ms=150.0,
                max_cross_user_leaks=0,
                max_5xx_rate=0.05,
            ),
        )
        t0 = 1_700_000_000.0
        agg = MetricsAggregator(run_id="run-agg-1", plan=plan, started_at=t0)

        # Stage 0: [t0, t0+2) — healthy fast responses
        agg.add(
            RequestRecord(
                run_id="run-agg-1",
                vu_id=1,
                iteration=1,
                scenario="earbud_support",
                step="chat",
                method="POST",
                endpoint="/api/chat",
                started_at=t0 + 0.2,
                ended_at=t0 + 0.25,
                latency_ms=50.0,
                status_code=200,
                success=True,
                bytes_sent=120,
                bytes_received=640,
                streaming=StreamingMetrics(ttft_ms=20.0, tpot_ms=8.0, tokens_per_second=60.0),
                tags={"query": "我这蓝牙耳机左耳突然没声音了咋办"},
            )
        )
        agg.add(
            RequestRecord(
                run_id="run-agg-1",
                vu_id=2,
                iteration=1,
                scenario="order_check",
                step="orders",
                method="GET",
                endpoint="/api/orders",
                started_at=t0 + 0.8,
                ended_at=t0 + 0.86,
                latency_ms=60.0,
                status_code=200,
                success=True,
                bytes_sent=40,
                bytes_received=300,
                tags={"query": "帮我瞅一眼上次买的耳机发货没"},
            )
        )

        # Stage 1: [t0+2, t0+4] — 503 error + cross-user leak tag
        agg.add(
            RequestRecord(
                run_id="run-agg-1",
                vu_id=3,
                iteration=1,
                scenario="earbud_support",
                step="chat",
                method="POST",
                endpoint="/api/chat",
                started_at=t0 + 2.3,
                ended_at=t0 + 2.6,
                latency_ms=300.0,
                status_code=503,
                success=False,
                error_category="http_503",
                bytes_sent=120,
                bytes_received=90,
                streaming=StreamingMetrics(ttft_ms=100.0, tpot_ms=15.0, tokens_per_second=30.0),
                tags={"query": "充不进电了能直接换新吗", "cross_user_leak": "true"},
            )
        )

        agg.record_active_vus(0, 2, 2.0)
        agg.record_active_vus(1, 2, 2.0)
        agg.record_active_vus(2, 4, 4.0)
        agg.record_stage_window(0, "step-1", 2.0, t0, t0 + 2.0)
        agg.record_stage_window(1, "step-2", 4.0, t0 + 2.0, t0 + 4.0)
        agg.add_health_sample({"ok": True, "queue_depth": 1})
        agg.add_note("合成测试样本")

        corr = CorrelatedBreakdown(
            matched_requests=2,
            total_chat_requests=2,
            match_rate=1.0,
            primary_bottleneck="retrieval_ms",
        )
        summary = agg.finalize(ended_at=t0 + 4.0, correlation=corr)

        assert summary.total_requests == 3
        assert summary.total_successes == 2
        assert summary.total_errors == 1
        assert summary.peak_vus == 4
        assert summary.total_bytes_sent == 280
        assert summary.total_bytes_received == 1030
        assert summary.status_counts == {"200": 2, "503": 1}
        assert summary.error_categories == {"http_503": 1}
        assert summary.metadata["cross_user_leaks"] == 1
        assert summary.streaming_ttft is not None
        assert summary.streaming_ttft.count == 2
        assert summary.streaming_tpot is not None
        assert summary.avg_tokens_per_second == pytest.approx(45.0)
        assert {g.name for g in summary.by_scenario} == {"earbud_support", "order_check"}
        assert {g.name for g in summary.by_endpoint} == {"GET /api/orders", "POST /api/chat"}
        assert len(summary.timeseries) == 4
        assert summary.timeseries[0].requests == 2
        assert summary.timeseries[2].errors == 1
        assert len(summary.step_profile) == 2
        assert summary.saturation_point is not None
        assert summary.saturation_point.stage_index == 1
        assert summary.saturation_point.saturated is True
        assert summary.slo_passed is False  # failed cross_user_leaks and max_5xx_rate
        assert summary.correlation is not None
        assert summary.correlation.primary_bottleneck == "retrieval_ms"
        assert len(summary.health_samples) == 1
        assert summary.notes == ["合成测试样本"]
