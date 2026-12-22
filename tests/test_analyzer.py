"""Deterministic unit tests for the performance diagnostics engine and Perfetto trace exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentstress.analyzer import (
    CapacityEstimate,
    DiagnosticFinding,
    DiagnosticInsights,
    analyze_run,
    export_perfetto_trace,
)
from agentstress.models import (
    CorrelatedBreakdown,
    LatencyStats,
    RequestRecord,
    RunSummary,
    SLOCheckResult,
    StageTimings,
    StepStagePoint,
    StreamingMetrics,
)


def _make_summary(**overrides: Any) -> RunSummary:
    """Build a valid baseline RunSummary with concise test overrides."""
    base: dict[str, Any] = {
        "run_id": "run-2026-test-001",
        "name": "orderagent-aftersales-chat",
        "target_kind": "orderagent",
        "target_url": "http://127.0.0.1:8000",
        "load_model": "closed_vu",
        "load_shape": "constant",
        "started_at_iso": "2026-12-22T02:00:00+00:00",
        "ended_at_iso": "2026-12-22T02:01:00+00:00",
        "duration_seconds": 60.0,
        "peak_vus": 10,
        "total_requests": 600,
        "total_successes": 600,
        "total_errors": 0,
        "overall_rps": 10.0,
        "error_rate": 0.0,
        "latency": LatencyStats(
            count=600,
            min_ms=35.0,
            max_ms=190.0,
            mean_ms=90.0,
            stddev_ms=22.0,
            p50_ms=85.0,
            p75_ms=105.0,
            p90_ms=125.0,
            p95_ms=145.0,
            p99_ms=175.0,
            p999_ms=188.0,
        ),
        "slo_passed": True,
    }
    base.update(overrides)
    return RunSummary(**base)


def _make_record(**overrides: Any) -> RequestRecord:
    """Build a valid baseline RequestRecord for OrderAgent or LLM Gateway."""
    base: dict[str, Any] = {
        "run_id": "run-2026-test-001",
        "vu_id": 0,
        "iteration": 1,
        "scenario": "aftersales_chat",
        "step": "chat_turn",
        "method": "POST",
        "endpoint": "/api/v1/chat",
        "started_at": 1_700_000_000.0,
        "ended_at": 1_700_000_000.120,
        "latency_ms": 120.0,
        "status_code": 200,
        "success": True,
        "expected_status": True,
        "error_category": "none",
        "request_id": "req-001",
        "tags": {"query": "我这蓝牙耳机左耳突然没声音了咋办"},
    }
    base.update(overrides)
    return RequestRecord(**base)


class TestAnalyzeRun:
    """Tests covering Little's Law, tail amplification, error signatures, correlation, and steps."""

    def test_healthy_fast_run_grade_a_and_littles_law(self) -> None:
        summary = _make_summary(
            peak_vus=10,
            overall_rps=10.0,
            latency=LatencyStats(
                count=600,
                min_ms=30.0,
                max_ms=180.0,
                mean_ms=100.0,
                p50_ms=95.0,
                p95_ms=140.0,
                p99_ms=170.0,
            ),
        )
        records = [
            _make_record(
                vu_id=idx % 10,
                iteration=idx,
                started_at=1_700_000_000.0 + idx * 0.1,
                ended_at=1_700_000_000.0 + idx * 0.1 + 0.095,
                latency_ms=95.0,
                request_id=f"req-healthy-{idx}",
                tags={"query": "帮我查下昨天买的那单快递到哪了"},
            )
            for idx in range(20)
        ]

        insights = analyze_run(summary, records)

        assert isinstance(insights, DiagnosticInsights)
        assert isinstance(insights.capacity, CapacityEstimate)
        assert insights.run_id == summary.run_id
        assert insights.grade in ("A", "B")
        assert insights.health_score >= 90
        # Little's Law: L = 10.0 RPS * (100ms / 1000) = 1.0 active request vs 10 VUs => 0.10
        assert insights.capacity.littles_law_expected_concurrency == pytest.approx(1.0, abs=1e-4)
        assert insights.capacity.concurrency_efficiency == pytest.approx(0.1, abs=1e-4)
        assert insights.capacity.tail_amplification_ratio == pytest.approx(170.0 / 95.0, rel=1e-3)
        assert insights.capacity.saturation_detected is False
        assert insights.capacity.estimated_safe_rps is None
        codes = {f.code for f in insights.findings}
        assert "THINK_TIME_DOMINATED" in codes
        assert all(f.severity == "info" for f in insights.findings)

    def test_high_tail_amplification_and_llm_selection_bottleneck(self) -> None:
        correlation = CorrelatedBreakdown(
            matched_requests=180,
            total_chat_requests=200,
            match_rate=0.90,
            binding_ms=LatencyStats(count=180, mean_ms=100.0, p50_ms=90.0, p95_ms=220.0),
            retrieval_ms=LatencyStats(count=180, mean_ms=200.0, p50_ms=180.0, p95_ms=320.0),
            selection_ms=LatencyStats(count=180, mean_ms=1400.0, p50_ms=1300.0, p95_ms=2600.0),
            tool_ms=LatencyStats(count=180, mean_ms=200.0, p50_ms=190.0, p95_ms=300.0),
            client_overhead_ms=LatencyStats(count=180, mean_ms=100.0, p50_ms=95.0, p95_ms=150.0),
            server_turn_ms=LatencyStats(count=180, mean_ms=1900.0, p50_ms=1800.0, p95_ms=3200.0),
            primary_bottleneck="llm_selection",
        )
        summary = _make_summary(
            total_requests=200,
            total_successes=200,
            overall_rps=4.0,
            peak_vus=12,
            latency=LatencyStats(
                count=200,
                min_ms=210.0,
                max_ms=4200.0,
                mean_ms=1100.0,
                p50_ms=450.0,
                p95_ms=2500.0,
                p99_ms=3150.0,  # 3150 / 450 = 7.0x >= 6.0
            ),
            correlation=correlation,
        )

        insights = analyze_run(summary, [])

        assert insights.capacity.tail_amplification_ratio == pytest.approx(7.0, abs=1e-4)
        finding_by_code = {f.code: f for f in insights.findings}
        assert "TAIL_AMPLIFICATION_CRITICAL" in finding_by_code
        assert finding_by_code["TAIL_AMPLIFICATION_CRITICAL"].severity == "critical"

        assert "BOTTLENECK_LLM_SELECTION" in finding_by_code
        stage_finding = finding_by_code["BOTTLENECK_LLM_SELECTION"]
        assert stage_finding.severity == "warning"
        # 1400 / (100 + 200 + 1400 + 200 + 100) = 70.0%
        assert "70.0%" in stage_finding.title
        assert "llm_selection=1400.0ms (70.0%)" in stage_finding.evidence
        assert "rag_retrieval=200.0ms (10.0%)" in stage_finding.evidence
        assert "rag_binding=100.0ms (5.0%)" in stage_finding.evidence
        assert "tool_execution=200.0ms (10.0%)" in stage_finding.evidence
        assert "client_overhead=100.0ms (5.0%)" in stage_finding.evidence
        assert "llm_selection" in insights.capacity.bottleneck_summary
        assert insights.health_score < 85

    def test_moderate_tail_amplification_warning(self) -> None:
        summary = _make_summary(
            latency=LatencyStats(
                count=100,
                mean_ms=220.0,
                p50_ms=150.0,
                p95_ms=420.0,
                p99_ms=600.0,  # 4.0x (warning: >= 3.0 and < 6.0)
            )
        )
        insights = analyze_run(summary, [])
        finding_by_code = {f.code: f for f in insights.findings}
        assert "TAIL_AMPLIFICATION_HIGH" in finding_by_code
        assert finding_by_code["TAIL_AMPLIFICATION_HIGH"].severity == "warning"
        assert "TAIL_AMPLIFICATION_CRITICAL" not in finding_by_code

    def test_cross_user_leak_triggers_critical_security_finding_and_score_drop(self) -> None:
        leaked_rec = _make_record(
            vu_id=3,
            request_id="req-leak-99",
            success=False,
            expected_status=False,
            error_category="assertion_failed",
            error_detail="Cross-user order leak detected for order ORD-OTHER-USER",
            tags={
                "cross_user_leak": "true",
                "query": "我这单买的降噪耳机怎么还没发货啊",
            },
        )
        summary = _make_summary(
            total_requests=100,
            total_successes=99,
            total_errors=1,
            error_rate=0.01,
            slo_passed=False,
            slo_checks=[
                SLOCheckResult(
                    name="zero_cross_user_leaks",
                    metric="cross_user_leaks",
                    actual=1.0,
                    threshold=0.0,
                    comparator="<=",
                    passed=False,
                    message="Detected 1 cross-user leak",
                )
            ],
            metadata={"cross_user_leaks": 1},
        )

        insights = analyze_run(summary, [leaked_rec])

        finding_by_code = {f.code: f for f in insights.findings}
        assert "SECURITY_CROSS_USER_LEAK" in finding_by_code
        sec_finding = finding_by_code["SECURITY_CROSS_USER_LEAK"]
        assert isinstance(sec_finding, DiagnosticFinding)
        assert sec_finding.severity == "critical"
        assert "1 cross-user isolation leak(s)" in sec_finding.evidence
        assert "req-leak-99" in sec_finding.evidence
        assert insights.health_score <= 49
        assert insights.grade == "F"
        assert insights.findings[0].severity == "critical"
        assert "security isolation breach" in insights.capacity.bottleneck_summary.lower()

    def test_step_saturation_profile_computes_estimated_safe_rps(self) -> None:
        stages = [
            StepStagePoint(
                stage_index=0,
                stage_label="stage-5vu",
                target_load=5.0,
                duration_seconds=30.0,
                requests=240,
                rps=8.0,
                error_rate=0.0,
                p50_ms=110.0,
                p95_ms=180.0,
                p99_ms=240.0,
                saturated=False,
            ),
            StepStagePoint(
                stage_index=1,
                stage_label="stage-15vu",
                target_load=15.0,
                duration_seconds=30.0,
                requests=600,
                rps=20.0,
                error_rate=0.005,
                p50_ms=180.0,
                p95_ms=340.0,
                p99_ms=460.0,
                saturated=False,
            ),
            StepStagePoint(
                stage_index=2,
                stage_label="stage-30vu",
                target_load=30.0,
                duration_seconds=30.0,
                requests=630,
                rps=21.0,
                error_rate=0.12,
                p50_ms=850.0,
                p95_ms=2600.0,
                p99_ms=3900.0,
                saturated=True,
            ),
        ]
        summary = _make_summary(
            load_shape="step",
            peak_vus=30,
            total_requests=1470,
            total_successes=1391,
            total_errors=79,
            overall_rps=16.33,
            error_rate=79 / 1470,
            step_profile=stages,
            saturation_point=stages[2],
            latency=LatencyStats(
                count=1470,
                mean_ms=420.0,
                p50_ms=220.0,
                p95_ms=1900.0,
                p99_ms=3200.0,
            ),
        )

        insights = analyze_run(summary, [])

        assert insights.capacity.saturation_detected is True
        # 80% of last unsaturated stage RPS (20.0 * 0.8 = 16.0)
        assert insights.capacity.estimated_safe_rps == pytest.approx(16.0, abs=1e-3)
        finding_by_code = {f.code: f for f in insights.findings}
        assert "STEP_SATURATION_DETECTED" in finding_by_code
        assert "16.00 RPS" in finding_by_code["STEP_SATURATION_DETECTED"].evidence

    def test_llm_gateway_429_rate_limit_and_high_ttft(self) -> None:
        summary = _make_summary(
            name="deepseek-gateway-stream",
            target_kind="llm_gateway",
            target_url="https://gateway.example.com/v1/chat/completions",
            load_model="open_rps",
            peak_vus=25,
            total_requests=200,
            total_successes=170,
            total_errors=30,
            overall_rps=5.0,
            error_rate=0.15,
            status_counts={"200": 170, "429": 30},
            error_categories={"http_429": 30},
            latency=LatencyStats(
                count=200,
                mean_ms=3400.0,
                p50_ms=2800.0,
                p95_ms=6400.0,
                p99_ms=7100.0,
            ),
            streaming_ttft=LatencyStats(
                count=170,
                mean_ms=2900.0,
                p50_ms=2400.0,
                p95_ms=5400.0,
                p99_ms=6100.0,
            ),
            avg_tokens_per_second=8.5,
        )

        insights = analyze_run(summary, [])

        finding_by_code = {f.code: f for f in insights.findings}
        assert "HTTP_429_RATE_LIMITED" in finding_by_code
        assert finding_by_code["HTTP_429_RATE_LIMITED"].severity == "critical"
        assert "RPM/TPM" in finding_by_code["HTTP_429_RATE_LIMITED"].evidence

        assert "LLM_TTFT_CRITICAL" in finding_by_code
        assert finding_by_code["LLM_TTFT_CRITICAL"].severity == "critical"

        assert "LLM_THROUGHPUT_CRITICAL" in finding_by_code
        assert insights.health_score < 60
        assert insights.grade == "F"

    def test_unexpected_409_vs_expected_409_and_upstream_saturation(self) -> None:
        # Expected 409 from deliberate lock-collision test should NOT raise contention finding
        expected_409_rec = _make_record(
            status_code=409,
            success=True,
            expected_status=True,
            error_category="none",
            tags={"query": "这个充电宝充不进电我想退货"},
        )
        clean_summary = _make_summary(status_counts={"200": 95, "409": 5}, error_categories={})
        clean_insights = analyze_run(clean_summary, [expected_409_rec])
        assert "HTTP_409_LOCK_CONTENTION" not in {f.code for f in clean_insights.findings}

        # Unexpected 409 + upstream 503/timeout + queuing saturation
        bad_records = [
            _make_record(
                vu_id=1,
                status_code=409,
                success=False,
                expected_status=False,
                error_category="http_409",
                endpoint="/api/v1/chat",
            ),
            _make_record(
                vu_id=2,
                status_code=503,
                success=False,
                expected_status=False,
                error_category="http_503",
                endpoint="/api/v1/chat",
            ),
            _make_record(
                vu_id=3,
                status_code=None,
                success=False,
                expected_status=False,
                error_category="timeout",
                endpoint="/api/v1/chat",
            ),
        ]
        bad_summary = _make_summary(
            peak_vus=5,
            overall_rps=4.0,
            total_requests=100,
            total_successes=80,
            total_errors=20,
            error_rate=0.20,
            error_categories={"http_409": 8, "http_503": 7, "timeout": 5},
            latency=LatencyStats(
                count=100,
                mean_ms=1200.0,  # L = 4.0 * 1.2 = 4.8 vs peak_vus=5 -> eff = 0.96
                p50_ms=950.0,
                p95_ms=2600.0,
                p99_ms=3400.0,
            ),
        )
        bad_insights = analyze_run(bad_summary, bad_records)
        codes = {f.code for f in bad_insights.findings}
        assert "HTTP_409_LOCK_CONTENTION" in codes
        assert "UPSTREAM_SATURATION_OR_TIMEOUT" in codes
        assert "QUEUING_SATURATION" in codes
        assert bad_insights.capacity.saturation_detected is True
        assert bad_insights.capacity.concurrency_efficiency == pytest.approx(0.96, abs=1e-4)

    def test_step_profile_without_saturation_computes_safe_rps_floor(self) -> None:
        stages = [
            StepStagePoint(
                stage_index=0,
                stage_label="stage-5vu",
                target_load=5.0,
                duration_seconds=30.0,
                requests=300,
                rps=10.0,
                error_rate=0.0,
                p50_ms=80.0,
                p95_ms=130.0,
                p99_ms=170.0,
                saturated=False,
            ),
            StepStagePoint(
                stage_index=1,
                stage_label="stage-10vu",
                target_load=10.0,
                duration_seconds=30.0,
                requests=525,
                rps=17.5,
                error_rate=0.0,
                p50_ms=95.0,
                p95_ms=160.0,
                p99_ms=210.0,
                saturated=False,
            ),
        ]
        summary = _make_summary(
            load_shape="step",
            step_profile=stages,
            saturation_point=None,
            overall_rps=13.75,
        )
        insights = analyze_run(summary, [])
        assert insights.capacity.saturation_detected is False
        assert insights.capacity.estimated_safe_rps == pytest.approx(14.0, abs=1e-3)
        assert "STEP_NO_SATURATION_REACHED" in {f.code for f in insights.findings}

    def test_rag_binding_cold_start_and_low_correlation_match_rate(self) -> None:
        correlation = CorrelatedBreakdown(
            matched_requests=20,
            total_chat_requests=100,
            match_rate=0.20,
            binding_ms=LatencyStats(count=20, mean_ms=420.0, p50_ms=400.0, p95_ms=700.0),
            retrieval_ms=LatencyStats(count=20, mean_ms=80.0, p50_ms=75.0, p95_ms=120.0),
            selection_ms=LatencyStats(count=20, mean_ms=150.0, p50_ms=140.0, p95_ms=220.0),
            tool_ms=LatencyStats(count=20, mean_ms=30.0, p50_ms=25.0, p95_ms=50.0),
            client_overhead_ms=LatencyStats(count=20, mean_ms=20.0, p50_ms=18.0, p95_ms=30.0),
            primary_bottleneck="rag_binding",
        )
        summary = _make_summary(
            correlation=correlation,
            latency=LatencyStats(
                count=100,
                mean_ms=700.0,
                p50_ms=650.0,
                p95_ms=1100.0,
                p99_ms=1400.0,
            ),
        )
        insights = analyze_run(summary, [])
        by_code = {f.code: f for f in insights.findings}
        assert "BOTTLENECK_RAG_BINDING" in by_code
        assert by_code["BOTTLENECK_RAG_BINDING"].severity == "warning"
        assert "60.0%" in by_code["BOTTLENECK_RAG_BINDING"].title
        assert "LOW_CORRELATION_MATCH_RATE" in by_code

    def test_empty_run_handles_zero_requests_safely(self) -> None:
        summary = _make_summary(
            total_requests=0,
            total_successes=0,
            total_errors=0,
            overall_rps=0.0,
            peak_vus=0,
            latency=LatencyStats(),
        )
        insights = analyze_run(summary, [])
        assert insights.capacity.littles_law_expected_concurrency == 0.0
        assert insights.capacity.concurrency_efficiency == 0.0
        assert insights.capacity.tail_amplification_ratio == 0.0
        assert "EMPTY_RUN" in {f.code for f in insights.findings}


class TestExportPerfettoTrace:
    """Tests for Chrome Trace Event Format / Perfetto JSON trace export and secret redaction."""

    def test_export_perfetto_trace_structure_nested_stages_and_zero_secrets(
        self,
        tmp_path: Path,
    ) -> None:
        fake_jwt = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiJ1c2VyMTIzIn0."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
        fake_api_key = "sk-proj-SuperSecretKey9876543210"
        fake_password = "MyTopSecretPassword99!"

        summary = _make_summary(
            name="orderagent-trace-check",
            target_url=f"https://admin:{fake_password}@127.0.0.1:8000/api?api_key={fake_api_key}",
            metadata={"api_key": fake_api_key, "password": fake_password},
            latency=LatencyStats(count=3, mean_ms=450.0, p50_ms=300.0, p95_ms=900.0, p99_ms=950.0),
        )

        t0 = 1_700_000_100.0
        records = [
            _make_record(
                vu_id=0,
                iteration=1,
                scenario="aftersales_chat",
                step="chat_turn",
                endpoint=f"/api/v1/chat?order_id=ORD-1001&token={fake_jwt}&api_key={fake_api_key}",
                started_at=t0,
                ended_at=t0 + 0.500,
                latency_ms=500.0,
                status_code=200,
                success=True,
                request_id=f"req-001 Bearer {fake_api_key}",
                stage_timings=StageTimings(
                    binding_ms=40.0,
                    retrieval_ms=110.0,
                    selection_ms=260.0,
                    tool_ms=50.0,
                    client_overhead_ms=40.0,
                    server_turn_ms=460.0,
                    answer_source="rag_and_tool",
                    server_error_code=None,
                ),
                tags={
                    "query": "我这蓝牙耳机左耳突然没声音了咋办",
                    "cookie": f"session_id={fake_password}",
                },
            ),
            _make_record(
                vu_id=1,
                iteration=1,
                scenario="aftersales_chat",
                step="chat_turn",
                endpoint="/api/v1/chat",
                started_at=t0 + 0.250,
                ended_at=t0 + 1.450,
                latency_ms=1200.0,
                status_code=None,
                success=False,
                expected_status=False,
                error_category="timeout",
                error_detail=f"Authorization: Bearer {fake_api_key} password={fake_password}",
                request_id="req-002",
                streaming=StreamingMetrics(ttft_ms=320.0, tokens_per_second=18.5),
                tags={"query": "退款怎么还没到账啊都三天了"},
            ),
            _make_record(
                vu_id=0,
                iteration=2,
                scenario="llm_gateway_stream",
                step="completions_stream",
                endpoint="/v1/chat/completions",
                started_at=t0 + 0.600,
                ended_at=t0 + 1.000,
                latency_ms=400.0,
                status_code=200,
                success=True,
                request_id="req-003",
                streaming=StreamingMetrics(ttft_ms=120.0, tokens_per_second=42.0),
            ),
        ]

        out_file = tmp_path / "nested" / "perfetto_trace.json"
        returned_path = export_perfetto_trace(summary, records, out_file)

        assert returned_path == out_file
        assert out_file.exists()

        raw_text = out_file.read_text(encoding="utf-8")
        # Zero secrets anywhere in exported JSON
        assert fake_api_key not in raw_text
        assert fake_jwt not in raw_text
        assert fake_password not in raw_text

        data = json.loads(raw_text)
        assert data["displayTimeUnit"] == "ms"
        assert "traceEvents" in data
        assert "metadata" in data
        assert data["metadata"]["run_id"] == summary.run_id
        assert fake_password not in data["metadata"]["target_url"]
        assert fake_api_key not in data["metadata"]["target_url"]

        events: list[dict[str, Any]] = data["traceEvents"]

        # Verify thread metadata M events for VU-0 and VU-1
        thread_meta = [
            ev for ev in events if ev["ph"] == "M" and ev["name"] == "thread_name"
        ]
        assert {(ev["tid"], ev["args"]["name"]) for ev in thread_meta} == {
            (0, "VU-0"),
            (1, "VU-1"),
        }

        # Verify top-level X request events
        req_events = [
            ev
            for ev in events
            if ev["ph"] == "X" and not ev["cat"].endswith((".stage", ".streaming"))
        ]
        assert len(req_events) == 3

        ev0, ev1, ev2 = req_events
        assert ev0["ts"] == 0
        assert ev0["dur"] == 500_000
        assert ev0["pid"] == 1
        assert ev0["tid"] == 0
        assert ev0["cat"] == "aftersales_chat"
        assert ev0["name"] == "chat_turn [200]"
        assert ev0["cname"] == "good"
        assert ev0["args"]["latency_ms"] == 500.0
        assert "order_id=ORD-1001" in ev0["args"]["endpoint"]
        assert "[REDACTED]" in ev0["args"]["endpoint"]
        assert "stage_timings" in ev0["args"]

        # Failed timeout request
        assert ev1["ts"] == 250_000
        assert ev1["dur"] == 1_200_000
        assert ev1["tid"] == 1
        assert ev1["name"] == "chat_turn [timeout]"
        assert ev1["cname"] == "terrible"
        assert ev1["args"]["ttft_ms"] == 320.0

        # Streaming request
        assert ev2["ts"] == 600_000
        assert ev2["dur"] == 400_000
        assert ev2["name"] == "completions_stream [200]"
        assert ev2["cname"] == "rail_response"
        assert ev2["args"]["ttft_ms"] == 120.0

        # Verify nested server-stage child X events for ev0 on tid=0
        stage_children = [
            ev for ev in events if ev["ph"] == "X" and ev["cat"] == "aftersales_chat.stage"
        ]
        assert [ev["name"] for ev in stage_children] == [
            "stage:binding",
            "stage:retrieval",
            "stage:selection",
            "stage:tool",
        ]
        parent_start, parent_end = ev0["ts"], ev0["ts"] + ev0["dur"]
        prev_end = parent_start
        for child in stage_children:
            assert child["pid"] == 1
            assert child["tid"] == ev0["tid"]
            assert child["ts"] >= prev_end
            assert child["ts"] + child["dur"] <= parent_end
            prev_end = child["ts"] + child["dur"]

        # Verify streaming child spans (ttft_prefill + token_decode) for ev2
        stream_children = [
            ev
            for ev in events
            if ev["ph"] == "X" and ev["cat"] == "llm_gateway_stream.streaming"
        ]
        assert [ev["name"] for ev in stream_children] == ["ttft_prefill", "token_decode"]
        assert stream_children[0]["ts"] == ev2["ts"]
        assert stream_children[0]["dur"] == 120_000
        assert stream_children[1]["ts"] == ev2["ts"] + 120_000
        assert stream_children[1]["dur"] == 280_000

    def test_stage_children_scale_safely_when_server_stages_exceed_client_span(
        self,
        tmp_path: Path,
    ) -> None:
        summary = _make_summary()
        rec = _make_record(
            vu_id=2,
            latency_ms=100.0,
            stage_timings=StageTimings(
                binding_ms=60.0,
                retrieval_ms=80.0,
                selection_ms=100.0,
            ),
        )
        out_path = export_perfetto_trace(summary, [rec], tmp_path / "scaled.json")
        data = json.loads(out_path.read_text(encoding="utf-8"))
        stage_children = [
            ev for ev in data["traceEvents"] if ev["ph"] == "X" and ev["cat"].endswith(".stage")
        ]
        assert len(stage_children) == 3
        for child in stage_children:
            assert child["ts"] >= 0
            assert child["ts"] + child["dur"] <= 100_000

    def test_export_empty_records_writes_valid_json(self, tmp_path: Path) -> None:
        summary = _make_summary(total_requests=0, total_successes=0, overall_rps=0.0)
        out_path = export_perfetto_trace(summary, [], tmp_path / "empty.json")
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["displayTimeUnit"] == "ms"
        assert len(data["traceEvents"]) == 1
        assert data["traceEvents"][0]["ph"] == "M"
