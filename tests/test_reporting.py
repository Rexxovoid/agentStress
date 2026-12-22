"""Unit tests for Markdown, HTML, JSON, and CSV reporting & artifact writers."""

from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from agentstress.models import (
    ComparisonReport,
    CorrelatedBreakdown,
    GroupStats,
    LatencyStats,
    MetricDelta,
    RequestRecord,
    RunSummary,
    SLOCheckResult,
    StageTimings,
    StepStagePoint,
    StreamingMetrics,
    TimeSeriesBucket,
)
from agentstress.reporting import (
    REQUEST_CSV_HEADERS,
    TIMESERIES_CSV_HEADERS,
    render_comparison_markdown,
    render_html_report,
    render_markdown_report,
    write_all_reports,
    write_comparison_markdown,
)


def _sample_latency(base: float = 120.0) -> LatencyStats:
    return LatencyStats(
        count=50,
        min_ms=round(base * 0.4, 2),
        max_ms=round(base * 4.2, 2),
        mean_ms=round(base * 1.15, 2),
        stddev_ms=round(base * 0.55, 2),
        p50_ms=round(base, 2),
        p75_ms=round(base * 1.35, 2),
        p90_ms=round(base * 1.8, 2),
        p95_ms=round(base * 2.2, 2),
        p99_ms=round(base * 3.4, 2),
        p999_ms=round(base * 4.0, 2),
    )


def _build_rich_summary(run_id: str = "run-20261222-rich") -> RunSummary:
    sat_stage = StepStagePoint(
        stage_index=2,
        stage_label="step-30vu",
        target_load=30.0,
        duration_seconds=10.0,
        requests=165,
        rps=16.5,
        error_rate=0.09,
        p50_ms=420.0,
        p95_ms=1850.0,
        p99_ms=2600.0,
        saturated=True,
    )
    return RunSummary(
        run_id=run_id,
        name="OrderAgent 售后混合压测",
        target_kind="orderagent",
        target_url="http://127.0.0.1:8000",
        load_model="closed_vu",
        load_shape="step",
        started_at_iso="2026-12-22T02:00:00+00:00",
        ended_at_iso="2026-12-22T02:00:30+00:00",
        duration_seconds=30.0,
        peak_vus=30,
        total_requests=420,
        total_successes=402,
        total_errors=18,
        overall_rps=14.0,
        error_rate=18 / 420,
        total_bytes_sent=128_400,
        total_bytes_received=1_945_600,
        latency=_sample_latency(320.0),
        streaming_ttft=_sample_latency(260.0),
        streaming_tpot=_sample_latency(24.0),
        avg_tokens_per_second=41.8,
        status_counts={"200": 402, "429": 12, "503": 6},
        error_categories={"none": 402, "http_429": 12, "http_503": 6},
        by_scenario=[
            GroupStats(
                name="quality_support_chat",
                requests=260,
                successes=248,
                errors=12,
                error_rate=12 / 260,
                rps=8.67,
                latency=_sample_latency(380.0),
                status_counts={"200": 248, "429": 12},
                error_categories={"none": 248, "http_429": 12},
                avg_ttft_ms=310.5,
                avg_tokens_per_second=40.2,
            ),
            GroupStats(
                name="return_after_sales",
                requests=160,
                successes=154,
                errors=6,
                error_rate=6 / 160,
                rps=5.33,
                latency=_sample_latency(240.0),
                status_counts={"200": 154, "503": 6},
                error_categories={"none": 154, "http_503": 6},
                avg_ttft_ms=225.0,
                avg_tokens_per_second=44.5,
            ),
        ],
        by_endpoint=[
            GroupStats(
                name="POST /api/chat",
                requests=320,
                successes=304,
                errors=16,
                error_rate=16 / 320,
                rps=10.67,
                latency=_sample_latency(390.0),
            ),
            GroupStats(
                name="GET /api/orders",
                requests=100,
                successes=98,
                errors=2,
                error_rate=0.02,
                rps=3.33,
                latency=_sample_latency(85.0),
            ),
        ],
        timeseries=[
            TimeSeriesBucket(
                second_offset=sec,
                timestamp_iso=f"2026-12-22T02:00:{sec:02d}+00:00",
                active_vus=10 if sec < 10 else (20 if sec < 20 else 30),
                target_load=10.0 if sec < 10 else (20.0 if sec < 20 else 30.0),
                requests=12 + (sec % 5),
                successes=11 + (sec % 5),
                errors=1 if sec >= 20 else 0,
                rps=12.0 + (sec % 5),
                error_rate=(1.0 / (12 + (sec % 5))) if sec >= 20 else 0.0,
                p50_ms=220.0 + sec * 6.0,
                p95_ms=420.0 + sec * 35.0,
                p99_ms=650.0 + sec * 55.0,
                avg_ttft_ms=210.0 + sec * 4.0,
            )
            for sec in range(12)
        ],
        step_profile=[
            StepStagePoint(
                stage_index=0,
                stage_label="step-10vu",
                target_load=10.0,
                duration_seconds=10.0,
                requests=110,
                rps=11.0,
                error_rate=0.0,
                p50_ms=210.0,
                p95_ms=450.0,
                p99_ms=620.0,
                saturated=False,
            ),
            StepStagePoint(
                stage_index=1,
                stage_label="step-20vu",
                target_load=20.0,
                duration_seconds=10.0,
                requests=145,
                rps=14.5,
                error_rate=0.02,
                p50_ms=310.0,
                p95_ms=780.0,
                p99_ms=1120.0,
                saturated=False,
            ),
            sat_stage,
        ],
        saturation_point=sat_stage,
        slo_checks=[
            SLOCheckResult(
                name="max_error_rate",
                metric="error_rate",
                actual=0.0429,
                threshold=0.05,
                comparator="<=",
                passed=True,
                message="Error rate 4.29% within 5.00% budget",
            ),
            SLOCheckResult(
                name="max_p95_ms",
                metric="latency.p95_ms",
                actual=704.0,
                threshold=600.0,
                comparator="<=",
                passed=False,
                message="P95 latency 704.0ms exceeded 600.0ms threshold",
            ),
        ],
        slo_passed=False,
        correlation=CorrelatedBreakdown(
            matched_requests=300,
            total_chat_requests=320,
            match_rate=300 / 320,
            binding_ms=_sample_latency(55.0),
            retrieval_ms=_sample_latency(145.0),
            selection_ms=_sample_latency(620.0),
            rag_total_ms=_sample_latency(820.0),
            tool_ms=_sample_latency(190.0),
            server_turn_ms=_sample_latency(1050.0),
            client_overhead_ms=_sample_latency(95.0),
            answer_sources={"rag_kb": 210, "tool_fallback": 90},
            decision_scopes={"quality_support": 185, "after_sales_return": 115},
            server_error_codes={"SUPPORT_RATE_LIMITED": 8},
            skip_reasons={"low_confidence": 14},
            primary_bottleneck="llm_selection",
        ),
        health_samples=[
            {
                "timestamp": "02:00:05Z",
                "status": "ok",
                "active_sessions": 12,
                "memory_mb": 412.5,
            },
            {
                "timestamp": "02:00:25Z",
                "status": "degraded",
                "active_sessions": 31,
                "memory_mb": 528.0,
            },
        ],
        notes=["测试环境为单 Uvicorn Worker，LLM 上游限流阈值 20 QPS。"],
    )


def _build_minimal_summary(run_id: str = "run-minimal-001") -> RunSummary:
    return RunSummary(
        run_id=run_id,
        name="Minimal Smoke Benchmark",
        target_kind="llm_gateway",
        target_url="localhost:9000",
        load_model="open_rps",
        load_shape="constant",
        started_at_iso="2026-12-22T03:00:00+00:00",
        ended_at_iso="2026-12-22T03:00:05+00:00",
        duration_seconds=5.0,
        peak_vus=2,
        total_requests=10,
        total_successes=10,
        total_errors=0,
        overall_rps=2.0,
        error_rate=0.0,
        latency=LatencyStats(
            count=10,
            min_ms=45.0,
            max_ms=92.0,
            mean_ms=62.0,
            stddev_ms=11.0,
            p50_ms=60.0,
            p75_ms=70.0,
            p90_ms=80.0,
            p95_ms=85.0,
            p99_ms=90.0,
            p999_ms=92.0,
        ),
        slo_passed=True,
    )


def _build_records(run_id: str) -> list[RequestRecord]:
    return [
        RequestRecord(
            run_id=run_id,
            vu_id=1,
            iteration=1,
            scenario="quality_support_chat",
            step="chat_turn",
            method="POST",
            endpoint="/api/chat",
            started_at=1000.0,
            ended_at=1001.15,
            latency_ms=1150.0,
            status_code=200,
            success=True,
            request_id="req-earbud-100",
            conversation_id="conv-88",
            bytes_sent=512,
            bytes_received=2048,
            stage_timings=StageTimings(
                binding_ms=50.0,
                retrieval_ms=140.0,
                selection_ms=680.0,
                rag_total_ms=870.0,
                tool_ms=160.0,
                server_turn_ms=1050.0,
                client_overhead_ms=100.0,
                answer_source="rag_kb",
                decision_scope="quality_support",
            ),
            streaming=StreamingMetrics(
                ttft_ms=265.0,
                tpot_ms=22.5,
                itl_p50_ms=21.0,
                itl_p95_ms=34.0,
                prompt_tokens=320,
                completion_tokens=96,
                tokens_per_second=44.4,
            ),
            tags={"query": "我这蓝牙耳机左耳突然没声音了咋办"},
        ),
        RequestRecord(
            run_id=run_id,
            vu_id=2,
            iteration=1,
            scenario="return_after_sales",
            step="chat_turn",
            method="POST",
            endpoint="/api/chat",
            started_at=1001.5,
            ended_at=1002.1,
            latency_ms=600.0,
            status_code=429,
            success=False,
            expected_status=False,
            error_category="http_429",
            error_detail="Rate limit exceeded",
            request_id="req-return-101",
            bytes_sent=420,
            bytes_received=180,
            tags={"query": "刚买的耳机充电盒盖子松了能不能直接退货"},
        ),
    ]


def test_write_all_reports_creates_five_artifacts_and_roundtrips(tmp_path: Path) -> None:
    summary = _build_rich_summary()
    records = _build_records(summary.run_id)

    artifacts = write_all_reports(summary, records, tmp_path)

    expected_names = {"summary.json", "requests.csv", "timeseries.csv", "report.md", "report.html"}
    assert set(artifacts.keys()) == expected_names
    run_dir = tmp_path / summary.run_id
    for name, path in artifacts.items():
        assert path == run_dir / name
        assert path.is_file()
        assert path.stat().st_size > 0

    # JSON round-trip to RunSummary
    loaded = RunSummary.model_validate_json(artifacts["summary.json"].read_text(encoding="utf-8"))
    assert loaded == summary

    # requests.csv headers & row count + Chinese preservation
    with artifacts["requests.csv"].open("r", encoding="utf-8", newline="") as fp:
        rows = list(csv.reader(fp))
    assert tuple(rows[0]) == REQUEST_CSV_HEADERS
    assert len(rows) == len(records) + 1
    assert "我这蓝牙耳机左耳突然没声音了咋办" in rows[1][-1]
    assert rows[1][REQUEST_CSV_HEADERS.index("selection_ms")] == "680.0"
    assert rows[1][REQUEST_CSV_HEADERS.index("ttft_ms")] == "265.0"

    # timeseries.csv headers & row count
    with artifacts["timeseries.csv"].open("r", encoding="utf-8", newline="") as fp:
        ts_rows = list(csv.reader(fp))
    assert tuple(ts_rows[0]) == TIMESERIES_CSV_HEADERS
    assert len(ts_rows) == len(summary.timeseries) + 1


def test_write_all_reports_selective_flags(tmp_path: Path) -> None:
    summary = _build_minimal_summary()
    artifacts = write_all_reports(
        summary,
        [],
        tmp_path,
        write_json=False,
        write_csv=False,
        write_markdown=True,
        write_html=False,
    )
    assert list(artifacts.keys()) == ["report.md"]
    assert artifacts["report.md"].is_file()
    assert not (tmp_path / summary.run_id / "summary.json").exists()
    assert not (tmp_path / summary.run_id / "report.html").exists()


def test_render_markdown_report_full_and_minimal() -> None:
    rich_md = render_markdown_report(_build_rich_summary())
    assert "Executive KPI Summary" in rich_md
    assert "SLO Gate Verdict" in rich_md
    assert "P99.9" in rich_md
    assert "Streaming TTFT" in rich_md
    assert "41.80 tok/s" in rich_md
    assert "quality_support_chat" in rich_md
    assert "POST /api/chat" in rich_md
    assert "http_429" in rich_md
    assert "Step-Load Saturation Curve" in rich_md
    assert "Saturation Point" in rich_md
    assert "White-Box OrderAgent Stage Decomposition" in rich_md
    assert "`llm_selection`" in rich_md
    assert "Actionable Optimization Insights" in rich_md
    assert "Tail Latency Amplification" in rich_md
    assert "Target Health Samples" in rich_md

    minimal_md = render_markdown_report(_build_minimal_summary())
    assert "Minimal Smoke Benchmark" in minimal_md
    assert "PASS (通过)" in minimal_md
    assert "Step-Load Saturation Curve" not in minimal_md
    assert "White-Box OrderAgent Stage Decomposition" not in minimal_md
    assert "Healthy Headroom" in minimal_md


def test_render_comparison_markdown(tmp_path: Path) -> None:
    comparison = ComparisonReport(
        baseline_run_id="run-base-01",
        candidate_run_id="run-cand-02",
        baseline_name="OrderAgent v1.0",
        candidate_name="OrderAgent v1.1 (Prompt Cache)",
        deltas=[
            MetricDelta(
                metric="latency.p95_ms",
                baseline=800.0,
                candidate=620.0,
                abs_delta=-180.0,
                pct_delta=-22.5,
                improved=True,
            ),
            MetricDelta(
                metric="overall_rps",
                baseline=12.5,
                candidate=14.35,
                abs_delta=1.85,
                pct_delta=14.8,
                improved=True,
            ),
            MetricDelta(
                metric="error_rate",
                baseline=0.01,
                candidate=0.02,
                abs_delta=0.01,
                pct_delta=100.0,
                improved=False,
            ),
            MetricDelta(
                metric="streaming_ttft.p95_ms",
                baseline=None,
                candidate=None,
                abs_delta=None,
                pct_delta=None,
                improved=None,
            ),
        ],
        scenario_deltas={
            "quality_support_chat": [
                MetricDelta(
                    metric="latency.p95_ms",
                    baseline=950.0,
                    candidate=700.0,
                    abs_delta=-250.0,
                    pct_delta=-26.32,
                    improved=True,
                )
            ]
        },
        verdict="improved",
        summary_notes=["Prompt caching reduced P95 chat latency by 22.5%."],
    )

    md = render_comparison_markdown(comparison)
    assert "IMPROVED (性能提升)" in md
    assert "-22.50%" in md
    assert "+14.80%" in md
    assert "+100.00%" in md
    assert "Improved (优化)" in md
    assert "Regressed (退化)" in md
    assert "Neutral (持平)" in md
    assert "quality_support_chat" in md
    assert "Prompt caching reduced P95 chat latency by 22.5%." in md

    out = write_comparison_markdown(comparison, tmp_path / "compare.md")
    assert out.read_text(encoding="utf-8") == md


def test_render_html_report_self_contained_svg_and_variants() -> None:
    rich = _build_rich_summary()
    rich_html = render_html_report(rich)

    assert rich_html.startswith("<!DOCTYPE html>")
    # Self-containment: no external script/link tags and no CDN URLs anywhere
    assert "<script" not in rich_html.lower()
    assert "<link" not in rich_html.lower()
    assert "@import" not in rich_html.lower()
    # Strip the single escaped target_url value and confirm zero http:// or https:// remain
    without_target = rich_html.replace(rich.target_url, "")
    assert "http://" not in without_target.lower()
    assert "https://" not in without_target.lower()

    # All 4 inline SVG charts present (timeseries, percentiles, step-load, correlation)
    svg_blocks = re.findall(r"<svg\b.*?</svg>", rich_html, flags=re.DOTALL)
    assert len(svg_blocks) == 4
    for block in svg_blocks:
        root = ET.fromstring(block)
        assert root.tag == "svg"
        assert "NaN" not in block
    assert "Saturation Knee" in rich_html
    assert "llm_selection" in rich_html
    assert "Streaming TTFT P95" in rich_html
    assert "Target Health Samples" in rich_html

    # Minimal run (without streaming, step_profile, correlation, timeseries, health_samples)
    minimal = _build_minimal_summary()
    min_html = render_html_report(minimal)
    assert "<!DOCTYPE html>" in min_html
    assert "http://" not in min_html.lower()
    assert "https://" not in min_html.lower()
    min_svgs = re.findall(r"<svg\b.*?</svg>", min_html, flags=re.DOTALL)
    assert len(min_svgs) == 1
    ET.fromstring(min_svgs[0])
    assert "No time-series buckets recorded" in min_html

    # Single-bucket timeseries & single-stage step profile (no division by zero in SVG math)
    single_pt = _build_minimal_summary("run-single-pt")
    single_pt.timeseries = [
        TimeSeriesBucket(
            second_offset=0,
            timestamp_iso="2026-12-22T03:00:00+00:00",
            active_vus=1,
            target_load=1.0,
            requests=2,
            successes=2,
            errors=0,
            rps=2.0,
            error_rate=0.0,
            p50_ms=50.0,
            p95_ms=70.0,
            p99_ms=75.0,
        )
    ]
    single_pt.step_profile = [
        StepStagePoint(
            stage_index=0,
            stage_label="only-stage",
            target_load=5.0,
            duration_seconds=10.0,
            requests=20,
            rps=2.0,
            error_rate=0.0,
            p50_ms=50.0,
            p95_ms=70.0,
            p99_ms=75.0,
            saturated=False,
        )
    ]
    single_html = render_html_report(single_pt)
    single_svgs = re.findall(r"<svg\b.*?</svg>", single_html, flags=re.DOTALL)
    assert len(single_svgs) == 3
    for block in single_svgs:
        ET.fromstring(block)
        assert "NaN" not in block

    # High-volume soak timeseries (>90 buckets uses SVG area <path>)
    soak = _build_minimal_summary("run-soak-120s")
    soak.timeseries = [
        TimeSeriesBucket(
            second_offset=s,
            timestamp_iso=f"2026-12-22T03:00:{s % 60:02d}+00:00",
            active_vus=10,
            target_load=10.0,
            requests=15,
            successes=15,
            errors=0,
            rps=15.0,
            error_rate=0.0,
            p50_ms=80.0,
            p95_ms=140.0,
            p99_ms=210.0,
        )
        for s in range(120)
    ]
    soak_html = render_html_report(soak)
    assert "<path d=" in soak_html
    for block in re.findall(r"<svg\b.*?</svg>", soak_html, flags=re.DOTALL):
        ET.fromstring(block)


def test_render_html_report_xss_escaping() -> None:
    xss_script = '<script>alert("xss")</script>'
    xss_img = '"><img src=x onerror=alert(1)>'
    xss_svg = "<svg onload=alert(2)>"

    summary = _build_rich_summary(run_id='run-"xss"')
    summary.name = f"Bench {xss_script}"
    summary.target_url = f"http://example.local/{xss_img}"
    summary.by_scenario[0].name = f"scenario-{xss_script}"
    summary.by_endpoint[0].name = f"/api/chat?q={xss_img}"
    summary.slo_checks[0].message = f"Bad check {xss_svg}"
    summary.error_categories = {f"err_{xss_script}": 3}
    summary.step_profile[0].stage_label = f"stage-{xss_img}"
    assert summary.correlation is not None
    summary.correlation.answer_sources = {xss_script: 5}
    summary.correlation.server_error_codes = {xss_img: 2}
    summary.health_samples = [{f"k_{xss_img}": f"v_{xss_script}"}]
    summary.notes = [f"note {xss_script} {xss_svg}"]

    html_out = render_html_report(summary)

    # Zero unescaped dangerous tags/handlers
    assert "<script>" not in html_out.lower()
    assert "<img " not in html_out.lower()
    assert "<svg onload=" not in html_out.lower()
    # Escaped forms are present
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out
    assert "&quot;&gt;&lt;img src=x onerror=alert(1)&gt;" in html_out
    assert "&lt;svg onload=alert(2)&gt;" in html_out
    # Even under malicious labels, every inline SVG remains well-formed XML
    for block in re.findall(r"<svg\b.*?</svg>", html_out, flags=re.DOTALL):
        ET.fromstring(block)
