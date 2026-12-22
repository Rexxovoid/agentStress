"""Unit tests for white-box OrderAgent log correlation and bottleneck attribution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentstress.correlator import (
    compute_latency_stats,
    correlate_orderagent_logs,
)
from agentstress.models import RequestRecord


def _make_record(
    *,
    request_id: str | None,
    latency_ms: float,
    endpoint: str = "/api/chat",
    scenario: str = "quality_support_chat",
    query: str = "我这蓝牙耳机左耳突然没声音了咋办",
) -> RequestRecord:
    return RequestRecord(
        run_id="run-corr-001",
        vu_id=1,
        iteration=1,
        scenario=scenario,
        step="send_chat",
        method="POST",
        endpoint=endpoint,
        started_at=1000.0,
        ended_at=1000.0 + latency_ms / 1000.0,
        latency_ms=latency_ms,
        status_code=200,
        success=True,
        request_id=request_id,
        conversation_id="conv-101",
        tags={"query": query},
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_correlate_disk_logs_agent_and_requests(tmp_path: Path) -> None:
    req1 = "req-earbud-001"
    req2 = "req-return-002"

    _write_json(
        tmp_path / "agent" / f"{req1}.json",
        {
            "rag_diagnostics": [
                {"stage": "binding_metrics", "seconds": 0.08},
                {"stage": "retrieval_metrics", "seconds": 0.22},
                {"stage": "selection_metrics", "seconds": 1.15},
                {
                    "stage": "experience_linkage",
                    "decision_scope": "quality_support",
                },
                {
                    "stage": "selected",
                    "answer_source": "rag_kb",
                },
                {
                    "stage": "rag_finished",
                    "seconds": 1.45,
                    "answer_source": "rag_kb",
                    "decision_scope": "quality_support",
                },
            ],
            "tool_execution_diagnostics": [
                {
                    "stage": "tool_execution",
                    "tool": "query_quality_support",
                    "seconds": 0.18,
                }
            ],
            "steps": [{"step": 1, "tool": "query_quality_support"}],
            "state": {"support_error_code": None, "return_error_code": None},
            "error": None,
        },
    )
    _write_json(
        tmp_path / "requests" / f"{req1}.json",
        {
            "seconds": 1.70,
            "http_status": 200,
            "endpoint": "/api/chat",
            "error_type": None,
        },
    )

    _write_json(
        tmp_path / "agent" / f"{req2}.json",
        {
            "rag_diagnostics": [
                {"stage": "binding_metrics", "seconds": 0.06},
                {"stage": "retrieval_metrics", "seconds": 0.18},
                {"stage": "selection_metrics", "seconds": 0.95},
                {
                    "stage": "rag_finished",
                    "seconds": 1.19,
                    "answer_source": "tool_fallback",
                    "decision_scope": "after_sales_return",
                    "skip_reason": "low_confidence",
                },
            ],
            "tool_execution_diagnostics": [
                {
                    "stage": "tool_execution",
                    "tool": "handle_return",
                    "seconds": 0.30,
                }
            ],
            "steps": [{"step": 1, "tool": "handle_return"}],
            "state": {"return_error_code": "RETURN_WINDOW_EXPIRED"},
            "error": None,
        },
    )
    _write_json(
        tmp_path / "requests" / f"{req2}.json",
        {
            "seconds": 1.55,
            "http_status": 200,
            "endpoint": "/api/chat",
            "error_type": None,
        },
    )

    records = [
        _make_record(
            request_id=req1,
            latency_ms=1820.0,
            query="我这蓝牙耳机左耳突然没声音了咋办",
        ),
        _make_record(
            request_id=req2,
            latency_ms=1650.0,
            scenario="return_chat",
            query="上周买的降噪耳机充电盒充不进电想退货",
        ),
        _make_record(
            request_id=None,
            latency_ms=120.0,
            endpoint="/api/products",
            scenario="catalog_browse",
        ),
    ]

    breakdown = correlate_orderagent_logs(records, log_dir=tmp_path)

    assert breakdown.total_chat_requests == 2
    assert breakdown.matched_requests == 2
    assert breakdown.match_rate == 1.0
    assert breakdown.primary_bottleneck == "llm_selection"

    # Verify StageTimings attached in-place
    st1 = records[0].stage_timings
    assert st1 is not None
    assert st1.binding_ms == 80.0
    assert st1.retrieval_ms == 220.0
    assert st1.selection_ms == 1150.0
    assert st1.rag_total_ms == 1450.0
    assert st1.tool_ms == 180.0
    assert st1.server_turn_ms == 1700.0
    assert st1.client_overhead_ms == 120.0
    assert st1.answer_source == "rag_kb"
    assert st1.decision_scope == "quality_support"
    assert st1.server_error_code is None

    st2 = records[1].stage_timings
    assert st2 is not None
    assert st2.tool_ms == 300.0
    assert st2.server_turn_ms == 1550.0
    assert st2.client_overhead_ms == 100.0
    assert st2.server_error_code == "RETURN_WINDOW_EXPIRED"
    assert st2.skip_reason == "low_confidence"

    # Non-chat record without request_id stays untouched
    assert records[2].stage_timings is None

    # Aggregated LatencyStats & tallies
    assert breakdown.selection_ms.count == 2
    assert breakdown.selection_ms.mean_ms == 1050.0
    assert breakdown.tool_ms.mean_ms == 240.0
    assert breakdown.client_overhead_ms.mean_ms == 110.0
    assert breakdown.answer_sources == {"rag_kb": 1, "tool_fallback": 1}
    assert breakdown.decision_scopes == {"after_sales_return": 1, "quality_support": 1}
    assert breakdown.server_error_codes == {"RETURN_WINDOW_EXPIRED": 1}
    assert breakdown.skip_reasons == {"low_confidence": 1}


def test_correlate_recent_decisions_precedence_and_disk_backfill(tmp_path: Path) -> None:
    req_id = "req-merge-001"
    # Disk log provides tool_ms and support_error_code, plus different selection_seconds
    _write_json(
        tmp_path / "agent" / f"{req_id}.json",
        {
            "rag_diagnostics": [
                {"stage": "selection_metrics", "seconds": 0.50},
            ],
            "tool_execution_diagnostics": [
                {"stage": "tool_execution", "tool": "query_quality_support", "seconds": 0.25},
            ],
            "state": {"support_error_code": "WARRANTY_CHECK_FAILED"},
        },
    )
    _write_json(
        tmp_path / "requests" / f"{req_id}.json",
        {"seconds": 1.30, "http_status": 200, "endpoint": "/api/chat"},
    )

    recent_decisions = [
        {
            "request_id": req_id,
            "answer_source": "evolution_memory",
            "decision_scope": "quality_support",
            "skip_reason": None,
            "error_code": None,
            "timings": {
                "binding_seconds": 0.05,
                "retrieval_seconds": 0.12,
                "selection_seconds": 0.88,
                "rag_total_seconds": 1.05,
                "tool_seconds": None,
                "turn_seconds": 1.20,
            },
        }
    ]

    rec = _make_record(
        request_id=req_id,
        latency_ms=1350.0,
        query="耳机戴着老断连是不是坏了呀",
    )
    breakdown = correlate_orderagent_logs(
        [rec], log_dir=tmp_path, recent_decisions=recent_decisions
    )

    assert breakdown.matched_requests == 1
    assert rec.stage_timings is not None
    # recent_decisions wins for fields it supplies
    assert rec.stage_timings.selection_ms == 880.0
    assert rec.stage_timings.server_turn_ms == 1200.0
    assert rec.stage_timings.client_overhead_ms == 150.0
    assert rec.stage_timings.answer_source == "evolution_memory"
    # Disk agent log backfills fields left None by recent_decisions
    assert rec.stage_timings.tool_ms == 250.0
    assert rec.stage_timings.server_error_code == "WARRANTY_CHECK_FAILED"
    assert breakdown.primary_bottleneck == "llm_selection"


def test_correlate_missing_malformed_and_path_traversal(tmp_path: Path) -> None:
    # Malformed JSON and non-dict JSON
    bad_agent = tmp_path / "agent" / "req-corrupt.json"
    bad_agent.parent.mkdir(parents=True, exist_ok=True)
    bad_agent.write_text("{not valid json", encoding="utf-8")

    list_req = tmp_path / "requests" / "req-list.json"
    list_req.parent.mkdir(parents=True, exist_ok=True)
    list_req.write_text("[1, 2, 3]", encoding="utf-8")

    # Secret file outside agent/ dir to verify traversal is blocked
    _write_json(tmp_path / "secret.json", {"seconds": 9.99})

    records = [
        _make_record(request_id="req-missing", latency_ms=400.0),
        _make_record(request_id="req-corrupt", latency_ms=410.0),
        _make_record(request_id="req-list", latency_ms=420.0),
        _make_record(request_id="../secret", latency_ms=430.0),
        _make_record(request_id=None, latency_ms=440.0),
    ]

    breakdown = correlate_orderagent_logs(records, log_dir=tmp_path)

    assert breakdown.total_chat_requests == 5
    assert breakdown.matched_requests == 0
    assert breakdown.match_rate == 0.0
    assert breakdown.primary_bottleneck == "insufficient_data"
    assert all(r.stage_timings is None for r in records)

    # Non-existent log_dir also works cleanly
    breakdown_none = correlate_orderagent_logs(records, log_dir=tmp_path / "does_not_exist")
    assert breakdown_none.matched_requests == 0
    assert breakdown_none.primary_bottleneck == "insufficient_data"


def test_correlate_bottleneck_rag_retrieval() -> None:
    decisions = [
        {
            "request_id": f"req-ret-{i}",
            "answer_source": "rag_kb",
            "decision_scope": "quality_support",
            "timings": {
                "binding_seconds": 0.04,
                "retrieval_seconds": 0.92 + i * 0.05,
                "selection_seconds": 0.20,
                "rag_total_seconds": 1.16 + i * 0.05,
                "tool_seconds": 0.05,
                "turn_seconds": 1.25 + i * 0.05,
            },
        }
        for i in range(4)
    ]
    records = [
        _make_record(
            request_id=f"req-ret-{i}",
            latency_ms=1320.0 + i * 50.0,
            query="蓝牙耳机连不上手机咋重置啊",
        )
        for i in range(4)
    ]

    breakdown = correlate_orderagent_logs(records, recent_decisions=decisions)
    assert breakdown.matched_requests == 4
    assert breakdown.primary_bottleneck == "rag_retrieval"


def test_correlate_bottleneck_network_or_queue_overhead() -> None:
    decisions = [
        {
            "request_id": f"req-queue-{i}",
            "answer_source": "direct_llm",
            "decision_scope": "order_inquiry",
            "timings": {
                "binding_seconds": 0.02,
                "retrieval_seconds": 0.04,
                "selection_seconds": 0.12,
                "rag_total_seconds": 0.18,
                "tool_seconds": 0.02,
                "turn_seconds": 0.22,
            },
        }
        for i in range(3)
    ]
    records = [
        _make_record(
            request_id=f"req-queue-{i}",
            latency_ms=2150.0,
            query="帮我看下昨天下的单啥时候发货",
        )
        for i in range(3)
    ]

    breakdown = correlate_orderagent_logs(records, recent_decisions=decisions)
    assert breakdown.matched_requests == 3
    assert breakdown.client_overhead_ms.mean_ms == 1930.0
    assert breakdown.primary_bottleneck == "network_or_queue_overhead"


def test_correlate_bottleneck_binding_and_tool_execution() -> None:
    binding_decisions = [
        {
            "request_id": "req-bind-1",
            "timings": {
                "binding_seconds": 0.85,
                "retrieval_seconds": 0.05,
                "selection_seconds": 0.10,
                "turn_seconds": 1.02,
            },
        }
    ]
    rec_bind = _make_record(request_id="req-bind-1", latency_ms=1060.0)
    bd_bind = correlate_orderagent_logs([rec_bind], recent_decisions=binding_decisions)
    assert bd_bind.primary_bottleneck == "rag_binding"

    tool_decisions = [
        {
            "request_id": "req-tool-1",
            "timings": {
                "binding_seconds": 0.03,
                "retrieval_seconds": 0.05,
                "selection_seconds": 0.15,
                "tool_seconds": 1.40,
                "turn_seconds": 1.65,
            },
        }
    ]
    rec_tool = _make_record(
        request_id="req-tool-1",
        latency_ms=1700.0,
        query="这耳机刚买三天就充不进电了帮我退了吧",
    )
    bd_tool = correlate_orderagent_logs([rec_tool], recent_decisions=tool_decisions)
    assert bd_tool.primary_bottleneck == "tool_execution"


def test_correlate_client_overhead_clamping_and_multi_tool_sum(tmp_path: Path) -> None:
    req_id = "req-clamp-001"
    _write_json(
        tmp_path / "agent" / f"{req_id}.json",
        {
            "rag_diagnostics": [
                {"stage": "binding_metrics", "seconds": 0.05},
                {"stage": "retrieval_metrics", "seconds": 0.15},
                {"stage": "selection_metrics", "seconds": 0.30},
            ],
            "tool_execution_diagnostics": [
                {"stage": "tool_execution", "tool": "query_quality_support", "seconds": 0.12},
                {"stage": "tool_execution", "tool": "handle_return", "seconds": 0.28},
            ],
        },
    )
    _write_json(
        tmp_path / "requests" / f"{req_id}.json",
        {
            "seconds": 0.95,
            "http_status": 500,
            "endpoint": "/api/chat",
            "error_type": "UpstreamTimeout",
        },
    )

    # Client observed 930ms while server reported 950ms -> clamp client_overhead_ms to 0.0
    rec = _make_record(request_id=req_id, latency_ms=930.0)
    breakdown = correlate_orderagent_logs([rec], log_dir=tmp_path)

    assert rec.stage_timings is not None
    assert rec.stage_timings.rag_total_ms == 500.0
    assert rec.stage_timings.tool_ms == 400.0
    assert rec.stage_timings.server_turn_ms == 950.0
    assert rec.stage_timings.client_overhead_ms == 0.0
    assert rec.stage_timings.server_error_code == "UpstreamTimeout"
    assert breakdown.server_error_codes == {"UpstreamTimeout": 1}


def test_compute_latency_stats_exact_values() -> None:
    empty = compute_latency_stats([])
    assert empty.count == 0
    assert empty.p95_ms == 0.0

    single = compute_latency_stats([42.5])
    assert single.count == 1
    assert single.min_ms == 42.5
    assert single.max_ms == 42.5
    assert single.mean_ms == 42.5
    assert single.stddev_ms == 0.0
    assert single.p999_ms == 42.5

    stats = compute_latency_stats([50.0, 10.0, 30.0, 40.0, 20.0])
    assert stats.count == 5
    assert stats.min_ms == 10.0
    assert stats.max_ms == 50.0
    assert stats.mean_ms == 30.0
    assert stats.p50_ms == 30.0
    assert stats.p75_ms == 40.0
    assert stats.p90_ms == pytest.approx(46.0)
    assert stats.p95_ms == pytest.approx(48.0)
    assert stats.p99_ms == pytest.approx(49.6)


def test_correlate_dict_rag_diagnostics_and_non_chat_request_id(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "agent" / "req-dict-1.json",
        {
            "rag_diagnostics": {
                "binding_metrics": {"seconds": 0.04},
                "retrieval_metrics": {"seconds": 0.16},
                "selected": {"seconds": 0.40, "answer_source": "kb_exact"},
            },
            "error": {"code": "PARTIAL_KB_FALLBACK"},
            "seconds": 0.65,
        },
    )
    _write_json(
        tmp_path / "requests" / "req-order-9.json",
        {"seconds": 0.09, "http_status": 200, "endpoint": "/api/orders"},
    )

    chat_rec = _make_record(
        request_id="req-dict-1",
        latency_ms=720.0,
        query="耳机充一晚上还是红灯怎么回事",
    )
    order_rec = _make_record(
        request_id="req-order-9",
        latency_ms=110.0,
        endpoint="/api/orders",
        scenario="order_lookup",
        query="查一下我的订单进度",
    )

    bd = correlate_orderagent_logs([chat_rec, order_rec], log_dir=tmp_path)

    assert bd.total_chat_requests == 1
    assert bd.matched_requests == 2
    assert 0.0 <= bd.match_rate <= 1.0
    assert chat_rec.stage_timings is not None
    assert chat_rec.stage_timings.selection_ms == 400.0
    assert chat_rec.stage_timings.rag_total_ms == 600.0
    assert chat_rec.stage_timings.server_turn_ms == 650.0
    assert chat_rec.stage_timings.client_overhead_ms == 70.0
    assert chat_rec.stage_timings.server_error_code == "PARTIAL_KB_FALLBACK"
    assert order_rec.stage_timings is not None
    assert order_rec.stage_timings.server_turn_ms == 90.0
    assert order_rec.stage_timings.client_overhead_ms == 20.0

