"""Bilingual (Chinese + English) Markdown reporting for stress runs and A/B comparisons."""

from __future__ import annotations

from typing import Any

from agentstress.models import (
    ComparisonReport,
    CorrelatedBreakdown,
    GroupStats,
    LatencyStats,
    MetricDelta,
    RunSummary,
)

BOTTLENECK_LABELS: dict[str, tuple[str, str]] = {
    "llm_selection": (
        "LLM Selection / 大模型决策与生成",
        "Prompt construction, LLM inference, and candidate selection dominate request latency.",
    ),
    "rag_retrieval": (
        "RAG Retrieval / 向量与知识检索",
        (
            "Knowledge retrieval (embedding / index search / reranking) accounts for "
            "the largest latency share."
        ),
    ),
    "rag_binding": (
        "RAG Binding / 上下文与订单绑定",
        "Entity/order/session binding lookups dominate server-side turnaround time.",
    ),
    "tool_execution": (
        "Tool Execution / 下游业务工具调用",
        (
            "Downstream agent tools (e.g. quality support or return handlers) "
            "are the primary bottleneck."
        ),
    ),
    "network_or_queue_overhead": (
        "Network & Queue Overhead / 网络与排队开销",
        (
            "End-to-end client latency substantially exceeds server turn time, indicating "
            "worker queueing, proxy contention, or connection-pool saturation."
        ),
    ),
    "insufficient_data": (
        "Insufficient Data / 样本不足",
        "No correlated stage timing samples were available to attribute a server-side bottleneck.",
    ),
    "unknown": (
        "Unknown / 未知",
        "Unable to classify the primary latency bottleneck.",
    ),
}


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{size:.2f} TB"


def _md_escape(value: Any) -> str:
    """Escape pipe characters and newlines so dynamic text stays safe inside Markdown tables."""
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("|", "\\|")


def _fmt_ms(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f}"


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100.0:.2f}%"


def _fmt_num(value: float | None, decimals: int = 2) -> str:
    return "N/A" if value is None else f"{value:.{decimals}f}"


def _fmt_signed(value: float | None, *, suffix: str = "", decimals: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{value:+.{decimals}f}{suffix}"


def _stage_mean_share(stage_mean: float, baseline_mean: float) -> str:
    if baseline_mean <= 0.0 or stage_mean <= 0.0:
        return "0.0%"
    return f"{min(100.0, (stage_mean / baseline_mean) * 100.0):.1f}%"


def generate_optimization_insights(summary: RunSummary) -> list[str]:
    """Derive concrete, telemetry-grounded optimization recommendations from a RunSummary."""
    insights: list[str] = []

    if not summary.slo_passed:
        failed = [c.name for c in summary.slo_checks if not c.passed]
        failed_list = ", ".join(failed) if failed else "unspecified SLO gate"
        insights.append(
            f"[SLO 告警 / SLO Breach] 门禁未通过 ({failed_list})，"
            "建议先排查下方高优瓶颈并在修复后执行 A/B 回归对比。"
        )

    if summary.error_rate > 0.05:
        insights.append(
            f"[高错误率 / High Error Rate] 整体错误率达 {_fmt_pct(summary.error_rate)} "
            f"({summary.total_errors}/{summary.total_requests})，需结合状态码与错误分类定位失败链路。"
        )

    err_cats = summary.error_categories
    if err_cats.get("http_429", 0) > 0:
        insights.append(
            f"[限流触发 / Rate Limiting] 捕获 {err_cats['http_429']} 次 HTTP 429，"
            "建议评估网关/上游 LLM 配额、启用指数退避重试或按业务优先级配置令牌桶限流。"
        )
    if (
        err_cats.get("http_502", 0)
        + err_cats.get("http_503", 0)
        + err_cats.get("http_5xx", 0)
        > 0
    ):
        total_5xx = (
            err_cats.get("http_502", 0)
            + err_cats.get("http_503", 0)
            + err_cats.get("http_5xx", 0)
        )
        insights.append(
            f"[服务端 5xx / Upstream 5xx] 出现 {total_5xx} 次服务端异常，"
            "建议检查 ASGI Worker 崩溃日志、数据库连接池上限以及上游依赖熔断策略。"
        )
    if err_cats.get("timeout", 0) > 0 or err_cats.get("connect_error", 0) > 0:
        timeouts = err_cats.get("timeout", 0)
        conn_errs = err_cats.get("connect_error", 0)
        insights.append(
            f"[超时与连接异常 / Timeouts & Connect Errors] timeout={timeouts}, "
            f"connect_error={conn_errs}，建议核对服务端 keep-alive/backlog 配置、"
            "客户端连接池规模及慢接口超时预算。"
        )

    if summary.latency.p50_ms > 0.0 and summary.latency.p99_ms / summary.latency.p50_ms >= 3.0:
        ratio = summary.latency.p99_ms / summary.latency.p50_ms
        insights.append(
            f"[长尾延迟放大 / Tail Latency Amplification] P99/P50 放大倍数达 {ratio:.2f}x "
            f"(P50={summary.latency.p50_ms:.1f}ms, P99={summary.latency.p99_ms:.1f}ms)，"
            "常见原因为请求排队、冷启动检索、LLM 偶发抖动或同步阻塞 I/O。"
        )

    if summary.saturation_point is not None:
        sp = summary.saturation_point
        insights.append(
            f"[容量拐点 / Capacity Knee] 阶梯压测在阶段 `{sp.stage_label or sp.stage_index}` "
            f"(target={sp.target_load:g}) 达到饱和拐点 (RPS={sp.rps:.2f}, "
            f"P95={sp.p95_ms:.1f}ms, 错误率={_fmt_pct(sp.error_rate)})，"
            "建议生产限流阈值设在该拐点以下 20%-30%，或水平扩容实例。"
        )

    if summary.streaming_ttft is not None and summary.streaming_ttft.p95_ms > 1500.0:
        insights.append(
            f"[流式首字延迟偏高 / High Streaming TTFT] TTFT P95 达 "
            f"{summary.streaming_ttft.p95_ms:.1f}ms，建议精简 System Prompt / "
            "历史上下文长度，并开启前缀缓存 (Prompt Caching / KV Cache)。"
        )

    corr = summary.correlation
    if corr is not None and corr.matched_requests > 0:
        bn = corr.primary_bottleneck
        if bn == "llm_selection":
            insights.append(
                f"[白盒瓶颈: LLM Selection] 决策/生成阶段均值 {corr.selection_ms.mean_ms:.1f}ms "
                f"(P95={corr.selection_ms.p95_ms:.1f}ms)，建议压缩提示词上下文、"
                "引入语义缓存或对简单意图路由至轻量模型。"
            )
        elif bn == "rag_retrieval":
            insights.append(
                f"[白盒瓶颈: RAG Retrieval] 检索阶段均值 {corr.retrieval_ms.mean_ms:.1f}ms "
                f"(P95={corr.retrieval_ms.p95_ms:.1f}ms)，建议优化向量索引参数、"
                "缩小 Top-K 召回规模并缓存高频查询 Embedding。"
            )
        elif bn == "rag_binding":
            insights.append(
                f"[白盒瓶颈: RAG Binding] 上下文绑定均值 {corr.binding_ms.mean_ms:.1f}ms "
                f"(P95={corr.binding_ms.p95_ms:.1f}ms)，建议缓存用户/订单绑定元数据，"
                "减少每次对话的同步查询往返。"
            )
        elif bn == "tool_execution":
            insights.append(
                f"[白盒瓶颈: Tool Execution] 工具执行均值 {corr.tool_ms.mean_ms:.1f}ms "
                f"(P95={corr.tool_ms.p95_ms:.1f}ms)，建议重点优化下游工具"
                "（如质保排查/退换货接口）的异步并发、连接复用与超时保护。"
            )
        elif bn == "network_or_queue_overhead":
            insights.append(
                f"[白盒瓶颈: Network / Queue Overhead] 客户端额外开销均值 "
                f"{corr.client_overhead_ms.mean_ms:.1f}ms "
                f"(P95={corr.client_overhead_ms.p95_ms:.1f}ms)，显著高于服务端实际处理耗时，"
                "表明瓶颈位于 ASGI Worker 排队、事件循环阻塞或反向代理连接争用，"
                "建议增加 Worker 进程并排查同步阻塞调用。"
            )

    if not insights:
        insights.append(
            "[运行健康 / Healthy Headroom] 当前负载下所有 SLO 门禁均通过且未出现明显长尾抖动，"
            "建议进一步开展阶梯拐点压测 (step) 或长时浸泡压测 (soak) 验证极限容量与内存稳定性。"
        )

    return insights


def _render_latency_row(label: str, stats: LatencyStats) -> str:
    return (
        f"| {_md_escape(label)} | {stats.count} | {stats.min_ms:.2f} | {stats.mean_ms:.2f} "
        f"| {stats.stddev_ms:.2f} | {stats.p50_ms:.2f} | {stats.p75_ms:.2f} | {stats.p90_ms:.2f} "
        f"| {stats.p95_ms:.2f} | {stats.p99_ms:.2f} | {stats.p999_ms:.2f} | {stats.max_ms:.2f} |"
    )


def _render_group_table(groups: list[GroupStats], first_col: str) -> list[str]:
    has_streaming = any(
        g.avg_ttft_ms is not None or g.avg_tokens_per_second is not None for g in groups
    )
    if has_streaming:
        lines = [
            f"| {first_col} | Requests | Successes | Errors | Error Rate | RPS | Mean (ms) "
            "| P50 (ms) | P95 (ms) | P99 (ms) | Avg TTFT (ms) | Avg TPS |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for g in groups:
            lines.append(
                f"| {_md_escape(g.name)} | {g.requests} | {g.successes} | {g.errors} "
                f"| {_fmt_pct(g.error_rate)} | {g.rps:.2f} | {g.latency.mean_ms:.2f} "
                f"| {g.latency.p50_ms:.2f} | {g.latency.p95_ms:.2f} | {g.latency.p99_ms:.2f} "
                f"| {_fmt_ms(g.avg_ttft_ms)} | {_fmt_num(g.avg_tokens_per_second)} |"
            )
    else:
        lines = [
            f"| {first_col} | Requests | Successes | Errors | Error Rate | RPS | Mean (ms) "
            "| P50 (ms) | P95 (ms) | P99 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for g in groups:
            lines.append(
                f"| {_md_escape(g.name)} | {g.requests} | {g.successes} | {g.errors} "
                f"| {_fmt_pct(g.error_rate)} | {g.rps:.2f} | {g.latency.mean_ms:.2f} "
                f"| {g.latency.p50_ms:.2f} | {g.latency.p95_ms:.2f} | {g.latency.p99_ms:.2f} |"
            )
    return lines


def _render_correlation_section(corr: CorrelatedBreakdown) -> list[str]:
    lines: list[str] = [
        "## 7. 白盒服务端耗时拆解 / White-Box OrderAgent Stage Decomposition",
        "",
    ]
    bn_title, bn_desc = BOTTLENECK_LABELS.get(
        corr.primary_bottleneck,
        (corr.primary_bottleneck, "Dominant correlated stage identified from server telemetry."),
    )
    lines.extend(
        [
            (
                "- **关联覆盖率 / Match Coverage**: "
                f"`{corr.matched_requests} / {corr.total_chat_requests}` "
                f"({_fmt_pct(corr.match_rate)})"
            ),
            "",
            f"> **核心瓶颈 / Primary Bottleneck**: `{_md_escape(corr.primary_bottleneck)}` — "
            f"{_md_escape(bn_title)}",
            f"> {bn_desc}",
            "",
        ]
    )

    stage_rows: list[tuple[str, LatencyStats]] = [
        ("RAG Binding / 绑定 (`binding_ms`)", corr.binding_ms),
        ("RAG Retrieval / 检索 (`retrieval_ms`)", corr.retrieval_ms),
        ("LLM Selection / 决策生成 (`selection_ms`)", corr.selection_ms),
        ("RAG Total / RAG 总耗时 (`rag_total_ms`)", corr.rag_total_ms),
        ("Tool Execution / 工具调用 (`tool_ms`)", corr.tool_ms),
        ("Server Turn Total / 服务端总耗时 (`server_turn_ms`)", corr.server_turn_ms),
        ("Client/Queue Overhead / 网络与排队开销 (`client_overhead_ms`)", corr.client_overhead_ms),
    ]
    base_e2e = (
        corr.server_turn_ms.mean_ms + corr.client_overhead_ms.mean_ms
        if corr.server_turn_ms.count > 0
        else (
            corr.binding_ms.mean_ms
            + corr.retrieval_ms.mean_ms
            + corr.selection_ms.mean_ms
            + corr.tool_ms.mean_ms
            + corr.client_overhead_ms.mean_ms
        )
    )
    lines.extend(
        [
            "| Stage / 阶段 | Count | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) "
            "| Max (ms) | Mean Share |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, stats in stage_rows:
        lines.append(
            f"| {label} | {stats.count} | {stats.mean_ms:.2f} | {stats.p50_ms:.2f} "
            f"| {stats.p95_ms:.2f} | {stats.p99_ms:.2f} | {stats.max_ms:.2f} "
            f"| {_stage_mean_share(stats.mean_ms, base_e2e)} |"
        )
    lines.append("")

    for heading, mapping in (
        ("Answer Sources / 回答来源分布", corr.answer_sources),
        ("Decision Scopes / 决策范围分布", corr.decision_scopes),
        ("Server Error Codes / 服务端业务错误码", corr.server_error_codes),
        ("Skip Reasons / 跳过原因分布", corr.skip_reasons),
    ):
        if mapping:
            lines.append(f"### {heading}")
            lines.append("")
            lines.append("| Key | Count |")
            lines.append("| --- | ---: |")
            for k, v in mapping.items():
                lines.append(f"| `{_md_escape(k)}` | {v} |")
            lines.append("")

    return lines


def render_markdown_report(summary: RunSummary) -> str:
    """Render a complete Chinese + English bilingual Markdown engineering benchmark report."""
    verdict_badge = "PASS (通过)" if summary.slo_passed else "FAIL (未通过)"
    lines: list[str] = [
        f"# agentStress 压测分析报告 / Benchmark Report — {_md_escape(summary.name)}",
        "",
        f"- **Run ID**: `{_md_escape(summary.run_id)}`",
        (
            f"- **Target / 压测目标**: `{_md_escape(summary.target_kind)}` "
            f"(`{_md_escape(summary.target_url)}`)"
        ),
        (
            f"- **Load Profile / 负载模式**: `{_md_escape(summary.load_model)}` / "
            f"`{_md_escape(summary.load_shape)}`"
        ),
        (
            f"- **Time Window / 压测窗口**: `{_md_escape(summary.started_at_iso)}` -> "
            f"`{_md_escape(summary.ended_at_iso)}`"
        ),
        f"- **SLO Verdict / 门禁结论**: **{verdict_badge}**",
        "",
        "## 1. 核心指标总览 / Executive KPI Summary",
        "",
        "| Metric / 指标 | Value / 数值 |",
        "| --- | ---: |",
        f"| Total Requests / 总请求数 | {summary.total_requests} |",
        f"| Successes / 成功请求 | {summary.total_successes} |",
        f"| Errors / 失败请求 | {summary.total_errors} |",
        f"| Error Rate / 错误率 | {_fmt_pct(summary.error_rate)} |",
        f"| Overall Throughput / 平均吞吐 (RPS) | {summary.overall_rps:.2f} req/s |",
        f"| Duration / 压测时长 | {summary.duration_seconds:.2f} s |",
        f"| Peak Concurrency / 峰值虚拟用户 (VUs) | {summary.peak_vus} |",
        f"| Latency P50 / 中位延迟 | {summary.latency.p50_ms:.2f} ms |",
        f"| Latency P95 / P95 延迟 | {summary.latency.p95_ms:.2f} ms |",
        f"| Latency P99 / P99 延迟 | {summary.latency.p99_ms:.2f} ms |",
        (
            "| Network Traffic / 流量 (Sent / Recv) | "
            f"{format_bytes(summary.total_bytes_sent)} / "
            f"{format_bytes(summary.total_bytes_received)} |"
        ),
    ]

    if summary.streaming_ttft is not None:
        lines.append(
            "| Streaming TTFT (P50 / P95) / 首字延迟 | "
            f"{summary.streaming_ttft.p50_ms:.2f} ms / "
            f"{summary.streaming_ttft.p95_ms:.2f} ms |"
        )
    if summary.streaming_tpot is not None:
        lines.append(
            "| Streaming TPOT (P50 / P95) / 单 Token 耗时 | "
            f"{summary.streaming_tpot.p50_ms:.2f} ms / "
            f"{summary.streaming_tpot.p95_ms:.2f} ms |"
        )
    if summary.avg_tokens_per_second is not None:
        lines.append(
            f"| Avg Token Throughput / 平均输出速率 | {summary.avg_tokens_per_second:.2f} tok/s |"
        )
    lines.append(f"| SLO Gate Verdict / 门禁状态 | **{verdict_badge}** |")
    lines.append("")

    # Section 2: SLO Gate Verdict
    lines.extend(["## 2. SLO 门禁评估 / SLO Gate Verdict", ""])
    if summary.slo_checks:
        lines.extend(
            [
                "| Check / 检查项 | Metric / 指标 | Actual / 实测值 | Threshold / 阈值 "
                "| Status / 状态 | Detail / 说明 |",
                "| --- | --- | ---: | ---: | :---: | --- |",
            ]
        )
        for check in summary.slo_checks:
            status_str = "PASS" if check.passed else "FAIL"
            actual_str = _fmt_num(check.actual, 4) if check.actual is not None else "N/A"
            lines.append(
                f"| {_md_escape(check.name)} | `{_md_escape(check.metric)}` | {actual_str} "
                f"| `{check.comparator} {check.threshold:g}` | **{status_str}** "
                f"| {_md_escape(check.message)} |"
            )
    else:
        lines.append("_No SLO gate checks configured for this run / 本次压测未配置 SLO 门禁规则。_")
    lines.append("")

    # Section 3: Latency Percentiles & Streaming Telemetry
    lines.extend(
        [
            "## 3. 延迟分位分布 / Latency Percentiles (ms)",
            "",
            "| Metric / 指标 | Count | Min | Mean | StdDev | P50 | P75 | P90 "
            "| P95 | P99 | P99.9 | Max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            _render_latency_row("End-to-End Latency / 端到端延迟", summary.latency),
        ]
    )
    if summary.streaming_ttft is not None:
        lines.append(_render_latency_row("Streaming TTFT / 首字延迟", summary.streaming_ttft))
    if summary.streaming_tpot is not None:
        lines.append(_render_latency_row("Streaming TPOT / 单 Token 延迟", summary.streaming_tpot))
    lines.append("")

    if summary.avg_tokens_per_second is not None:
        lines.extend(
            [
                (
                    f"- **Streaming Avg Tokens/sec (TPS)**: "
                    f"`{summary.avg_tokens_per_second:.2f} tok/s`"
                ),
                "",
            ]
        )

    # Section 4: Scenario & Endpoint Breakdown
    lines.extend(["## 4. 场景与接口细分 / Scenario & Endpoint Breakdown", ""])
    if summary.by_scenario:
        lines.extend(["### 4.1 按场景统计 / By Scenario", ""])
        lines.extend(_render_group_table(summary.by_scenario, "Scenario / 场景"))
        lines.append("")
    if summary.by_endpoint:
        lines.extend(["### 4.2 按接口统计 / By Endpoint", ""])
        lines.extend(_render_group_table(summary.by_endpoint, "Endpoint / 接口"))
        lines.append("")
    if not summary.by_scenario and not summary.by_endpoint:
        lines.extend(["_No scenario or endpoint breakdowns recorded._", ""])

    # Section 5: HTTP Status & Error Taxonomy
    lines.extend(["## 5. HTTP 状态码与错误分类 / HTTP Status & Error Taxonomy", ""])
    total_denom = max(1, summary.total_requests)
    if summary.status_counts:
        lines.extend(
            [
                "### 5.1 HTTP 状态码分布 / HTTP Status Distribution",
                "",
                "| Status Code | Count | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for code, count in sorted(summary.status_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{_md_escape(code)}` | {count} | {_fmt_pct(count / total_denom)} |")
        lines.append("")
    if summary.error_categories:
        lines.extend(
            [
                "### 5.2 错误分类统计 / Error Categories",
                "",
                "| Error Category | Count | Share |",
                "| --- | ---: | ---: |",
            ]
        )
        for cat, count in sorted(summary.error_categories.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{_md_escape(cat)}` | {count} | {_fmt_pct(count / total_denom)} |")
        lines.append("")
    if not summary.status_counts and not summary.error_categories:
        lines.extend(["_No HTTP status or error category data recorded._", ""])

    # Section 6: Step-Load Saturation Curve (when present)
    if summary.step_profile:
        lines.extend(["## 6. 阶梯压测饱和曲线 / Step-Load Saturation Curve", ""])
        if summary.saturation_point is not None:
            sp = summary.saturation_point
            lines.extend(
                [
                    f"> **饱和拐点 / Saturation Point**: Stage `{sp.stage_index}` "
                    f"(`{_md_escape(sp.stage_label or str(sp.stage_index))}`), "
                    f"Target Load=`{sp.target_load:g}`, RPS=`{sp.rps:.2f}`, "
                    f"P95=`{sp.p95_ms:.2f} ms`, Error Rate=`{_fmt_pct(sp.error_rate)}`",
                    "",
                ]
            )
        lines.extend(
            [
                "| Stage | Label | Target Load | Duration (s) | Requests | RPS "
                "| Error Rate | P50 (ms) | P95 (ms) | P99 (ms) | Saturated |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for pt in summary.step_profile:
            sat = "**YES**" if pt.saturated else "NO"
            lines.append(
                f"| {pt.stage_index} | {_md_escape(pt.stage_label or f'stage-{pt.stage_index}')} "
                f"| {pt.target_load:g} | {pt.duration_seconds:.1f} | {pt.requests} "
                f"| {pt.rps:.2f} | {_fmt_pct(pt.error_rate)} | {pt.p50_ms:.2f} "
                f"| {pt.p95_ms:.2f} | {pt.p99_ms:.2f} | {sat} |"
            )
        lines.append("")

    # Section 7: White-Box OrderAgent Correlation (when present)
    if summary.correlation is not None:
        lines.extend(_render_correlation_section(summary.correlation))

    # Section 8: Health Samples (when present)
    if summary.health_samples:
        lines.extend(["## 8. 目标服务健康采样 / Target Health Samples", ""])
        cols: list[str] = []
        for sample in summary.health_samples:
            for key in sample:
                if key not in cols:
                    cols.append(str(key))
        if cols:
            lines.append("| " + " | ".join(_md_escape(c) for c in cols) + " |")
            lines.append("| " + " | ".join("---" for _ in cols) + " |")
            for sample in summary.health_samples:
                row = [_md_escape(sample.get(c, "")) for c in cols]
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    # Actionable Optimization Insights
    lines.extend(["## 工程优化建议 / Actionable Optimization Insights", ""])
    for insight in generate_optimization_insights(summary):
        lines.append(f"- {insight}")
    lines.append("")

    if summary.notes:
        lines.extend(["## 附加备注 / Run Notes", ""])
        for note in summary.notes:
            lines.append(f"- {_md_escape(note)}")
        lines.append("")

    return "\n".join(lines)


def _render_delta_indicator(delta: MetricDelta) -> str:
    if delta.improved is True:
        return "Improved (优化)"
    if delta.improved is False:
        return "Regressed (退化)"
    return "Neutral (持平)"


def _render_delta_table(deltas: list[MetricDelta]) -> list[str]:
    lines = [
        "| Metric / 指标 | Baseline / 基线 | Candidate / 候选 "
        "| Abs Delta | Pct Delta | Trend / 趋势 |",
        "| --- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for d in deltas:
        lines.append(
            f"| {_md_escape(d.metric)} | {_fmt_num(d.baseline, 4)} | {_fmt_num(d.candidate, 4)} "
            f"| {_fmt_signed(d.abs_delta, decimals=4)} "
            f"| {_fmt_signed(d.pct_delta, suffix='%', decimals=2)} "
            f"| {_render_delta_indicator(d)} |"
        )
    return lines


def render_comparison_markdown(comparison: ComparisonReport) -> str:
    """Render an A/B benchmark comparison report in clean bilingual Markdown."""
    verdict_map = {
        "improved": "IMPROVED (性能提升)",
        "regressed": "REGRESSED (性能回退)",
        "neutral": "NEUTRAL (基本持平)",
    }
    verdict_text = verdict_map.get(comparison.verdict, comparison.verdict.upper())

    lines: list[str] = [
        "# A/B 压测对比报告 / Benchmark Comparison Report",
        "",
        (
            f"- **Baseline / 基线**: `{_md_escape(comparison.baseline_name)}` "
            f"(`{_md_escape(comparison.baseline_run_id)}`)"
        ),
        (
            f"- **Candidate / 候选**: `{_md_escape(comparison.candidate_name)}` "
            f"(`{_md_escape(comparison.candidate_run_id)}`)"
        ),
        f"- **Overall Verdict / 综合结论**: **{verdict_text}**",
        "",
        "## 核心指标对比 / Overall Metric Deltas",
        "",
    ]

    if comparison.deltas:
        lines.extend(_render_delta_table(comparison.deltas))
    else:
        lines.append("_No top-level metric deltas available._")
    lines.append("")

    if comparison.scenario_deltas:
        lines.extend(["## 分场景对比 / Per-Scenario Deltas", ""])
        for scenario_name, deltas in comparison.scenario_deltas.items():
            lines.extend([f"### Scenario / 场景: {_md_escape(scenario_name)}", ""])
            if deltas:
                lines.extend(_render_delta_table(deltas))
            else:
                lines.append("_No deltas recorded for this scenario._")
            lines.append("")

    if comparison.summary_notes:
        lines.extend(["## 对比结论摘要 / Summary Notes", ""])
        for note in comparison.summary_notes:
            lines.append(f"- {_md_escape(note)}")
        lines.append("")

    return "\n".join(lines)
