"""Self-contained single-file HTML dashboard report with pure inline SVG charts."""

from __future__ import annotations

import html
from typing import Any

from agentstress.models import (
    CorrelatedBreakdown,
    GroupStats,
    LatencyStats,
    RunSummary,
    StepStagePoint,
    TimeSeriesBucket,
)
from agentstress.reporting.markdown_report import (
    BOTTLENECK_LABELS,
    format_bytes,
    generate_optimization_insights,
)


def _esc(value: Any) -> str:
    """Safely escape any dynamic text for HTML and inline SVG text/attributes."""
    return html.escape(str(value), quote=True)


def _fmt_pct(ratio: float) -> str:
    return f"{ratio * 100.0:.2f}%"


def _fmt_ms(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2f} ms"


def _fmt_num(value: float | None, decimals: int = 2) -> str:
    return "N/A" if value is None else f"{value:.{decimals}f}"


def _nice_max(val: float, floor: float = 1.0) -> float:
    if val <= 0.0:
        return floor
    return val * 1.15


def _render_timeseries_svg(buckets: list[TimeSeriesBucket]) -> str:
    if not buckets:
        return '<div class="empty-state">No time-series buckets recorded for this run.</div>'

    width, height = 920, 330
    left, right, top, bottom = 68.0, 846.0, 44.0, 276.0
    plot_w = right - left
    plot_h = bottom - top

    max_rps = _nice_max(max(b.rps for b in buckets), floor=1.0)
    max_p95 = _nice_max(max(b.p95_ms for b in buckets), floor=10.0)
    peak_err = max(b.error_rate for b in buckets)
    max_err_scale = max(0.10, peak_err * 1.2)

    n = len(buckets)

    def x_pos(idx: int) -> float:
        if n == 1:
            return left + plot_w / 2.0
        return left + (idx / (n - 1)) * plot_w

    def y_rps(val: float) -> float:
        return bottom - (max(0.0, val) / max_rps) * plot_h

    def y_p95(val: float) -> float:
        return bottom - (max(0.0, val) / max_p95) * plot_h

    def y_err(rate: float) -> float:
        return bottom - (min(max_err_scale, max(0.0, rate)) / max_err_scale) * plot_h

    parts: list[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Time-series RPS, P95 latency, and error rate chart">',
        # Legend row
        '<g font-size="12" font-family="inherit">',
        '<rect x="68" y="12" width="12" height="12" rx="2" fill="#3b82f6" fill-opacity="0.72"/>',
        '<text x="86" y="22" fill="#334155">RPS (Left Axis)</text>',
        '<line x1="205" y1="18" x2="225" y2="18" stroke="#f59e0b" stroke-width="3"/>',
        '<text x="232" y="22" fill="#334155">P95 Latency ms (Right Axis)</text>',
        '<line x1="422" y1="18" x2="442" y2="18" stroke="#ef4444" stroke-width="2.5" '
        'stroke-dasharray="5,3"/>',
        f'<text x="449" y="22" fill="#334155">Error Rate (Peak {_esc(_fmt_pct(peak_err))})</text>',
        "</g>",
    ]

    # Gridlines & Left/Right Y-axis labels
    for step in range(5):
        frac = step / 4.0
        y = bottom - frac * plot_h
        rps_tick = max_rps * frac
        p95_tick = max_p95 * frac
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#2563eb">{rps_tick:.1f}</text>'
        )
        parts.append(
            f'<text x="{right + 8:.1f}" y="{y + 4:.1f}" text-anchor="start" '
            f'font-size="11" fill="#d97706">{p95_tick:.0f} ms</text>'
        )

    # Axes borders
    parts.append(
        f'<line x1="{left:.1f}" y1="{top:.1f}" x2="{left:.1f}" y2="{bottom:.1f}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{right:.1f}" y1="{top:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" '
        'stroke="#cbd5e1" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" '
        'stroke="#94a3b8" stroke-width="1.2"/>'
    )

    # RPS series: bars when <= 90 buckets, smooth area path when > 90
    if n <= 90:
        bar_w = max(3.0, min(28.0, (plot_w / max(n, 1)) * 0.62))
        for idx, b in enumerate(buckets):
            cx = x_pos(idx)
            y = y_rps(b.rps)
            bh = max(0.0, bottom - y)
            bx = max(left, min(right - bar_w, cx - bar_w / 2.0))
            parts.append(
                f'<rect x="{bx:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                'rx="2" fill="#3b82f6" fill-opacity="0.32" stroke="#2563eb" stroke-opacity="0.55" '
                'stroke-width="1">'
                f"<title>{_esc(b.second_offset)}s: RPS={b.rps:.2f}, P95={b.p95_ms:.1f}ms, "
                f"Err={_esc(_fmt_pct(b.error_rate))}</title></rect>"
            )
    else:
        coords = [(x_pos(i), y_rps(b.rps)) for i, b in enumerate(buckets)]
        area_cmds = [f"M {left:.1f} {bottom:.1f}"]
        area_cmds.extend(f"L {x:.1f} {y:.1f}" for x, y in coords)
        area_cmds.append(f"L {coords[-1][0]:.1f} {bottom:.1f} Z")
        line_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        parts.append(f'<path d="{" ".join(area_cmds)}" fill="#3b82f6" fill-opacity="0.22"/>')
        parts.append(
            f'<polyline points="{line_pts}" fill="none" stroke="#2563eb" stroke-width="2"/>'
        )

    # Error rate dashed overlay line
    if peak_err > 0.0:
        err_pts = " ".join(
            f"{x_pos(i):.1f},{y_err(b.error_rate):.1f}" for i, b in enumerate(buckets)
        )
        parts.append(
            f'<polyline points="{err_pts}" fill="none" stroke="#ef4444" stroke-width="2" '
            'stroke-dasharray="5,3"/>'
        )
        if n <= 60:
            for i, b in enumerate(buckets):
                if b.error_rate > 0.0:
                    parts.append(
                        f'<circle cx="{x_pos(i):.1f}" cy="{y_err(b.error_rate):.1f}" r="3.2" '
                        'fill="#ef4444">'
                        f"<title>{_esc(b.second_offset)}s Error Rate: "
                        f"{_esc(_fmt_pct(b.error_rate))}</title>"
                        "</circle>"
                    )

    # P95 Latency polyline
    p95_pts = " ".join(f"{x_pos(i):.1f},{y_p95(b.p95_ms):.1f}" for i, b in enumerate(buckets))
    parts.append(
        f'<polyline points="{p95_pts}" fill="none" stroke="#f59e0b" stroke-width="2.6" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    if n <= 45:
        for i, b in enumerate(buckets):
            parts.append(
                f'<circle cx="{x_pos(i):.1f}" cy="{y_p95(b.p95_ms):.1f}" r="3.4" '
                'fill="#ffffff" stroke="#d97706" stroke-width="2">'
                f"<title>{_esc(b.second_offset)}s P95: {b.p95_ms:.2f} ms | RPS: {b.rps:.2f}</title>"
                "</circle>"
            )

    # X-axis tick labels (up to 10 evenly spaced)
    tick_indices = sorted(
        {
            round(i * (n - 1) / min(9, max(1, n - 1)))
            for i in range(min(10, n))
        }
    )
    for idx in tick_indices:
        cx = x_pos(idx)
        sec = buckets[idx].second_offset
        parts.append(
            f'<line x1="{cx:.1f}" y1="{bottom:.1f}" x2="{cx:.1f}" y2="{bottom + 5:.1f}" '
            'stroke="#94a3b8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{bottom + 20:.1f}" text-anchor="middle" '
            f'font-size="11" fill="#475569">{sec}s</text>'
        )

    parts.append(
        f'<text x="{(left + right) / 2:.1f}" y="{height - 10}" text-anchor="middle" '
        'font-size="11" fill="#64748b">Elapsed Time (seconds)</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_latency_percentiles_svg(latency: LatencyStats) -> str:
    width, height = 920, 290
    left, right, top, bottom = 68.0, 886.0, 36.0, 236.0
    plot_w = right - left
    plot_h = bottom - top

    bars: list[tuple[str, float, str]] = [
        ("Min", latency.min_ms, "#0ea5e9"),
        ("P50", latency.p50_ms, "#3b82f6"),
        ("P75", latency.p75_ms, "#2563eb"),
        ("P90", latency.p90_ms, "#f59e0b"),
        ("P95", latency.p95_ms, "#ea580c"),
        ("P99", latency.p99_ms, "#ef4444"),
        ("P99.9", latency.p999_ms, "#dc2626"),
        ("Max", latency.max_ms, "#991b1b"),
    ]
    max_val = _nice_max(max(v for _, v, _ in bars), floor=10.0)

    def y_val(v: float) -> float:
        return bottom - (max(0.0, v) / max_val) * plot_h

    parts: list[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Latency percentile distribution bar chart">',
        f'<text x="{left:.1f}" y="20" font-size="12" fill="#475569">'
        f"Mean: {latency.mean_ms:.2f} ms | StdDev: {latency.stddev_ms:.2f} ms "
        f"| Samples: {latency.count}</text>",
    ]

    for step in range(5):
        frac = step / 4.0
        y = bottom - frac * plot_h
        tick = max_val * frac
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{tick:.0f} ms</text>'
        )

    parts.append(
        f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" '
        'stroke="#94a3b8" stroke-width="1.2"/>'
    )

    slot_w = plot_w / len(bars)
    bar_w = slot_w * 0.54
    for idx, (label, val, color) in enumerate(bars):
        cx = left + slot_w * (idx + 0.5)
        bx = cx - bar_w / 2.0
        y = y_val(val)
        bh = max(0.0, bottom - y)
        parts.append(
            f'<rect x="{bx:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
            f'rx="4" fill="{color}" fill-opacity="0.88">'
            f"<title>{_esc(label)}: {val:.2f} ms</title></rect>"
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{max(top + 10.0, y - 6.0):.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="600" fill="#1e293b">{val:.1f}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{bottom + 20:.1f}" text-anchor="middle" '
            f'font-size="12" font-weight="600" fill="#334155">{_esc(label)}</text>'
        )

    # Mean dashed reference line
    if latency.mean_ms > 0.0:
        my = y_val(latency.mean_ms)
        parts.append(
            f'<line x1="{left:.1f}" y1="{my:.1f}" x2="{right:.1f}" y2="{my:.1f}" '
            'stroke="#6366f1" stroke-width="1.6" stroke-dasharray="6,4"/>'
        )
        parts.append(
            f'<rect x="{right - 122:.1f}" y="{max(top, my - 18):.1f}" width="118" height="18" '
            'rx="4" fill="#eef2ff" stroke="#6366f1" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{right - 63:.1f}" y="{max(top + 12, my - 6):.1f}" text-anchor="middle" '
            f'font-size="10.5" font-weight="600" fill="#4338ca">'
            f"Mean {latency.mean_ms:.1f} ms</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_step_saturation_svg(
    stages: list[StepStagePoint], saturation_point: StepStagePoint | None
) -> str:
    width, height = 920, 330
    left, right, top, bottom = 68.0, 846.0, 48.0, 270.0
    plot_w = right - left
    plot_h = bottom - top

    max_rps = _nice_max(max(s.rps for s in stages), floor=1.0)
    max_p95 = _nice_max(max(s.p95_ms for s in stages), floor=10.0)
    n = len(stages)

    def x_pos(idx: int) -> float:
        if n == 1:
            return left + plot_w / 2.0
        return left + (idx / (n - 1)) * plot_w

    def y_rps(v: float) -> float:
        return bottom - (max(0.0, v) / max_rps) * plot_h

    def y_p95(v: float) -> float:
        return bottom - (max(0.0, v) / max_p95) * plot_h

    sat_idx: int | None = None
    if saturation_point is not None:
        for i, st in enumerate(stages):
            if st.stage_index == saturation_point.stage_index:
                sat_idx = i
                break

    parts: list[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Step-load saturation curve chart">',
        '<g font-size="12">',
        '<rect x="68" y="14" width="12" height="12" rx="2" fill="#10b981" fill-opacity="0.72"/>',
        '<text x="86" y="24" fill="#334155">Achieved RPS (Left Axis)</text>',
        '<line x1="258" y1="20" x2="278" y2="20" stroke="#f59e0b" stroke-width="3"/>',
        '<text x="285" y="24" fill="#334155">P95 Latency ms (Right Axis)</text>',
        '<line x1="472" y1="20" x2="492" y2="20" stroke="#dc2626" stroke-width="2" '
        'stroke-dasharray="5,3"/>',
        '<text x="499" y="24" fill="#b91c1c">Saturation Knee / 饱和拐点</text>',
        "</g>",
    ]

    for step in range(5):
        frac = step / 4.0
        y = bottom - frac * plot_h
        parts.append(
            f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right:.1f}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4,4"/>'
        )
        parts.append(
            f'<text x="{left - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#059669">{max_rps * frac:.1f}</text>'
        )
        parts.append(
            f'<text x="{right + 8:.1f}" y="{y + 4:.1f}" text-anchor="start" '
            f'font-size="11" fill="#d97706">{max_p95 * frac:.0f} ms</text>'
        )

    # Highlight saturation region
    if sat_idx is not None:
        sx = x_pos(sat_idx)
        band_w = max(24.0, (plot_w / max(n, 1)) * 0.7)
        bx = max(left, sx - band_w / 2.0)
        bw = min(right - bx, band_w)
        parts.append(
            f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{plot_h:.1f}" '
            'fill="#ef4444" fill-opacity="0.09"/>'
        )
        parts.append(
            f'<line x1="{sx:.1f}" y1="{top:.1f}" x2="{sx:.1f}" y2="{bottom:.1f}" '
            'stroke="#dc2626" stroke-width="2" stroke-dasharray="6,4"/>'
        )
        pill_x = max(left + 4.0, min(right - 166.0, sx - 82.0))
        parts.append(
            f'<rect x="{pill_x:.1f}" y="{top + 4:.1f}" width="164" height="22" rx="11" '
            'fill="#fee2e2" stroke="#dc2626" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{pill_x + 82.0:.1f}" y="{top + 18.5:.1f}" text-anchor="middle" '
            'font-size="11" font-weight="700" fill="#991b1b">Saturation Knee / 饱和拐点</text>'
        )

    parts.append(
        f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" '
        'stroke="#94a3b8" stroke-width="1.2"/>'
    )

    # RPS bars
    bar_w = max(14.0, min(48.0, (plot_w / max(n, 1)) * 0.42))
    for i, st in enumerate(stages):
        cx = x_pos(i)
        y = y_rps(st.rps)
        bh = max(0.0, bottom - y)
        fill = "#ef4444" if st.saturated else "#10b981"
        parts.append(
            f'<rect x="{cx - bar_w / 2.0:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
            f'height="{bh:.1f}" rx="4" fill="{fill}" fill-opacity="0.30" '
            f'stroke="{fill}" stroke-width="1.3">'
            f"<title>{_esc(st.stage_label or f'Stage {st.stage_index}')}: "
            f"Target={st.target_load:g}, RPS={st.rps:.2f}, P95={st.p95_ms:.1f}ms, "
            f"Err={_esc(_fmt_pct(st.error_rate))}</title></rect>"
        )

    # P95 polyline
    p95_pts = " ".join(f"{x_pos(i):.1f},{y_p95(st.p95_ms):.1f}" for i, st in enumerate(stages))
    parts.append(
        f'<polyline points="{p95_pts}" fill="none" stroke="#f59e0b" stroke-width="2.8" '
        'stroke-linejoin="round"/>'
    )
    for i, st in enumerate(stages):
        cx = x_pos(i)
        py = y_p95(st.p95_ms)
        is_knee = sat_idx == i or st.saturated
        if is_knee:
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{py:.1f}" r="7.5" fill="#fee2e2" '
                'stroke="#dc2626" stroke-width="2.2"/>'
            )
        stage_title = _esc(st.stage_label or f"Stage {st.stage_index}")
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{py:.1f}" r="4.2" fill="#ffffff" '
            f'stroke="{"#dc2626" if is_knee else "#d97706"}" stroke-width="2.2">'
            f"<title>{stage_title}: P95={st.p95_ms:.2f} ms</title>"
            "</circle>"
        )
        label = st.stage_label or f"S{st.stage_index} ({st.target_load:g})"
        parts.append(
            f'<text x="{cx:.1f}" y="{bottom + 20:.1f}" text-anchor="middle" '
            f'font-size="11" font-weight="600" fill="#334155">{_esc(label)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{bottom + 36:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#64748b">'
            f"Load {st.target_load:g} | Err {_esc(_fmt_pct(st.error_rate))}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_correlation_svg(corr: CorrelatedBreakdown) -> str:
    width, height = 920, 210
    left, right = 136.0, 886.0
    bar_w = right - left

    segments: list[tuple[str, str, float, float, str]] = [
        ("RAG Binding", "binding_ms", corr.binding_ms.mean_ms, corr.binding_ms.p95_ms, "#0ea5e9"),
        (
            "RAG Retrieval",
            "retrieval_ms",
            corr.retrieval_ms.mean_ms,
            corr.retrieval_ms.p95_ms,
            "#6366f1",
        ),
        (
            "LLM Selection",
            "selection_ms",
            corr.selection_ms.mean_ms,
            corr.selection_ms.p95_ms,
            "#f59e0b",
        ),
        ("Tool Execution", "tool_ms", corr.tool_ms.mean_ms, corr.tool_ms.p95_ms, "#10b981"),
        (
            "Client / Queue Overhead",
            "client_overhead_ms",
            corr.client_overhead_ms.mean_ms,
            corr.client_overhead_ms.p95_ms,
            "#ef4444",
        ),
    ]

    mean_total = sum(max(0.0, s[2]) for s in segments)
    p95_total = sum(max(0.0, s[3]) for s in segments)

    parts: list[str] = [
        f'<svg class="chart-svg" viewBox="0 0 {width} {height}" role="img" '
        'aria-label="White-box OrderAgent stage decomposition stacked bar chart">',
    ]

    def draw_stacked_row(
        row_label: str,
        y_top: float,
        values: list[tuple[str, float, str]],
        total: float,
    ) -> None:
        bar_h = 34.0
        parts.append(
            f'<text x="{left - 12:.1f}" y="{y_top + 21:.1f}" text-anchor="end" '
            f'font-size="12" font-weight="600" fill="#334155">{_esc(row_label)}</text>'
        )
        parts.append(
            f'<rect x="{left:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            'rx="6" fill="#e2e8f0"/>'
        )
        if total <= 0.0:
            parts.append(
                f'<text x="{left + bar_w / 2:.1f}" y="{y_top + 21:.1f}" text-anchor="middle" '
                'font-size="11.5" fill="#64748b">No positive stage timing samples</text>'
            )
            return
        cursor = left
        for name, val, color in values:
            if val <= 0.0:
                continue
            frac = val / total
            seg_w = frac * bar_w
            parts.append(
                f'<rect x="{cursor:.1f}" y="{y_top:.1f}" width="{seg_w:.1f}" height="{bar_h:.1f}" '
                f'fill="{color}">'
                f"<title>{_esc(name)}: {val:.2f} ms ({frac * 100.0:.1f}%)</title></rect>"
            )
            if seg_w >= 52.0:
                parts.append(
                    f'<text x="{cursor + seg_w / 2.0:.1f}" y="{y_top + 21:.1f}" '
                    'text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">'
                    f"{frac * 100.0:.1f}%</text>"
                )
            cursor += seg_w

    draw_stacked_row(
        "Mean Breakdown",
        24.0,
        [(s[0], max(0.0, s[2]), s[4]) for s in segments],
        mean_total,
    )
    draw_stacked_row(
        "P95 Breakdown",
        78.0,
        [(s[0], max(0.0, s[3]), s[4]) for s in segments],
        p95_total,
    )

    # Legend below stacked bars
    lx = 36.0
    ly = 148.0
    for idx, (label, _, mean_v, p95_v, color) in enumerate(segments):
        col = idx % 3
        row = idx // 3
        x = lx + col * 292.0
        y = ly + row * 28.0
        parts.append(
            f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="3" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{x + 18:.1f}" y="{y:.1f}" font-size="11.5" fill="#334155">'
            f"{_esc(label)}: Mean {mean_v:.1f}ms / P95 {p95_v:.1f}ms</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_group_table_html(groups: list[GroupStats], title: str) -> str:
    if not groups:
        return f'<div class="empty-state">No {_esc(title.lower())} breakdown data recorded.</div>'

    has_streaming = any(
        g.avg_ttft_ms is not None or g.avg_tokens_per_second is not None for g in groups
    )
    extra_th = "<th>Avg TTFT</th><th>Avg TPS</th>" if has_streaming else ""
    rows: list[str] = []
    for g in groups:
        err_cls = (
            "text-danger"
            if g.error_rate > 0.05
            else ("text-warn" if g.error_rate > 0.0 else "text-ok")
        )
        extra_td = (
            f'<td class="num">{_esc(_fmt_ms(g.avg_ttft_ms))}</td>'
            f'<td class="num">{_esc(_fmt_num(g.avg_tokens_per_second))}</td>'
            if has_streaming
            else ""
        )
        rows.append(
            "<tr>"
            f'<td class="mono">{_esc(g.name)}</td>'
            f'<td class="num">{g.requests}</td>'
            f'<td class="num">{g.successes}</td>'
            f'<td class="num">{g.errors}</td>'
            f'<td class="num {err_cls}">{_esc(_fmt_pct(g.error_rate))}</td>'
            f'<td class="num">{g.rps:.2f}</td>'
            f'<td class="num">{g.latency.mean_ms:.2f}</td>'
            f'<td class="num">{g.latency.p50_ms:.2f}</td>'
            f'<td class="num">{g.latency.p95_ms:.2f}</td>'
            f'<td class="num">{g.latency.p99_ms:.2f}</td>'
            f"{extra_td}"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>{_esc(title)}</th><th>Requests</th><th>Success</th><th>Errors</th>"
        "<th>Error Rate</th><th>RPS</th><th>Mean (ms)</th><th>P50 (ms)</th>"
        f"<th>P95 (ms)</th><th>P99 (ms)</th>{extra_th}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _render_distribution_table_html(
    counts: dict[str, int], total_denom: int, col_label: str, bar_color: str
) -> str:
    if not counts:
        return f'<div class="empty-state">No {_esc(col_label.lower())} entries recorded.</div>'
    denom = max(1, total_denom)
    rows: list[str] = []
    for key, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        share = min(100.0, (count / denom) * 100.0)
        rows.append(
            "<tr>"
            f'<td class="mono">{_esc(key)}</td>'
            f'<td class="num">{count}</td>'
            f'<td class="num">{share:.2f}%</td>'
            '<td><div class="bar-track">'
            f'<div class="bar-fill" style="width:{share:.1f}%;background:{bar_color};"></div>'
            "</div></td>"
            "</tr>"
        )
    return (
        '<div class="table-wrap"><table>'
        f"<thead><tr><th>{_esc(col_label)}</th><th>Count</th><th>Share</th><th>Distribution</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _render_health_samples_html(samples: list[dict[str, Any]]) -> str:
    if not samples:
        return ""
    cols: list[str] = []
    for sample in samples:
        for key in sample:
            sk = str(key)
            if sk not in cols:
                cols.append(sk)
    if not cols:
        return ""
    head = "".join(f"<th>{_esc(c)}</th>" for c in cols)
    body_rows: list[str] = []
    for sample in samples:
        tds = "".join(f'<td class="mono">{_esc(sample.get(c, ""))}</td>' for c in cols)
        body_rows.append(f"<tr>{tds}</tr>")
    return (
        '<section class="card">'
        "<h2>Target Health Samples / 目标服务健康采样</h2>"
        '<div class="table-wrap"><table>'
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div></section>"
    )


def render_html_report(summary: RunSummary) -> str:
    """Render a 100% self-contained single-file HTML visual dashboard with inline SVGs."""
    slo_badge_cls = "badge-pass" if summary.slo_passed else "badge-fail"
    slo_badge_text = "SLO PASS / 门禁通过" if summary.slo_passed else "SLO FAIL / 门禁失败"
    passed_checks = sum(1 for c in summary.slo_checks if c.passed)
    total_checks = len(summary.slo_checks)

    err_card_cls = (
        "kpi-danger"
        if summary.error_rate > 0.05
        else ("kpi-warn" if summary.error_rate > 0.01 else "kpi-ok")
    )

    kpi_cards: list[str] = [
        (
            '<div class="kpi-card">'
            '<div class="kpi-label">Total Requests / 总请求</div>'
            f'<div class="kpi-value">{summary.total_requests:,}</div>'
            f'<div class="kpi-sub">OK {summary.total_successes:,} '
            f"&middot; Err {summary.total_errors:,}</div>"
            "</div>"
        ),
        (
            '<div class="kpi-card">'
            '<div class="kpi-label">Overall Throughput / 吞吐</div>'
            f'<div class="kpi-value">{summary.overall_rps:.2f} '
            '<span class="unit">req/s</span></div>'
            f'<div class="kpi-sub">Duration {summary.duration_seconds:.2f} s</div>'
            "</div>"
        ),
        (
            '<div class="kpi-card">'
            '<div class="kpi-label">P95 Latency / P95 延迟</div>'
            f'<div class="kpi-value">{summary.latency.p95_ms:.1f} '
            '<span class="unit">ms</span></div>'
            f'<div class="kpi-sub">P50 {summary.latency.p50_ms:.1f} ms '
            f"&middot; P99 {summary.latency.p99_ms:.1f} ms</div>"
            "</div>"
        ),
        (
            f'<div class="kpi-card {err_card_cls}">'
            '<div class="kpi-label">Error Rate / 错误率</div>'
            f'<div class="kpi-value">{_esc(_fmt_pct(summary.error_rate))}</div>'
            f'<div class="kpi-sub">Sent {_esc(format_bytes(summary.total_bytes_sent))} '
            f"&middot; Recv {_esc(format_bytes(summary.total_bytes_received))}</div>"
            "</div>"
        ),
        (
            '<div class="kpi-card">'
            '<div class="kpi-label">Peak VUs / 峰值并发</div>'
            f'<div class="kpi-value">{summary.peak_vus}</div>'
            f'<div class="kpi-sub">{_esc(summary.load_model)} / {_esc(summary.load_shape)}</div>'
            "</div>"
        ),
        (
            f'<div class="kpi-card {"kpi-ok" if summary.slo_passed else "kpi-danger"}">'
            '<div class="kpi-label">SLO Gate / 门禁判定</div>'
            f'<div class="kpi-value">{"PASS" if summary.slo_passed else "FAIL"}</div>'
            f'<div class="kpi-sub">{passed_checks}/{total_checks} checks passed</div>'
            "</div>"
        ),
    ]

    if summary.streaming_ttft is not None:
        kpi_cards.append(
            '<div class="kpi-card">'
            '<div class="kpi-label">Streaming TTFT P95 / 首字延迟</div>'
            f'<div class="kpi-value">{summary.streaming_ttft.p95_ms:.1f} '
            '<span class="unit">ms</span></div>'
            f'<div class="kpi-sub">P50 {summary.streaming_ttft.p50_ms:.1f} ms '
            f"&middot; Mean {summary.streaming_ttft.mean_ms:.1f} ms</div>"
            "</div>"
        )
    if summary.avg_tokens_per_second is not None or summary.streaming_tpot is not None:
        tps_val = (
            f'{summary.avg_tokens_per_second:.2f} <span class="unit">tok/s</span>'
            if summary.avg_tokens_per_second is not None
            else "N/A"
        )
        tpot_sub = (
            f"TPOT P50 {summary.streaming_tpot.p50_ms:.1f} ms "
            f"&middot; P95 {summary.streaming_tpot.p95_ms:.1f} ms"
            if summary.streaming_tpot is not None
            else "LLM Streaming Throughput"
        )
        kpi_cards.append(
            '<div class="kpi-card">'
            '<div class="kpi-label">Token Throughput / 生成速率</div>'
            f'<div class="kpi-value">{tps_val}</div>'
            f'<div class="kpi-sub">{tpot_sub}</div>'
            "</div>"
        )

    # Streaming detail table (optional)
    streaming_table_html = ""
    if summary.streaming_ttft is not None or summary.streaming_tpot is not None:
        s_rows: list[str] = []
        for label, st in (
            ("Streaming TTFT (ms)", summary.streaming_ttft),
            ("Streaming TPOT (ms)", summary.streaming_tpot),
        ):
            if st is not None:
                s_rows.append(
                    f"<tr><td>{_esc(label)}</td><td class=\"num\">{st.count}</td>"
                    f'<td class="num">{st.min_ms:.2f}</td><td class="num">{st.mean_ms:.2f}</td>'
                    f'<td class="num">{st.p50_ms:.2f}</td><td class="num">{st.p90_ms:.2f}</td>'
                    f'<td class="num">{st.p95_ms:.2f}</td><td class="num">{st.p99_ms:.2f}</td>'
                    f'<td class="num">{st.max_ms:.2f}</td></tr>'
                )
        streaming_table_html = (
            '<div class="sub-block"><h3>Streaming LLM Latency Telemetry / 流式生成延迟</h3>'
            '<div class="table-wrap"><table><thead><tr>'
            "<th>Metric</th><th>Count</th><th>Min</th><th>Mean</th><th>P50</th>"
            "<th>P90</th><th>P95</th><th>P99</th><th>Max</th></tr></thead>"
            f"<tbody>{''.join(s_rows)}</tbody></table></div></div>"
        )

    # Step-load saturation section (conditional)
    step_section_html = ""
    if summary.step_profile:
        sat_banner = ""
        if summary.saturation_point is not None:
            sp = summary.saturation_point
            sat_banner = (
                '<div class="callout callout-warn">'
                f"<strong>Saturation Point Detected / 检测到饱和拐点:</strong> "
                f"Stage <code>{_esc(sp.stage_label or sp.stage_index)}</code> "
                f"(Target Load {sp.target_load:g}) &mdash; RPS {sp.rps:.2f}, "
                f"P95 {sp.p95_ms:.1f} ms, Error Rate {_esc(_fmt_pct(sp.error_rate))}"
                "</div>"
            )
        step_rows = "".join(
            f'<tr class="{"row-highlight" if pt.saturated else ""}">'
            f'<td class="num">{pt.stage_index}</td>'
            f'<td class="mono">{_esc(pt.stage_label or f"stage-{pt.stage_index}")}</td>'
            f'<td class="num">{pt.target_load:g}</td>'
            f'<td class="num">{pt.duration_seconds:.1f}</td>'
            f'<td class="num">{pt.requests}</td>'
            f'<td class="num">{pt.rps:.2f}</td>'
            f'<td class="num">{_esc(_fmt_pct(pt.error_rate))}</td>'
            f'<td class="num">{pt.p50_ms:.2f}</td>'
            f'<td class="num">{pt.p95_ms:.2f}</td>'
            f'<td class="num">{pt.p99_ms:.2f}</td>'
            f'<td><span class="pill {"pill-fail" if pt.saturated else "pill-neutral"}">'
            f'{"SATURATED" if pt.saturated else "OK"}</span></td>'
            "</tr>"
            for pt in summary.step_profile
        )
        step_section_html = (
            '<section class="card">'
            "<h2>Step-Load Saturation Curve / 阶梯压测饱和曲线</h2>"
            f"{sat_banner}"
            f"{_render_step_saturation_svg(summary.step_profile, summary.saturation_point)}"
            '<div class="table-wrap" style="margin-top:16px;"><table>'
            "<thead><tr><th>#</th><th>Stage</th><th>Target Load</th><th>Duration (s)</th>"
            "<th>Requests</th><th>RPS</th><th>Error Rate</th><th>P50 (ms)</th>"
            "<th>P95 (ms)</th><th>P99 (ms)</th><th>Status</th></tr></thead>"
            f"<tbody>{step_rows}</tbody></table></div>"
            "</section>"
        )

    # White-Box OrderAgent Correlation section (conditional)
    correlation_section_html = ""
    if summary.correlation is not None and summary.correlation.matched_requests > 0:
        corr = summary.correlation
        bn_title, bn_desc = BOTTLENECK_LABELS.get(
            corr.primary_bottleneck, (corr.primary_bottleneck, "")
        )
        stage_rows = "".join(
            f"<tr><td>{_esc(label)}</td><td class=\"num\">{st.count}</td>"
            f'<td class="num">{st.mean_ms:.2f}</td><td class="num">{st.p50_ms:.2f}</td>'
            f'<td class="num">{st.p95_ms:.2f}</td><td class="num">{st.p99_ms:.2f}</td>'
            f'<td class="num">{st.max_ms:.2f}</td></tr>'
            for label, st in (
                ("RAG Binding (binding_ms)", corr.binding_ms),
                ("RAG Retrieval (retrieval_ms)", corr.retrieval_ms),
                ("LLM Selection (selection_ms)", corr.selection_ms),
                ("RAG Total (rag_total_ms)", corr.rag_total_ms),
                ("Tool Execution (tool_ms)", corr.tool_ms),
                ("Server Turn Total (server_turn_ms)", corr.server_turn_ms),
                ("Client / Queue Overhead (client_overhead_ms)", corr.client_overhead_ms),
            )
        )
        diag_blocks: list[str] = []
        for title, mapping in (
            ("Answer Sources", corr.answer_sources),
            ("Decision Scopes", corr.decision_scopes),
            ("Server Error Codes", corr.server_error_codes),
            ("Skip Reasons", corr.skip_reasons),
        ):
            if mapping:
                chips = "".join(
                    f'<span class="chip"><code>{_esc(k)}</code> <strong>{v}</strong></span>'
                    for k, v in mapping.items()
                )
                diag_blocks.append(
                    f'<div class="diag-group"><div class="diag-title">{_esc(title)}</div>'
                    f'<div class="chip-row">{chips}</div></div>'
                )
        diag_html = f'<div class="diag-grid">{"".join(diag_blocks)}</div>' if diag_blocks else ""

        correlation_section_html = (
            '<section class="card">'
            "<h2>White-Box OrderAgent Stage Decomposition / 白盒服务端耗时拆解</h2>"
            '<div class="callout callout-info">'
            f"<strong>Primary Bottleneck / 核心瓶颈:</strong> "
            f"<code>{_esc(corr.primary_bottleneck)}</code> ({_esc(bn_title)}) "
            f"&mdash; Matched <strong>{corr.matched_requests}/{corr.total_chat_requests}</strong> "
            f"({_esc(_fmt_pct(corr.match_rate))}). {_esc(bn_desc)}"
            "</div>"
            f"{_render_correlation_svg(corr)}"
            '<div class="table-wrap" style="margin-top:16px;"><table>'
            "<thead><tr><th>Stage / 阶段</th><th>Count</th><th>Mean (ms)</th><th>P50 (ms)</th>"
            "<th>P95 (ms)</th><th>P99 (ms)</th><th>Max (ms)</th></tr></thead>"
            f"<tbody>{stage_rows}</tbody></table></div>"
            f"{diag_html}"
            "</section>"
        )

    # SLO table
    if summary.slo_checks:
        slo_rows = "".join(
            "<tr>"
            f"<td>{_esc(c.name)}</td>"
            f'<td class="mono">{_esc(c.metric)}</td>'
            f'<td class="num">{_esc(_fmt_num(c.actual, 4))}</td>'
            f'<td class="mono num">{_esc(c.comparator)} {c.threshold:g}</td>'
            f'<td><span class="pill {"pill-pass" if c.passed else "pill-fail"}">'
            f'{"PASS" if c.passed else "FAIL"}</span></td>'
            f"<td>{_esc(c.message)}</td>"
            "</tr>"
            for c in summary.slo_checks
        )
        slo_table_html = (
            '<div class="table-wrap"><table>'
            "<thead><tr><th>Check</th><th>Metric</th><th>Actual</th>"
            "<th>Threshold</th><th>Status</th><th>Detail</th></tr></thead>"
            f"<tbody>{slo_rows}</tbody></table></div>"
        )
    else:
        slo_table_html = (
            '<div class="empty-state">No SLO threshold gates configured for this run.</div>'
        )

    insights_items = "".join(
        f"<li>{_esc(item)}</li>" for item in generate_optimization_insights(summary)
    )
    notes_html = ""
    if summary.notes:
        note_items = "".join(f"<li>{_esc(n)}</li>" for n in summary.notes)
        notes_html = (
            '<div class="sub-block"><h3>Run Notes / 备注</h3>'
            f'<ul class="insight-list">{note_items}</ul></div>'
        )

    status_table_html = _render_distribution_table_html(
        summary.status_counts, summary.total_requests, "Status", "#2563eb"
    )
    error_cat_table_html = _render_distribution_table_html(
        summary.error_categories, summary.total_requests, "Error Category", "#ef4444"
    )
    target_meta_html = (
        f"<span>Target: <code>{_esc(summary.target_kind)}</code> "
        f"<code>{_esc(summary.target_url)}</code></span>"
    )
    profile_meta_html = (
        f"<span>Profile: <code>{_esc(summary.load_model)}</code> / "
        f"<code>{_esc(summary.load_shape)}</code></span>"
    )
    window_meta_html = (
        f"<span>Window: <code>{_esc(summary.started_at_iso)}</code> "
        f"&rarr; <code>{_esc(summary.ended_at_iso)}</code></span>"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>agentStress Report — {_esc(summary.name)}</title>
<style>
  :root {{
    --bg: #f1f5f9;
    --surface: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --text-muted: #64748b;
    --accent: #2563eb;
    --ok: #10b981;
    --warn: #f59e0b;
    --danger: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
      "Microsoft YaHei", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #334155 100%);
    color: #f8fafc;
    padding: 28px 24px 32px;
    border-bottom: 1px solid #334155;
  }}
  .container {{
    max-width: 1200px;
    margin: 0 auto;
  }}
  .header-top {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
  }}
  .brand {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #93c5fd;
    margin-bottom: 4px;
  }}
  h1 {{
    margin: 0;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }}
  .meta-strip {{
    margin-top: 14px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px 22px;
    font-size: 13px;
    color: #cbd5e1;
  }}
  .meta-strip code {{
    background: rgba(148, 163, 184, 0.18);
    color: #f1f5f9;
    padding: 2px 6px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    padding: 8px 16px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.03em;
  }}
  .badge-pass {{ background: #065f46; color: #d1fae5; border: 1px solid #10b981; }}
  .badge-fail {{ background: #7f1d1d; color: #fee2e2; border: 1px solid #ef4444; }}
  main {{
    max-width: 1200px;
    margin: 22px auto 48px;
    padding: 0 20px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px;
  }}
  .kpi-card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent);
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  }}
  .kpi-card.kpi-ok {{ border-top-color: var(--ok); }}
  .kpi-card.kpi-warn {{ border-top-color: var(--warn); }}
  .kpi-card.kpi-danger {{ border-top-color: var(--danger); }}
  .kpi-label {{
    font-size: 12px;
    font-weight: 600;
    color: var(--text-muted);
    margin-bottom: 6px;
  }}
  .kpi-value {{
    font-size: 26px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    color: var(--text);
    line-height: 1.2;
  }}
  .kpi-value .unit {{
    font-size: 13px;
    font-weight: 600;
    color: var(--text-muted);
  }}
  .kpi-sub {{
    margin-top: 6px;
    font-size: 12px;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 22px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  }}
  .card h2 {{
    margin: 0 0 14px;
    font-size: 17px;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 1px solid #f1f5f9;
    padding-bottom: 10px;
  }}
  .card h3 {{
    margin: 14px 0 10px;
    font-size: 14px;
    font-weight: 700;
    color: #334155;
  }}
  .sub-block {{ margin-top: 14px; }}
  .chart-svg {{
    width: 100%;
    height: auto;
    display: block;
    background: #fcfdff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 20px;
  }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }}
  th, td {{
    padding: 9px 11px;
    text-align: left;
    border-bottom: 1px solid #e2e8f0;
    white-space: nowrap;
  }}
  th {{
    background: #f8fafc;
    color: #475569;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.02em;
  }}
  tbody tr:hover {{ background: #f8fafc; }}
  .row-highlight {{ background: #fef2f2; }}
  .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
  }}
  .mono {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.5px;
  }}
  .text-ok {{ color: #059669; font-weight: 600; }}
  .text-warn {{ color: #d97706; font-weight: 600; }}
  .text-danger {{ color: #dc2626; font-weight: 600; }}
  .pill {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
  }}
  .pill-pass {{ background: #dcfce7; color: #166534; }}
  .pill-fail {{ background: #fee2e2; color: #991b1b; }}
  .pill-neutral {{ background: #e2e8f0; color: #334155; }}
  .callout {{
    padding: 12px 15px;
    border-radius: 8px;
    font-size: 13px;
    margin-bottom: 14px;
  }}
  .callout-info {{
    background: #eff6ff;
    border-left: 4px solid #2563eb;
    color: #1e3a8a;
  }}
  .callout-warn {{
    background: #fef2f2;
    border-left: 4px solid #dc2626;
    color: #7f1d1d;
  }}
  .callout code {{
    background: rgba(15, 23, 42, 0.08);
    padding: 1px 6px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }}
  .bar-track {{
    width: 110px;
    height: 8px;
    background: #e2e8f0;
    border-radius: 999px;
    overflow: hidden;
  }}
  .bar-fill {{
    height: 100%;
    border-radius: 999px;
  }}
  .diag-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
    margin-top: 16px;
  }}
  .diag-group {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .diag-title {{
    font-size: 12px;
    font-weight: 700;
    color: #475569;
    margin-bottom: 8px;
  }}
  .chip-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .chip {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 12px;
  }}
  .insight-list {{
    margin: 0;
    padding-left: 20px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    font-size: 13.5px;
    color: #1e293b;
  }}
  .empty-state {{
    padding: 18px;
    text-align: center;
    color: var(--text-muted);
    background: #f8fafc;
    border: 1px dashed #cbd5e1;
    border-radius: 8px;
    font-size: 13px;
  }}
  footer {{
    text-align: center;
    color: var(--text-muted);
    font-size: 12px;
    padding: 8px 0 24px;
  }}
  @media (max-width: 768px) {{
    .header {{ padding: 20px 16px; }}
    main {{ padding: 0 12px; }}
    .card {{ padding: 14px; }}
  }}
</style>
</head>
<body>
<header class="header">
  <div class="container">
    <div class="header-top">
      <div>
        <div class="brand">agentStress Performance Dashboard</div>
        <h1>{_esc(summary.name)}</h1>
      </div>
      <span class="badge {slo_badge_cls}">{slo_badge_text}</span>
    </div>
    <div class="meta-strip">
      <span>Run ID: <code>{_esc(summary.run_id)}</code></span>
      {target_meta_html}
      {profile_meta_html}
      {window_meta_html}
    </div>
  </div>
</header>

<main>
  <section class="kpi-grid">
    {"".join(kpi_cards)}
  </section>

  <section class="card">
    <h2>Time-Series Telemetry / 时序吞吐与 P95 延迟曲线</h2>
    {_render_timeseries_svg(summary.timeseries)}
  </section>

  <section class="card">
    <h2>Latency Percentile Distribution / 延迟分位分布</h2>
    {_render_latency_percentiles_svg(summary.latency)}
    {streaming_table_html}
  </section>

  {step_section_html}

  {correlation_section_html}

  <section class="card">
    <h2>SLO Gate Checks / SLO 门禁明细</h2>
    {slo_table_html}
  </section>

  <section class="card">
    <h2>By Scenario / 场景明细</h2>
    {_render_group_table_html(summary.by_scenario, "Scenario")}
  </section>

  <section class="card">
    <h2>By Endpoint / 接口明细</h2>
    {_render_group_table_html(summary.by_endpoint, "Endpoint")}
  </section>

  <section class="two-col">
    <div class="card">
      <h2>HTTP Status Codes / 状态码分布</h2>
      {status_table_html}
    </div>
    <div class="card">
      <h2>Error Categories / 错误分类</h2>
      {error_cat_table_html}
    </div>
  </section>

  {_render_health_samples_html(summary.health_samples)}

  <section class="card">
    <h2>Actionable Optimization Insights / 工程优化建议</h2>
    <ul class="insight-list">
      {insights_items}
    </ul>
    {notes_html}
  </section>
</main>

<footer>
  Generated by agentStress &middot; Self-contained single-file HTML report (zero external assets)
</footer>
</body>
</html>
"""
