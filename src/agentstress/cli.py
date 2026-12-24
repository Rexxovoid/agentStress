"""Rich Typer CLI for agentStress benchmarking, comparison, diagnostics, and mock target server."""

from __future__ import annotations

import asyncio
import inspect
import time
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer
import uvicorn
from pydantic import ValidationError
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from agentstress.config import StressPlanConfig, load_plan
from agentstress.mock_server import MockServerConfig, create_mock_app
from agentstress.models import (
    ComparisonReport,
    CorrelatedBreakdown,
    RequestRecord,
    RunSummary,
)

app = typer.Typer(
    name="agentstress",
    help="Enterprise stress & chaos testing suite for OrderAgent and LLM Gateways.",
    no_args_is_help=True,
)

_LOAD_MODELS = frozenset({"closed_vu", "open_rps"})
_LOAD_SHAPES = frozenset({"constant", "ramp", "step", "spike", "soak"})


def _get_console() -> Console:
    return Console()


def _extract_attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def apply_cli_overrides(
    plan: StressPlanConfig,
    *,
    url: str | None = None,
    vus: int | None = None,
    rps: float | None = None,
    duration: float | None = None,
    shape: str | None = None,
    model: str | None = None,
    output_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    credentials_file: str | Path | None = None,
) -> StressPlanConfig:
    """Apply CLI flag overrides cleanly onto a StressPlanConfig and revalidate."""
    data = plan.model_dump()
    if url is not None:
        data["target"]["base_url"] = url
    if vus is not None:
        data["load"]["vus"] = vus
    if rps is not None:
        data["load"]["rps"] = rps
    if duration is not None:
        data["load"]["duration_seconds"] = duration
    if shape is not None:
        if shape not in _LOAD_SHAPES:
            allowed = ", ".join(sorted(_LOAD_SHAPES))
            raise ValueError(f"Invalid --shape '{shape}'. Expected one of: {allowed}")
        data["load"]["shape"] = shape
    if model is not None:
        if model in _LOAD_MODELS:
            data["load"]["model"] = model
        else:
            data["target"]["model"] = model
    if output_dir is not None:
        data["reporting"]["output_dir"] = str(output_dir)
    if log_dir is not None:
        data["target"]["orderagent_log_dir"] = str(log_dir)
    if credentials_file is not None:
        data["target"]["credentials_file"] = str(credentials_file)
        data["target"]["users"] = []
        data["target"]["admin"] = None
    return StressPlanConfig.model_validate(data)


async def probe_target_health(
    base_url: str,
    *,
    timeout: float = 5.0,
    verify_tls: bool = True,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Probe target `/api/health` endpoint and return structured readiness diagnostics."""
    health_url = f"{base_url.rstrip('/')}/api/health"
    started = time.perf_counter()
    owns_client = client is None
    http_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(timeout),
        verify=verify_tls,
    )
    try:
        resp = await http_client.get(health_url)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        payload: dict[str, Any] = {}
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                payload = parsed
        except Exception:
            payload = {"raw_body": resp.text[:200]}
        status_str = str(payload.get("status", "")).lower()
        healthy = resp.status_code == 200 and status_str in {"ok", "healthy", "ready"}
        return {
            "ok": healthy,
            "url": health_url,
            "status_code": resp.status_code,
            "latency_ms": latency_ms,
            "payload": payload,
            "error": None if resp.status_code == 200 else f"HTTP {resp.status_code}",
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "ok": False,
            "url": health_url,
            "status_code": None,
            "latency_ms": latency_ms,
            "payload": {},
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if owns_client:
            await http_client.aclose()


async def _fetch_admin_recent_decisions(plan: StressPlanConfig) -> list[dict[str, Any]]:
    """Best-effort fetch of OrderAgent recent_decisions via admin evolution overview."""
    if plan.target.admin is None:
        return []
    base_url = plan.target.base_url.rstrip("/")
    timeout = httpx.Timeout(
        plan.target.timeout_seconds,
        connect=plan.target.connect_timeout_seconds,
    )
    try:
        async with httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout,
            verify=plan.target.verify_tls,
        ) as client:
            sess_resp = await client.get("/api/admin/session")
            if sess_resp.status_code != 200:
                return []
            csrf_token = str(sess_resp.json().get("csrf_token") or "")
            login_resp = await client.post(
                "/api/admin/login",
                json={
                    "username": plan.target.admin.username,
                    "password": plan.target.admin.password,
                },
                headers={"X-CSRF-Token": csrf_token},
            )
            if login_resp.status_code != 200:
                return []
            overview_resp = await client.get("/api/admin/evolution/overview")
            if overview_resp.status_code != 200:
                return []
            decisions = overview_resp.json().get("recent_decisions", [])
            return decisions if isinstance(decisions, list) else []
    except Exception:
        return []


def _unpack_run_result(
    result: Any,
    runner: Any,
) -> tuple[RunSummary, list[RequestRecord]]:
    if isinstance(result, tuple) and len(result) >= 2:
        return result[0], list(result[1])
    if isinstance(result, RunSummary):
        return result, list(getattr(runner, "records", []))
    if hasattr(result, "summary"):
        recs = getattr(result, "records", getattr(runner, "records", []))
        return result.summary, list(recs)
    raise TypeError(f"Unsupported StressRunner.run() return type: {type(result).__name__}")


async def _invoke_correlator(
    correlate_fn: Any,
    *,
    summary: RunSummary,
    records: list[RequestRecord],
    log_dir: str | None,
    recent_decisions: list[dict[str, Any]] | None,
) -> CorrelatedBreakdown | None:
    sig = inspect.signature(correlate_fn)
    kwargs: dict[str, Any] = {}
    params = sig.parameters
    if "records" in params:
        kwargs["records"] = records
    if "summary" in params:
        kwargs["summary"] = summary
    if "log_dir" in params:
        kwargs["log_dir"] = log_dir
    if "orderagent_log_dir" in params:
        kwargs["orderagent_log_dir"] = log_dir
    if "recent_decisions" in params:
        kwargs["recent_decisions"] = recent_decisions

    if kwargs:
        result = correlate_fn(**kwargs)
    else:
        result = correlate_fn(records, log_dir=log_dir, recent_decisions=recent_decisions)

    if inspect.isawaitable(result):
        result = await result

    if isinstance(result, tuple) and result:
        first = result[0]
        return first if isinstance(first, CorrelatedBreakdown) else None
    return result if isinstance(result, CorrelatedBreakdown) else None


def _invoke_write_reports(
    write_fn: Any,
    *,
    summary: RunSummary,
    records: list[RequestRecord],
    plan: StressPlanConfig,
) -> list[str]:
    sig = inspect.signature(write_fn)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "summary" in params:
        kwargs["summary"] = summary
    if "records" in params:
        kwargs["records"] = records
    if "output_dir" in params:
        kwargs["output_dir"] = Path(plan.reporting.output_dir)
    if "reporting" in params:
        kwargs["reporting"] = plan.reporting
    if "config" in params:
        kwargs["config"] = plan.reporting
    if "plan" in params:
        kwargs["plan"] = plan
    for flag in ("write_json", "write_csv", "write_markdown", "write_html"):
        if flag in params:
            kwargs[flag] = getattr(plan.reporting, flag)

    result = write_fn(**kwargs) if kwargs else write_fn(summary, records, plan.reporting)
    if isinstance(result, dict):
        return [str(v) for v in result.values() if v]
    if isinstance(result, (list, tuple)):
        return [str(v) for v in result if v]
    if result is not None:
        return [str(result)]
    return []


def _build_progress_table(plan: StressPlanConfig, snapshot: Any) -> Table:
    table = Table(
        title=f"agentStress Live Dashboard - {plan.name}",
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    elapsed = _extract_attr(snapshot, "elapsed_seconds", "elapsed_s", "second_offset", default=0.0)
    active_vus = _extract_attr(snapshot, "active_vus", "vus", default=0)
    target_load = _extract_attr(snapshot, "target_load", default=plan.load.vus)
    requests = _extract_attr(snapshot, "total_requests", "requests", default=0)
    errors = _extract_attr(snapshot, "total_errors", "errors", default=0)
    rps = _extract_attr(snapshot, "rps", "current_rps", default=0.0)
    p95_ms = _extract_attr(snapshot, "p95_ms", default=0.0)
    error_rate = _extract_attr(snapshot, "error_rate", default=0.0)

    table.add_row("Target", f"{plan.target.kind} ({plan.target.base_url})")
    table.add_row("Load Profile", f"{plan.load.model} / {plan.load.shape}")
    table.add_row("Elapsed / Planned", f"{float(elapsed):.1f}s / {plan.load.duration_seconds:.1f}s")
    table.add_row("Active VUs / Target", f"{active_vus} / {target_load}")
    table.add_row("Requests / Errors", f"{requests} / {errors} ({float(error_rate) * 100:.2f}%)")
    table.add_row("Throughput (RPS)", f"{float(rps):.2f}")
    table.add_row("Latency P95", f"{float(p95_ms):.1f} ms")
    return table


def _render_plan_table(console: Console, plan: StressPlanConfig, plan_path: Path) -> None:
    table = Table(
        title=f"Validated Stress Plan: {plan.name}",
        show_header=True,
        header_style="bold green",
    )
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")

    table.add_row("File", str(plan_path))
    table.add_row("Description", plan.description or "-")
    table.add_row("Target", f"{plan.target.kind} -> {plan.target.base_url}")
    if plan.target.kind == "llm_gateway":
        table.add_row("LLM Model / Path", f"{plan.target.model} ({plan.target.chat_path})")
    else:
        table.add_row(
            "Auth Pool",
            f"{len(plan.target.users)} users, admin={'yes' if plan.target.admin else 'no'}",
        )
    table.add_row("Load Model / Shape", f"{plan.load.model} / {plan.load.shape}")
    load_detail = (
        f"vus={plan.load.vus}" if plan.load.model == "closed_vu" else f"rps={plan.load.rps}"
    )
    table.add_row("Duration / Target", f"{plan.load.duration_seconds}s ({load_detail})")
    table.add_row("Stages", str(len(plan.load.stages)))
    scenarios_str = ", ".join(f"{s.name} (w={s.weight:g})" for s in plan.scenarios)
    table.add_row("Scenarios", scenarios_str)
    slo_parts: list[str] = []
    if plan.slo.max_error_rate is not None:
        slo_parts.append(f"err<={plan.slo.max_error_rate * 100:.1f}%")
    if plan.slo.max_p95_ms is not None:
        slo_parts.append(f"p95<={plan.slo.max_p95_ms:.0f}ms")
    if plan.slo.max_p99_ms is not None:
        slo_parts.append(f"p99<={plan.slo.max_p99_ms:.0f}ms")
    if plan.slo.max_ttft_p95_ms is not None:
        slo_parts.append(f"ttft_p95<={plan.slo.max_ttft_p95_ms:.0f}ms")
    if plan.slo.min_rps is not None:
        slo_parts.append(f"rps>={plan.slo.min_rps:.1f}")
    table.add_row("SLO Gates", ", ".join(slo_parts) or "defaults")
    table.add_row("Output Dir", plan.reporting.output_dir)
    console.print(table)


def _render_run_summary(
    console: Console,
    summary: RunSummary,
    report_paths: list[str],
) -> None:
    kpi = Table(title=f"Run Summary: {summary.name} ({summary.run_id})", header_style="bold cyan")
    kpi.add_column("KPI", style="bold")
    kpi.add_column("Value", justify="right")

    kpi.add_row("Target", f"{summary.target_kind} ({summary.target_url})")
    kpi.add_row("Load", f"{summary.load_model} / {summary.load_shape}")
    kpi.add_row("Duration", f"{summary.duration_seconds:.2f} s")
    kpi.add_row("Peak VUs", str(summary.peak_vus))
    kpi.add_row("Total Requests", str(summary.total_requests))
    kpi.add_row("Successes / Errors", f"{summary.total_successes} / {summary.total_errors}")
    kpi.add_row("Error Rate", f"{summary.error_rate * 100:.2f}%")
    kpi.add_row("Overall RPS", f"{summary.overall_rps:.2f}")
    kpi.add_row(
        "Latency (P50 / P95 / P99 / Max)",
        (
            f"{summary.latency.p50_ms:.1f} / {summary.latency.p95_ms:.1f} / "
            f"{summary.latency.p99_ms:.1f} / {summary.latency.max_ms:.1f} ms"
        ),
    )
    if summary.streaming_ttft is not None:
        kpi.add_row(
            "Streaming TTFT (P50 / P95)",
            f"{summary.streaming_ttft.p50_ms:.1f} / {summary.streaming_ttft.p95_ms:.1f} ms",
        )
    if summary.avg_tokens_per_second is not None:
        kpi.add_row("Avg Token Throughput", f"{summary.avg_tokens_per_second:.1f} tok/s")
    if summary.correlation is not None:
        corr = summary.correlation
        kpi.add_row(
            "White-Box Correlation",
            (
                f"{corr.matched_requests}/{corr.total_chat_requests} "
                f"({corr.match_rate * 100:.1f}%), bottleneck={corr.primary_bottleneck}"
            ),
        )
    loop_meta = summary.metadata.get("loop_monitor")
    if isinstance(loop_meta, dict) and loop_meta.get("samples"):
        rss_txt = (
            f", RSS={loop_meta['rss_mb_peak']:.1f}MB"
            if loop_meta.get("rss_mb_peak") is not None
            else ""
        )
        sat_txt = " [SATURATED]" if loop_meta.get("generator_saturated") else ""
        kpi.add_row(
            "Generator Loop Lag (P95 / Max)",
            (
                f"{float(loop_meta.get('p95_lag_ms', 0.0)):.1f} / "
                f"{float(loop_meta.get('max_lag_ms', 0.0)):.1f} ms{rss_txt}{sat_txt}"
            ),
        )
    diag_meta = summary.metadata.get("diagnostics")
    if isinstance(diag_meta, dict) and "health_score" in diag_meta:
        cap = diag_meta.get("capacity") or {}
        tail_ratio = float(cap.get("tail_amplification_ratio", 0.0))
        safe_rps = cap.get("estimated_safe_rps")
        safe_txt = f", safe_rps={safe_rps:.2f}" if isinstance(safe_rps, (int, float)) else ""
        kpi.add_row(
            "Diagnostic Score & Tail Ratio",
            (
                f"{diag_meta['health_score']}/100 (Grade {diag_meta.get('grade', '?')}), "
                f"P99/P50={tail_ratio:.2f}x{safe_txt}"
            ),
        )
    console.print(kpi)

    if summary.slo_checks:
        slo_table = Table(title="SLO Evaluation", header_style="bold magenta")
        slo_table.add_column("Gate", style="bold")
        slo_table.add_column("Metric")
        slo_table.add_column("Actual", justify="right")
        slo_table.add_column("Threshold", justify="right")
        slo_table.add_column("Result", justify="center")
        for check in summary.slo_checks:
            actual_txt = "-" if check.actual is None else f"{check.actual:.4g}"
            status_txt = "[green]PASS[/green]" if check.passed else "[red]FAIL[/red]"
            slo_table.add_row(
                check.name,
                check.metric,
                actual_txt,
                f"{check.comparator} {check.threshold:.4g}",
                status_txt,
            )
        console.print(slo_table)

    verdict_style = "green" if summary.slo_passed else "red"
    verdict_label = "SLO PASSED" if summary.slo_passed else "SLO FAILED"
    lines = [f"[bold {verdict_style}]{verdict_label}[/bold {verdict_style}]"]
    if report_paths:
        lines.append("Generated reports:")
        lines.extend(f"  - {path}" for path in report_paths)
    console.print(Panel("\n".join(lines), title="Verdict & Artifacts", border_style=verdict_style))


def _render_comparison(console: Console, report: ComparisonReport) -> None:
    verdict_color = {
        "improved": "green",
        "regressed": "red",
        "neutral": "yellow",
    }.get(report.verdict, "cyan")

    console.print(
        Panel(
            f"Baseline:  {report.baseline_name} ({report.baseline_run_id})\n"
            f"Candidate: {report.candidate_name} ({report.candidate_run_id})\n"
            f"Verdict:   [bold {verdict_color}]{report.verdict.upper()}[/bold {verdict_color}]",
            title="A/B Benchmark Comparison",
            border_style=verdict_color,
        )
    )

    table = Table(title="Metric Deltas", header_style="bold cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Abs Delta", justify="right")
    table.add_column("% Delta", justify="right")
    table.add_column("Status", justify="center")

    for delta in report.deltas:
        base_str = "-" if delta.baseline is None else f"{delta.baseline:.3f}"
        cand_str = "-" if delta.candidate is None else f"{delta.candidate:.3f}"
        abs_str = "-" if delta.abs_delta is None else f"{delta.abs_delta:+.3f}"
        pct_str = "-" if delta.pct_delta is None else f"{delta.pct_delta:+.2f}%"
        if delta.improved is True:
            status = "[green]IMPROVED[/green]"
        elif delta.improved is False:
            status = "[red]REGRESSED[/red]"
        else:
            status = "[yellow]NEUTRAL[/yellow]"
        table.add_row(delta.metric, base_str, cand_str, abs_str, pct_str, status)
    console.print(table)


@app.command("run")
def run(
    plan: Annotated[Path, typer.Argument(help="Path to YAML/JSON stress test plan.")],
    url: Annotated[str | None, typer.Option("--url", help="Override target base URL.")] = None,
    vus: Annotated[
        int | None,
        typer.Option("--vus", min=1, help="Override virtual user count (closed_vu)."),
    ] = None,
    rps: Annotated[
        float | None,
        typer.Option("--rps", min=0.01, help="Override target RPS (open_rps)."),
    ] = None,
    duration: Annotated[
        float | None,
        typer.Option("--duration", min=0.1, help="Override duration in seconds."),
    ] = None,
    shape: Annotated[
        str | None,
        typer.Option("--shape", help="Override load shape (constant|ramp|step|spike|soak)."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", help="Override load model (closed_vu|open_rps) or LLM model."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", help="Override report output directory."),
    ] = None,
    log_dir: Annotated[
        Path | None,
        typer.Option("--log-dir", help="Override OrderAgent log directory for correlation."),
    ] = None,
    credentials_file: Annotated[
        Path | None,
        typer.Option(
            "--credentials-file",
            help="Override OrderAgent credentials JSON file (replaces inline preset users).",
        ),
    ] = None,
    fail_on_slo: Annotated[
        bool,
        typer.Option(
            "--fail-on-slo/--no-fail-on-slo",
            help="Exit with code 2 if SLO checks fail.",
        ),
    ] = True,
    no_progress: Annotated[
        bool,
        typer.Option("--no-progress", help="Disable live Rich progress dashboard."),
    ] = False,
) -> None:
    """Execute a declarative stress test plan and generate telemetry reports."""
    console = _get_console()
    try:
        loaded_plan = load_plan(plan)
        effective_plan = apply_cli_overrides(
            loaded_plan,
            url=url,
            vus=vus,
            rps=rps,
            duration=duration,
            shape=shape,
            model=model,
            output_dir=output_dir,
            log_dir=log_dir,
            credentials_file=credentials_file,
        )
    except (FileNotFoundError, OSError, ValueError, ValidationError) as exc:
        console.print(Panel(str(exc), title="Invalid Stress Plan", border_style="red"))
        raise typer.Exit(code=1) from exc

    # Lazy imports so sibling feature branches merge cleanly and standalone CLI commands stay light.
    from agentstress.analyzer import analyze_run, export_perfetto_trace
    from agentstress.engine import StressRunner
    from agentstress.reporting import write_all_reports
    from agentstress.scenarios import get_scenario_registry
    from agentstress.system_monitor import EventLoopMonitor

    async def _execute() -> tuple[RunSummary, list[RequestRecord]]:
        if effective_plan.target.kind == "orderagent":
            preflight = await probe_target_health(
                effective_plan.target.base_url,
                timeout=min(effective_plan.target.connect_timeout_seconds, 10.0),
                verify_tls=effective_plan.target.verify_tls,
            )
            if preflight["ok"]:
                console.print(
                    f"[green]Pre-flight health OK[/green] ({preflight['url']}, "
                    f"{preflight['latency_ms']} ms)"
                )
            else:
                console.print(
                    f"[yellow]Pre-flight health warning[/yellow] ({preflight['url']}: "
                    f"{preflight['error']})"
                )

        async def _health_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return await probe_target_health(
                effective_plan.target.base_url,
                timeout=min(effective_plan.target.connect_timeout_seconds, 10.0),
                verify_tls=effective_plan.target.verify_tls,
            )

        registry = get_scenario_registry()
        health_cb = _health_probe if effective_plan.target.kind == "orderagent" else None
        loop_monitor = EventLoopMonitor(interval_seconds=0.05)

        await loop_monitor.start()
        try:
            if no_progress:
                runner = StressRunner(
                    effective_plan,
                    registry,
                    on_progress=None,
                    health_probe=health_cb,
                )
                raw_result = await runner.run()
            else:
                with Live(
                    _build_progress_table(effective_plan, {}),
                    console=console,
                    refresh_per_second=4,
                ) as live:

                    def _on_progress(snapshot: Any) -> None:
                        live.update(_build_progress_table(effective_plan, snapshot))

                    runner = StressRunner(
                        effective_plan,
                        registry,
                        on_progress=_on_progress,
                        health_probe=health_cb,
                    )
                    raw_result = await runner.run()
        finally:
            loop_snapshot = await loop_monitor.stop()

        summary, records = _unpack_run_result(raw_result, runner)
        summary.metadata["loop_monitor"] = loop_snapshot.model_dump(mode="json")

        if (
            effective_plan.target.kind == "orderagent"
            and effective_plan.reporting.correlate_orderagent_logs
        ):
            target_log_dir = effective_plan.target.orderagent_log_dir
            recent_decisions = summary.metadata.get("recent_decisions")
            if not recent_decisions and effective_plan.target.admin is not None:
                recent_decisions = await _fetch_admin_recent_decisions(effective_plan)
            if target_log_dir or recent_decisions:
                from agentstress.correlator import correlate_orderagent_logs

                breakdown = await _invoke_correlator(
                    correlate_orderagent_logs,
                    summary=summary,
                    records=records,
                    log_dir=target_log_dir,
                    recent_decisions=(
                        recent_decisions if isinstance(recent_decisions, list) else None
                    ),
                )
                if breakdown is not None:
                    summary.correlation = breakdown

        insights = analyze_run(summary, records)
        summary.metadata["diagnostics"] = insights.model_dump(mode="json")
        return summary, records

    summary, records = asyncio.run(_execute())
    report_paths = _invoke_write_reports(
        write_all_reports,
        summary=summary,
        records=records,
        plan=effective_plan,
    )
    run_artifact_dir = Path(effective_plan.reporting.output_dir) / summary.run_id
    run_artifact_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(summary.metadata.get("diagnostics"), dict):
        import json as _json

        diag_path = run_artifact_dir / "diagnostics.json"
        diag_path.write_text(
            _json.dumps(summary.metadata["diagnostics"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        report_paths.append(str(diag_path))
    trace_path = export_perfetto_trace(summary, records, run_artifact_dir / "trace.json")
    report_paths.append(str(trace_path))
    _render_run_summary(console, summary, report_paths)

    if fail_on_slo and not summary.slo_passed:
        raise typer.Exit(code=2)


@app.command("compare")
def compare(
    baseline_json: Annotated[Path, typer.Argument(help="Path to baseline RunSummary JSON file.")],
    candidate_json: Annotated[Path, typer.Argument(help="Path to candidate RunSummary JSON file.")],
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional path to write Markdown comparison report."),
    ] = None,
) -> None:
    """Compare two benchmark RunSummary JSON files and render metric deltas."""
    console = _get_console()
    try:
        base = RunSummary.model_validate_json(baseline_json.read_text(encoding="utf-8"))
        cand = RunSummary.model_validate_json(candidate_json.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValidationError, ValueError) as exc:
        console.print(Panel(str(exc), title="Failed to Load Run Summaries", border_style="red"))
        raise typer.Exit(code=1) from exc

    from agentstress.metrics import compare_runs
    from agentstress.reporting import render_comparison_markdown

    report: ComparisonReport = compare_runs(base, cand)
    _render_comparison(console, report)

    if out is not None:
        sig = inspect.signature(render_comparison_markdown)
        if len(sig.parameters) >= 3:
            markdown_text = render_comparison_markdown(report, base, cand)
        else:
            markdown_text = render_comparison_markdown(report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown_text, encoding="utf-8")
        console.print(f"[green]Saved Markdown comparison report:[/green] {out}")


@app.command("mock-server")
def mock_server(
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="Bind TCP port.")] = 8099,
    latency_ms: Annotated[
        float,
        typer.Option("--latency-ms", min=0.0, help="Base simulated latency in ms."),
    ] = 25.0,
    jitter_ms: Annotated[
        float,
        typer.Option("--jitter-ms", min=0.0, help="Latency +/- jitter in ms."),
    ] = 15.0,
    fault_rate: Annotated[
        float,
        typer.Option("--fault-rate", min=0.0, max=1.0, help="Probability of HTTP 502 injection."),
    ] = 0.0,
    rate_limit_rate: Annotated[
        float,
        typer.Option(
            "--rate-limit-rate",
            min=0.0,
            max=1.0,
            help="Probability of HTTP 429 injection.",
        ),
    ] = 0.0,
    log_dir: Annotated[
        str | None,
        typer.Option(
            "--log-dir",
            help="Optional directory to write sanitized OrderAgent JSON logs.",
        ),
    ] = None,
) -> None:
    """Start the dual-mode built-in mock server (OrderAgent + OpenAI LLM Gateway)."""
    console = _get_console()
    cfg = MockServerConfig(
        base_latency_ms=latency_ms,
        jitter_ms=jitter_ms,
        fault_rate=fault_rate,
        rate_limit_rate=rate_limit_rate,
        log_dir=log_dir,
    )
    console.print(
        Panel(
            f"Listening on: http://{host}:{port}\n"
            f"OrderAgent:   /api/health, /api/catalog, /api/session, /api/login, /api/chat\n"
            f"Admin API:    /api/admin/session, /api/admin/login, /api/admin/evolution/overview\n"
            f"LLM Gateway:  /v1/chat/completions (SSE streaming & JSON)\n"
            f"Simulation:   base={latency_ms}ms, jitter=+/-{jitter_ms}ms, "
            f"fault_502={fault_rate}, rate_limit_429={rate_limit_rate}\n"
            f"Log dir:      {log_dir or 'disabled'}",
            title="agentStress Mock Target Server",
            border_style="cyan",
        )
    )
    uvicorn.run(create_mock_app(cfg), host=host, port=port)


@app.command("validate")
def validate(
    plan: Annotated[Path, typer.Argument(help="Path to YAML/JSON stress test plan.")],
) -> None:
    """Validate a stress test YAML/JSON plan and display a structured summary."""
    console = _get_console()
    try:
        cfg = load_plan(plan)
        from agentstress.scenarios import get_scenario_registry

        known = get_scenario_registry()
        unknown = [s.name for s in cfg.scenarios if s.name not in known]
        if unknown:
            raise ValueError(
                f"Unknown scenario(s): {', '.join(unknown)}. "
                f"Available: {', '.join(sorted(known))}"
            )
    except (FileNotFoundError, OSError, ValueError, ValidationError) as exc:
        console.print(Panel(str(exc), title="Plan Validation Failed", border_style="red"))
        raise typer.Exit(code=1) from exc

    _render_plan_table(console, cfg, plan)
    console.print("[bold green]Plan is valid.[/bold green]")


@app.command("presets")
def presets(
    directory: Annotated[
        Path,
        typer.Option("--dir", help="Directory containing preset YAML plans."),
    ] = Path("presets"),
) -> None:
    """List available stress test YAML presets in a formatted table."""
    console = _get_console()
    if not directory.exists() or not directory.is_dir():
        console.print(
            Panel(
                f"Preset directory not found: {directory}",
                title="Presets Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    files = sorted(
        list(directory.glob("*.yaml")) + list(directory.glob("*.yml")),
        key=lambda p: p.name,
    )
    table = Table(title=f"Stress Test Presets ({directory})", header_style="bold cyan")
    table.add_column("File", style="bold", no_wrap=True)
    table.add_column("Target", no_wrap=True)
    table.add_column("Load")
    table.add_column("Scenarios")
    table.add_column("Status", justify="center", no_wrap=True)

    for path in files:
        try:
            cfg = load_plan(path)
            load_unit = (
                f"{cfg.load.vus}vu"
                if cfg.load.model == "closed_vu"
                else f"{cfg.load.rps:g}rps"
            )
            load_spec = (
                f"{cfg.load.model}/{cfg.load.shape} "
                f"({load_unit}, {cfg.load.duration_seconds:g}s)"
            )
            scenarios_txt = ", ".join(s.name for s in cfg.scenarios)
            table.add_row(
                path.name,
                cfg.target.kind,
                load_spec,
                scenarios_txt,
                "[green]VALID[/green]",
            )
        except Exception as exc:
            table.add_row(
                path.name,
                "-",
                "-",
                str(exc)[:60],
                "[red]INVALID[/red]",
            )

    console.print(table)
    if not files:
        console.print(f"[yellow]No YAML preset files found in {directory}.[/yellow]")


@app.command("doctor")
def doctor(
    url: Annotated[
        str,
        typer.Option("--url", help="Target server base URL."),
    ] = "http://127.0.0.1:8000",
    timeout: Annotated[
        float,
        typer.Option("--timeout", min=0.1, help="Health probe timeout in seconds."),
    ] = 5.0,
) -> None:
    """Check target `/api/health` readiness and print a diagnostics table."""
    console = _get_console()
    result = asyncio.run(probe_target_health(url, timeout=timeout))

    table = Table(title="Target Readiness Check (Doctor)", header_style="bold cyan")
    table.add_column("Check", style="bold")
    table.add_column("Value")

    table.add_row("Target URL", url)
    table.add_row("Health Endpoint", str(result["url"]))
    table.add_row(
        "HTTP Status",
        str(result["status_code"]) if result["status_code"] is not None else "UNREACHABLE",
    )
    table.add_row("Latency", f"{result['latency_ms']} ms")
    status_badge = "[green]READY[/green]" if result["ok"] else "[red]NOT READY[/red]"
    table.add_row("Readiness", status_badge)

    payload = result.get("payload") or {}
    for key in (
        "status",
        "storage",
        "catalog_loaded",
        "model_configured",
        "rag_mode",
        "single_instance",
    ):
        if key in payload:
            table.add_row(key, str(payload[key]))

    if result.get("error"):
        table.add_row("Error", f"[red]{result['error']}[/red]")

    console.print(table)
    if not result["ok"]:
        raise typer.Exit(code=1)
