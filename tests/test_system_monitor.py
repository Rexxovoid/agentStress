"""Tests for client self-observability monitor and DevOps/CI/Docker manifests."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
import yaml

from agentstress.system_monitor import (
    EventLoopMonitor,
    LoopMonitorSnapshot,
    _percentile,
    _read_proc_status_rss_mb,
    get_process_rss_mb,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_get_process_rss_mb_returns_positive_float() -> None:
    rss_mb = get_process_rss_mb()
    assert isinstance(rss_mb, float)
    assert 0.0 < rss_mb < 100_000.0


def test_read_proc_status_rss_mb_parses_linux_procfs(tmp_path: Path) -> None:
    proc_file = tmp_path / "status"
    proc_file.write_text(
        "Name:\tpython3\nVmPeak:\t  200000 kB\nVmRSS:\t  123456 kB\nThreads:\t2\n",
        encoding="utf-8",
    )
    rss_mb = _read_proc_status_rss_mb(proc_file)
    assert rss_mb == pytest.approx(123456 / 1024.0, abs=0.002)

    assert _read_proc_status_rss_mb(tmp_path / "does_not_exist") is None

    malformed = tmp_path / "malformed_status"
    malformed.write_text("VmRSS:\tnot-a-number kB\n", encoding="utf-8")
    assert _read_proc_status_rss_mb(malformed) is None


def test_percentile_calculation() -> None:
    assert _percentile([], 95.0) == 0.0
    assert _percentile([12.5], 95.0) == 12.5
    assert _percentile([1.0, 2.0, 3.0, 100.0], 95.0) == pytest.approx(85.45)


def test_event_loop_monitor_rejects_non_positive_config() -> None:
    with pytest.raises(ValueError, match="interval_seconds"):
        EventLoopMonitor(interval_seconds=0.0)
    with pytest.raises(ValueError, match="interval_seconds"):
        EventLoopMonitor(interval_seconds=-0.05)
    with pytest.raises(ValueError, match="thresholds"):
        EventLoopMonitor(interval_seconds=0.05, p95_threshold_ms=0.0)


async def test_event_loop_monitor_idle_start_stop() -> None:
    monitor = EventLoopMonitor(interval_seconds=0.02)
    assert not monitor.is_running

    await monitor.start()
    assert monitor.is_running
    # Calling start() while already running is a safe no-op.
    await monitor.start()

    await asyncio.sleep(0.14)
    snapshot = await monitor.stop()

    assert not monitor.is_running
    assert isinstance(snapshot, LoopMonitorSnapshot)
    assert snapshot.samples >= 2
    assert snapshot.mean_lag_ms >= 0.0
    assert snapshot.p95_lag_ms >= 0.0
    assert snapshot.max_lag_ms >= snapshot.mean_lag_ms
    assert snapshot.p95_lag_ms <= 50.0
    assert snapshot.generator_saturated is False
    assert snapshot.rss_mb_latest is not None and snapshot.rss_mb_latest > 0.0
    assert snapshot.rss_mb_peak is not None
    assert snapshot.rss_mb_peak >= snapshot.rss_mb_latest
    assert monitor.last_snapshot == snapshot

    # Second stop() returns the exact finalized snapshot idempotently.
    snapshot_again = await monitor.stop()
    assert snapshot_again == snapshot


async def test_event_loop_monitor_cleans_up_on_exception() -> None:
    monitor = EventLoopMonitor(interval_seconds=0.02)
    with pytest.raises(RuntimeError, match="boom"):
        async with monitor:
            await asyncio.sleep(0.03)
            raise RuntimeError("boom")

    assert not monitor.is_running
    assert monitor.last_snapshot is not None
    assert monitor.last_snapshot.samples >= 1


def test_get_process_rss_mb_posix_fallback_and_safe_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agentstress.system_monitor as sm

    monkeypatch.setattr(sm.sys, "platform", "linux")
    monkeypatch.setattr(sm, "_read_proc_status_rss_mb", lambda: 42.5)
    monkeypatch.setattr(sm, "_read_rusage_rss_mb", lambda: 99.0)
    assert get_process_rss_mb() == 42.5

    monkeypatch.setattr(sm, "_read_proc_status_rss_mb", lambda: None)
    assert get_process_rss_mb() == 99.0

    monkeypatch.setattr(sm, "_read_rusage_rss_mb", lambda: None)
    assert get_process_rss_mb() is None


async def test_event_loop_monitor_detects_artificial_stall() -> None:
    async with EventLoopMonitor(interval_seconds=0.02) as monitor:
        await asyncio.sleep(0.05)
        # Intentionally block the event loop thread to simulate CPU/sync starvation.
        time.sleep(0.08)
        await asyncio.sleep(0.04)

    snapshot = monitor.snapshot()
    assert monitor.last_snapshot == snapshot
    assert snapshot.samples >= 2
    assert snapshot.max_lag_ms >= 45.0


async def test_event_loop_monitor_detects_stall_and_saturation_on_immediate_stop() -> None:
    async with EventLoopMonitor(interval_seconds=0.015) as monitor:
        time.sleep(0.08)

    snapshot = monitor.snapshot()
    assert snapshot.samples >= 1
    assert snapshot.max_lag_ms >= 50.0
    assert snapshot.p95_lag_ms > 50.0
    assert snapshot.generator_saturated is True


def test_loop_monitor_snapshot_saturation_thresholds_and_roundtrip() -> None:
    monitor = EventLoopMonitor(interval_seconds=0.05)
    monitor._lags_ms = [1.0, 2.0, 3.0, 210.0]
    snap_max_saturated = monitor._build_snapshot()
    assert snap_max_saturated.max_lag_ms == 210.0
    assert snap_max_saturated.generator_saturated is True

    monitor._lags_ms = [1.0, 2.0, 3.0, 4.0]
    snap_healthy = monitor._build_snapshot()
    assert snap_healthy.generator_saturated is False

    encoded = snap_max_saturated.model_dump_json()
    decoded = LoopMonitorSnapshot.model_validate_json(encoded)
    assert decoded == snap_max_saturated


def test_ci_workflow_yaml_is_valid() -> None:
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), f"Missing CI workflow at {ci_path}"

    workflow = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)

    # PyYAML 1.1 parses unquoted 'on:' as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict)
    assert "main" in triggers["push"]["branches"]
    assert "feat/**" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]

    jobs = workflow["jobs"]
    assert isinstance(jobs, dict) and len(jobs) >= 1

    ci_job = next(iter(jobs.values()))
    assert ci_job["runs-on"] == "ubuntu-latest"

    steps = ci_job["steps"]
    uses_values = [step.get("uses", "") for step in steps]
    run_scripts = "\n".join(step.get("run", "") for step in steps)

    assert any(u.startswith("actions/checkout@v4") for u in uses_values)
    assert any(u.startswith("astral-sh/setup-uv@v5") for u in uses_values)
    assert any(u.startswith("actions/upload-artifact@v4") for u in uses_values)

    uv_step = next(step for step in steps if step.get("uses", "").startswith("astral-sh/setup-uv"))
    assert str(uv_step.get("with", {}).get("python-version")) == "3.12"

    assert "uv sync --locked" in run_scripts
    assert "uv run ruff check src tests" in run_scripts
    assert "uv run pytest -q" in run_scripts
    assert "uv run agentstress mock-server --port 8099" in run_scripts
    assert "/api/health" in run_scripts
    assert "uv run agentstress run presets/orderagent_smoke.yaml" in run_scripts
    assert "--fail-on-slo" in run_scripts
    assert "--no-progress" in run_scripts


def test_compose_yaml_is_valid() -> None:
    compose_path = REPO_ROOT / "compose.yaml"
    assert compose_path.is_file(), f"Missing compose.yaml at {compose_path}"

    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(compose, dict)

    services = compose["services"]
    assert "mock-target" in services
    assert "stress-runner" in services

    mock_target = services["mock-target"]
    mock_cmd = " ".join(str(part) for part in mock_target["command"])
    assert "agentstress mock-server --host 0.0.0.0 --port 8099" in mock_cmd
    assert "healthcheck" in mock_target

    runner = services["stress-runner"]
    assert isinstance(runner.get("profiles"), list) and len(runner["profiles"]) >= 1
    assert "./reports:/app/reports" in runner.get("volumes", [])
    assert "mock-target" in runner.get("depends_on", {})


def test_dockerfile_and_dockerignore_hygiene() -> None:
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.12-slim AS builder" in dockerfile_text
    assert "FROM python:3.12-slim AS runtime" in dockerfile_text
    assert "uv sync --locked" in dockerfile_text
    assert "COPY presets ./presets" in dockerfile_text
    assert "USER agentstress" in dockerfile_text
    assert "HEALTHCHECK" in dockerfile_text
    assert 'ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]' in dockerfile_text
    assert "run|compare|mock-server|validate|presets|doctor|-*)" in dockerfile_text

    dockerignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in {".git", ".venv", "reports", "__pycache__", ".pytest_cache"}:
        assert required in dockerignore_lines
