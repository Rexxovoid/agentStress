"""End-to-end integration tests across engine, adapters, correlator, analyzer, and CLI."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from typer.testing import CliRunner

from agentstress import cli
from agentstress.config import load_plan
from agentstress.mock_server import MockServerConfig, create_mock_app
from agentstress.models import RunSummary
from agentstress.scenarios import get_scenario_registry

PRESETS_DIR = Path(__file__).resolve().parents[1] / "presets"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _BackgroundMockServer:
    """Real uvicorn localhost server running create_mock_app in a daemon thread."""

    def __init__(self, config: MockServerConfig) -> None:
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._server = uvicorn.Server(
            uvicorn.Config(
                create_mock_app(config),
                host="127.0.0.1",
                port=self.port,
                log_level="error",
                access_log=False,
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self) -> _BackgroundMockServer:
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(f"{self.base_url}/api/health", timeout=0.5)
                if resp.status_code == 200:
                    return self
            except Exception:
                time.sleep(0.05)
        raise RuntimeError("Background mock server failed to start in time")

    def __exit__(self, *_args: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)


def test_all_presets_match_registered_scenarios() -> None:
    registry = get_scenario_registry()
    preset_files = sorted(PRESETS_DIR.glob("*.yaml"))
    assert len(preset_files) == 8
    runner = CliRunner()
    for path in preset_files:
        plan = load_plan(path)
        for scenario in plan.scenarios:
            assert scenario.name in registry, f"{path.name} references unknown '{scenario.name}'"
        res = runner.invoke(cli.app, ["validate", str(path)])
        assert res.exit_code == 0, f"validate failed for {path.name}: {res.output}"


def test_full_e2e_orderagent_cli_run_correlation_trace_and_compare(tmp_path: Path) -> None:
    log_dir = tmp_path / "oa_logs"
    reports_dir = tmp_path / "reports"
    cfg = MockServerConfig(
        base_latency_ms=5.0,
        jitter_ms=2.0,
        log_dir=str(log_dir),
    )

    with _BackgroundMockServer(cfg) as srv:
        cli_runner = CliRunner()

        # Run 1: OrderAgent smoke test with white-box log correlation
        res1 = cli_runner.invoke(
            cli.app,
            [
                "run",
                str(PRESETS_DIR / "orderagent_smoke.yaml"),
                "--url",
                srv.base_url,
                "--vus",
                "2",
                "--duration",
                "2",
                "--output-dir",
                str(reports_dir),
                "--log-dir",
                str(log_dir),
                "--no-progress",
                "--fail-on-slo",
            ],
        )
        assert res1.exit_code == 0, res1.output
        assert "SLO PASSED" in res1.output

        run_dirs = sorted(p for p in reports_dir.iterdir() if p.is_dir())
        assert len(run_dirs) == 1
        run1_dir = run_dirs[0]

        for artifact in (
            "summary.json",
            "requests.csv",
            "timeseries.csv",
            "report.md",
            "report.html",
            "diagnostics.json",
            "trace.json",
        ):
            assert (run1_dir / artifact).is_file(), f"Missing artifact: {artifact}"

        summary1 = RunSummary.model_validate_json(
            (run1_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert summary1.total_requests > 0
        assert summary1.slo_passed is True
        assert summary1.correlation is not None
        assert summary1.correlation.matched_requests > 0
        assert "loop_monitor" in summary1.metadata
        assert "diagnostics" in summary1.metadata
        assert summary1.metadata["diagnostics"]["grade"] in {"A", "B", "C", "D", "F"}

        html_text = (run1_dir / "report.html").read_text(encoding="utf-8")
        assert "<svg" in html_text
        assert "https://" not in html_text

        trace_data = json.loads((run1_dir / "trace.json").read_text(encoding="utf-8"))
        assert len(trace_data["traceEvents"]) > 0

        # Run 2: OrderAgent chaos concurrency & safety suite
        res2 = cli_runner.invoke(
            cli.app,
            [
                "run",
                str(PRESETS_DIR / "orderagent_chaos_concurrency.yaml"),
                "--url",
                srv.base_url,
                "--vus",
                "2",
                "--duration",
                "2",
                "--output-dir",
                str(reports_dir),
                "--log-dir",
                str(log_dir),
                "--no-progress",
                "--no-fail-on-slo",
            ],
        )
        assert res2.exit_code == 0, res2.output

        run_dirs = sorted(p for p in reports_dir.iterdir() if p.is_dir())
        assert len(run_dirs) == 2
        run2_dir = [d for d in run_dirs if d != run1_dir][0]
        summary2 = RunSummary.model_validate_json(
            (run2_dir / "summary.json").read_text(encoding="utf-8")
        )
        assert summary2.metadata.get("cross_user_leaks", 0) == 0
        assert summary2.total_requests > 0

        # Compare Run 1 vs Run 2 via CLI
        diff_md = tmp_path / "ab_diff.md"
        cmp_res = cli_runner.invoke(
            cli.app,
            [
                "compare",
                str(run1_dir / "summary.json"),
                str(run2_dir / "summary.json"),
                "--out",
                str(diff_md),
            ],
        )
        assert cmp_res.exit_code == 0, cmp_res.output
        assert diff_md.is_file()
        assert summary1.run_id in diff_md.read_text(encoding="utf-8")


@pytest.mark.parametrize("stream_tokens", [8])
def test_full_e2e_llm_gateway_sse_streaming_cli_run(tmp_path: Path, stream_tokens: int) -> None:
    reports_dir = tmp_path / "gw_reports"
    cfg = MockServerConfig(
        base_latency_ms=5.0,
        jitter_ms=1.0,
        stream_ttft_ms=10.0,
        stream_tokens=stream_tokens,
        stream_token_delay_ms=2.0,
    )

    with _BackgroundMockServer(cfg) as srv:
        cli_runner = CliRunner()
        res = cli_runner.invoke(
            cli.app,
            [
                "run",
                str(PRESETS_DIR / "llm_gateway_stream.yaml"),
                "--url",
                srv.base_url,
                "--rps",
                "5",
                "--duration",
                "2",
                "--output-dir",
                str(reports_dir),
                "--no-progress",
                "--fail-on-slo",
            ],
        )
        assert res.exit_code == 0, res.output
        run_dirs = [p for p in reports_dir.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        summary = RunSummary.model_validate_json(
            (run_dirs[0] / "summary.json").read_text(encoding="utf-8")
        )
        assert summary.target_kind == "llm_gateway"
        assert summary.total_requests > 0
        assert summary.streaming_ttft is not None
        assert summary.streaming_ttft.p95_ms > 0
        assert summary.avg_tokens_per_second is not None
        assert summary.avg_tokens_per_second > 0


@pytest.mark.parametrize(
    ("preset_name", "expected_kind"),
    [
        ("trilogy_local_smoke.yaml", "orderagent"),
        ("trilogy_docker_smoke.yaml", "orderagent"),
        ("trilogy_gateway_direct.yaml", "llm_gateway"),
    ],
)
def test_e2e_trilogy_presets_execute_and_pass_slo(
    tmp_path: Path,
    preset_name: str,
    expected_kind: str,
) -> None:
    reports_dir = tmp_path / preset_name.replace(".yaml", "")
    cfg = MockServerConfig(
        base_latency_ms=5.0,
        jitter_ms=1.0,
        stream_ttft_ms=10.0,
        stream_tokens=8,
        stream_token_delay_ms=2.0,
    )

    with _BackgroundMockServer(cfg) as srv:
        cli_runner = CliRunner()
        res = cli_runner.invoke(
            cli.app,
            [
                "run",
                str(PRESETS_DIR / preset_name),
                "--url",
                srv.base_url,
                "--duration",
                "1.5",
                "--output-dir",
                str(reports_dir),
                "--no-progress",
                "--fail-on-slo",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "SLO PASSED" in res.output
        run_dirs = [p for p in reports_dir.iterdir() if p.is_dir()]
        assert len(run_dirs) == 1
        summary = RunSummary.model_validate_json(
            (run_dirs[0] / "summary.json").read_text(encoding="utf-8")
        )
        assert summary.target_kind == expected_kind
        assert summary.total_requests > 0
        assert summary.slo_passed is True


async def test_orderagent_client_clears_conversation_on_reset_and_sends_csrf_on_get() -> None:
    """Real OrderAgent returns {'ok': true} from /api/reset and checks CSRF on GET routes."""
    seen_headers: list[tuple[str, str, str | None]] = []
    seen_chat_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(
            (request.method, request.url.path, request.headers.get("x-csrf-token"))
        )
        if request.url.path == "/api/session":
            return httpx.Response(
                200,
                json={
                    "authenticated": True,
                    "username": "demo_u1",
                    "csrf_token": "tok-real-csrf",
                    "conversation": {"id": "a" * 32},
                },
            )
        if request.url.path == "/api/reset":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/api/chat":
            seen_chat_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"answer": "好的", "conversation_id": "b" * 32, "request_id": "r1"},
            )
        if request.url.path == "/api/conversations":
            return httpx.Response(200, json={"items": [], "has_more": False})
        return httpx.Response(404)

    from agentstress.adapters import OrderAgentClient

    async with OrderAgentClient(
        "http://127.0.0.1:8000", transport=httpx.MockTransport(handler)
    ) as client:
        await client.fetch_session("run-1", 0, 0, "test")
        assert client.conversation_id == "a" * 32
        await client.reset("run-1", 0, 1, "test")
        assert client.conversation_id is None
        rec_chat, _ = await client.chat("run-1", 0, 1, "test", "我的耳机没声音了")
        assert rec_chat.success
        assert "conversation_id" not in seen_chat_bodies[0]
        assert client.conversation_id == "b" * 32
        await client.list_conversations("run-1", 0, 1, "test")
        get_conv = [h for h in seen_headers if h[1] == "/api/conversations"][0]
        assert get_conv[2] == "tok-real-csrf"
