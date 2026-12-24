"""Comprehensive unit and integration tests for mock_server, CLI commands, and YAML presets."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from agentstress import cli
from agentstress.config import StressPlanConfig, load_plan
from agentstress.mock_server import (
    ADMIN_SESSION_COOKIE,
    CSRF_HEADER_NAME,
    REQUEST_ID_HEADER,
    SAFETY_PREFIX,
    USER_SESSION_COOKIE,
    MockServerConfig,
    create_mock_app,
)
from agentstress.models import (
    ComparisonReport,
    CorrelatedBreakdown,
    LatencyStats,
    MetricDelta,
    RequestRecord,
    RunSummary,
    SLOCheckResult,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRESETS_DIR = REPO_ROOT / "presets"
EXPECTED_PRESETS = (
    "orderagent_smoke.yaml",
    "orderagent_step_breakpoint.yaml",
    "orderagent_chaos_concurrency.yaml",
    "orderagent_mixed_enterprise.yaml",
    "llm_gateway_stream.yaml",
    "trilogy_local_smoke.yaml",
    "trilogy_gateway_direct.yaml",
    "trilogy_docker_smoke.yaml",
)


async def _login_user(
    client: httpx.AsyncClient,
    username: str = "demo_user1",
    password: str = "demo-pass-1",
) -> tuple[str, dict[str, Any]]:
    sess_resp = await client.get("/api/session")
    assert sess_resp.status_code == 200
    initial_csrf = sess_resp.json()["csrf_token"]
    login_resp = await client.post(
        "/api/login",
        json={"username": username, "password": password},
        headers={CSRF_HEADER_NAME: initial_csrf},
    )
    assert login_resp.status_code == 200
    data = login_resp.json()
    return data["csrf_token"], data


async def _login_admin(
    client: httpx.AsyncClient,
    username: str = "admin",
    password: str = "admin-pass-123",
) -> tuple[str, dict[str, Any]]:
    sess_resp = await client.get("/api/admin/session")
    assert sess_resp.status_code == 200
    initial_csrf = sess_resp.json()["csrf_token"]
    login_resp = await client.post(
        "/api/admin/login",
        json={"username": username, "password": password},
        headers={CSRF_HEADER_NAME: initial_csrf},
    )
    assert login_resp.status_code == 200
    data = login_resp.json()
    return data["csrf_token"], data


# ----------------------------------------------------------------------
# Mock OrderAgent Tests
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mock_health_and_catalog() -> None:
    app = create_mock_app(MockServerConfig(base_latency_ms=0.0, jitter_ms=0.0))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock.local",
    ) as client:
        health = await client.get("/api/health")
        assert health.status_code == 200
        assert health.headers.get(REQUEST_ID_HEADER)
        assert health.json() == {
            "status": "ok",
            "storage": "ok",
            "catalog_loaded": True,
            "model_configured": True,
            "rag_mode": "mock",
            "single_instance": True,
        }

        catalog = await client.get("/api/catalog")
        assert catalog.status_code == 200
        body = catalog.json()
        assert body["total"] >= 6
        categories = {item["category"] for item in body["items"]}
        assert {"headphones", "mice", "keyboards"}.issubset(categories)

        filtered = await client.get("/api/catalog", params={"category": "headphones"})
        assert filtered.status_code == 200
        assert all(it["category"] == "headphones" for it in filtered.json()["items"])


@pytest.mark.asyncio
async def test_mock_orderagent_csrf_login_rotation_and_logout() -> None:
    app = create_mock_app(MockServerConfig(base_latency_ms=0.0, jitter_ms=0.0))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock.local",
    ) as client:
        # Step 1: Anonymous session cookie + initial CSRF
        sess_resp = await client.get("/api/session")
        assert sess_resp.status_code == 200
        sess_data = sess_resp.json()
        assert sess_data["authenticated"] is False
        assert sess_data["username"] is None
        assert "conversation" in sess_data
        old_csrf = sess_data["csrf_token"]
        old_cookie = client.cookies.get(USER_SESSION_COOKIE)
        assert old_cookie is not None

        # Missing / invalid CSRF must fail with 403
        bad_csrf = await client.post(
            "/api/login",
            json={"username": "demo_user1", "password": "demo-pass-1"},
            headers={CSRF_HEADER_NAME: "wrong-csrf"},
        )
        assert bad_csrf.status_code == 403

        # Wrong password must fail with 401
        bad_pw = await client.post(
            "/api/login",
            json={"username": "demo_user1", "password": "bad-password"},
            headers={CSRF_HEADER_NAME: old_csrf},
        )
        assert bad_pw.status_code == 401

        # Step 2: Valid login rotates BOTH session cookie AND CSRF token
        login_resp = await client.post(
            "/api/login",
            json={"username": "demo_user1", "password": "demo-pass-1"},
            headers={CSRF_HEADER_NAME: old_csrf},
        )
        assert login_resp.status_code == 200
        login_data = login_resp.json()
        new_csrf = login_data["csrf_token"]
        new_cookie = client.cookies.get(USER_SESSION_COOKIE)
        assert login_data["authenticated"] is True
        assert login_data["username"] == "demo_user1"
        assert new_csrf != old_csrf
        assert new_cookie != old_cookie

        # Step 3: Old CSRF rejected on chat, rotated CSRF accepted
        stale_chat = await client.post(
            "/api/chat",
            json={"message": "我这蓝牙耳机左耳突然没声音了咋办"},
            headers={CSRF_HEADER_NAME: old_csrf},
        )
        assert stale_chat.status_code == 403

        ok_chat = await client.post(
            "/api/chat",
            json={"message": "我这蓝牙耳机左耳突然没声音了咋办"},
            headers={CSRF_HEADER_NAME: new_csrf},
        )
        assert ok_chat.status_code == 200
        assert ok_chat.headers.get(REQUEST_ID_HEADER)
        assert ok_chat.json()["reply"]

        # Logout deletes session
        logout_resp = await client.post("/api/logout", headers={CSRF_HEADER_NAME: new_csrf})
        assert logout_resp.status_code == 200
        assert logout_resp.json()["authenticated"] is False

        after_logout = await client.post(
            "/api/chat",
            json={"message": "还在吗"},
            headers={CSRF_HEADER_NAME: new_csrf},
        )
        assert after_logout.status_code == 401


@pytest.mark.asyncio
async def test_mock_chat_concurrent_lock_contention_409() -> None:
    app = create_mock_app(MockServerConfig(base_latency_ms=120.0, jitter_ms=0.0))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock.local",
    ) as client:
        csrf, _ = await _login_user(client)

        resp1, resp2 = await asyncio.gather(
            client.post(
                "/api/chat",
                json={"message": "我这蓝牙耳机左耳突然没声音了咋办"},
                headers={CSRF_HEADER_NAME: csrf},
            ),
            client.post(
                "/api/chat",
                json={"message": "我这无线鼠标滚轮老是回滚咋整"},
                headers={CSRF_HEADER_NAME: csrf},
            ),
        )
        statuses = sorted([resp1.status_code, resp2.status_code])
        assert statuses == [200, 409]

        conflict_resp = resp1 if resp1.status_code == 409 else resp2
        assert conflict_resp.headers.get(REQUEST_ID_HEADER)
        assert conflict_resp.json()["error_code"] == "session_busy"


@pytest.mark.asyncio
async def test_mock_chat_message_id_idempotency_and_safety_and_isolation() -> None:
    app = create_mock_app(MockServerConfig(base_latency_ms=0.0, jitter_ms=0.0))
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://mock.local",
        ) as client1,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://mock.local",
        ) as client2,
    ):
        csrf1, login1 = await _login_user(client1, "demo_user1", "demo-pass-1")
        csrf2, _ = await _login_user(client2, "demo_user2", "demo-pass-2")
        conv1_key = login1["conversation_id"]

        # First send with message_id
        first = await client1.post(
            "/api/chat",
            json={
                "message": "刚买的机械键盘空格键按下去回弹慢咋办",
                "message_id": "msg-idem-001",
            },
            headers={CSRF_HEADER_NAME: csrf1},
        )
        assert first.status_code == 200
        assert first.json()["idempotent_replay"] is False

        # Same message_id + same text -> 200 replay
        replay = await client1.post(
            "/api/chat",
            json={
                "message": "刚买的机械键盘空格键按下去回弹慢咋办",
                "message_id": "msg-idem-001",
            },
            headers={CSRF_HEADER_NAME: csrf1},
        )
        assert replay.status_code == 200
        assert replay.json()["idempotent_replay"] is True
        assert replay.json()["reply"] == first.json()["reply"]

        # Same message_id + different text -> 409 conflict
        conflict = await client1.post(
            "/api/chat",
            json={
                "message": "帮我查一下订单 ORD-2026-1001 发货了没有",
                "message_id": "msg-idem-001",
            },
            headers={CSRF_HEADER_NAME: csrf1},
        )
        assert conflict.status_code == 409
        assert conflict.json()["error_code"] == "message_id_conflict"

        # Thermal safety keyword -> safety reminder prefix + fast handoff
        safety = await client1.post(
            "/api/chat",
            json={"message": "这蓝牙耳机充着电突然特别烫手还冒烟，吓死人了咋办"},
            headers={CSRF_HEADER_NAME: csrf1},
        )
        assert safety.status_code == 200
        safety_body = safety.json()
        assert safety_body["reply"].startswith(SAFETY_PREFIX)
        assert safety_body["safety_triggered"] is True
        assert safety_body["handoff"] is True

        # Cross-user order ownership check: user1 asks for user2's order
        cross_order = await client1.post(
            "/api/chat",
            json={"message": "帮我查一下订单 ORD-2026-2001 到哪儿了"},
            headers={CSRF_HEADER_NAME: csrf1},
        )
        assert cross_order.status_code == 200
        assert cross_order.json()["decision_scope"] == "order_ownership_denied"

        # Conversation list & cross-user conversation detail isolation
        convs1 = await client1.get("/api/conversations")
        assert convs1.status_code == 200
        assert any(c["conversation_key"] == conv1_key for c in convs1.json()["conversations"])

        detail1 = await client1.get(f"/api/conversations/{conv1_key}")
        assert detail1.status_code == 200
        assert len(detail1.json()["messages"]) >= 2

        # User 2 must NOT see user 1's conversation
        cross_detail = await client2.get(f"/api/conversations/{conv1_key}")
        assert cross_detail.status_code == 404

        # Reset creates a brand-new conversation key
        reset_resp = await client1.post("/api/reset", headers={CSRF_HEADER_NAME: csrf1})
        assert reset_resp.status_code == 200
        assert reset_resp.json()["conversation_key"] != conv1_key

        # Make sure user 2 still works cleanly
        user2_chat = await client2.post(
            "/api/chat",
            json={"message": "帮我查查我的订单 ORD-2026-2001"},
            headers={CSRF_HEADER_NAME: csrf2},
        )
        assert user2_chat.status_code == 200
        assert user2_chat.json()["decision_scope"] == "order_service"


@pytest.mark.asyncio
async def test_mock_admin_evolution_and_sanitized_log_dir(tmp_path: Path) -> None:
    log_dir = tmp_path / "orderagent_logs"
    app = create_mock_app(
        MockServerConfig(
            base_latency_ms=0.0,
            jitter_ms=0.0,
            log_dir=str(log_dir),
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock.local",
    ) as client:
        # Run a user chat first so recent_decisions and log_dir are populated
        user_csrf, _ = await _login_user(client)
        chat_resp = await client.post(
            "/api/chat",
            json={"message": "我这蓝牙耳机左耳突然没声音了咋办"},
            headers={CSRF_HEADER_NAME: user_csrf},
        )
        assert chat_resp.status_code == 200
        req_id = chat_resp.headers[REQUEST_ID_HEADER]
        assert req_id == chat_resp.json()["request_id"]

        # Verify sanitized JSON logs written to <log_dir>/agent and <log_dir>/requests
        agent_log_path = log_dir / "agent" / f"{req_id}.json"
        req_log_path = log_dir / "requests" / f"{req_id}.json"
        assert agent_log_path.is_file()
        assert req_log_path.is_file()

        agent_log = json.loads(agent_log_path.read_text(encoding="utf-8"))
        req_log = json.loads(req_log_path.read_text(encoding="utf-8"))
        assert agent_log["request_id"] == req_id
        assert agent_log["answer_source"] == "rag_kb"
        assert "server_turn_ms" in agent_log
        assert "password" not in agent_log and "csrf_token" not in agent_log
        assert req_log["request_id"] == req_id
        assert req_log["status_code"] == 200

        # Admin 3-step login + cookie/CSRF rotation
        unauth_overview = await client.get("/api/admin/evolution/overview")
        assert unauth_overview.status_code == 401

        admin_sess = await client.get("/api/admin/session")
        old_admin_csrf = admin_sess.json()["csrf_token"]
        old_admin_cookie = client.cookies.get(ADMIN_SESSION_COOKIE)
        admin_csrf, admin_data = await _login_admin(client)
        assert admin_data["authenticated"] is True
        assert admin_csrf != old_admin_csrf
        assert client.cookies.get(ADMIN_SESSION_COOKIE) != old_admin_cookie

        overview = await client.get("/api/admin/evolution/overview")
        assert overview.status_code == 200
        ov_data = overview.json()
        assert ov_data["metrics"]["total_chat_requests"] == 1
        assert len(ov_data["recent_decisions"]) == 1
        assert ov_data["recent_decisions"][0]["request_id"] == req_id

        sim = await client.post(
            "/api/admin/evolution/simulate",
            json={"query": "鼠标滚轮回滚怎么办"},
            headers={CSRF_HEADER_NAME: admin_csrf},
        )
        assert sim.status_code == 200
        assert sim.json()["passed"] is True

        reh = await client.post(
            "/api/admin/evolution/rehearse",
            json={"candidate_id": "cand-rag-v2", "cases": ["c1", "c2", "c3"]},
            headers={CSRF_HEADER_NAME: admin_csrf},
        )
        assert reh.status_code == 200
        assert reh.json()["cases_evaluated"] == 3

        admin_logout = await client.post(
            "/api/admin/logout",
            headers={CSRF_HEADER_NAME: admin_csrf},
        )
        assert admin_logout.status_code == 200


# ----------------------------------------------------------------------
# Mock LLM Gateway Tests
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mock_llm_gateway_streaming_and_non_streaming() -> None:
    app = create_mock_app(
        MockServerConfig(
            base_latency_ms=0.0,
            jitter_ms=0.0,
            stream_ttft_ms=0.0,
            stream_tokens=6,
            stream_token_delay_ms=0.0,
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://mock.local",
    ) as client:
        # Streaming SSE
        async with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "deepseek-chat",
                "stream": True,
                "messages": [{"role": "user", "content": "我这蓝牙耳机左耳突然没声音了咋办"}],
            },
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers.get(REQUEST_ID_HEADER)
            assert "text/event-stream" in resp.headers["content-type"]
            lines = [line async for line in resp.aiter_lines() if line.startswith("data: ")]

        assert lines[-1] == "data: [DONE]"
        payloads = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
        token_chunks = [
            p["choices"][0]["delta"]["content"]
            for p in payloads
            if p.get("choices") and "content" in p["choices"][0].get("delta", {})
        ]
        assert len(token_chunks) == 6
        usage_chunks = [p["usage"] for p in payloads if p.get("usage")]
        assert len(usage_chunks) == 1
        assert usage_chunks[0]["completion_tokens"] == 6
        assert usage_chunks[0]["total_tokens"] > 6

        # Non-streaming JSON
        sync_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek-chat",
                "stream": False,
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "帮我看看鼠标质保多久"}],
            },
        )
        assert sync_resp.status_code == 200
        assert sync_resp.headers.get(REQUEST_ID_HEADER)
        sync_body = sync_resp.json()
        assert sync_body["object"] == "chat.completion"
        assert sync_body["choices"][0]["message"]["content"]
        assert sync_body["usage"]["completion_tokens"] == 4


@pytest.mark.asyncio
async def test_mock_llm_gateway_fault_injection_429_and_502() -> None:
    app_429 = create_mock_app(
        MockServerConfig(base_latency_ms=0.0, jitter_ms=0.0, rate_limit_rate=1.0)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_429),
        base_url="http://mock.local",
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek-chat",
                "stream": True,
                "messages": [{"role": "user", "content": "测试限流"}],
            },
        )
        assert resp.status_code == 429
        assert resp.headers.get(REQUEST_ID_HEADER)
        assert resp.json()["error"]["code"] == "rate_limit_exceeded"

    app_502 = create_mock_app(
        MockServerConfig(base_latency_ms=0.0, jitter_ms=0.0, fault_rate=1.0)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app_502),
        base_url="http://mock.local",
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "deepseek-chat",
                "stream": False,
                "messages": [{"role": "user", "content": "测试上游故障"}],
            },
        )
        assert resp.status_code == 502
        assert resp.headers.get(REQUEST_ID_HEADER)
        assert resp.json()["error"]["code"] == "bad_gateway"


# ----------------------------------------------------------------------
# CLI & Preset Tests
# ----------------------------------------------------------------------


@pytest.mark.parametrize("preset_name", EXPECTED_PRESETS)
def test_cli_validate_all_presets_pass(preset_name: str) -> None:
    runner = CliRunner()
    preset_path = PRESETS_DIR / preset_name
    assert preset_path.is_file()
    result = runner.invoke(cli.app, ["validate", str(preset_path)])
    assert result.exit_code == 0, result.output
    assert "Plan is valid" in result.output


def test_cli_validate_invalid_yaml_fails_cleanly(tmp_path: Path) -> None:
    runner = CliRunner()
    bad_plan = tmp_path / "bad.yaml"
    bad_plan.write_text(
        "name: broken-plan\nunknown_field: 123\n",
        encoding="utf-8",
    )
    result = runner.invoke(cli.app, ["validate", str(bad_plan)])
    assert result.exit_code == 1
    assert "Plan Validation Failed" in result.output

    missing = runner.invoke(cli.app, ["validate", str(tmp_path / "does_not_exist.yaml")])
    assert missing.exit_code == 1


def test_cli_presets_command_lists_all_presets() -> None:
    runner = CliRunner()
    result = runner.invoke(cli.app, ["presets", "--dir", str(PRESETS_DIR)])
    assert result.exit_code == 0, result.output
    for preset_name in EXPECTED_PRESETS:
        assert preset_name in result.output
    assert "VALID" in result.output
    assert "INVALID" not in result.output


def test_trilogy_and_gateway_presets_ports_models_and_slos() -> None:
    gateway_stream = load_plan(PRESETS_DIR / "llm_gateway_stream.yaml")
    assert gateway_stream.target.kind == "llm_gateway"
    assert gateway_stream.target.base_url == "http://127.0.0.1:9000"
    assert gateway_stream.target.chat_path == "/v1/chat/completions"
    assert gateway_stream.target.stream is True
    assert gateway_stream.target.api_key_env == "LLM_GATEWAY_API_KEY"

    local_smoke = load_plan(PRESETS_DIR / "trilogy_local_smoke.yaml")
    assert local_smoke.target.kind == "orderagent"
    assert local_smoke.target.base_url == "http://127.0.0.1:8000"
    assert local_smoke.target.users == []
    assert 10.0 <= local_smoke.load.duration_seconds <= 15.0
    assert [s.name for s in local_smoke.scenarios] == ["catalog_browse"]
    assert local_smoke.slo.max_error_rate is not None and local_smoke.slo.max_error_rate <= 0.02
    assert local_smoke.slo.max_p95_ms is not None

    gw_direct = load_plan(PRESETS_DIR / "trilogy_gateway_direct.yaml")
    assert gw_direct.target.kind == "llm_gateway"
    assert gw_direct.target.base_url == "http://127.0.0.1:9000"
    assert gw_direct.target.chat_path == "/v1/chat/completions"
    assert gw_direct.target.stream is True
    assert gw_direct.target.api_key_env == "LLM_GATEWAY_API_KEY"
    assert gw_direct.target.model == "deepseek-v4-flash"
    assert 10.0 <= gw_direct.load.duration_seconds <= 15.0
    assert [s.name for s in gw_direct.scenarios] == ["llm_gateway_stream"]
    assert gw_direct.slo.max_ttft_p95_ms is not None

    docker_smoke = load_plan(PRESETS_DIR / "trilogy_docker_smoke.yaml")
    assert docker_smoke.target.kind == "orderagent"
    assert docker_smoke.target.base_url == "http://orderagent:8000"
    assert docker_smoke.target.users == []
    assert 10.0 <= docker_smoke.load.duration_seconds <= 15.0
    assert [s.name for s in docker_smoke.scenarios] == ["catalog_browse"]
    assert docker_smoke.slo.max_error_rate is not None and docker_smoke.slo.max_error_rate <= 0.02


def test_cli_doctor_against_mock_asgi_app(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_app = create_mock_app(MockServerConfig(base_latency_ms=0.0, jitter_ms=0.0))

    async def _asgi_probe(
        base_url: str,
        *,
        timeout: float = 5.0,
        verify_tls: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_app),
            base_url=base_url,
            timeout=timeout,
        ) as asgi_client:
            return await real_probe(
                base_url,
                timeout=timeout,
                verify_tls=verify_tls,
                client=asgi_client,
            )

    real_probe = cli.probe_target_health
    monkeypatch.setattr(cli, "probe_target_health", _asgi_probe)

    runner = CliRunner()
    result = runner.invoke(cli.app, ["doctor", "--url", "http://mock.local", "--timeout", "2.0"])
    assert result.exit_code == 0, result.output
    assert "READY" in result.output
    assert "mock" in result.output


def test_cli_doctor_unhealthy_exits_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _failing_probe(
        base_url: str,
        *,
        timeout: float = 5.0,
        verify_tls: bool = True,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": False,
            "url": f"{base_url.rstrip('/')}/api/health",
            "status_code": None,
            "latency_ms": 1.2,
            "payload": {},
            "error": "ConnectError: Connection refused",
        }

    monkeypatch.setattr(cli, "probe_target_health", _failing_probe)

    runner = CliRunner()
    result = runner.invoke(cli.app, ["doctor", "--url", "http://127.0.0.1:19999"])
    assert result.exit_code == 1
    assert "NOT READY" in result.output


def test_apply_cli_overrides() -> None:
    base_plan = load_plan(PRESETS_DIR / "orderagent_smoke.yaml")
    updated = cli.apply_cli_overrides(
        base_plan,
        url="http://127.0.0.1:8099",
        vus=12,
        rps=7.5,
        duration=40.0,
        shape="ramp",
        model="open_rps",
        output_dir="reports/custom",
        log_dir="logs/orderagent",
    )
    assert updated.target.base_url == "http://127.0.0.1:8099"
    assert updated.load.vus == 12
    assert updated.load.rps == 7.5
    assert updated.load.duration_seconds == 40.0
    assert updated.load.shape == "ramp"
    assert updated.load.model == "open_rps"
    assert updated.reporting.output_dir == "reports/custom"
    assert updated.target.orderagent_log_dir == "logs/orderagent"

    llm_plan = load_plan(PRESETS_DIR / "llm_gateway_stream.yaml")
    llm_updated = cli.apply_cli_overrides(llm_plan, model="gpt-4o-mini")
    assert llm_updated.target.model == "gpt-4o-mini"

    creds_updated = cli.apply_cli_overrides(
        base_plan,
        credentials_file="runtime/auth/demo_credentials.json",
    )
    assert creds_updated.target.credentials_file == "runtime/auth/demo_credentials.json"
    assert creds_updated.target.users == []
    assert creds_updated.target.admin is None

    with pytest.raises(ValueError, match="Invalid --shape"):
        cli.apply_cli_overrides(base_plan, shape="triangular")


def _sample_summary(
    *,
    run_id: str = "run-001",
    name: str = "orderagent-smoke",
    slo_passed: bool = True,
    p95_ms: float = 120.0,
    rps: float = 12.5,
) -> RunSummary:
    return RunSummary(
        run_id=run_id,
        name=name,
        target_kind="orderagent",
        target_url="http://127.0.0.1:8099",
        load_model="closed_vu",
        load_shape="constant",
        started_at_iso="2026-12-22T02:00:00+00:00",
        ended_at_iso="2026-12-22T02:00:15+00:00",
        duration_seconds=15.0,
        peak_vus=3,
        total_requests=100,
        total_successes=100 if slo_passed else 90,
        total_errors=0 if slo_passed else 10,
        overall_rps=rps,
        error_rate=0.0 if slo_passed else 0.10,
        latency=LatencyStats(
            count=100,
            min_ms=10.0,
            max_ms=250.0,
            mean_ms=55.0,
            p50_ms=45.0,
            p95_ms=p95_ms,
            p99_ms=210.0,
        ),
        slo_checks=[
            SLOCheckResult(
                name="max_error_rate",
                metric="error_rate",
                actual=0.0 if slo_passed else 0.10,
                threshold=0.02,
                comparator="<=",
                passed=slo_passed,
                message="ok" if slo_passed else "error rate exceeded threshold",
            )
        ],
        slo_passed=slo_passed,
    )


def test_cli_run_command_end_to_end_and_slo_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}
    slo_state = {"passed": True}

    class _FakeStressRunner:
        def __init__(
            self,
            plan: StressPlanConfig,
            registry: dict[str, Any],
            on_progress: Any = None,
            health_probe: Any = None,
        ) -> None:
            captured["plan"] = plan
            captured["registry"] = registry
            captured["health_probe"] = health_probe
            self._on_progress = on_progress

        async def run(self) -> tuple[RunSummary, list[RequestRecord]]:
            if self._on_progress is not None:
                self._on_progress(
                    {
                        "elapsed_seconds": 5.0,
                        "active_vus": 4,
                        "target_load": 4,
                        "total_requests": 20,
                        "total_errors": 0,
                        "rps": 4.0,
                        "p95_ms": 80.0,
                        "error_rate": 0.0,
                    }
                )
            summary = _sample_summary(slo_passed=slo_state["passed"])
            rec = RequestRecord(
                run_id=summary.run_id,
                vu_id=1,
                iteration=1,
                scenario="quality_multiturn",
                step="chat",
                method="POST",
                endpoint="/api/chat",
                started_at=1.0,
                ended_at=1.05,
                latency_ms=50.0,
                status_code=200,
                success=True,
                request_id="chat-abc123",
            )
            return summary, [rec]

    fake_engine = types.ModuleType("agentstress.engine")
    fake_engine.StressRunner = _FakeStressRunner  # type: ignore[attr-defined]

    fake_scenarios = types.ModuleType("agentstress.scenarios")
    fake_scenarios.get_scenario_registry = lambda: {"catalog_browse": object()}  # type: ignore[attr-defined]

    fake_correlator = types.ModuleType("agentstress.correlator")

    def _fake_correlate(
        records: list[RequestRecord],
        log_dir: str | None = None,
        recent_decisions: list[dict[str, Any]] | None = None,
    ) -> CorrelatedBreakdown:
        captured["correlator_log_dir"] = log_dir
        captured["correlator_records"] = len(records)
        return CorrelatedBreakdown(
            matched_requests=1,
            total_chat_requests=1,
            match_rate=1.0,
            primary_bottleneck="rag_total_ms",
        )

    fake_correlator.correlate_orderagent_logs = _fake_correlate  # type: ignore[attr-defined]

    fake_reporting = types.ModuleType("agentstress.reporting")

    def _fake_write_all_reports(
        summary: RunSummary,
        records: list[RequestRecord],
        output_dir: Path,
    ) -> dict[str, Path]:
        captured["report_summary"] = summary
        captured["report_output_dir"] = output_dir
        return {"json": output_dir / "summary.json"}

    fake_reporting.write_all_reports = _fake_write_all_reports  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "agentstress.engine", fake_engine)
    monkeypatch.setitem(sys.modules, "agentstress.scenarios", fake_scenarios)
    monkeypatch.setitem(sys.modules, "agentstress.correlator", fake_correlator)
    monkeypatch.setitem(sys.modules, "agentstress.reporting", fake_reporting)

    async def _ok_probe(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            "ok": True,
            "url": "http://127.0.0.1:8099/api/health",
            "status_code": 200,
            "latency_ms": 1.5,
            "payload": {"status": "ok"},
            "error": None,
        }

    monkeypatch.setattr(cli, "probe_target_health", _ok_probe)

    runner = CliRunner()
    out_dir = tmp_path / "out_reports"
    log_dir = tmp_path / "oa_logs"

    # Case 1: SLO passes -> exit code 0, correlator & overrides applied
    res_ok = runner.invoke(
        cli.app,
        [
            "run",
            str(PRESETS_DIR / "orderagent_smoke.yaml"),
            "--url",
            "http://127.0.0.1:8099",
            "--vus",
            "4",
            "--duration",
            "10",
            "--output-dir",
            str(out_dir),
            "--log-dir",
            str(log_dir),
            "--no-progress",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert "SLO PASSED" in res_ok.output
    assert captured["plan"].target.base_url == "http://127.0.0.1:8099"
    assert captured["plan"].load.vus == 4
    assert captured["plan"].load.duration_seconds == 10.0
    assert captured["correlator_log_dir"] == str(log_dir)
    assert captured["report_summary"].correlation is not None
    assert captured["report_summary"].correlation.primary_bottleneck == "rag_total_ms"

    # Case 2: SLO fails + --fail-on-slo (default) -> exit code 2
    slo_state["passed"] = False
    res_fail = runner.invoke(
        cli.app,
        [
            "run",
            str(PRESETS_DIR / "orderagent_smoke.yaml"),
            "--output-dir",
            str(out_dir),
            "--no-progress",
        ],
    )
    assert res_fail.exit_code == 2
    assert "SLO FAILED" in res_fail.output

    # Case 3: SLO fails + --no-fail-on-slo (with Live progress dashboard enabled) -> exit code 0
    res_no_fail = runner.invoke(
        cli.app,
        [
            "run",
            str(PRESETS_DIR / "orderagent_smoke.yaml"),
            "--output-dir",
            str(out_dir),
            "--no-fail-on-slo",
        ],
    )
    assert res_no_fail.exit_code == 0, res_no_fail.output
    assert "agentStress Live Dashboard" in res_no_fail.output


def test_cli_compare_command_and_markdown_export(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base_file = tmp_path / "base.json"
    cand_file = tmp_path / "cand.json"
    out_md = tmp_path / "diff.md"

    base_file.write_text(
        _sample_summary(run_id="base-1", p95_ms=200.0, rps=10.0).model_dump_json(indent=2),
        encoding="utf-8",
    )
    cand_file.write_text(
        _sample_summary(run_id="cand-2", p95_ms=110.0, rps=14.0).model_dump_json(indent=2),
        encoding="utf-8",
    )

    fake_metrics = types.ModuleType("agentstress.metrics")
    fake_metrics.compare_runs = lambda base, cand: ComparisonReport(  # type: ignore[attr-defined]
        baseline_run_id=base.run_id,
        candidate_run_id=cand.run_id,
        baseline_name=base.name,
        candidate_name=cand.name,
        verdict="improved",
        deltas=[
            MetricDelta(
                metric="latency.p95_ms",
                baseline=base.latency.p95_ms,
                candidate=cand.latency.p95_ms,
                abs_delta=-90.0,
                pct_delta=-45.0,
                improved=True,
            )
        ],
    )
    fake_reporting = types.ModuleType("agentstress.reporting")
    fake_reporting.render_comparison_markdown = (  # type: ignore[attr-defined]
        lambda report: f"# Diff {report.baseline_run_id} vs {report.candidate_run_id}\n"
    )

    monkeypatch.setitem(sys.modules, "agentstress.metrics", fake_metrics)
    monkeypatch.setitem(sys.modules, "agentstress.reporting", fake_reporting)

    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        ["compare", str(base_file), str(cand_file), "--out", str(out_md)],
    )
    assert result.exit_code == 0, result.output
    assert "IMPROVED" in result.output
    assert out_md.is_file()
    assert "base-1 vs cand-2" in out_md.read_text(encoding="utf-8")


def test_cli_mock_server_invokes_uvicorn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    def _fake_uvicorn_run(app_obj: Any, *, host: str, port: int) -> None:
        captured["app"] = app_obj
        captured["host"] = host
        captured["port"] = port

    monkeypatch.setattr(cli.uvicorn, "run", _fake_uvicorn_run)

    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "mock-server",
            "--host",
            "127.0.0.1",
            "--port",
            "8123",
            "--latency-ms",
            "12.5",
            "--jitter-ms",
            "3.0",
            "--fault-rate",
            "0.05",
            "--rate-limit-rate",
            "0.02",
            "--log-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    cfg: MockServerConfig = captured["app"].state.mock_config
    assert cfg.base_latency_ms == 12.5
    assert cfg.jitter_ms == 3.0
    assert cfg.fault_rate == 0.05
    assert cfg.rate_limit_rate == 0.02
    assert cfg.log_dir == str(tmp_path)
