"""Deterministic unit tests for protocol adapters, error classification, and credentials."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentstress.adapters import (
    OpenAIGatewayClient,
    OrderAgentClient,
    classify_error,
    load_orderagent_credentials,
)
from agentstress.config import TargetConfig


class _ChunkedByteStream(httpx.AsyncByteStream):
    """Deterministic async byte stream yielding pre-built SSE chunks."""

    def __init__(self, chunks: list[bytes], *, raise_after: Exception | None = None) -> None:
        self._chunks = chunks
        self._raise_after = raise_after

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        if self._raise_after is not None:
            raise self._raise_after


def test_classify_error_http_and_exceptions() -> None:
    assert classify_error(200, None, expected=True) == "none"
    assert classify_error(409, None, expected=True) == "none"
    assert classify_error(401, None, expected=False) == "http_401"
    assert classify_error(403, None, expected=False) == "http_403"
    assert classify_error(404, None, expected=False) == "http_404"
    assert classify_error(409, None, expected=False) == "http_409"
    assert classify_error(422, None, expected=False) == "http_422"
    assert classify_error(429, None, expected=False) == "http_429"
    assert classify_error(502, None, expected=False) == "http_502"
    assert classify_error(503, None, expected=False) == "http_503"
    assert classify_error(500, None, expected=False) == "http_5xx"
    assert classify_error(504, None, expected=False) == "http_5xx"
    assert classify_error(400, None, expected=False) == "http_4xx"
    assert classify_error(200, None, expected=False) == "assertion_failed"
    assert classify_error(None, None, expected=True) == "unknown_error"

    assert classify_error(None, httpx.ReadTimeout("read timeout"), expected=False) == "timeout"
    assert classify_error(None, httpx.ConnectTimeout("conn timeout"), expected=False) == "timeout"
    assert classify_error(None, TimeoutError("timed out"), expected=False) == "timeout"
    assert classify_error(None, httpx.ConnectError("refused"), expected=False) == "connect_error"
    assert classify_error(None, httpx.NetworkError("reset"), expected=False) == "connect_error"
    assert (
        classify_error(200, httpx.RemoteProtocolError("truncated"), expected=False)
        == "protocol_error"
    )
    assert (
        classify_error(200, json.JSONDecodeError("bad", "", 0), expected=False)
        == "protocol_error"
    )
    assert classify_error(200, AssertionError("mismatch"), expected=False) == "assertion_failed"
    assert classify_error(None, RuntimeError("boom"), expected=False) == "unknown_error"


def test_load_orderagent_credentials_all_formats(tmp_path: Path) -> None:
    # Format 1: top-level list of dicts with example_order_ids and extra fields
    list_file = tmp_path / "creds_list.json"
    list_file.write_text(
        json.dumps(
            [
                {
                    "username": "zhangsan",
                    "password": "secret-user-1",
                    "role": "user",
                    "example_order_ids": ["ORD-1001", "ORD-1002"],
                    "display_name": "张三",
                },
                {
                    "username": "ops_admin",
                    "password": "secret-admin-1",
                    "role": "admin",
                    "notes": "ignored extra field",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    users, admin = load_orderagent_credentials(list_file)
    assert len(users) == 1
    assert users[0].username == "zhangsan"
    assert users[0].order_ids == ["ORD-1001", "ORD-1002"]
    assert admin is not None
    assert admin.username == "ops_admin"
    assert admin.role == "admin"

    # Format 2: dict with "accounts"
    accounts_file = tmp_path / "creds_accounts.json"
    accounts_file.write_text(
        json.dumps(
            {
                "accounts": [
                    {
                        "username": "lisi",
                        "password": "pw2",
                        "role": "customer",
                        "order_ids": ["ORD-2001"],
                    },
                    {"username": "root_admin", "password": "pw-admin", "role": "ADMIN"},
                ]
            }
        ),
        encoding="utf-8",
    )
    users2, admin2 = load_orderagent_credentials(accounts_file)
    assert [u.username for u in users2] == ["lisi"]
    assert users2[0].order_ids == ["ORD-2001"]
    assert admin2 is not None
    assert admin2.username == "root_admin"

    # Format 3: dict with "users" and "admin" object
    split_file = tmp_path / "creds_split.json"
    split_file.write_text(
        json.dumps(
            {
                "users": [
                    {"username": "wangwu", "password": "pw3", "example_order_ids": ["ORD-3001"]}
                ],
                "admin": {"username": "superadmin", "password": "pw-super"},
            }
        ),
        encoding="utf-8",
    )
    users3, admin3 = load_orderagent_credentials(split_file)
    assert [u.username for u in users3] == ["wangwu"]
    assert admin3 is not None
    assert admin3.username == "superadmin"
    assert admin3.role == "admin"


def test_load_orderagent_credentials_errors_never_leak_passwords(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad_creds.json"
    bad_file.write_text(
        json.dumps([{"username": "", "password": "SUPER_SECRET_PASSWORD_123"}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as exc_info:
        load_orderagent_credentials(bad_file)
    assert "SUPER_SECRET_PASSWORD_123" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_orderagent_three_step_login_csrf_rotation_and_chat() -> None:
    state: dict[str, Any] = {
        "user_authed": False,
        "admin_authed": False,
        "seen_headers": [],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        state["seen_headers"].append((request.method, path, dict(request.headers)))

        if path == "/api/health":
            return httpx.Response(200, json={"status": "ok"}, headers={"X-Request-ID": "req-h1"})
        if path == "/api/catalog":
            return httpx.Response(
                200,
                json={"items": [{"sku": "EB-01", "name": "降噪蓝牙耳机"}]},
                headers={"X-Request-ID": "req-cat1"},
            )
        if path == "/api/session":
            if not state["user_authed"]:
                return httpx.Response(
                    200,
                    json={"authenticated": False, "csrf_token": "csrf-init-1"},
                    headers={"Set-Cookie": "oa_sid=sid-init; Path=/", "X-Request-ID": "req-s1"},
                )
            return httpx.Response(
                200,
                json={
                    "authenticated": True,
                    "csrf_token": "csrf-rotated-2",
                    "conversation_id": "conv-initial-1",
                    "user": {"username": "demo_user", "user_id": "u-42"},
                },
                headers={"X-Request-ID": "req-s2"},
            )
        if path == "/api/login":
            assert request.headers.get("origin") == "http://orderagent.test"
            assert request.headers.get("x-csrf-token") == "csrf-init-1"
            assert "oa_sid=sid-init" in request.headers.get("cookie", "")
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"username": "demo_user", "password": "pw"}
            state["user_authed"] = True
            return httpx.Response(
                200,
                json={"ok": True, "request_id": "req-login-json"},
                headers={"Set-Cookie": "oa_sid=sid-authed; Path=/"},
            )
        if path == "/api/chat":
            assert request.headers.get("origin") == "http://orderagent.test"
            assert request.headers.get("x-csrf-token") == "csrf-rotated-2"
            assert "oa_sid=sid-authed" in request.headers.get("cookie", "")
            body = json.loads(request.content.decode("utf-8"))
            if body.get("message") == "trigger-409":
                return httpx.Response(
                    409,
                    json={"detail": "Session busy"},
                    headers={"X-Request-ID": "req-409"},
                )
            if body.get("message") == "trigger-429":
                return httpx.Response(
                    429,
                    json={"detail": "Rate limit exceeded"},
                    headers={"X-Request-ID": "req-429"},
                )
            return httpx.Response(
                200,
                json={
                    "reply": "先帮您排查一下左耳连接状态",
                    "conversation_id": "conv-updated-9",
                    "request_id": "req-chat-9",
                },
            )
        if path == "/api/reset":
            assert request.headers.get("x-csrf-token") == "csrf-rotated-2"
            return httpx.Response(200, json={"conversation_id": "conv-fresh-10"})
        if path == "/api/conversations":
            assert request.url.params.get("limit") == "15"
            return httpx.Response(200, json={"conversations": [{"id": "conv-fresh-10"}]})
        if path == "/api/conversations/conv-fresh-10":
            return httpx.Response(200, json={"id": "conv-fresh-10", "turns": []})
        if path == "/api/logout":
            assert request.headers.get("x-csrf-token") == "csrf-rotated-2"
            state["user_authed"] = False
            return httpx.Response(200, json={"ok": True})
        if path == "/api/admin/session":
            if not state["admin_authed"]:
                return httpx.Response(
                    200,
                    json={"authenticated": False, "csrf_token": "admin-csrf-1"},
                    headers={"Set-Cookie": "oa_admin=adm-1; Path=/"},
                )
            return httpx.Response(
                200,
                json={"authenticated": True, "csrf_token": "admin-csrf-2"},
            )
        if path == "/api/admin/login":
            assert request.headers.get("x-csrf-token") == "admin-csrf-1"
            state["admin_authed"] = True
            return httpx.Response(200, json={"ok": True})
        if path == "/api/admin/evolution/overview":
            return httpx.Response(200, json={"recent_decisions": [{"request_id": "req-chat-9"}]})
        if path == "/api/admin/evolution/simulate":
            assert request.headers.get("x-csrf-token") == "admin-csrf-2"
            return httpx.Response(200, json={"simulated": True})
        if path == "/api/admin/evolution/rehearse":
            assert request.headers.get("x-csrf-token") == "admin-csrf-2"
            return httpx.Response(200, json={"rehearsed": True})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    async with OrderAgentClient("http://orderagent.test/", transport=transport) as client:
        assert client.origin == "http://orderagent.test"

        rec_h, h_data = await client.health("run-1", 0, 0, "smoke")
        assert rec_h.success is True
        assert rec_h.request_id == "req-h1"
        assert h_data == {"status": "ok"}

        rec_c, c_data = await client.catalog("run-1", 0, 0, "smoke")
        assert rec_c.success is True
        assert c_data is not None and len(c_data["items"]) == 1

        login_recs, ok = await client.login("run-1", 0, 0, "smoke", "demo_user", "pw")
        assert ok is True
        assert len(login_recs) == 3
        assert [r.step for r in login_recs] == [
            "login_session_init",
            "login",
            "login_session_confirm",
        ]
        assert login_recs[1].request_id == "req-login-json"
        assert client.csrf_token == "csrf-rotated-2"
        assert client.conversation_id == "conv-initial-1"
        assert client.username == "demo_user"
        assert client.user_id == "u-42"
        assert client.authenticated is True

        rec_chat, chat_data = await client.chat(
            "run-1",
            0,
            0,
            "smoke",
            "我这蓝牙耳机左耳突然没声音了咋办",
            message_id="m-1",
        )
        assert rec_chat.success is True
        assert rec_chat.request_id == "req-chat-9"
        assert rec_chat.bytes_sent > 0
        assert rec_chat.bytes_received > 0
        assert client.conversation_id == "conv-updated-9"
        assert chat_data is not None and "左耳" in chat_data["reply"]

        # 409 conflict: unexpected vs expected
        rec_409_err, _ = await client.chat("run-1", 0, 0, "smoke", "trigger-409")
        assert rec_409_err.success is False
        assert rec_409_err.error_category == "http_409"
        assert rec_409_err.error_detail == "Session busy"

        rec_409_ok, _ = await client.chat(
            "run-1", 0, 0, "smoke", "trigger-409", expected_statuses={409}
        )
        assert rec_409_ok.success is True
        assert rec_409_ok.expected_status is True
        assert rec_409_ok.error_category == "none"

        # 429 rate limit
        rec_429, _ = await client.chat("run-1", 0, 0, "smoke", "trigger-429")
        assert rec_429.success is False
        assert rec_429.error_category == "http_429"
        assert rec_429.request_id == "req-429"

        # Reset, list & get conversations
        rec_reset, _ = await client.reset("run-1", 0, 0, "smoke")
        assert rec_reset.success is True
        assert client.conversation_id == "conv-fresh-10"

        rec_list, list_data = await client.list_conversations("run-1", 0, 0, "smoke", limit=15)
        assert rec_list.success is True
        assert rec_list.endpoint == "/api/conversations"
        assert isinstance(list_data, dict)

        rec_get, _ = await client.get_conversation("run-1", 0, 0, "smoke", "conv-fresh-10")
        assert rec_get.success is True
        assert rec_get.endpoint == "/api/conversations/{key}"
        assert rec_get.conversation_id == "conv-fresh-10"

        # Admin 3-step login & evolution endpoints
        adm_recs, adm_ok = await client.login("run-1", 0, 0, "admin", "adm", "pw", admin=True)
        assert adm_ok is True
        assert len(adm_recs) == 3
        assert client.admin_authenticated is True
        assert client.admin_csrf_token == "admin-csrf-2"
        assert client.csrf_token == "csrf-rotated-2"

        rec_ov, ov_data = await client.admin_overview("run-1", 0, 0, "admin")
        assert rec_ov.success is True
        assert ov_data == {"recent_decisions": [{"request_id": "req-chat-9"}]}

        rec_sim, _ = await client.admin_simulate(
            "run-1",
            0,
            0,
            "admin",
            category="earbuds",
            issue="耳机充电仓闪红灯连不上手机",
            environment="iOS 18",
        )
        assert rec_sim.success is True

        rec_reh, _ = await client.admin_rehearse("run-1", 0, 0, "admin")
        assert rec_reh.success is True

        rec_lo, _ = await client.logout("run-1", 0, 0, "smoke")
        assert rec_lo.success is True
        assert client.authenticated is False
        assert client.csrf_token is None


@pytest.mark.asyncio
async def test_openai_gateway_sse_streaming_with_usage_and_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_GW_KEY", "sk-test-env-key")
    seen_auth: list[str | None] = []
    seen_custom: list[str | None] = []

    sse_chunks = [
        b": keep-alive\n\n",
        (
            b'data: {"id":"chatcmpl-1","model":"deepseek-r1","choices":'
            b'[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
        ),
        (
            b'data: {"id":"chatcmpl-1","model":"deepseek-r1","choices":'
            b'[{"index":0,"delta":{"reasoning_content":"\xe6\x80\x9d\xe8\x80\x83"},'
            b'"finish_reason":null}]}\n\n'
        ),
        (
            b'data: {"id":"chatcmpl-1","model":"deepseek-r1","choices":'
            b'[{"index":0,"delta":{"content":"\xe8\xaf\xb7\xe5\x85\x88"},'
            b'"finish_reason":null}]}\n\n'
        ),
        (
            b'data: {"id":"chatcmpl-1","model":"deepseek-r1","choices":'
            b'[{"index":0,"delta":{"content":"\xe9\x87\x8d\xe7\xbd\xae\xe8\x80\xb3\xe6\x9c\xba"},'
            b'"finish_reason":"stop"}]}\n\n'
        ),
        (
            b'data: {"id":"chatcmpl-1","model":"deepseek-r1","choices":[],'
            b'"usage":{"prompt_tokens":24,"completion_tokens":12}}\n\n'
        ),
        b"data: [DONE]\n\n",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        seen_custom.append(request.headers.get("x-custom-trace"))
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream", "x-request-id": "gw-req-123"},
            stream=_ChunkedByteStream(sse_chunks),
        )

    target = TargetConfig(
        kind="llm_gateway",
        base_url="http://gateway.test",
        api_key_env="TEST_GW_KEY",
        model="deepseek-r1",
        extra_headers={"X-Custom-Trace": "trace-abc"},
    )
    async with OpenAIGatewayClient.from_target_config(
        target, transport=httpx.MockTransport(handler)
    ) as client:
        rec, parsed = await client.chat_completion(
            "run-gw",
            1,
            0,
            "llm_gateway_stream",
            model="deepseek-r1",
            messages=[{"role": "user", "content": "耳机左耳没声音怎么办"}],
            stream=True,
            max_tokens=128,
            temperature=0.1,
        )

    assert seen_auth == ["Bearer sk-test-env-key"]
    assert seen_custom == ["trace-abc"]
    assert rec.success is True
    assert rec.status_code == 200
    assert rec.error_category == "none"
    assert rec.request_id == "gw-req-123"
    assert rec.bytes_sent > 0
    assert rec.bytes_received > 0
    assert rec.streaming is not None
    assert rec.streaming.ttft_ms is not None and rec.streaming.ttft_ms >= 0.0
    assert rec.streaming.tpot_ms is not None and rec.streaming.tpot_ms >= 0.0
    assert rec.streaming.itl_p50_ms is not None
    assert rec.streaming.itl_p95_ms is not None
    assert rec.streaming.prompt_tokens == 24
    assert rec.streaming.completion_tokens == 12
    assert rec.streaming.tokens_per_second is not None and rec.streaming.tokens_per_second > 0
    assert parsed is not None
    assert parsed["content"] == "请先重置耳机"
    assert parsed["reasoning_content"] == "思考"
    assert parsed["chunks"] == 3


@pytest.mark.asyncio
async def test_openai_gateway_sse_fallback_usage_and_non_streaming() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["stream"]:
            chunks = [
                b'data: {"id":"cmpl-fallback","choices":[{"delta":{"content":"A"}}]}\n\n',
                b'data: {"id":"cmpl-fallback","choices":[{"delta":{"content":"B"}}]}\n\n',
                b'data: {"id":"cmpl-fallback","choices":[{"delta":{"content":"C"},'
                b'"finish_reason":"stop"}]}\n\n',
                b"data: [DONE]\n\n",
            ]
            return httpx.Response(200, stream=_ChunkedByteStream(chunks))
        return httpx.Response(
            200,
            json={
                "id": "cmpl-sync-1",
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "您好，请重启耳机。"}}],
                "usage": {"prompt_tokens": 18, "completion_tokens": 9},
            },
        )

    async with OpenAIGatewayClient(
        "http://gateway.test",
        api_key="sk-explicit",
        transport=httpx.MockTransport(handler),
    ) as client:
        rec_s, _ = await client.chat_completion(
            "run-gw",
            0,
            0,
            "llm_gateway_stream",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        assert rec_s.success is True
        assert rec_s.request_id == "cmpl-fallback"
        assert rec_s.streaming is not None
        assert rec_s.streaming.completion_tokens == 3
        assert rec_s.streaming.prompt_tokens is not None and rec_s.streaming.prompt_tokens >= 1
        assert rec_s.streaming.tpot_ms is not None

        rec_ns, parsed_ns = await client.chat_completion(
            "run-gw",
            0,
            1,
            "llm_gateway_stream",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
        )
        assert rec_ns.success is True
        assert rec_ns.request_id == "cmpl-sync-1"
        assert rec_ns.streaming is not None
        assert rec_ns.streaming.ttft_ms is None
        assert rec_ns.streaming.prompt_tokens == 18
        assert rec_ns.streaming.completion_tokens == 9
        assert rec_ns.streaming.tokens_per_second is not None
        assert parsed_ns is not None and parsed_ns["id"] == "cmpl-sync-1"


@pytest.mark.asyncio
async def test_openai_gateway_error_classifications() -> None:
    mode = {"case": "429"}

    def handler(request: httpx.Request) -> httpx.Response:
        if mode["case"] == "429":
            return httpx.Response(
                429,
                json={"error": {"message": "Too many requests", "type": "rate_limit_error"}},
                headers={"x-request-id": "gw-429"},
            )
        if mode["case"] == "503":
            return httpx.Response(503, text="upstream unavailable")
        if mode["case"] == "malformed_sse":
            return httpx.Response(
                200,
                stream=_ChunkedByteStream([b"data: {not-valid-json\n\n"]),
            )
        if mode["case"] == "truncated_sse":
            return httpx.Response(
                200,
                stream=_ChunkedByteStream(
                    [b'data: {"id":"trunc","choices":[{"delta":{"content":"hi"}}]}\n\n']
                ),
            )
        if mode["case"] == "stream_timeout":
            return httpx.Response(
                200,
                stream=_ChunkedByteStream(
                    [b'data: {"id":"tmo","choices":[{"delta":{"content":"hi"}}]}\n\n'],
                    raise_after=httpx.ReadTimeout("stream stalled"),
                ),
            )
        raise AssertionError("unknown mode")

    async with OpenAIGatewayClient(
        "http://gateway.test", transport=httpx.MockTransport(handler)
    ) as client:
        msgs = [{"role": "user", "content": "x"}]
        rec_429, _ = await client.chat_completion(
            "run-e", 0, 0, "err", model="m", messages=msgs, stream=True
        )
        assert rec_429.success is False
        assert rec_429.error_category == "http_429"
        assert rec_429.error_detail == "Too many requests"
        assert rec_429.request_id == "gw-429"

        mode["case"] = "503"
        rec_503, _ = await client.chat_completion(
            "run-e", 0, 1, "err", model="m", messages=msgs, stream=True
        )
        assert rec_503.success is False
        assert rec_503.error_category == "http_503"

        mode["case"] = "malformed_sse"
        rec_bad, _ = await client.chat_completion(
            "run-e", 0, 2, "err", model="m", messages=msgs, stream=True
        )
        assert rec_bad.success is False
        assert rec_bad.error_category == "protocol_error"
        assert rec_bad.error_detail is not None and "Malformed SSE" in rec_bad.error_detail

        mode["case"] = "truncated_sse"
        rec_trunc, _ = await client.chat_completion(
            "run-e", 0, 3, "err", model="m", messages=msgs, stream=True
        )
        assert rec_trunc.success is False
        assert rec_trunc.error_category == "protocol_error"
        assert rec_trunc.streaming is not None and rec_trunc.streaming.ttft_ms is not None

        mode["case"] = "stream_timeout"
        rec_tmo, _ = await client.chat_completion(
            "run-e", 0, 4, "err", model="m", messages=msgs, stream=True
        )
        assert rec_tmo.success is False
        assert rec_tmo.error_category == "timeout"


@pytest.mark.asyncio
async def test_orderagent_cookie_isolation_and_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/health":
            raise httpx.ReadTimeout("simulated read timeout")
        if request.url.path == "/api/session":
            cookie = request.headers.get("cookie", "")
            if "sid=user-a" in cookie:
                return httpx.Response(
                    200,
                    json={"authenticated": True, "username": "alice", "csrf_token": "csrf-a"},
                )
            if "sid=user-b" in cookie:
                return httpx.Response(
                    200,
                    json={"authenticated": True, "username": "bob", "csrf_token": "csrf-b"},
                )
            who = request.headers.get("x-who", "a")
            return httpx.Response(
                200,
                json={"authenticated": False, "csrf_token": f"init-{who}"},
                headers={"Set-Cookie": f"sid=user-{who}; Path=/"},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with (
        OrderAgentClient(
            "http://oa.test", extra_headers={"X-Who": "a"}, transport=transport
        ) as client_a,
        OrderAgentClient(
            "http://oa.test", extra_headers={"X-Who": "b"}, transport=transport
        ) as client_b,
    ):
        await client_a.fetch_session("r1", 0, 0, "iso")
        await client_b.fetch_session("r1", 1, 0, "iso")

        await client_a.fetch_session("r1", 0, 1, "iso")
        await client_b.fetch_session("r1", 1, 1, "iso")

        assert client_a.username == "alice"
        assert client_a.csrf_token == "csrf-a"
        assert client_b.username == "bob"
        assert client_b.csrf_token == "csrf-b"

        rec_tmo, _ = await client_a.health("r1", 0, 2, "iso")
        assert rec_tmo.success is False
        assert rec_tmo.status_code is None
        assert rec_tmo.error_category == "timeout"
