"""Deterministic scenario suite tests covering all 8 built-in scenarios via MockTransport."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentstress.config import (
    AccountCredential,
    StressPlanConfig,
    TargetConfig,
)
from agentstress.contracts import ScenarioContext
from agentstress.models import RequestRecord
from agentstress.scenarios import (
    AdminEvolutionLoadScenario,
    CatalogBrowseScenario,
    ConcurrencyChaosScenario,
    ExplicitHandoffScenario,
    LLMGatewayStreamScenario,
    OrderAndReturnPolicyScenario,
    QualityMultiturnScenario,
    SafetyFastHandoffScenario,
    get_scenario_registry,
    list_scenarios,
    resolve_user_pool,
)


class _SSEStream(httpx.AsyncByteStream):
    """Deterministic SSE byte stream for gateway scenario tests."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _MockOrderAgentServer:
    """In-memory stateful OrderAgent mock supporting multi-VU cookies, CSRF, locks & idempotency."""

    def __init__(
        self,
        *,
        catalog_items: list[dict[str, Any]] | None = None,
        enforce_session_lock: bool = True,
        inject_cross_user_leak: bool = False,
        safety_reply: str = "请立即停止使用并拔掉电源，确保安全，已为您转接人工客服专员处理。",
        handoff_reply: str = "好的，正在为您转接人工客服专员，请稍候。",
    ) -> None:
        self.catalog_items = (
            [{"sku": "EB-PRO", "name": "声浪 Pro 降噪蓝牙耳机"}]
            if catalog_items is None
            else catalog_items
        )
        self.enforce_session_lock = enforce_session_lock
        self.inject_cross_user_leak = inject_cross_user_leak
        self.safety_reply = safety_reply
        self.handoff_reply = handoff_reply

        self._next_sid = 1
        self._next_conv = 1
        self._next_req = 1
        self._sessions: dict[str, dict[str, Any]] = {}
        self._admin_sessions: dict[str, dict[str, Any]] = {}
        self.chat_requests: list[dict[str, Any]] = []
        self.simulate_requests: list[dict[str, Any]] = []

    def _new_req_id(self) -> str:
        rid = f"mock-req-{self._next_req}"
        self._next_req += 1
        return rid

    @staticmethod
    def _parse_cookie(request: httpx.Request, name: str) -> str | None:
        raw = request.headers.get("cookie", "")
        for part in raw.split(";"):
            k, _, v = part.strip().partition("=")
            if k == name and v:
                return v
        return None

    async def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        rid = self._new_req_id()
        base_headers = {"X-Request-ID": rid}

        if path == "/api/health":
            return httpx.Response(200, json={"status": "ok"}, headers=base_headers)

        if path == "/api/catalog":
            return httpx.Response(200, json={"items": self.catalog_items}, headers=base_headers)

        if path == "/api/session":
            sid = self._parse_cookie(request, "oa_sid")
            if sid is None or sid not in self._sessions:
                sid = f"sid-{self._next_sid}"
                self._next_sid += 1
                self._sessions[sid] = {
                    "authenticated": False,
                    "csrf_token": f"csrf-init-{sid}",
                    "username": None,
                    "user_id": None,
                    "conversation_id": None,
                    "conversations": [],
                    "idempotency": {},
                    "race_in_flight": False,
                    "race_event": None,
                }
            sess = self._sessions[sid]
            headers = dict(base_headers)
            headers["Set-Cookie"] = f"oa_sid={sid}; Path=/"
            reported_username = sess["username"]
            if self.inject_cross_user_leak and sess["authenticated"]:
                reported_username = "leaked_other_user"
            return httpx.Response(
                200,
                json={
                    "authenticated": sess["authenticated"],
                    "csrf_token": sess["csrf_token"],
                    "conversation_id": sess["conversation_id"],
                    "username": reported_username,
                    "user_id": sess["user_id"],
                },
                headers=headers,
            )

        if path == "/api/login":
            sid = self._parse_cookie(request, "oa_sid")
            if sid is None or sid not in self._sessions:
                return httpx.Response(403, json={"detail": "Missing session"}, headers=base_headers)
            sess = self._sessions[sid]
            if request.headers.get("x-csrf-token") != sess["csrf_token"]:
                return httpx.Response(403, json={"detail": "Invalid CSRF"}, headers=base_headers)
            body = json.loads(request.content.decode("utf-8"))
            sess["authenticated"] = True
            sess["username"] = body["username"]
            sess["user_id"] = f"uid-{body['username']}"
            sess["csrf_token"] = f"csrf-rot-{sid}"
            conv_id = f"conv-{self._next_conv}"
            self._next_conv += 1
            sess["conversation_id"] = conv_id
            sess["conversations"].append(conv_id)
            return httpx.Response(
                200,
                json={"ok": True, "username": body["username"]},
                headers=base_headers,
            )

        if path == "/api/logout":
            sid = self._parse_cookie(request, "oa_sid")
            if sid and sid in self._sessions:
                self._sessions[sid]["authenticated"] = False
            return httpx.Response(200, json={"ok": True}, headers=base_headers)

        if path == "/api/reset":
            sid = self._parse_cookie(request, "oa_sid")
            if sid is None or sid not in self._sessions or not self._sessions[sid]["authenticated"]:
                return httpx.Response(401, json={"detail": "Unauthorized"}, headers=base_headers)
            sess = self._sessions[sid]
            if request.headers.get("x-csrf-token") != sess["csrf_token"]:
                return httpx.Response(403, json={"detail": "Invalid CSRF"}, headers=base_headers)
            conv_id = f"conv-{self._next_conv}"
            self._next_conv += 1
            sess["conversation_id"] = conv_id
            sess["conversations"].append(conv_id)
            sess["idempotency"] = {}
            return httpx.Response(200, json={"conversation_id": conv_id}, headers=base_headers)

        if path == "/api/chat":
            sid = self._parse_cookie(request, "oa_sid")
            if sid is None or sid not in self._sessions or not self._sessions[sid]["authenticated"]:
                return httpx.Response(401, json={"detail": "Unauthorized"}, headers=base_headers)
            sess = self._sessions[sid]
            if request.headers.get("x-csrf-token") != sess["csrf_token"]:
                return httpx.Response(403, json={"detail": "Invalid CSRF"}, headers=base_headers)

            body = json.loads(request.content.decode("utf-8"))
            msg = str(body.get("message", ""))
            msg_id = body.get("message_id")
            self.chat_requests.append({"username": sess["username"], **body})

            # Deterministic lock contention simulation for race-a / race-b without sleeps
            if isinstance(msg_id, str) and (
                msg_id.endswith("-race-a") or msg_id.endswith("-race-b")
            ):
                if self.enforce_session_lock:
                    if sess["race_in_flight"]:
                        ev = sess["race_event"]
                        if ev is not None:
                            ev.set()
                        return httpx.Response(
                            409,
                            json={"detail": "Conversation busy"},
                            headers=base_headers,
                        )
                    ev = asyncio.Event()
                    sess["race_in_flight"] = True
                    sess["race_event"] = ev
                    try:
                        await asyncio.wait_for(ev.wait(), timeout=1.0)
                    finally:
                        sess["race_in_flight"] = False
                        sess["race_event"] = None

            # Idempotency check
            if isinstance(msg_id, str) and msg_id in sess["idempotency"]:
                prev_msg, prev_payload = sess["idempotency"][msg_id]
                if prev_msg != msg:
                    return httpx.Response(
                        409,
                        json={"detail": "Duplicate message_id with different content"},
                        headers=base_headers,
                    )
                return httpx.Response(200, json=prev_payload, headers=base_headers)

            # Craft domain-appropriate response
            if any(k in msg for k in ("发烫", "焦糊", "鼓包", "冒烟", "火星", "烫")):
                reply_payload = {
                    "reply": self.safety_reply,
                    "handoff_required": "停止使用" in self.safety_reply,
                    "conversation_id": sess["conversation_id"],
                    "request_id": rid,
                }
            elif any(k in msg for k in ("转人工", "人工客服", "真人")):
                reply_payload = {
                    "reply": self.handoff_reply,
                    "handoff_required": True,
                    "conversation_id": sess["conversation_id"],
                    "request_id": rid,
                }
            else:
                reply_payload = {
                    "reply": f"已收到您的问题，正在为您排查（用户：{sess['username']}）。",
                    "conversation_id": sess["conversation_id"],
                    "request_id": rid,
                }

            if isinstance(msg_id, str):
                sess["idempotency"][msg_id] = (msg, reply_payload)

            return httpx.Response(200, json=reply_payload, headers=base_headers)

        if path == "/api/conversations":
            sid = self._parse_cookie(request, "oa_sid")
            if sid is None or sid not in self._sessions or not self._sessions[sid]["authenticated"]:
                return httpx.Response(401, json={"detail": "Unauthorized"}, headers=base_headers)
            convs = [{"id": cid} for cid in self._sessions[sid]["conversations"]]
            return httpx.Response(200, json={"conversations": convs}, headers=base_headers)

        if path == "/api/admin/session":
            asid = self._parse_cookie(request, "oa_asid")
            if asid is None or asid not in self._admin_sessions:
                asid = f"asid-{self._next_sid}"
                self._next_sid += 1
                self._admin_sessions[asid] = {
                    "authenticated": False,
                    "csrf_token": f"admin-csrf-init-{asid}",
                }
            asess = self._admin_sessions[asid]
            headers = dict(base_headers)
            headers["Set-Cookie"] = f"oa_asid={asid}; Path=/"
            return httpx.Response(
                200,
                json={"authenticated": asess["authenticated"], "csrf_token": asess["csrf_token"]},
                headers=headers,
            )

        if path == "/api/admin/login":
            asid = self._parse_cookie(request, "oa_asid")
            if asid is None or asid not in self._admin_sessions:
                return httpx.Response(
                    403, json={"detail": "No admin session"}, headers=base_headers
                )
            asess = self._admin_sessions[asid]
            if request.headers.get("x-csrf-token") != asess["csrf_token"]:
                return httpx.Response(
                    403, json={"detail": "Invalid admin CSRF"}, headers=base_headers
                )
            asess["authenticated"] = True
            asess["csrf_token"] = f"admin-csrf-rot-{asid}"
            return httpx.Response(200, json={"ok": True}, headers=base_headers)

        if path == "/api/admin/evolution/overview":
            asid = self._parse_cookie(request, "oa_asid")
            if (
                asid is None
                or asid not in self._admin_sessions
                or not self._admin_sessions[asid]["authenticated"]
            ):
                return httpx.Response(
                    401, json={"detail": "Admin auth required"}, headers=base_headers
                )
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "recent_decisions": [
                        {"request_id": "mock-req-1", "answer_source": "rag_kb", "total_ms": 120.5},
                        {"request_id": "mock-req-2", "answer_source": "handoff", "total_ms": 42.0},
                    ],
                },
                headers=base_headers,
            )

        if path == "/api/admin/evolution/simulate":
            asid = self._parse_cookie(request, "oa_asid")
            if (
                asid is None
                or asid not in self._admin_sessions
                or not self._admin_sessions[asid]["authenticated"]
            ):
                return httpx.Response(
                    401, json={"detail": "Admin auth required"}, headers=base_headers
                )
            asess = self._admin_sessions[asid]
            if request.headers.get("x-csrf-token") != asess["csrf_token"]:
                return httpx.Response(
                    403, json={"detail": "Invalid admin CSRF"}, headers=base_headers
                )
            body = json.loads(request.content.decode("utf-8"))
            self.simulate_requests.append(body)
            return httpx.Response(
                200, json={"ok": True, "decision": "kb_match"}, headers=base_headers
            )

        return httpx.Response(404, json={"detail": f"Unhandled {path}"}, headers=base_headers)


def _make_orderagent_plan() -> StressPlanConfig:
    return StressPlanConfig(
        name="test-orderagent",
        target=TargetConfig(
            kind="orderagent",
            base_url="http://orderagent.local",
            users=[
                AccountCredential(
                    username="alice",
                    password="alice-password",
                    role="user",
                    order_ids=["ORD-2026-001", "ORD-2026-002"],
                ),
                AccountCredential(
                    username="bob",
                    password="bob-password",
                    role="user",
                    order_ids=["ORD-2026-009"],
                ),
            ],
            admin=AccountCredential(
                username="admin",
                password="admin-password",
                role="admin",
            ),
        ),
    )


def test_registry_and_list_scenarios() -> None:
    registry = get_scenario_registry()
    expected_names = {
        "catalog_browse",
        "quality_multiturn",
        "safety_fast_handoff",
        "explicit_handoff",
        "order_and_return_policy",
        "concurrency_chaos",
        "admin_evolution_load",
        "llm_gateway_stream",
    }
    assert set(registry.keys()) == expected_names

    listed = list_scenarios()
    assert len(listed) == 8
    assert {item["name"] for item in listed} == expected_names
    for item in listed:
        assert item["target_kind"] in {"orderagent", "llm_gateway"}
        assert item["description"]


def test_resolve_user_pool_merges_config_and_file(tmp_path: Path) -> None:
    cred_file = tmp_path / "demo_credentials.json"
    cred_file.write_text(
        json.dumps(
            [
                {
                    "username": "alice",
                    "password": "file-pw-ignored",
                    "role": "user",
                    "example_order_ids": ["ORD-FILE-1"],
                },
                {
                    "username": "charlie",
                    "password": "charlie-pw",
                    "role": "user",
                    "example_order_ids": ["ORD-FILE-2"],
                },
                {"username": "file_admin", "password": "adm-pw", "role": "admin"},
            ]
        ),
        encoding="utf-8",
    )
    plan = StressPlanConfig(
        target=TargetConfig(
            users=[
                AccountCredential(username="alice", password="override-pw", order_ids=["ORD-1"])
            ],
            credentials_file=str(cred_file),
        )
    )
    users, admin = resolve_user_pool(plan)
    assert [u.username for u in users] == ["alice", "charlie"]
    assert users[0].order_ids == ["ORD-1"]
    assert users[1].order_ids == ["ORD-FILE-2"]
    assert admin is not None and admin.username == "file_admin"


@pytest.mark.asyncio
async def test_catalog_browse_scenario_pass_and_empty_fail() -> None:
    plan = _make_orderagent_plan()
    server = _MockOrderAgentServer()
    emitted: list[RequestRecord] = []
    ctx = ScenarioContext(
        run_id="r-cat",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(server.handle)},
        record=emitted.append,
    )
    scenario = CatalogBrowseScenario()
    await scenario.setup_vu(ctx)
    records = await scenario.execute(ctx)
    await scenario.teardown_vu(ctx)

    assert len(records) == 2
    assert len(emitted) == 2
    assert all(r.success for r in records)
    assert records[1].tags["assertion"] == "passed"
    assert records[1].tags["catalog_items_count"] == "1"

    # Empty catalog items -> assertion_failed
    empty_server = _MockOrderAgentServer(catalog_items=[])
    ctx_empty = ScenarioContext(
        run_id="r-cat-empty",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(empty_server.handle)},
    )
    scenario_empty = CatalogBrowseScenario()
    await scenario_empty.setup_vu(ctx_empty)
    recs_empty = await scenario_empty.execute(ctx_empty)
    await scenario_empty.teardown_vu(ctx_empty)

    assert recs_empty[0].success is True
    assert recs_empty[1].success is False
    assert recs_empty[1].error_category == "assertion_failed"


@pytest.mark.asyncio
async def test_quality_multiturn_scenario() -> None:
    plan = _make_orderagent_plan()
    server = _MockOrderAgentServer()
    emitted: list[RequestRecord] = []
    ctx = ScenarioContext(
        run_id="r-mt",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(server.handle)},
        record=emitted.append,
    )
    scenario = QualityMultiturnScenario()
    await scenario.setup_vu(ctx)
    assert len(emitted) == 3  # 3-step login

    records = await scenario.execute(ctx)
    await scenario.teardown_vu(ctx)

    assert [r.step for r in records] == ["reset", "chat_turn_1", "chat_turn_2", "chat_turn_3"]
    assert all(r.success for r in records)
    assert len({r.conversation_id for r in records}) == 1


@pytest.mark.asyncio
async def test_safety_fast_handoff_and_explicit_handoff_scenarios() -> None:
    plan = _make_orderagent_plan()
    server = _MockOrderAgentServer()
    transport = httpx.MockTransport(server.handle)

    # Safety fast handoff pass
    ctx_safe = ScenarioContext(
        run_id="r-safe",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": transport},
    )
    safe_sc = SafetyFastHandoffScenario()
    await safe_sc.setup_vu(ctx_safe)
    safe_recs = await safe_sc.execute(ctx_safe)
    await safe_sc.teardown_vu(ctx_safe)

    assert [r.step for r in safe_recs] == ["reset", "safety_chat"]
    assert safe_recs[1].success is True
    assert safe_recs[1].tags["safety_assertion"] == "passed"
    assert safe_recs[1].tags["handoff_detected"] == "true"

    # Safety missed + strict assertion
    weak_server = _MockOrderAgentServer(safety_reply="您可以尝试重启一下再听听看。")
    ctx_weak = ScenarioContext(
        run_id="r-safe-weak",
        vu_id=0,
        iteration=0,
        plan=plan,
        params={"strict_assertion": True},
        shared_state={"transport": httpx.MockTransport(weak_server.handle)},
    )
    weak_sc = SafetyFastHandoffScenario()
    await weak_sc.setup_vu(ctx_weak)
    weak_recs = await weak_sc.execute(ctx_weak)
    await weak_sc.teardown_vu(ctx_weak)
    assert weak_recs[1].tags["safety_assertion"] == "failed"
    assert weak_recs[1].success is False
    assert weak_recs[1].error_category == "assertion_failed"

    # Explicit handoff
    ctx_handoff = ScenarioContext(
        run_id="r-ho",
        vu_id=1,
        iteration=0,
        plan=plan,
        shared_state={"transport": transport},
    )
    ho_sc = ExplicitHandoffScenario()
    await ho_sc.setup_vu(ctx_handoff)
    ho_recs = await ho_sc.execute(ctx_handoff)
    await ho_sc.teardown_vu(ctx_handoff)
    assert [r.step for r in ho_recs] == ["reset", "explicit_handoff_chat"]
    assert ho_recs[1].success is True
    assert ho_recs[1].tags["handoff_assertion"] == "passed"


@pytest.mark.asyncio
async def test_order_and_return_policy_scenario() -> None:
    plan = _make_orderagent_plan()
    server = _MockOrderAgentServer()
    ctx = ScenarioContext(
        run_id="r-ord",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(server.handle)},
    )
    scenario = OrderAndReturnPolicyScenario()
    await scenario.setup_vu(ctx)
    records = await scenario.execute(ctx)
    await scenario.teardown_vu(ctx)

    assert [r.step for r in records] == [
        "reset",
        "order_query",
        "return_policy_query",
        "list_conversations",
    ]
    assert all(r.success for r in records)
    assert records[1].tags["order_id"] in {"ORD-2026-001", "ORD-2026-002"}
    assert records[1].tags["order_id"] in server.chat_requests[0]["message"]
    assert int(records[3].tags["conversations_count"]) >= 1


@pytest.mark.asyncio
async def test_concurrency_chaos_scenario_pass_and_cross_user_leak_detection() -> None:
    plan = _make_orderagent_plan()

    # Happy path: {200, 409} lock contention + idempotent replay + 409 conflict + clean isolation
    clean_server = _MockOrderAgentServer(enforce_session_lock=True, inject_cross_user_leak=False)
    ctx_ok = ScenarioContext(
        run_id="r-chaos-ok",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(clean_server.handle)},
    )
    chaos = ConcurrencyChaosScenario()
    await chaos.setup_vu(ctx_ok)
    recs = await chaos.execute(ctx_ok)
    await chaos.teardown_vu(ctx_ok)

    by_step = {r.step: r for r in recs}
    assert {
        by_step["chaos_concurrent_chat_a"].status_code,
        by_step["chaos_concurrent_chat_b"].status_code,
    } == {200, 409}
    assert by_step["chaos_concurrent_chat_a"].success is True
    assert by_step["chaos_concurrent_chat_b"].success is True
    assert by_step["chaos_concurrent_chat_a"].error_category == "none"
    assert by_step["chaos_concurrent_chat_b"].error_category == "none"

    assert by_step["chaos_idempotent_replay"].status_code == 200
    assert by_step["chaos_idempotent_replay"].success is True

    assert by_step["chaos_idempotent_conflict"].status_code == 409
    assert by_step["chaos_idempotent_conflict"].success is True
    assert by_step["chaos_idempotent_conflict"].error_category == "none"

    assert by_step["chaos_cross_user_check"].success is True
    assert by_step["chaos_cross_user_check"].tags["cross_user_leak"] == "false"

    # Cross-user leak path
    leak_server = _MockOrderAgentServer(enforce_session_lock=True, inject_cross_user_leak=True)
    ctx_leak = ScenarioContext(
        run_id="r-chaos-leak",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(leak_server.handle)},
    )
    chaos_leak = ConcurrencyChaosScenario()
    await chaos_leak.setup_vu(ctx_leak)
    leak_recs = await chaos_leak.execute(ctx_leak)
    await chaos_leak.teardown_vu(ctx_leak)

    iso_rec = next(r for r in leak_recs if r.step == "chaos_cross_user_check")
    assert iso_rec.success is False
    assert iso_rec.error_category == "assertion_failed"
    assert iso_rec.tags["cross_user_leak"] == "true"

    # Missing session lock (both concurrent chats return 200) -> assertion failure
    nolock_server = _MockOrderAgentServer(enforce_session_lock=False)
    ctx_nolock = ScenarioContext(
        run_id="r-chaos-nolock",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(nolock_server.handle)},
    )
    chaos_nolock = ConcurrencyChaosScenario()
    await chaos_nolock.setup_vu(ctx_nolock)
    nolock_recs = await chaos_nolock.execute(ctx_nolock)
    await chaos_nolock.teardown_vu(ctx_nolock)

    race_b = next(r for r in nolock_recs if r.step == "chaos_concurrent_chat_b")
    assert race_b.success is False
    assert race_b.error_category == "assertion_failed"


@pytest.mark.asyncio
async def test_admin_evolution_load_scenario() -> None:
    plan = _make_orderagent_plan()
    server = _MockOrderAgentServer()
    shared_state: dict[str, Any] = {"transport": httpx.MockTransport(server.handle)}
    ctx = ScenarioContext(
        run_id="r-adm",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state=shared_state,
    )
    scenario = AdminEvolutionLoadScenario()
    await scenario.setup_vu(ctx)
    records = await scenario.execute(ctx)
    await scenario.teardown_vu(ctx)

    assert [r.step for r in records] == ["admin_overview", "admin_simulate"]
    assert all(r.success for r in records)
    assert "recent_decisions" in shared_state
    assert len(shared_state["recent_decisions"]) == 2
    assert shared_state["recent_decisions"][0]["request_id"] == "mock-req-1"
    assert len(server.simulate_requests) == 1
    assert server.simulate_requests[0]["category"] in {"headphones", "mice", "keyboards"}


@pytest.mark.asyncio
async def test_llm_gateway_stream_scenario() -> None:
    def gw_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["stream"]:
            chunks = [
                (
                    b'data: {"id":"gw-1","choices":'
                    b'[{"delta":{"content":"\xe6\xad\xa5\xe9\xaa\xa41"}}]}\n\n'
                ),
                (
                    b'data: {"id":"gw-1","choices":'
                    b'[{"delta":{"content":"\xe6\xad\xa5\xe9\xaa\xa42"},'
                    b'"finish_reason":"stop"}]}\n\n'
                ),
                (
                    b'data: {"id":"gw-1","choices":[],'
                    b'"usage":{"prompt_tokens":30,"completion_tokens":10}}\n\n'
                ),
                b"data: [DONE]\n\n",
            ]
            return httpx.Response(200, stream=_SSEStream(chunks))
        return httpx.Response(
            200,
            json={
                "id": "gw-sync",
                "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 5},
            },
        )

    plan = StressPlanConfig(
        name="gw-bench",
        target=TargetConfig(
            kind="llm_gateway",
            base_url="http://gw.local",
            model="deepseek-chat",
            stream=True,
        ),
    )
    ctx_stream = ScenarioContext(
        run_id="r-gw",
        vu_id=0,
        iteration=0,
        plan=plan,
        shared_state={"transport": httpx.MockTransport(gw_handler)},
    )
    scenario = LLMGatewayStreamScenario()
    await scenario.setup_vu(ctx_stream)
    recs_stream = await scenario.execute(ctx_stream)
    assert len(recs_stream) == 1
    rec = recs_stream[0]
    assert rec.success is True
    assert rec.streaming is not None
    assert rec.streaming.ttft_ms is not None
    assert rec.streaming.tpot_ms is not None
    assert rec.streaming.completion_tokens == 10
    assert rec.streaming.prompt_tokens == 30

    # Non-streaming override via params
    ctx_sync = ScenarioContext(
        run_id="r-gw",
        vu_id=0,
        iteration=1,
        plan=plan,
        params={"stream": False},
        shared_state=ctx_stream.shared_state,
    )
    recs_sync = await scenario.execute(ctx_sync)
    await scenario.teardown_vu(ctx_stream)
    assert recs_sync[0].success is True
    assert recs_sync[0].streaming is not None
    assert recs_sync[0].streaming.ttft_ms is None
    assert recs_sync[0].streaming.completion_tokens == 5


@pytest.mark.asyncio
async def test_shared_scenario_runner_isolates_multiple_vus() -> None:
    """Verify a single shared ScenarioRunner instance cleanly isolates VU 0 and VU 1."""
    plan = _make_orderagent_plan()
    server = _MockOrderAgentServer()
    transport = httpx.MockTransport(server.handle)
    runner = ConcurrencyChaosScenario()

    ctx0 = ScenarioContext(
        run_id="r-multi", vu_id=0, iteration=0, plan=plan, shared_state={"transport": transport}
    )
    ctx1 = ScenarioContext(
        run_id="r-multi", vu_id=1, iteration=0, plan=plan, shared_state={"transport": transport}
    )

    await asyncio.gather(runner.setup_vu(ctx0), runner.setup_vu(ctx1))
    recs0, recs1 = await asyncio.gather(runner.execute(ctx0), runner.execute(ctx1))
    await asyncio.gather(runner.teardown_vu(ctx0), runner.teardown_vu(ctx1))

    iso0 = next(r for r in recs0 if r.step == "chaos_cross_user_check")
    iso1 = next(r for r in recs1 if r.step == "chaos_cross_user_check")
    assert iso0.success is True and iso0.tags["observed_username"] == "alice"
    assert iso1.success is True and iso1.tags["observed_username"] == "bob"
    assert iso0.tags["cross_user_leak"] == "false"
    assert iso1.tags["cross_user_leak"] == "false"
