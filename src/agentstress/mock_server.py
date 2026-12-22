"""Dual-mode built-in mock server simulating OrderAgent and OpenAI-compatible LLM Gateways."""

from __future__ import annotations

import asyncio
import json
import random
import re
import secrets
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

USER_SESSION_COOKIE = "orderagent_session"
ADMIN_SESSION_COOKIE = "orderagent_admin_session"
CSRF_HEADER_NAME = "X-CSRF-Token"
REQUEST_ID_HEADER = "X-Request-ID"

SAFETY_PREFIX = (
    "【安全提示】检测到您反馈设备存在发热、异味、冒烟或电池异常等安全风险，"
    "请立即停止使用并远离易燃物，切勿继续充电。"
)

THERMAL_SAFETY_KEYWORDS: tuple[str, ...] = (
    "发热",
    "发烫",
    "烫手",
    "冒烟",
    "鼓包",
    "异味",
    "焦味",
    "烧焦",
    "漏液",
    "起火",
    "爆炸",
    "触电",
)

HANDOFF_KEYWORDS: tuple[str, ...] = (
    "转人工",
    "人工客服",
    "找人工",
    "人工专员",
    "投诉",
    "客服经理",
)

ORDER_ID_PATTERN = re.compile(r"\bORD-[A-Z0-9-]{4,}\b", re.IGNORECASE)

DEFAULT_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "sku": "SKU-HP-001",
        "name": "声浪 Pro 主动降噪蓝牙耳机",
        "category": "headphones",
        "price": 399.0,
        "currency": "CNY",
        "stock": 128,
        "warranty_months": 12,
        "highlights": ["45dB 深度降噪", "蓝牙 5.4 双设备连接", "36 小时综合续航"],
    },
    {
        "sku": "SKU-HP-002",
        "name": "云翼 Air 半入耳无线蓝牙耳机",
        "category": "headphones",
        "price": 219.0,
        "currency": "CNY",
        "stock": 240,
        "warranty_months": 12,
        "highlights": ["单耳 3.8g 轻盈佩戴", "通话降噪", "IPX5 生活防水"],
    },
    {
        "sku": "SKU-MS-001",
        "name": "疾风 G5 轻量化三模无线鼠标",
        "category": "mice",
        "price": 259.0,
        "currency": "CNY",
        "stock": 95,
        "warranty_months": 24,
        "highlights": ["54g 轻量化机身", "PAW3395 传感器", "光学微动防双击"],
    },
    {
        "sku": "SKU-MS-002",
        "name": "静享 M3 静音人体工学办公鼠标",
        "category": "mice",
        "price": 129.0,
        "currency": "CNY",
        "stock": 310,
        "warranty_months": 12,
        "highlights": ["低噪静音按键", "双模多设备切换", "长效续航"],
    },
    {
        "sku": "SKU-KB-001",
        "name": "星辰 K87 三模热插拔机械键盘",
        "category": "keyboards",
        "price": 349.0,
        "currency": "CNY",
        "stock": 76,
        "warranty_months": 12,
        "highlights": ["Gasket 结构", "全键热插拔", "PBT 双色键帽"],
    },
    {
        "sku": "SKU-KB-002",
        "name": "极光 K104 全尺寸无线机械键盘",
        "category": "keyboards",
        "price": 469.0,
        "currency": "CNY",
        "stock": 52,
        "warranty_months": 24,
        "highlights": ["独立数字小键盘", "4000mAh 大电池", "多系统兼容"],
    },
)

DEFAULT_LLM_TOKENS: tuple[str, ...] = (
    "您好，",
    "收到您的反馈。",
    "建议您先",
    "将蓝牙耳机",
    "放回充电仓",
    "长按功能键",
    "10秒恢复出厂设置，",
    "并在手机蓝牙列表",
    "忽略设备后",
    "重新配对测试。",
    "如果左耳依旧",
    "没有声音，",
    "请提供订单号，",
    "我们在质保期内",
    "为您安排",
    "免费换新处理。",
)

SENSITIVE_LOG_KEYS: frozenset[str] = frozenset(
    {"password", "csrf_token", "cookie", "authorization", "api_key", "session_token"}
)


class MockServerConfig(BaseModel):
    """Configuration for the dual-mode OrderAgent and LLM Gateway mock server."""

    base_latency_ms: float = Field(default=25.0, ge=0.0)
    jitter_ms: float = Field(default=15.0, ge=0.0)
    fault_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    rate_limit_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    stream_ttft_ms: float = Field(default=20.0, ge=0.0)
    stream_tokens: int = Field(default=16, ge=1)
    stream_token_delay_ms: float = Field(default=5.0, ge=0.0)
    log_dir: str | None = None
    demo_users: dict[str, str] = Field(
        default_factory=lambda: {
            "demo_user1": "demo-pass-1",
            "demo_user2": "demo-pass-2",
            "demo_user3": "demo-pass-3",
        }
    )
    admin_user: tuple[str, str] = ("admin", "admin-pass-123")


class _LoginBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


class _ChatBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message: str = Field(min_length=1)
    message_id: str | None = None
    conversation_key: str | None = None
    conversation_id: str | None = None


class _ChatCompletionsBody(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = "deepseek-chat"
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None
    stream_options: dict[str, Any] | None = None


@dataclass
class _UserSession:
    token: str
    csrf_token: str
    conversation_key: str
    authenticated: bool = False
    username: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    idempotency_cache: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)


@dataclass
class _AdminSession:
    token: str
    csrf_token: str
    authenticated: bool = False
    username: str | None = None


class _MockState:
    """Mutable in-memory state container bound to one FastAPI mock app instance."""

    def __init__(self, config: MockServerConfig) -> None:
        self.config = config
        self.rng = random.Random()
        self.user_sessions: dict[str, _UserSession] = {}
        self.admin_sessions: dict[str, _AdminSession] = {}
        self.user_conversations: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self.conversation_owners: dict[str, str] = {}
        self.user_orders: dict[str, dict[str, dict[str, Any]]] = self._init_demo_orders()
        self.order_owners: dict[str, str] = {
            oid: owner
            for owner, orders in self.user_orders.items()
            for oid in orders
        }
        self.recent_decisions: deque[dict[str, Any]] = deque(maxlen=500)
        self.total_chat_requests: int = 0
        self.total_conflicts_409: int = 0
        self.total_safety_handoffs: int = 0
        self.total_handoffs: int = 0
        self.total_server_turn_ms: float = 0.0
        self.total_llm_requests: int = 0

    def _init_demo_orders(self) -> dict[str, dict[str, dict[str, Any]]]:
        orders: dict[str, dict[str, dict[str, Any]]] = {}
        for idx, username in enumerate(self.config.demo_users, start=1):
            base_num = idx * 1000
            item = DEFAULT_CATALOG[(idx - 1) % len(DEFAULT_CATALOG)]
            oid_primary = f"ORD-2026-{base_num + 1}"
            oid_secondary = f"ORD-2026-{base_num + 2}"
            orders[username] = {
                oid_primary: {
                    "order_id": oid_primary,
                    "sku": item["sku"],
                    "product_name": item["name"],
                    "status": "已签收",
                    "return_eligible": True,
                    "amount": item["price"],
                },
                oid_secondary: {
                    "order_id": oid_secondary,
                    "sku": DEFAULT_CATALOG[idx % len(DEFAULT_CATALOG)]["sku"],
                    "product_name": DEFAULT_CATALOG[idx % len(DEFAULT_CATALOG)]["name"],
                    "status": "运输中",
                    "return_eligible": True,
                    "amount": DEFAULT_CATALOG[idx % len(DEFAULT_CATALOG)]["price"],
                },
            }
        return orders

    def new_user_session(
        self,
        *,
        authenticated: bool = False,
        username: str | None = None,
    ) -> _UserSession:
        token = secrets.token_urlsafe(24)
        csrf_token = secrets.token_urlsafe(24)
        conv_prefix = username or "anon"
        conv_key = f"conv-{conv_prefix}-{secrets.token_hex(4)}"
        session = _UserSession(
            token=token,
            csrf_token=csrf_token,
            conversation_key=conv_key,
            authenticated=authenticated,
            username=username,
        )
        self.user_sessions[token] = session
        if authenticated and username is not None:
            self.ensure_conversation(username, conv_key)
        return session

    def new_admin_session(
        self,
        *,
        authenticated: bool = False,
        username: str | None = None,
    ) -> _AdminSession:
        token = secrets.token_urlsafe(24)
        csrf_token = secrets.token_urlsafe(24)
        session = _AdminSession(
            token=token,
            csrf_token=csrf_token,
            authenticated=authenticated,
            username=username,
        )
        self.admin_sessions[token] = session
        return session

    def ensure_conversation(self, username: str, conversation_key: str) -> list[dict[str, Any]]:
        user_map = self.user_conversations.setdefault(username, {})
        if conversation_key not in user_map:
            user_map[conversation_key] = []
            self.conversation_owners[conversation_key] = username
        return user_map[conversation_key]

    def sample_latency_ms(self) -> float:
        if self.config.base_latency_ms <= 0.0 and self.config.jitter_ms <= 0.0:
            return 0.0
        delta = self.rng.uniform(-self.config.jitter_ms, self.config.jitter_ms)
        return max(0.0, self.config.base_latency_ms + delta)

    def maybe_fault_status(self) -> int | None:
        rate_429 = self.config.rate_limit_rate
        rate_502 = self.config.fault_rate
        if rate_429 <= 0.0 and rate_502 <= 0.0:
            return None
        roll = self.rng.random()
        if rate_429 > 0.0 and roll < rate_429:
            return 429
        if rate_502 > 0.0 and roll < rate_429 + rate_502:
            return 502
        return None


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _new_request_id(prefix: str = "req") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def _sanitize_dict(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in payload.items():
        if key.lower() in SENSITIVE_LOG_KEYS:
            continue
        if isinstance(value, dict):
            cleaned[key] = _sanitize_dict(value)
        else:
            cleaned[key] = value
    return cleaned


def _write_sanitized_logs(
    log_dir: str,
    request_id: str,
    agent_record: dict[str, Any],
    request_record: dict[str, Any],
) -> None:
    root = Path(log_dir)
    agent_dir = root / "agent"
    requests_dir = root / "requests"
    agent_dir.mkdir(parents=True, exist_ok=True)
    requests_dir.mkdir(parents=True, exist_ok=True)

    (agent_dir / f"{request_id}.json").write_text(
        json.dumps(_sanitize_dict(agent_record), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (requests_dir / f"{request_id}.json").write_text(
        json.dumps(_sanitize_dict(request_record), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _generate_chat_outcome(
    state: _MockState,
    username: str,
    message: str,
    simulated_ms: float,
) -> dict[str, Any]:
    """Generate a realistic OrderAgent domain response and stage timing breakdown."""
    text = message.strip()
    effective_ms = max(simulated_ms, 1.0)
    binding_ms = round(effective_ms * 0.08, 3)

    if any(kw in text for kw in THERMAL_SAFETY_KEYWORDS):
        server_turn_ms = round(effective_ms, 3)
        return {
            "reply": (
                f"{SAFETY_PREFIX} 我们已为您标记高优先级安全工单，"
                "正在立刻为您接入人工安全专员处理。"
            ),
            "answer_source": "safety_fast_handoff",
            "decision_scope": "safety_handoff",
            "safety_triggered": True,
            "handoff": True,
            "skip_reason": "safety_fast_path",
            "binding_ms": binding_ms,
            "retrieval_ms": 0.0,
            "selection_ms": 0.0,
            "rag_total_ms": 0.0,
            "tool_ms": round(effective_ms * 0.12, 3),
            "server_turn_ms": server_turn_ms,
        }

    if any(kw in text for kw in HANDOFF_KEYWORDS):
        ticket_id = f"TK-{secrets.token_hex(3).upper()}"
        server_turn_ms = round(effective_ms, 3)
        return {
            "reply": (
                f"好的，明白您的诉求，已为您登记转接人工客服（工单号 {ticket_id}），"
                "人工专员会尽快跟进处理。"
            ),
            "answer_source": "handoff",
            "decision_scope": "explicit_handoff",
            "safety_triggered": False,
            "handoff": True,
            "skip_reason": "explicit_handoff",
            "binding_ms": binding_ms,
            "retrieval_ms": 0.0,
            "selection_ms": 0.0,
            "rag_total_ms": 0.0,
            "tool_ms": round(effective_ms * 0.15, 3),
            "server_turn_ms": server_turn_ms,
        }

    order_match = ORDER_ID_PATTERN.search(text)
    if order_match is not None:
        order_id = order_match.group(0).upper()
        owner = state.order_owners.get(order_id)
        tool_ms = round(effective_ms * 0.42, 3)
        if owner is not None and owner != username:
            return {
                "reply": (
                    f"抱歉，未在您当前账号下查询到订单 {order_id}。"
                    "为保障账户隐私安全，无法查询其他账号的订单信息，请核对后重试。"
                ),
                "answer_source": "policy_guard",
                "decision_scope": "order_ownership_denied",
                "safety_triggered": False,
                "handoff": False,
                "skip_reason": "ownership_denied",
                "binding_ms": binding_ms,
                "retrieval_ms": 0.0,
                "selection_ms": 0.0,
                "rag_total_ms": 0.0,
                "tool_ms": tool_ms,
                "server_turn_ms": round(effective_ms, 3),
            }
        user_order = state.user_orders.get(username, {}).get(order_id)
        if user_order is not None:
            return {
                "reply": (
                    f"已为您查到订单 {order_id}（{user_order['product_name']}），"
                    f"当前状态为「{user_order['status']}」，支持 7 天无理由退换及质保售后，"
                    "如需办理退货或换新请直接告诉我。"
                ),
                "answer_source": "tool_order_lookup",
                "decision_scope": "order_service",
                "safety_triggered": False,
                "handoff": False,
                "skip_reason": None,
                "binding_ms": binding_ms,
                "retrieval_ms": round(effective_ms * 0.12, 3),
                "selection_ms": round(effective_ms * 0.05, 3),
                "rag_total_ms": round(effective_ms * 0.17, 3),
                "tool_ms": tool_ms,
                "server_turn_ms": round(effective_ms, 3),
            }
        return {
            "reply": (
                f"暂未在您当前账号下找到订单 {order_id}，请确认订单号是否填写完整或有误。"
            ),
            "answer_source": "tool_order_lookup",
            "decision_scope": "order_not_found",
            "safety_triggered": False,
            "handoff": False,
            "skip_reason": None,
            "binding_ms": binding_ms,
            "retrieval_ms": 0.0,
            "selection_ms": 0.0,
            "rag_total_ms": 0.0,
            "tool_ms": tool_ms,
            "server_turn_ms": round(effective_ms, 3),
        }

    if any(kw in text for kw in ("订单", "物流", "退货", "退款", "换货", "快递")):
        return {
            "reply": (
                "没问题，麻烦您发一下订单号（例如 ORD-2026-1001），"
                "我马上帮您核实物流状态或办理退换货。"
            ),
            "answer_source": "clarification",
            "decision_scope": "order_service",
            "safety_triggered": False,
            "handoff": False,
            "skip_reason": "missing_order_id",
            "binding_ms": binding_ms,
            "retrieval_ms": round(effective_ms * 0.15, 3),
            "selection_ms": round(effective_ms * 0.08, 3),
            "rag_total_ms": round(effective_ms * 0.23, 3),
            "tool_ms": 0.0,
            "server_turn_ms": round(effective_ms, 3),
        }

    retrieval_ms = round(effective_ms * 0.38, 3)
    selection_ms = round(effective_ms * 0.16, 3)
    rag_total_ms = round(retrieval_ms + selection_ms, 3)
    if any(kw in text for kw in ("耳机", "没声音", "连不上", "断连", "蓝牙")):
        reply = (
            "遇到单耳没声音或断连的情况，建议先将双耳放回充电仓长按功能键 10 秒重置，"
            "再在手机蓝牙里忽略设备重新配对；如果试完还是不行，发我订单号给您安排质保换新。"
        )
        scope = "quality_support"
    elif any(kw in text for kw in ("鼠标", "双击", "滚轮", "漂移")):
        reply = (
            "鼠标出现滚轮回滚或误双击，可以先清理底部传感器灰尘并更换 USB 接口或重新对码；"
            "若问题仍在，质保期内支持免费寄修或换新，提供订单号即可办理。"
        )
        scope = "quality_support"
    elif any(kw in text for kw in ("键盘", "卡键", "连击", "背光", "按键")):
        reply = (
            "机械键盘遇到按键回弹慢或连击，可以先拔下对应键帽检查轴体是否进灰并重新插紧热插拔轴；"
            "如果还是异常，请提供订单号，我们帮您安排售后检测或更换。"
        )
        scope = "quality_support"
    else:
        reply = (
            "您好！已收到您的咨询，我可以帮您排查耳机、鼠标、键盘的使用故障，"
            "也可以查订单进度或办理退换货，请问具体遇到什么情况呢？"
        )
        scope = "general_support"

    return {
        "reply": reply,
        "answer_source": "rag_kb",
        "decision_scope": scope,
        "safety_triggered": False,
        "handoff": False,
        "skip_reason": None,
        "binding_ms": binding_ms,
        "retrieval_ms": retrieval_ms,
        "selection_ms": selection_ms,
        "rag_total_ms": rag_total_ms,
        "tool_ms": 0.0,
        "server_turn_ms": round(effective_ms, 3),
    }


def _build_session_payload(state: _MockState, session: _UserSession) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if session.authenticated and session.username is not None:
        messages = list(state.ensure_conversation(session.username, session.conversation_key))
    return {
        "authenticated": session.authenticated,
        "username": session.username,
        "csrf_token": session.csrf_token,
        "conversation_id": session.conversation_key,
        "conversation": {
            "conversation_id": session.conversation_key,
            "conversation_key": session.conversation_key,
            "messages": messages,
        },
    }


def _build_admin_session_payload(session: _AdminSession) -> dict[str, Any]:
    return {
        "authenticated": session.authenticated,
        "username": session.username,
        "role": "admin" if session.authenticated else "anonymous",
        "csrf_token": session.csrf_token,
        "conversation": None,
    }


def _verify_csrf(request: Request, expected_csrf: str) -> bool:
    provided = request.headers.get(CSRF_HEADER_NAME)
    if not provided:
        return False
    return secrets.compare_digest(provided, expected_csrf)


def _select_llm_tokens(count: int) -> list[str]:
    base_len = len(DEFAULT_LLM_TOKENS)
    return [DEFAULT_LLM_TOKENS[idx % base_len] for idx in range(count)]


def create_mock_app(config: MockServerConfig | None = None) -> FastAPI:
    """Create a FastAPI app simulating both OrderAgent and an OpenAI-compatible LLM Gateway."""
    cfg = config.model_copy(deep=True) if config is not None else MockServerConfig()
    state = _MockState(cfg)
    app = FastAPI(title="agentStress Mock Target Server", version="0.1.0")
    app.state.mock_state = state
    app.state.mock_config = cfg

    # ------------------------------------------------------------------
    # OrderAgent Protocol Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/health")
    async def api_health(response: Response) -> dict[str, Any]:
        response.headers[REQUEST_ID_HEADER] = _new_request_id("hlth")
        return {
            "status": "ok",
            "storage": "ok",
            "catalog_loaded": True,
            "model_configured": True,
            "rag_mode": "mock",
            "single_instance": True,
        }

    @app.get("/api/catalog")
    async def api_catalog(
        response: Response,
        category: str | None = Query(default=None),
        q: str | None = Query(default=None),
    ) -> dict[str, Any]:
        request_id = _new_request_id("cat")
        response.headers[REQUEST_ID_HEADER] = request_id
        delay_ms = state.sample_latency_ms() * 0.25
        if delay_ms > 0.0:
            await asyncio.sleep(delay_ms / 1000.0)
        items = list(DEFAULT_CATALOG)
        if category:
            cat_lower = category.strip().lower()
            items = [it for it in items if str(it["category"]).lower() == cat_lower]
        if q:
            needle = q.strip().lower()
            items = [
                it
                for it in items
                if needle in str(it["name"]).lower()
                or needle in str(it["sku"]).lower()
                or needle in str(it["category"]).lower()
            ]
        return {"items": items, "total": len(items), "request_id": request_id}

    @app.get("/api/session")
    async def api_session(request: Request, response: Response) -> dict[str, Any]:
        response.headers[REQUEST_ID_HEADER] = _new_request_id("sess")
        token = request.cookies.get(USER_SESSION_COOKIE)
        session = state.user_sessions.get(token) if token else None
        if session is None:
            session = state.new_user_session(authenticated=False, username=None)
            response.set_cookie(
                key=USER_SESSION_COOKIE,
                value=session.token,
                httponly=True,
                samesite="lax",
                path="/",
            )
        return _build_session_payload(state, session)

    @app.post("/api/login")
    async def api_login(request: Request, body: _LoginBody) -> JSONResponse:
        request_id = _new_request_id("login")
        old_token = request.cookies.get(USER_SESSION_COOKIE)
        session = state.user_sessions.get(old_token) if old_token else None
        if session is None or not _verify_csrf(request, session.csrf_token):
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or missing CSRF token", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )

        expected_password = cfg.demo_users.get(body.username)
        if expected_password is None or not secrets.compare_digest(
            body.password, expected_password
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid username or password", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )

        # Rotate session cookie and CSRF token upon authentication
        state.user_sessions.pop(session.token, None)
        rotated = state.new_user_session(authenticated=True, username=body.username)
        resp = JSONResponse(
            status_code=200,
            content=_build_session_payload(state, rotated),
            headers={REQUEST_ID_HEADER: request_id},
        )
        resp.set_cookie(
            key=USER_SESSION_COOKIE,
            value=rotated.token,
            httponly=True,
            samesite="lax",
            path="/",
        )
        return resp

    @app.post("/api/logout")
    async def api_logout(request: Request) -> JSONResponse:
        request_id = _new_request_id("logout")
        token = request.cookies.get(USER_SESSION_COOKIE)
        session = state.user_sessions.get(token) if token else None
        if session is None or not _verify_csrf(request, session.csrf_token):
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or missing CSRF token", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        state.user_sessions.pop(session.token, None)
        resp = JSONResponse(
            status_code=200,
            content={"authenticated": False, "status": "logged_out", "request_id": request_id},
            headers={REQUEST_ID_HEADER: request_id},
        )
        resp.delete_cookie(key=USER_SESSION_COOKIE, path="/")
        return resp

    @app.post("/api/chat")
    async def api_chat(request: Request, body: _ChatBody) -> JSONResponse:
        request_id = _new_request_id("chat")
        token = request.cookies.get(USER_SESSION_COOKIE)
        session = state.user_sessions.get(token) if token else None
        if session is None or not session.authenticated or session.username is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        if not _verify_csrf(request, session.csrf_token):
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or missing CSRF token", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )

        fault_status = state.maybe_fault_status()
        if fault_status is not None:
            detail = (
                "Rate limit exceeded" if fault_status == 429 else "Upstream model gateway error"
            )
            error_code = "rate_limited" if fault_status == 429 else "upstream_bad_gateway"
            if cfg.log_dir:
                _write_sanitized_logs(
                    cfg.log_dir,
                    request_id,
                    {
                        "request_id": request_id,
                        "timestamp": _now_iso(),
                        "conversation_id": session.conversation_key,
                        "username": session.username,
                        "decision_scope": "error",
                        "answer_source": "error",
                        "server_error_code": error_code,
                        "error_code": error_code,
                        "server_turn_ms": 0.0,
                    },
                    {
                        "request_id": request_id,
                        "timestamp": _now_iso(),
                        "method": "POST",
                        "path": "/api/chat",
                        "status_code": fault_status,
                        "duration_ms": 0.0,
                        "server_turn_ms": 0.0,
                        "conversation_id": session.conversation_key,
                        "username": session.username,
                        "error_code": error_code,
                    },
                )
            return JSONResponse(
                status_code=fault_status,
                content={
                    "detail": detail,
                    "error_code": error_code,
                    "request_id": request_id,
                },
                headers={REQUEST_ID_HEADER: request_id},
            )

        # Non-blocking per-session concurrency lock -> immediate 409 on double-send
        if session.lock.locked():
            state.total_conflicts_409 += 1
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "Another chat request is already in progress for this session",
                    "error_code": "session_busy",
                    "request_id": request_id,
                },
                headers={REQUEST_ID_HEADER: request_id},
            )

        await session.lock.acquire()
        try:
            normalized_message = body.message.strip()
            if not normalized_message:
                return JSONResponse(
                    status_code=422,
                    content={"detail": "Message must not be empty", "request_id": request_id},
                    headers={REQUEST_ID_HEADER: request_id},
                )

            # message_id idempotency check
            if body.message_id is not None:
                cached = session.idempotency_cache.get(body.message_id)
                if cached is not None:
                    cached_text, cached_payload = cached
                    if cached_text != normalized_message:
                        state.total_conflicts_409 += 1
                        return JSONResponse(
                            status_code=409,
                            content={
                                "detail": "message_id already used with different message text",
                                "error_code": "message_id_conflict",
                                "request_id": request_id,
                            },
                            headers={REQUEST_ID_HEADER: request_id},
                        )
                    replay_payload = dict(cached_payload)
                    replay_payload["idempotent_replay"] = True
                    replay_payload["replayed"] = True
                    return JSONResponse(
                        status_code=200,
                        content=replay_payload,
                        headers={REQUEST_ID_HEADER: request_id},
                    )

            requested_conv = body.conversation_key or body.conversation_id
            if requested_conv:
                existing_owner = state.conversation_owners.get(requested_conv)
                if existing_owner is not None and existing_owner != session.username:
                    return JSONResponse(
                        status_code=403,
                        content={
                            "detail": "Forbidden conversation access",
                            "error_code": "conversation_forbidden",
                            "request_id": request_id,
                        },
                        headers={REQUEST_ID_HEADER: request_id},
                    )
                conv_key = requested_conv
                session.conversation_key = conv_key
            else:
                conv_key = session.conversation_key

            started_perf = time.perf_counter()
            delay_ms = state.sample_latency_ms()
            if delay_ms > 0.0:
                await asyncio.sleep(delay_ms / 1000.0)
            elapsed_ms = max(delay_ms, (time.perf_counter() - started_perf) * 1000.0)

            outcome = _generate_chat_outcome(
                state,
                session.username,
                normalized_message,
                elapsed_ms,
            )
            now_iso = _now_iso()
            messages = state.ensure_conversation(session.username, conv_key)
            messages.append(
                {
                    "role": "user",
                    "content": normalized_message,
                    "message_id": body.message_id,
                    "timestamp": now_iso,
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": outcome["reply"],
                    "request_id": request_id,
                    "timestamp": now_iso,
                }
            )

            state.total_chat_requests += 1
            state.total_server_turn_ms += float(outcome["server_turn_ms"])
            if outcome["safety_triggered"]:
                state.total_safety_handoffs += 1
            if outcome["handoff"]:
                state.total_handoffs += 1

            decision_entry: dict[str, Any] = {
                "request_id": request_id,
                "timestamp": now_iso,
                "conversation_id": conv_key,
                "username": session.username,
                "decision_scope": outcome["decision_scope"],
                "answer_source": outcome["answer_source"],
                "skip_reason": outcome["skip_reason"],
                "error_code": None,
                "server_error_code": None,
                "binding_ms": outcome["binding_ms"],
                "retrieval_ms": outcome["retrieval_ms"],
                "selection_ms": outcome["selection_ms"],
                "rag_total_ms": outcome["rag_total_ms"],
                "tool_ms": outcome["tool_ms"],
                "server_turn_ms": outcome["server_turn_ms"],
                "latency_ms": outcome["server_turn_ms"],
                "timings": {
                    "binding_ms": outcome["binding_ms"],
                    "retrieval_ms": outcome["retrieval_ms"],
                    "selection_ms": outcome["selection_ms"],
                    "rag_total_ms": outcome["rag_total_ms"],
                    "tool_ms": outcome["tool_ms"],
                    "server_turn_ms": outcome["server_turn_ms"],
                },
                "rag": {
                    "retrieval_ms": outcome["retrieval_ms"],
                    "selection_ms": outcome["selection_ms"],
                    "total_ms": outcome["rag_total_ms"],
                    "rag_total_ms": outcome["rag_total_ms"],
                    "skip_reason": outcome["skip_reason"],
                },
                "safety_triggered": outcome["safety_triggered"],
                "handoff": outcome["handoff"],
                "message_preview": normalized_message[:80],
            }
            state.recent_decisions.append(decision_entry)

            if cfg.log_dir:
                request_log_entry = {
                    "request_id": request_id,
                    "timestamp": now_iso,
                    "method": "POST",
                    "path": "/api/chat",
                    "status_code": 200,
                    "duration_ms": outcome["server_turn_ms"],
                    "server_turn_ms": outcome["server_turn_ms"],
                    "conversation_id": conv_key,
                    "username": session.username,
                    "error_code": None,
                }
                _write_sanitized_logs(cfg.log_dir, request_id, decision_entry, request_log_entry)

            response_payload: dict[str, Any] = {
                "request_id": request_id,
                "conversation_id": conv_key,
                "conversation_key": conv_key,
                "message_id": body.message_id,
                "reply": outcome["reply"],
                "answer_source": outcome["answer_source"],
                "decision_scope": outcome["decision_scope"],
                "safety_triggered": outcome["safety_triggered"],
                "handoff": outcome["handoff"],
                "idempotent_replay": False,
                "replayed": False,
                "timings": decision_entry["timings"],
            }
            if body.message_id is not None:
                session.idempotency_cache[body.message_id] = (normalized_message, response_payload)

            return JSONResponse(
                status_code=200,
                content=response_payload,
                headers={REQUEST_ID_HEADER: request_id},
            )
        finally:
            session.lock.release()

    @app.post("/api/reset")
    async def api_reset(request: Request) -> JSONResponse:
        request_id = _new_request_id("reset")
        token = request.cookies.get(USER_SESSION_COOKIE)
        session = state.user_sessions.get(token) if token else None
        if session is None or not session.authenticated or session.username is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        if not _verify_csrf(request, session.csrf_token):
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or missing CSRF token", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )

        new_conv_key = f"conv-{session.username}-{secrets.token_hex(4)}"
        session.conversation_key = new_conv_key
        session.idempotency_cache.clear()
        state.ensure_conversation(session.username, new_conv_key)
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "request_id": request_id,
                "conversation_id": new_conv_key,
                "conversation_key": new_conv_key,
                "messages": [],
            },
            headers={REQUEST_ID_HEADER: request_id},
        )

    @app.get("/api/conversations")
    async def api_conversations(request: Request) -> JSONResponse:
        request_id = _new_request_id("convs")
        token = request.cookies.get(USER_SESSION_COOKIE)
        session = state.user_sessions.get(token) if token else None
        if session is None or not session.authenticated or session.username is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        conv_map = state.user_conversations.get(session.username, {})
        items = [
            {
                "conversation_id": key,
                "conversation_key": key,
                "message_count": len(msgs),
                "messages": list(msgs),
            }
            for key, msgs in conv_map.items()
        ]
        return JSONResponse(
            status_code=200,
            content={"conversations": items, "total": len(items), "request_id": request_id},
            headers={REQUEST_ID_HEADER: request_id},
        )

    @app.get("/api/conversations/{key}")
    async def api_conversation_detail(key: str, request: Request) -> JSONResponse:
        request_id = _new_request_id("conv")
        token = request.cookies.get(USER_SESSION_COOKIE)
        session = state.user_sessions.get(token) if token else None
        if session is None or not session.authenticated or session.username is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        user_convs = state.user_conversations.get(session.username, {})
        if key not in user_convs:
            return JSONResponse(
                status_code=404,
                content={"detail": "Conversation not found", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        return JSONResponse(
            status_code=200,
            content={
                "conversation_id": key,
                "conversation_key": key,
                "username": session.username,
                "messages": list(user_convs[key]),
                "request_id": request_id,
            },
            headers={REQUEST_ID_HEADER: request_id},
        )

    # ------------------------------------------------------------------
    # Admin Auth & Evolution Endpoints
    # ------------------------------------------------------------------

    @app.get("/api/admin/session")
    async def api_admin_session(request: Request, response: Response) -> dict[str, Any]:
        response.headers[REQUEST_ID_HEADER] = _new_request_id("asess")
        token = request.cookies.get(ADMIN_SESSION_COOKIE)
        session = state.admin_sessions.get(token) if token else None
        if session is None:
            session = state.new_admin_session(authenticated=False, username=None)
            response.set_cookie(
                key=ADMIN_SESSION_COOKIE,
                value=session.token,
                httponly=True,
                samesite="lax",
                path="/",
            )
        return _build_admin_session_payload(session)

    @app.post("/api/admin/login")
    async def api_admin_login(request: Request, body: _LoginBody) -> JSONResponse:
        request_id = _new_request_id("alogin")
        old_token = request.cookies.get(ADMIN_SESSION_COOKIE)
        session = state.admin_sessions.get(old_token) if old_token else None
        if session is None or not _verify_csrf(request, session.csrf_token):
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or missing CSRF token", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )

        admin_username, admin_password = cfg.admin_user
        if not (
            secrets.compare_digest(body.username, admin_username)
            and secrets.compare_digest(body.password, admin_password)
        ):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid admin credentials", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )

        state.admin_sessions.pop(session.token, None)
        rotated = state.new_admin_session(authenticated=True, username=admin_username)
        resp = JSONResponse(
            status_code=200,
            content=_build_admin_session_payload(rotated),
            headers={REQUEST_ID_HEADER: request_id},
        )
        resp.set_cookie(
            key=ADMIN_SESSION_COOKIE,
            value=rotated.token,
            httponly=True,
            samesite="lax",
            path="/",
        )
        return resp

    @app.post("/api/admin/logout")
    async def api_admin_logout(request: Request) -> JSONResponse:
        request_id = _new_request_id("alogout")
        token = request.cookies.get(ADMIN_SESSION_COOKIE)
        session = state.admin_sessions.get(token) if token else None
        if session is None or not _verify_csrf(request, session.csrf_token):
            return JSONResponse(
                status_code=403,
                content={"detail": "Invalid or missing CSRF token", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        state.admin_sessions.pop(session.token, None)
        resp = JSONResponse(
            status_code=200,
            content={"authenticated": False, "status": "logged_out", "request_id": request_id},
            headers={REQUEST_ID_HEADER: request_id},
        )
        resp.delete_cookie(key=ADMIN_SESSION_COOKIE, path="/")
        return resp

    def _require_admin(
        request: Request,
        *,
        check_csrf: bool = False,
    ) -> tuple[_AdminSession | None, int | None]:
        token = request.cookies.get(ADMIN_SESSION_COOKIE)
        session = state.admin_sessions.get(token) if token else None
        if session is None or not session.authenticated:
            return None, 401
        if check_csrf and not _verify_csrf(request, session.csrf_token):
            return None, 403
        return session, None

    @app.get("/api/admin/evolution/overview")
    async def api_admin_overview(request: Request) -> JSONResponse:
        request_id = _new_request_id("aovr")
        _, err_status = _require_admin(request, check_csrf=False)
        if err_status is not None:
            return JSONResponse(
                status_code=err_status,
                content={"detail": "Admin authentication required", "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        avg_turn = (
            round(state.total_server_turn_ms / state.total_chat_requests, 3)
            if state.total_chat_requests > 0
            else 0.0
        )
        active_users = sum(1 for s in state.user_sessions.values() if s.authenticated)
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "request_id": request_id,
                "metrics": {
                    "total_chat_requests": state.total_chat_requests,
                    "total_conflicts_409": state.total_conflicts_409,
                    "total_safety_handoffs": state.total_safety_handoffs,
                    "total_handoffs": state.total_handoffs,
                    "active_user_sessions": active_users,
                    "avg_server_turn_ms": avg_turn,
                },
                "recent_decisions": list(state.recent_decisions),
                "candidates": [
                    {
                        "id": "cand-rag-v2",
                        "name": "quality-retrieval-rerank-v2",
                        "status": "ready",
                    }
                ],
            },
            headers={REQUEST_ID_HEADER: request_id},
        )

    @app.post("/api/admin/evolution/simulate")
    async def api_admin_simulate(request: Request) -> JSONResponse:
        request_id = _new_request_id("asim")
        _, err_status = _require_admin(request, check_csrf=True)
        if err_status is not None:
            detail = "Admin authentication required" if err_status == 401 else "Invalid CSRF token"
            return JSONResponse(
                status_code=err_status,
                content={"detail": detail, "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}

        delay_ms = state.sample_latency_ms() * 0.5
        if delay_ms > 0.0:
            await asyncio.sleep(delay_ms / 1000.0)
        query_text = str(payload.get("query") or payload.get("message") or "耳机左耳没声音")
        outcome = _generate_chat_outcome(state, "admin", query_text, max(delay_ms, 5.0))
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "request_id": request_id,
                "simulation_id": f"sim-{secrets.token_hex(4)}",
                "decision_scope": outcome["decision_scope"],
                "answer_source": outcome["answer_source"],
                "predicted_latency_ms": outcome["server_turn_ms"],
                "passed": True,
            },
            headers={REQUEST_ID_HEADER: request_id},
        )

    @app.post("/api/admin/evolution/rehearse")
    async def api_admin_rehearse(request: Request) -> JSONResponse:
        request_id = _new_request_id("areh")
        _, err_status = _require_admin(request, check_csrf=True)
        if err_status is not None:
            detail = "Admin authentication required" if err_status == 401 else "Invalid CSRF token"
            return JSONResponse(
                status_code=err_status,
                content={"detail": detail, "request_id": request_id},
                headers={REQUEST_ID_HEADER: request_id},
            )
        try:
            payload = await request.json()
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}

        delay_ms = state.sample_latency_ms() * 0.6
        if delay_ms > 0.0:
            await asyncio.sleep(delay_ms / 1000.0)
        cases = payload.get("cases")
        case_count = len(cases) if isinstance(cases, list) and cases else 5
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "request_id": request_id,
                "rehearsal_id": f"reh-{secrets.token_hex(4)}",
                "candidate_id": str(payload.get("candidate_id") or "cand-rag-v2"),
                "cases_evaluated": case_count,
                "pass_rate": 1.0,
                "regression_detected": False,
            },
            headers={REQUEST_ID_HEADER: request_id},
        )

    # ------------------------------------------------------------------
    # OpenAI-Compatible LLM Gateway Endpoints
    # ------------------------------------------------------------------

    @app.get("/v1/models")
    async def v1_models(response: Response) -> dict[str, Any]:
        response.headers[REQUEST_ID_HEADER] = _new_request_id("mod")
        created = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": "deepseek-chat", "object": "model", "created": created, "owned_by": "mock"},
                {"id": "gpt-4o-mini", "object": "model", "created": created, "owned_by": "mock"},
            ],
        }

    @app.post("/v1/chat/completions")
    async def v1_chat_completions(body: _ChatCompletionsBody) -> Response:
        request_id = _new_request_id("llm")
        state.total_llm_requests += 1

        fault_status = state.maybe_fault_status()
        if fault_status == 429:
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "message": "Rate limit exceeded for LLM gateway mock",
                        "type": "rate_limit_error",
                        "code": "rate_limit_exceeded",
                    }
                },
                headers={REQUEST_ID_HEADER: request_id},
            )
        if fault_status == 502:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Upstream LLM provider returned 502 Bad Gateway",
                        "type": "server_error",
                        "code": "bad_gateway",
                    }
                },
                headers={REQUEST_ID_HEADER: request_id},
            )

        prompt_chars = sum(len(str(msg.get("content", ""))) for msg in body.messages)
        prompt_tokens = max(4, prompt_chars // 2 + 8)
        target_tokens = (
            min(cfg.stream_tokens, body.max_tokens)
            if body.max_tokens is not None
            else cfg.stream_tokens
        )
        tokens = _select_llm_tokens(target_tokens)
        completion_tokens = len(tokens)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

        if body.stream:

            async def _event_stream() -> AsyncIterator[str]:
                if cfg.stream_ttft_ms > 0.0:
                    await asyncio.sleep(cfg.stream_ttft_ms / 1000.0)
                for idx, token_text in enumerate(tokens):
                    if idx > 0 and cfg.stream_token_delay_ms > 0.0:
                        await asyncio.sleep(cfg.stream_token_delay_ms / 1000.0)
                    delta: dict[str, Any] = {"content": token_text}
                    if idx == 0:
                        delta = {"role": "assistant", "content": token_text}
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": body.model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

                finish_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(finish_chunk, ensure_ascii=False)}\n\n"

                usage_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [],
                    "usage": usage,
                }
                yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                _event_stream(),
                media_type="text/event-stream",
                headers={
                    REQUEST_ID_HEADER: request_id,
                    "Cache-Control": "no-cache",
                },
            )

        delay_ms = state.sample_latency_ms()
        if delay_ms > 0.0:
            await asyncio.sleep(delay_ms / 1000.0)

        return JSONResponse(
            status_code=200,
            content={
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": body.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "".join(tokens),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            },
            headers={REQUEST_ID_HEADER: request_id},
        )

    return app
