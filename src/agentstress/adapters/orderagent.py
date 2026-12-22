"""OrderAgent HTTP protocol adapter with isolated per-VU cookies and CSRF rotation."""

from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import quote

import httpx

from agentstress.adapters._common import classify_error, resolve_httpx_verify
from agentstress.config import TargetConfig
from agentstress.models import RequestRecord


def _extract_error_detail(
    parsed: Any,
    status_code: int | None,
    exc: Exception | None,
) -> str | None:
    """Build a concise, secret-free error detail string."""
    if exc is not None:
        return f"{type(exc).__name__}: {exc}"[:500]
    if isinstance(parsed, dict):
        for key in ("detail", "message", "error"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:500]
            if isinstance(val, dict):
                msg = val.get("message") or val.get("detail")
                if isinstance(msg, str) and msg.strip():
                    return msg.strip()[:500]
    if status_code is not None:
        return f"Unexpected HTTP status {status_code}"
    return "Request failed without response"


class OrderAgentClient:
    """Async HTTP client wrapping an isolated per-VU session for OrderAgent.

    Each VU owns a dedicated ``httpx.AsyncClient`` and cookie jar so sessions,
    CSRF tokens, and conversation IDs remain strictly isolated across VUs.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 60.0,
        connect_timeout_seconds: float = 10.0,
        max_connections: int = 20,
        max_keepalive_connections: int = 10,
        verify_tls: bool = True,
        extra_headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        cleaned_url = base_url.rstrip("/")
        self.base_url: str = cleaned_url
        self.origin: str = cleaned_url
        self._extra_headers: dict[str, str] = dict(extra_headers) if extra_headers else {}

        self.csrf_token: str | None = None
        self.admin_csrf_token: str | None = None
        self.conversation_id: str | None = None
        self.username: str | None = None
        self.user_id: str | None = None
        self.authenticated: bool = False
        self.admin_authenticated: bool = False

        timeout = httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds)
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
        )
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            limits=limits,
            verify=resolve_httpx_verify(verify_tls, self.base_url),
            cookies=httpx.Cookies(),
            transport=transport,
        )

    @classmethod
    def from_target_config(
        cls,
        target: TargetConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> OrderAgentClient:
        """Instantiate an isolated OrderAgentClient from a TargetConfig."""
        return cls(
            base_url=target.base_url,
            timeout_seconds=target.timeout_seconds,
            connect_timeout_seconds=target.connect_timeout_seconds,
            max_connections=target.max_connections,
            max_keepalive_connections=target.max_keepalive_connections,
            verify_tls=target.verify_tls,
            extra_headers=target.extra_headers,
            transport=transport,
        )

    async def __aenter__(self) -> OrderAgentClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient and release connections."""
        await self._client.aclose()

    def _build_headers(
        self,
        method: str,
        *,
        admin: bool = False,
        has_json_body: bool = False,
    ) -> dict[str, str]:
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Origin": self.origin,
        }
        if self._extra_headers:
            headers.update(self._extra_headers)
        if has_json_body:
            headers["Content-Type"] = "application/json"
        # Real OrderAgent validates X-CSRF-Token on all authenticated endpoints,
        # including authenticated GET routes (/api/conversations, /api/admin/evolution/overview).
        token = self.admin_csrf_token if admin else self.csrf_token
        if token:
            headers["X-CSRF-Token"] = token
        return headers

    def _update_session_state(self, data: Any, *, admin: bool) -> None:
        """Update CSRF token, auth flags, identity, and conversation state from session JSON."""
        if not isinstance(data, dict):
            return

        csrf = data.get("csrf_token")
        if isinstance(csrf, str) and csrf:
            if admin:
                self.admin_csrf_token = csrf
            else:
                self.csrf_token = csrf

        auth_flag = data.get("authenticated")
        if isinstance(auth_flag, bool):
            if admin:
                self.admin_authenticated = auth_flag
            else:
                self.authenticated = auth_flag

        if admin:
            return

        conv = data.get("conversation_id") or data.get("active_conversation_id")
        if not conv and isinstance(data.get("conversation"), dict):
            conv = data["conversation"].get("id")
        if isinstance(conv, str) and conv:
            self.conversation_id = conv

        uname = data.get("username")
        uid = data.get("user_id")
        user_obj = data.get("user")
        if isinstance(user_obj, dict):
            if not uname:
                uname = user_obj.get("username")
            if uid is None:
                uid = user_obj.get("user_id") if user_obj.get("user_id") is not None else (
                    user_obj.get("id")
                )

        if isinstance(uname, str) and uname:
            self.username = uname
        if uid is not None and str(uid):
            self.user_id = str(uid)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        endpoint: str | None = None,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        step: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        admin: bool = False,
        expected_statuses: set[int] | None = None,
        conversation_id: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> tuple[RequestRecord, Any]:
        """Execute a single timed HTTP request and emit a structured RequestRecord."""
        upper_method = method.upper()
        expected = expected_statuses if expected_statuses is not None else {200}
        body_bytes: bytes | None = None
        if json_body is not None:
            body_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")

        headers = self._build_headers(
            upper_method,
            admin=admin,
            has_json_body=body_bytes is not None,
        )
        bytes_sent = len(body_bytes) if body_bytes is not None else 0
        bytes_received = 0
        status_code: int | None = None
        parsed: Any = None
        request_id: str | None = None
        exc: Exception | None = None

        started_at = time.time()
        t0 = time.perf_counter()
        try:
            response = await self._client.request(
                upper_method,
                path,
                content=body_bytes,
                params=params,
                headers=headers,
            )
            status_code = response.status_code
            bytes_received = len(response.content)
            request_id = response.headers.get("x-request-id") or None
            if response.content:
                try:
                    parsed = response.json()
                except (ValueError, json.JSONDecodeError):
                    parsed = None
            if request_id is None and isinstance(parsed, dict):
                raw_rid = parsed.get("request_id")
                if isinstance(raw_rid, str) and raw_rid:
                    request_id = raw_rid
        except Exception as err:
            exc = err

        latency_ms = (time.perf_counter() - t0) * 1000.0
        ended_at = started_at + (latency_ms / 1000.0)

        expected_status = exc is None and status_code is not None and status_code in expected
        success = exc is None and expected_status
        error_category = classify_error(status_code, exc, expected=expected_status)
        error_detail = None if success else _extract_error_detail(parsed, status_code, exc)

        resolved_conv_id = conversation_id
        if resolved_conv_id is None and isinstance(parsed, dict):
            raw_conv = parsed.get("conversation_id")
            if isinstance(raw_conv, str) and raw_conv:
                resolved_conv_id = raw_conv
        if resolved_conv_id is None and not admin:
            resolved_conv_id = self.conversation_id

        record = RequestRecord(
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=step,
            method=upper_method,
            endpoint=endpoint or path,
            started_at=started_at,
            ended_at=ended_at,
            latency_ms=latency_ms,
            status_code=status_code,
            success=success,
            expected_status=expected_status,
            error_category=error_category,
            error_detail=error_detail,
            request_id=request_id,
            conversation_id=resolved_conv_id,
            bytes_sent=bytes_sent,
            bytes_received=bytes_received,
            tags=dict(tags) if tags else {},
        )
        return record, parsed

    async def health(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """GET /api/health."""
        rec, parsed = await self._request(
            "GET",
            "/api/health",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="health",
        )
        return rec, parsed if isinstance(parsed, dict) else None

    async def catalog(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """GET /api/catalog."""
        rec, parsed = await self._request(
            "GET",
            "/api/catalog",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="catalog",
        )
        return rec, parsed if isinstance(parsed, dict) else None

    async def fetch_session(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        *,
        admin: bool = False,
        step: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """GET /api/session or /api/admin/session and sync CSRF + conversation_id."""
        path = "/api/admin/session" if admin else "/api/session"
        default_step = "admin_session" if admin else "session"
        rec, parsed = await self._request(
            "GET",
            path,
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=step or default_step,
            admin=admin,
            tags=tags,
        )
        if rec.success and isinstance(parsed, dict):
            self._update_session_state(parsed, admin=admin)
            if not admin and self.conversation_id and rec.conversation_id is None:
                rec.conversation_id = self.conversation_id
        return rec, parsed if isinstance(parsed, dict) else None

    async def login(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        username: str,
        password: str,
        *,
        admin: bool = False,
    ) -> tuple[list[RequestRecord], bool]:
        """Execute OrderAgent's 3-step login and CSRF rotation handshake.

        1. ``GET /api/[admin/]session`` to obtain initial CSRF token and session cookie.
        2. ``POST /api/[admin/]login`` with credentials, ``Origin``, and ``X-CSRF-Token``.
        3. ``GET /api/[admin/]session`` to acquire rotated CSRF token & initial ``conversation_id``.
        """
        records: list[RequestRecord] = []
        prefix = "admin_" if admin else ""

        rec_init, _ = await self.fetch_session(
            run_id,
            vu_id,
            iteration,
            scenario,
            admin=admin,
            step=f"{prefix}login_session_init",
        )
        records.append(rec_init)
        if not rec_init.success:
            return records, False

        login_path = "/api/admin/login" if admin else "/api/login"
        rec_login, login_data = await self._request(
            "POST",
            login_path,
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=f"{prefix}login",
            json_body={"username": username, "password": password},
            admin=admin,
        )
        records.append(rec_login)
        if not rec_login.success:
            return records, False

        if isinstance(login_data, dict):
            self._update_session_state(login_data, admin=admin)

        rec_confirm, confirm_data = await self.fetch_session(
            run_id,
            vu_id,
            iteration,
            scenario,
            admin=admin,
            step=f"{prefix}login_session_confirm",
        )
        records.append(rec_confirm)
        if not rec_confirm.success:
            return records, False

        if isinstance(confirm_data, dict) and isinstance(confirm_data.get("authenticated"), bool):
            ok = bool(confirm_data["authenticated"])
        else:
            ok = True

        if admin:
            self.admin_authenticated = ok
        else:
            self.authenticated = ok
            if ok and not self.username:
                self.username = username

        return records, ok

    async def logout(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        *,
        admin: bool = False,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """POST /api/logout or /api/admin/logout."""
        path = "/api/admin/logout" if admin else "/api/logout"
        step = "admin_logout" if admin else "logout"
        rec, parsed = await self._request(
            "POST",
            path,
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=step,
            admin=admin,
        )
        if rec.success:
            if admin:
                self.admin_authenticated = False
                self.admin_csrf_token = None
            else:
                self.authenticated = False
                self.csrf_token = None
                self.conversation_id = None
                self.username = None
                self.user_id = None
        return rec, parsed if isinstance(parsed, dict) else None

    async def chat(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        message: str,
        *,
        message_id: str | None = None,
        conversation_id: str | None = None,
        expected_statuses: set[int] | None = None,
        step: str = "chat",
        tags: dict[str, str] | None = None,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """POST /api/chat and update ``self.conversation_id`` on HTTP 200."""
        conv_id = conversation_id if conversation_id is not None else self.conversation_id
        payload: dict[str, Any] = {"message": message}
        if message_id is not None:
            payload["message_id"] = message_id
        if conv_id is not None:
            payload["conversation_id"] = conv_id

        rec, parsed = await self._request(
            "POST",
            "/api/chat",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=step,
            json_body=payload,
            admin=False,
            expected_statuses=expected_statuses,
            conversation_id=conv_id,
            tags=tags,
        )
        if rec.status_code == 200 and isinstance(parsed, dict):
            new_conv = parsed.get("conversation_id")
            if isinstance(new_conv, str) and new_conv:
                self.conversation_id = new_conv
                rec.conversation_id = new_conv
        return rec, parsed if isinstance(parsed, dict) else None

    async def reset(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """POST /api/reset to start a fresh conversation."""
        rec, parsed = await self._request(
            "POST",
            "/api/reset",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="reset",
            admin=False,
        )
        if rec.status_code == 200 and isinstance(parsed, dict):
            new_conv = parsed.get("conversation_id")
            if isinstance(new_conv, str) and new_conv:
                self.conversation_id = new_conv
                rec.conversation_id = new_conv
            else:
                # Real OrderAgent POST /api/reset returns {"ok": true} after rotating the
                # server-side conversation_id; drop stale client-side ID to avoid 409 ChatConflict.
                self.conversation_id = None
                rec.conversation_id = None
            new_csrf = parsed.get("csrf_token")
            if isinstance(new_csrf, str) and new_csrf:
                self.csrf_token = new_csrf
        return rec, parsed if isinstance(parsed, dict) else None

    async def list_conversations(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        *,
        limit: int = 20,
    ) -> tuple[RequestRecord, dict[str, Any] | list[Any] | None]:
        """GET /api/conversations?limit=<limit>."""
        rec, parsed = await self._request(
            "GET",
            "/api/conversations",
            endpoint="/api/conversations",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="list_conversations",
            params={"limit": limit},
            admin=False,
        )
        if isinstance(parsed, (dict, list)):
            return rec, parsed
        return rec, None

    async def get_conversation(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        key: str,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """GET /api/conversations/{key}."""
        encoded_key = quote(key, safe="")
        rec, parsed = await self._request(
            "GET",
            f"/api/conversations/{encoded_key}",
            endpoint="/api/conversations/{key}",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="get_conversation",
            admin=False,
            conversation_id=key,
        )
        return rec, parsed if isinstance(parsed, dict) else None

    async def admin_overview(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """GET /api/admin/evolution/overview."""
        rec, parsed = await self._request(
            "GET",
            "/api/admin/evolution/overview",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="admin_overview",
            admin=True,
        )
        return rec, parsed if isinstance(parsed, dict) else None

    async def admin_simulate(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        *,
        category: str,
        issue: str,
        environment: str = "",
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """POST /api/admin/evolution/simulate."""
        payload = {
            "category": category,
            "issue": issue,
            "environment": environment,
        }
        rec, parsed = await self._request(
            "POST",
            "/api/admin/evolution/simulate",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="admin_simulate",
            json_body=payload,
            admin=True,
            tags={"category": category},
        )
        return rec, parsed if isinstance(parsed, dict) else None

    async def admin_rehearse(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """POST /api/admin/evolution/rehearse."""
        rec, parsed = await self._request(
            "POST",
            "/api/admin/evolution/rehearse",
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step="admin_rehearse",
            admin=True,
        )
        return rec, parsed if isinstance(parsed, dict) else None
