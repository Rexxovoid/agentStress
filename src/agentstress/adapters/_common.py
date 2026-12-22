"""Shared adapter utilities: error classification and OrderAgent credential loading."""

from __future__ import annotations

import json
import ssl
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

from agentstress.config import AccountCredential
from agentstress.models import ErrorCategory


@lru_cache(maxsize=1)
def _cached_default_ssl_context() -> ssl.SSLContext:
    """Build and cache one process-wide default SSLContext.

    Avoids repeated synchronous OS root-CA store loads inside the asyncio event loop
    when spawning many per-VU ``httpx.AsyncClient`` instances concurrently.
    """
    return ssl.create_default_context()


def resolve_httpx_verify(verify_tls: bool, base_url: str = "") -> ssl.SSLContext | bool:
    """Return a cached SSLContext (or False for plain HTTP / disabled TLS verify)."""
    if not verify_tls:
        return False
    if base_url.lower().startswith("http://"):
        return False
    return _cached_default_ssl_context()

_STATUS_ERROR_MAP: dict[int, ErrorCategory] = {
    401: "http_401",
    403: "http_403",
    404: "http_404",
    409: "http_409",
    422: "http_422",
    429: "http_429",
    502: "http_502",
    503: "http_503",
}


def classify_error(
    status_code: int | None,
    exc: Exception | None = None,
    expected: bool = True,
) -> ErrorCategory:
    """Map an HTTP status code and/or exception to a canonical ErrorCategory.

    Returns ``"none"`` when ``expected`` is True, ``status_code`` is present,
    and no exception occurred.
    """
    if exc is not None:
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            return "timeout"
        if isinstance(
            exc,
            (
                httpx.ProtocolError,
                httpx.DecodingError,
                httpx.UnsupportedProtocol,
                json.JSONDecodeError,
            ),
        ):
            return "protocol_error"
        if isinstance(
            exc,
            (
                httpx.ConnectError,
                httpx.ProxyError,
                httpx.NetworkError,
                ConnectionError,
            ),
        ):
            return "connect_error"
        if isinstance(exc, AssertionError):
            return "assertion_failed"
        return "unknown_error"

    if status_code is None:
        return "unknown_error"

    if expected:
        return "none"

    if status_code in _STATUS_ERROR_MAP:
        return _STATUS_ERROR_MAP[status_code]
    if 500 <= status_code < 600:
        return "http_5xx"
    if 400 <= status_code < 500:
        return "http_4xx"
    return "assertion_failed"


def _parse_account_entry(
    raw: Any,
    *,
    default_role: str,
    source: Path,
    label: str,
) -> AccountCredential:
    """Safely parse a single credential entry without ever leaking secrets in errors."""
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid credential entry ({label}) in {source}: expected object")

    username = raw.get("username")
    password = raw.get("password")
    if not isinstance(username, str) or not username.strip():
        raise ValueError(
            f"Invalid credential entry ({label}) in {source}: missing non-empty 'username'"
        )
    if not isinstance(password, str) or not password:
        raise ValueError(
            f"Invalid credential entry ({label}) in {source}: missing non-empty 'password'"
        )

    role_raw = raw.get("role")
    role = str(role_raw).strip() if isinstance(role_raw, str) and role_raw.strip() else default_role

    order_ids: list[str] = []
    seen: set[str] = set()
    for field_name in ("order_ids", "example_order_ids"):
        candidate = raw.get(field_name)
        if isinstance(candidate, list):
            for item in candidate:
                if item is None:
                    continue
                val = str(item).strip()
                if val and val not in seen:
                    seen.add(val)
                    order_ids.append(val)

    try:
        return AccountCredential(
            username=username.strip(),
            password=password,
            role=role,
            order_ids=order_ids,
        )
    except Exception as exc:
        raise ValueError(
            f"Credential validation failed for entry ({label}) in {source}"
        ) from exc


def load_orderagent_credentials(
    credentials_file: str | Path,
) -> tuple[list[AccountCredential], AccountCredential | None]:
    """Load OrderAgent user and optional admin credentials from a JSON file.

    Supports:
    - Top-level JSON list of account dicts (``role == "admin"`` separated as admin).
    - Top-level JSON dict with ``"accounts"`` list and/or ``"users"`` list and/or
      ``"admin"`` dict (or list of admin dicts).
    - Both ``"order_ids"`` and ``"example_order_ids"`` fields on account objects.

    Passwords are never printed or included in raised error messages.
    """
    path = Path(credentials_file)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"Credentials file not found or unreadable: {path}") from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in credentials file {path}") from exc

    users: list[AccountCredential] = []
    admin: AccountCredential | None = None

    def _collect(entries: Any, *, default_role: str, section: str) -> None:
        nonlocal admin
        if not isinstance(entries, list):
            raise ValueError(f"Expected list for '{section}' in credentials file {path}")
        for idx, item in enumerate(entries):
            cred = _parse_account_entry(
                item,
                default_role=default_role,
                source=path,
                label=f"{section}[{idx}]",
            )
            if cred.role.lower() == "admin":
                if admin is None:
                    admin = cred
            else:
                users.append(cred)

    if isinstance(payload, list):
        _collect(payload, default_role="user", section="root")
    elif isinstance(payload, dict):
        matched_section = False
        if "accounts" in payload and payload["accounts"] is not None:
            matched_section = True
            _collect(payload["accounts"], default_role="user", section="accounts")
        if "users" in payload and payload["users"] is not None:
            matched_section = True
            _collect(payload["users"], default_role="user", section="users")
        if "admin" in payload and payload["admin"] is not None:
            matched_section = True
            admin_raw = payload["admin"]
            if isinstance(admin_raw, dict):
                admin = _parse_account_entry(
                    admin_raw,
                    default_role="admin",
                    source=path,
                    label="admin",
                )
            elif isinstance(admin_raw, list):
                for idx, item in enumerate(admin_raw):
                    parsed = _parse_account_entry(
                        item,
                        default_role="admin",
                        source=path,
                        label=f"admin[{idx}]",
                    )
                    if admin is None:
                        admin = parsed
            else:
                raise ValueError(f"Expected object or list for 'admin' in credentials file {path}")
        if not matched_section:
            raise ValueError(
                f"Credentials file {path} must contain 'accounts', 'users', or 'admin' keys"
            )
    else:
        raise ValueError(f"Invalid credentials file {path}: expected JSON list or object")

    return users, admin
