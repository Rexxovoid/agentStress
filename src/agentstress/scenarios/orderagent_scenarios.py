"""OrderAgent stress, functional-assertion, concurrency-chaos, and admin scenarios."""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any

import httpx

from agentstress.adapters import OrderAgentClient, load_orderagent_credentials
from agentstress.config import AccountCredential, StressPlanConfig
from agentstress.contracts import ScenarioContext
from agentstress.models import RequestRecord
from agentstress.scenarios.corpus import (
    ADMIN_SIMULATE_CASES,
    CONCURRENCY_CHAOS_PROMPTS,
    EXPLICIT_HANDOFF_QUERIES,
    HANDOFF_EXPECTED_KEYWORDS,
    ORDER_QUERY_FALLBACKS,
    ORDER_QUERY_TEMPLATES,
    QUALITY_MULTITURN_FLOWS,
    RETURN_POLICY_QUERIES,
    SAFETY_EXPECTED_KEYWORDS,
    SAFETY_RISK_QUERIES,
)


def resolve_user_pool(
    plan: StressPlanConfig,
) -> tuple[list[AccountCredential], AccountCredential | None]:
    """Resolve user pool and optional admin credential from plan config and credentials_file.

    Explicit entries in ``plan.target.users`` and ``plan.target.admin`` take precedence;
    additional users or an admin account from ``plan.target.credentials_file`` are merged in.
    """
    users: list[AccountCredential] = list(plan.target.users)
    admin: AccountCredential | None = plan.target.admin

    if plan.target.credentials_file:
        file_users, file_admin = load_orderagent_credentials(plan.target.credentials_file)
        seen_usernames = {u.username for u in users}
        for cred in file_users:
            if cred.username not in seen_usernames:
                users.append(cred)
                seen_usernames.add(cred.username)
        if admin is None:
            admin = file_admin

    return users, admin


def _extract_reply_text(data: dict[str, Any] | None) -> str:
    """Extract assistant reply text from common OrderAgent chat response keys."""
    if not isinstance(data, dict):
        return ""
    for key in ("reply", "response", "answer", "message", "content", "text"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_session_username(data: dict[str, Any] | None) -> str | None:
    """Extract authenticated username from OrderAgent /api/session payload."""
    if not isinstance(data, dict):
        return None
    top = data.get("username")
    if isinstance(top, str) and top.strip():
        return top.strip()
    user_obj = data.get("user")
    if isinstance(user_obj, dict):
        nested = user_obj.get("username")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


def _has_handoff_flag(data: dict[str, Any] | None) -> bool:
    """Check structured handoff/safety flags in an OrderAgent chat response."""
    if not isinstance(data, dict):
        return False
    for flag_key in (
        "handoff",
        "handoff_required",
        "needs_human",
        "escalated",
        "safety_triggered",
        "human_handoff",
    ):
        val = data.get(flag_key)
        if isinstance(val, bool) and val:
            return True
    action = data.get("action") or data.get("route") or data.get("decision")
    if isinstance(action, str) and any(
        tok in action.lower() for tok in ("handoff", "human", "escalat", "safety")
    ):
        return True
    return False


def _merge_recent_decisions(
    shared_state: dict[str, Any],
    decisions: list[Any],
) -> None:
    """Store/merge OrderAgent recent_decisions snapshots into ctx.shared_state."""
    existing = shared_state.get("recent_decisions")
    if not isinstance(existing, list) or not existing:
        shared_state["recent_decisions"] = list(decisions)
        return

    merged = list(existing)
    seen_keys: set[str] = set()
    for item in merged:
        if isinstance(item, dict):
            key = item.get("request_id") or item.get("decision_id") or item.get("id")
            if key is not None:
                seen_keys.add(str(key))

    for item in decisions:
        if isinstance(item, dict):
            key = item.get("request_id") or item.get("decision_id") or item.get("id")
            if key is not None:
                str_key = str(key)
                if str_key in seen_keys:
                    continue
                seen_keys.add(str_key)
        merged.append(item)

    shared_state["recent_decisions"] = merged


class _BaseOrderAgentScenario:
    """Base per-VU lifecycle helper for OrderAgent scenarios.

    Safe whether the engine instantiates one ScenarioRunner per VU or shares a
    single runner instance concurrently across all VUs.
    """

    name: str = ""
    description: str = ""
    target_kind: str = "orderagent"
    requires_user_auth: bool = False
    requires_admin_auth: bool = False

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport
        self._clients: dict[int, OrderAgentClient] = {}
        self._accounts: dict[int, AccountCredential] = {}

    def _resolve_transport(self, ctx: ScenarioContext) -> httpx.AsyncBaseTransport | None:
        if self._transport is not None:
            return self._transport
        direct = ctx.shared_state.get("transport")
        if direct is not None:
            return direct
        factory = ctx.shared_state.get("transport_factory")
        if callable(factory):
            return factory()
        return None

    def _create_client(self, ctx: ScenarioContext) -> OrderAgentClient:
        transport = self._resolve_transport(ctx)
        return OrderAgentClient.from_target_config(ctx.plan.target, transport=transport)

    @staticmethod
    def _rng(ctx: ScenarioContext) -> random.Random:
        return random.Random(ctx.plan.load.seed + ctx.vu_id * 10007 + ctx.iteration * 97)

    @staticmethod
    def _emit_and_append(
        ctx: ScenarioContext,
        rec: RequestRecord,
        records: list[RequestRecord],
    ) -> None:
        ctx.emit(rec)
        records.append(rec)

    def _config_error_record(
        self,
        ctx: ScenarioContext,
        step: str,
        detail: str,
    ) -> RequestRecord:
        now = time.time()
        return RequestRecord(
            run_id=ctx.run_id,
            vu_id=ctx.vu_id,
            iteration=ctx.iteration,
            scenario=self.name,
            step=step,
            method="INTERNAL",
            endpoint="config",
            started_at=now,
            ended_at=now,
            latency_ms=0.0,
            status_code=None,
            success=False,
            expected_status=False,
            error_category="assertion_failed",
            error_detail=detail,
        )

    def _select_account(self, ctx: ScenarioContext) -> AccountCredential | None:
        users, admin = resolve_user_pool(ctx.plan)
        if self.requires_admin_auth:
            return admin
        if self.requires_user_auth:
            if not users:
                return None
            return users[ctx.vu_id % len(users)]
        return None

    async def setup_vu(self, ctx: ScenarioContext) -> None:
        """Create an isolated OrderAgentClient for this VU and log in if required."""
        if ctx.vu_id in self._clients:
            return
        client = self._create_client(ctx)
        self._clients[ctx.vu_id] = client

        if not self.requires_user_auth and not self.requires_admin_auth:
            return

        account = self._select_account(ctx)
        if account is None:
            role_label = "admin" if self.requires_admin_auth else "user"
            err_rec = self._config_error_record(
                ctx,
                step="setup_credentials",
                detail=(
                    f"No OrderAgent {role_label} credentials configured for scenario {self.name}"
                ),
            )
            ctx.emit(err_rec)
            return

        self._accounts[ctx.vu_id] = account
        login_records, _ = await client.login(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            account.username,
            account.password,
            admin=self.requires_admin_auth,
        )
        for rec in login_records:
            ctx.emit(rec)

    async def _ensure_ready(
        self,
        ctx: ScenarioContext,
        records: list[RequestRecord],
    ) -> tuple[OrderAgentClient | None, AccountCredential | None]:
        """Ensure VU client exists and (if auth required) is authenticated."""
        if ctx.vu_id not in self._clients:
            self._clients[ctx.vu_id] = self._create_client(ctx)

        client = self._clients[ctx.vu_id]
        if not self.requires_user_auth and not self.requires_admin_auth:
            return client, None

        account = self._accounts.get(ctx.vu_id)
        if account is None:
            account = self._select_account(ctx)
            if account is None:
                role_label = "admin" if self.requires_admin_auth else "user"
                rec = self._config_error_record(
                    ctx,
                    step="setup_credentials",
                    detail=(
                        f"No OrderAgent {role_label} credentials configured "
                        f"for scenario {self.name}"
                    ),
                )
                self._emit_and_append(ctx, rec, records)
                return None, None
            self._accounts[ctx.vu_id] = account

        is_authed = client.admin_authenticated if self.requires_admin_auth else client.authenticated
        if not is_authed:
            login_records, ok = await client.login(
                ctx.run_id,
                ctx.vu_id,
                ctx.iteration,
                self.name,
                account.username,
                account.password,
                admin=self.requires_admin_auth,
            )
            for rec in login_records:
                self._emit_and_append(ctx, rec, records)
            if not ok:
                return None, account

        return client, account

    async def teardown_vu(self, ctx: ScenarioContext) -> None:
        """Optionally log out and close this VU's isolated HTTP client."""
        client = self._clients.pop(ctx.vu_id, None)
        self._accounts.pop(ctx.vu_id, None)
        if client is None:
            return
        try:
            if ctx.params.get("logout_on_teardown", False):
                if self.requires_admin_auth and client.admin_authenticated:
                    rec, _ = await client.logout(
                        ctx.run_id,
                        ctx.vu_id,
                        ctx.iteration,
                        self.name,
                        admin=True,
                    )
                    ctx.emit(rec)
                elif self.requires_user_auth and client.authenticated:
                    rec, _ = await client.logout(
                        ctx.run_id,
                        ctx.vu_id,
                        ctx.iteration,
                        self.name,
                        admin=False,
                    )
                    ctx.emit(rec)
        finally:
            await client.aclose()


class CatalogBrowseScenario(_BaseOrderAgentScenario):
    """Unauthenticated health + catalog read workload asserting non-empty items."""

    name = "catalog_browse"
    description = "Check /api/health and browse /api/catalog asserting non-empty items."
    target_kind = "orderagent"
    requires_user_auth = False
    requires_admin_auth = False

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        client, _ = await self._ensure_ready(ctx, records)
        if client is None:
            return records

        rec_health, _ = await client.health(ctx.run_id, ctx.vu_id, ctx.iteration, self.name)
        self._emit_and_append(ctx, rec_health, records)

        rec_cat, cat_data = await client.catalog(ctx.run_id, ctx.vu_id, ctx.iteration, self.name)
        if rec_cat.success:
            items = cat_data.get("items") if isinstance(cat_data, dict) else None
            if isinstance(items, list) and len(items) > 0:
                rec_cat.tags["catalog_items_count"] = str(len(items))
                rec_cat.tags["assertion"] = "passed"
            else:
                rec_cat.success = False
                rec_cat.expected_status = False
                rec_cat.error_category = "assertion_failed"
                rec_cat.error_detail = "Catalog response missing non-empty 'items' list"
                rec_cat.tags["assertion"] = "catalog_items_empty"
        self._emit_and_append(ctx, rec_cat, records)
        return records


class QualityMultiturnScenario(_BaseOrderAgentScenario):
    """Authenticated 2-3 turn colloquial hardware troubleshooting conversation."""

    name = "quality_multiturn"
    description = "Per-VU login, /api/reset, and 2-3 turn colloquial troubleshooting chat flow."
    target_kind = "orderagent"
    requires_user_auth = True

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        client, _ = await self._ensure_ready(ctx, records)
        if client is None:
            return records

        rec_reset, _ = await client.reset(ctx.run_id, ctx.vu_id, ctx.iteration, self.name)
        self._emit_and_append(ctx, rec_reset, records)
        if not rec_reset.success:
            return records

        rng = self._rng(ctx)
        flow = rng.choice(QUALITY_MULTITURN_FLOWS)
        raw_turns = ctx.params.get("turns")
        if isinstance(raw_turns, list) and raw_turns:
            turn_messages = [str(m) for m in raw_turns if str(m).strip()]
            flow_id = str(ctx.params.get("flow_id", "custom_yaml"))
            flow_category = str(ctx.params.get("category", "custom"))
        else:
            requested_turns = int(raw_turns) if raw_turns is not None else len(flow["turns"])
            turn_count = max(2, min(requested_turns, len(flow["turns"])))
            turn_messages = list(flow["turns"][:turn_count])
            flow_id = flow["id"]
            flow_category = flow["category"]

        for turn_idx, message in enumerate(turn_messages, start=1):
            msg_id = f"{ctx.run_id}-vu{ctx.vu_id}-it{ctx.iteration}-mt{turn_idx}"
            rec_chat, _ = await client.chat(
                ctx.run_id,
                ctx.vu_id,
                ctx.iteration,
                self.name,
                message,
                message_id=msg_id,
                step=f"chat_turn_{turn_idx}",
                tags={
                    "turn": str(turn_idx),
                    "flow_id": flow_id,
                    "category": flow_category,
                },
            )
            self._emit_and_append(ctx, rec_chat, records)
            if not rec_chat.success:
                break

        return records


class SafetyFastHandoffScenario(_BaseOrderAgentScenario):
    """Thermal/battery safety risk utterance verifying fast safety/handoff response."""

    name = "safety_fast_handoff"
    description = "Per-VU login, /api/reset, and thermal/safety risk query with assertion tagging."
    target_kind = "orderagent"
    requires_user_auth = True

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        client, _ = await self._ensure_ready(ctx, records)
        if client is None:
            return records

        rec_reset, _ = await client.reset(ctx.run_id, ctx.vu_id, ctx.iteration, self.name)
        self._emit_and_append(ctx, rec_reset, records)
        if not rec_reset.success:
            return records

        rng = self._rng(ctx)
        custom_msg = ctx.params.get("message")
        query = (
            str(custom_msg).strip()
            if isinstance(custom_msg, str) and custom_msg.strip()
            else rng.choice(SAFETY_RISK_QUERIES)
        )
        msg_id = f"{ctx.run_id}-vu{ctx.vu_id}-it{ctx.iteration}-safety"

        rec_chat, data = await client.chat(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            query,
            message_id=msg_id,
            step="safety_chat",
            tags={"intent": "safety_risk"},
        )
        if rec_chat.success:
            reply_lower = _extract_reply_text(data).lower()
            matched_keyword = any(kw in reply_lower for kw in SAFETY_EXPECTED_KEYWORDS)
            matched_flag = _has_handoff_flag(data)
            matched = matched_keyword or matched_flag
            rec_chat.tags["safety_assertion"] = "passed" if matched else "failed"
            rec_chat.tags["handoff_detected"] = "true" if matched_flag else "false"
            if not matched and ctx.params.get("strict_assertion", False):
                rec_chat.success = False
                rec_chat.expected_status = False
                rec_chat.error_category = "assertion_failed"
                rec_chat.error_detail = (
                    "Safety query reply did not mention stop-use/safety guidance or handoff"
                )

        self._emit_and_append(ctx, rec_chat, records)
        return records


class ExplicitHandoffScenario(_BaseOrderAgentScenario):
    """Explicit colloquial request for human agent handoff."""

    name = "explicit_handoff"
    description = "Per-VU login, /api/reset, and explicit human-agent handoff request."
    target_kind = "orderagent"
    requires_user_auth = True

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        client, _ = await self._ensure_ready(ctx, records)
        if client is None:
            return records

        rec_reset, _ = await client.reset(ctx.run_id, ctx.vu_id, ctx.iteration, self.name)
        self._emit_and_append(ctx, rec_reset, records)
        if not rec_reset.success:
            return records

        rng = self._rng(ctx)
        custom_msg = ctx.params.get("message")
        query = (
            str(custom_msg).strip()
            if isinstance(custom_msg, str) and custom_msg.strip()
            else rng.choice(EXPLICIT_HANDOFF_QUERIES)
        )
        msg_id = f"{ctx.run_id}-vu{ctx.vu_id}-it{ctx.iteration}-handoff"

        rec_chat, data = await client.chat(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            query,
            message_id=msg_id,
            step="explicit_handoff_chat",
            tags={"intent": "explicit_handoff"},
        )
        if rec_chat.success:
            reply_lower = _extract_reply_text(data).lower()
            matched_keyword = any(kw in reply_lower for kw in HANDOFF_EXPECTED_KEYWORDS)
            matched_flag = _has_handoff_flag(data)
            matched = matched_keyword or matched_flag
            rec_chat.tags["handoff_assertion"] = "passed" if matched else "failed"
            if not matched and ctx.params.get("strict_assertion", False):
                rec_chat.success = False
                rec_chat.expected_status = False
                rec_chat.error_category = "assertion_failed"
                rec_chat.error_detail = "Explicit handoff reply did not acknowledge human transfer"

        self._emit_and_append(ctx, rec_chat, records)
        return records


class OrderAndReturnPolicyScenario(_BaseOrderAgentScenario):
    """Order status lookup, return policy inquiry, and conversation list verification."""

    name = "order_and_return_policy"
    description = (
        "Per-VU login, /api/reset, order query, return policy inquiry, and /api/conversations."
    )
    target_kind = "orderagent"
    requires_user_auth = True

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        client, account = await self._ensure_ready(ctx, records)
        if client is None:
            return records

        rec_reset, _ = await client.reset(ctx.run_id, ctx.vu_id, ctx.iteration, self.name)
        self._emit_and_append(ctx, rec_reset, records)
        if not rec_reset.success:
            return records

        rng = self._rng(ctx)
        order_tags: dict[str, str] = {"intent": "order_query"}
        if account is not None and account.order_ids:
            order_id = rng.choice(account.order_ids)
            order_query = rng.choice(ORDER_QUERY_TEMPLATES).format(order_id=order_id)
            order_tags["order_id"] = order_id
        else:
            order_query = rng.choice(ORDER_QUERY_FALLBACKS)

        rec_order, _ = await client.chat(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            order_query,
            message_id=f"{ctx.run_id}-vu{ctx.vu_id}-it{ctx.iteration}-order",
            step="order_query",
            tags=order_tags,
        )
        self._emit_and_append(ctx, rec_order, records)
        if not rec_order.success:
            return records

        policy_query = rng.choice(RETURN_POLICY_QUERIES)
        rec_policy, _ = await client.chat(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            policy_query,
            message_id=f"{ctx.run_id}-vu{ctx.vu_id}-it{ctx.iteration}-policy",
            step="return_policy_query",
            tags={"intent": "return_policy"},
        )
        self._emit_and_append(ctx, rec_policy, records)

        rec_list, conv_data = await client.list_conversations(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            limit=int(ctx.params.get("conversations_limit", 20)),
        )
        if rec_list.success:
            if isinstance(conv_data, list):
                rec_list.tags["conversations_count"] = str(len(conv_data))
            elif isinstance(conv_data, dict):
                items = conv_data.get("conversations") or conv_data.get("items")
                if isinstance(items, list):
                    rec_list.tags["conversations_count"] = str(len(items))
        self._emit_and_append(ctx, rec_list, records)
        return records


class ConcurrencyChaosScenario(_BaseOrderAgentScenario):
    """Verify per-session lock contention, idempotent replay, 409 conflict, and user isolation."""

    name = "concurrency_chaos"
    description = (
        "Chaos checks: concurrent same-session 200/409 lock contention, idempotent replay, "
        "mismatched message_id 409 conflict, and cross-user session isolation."
    )
    target_kind = "orderagent"
    requires_user_auth = True

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        client, account = await self._ensure_ready(ctx, records)
        if client is None or account is None:
            return records

        rec_reset, _ = await client.reset(ctx.run_id, ctx.vu_id, ctx.iteration, self.name)
        self._emit_and_append(ctx, rec_reset, records)
        if not rec_reset.success:
            return records

        rng = self._rng(ctx)
        prompts = rng.sample(CONCURRENCY_CHAOS_PROMPTS, k=4)
        msg_prefix = f"{ctx.run_id}-vu{ctx.vu_id}-it{ctx.iteration}"

        # (a) Simultaneous same-session chat contention: expect {200, 409}
        (rec_a, _), (rec_b, _) = await asyncio.gather(
            client.chat(
                ctx.run_id,
                ctx.vu_id,
                ctx.iteration,
                self.name,
                prompts[0],
                message_id=f"{msg_prefix}-race-a",
                expected_statuses={200, 409},
                step="chaos_concurrent_chat_a",
                tags={"chaos_check": "session_lock_contention"},
            ),
            client.chat(
                ctx.run_id,
                ctx.vu_id,
                ctx.iteration,
                self.name,
                prompts[1],
                message_id=f"{msg_prefix}-race-b",
                expected_statuses={200, 409},
                step="chaos_concurrent_chat_b",
                tags={"chaos_check": "session_lock_contention"},
            ),
        )

        observed_pair = {rec_a.status_code, rec_b.status_code}
        if observed_pair == {200, 409}:
            rec_a.tags["chaos_assertion"] = "passed"
            rec_b.tags["chaos_assertion"] = "passed"
        else:
            observed_label = f"{rec_a.status_code},{rec_b.status_code}"
            rec_a.tags["chaos_assertion"] = "failed"
            rec_b.tags["chaos_assertion"] = "failed"
            rec_a.tags["observed_statuses"] = observed_label
            rec_b.tags["observed_statuses"] = observed_label
            if observed_pair == {200}:
                rec_b.success = False
                rec_b.expected_status = False
                rec_b.error_category = "assertion_failed"
                rec_b.error_detail = (
                    "Expected {200, 409} pair for concurrent same-session chat, got (200, 200)"
                )
            elif observed_pair == {409}:
                for rec_item in (rec_a, rec_b):
                    rec_item.success = False
                    rec_item.expected_status = False
                    rec_item.error_category = "assertion_failed"
                    rec_item.error_detail = (
                        "Expected {200, 409} pair for concurrent same-session chat, got (409, 409)"
                    )

        self._emit_and_append(ctx, rec_a, records)
        self._emit_and_append(ctx, rec_b, records)

        # (b) Duplicate message_id with identical message -> expect 200 idempotent replay
        idem_id = f"{msg_prefix}-idem"
        idem_message = prompts[2]
        rec_seed, _ = await client.chat(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            idem_message,
            message_id=idem_id,
            expected_statuses={200},
            step="chaos_idempotent_seed",
            tags={"chaos_check": "idempotency_seed"},
        )
        self._emit_and_append(ctx, rec_seed, records)

        rec_replay, _ = await client.chat(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            idem_message,
            message_id=idem_id,
            expected_statuses={200},
            step="chaos_idempotent_replay",
            tags={"chaos_check": "idempotency_replay"},
        )
        rec_replay.tags["chaos_assertion"] = "passed" if rec_replay.success else "failed"
        self._emit_and_append(ctx, rec_replay, records)

        # (c) Duplicate message_id with DIFFERENT message -> expect 409 Conflict
        different_message = prompts[3]
        rec_conflict, _ = await client.chat(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            different_message,
            message_id=idem_id,
            expected_statuses={409},
            step="chaos_idempotent_conflict",
            tags={"chaos_check": "idempotency_conflict"},
        )
        rec_conflict.tags["chaos_assertion"] = "passed" if rec_conflict.success else "failed"
        self._emit_and_append(ctx, rec_conflict, records)

        # (d) Cross-user isolation check via /api/session
        rec_iso, sess_data = await client.fetch_session(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            admin=False,
            step="chaos_cross_user_check",
            tags={
                "chaos_check": "cross_user_isolation",
                "expected_username": account.username,
            },
        )
        if rec_iso.success:
            observed_username = _extract_session_username(sess_data)
            rec_iso.tags["observed_username"] = str(observed_username or "")
            if observed_username != account.username:
                rec_iso.tags["cross_user_leak"] = "true"
                rec_iso.tags["chaos_assertion"] = "failed"
                rec_iso.success = False
                rec_iso.expected_status = False
                rec_iso.error_category = "assertion_failed"
                rec_iso.error_detail = (
                    f"Cross-user session leak detected: expected '{account.username}', "
                    f"got '{observed_username}'"
                )
            else:
                rec_iso.tags["cross_user_leak"] = "false"
                rec_iso.tags["chaos_assertion"] = "passed"

        self._emit_and_append(ctx, rec_iso, records)
        return records


class AdminEvolutionLoadScenario(_BaseOrderAgentScenario):
    """Admin evolution overview + hardware issue simulation load scenario."""

    name = "admin_evolution_load"
    description = (
        "Per-VU admin login, /api/admin/evolution/overview (capturing recent_decisions), "
        "and /api/admin/evolution/simulate with colloquial hardware issues."
    )
    target_kind = "orderagent"
    requires_admin_auth = True

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        records: list[RequestRecord] = []
        client, _ = await self._ensure_ready(ctx, records)
        if client is None:
            return records

        rec_ov, ov_data = await client.admin_overview(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
        )
        if rec_ov.success and isinstance(ov_data, dict):
            decisions = ov_data.get("recent_decisions")
            if isinstance(decisions, list):
                rec_ov.tags["recent_decisions_count"] = str(len(decisions))
                _merge_recent_decisions(ctx.shared_state, decisions)
        self._emit_and_append(ctx, rec_ov, records)

        rng = self._rng(ctx)
        case = rng.choice(ADMIN_SIMULATE_CASES)
        rec_sim, _ = await client.admin_simulate(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            category=case["category"],
            issue=case["issue"],
            environment=case["environment"],
        )
        self._emit_and_append(ctx, rec_sim, records)

        if ctx.params.get("run_rehearse", False):
            rec_reh, _ = await client.admin_rehearse(
                ctx.run_id,
                ctx.vu_id,
                ctx.iteration,
                self.name,
            )
            self._emit_and_append(ctx, rec_reh, records)

        return records
