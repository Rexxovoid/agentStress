"""OpenAI-compatible LLM Gateway streaming/non-streaming stress scenario."""

from __future__ import annotations

import random
from typing import Any

import httpx

from agentstress.adapters import OpenAIGatewayClient
from agentstress.contracts import ScenarioContext
from agentstress.models import RequestRecord
from agentstress.scenarios.corpus import LLM_GATEWAY_PROMPTS


class LLMGatewayStreamScenario:
    """Stress scenario targeting OpenAI-compatible ``/v1/chat/completions`` endpoints."""

    name: str = "llm_gateway_stream"
    description: str = (
        "OpenAI-compatible chat completions workload with SSE TTFT/TPOT/ITL streaming telemetry."
    )
    target_kind: str = "llm_gateway"

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport
        self._clients: dict[int, OpenAIGatewayClient] = {}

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

    async def setup_vu(self, ctx: ScenarioContext) -> None:
        """Create an isolated OpenAIGatewayClient for this VU."""
        if ctx.vu_id in self._clients:
            return
        transport = self._resolve_transport(ctx)
        self._clients[ctx.vu_id] = OpenAIGatewayClient.from_target_config(
            ctx.plan.target,
            transport=transport,
        )

    @staticmethod
    def _select_prompt(ctx: ScenarioContext) -> tuple[str, list[dict[str, str]]]:
        rng = random.Random(ctx.plan.load.seed + ctx.vu_id * 10007 + ctx.iteration * 97)
        custom = ctx.params.get("prompts")
        if isinstance(custom, list) and custom:
            chosen: Any = rng.choice(custom)
            if isinstance(chosen, dict) and isinstance(chosen.get("messages"), list):
                pid = str(chosen.get("id", "custom"))
                return pid, chosen["messages"]
            if isinstance(chosen, str) and chosen.strip():
                return "custom_text", [{"role": "user", "content": chosen}]
        item = rng.choice(LLM_GATEWAY_PROMPTS)
        return item["id"], item["messages"]

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        """Run one streaming (or non-streaming) chat completion request."""
        if ctx.vu_id not in self._clients:
            await self.setup_vu(ctx)
        client = self._clients[ctx.vu_id]

        prompt_id, messages = self._select_prompt(ctx)
        model = str(ctx.params.get("model") or ctx.plan.target.model)
        stream = bool(ctx.params.get("stream", ctx.plan.target.stream))
        max_tokens = ctx.params["max_tokens"] if "max_tokens" in ctx.params else 256
        temperature = ctx.params["temperature"] if "temperature" in ctx.params else 0.2

        rec, _ = await client.chat_completion(
            ctx.run_id,
            ctx.vu_id,
            ctx.iteration,
            self.name,
            model=model,
            messages=messages,
            stream=stream,
            max_tokens=int(max_tokens) if max_tokens is not None else None,
            temperature=float(temperature) if temperature is not None else None,
            step="chat_completions",
            tags={"prompt_id": prompt_id},
        )
        ctx.emit(rec)
        return [rec]

    async def teardown_vu(self, ctx: ScenarioContext) -> None:
        """Close this VU's OpenAIGatewayClient."""
        client = self._clients.pop(ctx.vu_id, None)
        if client is not None:
            await client.aclose()
