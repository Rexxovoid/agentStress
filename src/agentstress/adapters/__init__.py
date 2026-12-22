"""Protocol adapters for OrderAgent and OpenAI-compatible LLM Gateways."""

from __future__ import annotations

from agentstress.adapters._common import classify_error, load_orderagent_credentials
from agentstress.adapters.llm_gateway import OpenAIGatewayClient
from agentstress.adapters.orderagent import OrderAgentClient

__all__ = [
    "OpenAIGatewayClient",
    "OrderAgentClient",
    "classify_error",
    "load_orderagent_credentials",
]
