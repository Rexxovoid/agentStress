# agentStress

> Enterprise-grade load, concurrency chaos, white-box latency decomposition, and SLO benchmarking platform for **AI Agents ([OrderAgent](https://github.com/Rexxovoid/customer-service-AgentV1))** and **OpenAI-compatible LLM Gateways**.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-128%20passed-brightgreen.svg)](#verification)
[![Ruff](https://img.shields.io/badge/linter-ruff-000000.svg)](#verification)

---

## Why `agentStress`?

Standard HTTP benchmarkers (`wrk`, `ab`, naive scripts) cannot realistically stress-test stateful AI Agent systems or streaming LLM Gateways:
- They ignore **per-user cookie jars, CSRF token rotation, multi-turn conversation state, per-session locks (`409`), and idempotency (`message_id`) semantics**;
- Closed-loop runners suffer from **Coordinated Omission** when LLM/RAG backends stall;
- Black-box latency numbers cannot distinguish **LLM selection vs RAG retrieval vs RAG binding vs tool execution vs SQLite/queue overhead**;
- Standard tools do not measure streaming **TTFT / TPOT / ITL** or detect **generator-side event-loop starvation**.

**`agentStress`** solves all four in one cohesive Python 3.12 (`asyncio` + `httpx` + `Pydantic v2` + `Typer` + `Rich`) suite.

---

## Architecture Overview

```mermaid
flowchart LR
    Plan["YAML Plan (presets/*.yaml)"] --> Runner["StressRunner (closed_vu & open_rps Poisson)"]
    Runner --> OA["OrderAgentClient (Cookie/CSRF/409/Idempotency/Admin)"]
    Runner --> GW["OpenAIGatewayClient (SSE TTFT/TPOT/ITL/429)"]
    OA --> TargetA["OrderAgent / Built-in Mock"]
    GW --> TargetB["LLM Gateway / Built-in Mock SSE"]
    Runner --> Agg["MetricsAggregator (P50-P99.9 / Saturation / SLO)"]
    Agg --> Corr["White-Box Correlator (X-Request-ID <-> Server Logs)"]
    Corr --> Diag["Diagnostic Analyzer (Little's Law / P99÷P50 / Grade)"]
    Diag --> Out["summary.json · CSV · report.md · report.html (SVG) · diagnostics.json · trace.json (Perfetto)"]
```

---

## Key Capabilities

- **Dual Load Models & 5 Load Shapes**: Closed-loop dynamic VU pool (`closed_vu`) and Coordinated-Omission-free open-loop arrival generator (`open_rps`, Poisson/constant with concurrency cap), supporting `constant`, `ramp`, `step` (auto saturation-knee detection), `spike`, and `soak`.
- **Full Stateful OrderAgent Protocol & Chaos Suite**: 3-step Cookie/CSRF rotation handshake, 8 realistic colloquial Chinese scenarios (`catalog_browse`, `quality_multiturn`, `safety_fast_handoff`, `explicit_handoff`, `order_and_return_policy`, `concurrency_chaos`, `admin_evolution_load`, `llm_gateway_stream`), verifying per-session `409` locks, `message_id` idempotency replay/conflict, safety escalation, and zero cross-user leakage.
- **OpenAI-Compatible LLM Gateway Ready**: Streaming SSE parser computing exact **TTFT**, **TPOT**, **ITL (P50/P95)**, token throughput (`tok/s`), and `429`/`5xx` classification.
- **White-Box Latency Attribution**: Correlates `X-Request-ID` with OrderAgent server diagnostics (`agent/*.json`, `requests/*.json`, `recent_decisions`) to separate `binding` / `retrieval` / `selection` / `tool` vs client queue/network overhead.
- **Deep Diagnostics & Perfetto Waterfalls**: Little's Law ($L = \lambda W$) efficiency check, `P99/P50` tail-amplification detection, safe capacity estimation, client-side `EventLoopMonitor` lag/RSS self-check, zero-CDN inline SVG `report.html`, A/B `compare`, and `trace.json` export for `chrome://tracing` / `ui.perfetto.dev`.
- **Built-in Dual-Mode Mock Server & CI Gate**: Offline ASGI mock server simulating both OrderAgent and OpenAI SSE streaming with latency jitter and `429`/`502` fault injection, plus GitHub Actions CI (`--fail-on-slo`) and Docker Compose.

---

## Quick Start

```powershell
# 1. Install dependencies
uv sync

# 2. Validate bundled presets
uv run agentstress presets

# 3. Start built-in dual-mode mock server (Terminal 1)
uv run agentstress mock-server --port 8099 --latency-ms 25 --log-dir reports/mock_logs

# 4. Run OrderAgent smoke test with white-box correlation & SLO gate (Terminal 2)
uv run agentstress run presets/orderagent_smoke.yaml --url http://127.0.0.1:8099 --log-dir reports/mock_logs --fail-on-slo

# 5. Run OpenAI SSE streaming stress test (targets llmGateWay :9000 by default; override --url for mock :8099)
uv run agentstress run presets/llm_gateway_stream.yaml --url http://127.0.0.1:8099 --duration 15 --rps 5 --fail-on-slo

# 6. Run Tri-Project (OrderAgent :8000 + llmGateWay :9000) one-click smoke presets
uv run agentstress run presets/trilogy_local_smoke.yaml --fail-on-slo
uv run agentstress run presets/trilogy_gateway_direct.yaml --fail-on-slo

# 7. Compare two runs (A/B regression diff)
uv run agentstress compare reports/<baseline>/summary.json reports/<candidate>/summary.json --out reports/diff.md
```

Detailed architecture rationale, OrderAgent & LLM Gateway integration guides, preset breakdown, and live verification benchmarks are documented in **[docs/DESIGN_AND_GUIDE.md](docs/DESIGN_AND_GUIDE.md)**.

---

## Verification

```powershell
uv run ruff check src tests   # 0 errors
uv run pytest -q              # 128 passed, 0 warnings
```

Verified live against both the built-in dual-mode mock server and a real isolated `OrderAgent` (`FastAPI` + `LangGraph` + `SQLite`) instance (`282 requests`, `0.00%` unexpected errors, `45.37 RPS`, `42/42` expected `409` lock/conflict chaos checks, `100%` white-box server log match, `4/4` SLO gates passed).
