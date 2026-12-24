# agentStress 设计说明、架构逻辑与完整使用手册

> **项目定位**：面向 AI Agent 客服系统（首期深度适配 **OrderAgent**）与 **OpenAI 兼容 LLM Gateway** 的企业级压力测试、并发混沌验证、白盒耗时归因与容量评估平台。
>
> 本文档系统交代 `agentStress` 完成的全部模块、核心工程逻辑思路、真机实测结果以及开箱即用的操作指南。

---

## 一、我们完成了什么（交付内容总览）

项目位于 `e:\fightProfile\agentStress`（GitHub：`https://github.com/Rexxovoid/agentStress`），采用多 Agent 并行特性分支开发并经 `--no-ff` 清晰合入 `main`：

| 分支 / 模块 | 核心文件 | 完成能力 |
|---|---|---|
| `main` 共享契约 | `src/agentstress/{models,config,contracts}.py` | Pydantic v2 领域模型（`RequestRecord`、`StageTimings`、`StreamingMetrics`、`RunSummary`、`ComparisonReport`）、YAML/JSON 压测计划配置模型、插件化 `ScenarioRunner` 协议 |
| `feat/load-engine-and-metrics` | `src/agentstress/engine/{scheduler,runner}.py`<br>`src/agentstress/metrics/stats.py` | 闭环 `closed_vu` 动态虚拟用户池 + 开环 `open_rps` 到达率调度器（Poisson / 恒定，防 Coordinated Omission）；5 种负载曲线（`constant`/`ramp`/`step`/`spike`/`soak`）；精准线性插值分位数（P50–P99.9）、1 秒时间序列、3 规则自动饱和拐点检测、7 项 SLO 门禁、A/B 版本对比 |
| `feat/adapters-and-scenarios` | `src/agentstress/adapters/{orderagent,llm_gateway,_common}.py`<br>`src/agentstress/scenarios/{corpus,orderagent_scenarios,gateway_scenarios}.py` | **OrderAgent 全状态客户端**（每 VU 独立 CookieJar、3 步登录与 CSRF 轮换、认证 GET 携带 CSRF、`/api/reset` 会话轮换、多轮上下文、`X-Request-ID` 采集、Admin 独立会话）+ **OpenAI 兼容流式网关客户端**（完整 SSE 解析、`TTFT`/`TPOT`/`ITL P50 & P95`/Token 吞吐量、`429`/`5xx`/流中断分类）+ **8 套口语化真实业务与混沌场景** |
| `feat/correlator-and-reports` | `src/agentstress/correlator/orderagent_logs.py`<br>`src/agentstress/reporting/{writers,markdown_report,html_report}.py` | **白盒服务端日志归因器**（按 `X-Request-ID` 关联 OrderAgent 服务端 `agent/*.json`、`requests/*.json` 与 `/api/admin/evolution/overview` `recent_decisions`）+ **5 类多格式报告**（`summary.json`、`requests.csv`、`timeseries.csv`、`report.md`、零外链纯内联 SVG 交互式 `report.html`） |
| `feat/mock-cli-and-presets` | `src/agentstress/{mock_server,cli}.py`<br>`presets/*.yaml` | **双模式内置 ASGI 仿真靶场**（同时模拟完整 OrderAgent 协议含每会话锁 `409`/幂等/日志落盘 + OpenAI `/v1/chat/completions` SSE 流式与故障注入）、**Typer + Rich 实时仪表盘 CLI**（6 个子命令）、**5 套开箱即用 YAML 压测方案** |
| `feat/ci-docker-and-benchmarks` | `src/agentstress/system_monitor.py`<br>`.github/workflows/ci.yml`、`Dockerfile`、`compose.yaml` | 零额外依赖的 **Event-Loop Lag + RSS 内存自监控器**（自证压测端自身未卡顿）、GitHub Actions 自动化 CI（含启动仿真靶场跑 `--fail-on-slo` 压测门禁）、非 root 多阶段 Docker 与 Compose 编排 |
| `feat/replay-and-chaos-analyzer` | `src/agentstress/analyzer/{diagnostics,trace_export}.py` | **深度性能诊断引擎**（Little's Law 队列一致性、长尾放大比 `P99/P50`、故障指纹、单机安全容量估算与 0–100 健康评分/评级）+ **Chrome / Perfetto 并发瀑布图导出器（`trace.json`）** |
| `feat/wire-diagnostics-trace-and-e2e` & `fix/real-orderagent-protocol-alignment` | `tests/test_e2e_integration.py`、`src/agentstress/cli.py`、`src/agentstress/adapters/orderagent.py` | 全链路端到端串联（CLI 自动输出全部 7 份产物）、与真实隔离版 `OrderAgent` 联调并修复 3 项真实协议细节；全量测试 **`121 passed, 0 warnings`**，`ruff` **0 错误** |

---

## 二、核心架构与工程逻辑思路

```mermaid
flowchart TB
    YAML["声明式 YAML 压测计划 (presets/*.yaml)"] --> CLI["Typer + Rich CLI (agentstress)"]
    CLI --> MON["EventLoopMonitor (压测端自观测: Loop Lag & RSS)"]
    CLI --> ENG["StressRunner (closed_vu 动态池 / open_rps 防协同遗漏)"]
    ENG --> SCH["Scheduler (constant / ramp / step / spike / soak)"]
    ENG --> REG["Scenario Registry (8 套口语化场景 & 混沌校验)"]
    REG --> OA["OrderAgentClient (Cookie / CSRF 轮换 / 409 / 幂等 / Admin)"]
    REG --> GW["OpenAIGatewayClient (SSE 流式 TTFT / TPOT / ITL / 429)"]
    OA --> TARGET1["真实 OrderAgent 或内置 Mock Server"]
    GW --> TARGET2["未来 LLM Gateway 或内置 Mock SSE Server"]
    ENG --> MET["MetricsAggregator (精准分位数 / 1s 时序 / 拐点检测 / SLO 门禁)"]
    MET --> COR["White-Box Correlator (按 X-Request-ID 关联服务端阶段耗时)"]
    TARGET1 -. "agent/*.json & recent_decisions" .-> COR
    COR --> ANA["Diagnostic Analyzer (Little's Law / P99÷P50 / 安全容量 / 评级)"]
    ANA --> OUT["7 份产物: summary.json · requests.csv · timeseries.csv · report.md · report.html (SVG) · diagnostics.json · trace.json (Perfetto)"]
```

### 1. 为什么同时做「闭环 VU」与「开环到达率（`open_rps`）」？
- **闭环模型（`closed_vu`）**：适合模拟固定数量在线用户的多轮有状态客服对话（登录 → 重置会话 → 提问 → 追问 → 思考时间 → 下一轮）。它的特点是服务端越慢、用户发下一条就越晚，能够真实还原客服页面的多轮并发会话数（如检测 OrderAgent 单进程 1024 会话上限、SQLite 锁竞争、单会话并发 `409`）。
- **开环模型（`open_rps` + Poisson 到达）**：用于规避压测领域经典的 **Coordinated Omission（协同遗漏）** 问题——如果只用闭环压测，一旦 LLM 或 RAGFlow 突发 5 秒抖动，闭环客户端会自动“慢下来等它”，导致实测 P99 远低于真实流量冲击下的排队延迟。开环调度器按泊松过程独立触发到达，并用有界并发信号量（`max_open_concurrency`）显式记录 `dropped_arrivals`，非常适合压测未来的 **LLM Gateway** 与突发流量场景。

### 2. 阶梯压测如何自动找「饱和拐点（Knee of the Curve）」？
在 `shape: step`（例如 `5 → 10 → 20 → 30 VU`）下，`detect_saturation_point()` 会逐阶段比对以下 3 条工程判据，自动标出第一个进入饱和区的台阶并给出 **80% 保守安全吞吐估算（`estimated_safe_rps`）**：
1. **错误率悬崖**：上一阶段错误率 `<= 2%`，当前阶段突增至 `> 5%`；
2. **延迟拐点 + 吞吐停滞**：当前阶段 `P95 >= 基线 P95 × 2.5` 且吞吐量增长停滞（`RPS <= 上一阶段 × 1.05`）；
3. **负扩展（吞吐倒退）**：目标并发升高但实际 `RPS < 上一阶段 × 0.90`（典型由 SQLite 锁争抢或线程/连接池打满引起）。

### 3. 为什么专门为 OrderAgent 做「状态机级协议适配」与「混沌场景」？
传统 HTTP 压测工具（ab/wrk）只会打无状态 GET/POST，根本测不到 AI Agent 客服系统最致命的边界缺陷。`OrderAgentClient` 与 `ConcurrencyChaosScenario` 深度还原了真实浏览器行为并主动注入边界混沌：
- **完整 3 步安全握手**：`GET /api/session` 获取初始 Cookie + CSRF → `POST /api/login`（带 `Origin` + `X-CSRF-Token`）触发 Argon2 校验并轮换令牌 → 二次 `GET /api/session` 获取轮换后 CSRF 与会话 ID；并在所有认证 `GET`/`POST` 上携带对应区域（商城 vs Admin）的 `X-CSRF-Token`。
- **4 项并发与安全混沌断言（`concurrency_chaos`）**：
  1. **同会话并发双发**：`asyncio.gather` 同时向同一用户会话发送两条 `/api/chat`，验证 OrderAgent 准确返回 `{200, 409}`（不出现两个 `200` 竞态写坏状态，也不出现两个 `409` 死锁）；
  2. **同 `message_id` 相同内容重放**：验证返回 `200` 幂等复放；
  3. **同 `message_id` 不同内容冲突**：验证返回 `409 Conflict` 防篡改；
  4. **跨用户隔离探针**：校验 `/api/session` 返回的 `username` 严格等于当前 VU 登录账号，任何不匹配都会打上 `cross_user_leak=true` 标签并触发 **SLO 零容忍阻断** 与 **诊断安全严重告警（Grade F）**。

### 4. 如何从「黑盒慢」定位到「白盒哪一步慢」？
只知道 `/api/chat` P95 是 5 秒，无法指导优化。`agentStress` 利用 OrderAgent 的 `X-Request-ID` 贯通能力，在压测结束后通过 `correlate_orderagent_logs()` 按优先级自动归并：
1. `/api/admin/evolution/overview` 返回的 `recent_decisions`；
2. `<orderagent_log_dir>/agent/{request_id}.json`（提取 `binding_metrics`、`retrieval_metrics`、`selection_metrics`、`rag_finished`、`tool_execution`）；
3. `<orderagent_log_dir>/requests/{request_id}.json`（提取服务端整轮 `seconds` 与异常类型）。

进而把每条请求的端到端延迟拆解为：**网络/排队开销（`client_overhead_ms`） + RAG 绑定 + RAG 召回 + LLM 选规 + 工具执行**，并在 HTML 报告中画出堆叠占比条、自动识别 `primary_bottleneck`，甚至同步写入 Perfetto `trace.json` 的嵌套子 Span，拖进 `https://ui.perfetto.dev` 或 `chrome://tracing` 即可直观看到每个 VU 的并发瀑布图。

### 5. 为未来「LLM Gateway」预留的一等公民架构
项目从第一天起就把 `TargetKind = Literal["orderagent", "llm_gateway"]` 抽象为平等插件：
- `OpenAIGatewayClient` 原生解析标准 OpenAI SSE 流（`data: {...}\n\n` 与 `data: [DONE]`），精准统计：
  - **TTFT（Time To First Token）**：首 Token 到达耗时（决定用户主观流畅度）；
  - **ITL（Inter-Token Latency P50/P95）**：相邻 Token 间隔抖动（衡量网关流式转发与推理批处理稳定性）；
  - **TPOT（Time Per Output Token）** 与 **Token 吞吐（`tokens_per_second`）**；
  - 精细区分 `429`（RPM/TPM 限流）、`502/503`（上游故障/熔断）与 SSE 截断异常。
- 未来你的 **LLM Gateway** 写完后，只需把 `presets/llm_gateway_stream.yaml` 的 `--url` 指向网关，零改代码即可执行并发流式压测，并用 `agentstress compare` 量化对比「直连 DeepSeek vs 经 LLM Gateway 路由/缓存/降级」的精确收益！

### 6. 压测端自观测与深度诊断（防“测不准”）
压测最常见的误区是**客户端自己跑满了却怪服务端慢**。我们在运行期间后台并行启动纯标准库实现的 `EventLoopMonitor`（每 50ms 采样事件循环调度延迟与进程 RSS 内存），如果压测端 `P95 lag > 50ms` 或 `Max lag > 200ms`，报告会直接标注 `[SATURATED]` 提醒结果受本机客户端调度影响；同时 `analyze_run()` 基于 **Little's Law（$L = \lambda \cdot W$）** 与 **长尾放大比（`P99 / P50`）** 输出可落地的瓶颈诊断与优化建议。

---

## 三、快速上手与完整使用指南

### 1. 环境安装

```powershell
cd e:\fightProfile\agentStress
uv sync
```

验证安装与全部预设：

```powershell
uv run agentstress --help
uv run agentstress presets
uv run agentstress validate presets/orderagent_smoke.yaml
```

### 2. 零成本离线体验（使用内置双模式仿真靶场）

不需要消耗任何真实 DeepSeek / RAGFlow API 费用，两步即可跑通完整 OrderAgent + LLM Gateway 压测与可视化报告：

**终端 1：启动内置仿真靶场（同时开启 OrderAgent 模拟日志目录用于白盒归因）**
```powershell
cd e:\fightProfile\agentStress
uv run agentstress mock-server --port 8099 --latency-ms 30 --jitter-ms 15 --log-dir reports/mock_logs
```

**终端 2：运行压测、对比与诊断**
```powershell
cd e:\fightProfile\agentStress

# 1) 检查靶场健康状态
uv run agentstress doctor --url http://127.0.0.1:8099

# 2) 运行 OrderAgent 冒烟压测（开启白盒日志归因与 SLO 门禁）
uv run agentstress run presets/orderagent_smoke.yaml --url http://127.0.0.1:8099 --log-dir reports/mock_logs --fail-on-slo

# 3) 运行并发混沌压测（验证 409 锁竞争、幂等重放、安全快转与跨用户隔离）
uv run agentstress run presets/orderagent_chaos_concurrency.yaml --url http://127.0.0.1:8099 --log-dir reports/mock_logs --fail-on-slo

# 4) 运行 4 阶梯拐点压测（自动发现饱和拐点）
uv run agentstress run presets/orderagent_step_breakpoint.yaml --url http://127.0.0.1:8099 --duration 20 --vus 20 --no-fail-on-slo

# 5) 运行 OpenAI SSE 流式网关压测（测量 TTFT / TPOT / ITL / tok/s）
uv run agentstress run presets/llm_gateway_stream.yaml --url http://127.0.0.1:8099 --duration 15 --rps 5 --fail-on-slo

# 6) 对比两次压测的 A/B 差异并导出 Markdown
uv run agentstress compare reports/<run_a>/summary.json reports/<run_b>/summary.json --out reports/ab_diff.md
```

### 3. 压测真实本地 OrderAgent（`e:\orderagent`）

**步骤 1**：在 `e:\orderagent` 启动本地服务：
```powershell
cd e:\orderagent
uv run orderagent-web --port 8000
```

**步骤 2**：确认本地账号凭据文件（OrderAgent 初始化生成的 `e:\orderagent\runtime\auth\demo_credentials.json`，切勿提交到 Git），创建你的本地运行配置（例如 `my_live_plan.yaml`，放在 `.gitignore` 的 `reports/` 或本地目录）：
```yaml
name: orderagent-live-benchmark
target:
  kind: orderagent
  base_url: http://127.0.0.1:8000
  credentials_file: E:/orderagent/runtime/auth/demo_credentials.json
  orderagent_log_dir: E:/orderagent/runtime/logs
  timeout_seconds: 60.0
load:
  model: closed_vu
  shape: step
  stages:
    - { label: "2vu-warmup", duration_seconds: 30, target: 2 }
    - { label: "5vu-normal", duration_seconds: 45, target: 5 }
    - { label: "10vu-stress", duration_seconds: 45, target: 10 }
  think_time_min_ms: 500
  think_time_max_ms: 1500
scenarios:
  - { name: catalog_browse, weight: 2.0 }
  - { name: quality_multiturn, weight: 3.0 }
  - { name: safety_fast_handoff, weight: 1.0 }
  - { name: explicit_handoff, weight: 1.0 }
  - { name: concurrency_chaos, weight: 1.0 }
  - { name: admin_evolution_load, weight: 1.0 }
slo:
  max_error_rate: 0.05
  max_p95_ms: 10000
  max_cross_user_leaks: 0
  max_5xx_rate: 0.02
reporting:
  output_dir: reports/live_orderagent
  correlate_orderagent_logs: true
```

**步骤 3**：先体检再开压（注意真实模型会消耗 DeepSeek/RAGFlow Token，建议先用低 VU、短时长验证）：
```powershell
cd e:\fightProfile\agentStress
uv run agentstress doctor --url http://127.0.0.1:8000
uv run agentstress run my_live_plan.yaml --fail-on-slo
```

### 4. 压测未来的 LLM Gateway（OpenAI 兼容接口）

```powershell
$env:LLM_GATEWAY_API_KEY = "sk-your-gateway-key"
uv run agentstress run presets/llm_gateway_stream.yaml `
  --url http://127.0.0.1:9000 `
  --model deepseek-chat `
  --rps 10 `
  --duration 60 `
  --fail-on-slo
```

### 5. 8 套内置 YAML 预设速查

| 预设文件 | 目标 | 负载模型 / 曲线 | 核心验证目标 |
|---|---|---|---|
| `presets/orderagent_smoke.yaml` | `orderagent` (`:8000`) | `closed_vu` / `constant`（3 VU, 15s） | 冒烟快检：目录浏览、多轮质量排障、显式人工（配合 `--credentials-file` 或 mock） |
| `presets/orderagent_step_breakpoint.yaml` | `orderagent` (`:8000`) | `closed_vu` / `step`（5→10→20→30 VU） | 阶梯爬坡定位单机饱和拐点与长尾延迟放大 |
| `presets/orderagent_chaos_concurrency.yaml` | `orderagent` (`:8000`) | `closed_vu` / `constant`（6 VU, 45s） | 同会话 `409` 锁竞争、幂等重放/冲突、安全快转、跨用户零泄露 |
| `presets/orderagent_mixed_enterprise.yaml` | `orderagent` (`:8000`) | `open_rps` / `ramp`（Poisson 到达） | 贴近真实流量的全链路混合压测（含商城 + Admin 演化并发读写） |
| `presets/llm_gateway_stream.yaml` | `llm_gateway` (`:9000`) | `open_rps` / `constant`（SSE 流式） | 面向 `llmGateWay` 的 TTFT / TPOT / ITL / 吞吐与限流韧性压测 |
| `presets/trilogy_local_smoke.yaml` | `orderagent` (`127.0.0.1:8000`) | `closed_vu` / `constant`（3 VU, 12s） | 三项目本机直连零认证一键冒烟（`/api/health` + `/api/catalog`） |
| `presets/trilogy_gateway_direct.yaml` | `llm_gateway` (`127.0.0.1:9000`) | `open_rps` / `constant`（2 RPS, 12s, `deepseek-v4-flash`） | 三项目直压 `llmGateWay` SSE 流式与缓存命中验证 |
| `presets/trilogy_docker_smoke.yaml` | `orderagent` (`orderagent:8000`) | `closed_vu` / `constant`（3 VU, 12s） | `compose.trilogy.yaml` Docker 内网一键冒烟验证 |

### 6. 每次运行生成的 7 份产物说明（位于 `<output_dir>/<run_id>/`）

1. **`report.html`**：零外链单文件可视化仪表盘（双击浏览器即可打开），含 KPI 卡片、双轴时间序列 SVG、延迟分位数柱状图 SVG、阶梯饱和拐点曲线 SVG、白盒阶段耗时堆叠条 SVG 与 SLO 明细表；
2. **`report.md`**：可直接贴进 GitHub PR / 项目文档的完整 Markdown 压测报告；
3. **`summary.json`**：结构化全量汇总 JSON，供 `agentstress compare` 做 A/B 对比与 CI 归档；
4. **`requests.csv`**：逐请求明细表（含 `request_id`、状态码、延迟、白盒阶段毫秒数、TTFT/TPOT 与断言标签）；
5. **`timeseries.csv`**：按秒聚合的 RPS / Active VUs / P50 / P95 / P99 / Error Rate；
6. **`diagnostics.json`**：深度性能诊断结果（0–100 健康分、A–F 评级、Little's Law 并发效率、长尾放大比、安全容量估算与优化建议清单）；
7. **`trace.json`**：Chrome / Perfetto 标准并发追踪文件——打开 `chrome://tracing` 或 `https://ui.perfetto.dev` 直接拖入即可逐 VU 查看并发瀑布图与服务端嵌套阶段。

### 7. Docker Compose 一键运行

```powershell
# 启动仿真靶场
docker compose up -d mock-target

# 在容器内运行冒烟压测并输出报告到宿主机 ./reports
docker compose --profile runner run --rm stress-runner
```

---

## 四、真实联调验证结果（实测记录）

1. **自动化质量门禁（`e:\fightProfile\agentStress`）**：
   - `uv run ruff check src tests`：**0 错误**（`All checks passed!`）；
   - `uv run pytest -q`：**121 passed, 0 warnings**（覆盖调度器、统计与拐点、OrderAgent/OpenAI 适配器、8 套场景、白盒日志关联、HTML/MD 报告、仿真靶场、CLI、Event-Loop 监控、诊断引擎、Perfetto 导出与真实 HTTP 端到端集成测试）。
2. **真机联调真实隔离版 `OrderAgent`（FastAPI + LangGraph + SQLite，独立临时目录零污染）**：
   - 6.22 秒 3 VU 混合运行 `catalog_browse` + `quality_multiturn` + `concurrency_chaos` + `admin_evolution_load`：
   - **总请求**：`282`（成功 `282`，失败 `0`，错误率 **`0.00%`**）；
   - **吞吐与延迟**：**`45.37 RPS`**，P50 `24.3ms` / P95 `112.9ms` / P99 `204.5ms`；
   - **混沌精准命中**：HTTP 状态分布 `200: 240, 409: 42`（其中 21 次 `HTTPException 409` 同会话并发锁拦截 + 21 次 `ChatConflict 409` `message_id` 冲突拦截，100% 符合预期；0 次跨用户泄露，0 次 5xx）；
   - **白盒日志关联**：服务端日志匹配率 **100%**（精准拆分出服务端 `server_turn_ms` P50 `8.1ms` vs 客户端网络排队 `client_overhead_ms` P50 `10.2ms`）；
   - **SLO 门禁**：**4/4 全部 PASS**，7 份产物全部生成校验通过。
   - **联调期间捕获并修复的 3 项真实协议差异**（提交 `a22a4b1`）：真实 OrderAgent 认证 `GET` 路由强校验 `X-CSRF-Token`、`POST /api/reset` 仅返回 `{"ok": true}` 须清空客户端旧 `conversation_id`、`ADMIN_SIMULATE_CASES` 枚举强约束 `headphones/mice/keyboards`。
   - **自观测监控捕获的客户端性能瓶颈**（分支 `perf/cache-ssl-context-event-loop`）：`EventLoopMonitor` 在高并发 open-loop 场景下捕获到 Windows 每次新建 `httpx.AsyncClient(verify=True)` 同步调用 `ssl.create_default_context()` 阻塞事件循环（~50–100ms/次），通过进程级缓存 `SSLContext`（`resolve_httpx_verify`）彻底消除压测端自发卡顿。

---

## 五、三项目简历体系演进衔接

```text
[ OrderAgent ]  <──── 白盒压测 / 混沌校验 / X-Request-ID 归因 ────  [ agentStress ]
      │                                                                   │
      └── (未来切 Settings Base URL) ──> [ LLM Gateway ] <── SSE TTFT/TPOT/429 压测 ─┘
```

当你下一步完成 **LLM Gateway** 时：
1. 用 `agentStress` 直接跑 `presets/llm_gateway_stream.yaml` 验证网关自身的 TTFT、流式抖动（ITL）、限流熔断与多模型降级；
2. 将 `OrderAgent` 的模型入口指向 `LLM Gateway`，再次运行 `agentStress` 的 `orderagent_mixed_enterprise.yaml` 与 `agentstress compare`，用同一套可复现的压测报告与 Perfetto 瀑布图量化证明整套三件套系统的端到端架构收益。
