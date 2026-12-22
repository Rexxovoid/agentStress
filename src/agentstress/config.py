"""Declarative YAML/JSON stress-test configuration schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentstress.models import LoadModel, LoadShape, TargetKind


class AccountCredential(BaseModel):
    """Virtual-user credential entry for OrderAgent login pools."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)
    role: str = Field(default="user")
    order_ids: list[str] = Field(default_factory=list)


class LoadStageConfig(BaseModel):
    """Single stage in a multi-stage load profile (ramp / step / spike)."""

    model_config = ConfigDict(extra="forbid")

    label: str = ""
    duration_seconds: float = Field(gt=0, le=86400)
    target: float = Field(ge=0, le=100000)


class LoadProfileConfig(BaseModel):
    """Load generator model, shape, concurrency/arrival rate, and pacing."""

    model_config = ConfigDict(extra="forbid")

    model: LoadModel = "closed_vu"
    shape: LoadShape = "constant"
    duration_seconds: float = Field(default=30.0, gt=0, le=86400)
    vus: int = Field(default=5, ge=1, le=5000)
    rps: float = Field(default=2.0, gt=0, le=10000)
    max_open_concurrency: int = Field(default=200, ge=1, le=5000)
    poisson_arrivals: bool = True
    think_time_min_ms: float = Field(default=100.0, ge=0, le=60000)
    think_time_max_ms: float = Field(default=400.0, ge=0, le=60000)
    stages: list[LoadStageConfig] = Field(default_factory=list)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_bounds(self) -> LoadProfileConfig:
        if self.think_time_max_ms < self.think_time_min_ms:
            raise ValueError("think_time_max_ms must be >= think_time_min_ms")
        return self


class ScenarioWeightConfig(BaseModel):
    """Weighted scenario assignment in a mixed workload."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0)
    params: dict[str, Any] = Field(default_factory=dict)


class SLOThresholdsConfig(BaseModel):
    """SLO pass/fail gate thresholds for CI and release validation."""

    model_config = ConfigDict(extra="forbid")

    max_error_rate: float | None = Field(default=0.05, ge=0, le=1.0)
    max_p95_ms: float | None = Field(default=None, gt=0)
    max_p99_ms: float | None = Field(default=None, gt=0)
    max_ttft_p95_ms: float | None = Field(default=None, gt=0)
    min_rps: float | None = Field(default=None, ge=0)
    max_cross_user_leaks: int = Field(default=0, ge=0)
    max_5xx_rate: float | None = Field(default=0.02, ge=0, le=1.0)


class TargetConfig(BaseModel):
    """Target endpoint, timeout, connection pool, and auth configuration."""

    model_config = ConfigDict(extra="forbid")

    kind: TargetKind = "orderagent"
    base_url: str = Field(default="http://127.0.0.1:8000")
    timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    connect_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    max_connections: int = Field(default=200, ge=1, le=5000)
    max_keepalive_connections: int = Field(default=100, ge=1, le=5000)
    verify_tls: bool = True
    # OrderAgent specific
    users: list[AccountCredential] = Field(default_factory=list)
    admin: AccountCredential | None = None
    credentials_file: str | None = None
    orderagent_log_dir: str | None = None
    health_poll_interval_seconds: float = Field(default=2.0, ge=0, le=60)
    # LLM Gateway (OpenAI-compatible) specific
    api_key_env: str = "LLM_GATEWAY_API_KEY"
    api_key: str | None = None
    model: str = "deepseek-chat"
    chat_path: str = "/v1/chat/completions"
    stream: bool = True
    extra_headers: dict[str, str] = Field(default_factory=dict)


class ReportingConfig(BaseModel):
    """Output artifact paths and report formats."""

    model_config = ConfigDict(extra="forbid")

    output_dir: str = "reports"
    write_json: bool = True
    write_csv: bool = True
    write_markdown: bool = True
    write_html: bool = True
    correlate_orderagent_logs: bool = True


class StressPlanConfig(BaseModel):
    """Top-level declarative stress test plan loaded from YAML/JSON."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="orderagent-stress-run", min_length=1, max_length=120)
    description: str = ""
    target: TargetConfig = Field(default_factory=TargetConfig)
    load: LoadProfileConfig = Field(default_factory=LoadProfileConfig)
    scenarios: list[ScenarioWeightConfig] = Field(default_factory=list)
    slo: SLOThresholdsConfig = Field(default_factory=SLOThresholdsConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)

    @model_validator(mode="after")
    def _ensure_scenarios(self) -> StressPlanConfig:
        if not self.scenarios:
            if self.target.kind == "orderagent":
                self.scenarios = [ScenarioWeightConfig(name="catalog_browse", weight=1.0)]
            else:
                self.scenarios = [ScenarioWeightConfig(name="llm_gateway_stream", weight=1.0)]
        return self


def load_plan(path: str | Path) -> StressPlanConfig:
    """Load and validate a YAML or JSON stress test plan."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid plan file {p}: expected mapping at root")
    return StressPlanConfig.model_validate(raw)
