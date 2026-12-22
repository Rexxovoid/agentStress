"""Scenario execution context and protocol contracts shared across engine and adapters."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from agentstress.config import StressPlanConfig
from agentstress.models import RequestRecord

RecordCallback = Callable[[RequestRecord], None]


@dataclass
class ScenarioContext:
    """Per-VU runtime context passed into scenario executions."""

    run_id: str
    vu_id: int
    iteration: int
    plan: StressPlanConfig
    params: dict[str, Any] = field(default_factory=dict)
    shared_state: dict[str, Any] = field(default_factory=dict)
    record: RecordCallback | None = None

    def emit(self, rec: RequestRecord) -> None:
        if self.record is not None:
            self.record(rec)


class ScenarioRunner(Protocol):
    """Protocol for an executable stress-testing scenario."""

    name: str
    description: str
    target_kind: str

    async def setup_vu(self, ctx: ScenarioContext) -> None:
        """Optional per-VU initialization (e.g. login & CSRF acquisition)."""
        ...

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        """Run one scenario iteration and return recorded RequestRecords."""
        ...

    async def teardown_vu(self, ctx: ScenarioContext) -> None:
        """Optional per-VU cleanup (e.g. close HTTP client / logout)."""
        ...


ScenarioFactory = Callable[[], ScenarioRunner]
AsyncScenarioFn = Callable[[ScenarioContext], Awaitable[list[RequestRecord]]]
