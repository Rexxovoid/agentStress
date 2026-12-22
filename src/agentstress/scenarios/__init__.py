"""Scenario registry and realistic workload implementations for agentStress."""

from __future__ import annotations

from agentstress.contracts import ScenarioFactory
from agentstress.scenarios.gateway_scenarios import LLMGatewayStreamScenario
from agentstress.scenarios.orderagent_scenarios import (
    AdminEvolutionLoadScenario,
    CatalogBrowseScenario,
    ConcurrencyChaosScenario,
    ExplicitHandoffScenario,
    OrderAndReturnPolicyScenario,
    QualityMultiturnScenario,
    SafetyFastHandoffScenario,
    resolve_user_pool,
)

_SCENARIO_REGISTRY: dict[str, ScenarioFactory] = {
    CatalogBrowseScenario.name: CatalogBrowseScenario,
    QualityMultiturnScenario.name: QualityMultiturnScenario,
    SafetyFastHandoffScenario.name: SafetyFastHandoffScenario,
    ExplicitHandoffScenario.name: ExplicitHandoffScenario,
    OrderAndReturnPolicyScenario.name: OrderAndReturnPolicyScenario,
    ConcurrencyChaosScenario.name: ConcurrencyChaosScenario,
    AdminEvolutionLoadScenario.name: AdminEvolutionLoadScenario,
    LLMGatewayStreamScenario.name: LLMGatewayStreamScenario,
}


def get_scenario_registry() -> dict[str, ScenarioFactory]:
    """Return a copy of the mapping from scenario name to ScenarioFactory."""
    return dict(_SCENARIO_REGISTRY)


def list_scenarios() -> list[dict[str, str]]:
    """Return metadata dicts (name, target_kind, description) for all built-in scenarios."""
    items: list[dict[str, str]] = []
    for factory in _SCENARIO_REGISTRY.values():
        runner = factory()
        items.append(
            {
                "name": runner.name,
                "target_kind": runner.target_kind,
                "description": runner.description,
            }
        )
    return items


__all__ = [
    "AdminEvolutionLoadScenario",
    "CatalogBrowseScenario",
    "ConcurrencyChaosScenario",
    "ExplicitHandoffScenario",
    "LLMGatewayStreamScenario",
    "OrderAndReturnPolicyScenario",
    "QualityMultiturnScenario",
    "SafetyFastHandoffScenario",
    "get_scenario_registry",
    "list_scenarios",
    "resolve_user_pool",
]
