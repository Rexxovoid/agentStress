"""Unit & async tests for the load schedule builder and StressRunner engine."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from agentstress.config import (
    LoadProfileConfig,
    LoadStageConfig,
    ScenarioWeightConfig,
    StressPlanConfig,
    TargetConfig,
)
from agentstress.contracts import ScenarioContext, ScenarioRunner
from agentstress.engine import StressRunner, build_schedule, target_load_at, total_duration
from agentstress.models import RequestRecord


class TestScheduler:
    def test_explicit_stages_returned_verbatim(self) -> None:
        custom = [
            LoadStageConfig(label="warm", duration_seconds=5.0, target=2.0),
            LoadStageConfig(label="peak", duration_seconds=10.0, target=12.0),
        ]
        load = LoadProfileConfig(model="closed_vu", shape="step", stages=custom)
        stages = build_schedule(load)
        assert stages == custom
        assert total_duration(stages) == pytest.approx(15.0)

    def test_constant_shape(self) -> None:
        load = LoadProfileConfig(model="closed_vu", shape="constant", duration_seconds=20.0, vus=8)
        stages = build_schedule(load)
        assert len(stages) == 1
        assert stages[0].duration_seconds == pytest.approx(20.0)
        assert stages[0].target == 8.0
        assert target_load_at(stages, "constant", 10.0) == (0, "constant", 8.0)

    def test_ramp_shape_and_linear_interpolation(self) -> None:
        load = LoadProfileConfig(model="closed_vu", shape="ramp", duration_seconds=100.0, vus=20)
        stages = build_schedule(load)
        assert len(stages) == 3
        assert [s.duration_seconds for s in stages] == pytest.approx([25.0, 60.0, 15.0])
        assert [s.target for s in stages] == [20.0, 20.0, 5.0]
        assert total_duration(stages) == pytest.approx(100.0)

        # Stage 0 linear ramp: 0 -> 20
        assert target_load_at(stages, "ramp", -5.0) == (0, "warmup", 0.0)
        assert target_load_at(stages, "ramp", 0.0) == (0, "warmup", 0.0)
        idx, label, val = target_load_at(stages, "ramp", 12.5)
        assert (idx, label) == (0, "warmup")
        assert val == pytest.approx(10.0)

        # Stage 1 sustain: 20 -> 20
        idx, label, val = target_load_at(stages, "ramp", 50.0)
        assert (idx, label) == (1, "sustain")
        assert val == pytest.approx(20.0)

        # Stage 2 cooldown: 20 -> 5
        idx, label, val = target_load_at(stages, "ramp", 92.5)
        assert (idx, label) == (2, "cooldown")
        assert val == pytest.approx(12.5)

        # Past end clamps to final target
        idx, label, val = target_load_at(stages, "ramp", 150.0)
        assert (idx, label) == (2, "cooldown")
        assert val == pytest.approx(5.0)

    def test_step_shape_vu_minimum_one_and_open_rps_fractional(self) -> None:
        vu_load = LoadProfileConfig(model="closed_vu", shape="step", duration_seconds=40.0, vus=2)
        vu_stages = build_schedule(vu_load)
        assert len(vu_stages) == 4
        assert [s.duration_seconds for s in vu_stages] == pytest.approx([10.0, 10.0, 10.0, 10.0])
        assert all(s.target >= 1.0 for s in vu_stages)
        assert vu_stages[2].target == 2.0
        assert vu_stages[3].target == 3.0

        rps_load = LoadProfileConfig(model="open_rps", shape="step", duration_seconds=40.0, rps=4.0)
        rps_stages = build_schedule(rps_load)
        assert [s.target for s in rps_stages] == pytest.approx([1.0, 2.0, 4.0, 6.0])
        assert target_load_at(rps_stages, "step", 25.0) == (2, "step-3", 4.0)

    def test_spike_shape(self) -> None:
        load = LoadProfileConfig(model="closed_vu", shape="spike", duration_seconds=100.0, vus=10)
        stages = build_schedule(load)
        assert len(stages) == 4
        assert [s.duration_seconds for s in stages] == pytest.approx([20.0, 25.0, 35.0, 20.0])
        assert [s.target for s in stages] == [3.0, 20.0, 3.0, 3.0]
        assert target_load_at(stages, "spike", 30.0) == (1, "spike", 20.0)
        assert target_load_at(stages, "spike", 60.0) == (2, "recovery", 3.0)

    def test_soak_shape(self) -> None:
        load = LoadProfileConfig(model="open_rps", shape="soak", duration_seconds=100.0, rps=10.0)
        stages = build_schedule(load)
        assert len(stages) == 3
        assert [s.duration_seconds for s in stages] == pytest.approx([10.0, 80.0, 10.0])
        assert [s.target for s in stages] == pytest.approx([5.0, 10.0, 5.0])
        assert target_load_at(stages, "soak", 50.0) == (1, "soak", 10.0)

    def test_target_load_at_empty_stages_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            target_load_at([], "constant", 0.0)


class _FakeChatScenario:
    """Fast deterministic scenario simulating colloquial OrderAgent customer queries."""

    name = "chat_support"
    description = "Simulated colloquial Chinese OrderAgent chat"
    target_kind = "orderagent"

    def __init__(
        self,
        *,
        tracker: dict[str, Any],
        scenario_name: str = "chat_support",
        sleep_s: float = 0.005,
        emit_and_return: bool = False,
        fail_on_iter: int | None = None,
    ) -> None:
        self.name = scenario_name
        self._tracker = tracker
        self._sleep_s = sleep_s
        self._emit_and_return = emit_and_return
        self._fail_on_iter = fail_on_iter

    async def setup_vu(self, ctx: ScenarioContext) -> None:
        self._tracker["setup_vus"].append((ctx.vu_id, self.name))
        ctx.shared_state["session_token"] = f"tok-{ctx.vu_id}"

    async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
        self._tracker["in_flight"] += 1
        self._tracker["max_in_flight"] = max(
            self._tracker["max_in_flight"], self._tracker["in_flight"]
        )
        try:
            assert ctx.shared_state.get("session_token") == f"tok-{ctx.vu_id}"
            started = time.time()
            if self._sleep_s > 0:
                await asyncio.sleep(self._sleep_s)
            if self._fail_on_iter is not None and ctx.iteration == self._fail_on_iter:
                raise RuntimeError("订单查询服务临时超时")
            ended = time.time()
            query = str(ctx.params.get("query", "我这蓝牙耳机左耳突然没声音了咋办"))
            rec = RequestRecord(
                run_id=ctx.run_id,
                vu_id=ctx.vu_id,
                iteration=ctx.iteration,
                scenario=self.name,
                step="chat",
                method="POST",
                endpoint="/api/chat",
                started_at=started,
                ended_at=ended,
                latency_ms=max((ended - started) * 1000.0, 0.1),
                status_code=200,
                success=True,
                bytes_sent=len(query.encode("utf-8")),
                bytes_received=256,
                tags={"query": query},
            )
            if self._emit_and_return:
                ctx.emit(rec)
                return [rec]
            return [rec]
        finally:
            self._tracker["in_flight"] -= 1

    async def teardown_vu(self, ctx: ScenarioContext) -> None:
        self._tracker["teardown_vus"].append((ctx.vu_id, self.name))


def _new_tracker() -> dict[str, Any]:
    return {
        "setup_vus": [],
        "teardown_vus": [],
        "in_flight": 0,
        "max_in_flight": 0,
    }


class TestStressRunnerClosedVU:
    async def test_constant_closed_vu_lifecycle_and_no_double_count(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-earbud-smoke",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="closed_vu",
                shape="constant",
                duration_seconds=0.25,
                vus=3,
                think_time_min_ms=5.0,
                think_time_max_ms=10.0,
                seed=123,
            ),
            scenarios=[
                ScenarioWeightConfig(
                    name="chat_support",
                    weight=1.0,
                    params={"query": "我这蓝牙耳机左耳突然没声音了咋办"},
                )
            ],
        )

        def factory() -> ScenarioRunner:
            return _FakeChatScenario(tracker=tracker, sleep_s=0.005, emit_and_return=True)

        runner = StressRunner(plan, {"chat_support": factory})
        summary, records = await runner.run(run_id="run-vu-const")

        assert summary.run_id == "run-vu-const"
        assert summary.total_requests == len(records)
        assert summary.total_requests >= 6
        assert summary.total_errors == 0
        assert summary.peak_vus == 3
        # Each of the 3 VUs called setup_vu once and teardown_vu once
        assert sorted(vu for vu, _ in tracker["setup_vus"]) == [1, 2, 3]
        assert sorted(vu for vu, _ in tracker["teardown_vus"]) == [1, 2, 3]
        assert all(r.tags["query"] == "我这蓝牙耳机左耳突然没声音了咋办" for r in records)

    async def test_dynamic_scaling_up_and_down_step_stages(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-step-scale",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="closed_vu",
                shape="step",
                think_time_min_ms=5.0,
                think_time_max_ms=10.0,
                stages=[
                    LoadStageConfig(label="low", duration_seconds=0.12, target=2.0),
                    LoadStageConfig(label="high", duration_seconds=0.15, target=5.0),
                    LoadStageConfig(label="down", duration_seconds=0.12, target=1.0),
                ],
                seed=7,
            ),
            scenarios=[
                ScenarioWeightConfig(
                    name="chat_support",
                    weight=1.0,
                    params={"query": "刚买的降噪耳机连不上手机怎么弄"},
                )
            ],
        )

        runner = StressRunner(
            plan,
            {"chat_support": lambda: _FakeChatScenario(tracker=tracker, sleep_s=0.005)},
        )
        summary, records = await runner.run(run_id="run-vu-scale")

        assert summary.total_requests == len(records)
        assert summary.peak_vus >= 5
        assert len(summary.step_profile) == 3
        assert [p.stage_label for p in summary.step_profile] == ["low", "high", "down"]
        # Every VU that ran setup_vu must also have run teardown_vu cleanly
        setup_ids = sorted(vu for vu, _ in tracker["setup_vus"])
        teardown_ids = sorted(vu for vu, _ in tracker["teardown_vus"])
        assert len(setup_ids) >= 5
        assert setup_ids == teardown_ids

    async def test_weighted_scenario_distribution(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-weighted-mix",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="closed_vu",
                shape="constant",
                duration_seconds=0.30,
                vus=4,
                think_time_min_ms=0.0,
                think_time_max_ms=0.0,
                seed=42,
            ),
            scenarios=[
                ScenarioWeightConfig(
                    name="heavy_chat",
                    weight=0.85,
                    params={"query": "这耳机充了一晚上电怎么还是红灯"},
                ),
                ScenarioWeightConfig(
                    name="light_refund",
                    weight=0.15,
                    params={"query": "我想把上周买的耳机退了"},
                ),
            ],
        )
        registry: dict[str, Any] = {
            "heavy_chat": lambda: _FakeChatScenario(
                tracker=tracker, scenario_name="heavy_chat", sleep_s=0.002
            ),
            "light_refund": lambda: _FakeChatScenario(
                tracker=tracker, scenario_name="light_refund", sleep_s=0.002
            ),
        }
        runner = StressRunner(plan, registry)
        summary, records = await runner.run(run_id="run-weighted")

        by_name = {g.name: g.requests for g in summary.by_scenario}
        assert "heavy_chat" in by_name
        assert "light_refund" in by_name
        assert by_name["heavy_chat"] > by_name["light_refund"] * 2
        assert len(records) == summary.total_requests

    async def test_ramp_shape_closed_vu_scales_from_zero(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-vu-ramp",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="closed_vu",
                shape="ramp",
                duration_seconds=0.30,
                vus=4,
                think_time_min_ms=5.0,
                think_time_max_ms=10.0,
                seed=55,
            ),
            scenarios=[
                ScenarioWeightConfig(
                    name="chat_support",
                    weight=1.0,
                    params={"query": "耳机充电盒灯不亮了能修不"},
                )
            ],
        )
        runner = StressRunner(
            plan,
            {"chat_support": lambda: _FakeChatScenario(tracker=tracker, sleep_s=0.004)},
        )
        summary, records = await runner.run()

        assert summary.run_id.startswith("run-")
        assert summary.total_requests == len(records)
        assert summary.total_requests >= 4
        assert summary.peak_vus >= 3
        assert len(summary.step_profile) == 3
        assert sorted(tracker["setup_vus"]) == sorted(tracker["teardown_vus"])


class TestStressRunnerOpenRPS:
    async def test_open_rps_constant_pacing(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-open-constant",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="open_rps",
                shape="constant",
                duration_seconds=0.30,
                rps=25.0,
                poisson_arrivals=False,
                max_open_concurrency=20,
                seed=99,
            ),
            scenarios=[
                ScenarioWeightConfig(
                    name="chat_support",
                    weight=1.0,
                    params={"query": "我的快递卡在中转站两天没动了帮忙查下"},
                )
            ],
        )
        runner = StressRunner(
            plan,
            {"chat_support": lambda: _FakeChatScenario(tracker=tracker, sleep_s=0.002)},
        )
        summary, records = await runner.run(run_id="run-open-const")

        assert summary.load_model == "open_rps"
        assert summary.total_requests == len(records)
        assert 5 <= summary.total_requests <= 12
        assert summary.metadata["dropped_arrivals"] == 0
        # All initialized slots cleanly torn down
        assert sorted(tracker["setup_vus"]) == sorted(tracker["teardown_vus"])

    async def test_open_rps_poisson_arrivals(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-open-poisson",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="open_rps",
                shape="constant",
                duration_seconds=0.30,
                rps=35.0,
                poisson_arrivals=True,
                max_open_concurrency=30,
                seed=2025,
            ),
            scenarios=[ScenarioWeightConfig(name="chat_support", weight=1.0)],
        )
        runner = StressRunner(
            plan,
            {"chat_support": lambda: _FakeChatScenario(tracker=tracker, sleep_s=0.002)},
        )
        summary, records = await runner.run(run_id="run-open-poisson")

        assert summary.total_requests == len(records)
        assert summary.total_requests >= 3
        assert summary.metadata["dropped_arrivals"] == 0

    async def test_open_rps_max_concurrency_backpressure_tracks_dropped_arrivals(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-open-backpressure",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="open_rps",
                shape="constant",
                duration_seconds=0.25,
                rps=60.0,
                poisson_arrivals=False,
                max_open_concurrency=2,
                seed=11,
            ),
            scenarios=[ScenarioWeightConfig(name="chat_support", weight=1.0)],
        )
        runner = StressRunner(
            plan,
            {"chat_support": lambda: _FakeChatScenario(tracker=tracker, sleep_s=0.12)},
        )
        summary, records = await runner.run(run_id="run-open-cap")

        assert tracker["max_in_flight"] <= 2
        assert summary.peak_vus <= 2
        assert summary.metadata["dropped_arrivals"] > 0
        assert any("dropped" in note for note in summary.notes)
        assert summary.total_requests == len(records)
        assert sorted(tracker["setup_vus"]) == sorted(tracker["teardown_vus"])

    async def test_open_rps_ramp_shape_executes_smoothly(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-open-ramp",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="open_rps",
                shape="ramp",
                duration_seconds=0.30,
                rps=30.0,
                poisson_arrivals=False,
                max_open_concurrency=20,
                seed=77,
            ),
            scenarios=[ScenarioWeightConfig(name="chat_support", weight=1.0)],
        )
        runner = StressRunner(
            plan,
            {"chat_support": lambda: _FakeChatScenario(tracker=tracker, sleep_s=0.002)},
        )
        summary, records = await runner.run(run_id="run-open-ramp")

        assert summary.total_requests == len(records)
        assert summary.total_requests >= 3
        assert len(summary.step_profile) == 3
        assert sorted(tracker["setup_vus"]) == sorted(tracker["teardown_vus"])


class TestStressRunnerCallbacksAndResilience:
    async def test_progress_callback_and_health_probe(self) -> None:
        tracker = _new_tracker()
        progress_events: list[dict[str, Any]] = []
        probe_calls = 0

        async def _probe() -> dict[str, Any]:
            nonlocal probe_calls
            probe_calls += 1
            if probe_calls == 2:
                raise ConnectionError("probe transient error")
            return {"ok": True, "active_sessions": probe_calls}

        plan = StressPlanConfig(
            name="orderagent-telemetry-hooks",
            target=TargetConfig(health_poll_interval_seconds=0.10),
            load=LoadProfileConfig(
                model="closed_vu",
                shape="constant",
                duration_seconds=0.30,
                vus=2,
                think_time_min_ms=5.0,
                think_time_max_ms=10.0,
            ),
            scenarios=[ScenarioWeightConfig(name="chat_support", weight=1.0)],
        )
        runner = StressRunner(
            plan,
            {"chat_support": lambda: _FakeChatScenario(tracker=tracker, sleep_s=0.005)},
            on_progress=progress_events.append,
            health_probe=_probe,
        )
        summary, _ = await runner.run(run_id="run-hooks")

        assert len(progress_events) >= 1
        snap = progress_events[0]
        assert snap["run_id"] == "run-hooks"
        assert "active_vus" in snap
        assert "target_load" in snap
        assert "stage_label" in snap

        assert len(summary.health_samples) >= 2
        assert summary.health_samples[0]["ok"] is True
        assert "timestamp_iso" in summary.health_samples[0]
        assert any(s.get("ok") is False for s in summary.health_samples)

    async def test_uncaught_scenario_exception_recorded_as_unknown_error(self) -> None:
        tracker = _new_tracker()
        plan = StressPlanConfig(
            name="orderagent-fault-resilience",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="closed_vu",
                shape="constant",
                duration_seconds=0.20,
                vus=2,
                think_time_min_ms=5.0,
                think_time_max_ms=10.0,
            ),
            scenarios=[ScenarioWeightConfig(name="flaky_chat", weight=1.0)],
        )
        runner = StressRunner(
            plan,
            {
                "flaky_chat": lambda: _FakeChatScenario(
                    tracker=tracker,
                    scenario_name="flaky_chat",
                    sleep_s=0.005,
                    fail_on_iter=1,
                )
            },
        )
        summary, records = await runner.run(run_id="run-fault")

        # Iteration 1 failed on both VUs, later iterations succeeded without crashing runner
        assert summary.total_errors == 2
        assert summary.total_successes >= 2
        assert summary.error_categories.get("unknown_error") == 2
        err_recs = [r for r in records if not r.success]
        assert len(err_recs) == 2
        assert all("订单查询服务临时超时" in (r.error_detail or "") for r in err_recs)

    async def test_setup_vu_exception_does_not_crash_runner(self) -> None:
        class _BrokenSetupScenario:
            name = "broken_setup"
            description = "Fails during setup_vu"
            target_kind = "orderagent"

            async def setup_vu(self, ctx: ScenarioContext) -> None:
                raise RuntimeError("登录接口暂时不可用")

            async def execute(self, ctx: ScenarioContext) -> list[RequestRecord]:
                return []

            async def teardown_vu(self, ctx: ScenarioContext) -> None:
                return None

        plan = StressPlanConfig(
            name="orderagent-broken-setup",
            target=TargetConfig(health_poll_interval_seconds=0.0),
            load=LoadProfileConfig(
                model="closed_vu",
                shape="constant",
                duration_seconds=0.15,
                vus=1,
                think_time_min_ms=20.0,
                think_time_max_ms=20.0,
            ),
            scenarios=[ScenarioWeightConfig(name="broken_setup", weight=1.0)],
        )
        runner = StressRunner(plan, {"broken_setup": _BrokenSetupScenario})
        summary, records = await runner.run(run_id="run-broken-setup")

        assert summary.total_errors >= 1
        assert summary.error_categories.get("unknown_error", 0) >= 1
        assert all(r.step == "setup_vu" for r in records)
        assert all("登录接口暂时不可用" in (r.error_detail or "") for r in records)

    def test_unknown_scenario_raises_value_error(self) -> None:
        plan = StressPlanConfig(
            scenarios=[ScenarioWeightConfig(name="nonexistent_scenario", weight=1.0)]
        )
        with pytest.raises(ValueError, match="Unknown scenario"):
            StressRunner(plan, {})
