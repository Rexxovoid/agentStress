"""Asyncio load-generation engine supporting closed-VU and open-loop RPS models."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from agentstress.config import LoadStageConfig, ScenarioWeightConfig, StressPlanConfig
from agentstress.contracts import ScenarioContext, ScenarioFactory, ScenarioRunner
from agentstress.engine.scheduler import build_schedule, target_load_at, total_duration
from agentstress.metrics.stats import MetricsAggregator
from agentstress.models import RequestRecord, RunSummary


async def _sleep_interruptible(seconds: float, stop_event: asyncio.Event) -> None:
    """Sleep for ``seconds`` unless ``stop_event`` is set first."""
    if seconds <= 0.0:
        return
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=seconds)
    except TimeoutError:
        return


@dataclass
class _VUWorker:
    vu_id: int
    stop_event: asyncio.Event
    task: asyncio.Task[None] | None = None


@dataclass
class _RunState:
    active_vus: int = 0
    dropped_arrivals: int = 0
    peak_vus_by_sec: dict[int, int] = field(default_factory=dict)
    target_by_sec: dict[int, float] = field(default_factory=dict)


class StressRunner:
    """Orchestrates virtual users / open-loop arrivals, telemetry collection, and probes."""

    def __init__(
        self,
        plan: StressPlanConfig,
        registry: dict[str, ScenarioFactory],
        *,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        health_probe: Callable[[], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        self.plan = plan
        self.registry = dict(registry)
        self.on_progress = on_progress
        self.health_probe = health_probe

        missing = [sc.name for sc in plan.scenarios if sc.name not in self.registry]
        if missing:
            raise ValueError(
                f"Unknown scenario(s) in plan: {missing}; registered: {sorted(self.registry)}"
            )

        self._scenarios: list[ScenarioWeightConfig] = list(plan.scenarios)
        self._weights: list[float] = [sc.weight for sc in self._scenarios]

    def _emit_record(
        self,
        rec: RequestRecord,
        aggregator: MetricsAggregator,
        all_records: list[RequestRecord],
    ) -> None:
        aggregator.add(rec)
        all_records.append(rec)

    def _make_error_record(
        self,
        *,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        step: str,
        started_wall: float,
        ended_wall: float,
        latency_ms: float,
        exc: Exception,
    ) -> RequestRecord:
        return RequestRecord(
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=step,
            method="INTERNAL",
            endpoint=f"scenario://{scenario}",
            started_at=started_wall,
            ended_at=ended_wall,
            latency_ms=max(latency_ms, 0.0),
            status_code=None,
            success=False,
            expected_status=False,
            error_category="unknown_error",
            error_detail=f"{type(exc).__name__}: {exc}",
        )

    async def _execute_scenario_once(
        self,
        *,
        run_id: str,
        vu_id: int,
        iteration: int,
        sc_cfg: ScenarioWeightConfig,
        runner: ScenarioRunner,
        shared_state: dict[str, Any],
        aggregator: MetricsAggregator,
        all_records: list[RequestRecord],
    ) -> None:
        emitted_ids: set[int] = set()

        def _on_emit(rec: RequestRecord) -> None:
            emitted_ids.add(id(rec))
            self._emit_record(rec, aggregator, all_records)

        ctx = ScenarioContext(
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            plan=self.plan,
            params=dict(sc_cfg.params),
            shared_state=shared_state,
            record=_on_emit,
        )

        iter_started_wall = time.time()
        iter_started_mono = time.monotonic()
        try:
            returned = await runner.execute(ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            iter_ended_wall = time.time()
            latency_ms = (time.monotonic() - iter_started_mono) * 1000.0
            err_rec = self._make_error_record(
                run_id=run_id,
                vu_id=vu_id,
                iteration=iteration,
                scenario=sc_cfg.name,
                step="execute",
                started_wall=iter_started_wall,
                ended_wall=iter_ended_wall,
                latency_ms=latency_ms,
                exc=exc,
            )
            self._emit_record(err_rec, aggregator, all_records)
            return

        if returned:
            for rec in returned:
                if id(rec) not in emitted_ids:
                    self._emit_record(rec, aggregator, all_records)

    async def _ensure_vu_scenario(
        self,
        *,
        run_id: str,
        vu_id: int,
        sc_cfg: ScenarioWeightConfig,
        vu_scenarios: dict[str, tuple[ScenarioRunner, ScenarioWeightConfig]],
        shared_state: dict[str, Any],
        aggregator: MetricsAggregator,
        all_records: list[RequestRecord],
    ) -> ScenarioRunner | None:
        existing = vu_scenarios.get(sc_cfg.name)
        if existing is not None:
            return existing[0]

        runner = self.registry[sc_cfg.name]()

        def _on_emit(rec: RequestRecord) -> None:
            self._emit_record(rec, aggregator, all_records)

        setup_ctx = ScenarioContext(
            run_id=run_id,
            vu_id=vu_id,
            iteration=0,
            plan=self.plan,
            params=dict(sc_cfg.params),
            shared_state=shared_state,
            record=_on_emit,
        )
        started_wall = time.time()
        started_mono = time.monotonic()
        try:
            await runner.setup_vu(setup_ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ended_wall = time.time()
            latency_ms = (time.monotonic() - started_mono) * 1000.0
            err_rec = self._make_error_record(
                run_id=run_id,
                vu_id=vu_id,
                iteration=0,
                scenario=sc_cfg.name,
                step="setup_vu",
                started_wall=started_wall,
                ended_wall=ended_wall,
                latency_ms=latency_ms,
                exc=exc,
            )
            self._emit_record(err_rec, aggregator, all_records)
            return None

        vu_scenarios[sc_cfg.name] = (runner, sc_cfg)
        return runner

    async def _teardown_vu_scenarios(
        self,
        *,
        run_id: str,
        vu_id: int,
        vu_scenarios: dict[str, tuple[ScenarioRunner, ScenarioWeightConfig]],
        shared_state: dict[str, Any],
        aggregator: MetricsAggregator,
        all_records: list[RequestRecord],
    ) -> None:
        def _on_emit(rec: RequestRecord) -> None:
            self._emit_record(rec, aggregator, all_records)

        for runner, sc_cfg in vu_scenarios.values():
            teardown_ctx = ScenarioContext(
                run_id=run_id,
                vu_id=vu_id,
                iteration=0,
                plan=self.plan,
                params=dict(sc_cfg.params),
                shared_state=shared_state,
                record=_on_emit,
            )
            try:
                await runner.teardown_vu(teardown_ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                aggregator.add_note(
                    f"VU {vu_id} teardown_vu error in {sc_cfg.name}: {type(exc).__name__}: {exc}"
                )

    async def _run_ticker(
        self,
        *,
        run_id: str,
        stages: list[LoadStageConfig],
        total_dur: float,
        run_started_mono: float,
        stop_event: asyncio.Event,
        state: _RunState,
        aggregator: MetricsAggregator,
    ) -> None:
        def _emit_tick(second_offset: int, elapsed: float) -> None:
            stage_idx, stage_label, target_load = target_load_at(
                stages, self.plan.load.shape, elapsed
            )
            observed_vus = max(state.active_vus, state.peak_vus_by_sec.get(second_offset, 0))
            state.peak_vus_by_sec[second_offset] = observed_vus
            state.target_by_sec[second_offset] = target_load
            aggregator.record_active_vus(second_offset, observed_vus, target_load)

            if self.on_progress is not None:
                snapshot: dict[str, Any] = {
                    "run_id": run_id,
                    "elapsed_seconds": elapsed,
                    "duration_seconds": total_dur,
                    "second_offset": second_offset,
                    "stage_index": stage_idx,
                    "stage_label": stage_label,
                    "active_vus": state.active_vus,
                    "target_load": target_load,
                    "total_requests": aggregator.total_requests,
                    "total_successes": aggregator.total_successes,
                    "total_errors": aggregator.total_errors,
                    "error_rate": aggregator.current_error_rate,
                    "current_rps": aggregator.total_requests / max(elapsed, 0.001),
                    "dropped_arrivals": state.dropped_arrivals,
                }
                try:
                    self.on_progress(snapshot)
                except Exception as exc:
                    aggregator.add_note(f"on_progress callback error: {type(exc).__name__}: {exc}")

        _emit_tick(0, max(0.0, time.monotonic() - run_started_mono))
        next_sec = 1

        while not stop_event.is_set():
            wait_s = (run_started_mono + next_sec) - time.monotonic()
            if wait_s > 0.0:
                await _sleep_interruptible(wait_s, stop_event)
            if stop_event.is_set():
                break
            elapsed = max(0.0, time.monotonic() - run_started_mono)
            _emit_tick(next_sec, elapsed)
            next_sec += 1

    async def _run_health_poller(
        self,
        *,
        run_started_mono: float,
        stop_event: asyncio.Event,
        aggregator: MetricsAggregator,
    ) -> None:
        assert self.health_probe is not None
        interval = self.plan.target.health_poll_interval_seconds

        while not stop_event.is_set():
            elapsed = max(0.0, time.monotonic() - run_started_mono)
            now_iso = datetime.now(UTC).isoformat()
            try:
                raw_sample = await self.health_probe()
                sample = dict(raw_sample) if isinstance(raw_sample, dict) else {"value": raw_sample}
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                sample = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

            sample.setdefault("timestamp_iso", now_iso)
            sample.setdefault("elapsed_seconds", round(elapsed, 3))
            aggregator.add_health_sample(sample)

            await _sleep_interruptible(interval, stop_event)

    async def _run_closed_vu(
        self,
        *,
        run_id: str,
        stages: list[LoadStageConfig],
        total_dur: float,
        run_started_mono: float,
        state: _RunState,
        aggregator: MetricsAggregator,
        all_records: list[RequestRecord],
        start_bg: Callable[[], None],
    ) -> None:
        load = self.plan.load
        active_workers: list[_VUWorker] = []
        all_tasks: list[asyncio.Task[None]] = []
        next_vu_id = 1

        def _note_concurrency(elapsed: float, target_load: float) -> None:
            sec = max(0, int(elapsed))
            state.peak_vus_by_sec[sec] = max(state.peak_vus_by_sec.get(sec, 0), state.active_vus)
            state.target_by_sec[sec] = target_load

        async def _vu_loop(worker: _VUWorker) -> None:
            vu_id = worker.vu_id
            vu_rng = random.Random(load.seed ^ (vu_id * 0x9E3779B1))
            shared_state: dict[str, Any] = {}
            vu_scenarios: dict[str, tuple[ScenarioRunner, ScenarioWeightConfig]] = {}
            iteration = 0

            try:
                while not worker.stop_event.is_set():
                    iteration += 1
                    sc_cfg = vu_rng.choices(self._scenarios, weights=self._weights, k=1)[0]
                    runner = await self._ensure_vu_scenario(
                        run_id=run_id,
                        vu_id=vu_id,
                        sc_cfg=sc_cfg,
                        vu_scenarios=vu_scenarios,
                        shared_state=shared_state,
                        aggregator=aggregator,
                        all_records=all_records,
                    )
                    if runner is not None and not worker.stop_event.is_set():
                        await self._execute_scenario_once(
                            run_id=run_id,
                            vu_id=vu_id,
                            iteration=iteration,
                            sc_cfg=sc_cfg,
                            runner=runner,
                            shared_state=shared_state,
                            aggregator=aggregator,
                            all_records=all_records,
                        )

                    if worker.stop_event.is_set():
                        break

                    if load.think_time_max_ms > 0.0:
                        think_ms = vu_rng.uniform(load.think_time_min_ms, load.think_time_max_ms)
                        if think_ms > 0.0:
                            await _sleep_interruptible(think_ms / 1000.0, worker.stop_event)
                        else:
                            await asyncio.sleep(0)
                    else:
                        await asyncio.sleep(0)
            finally:
                try:
                    await self._teardown_vu_scenarios(
                        run_id=run_id,
                        vu_id=vu_id,
                        vu_scenarios=vu_scenarios,
                        shared_state=shared_state,
                        aggregator=aggregator,
                        all_records=all_records,
                    )
                finally:
                    state.active_vus = max(0, state.active_vus - 1)

        def _reconcile(elapsed: float) -> None:
            nonlocal next_vu_id
            _, _, target_load = target_load_at(stages, load.shape, elapsed)
            desired_vus = max(0, round(target_load))

            while len(active_workers) < desired_vus:
                worker = _VUWorker(vu_id=next_vu_id, stop_event=asyncio.Event())
                next_vu_id += 1
                state.active_vus += 1
                worker.task = asyncio.create_task(_vu_loop(worker))
                active_workers.append(worker)
                all_tasks.append(worker.task)

            while len(active_workers) > desired_vus:
                worker = active_workers.pop()
                worker.stop_event.set()

            _note_concurrency(elapsed, target_load)

        _reconcile(0.0)
        start_bg()

        min_stage_dur = min(stage.duration_seconds for stage in stages)
        control_interval = min(0.05, max(0.005, min_stage_dur / 4.0))

        while True:
            elapsed = time.monotonic() - run_started_mono
            if elapsed >= total_dur:
                break
            _reconcile(elapsed)
            remaining = total_dur - elapsed
            if remaining <= 0.0:
                break
            await asyncio.sleep(min(control_interval, remaining))

        for worker in active_workers:
            worker.stop_event.set()
        active_workers.clear()

        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)

    async def _run_open_rps(
        self,
        *,
        run_id: str,
        stages: list[LoadStageConfig],
        total_dur: float,
        run_started_mono: float,
        state: _RunState,
        aggregator: MetricsAggregator,
        all_records: list[RequestRecord],
        start_bg: Callable[[], None],
    ) -> None:
        load = self.plan.load
        rng = random.Random(load.seed)
        sem = asyncio.Semaphore(load.max_open_concurrency)
        free_slots: list[int] = list(range(load.max_open_concurrency, 0, -1))
        slot_states: dict[int, dict[str, Any]] = {}
        slot_scenarios: dict[int, dict[str, tuple[ScenarioRunner, ScenarioWeightConfig]]] = {}
        slot_iterations: dict[int, int] = {}
        spawned_tasks: set[asyncio.Task[None]] = set()

        stage_ends: list[float] = []
        acc = 0.0
        for stage in stages:
            acc += stage.duration_seconds
            stage_ends.append(acc)

        def _next_interval(rate: float) -> float:
            if load.poisson_arrivals:
                return rng.expovariate(rate)
            return 1.0 / rate

        async def _run_arrival(slot_id: int, sc_cfg: ScenarioWeightConfig) -> None:
            try:
                shared_state = slot_states.setdefault(slot_id, {})
                vu_scenarios = slot_scenarios.setdefault(slot_id, {})
                iteration = slot_iterations.get(slot_id, 0) + 1
                slot_iterations[slot_id] = iteration

                runner = await self._ensure_vu_scenario(
                    run_id=run_id,
                    vu_id=slot_id,
                    sc_cfg=sc_cfg,
                    vu_scenarios=vu_scenarios,
                    shared_state=shared_state,
                    aggregator=aggregator,
                    all_records=all_records,
                )
                if runner is not None:
                    await self._execute_scenario_once(
                        run_id=run_id,
                        vu_id=slot_id,
                        iteration=iteration,
                        sc_cfg=sc_cfg,
                        runner=runner,
                        shared_state=shared_state,
                        aggregator=aggregator,
                        all_records=all_records,
                    )
            finally:
                state.active_vus = max(0, state.active_vus - 1)
                free_slots.append(slot_id)
                sem.release()

        start_bg()

        _, _, init_rate = target_load_at(stages, load.shape, 0.0)
        if init_rate > 0.0:
            next_arrival_mono = run_started_mono + (
                _next_interval(init_rate) if load.poisson_arrivals else 0.0
            )
        else:
            next_arrival_mono = run_started_mono + 0.01

        end_mono = run_started_mono + total_dur

        while True:
            now_mono = time.monotonic()
            elapsed = now_mono - run_started_mono
            if elapsed >= total_dur:
                break

            stage_idx, _, rate = target_load_at(stages, load.shape, elapsed)
            if rate <= 0.0:
                await asyncio.sleep(min(0.02, max(0.0, total_dur - elapsed)))
                next_arrival_mono = time.monotonic()
                continue

            if now_mono < next_arrival_mono:
                stage_end_mono = run_started_mono + stage_ends[stage_idx]
                wake_mono = min(next_arrival_mono, stage_end_mono, end_mono)
                if load.shape == "ramp":
                    wake_mono = min(wake_mono, now_mono + 0.02)
                sleep_s = wake_mono - now_mono
                if sleep_s > 0.0:
                    await asyncio.sleep(sleep_s)

                after_mono = time.monotonic()
                after_elapsed = after_mono - run_started_mono
                if after_elapsed >= total_dur:
                    break

                new_stage_idx, _, new_rate = target_load_at(stages, load.shape, after_elapsed)
                if new_stage_idx != stage_idx:
                    if new_rate > 0.0:
                        next_arrival_mono = after_mono + (
                            _next_interval(new_rate) if load.poisson_arrivals else 0.0
                        )
                    else:
                        next_arrival_mono = after_mono + 0.01
                    continue

                if after_mono < next_arrival_mono:
                    if load.shape == "ramp" and new_rate > rate and new_rate > 0.0:
                        next_arrival_mono = min(
                            next_arrival_mono, after_mono + _next_interval(new_rate)
                        )
                    continue

            # Schedule next arrival BEFORE executing to avoid Coordinated Omission.
            interval = _next_interval(rate)
            next_arrival_mono += interval

            sec = max(0, int(time.monotonic() - run_started_mono))
            state.target_by_sec[sec] = rate

            if sem.locked():
                state.dropped_arrivals += 1
                await asyncio.sleep(0)
                continue

            await sem.acquire()
            slot_id = free_slots.pop()
            sc_cfg = rng.choices(self._scenarios, weights=self._weights, k=1)[0]
            state.active_vus += 1
            state.peak_vus_by_sec[sec] = max(state.peak_vus_by_sec.get(sec, 0), state.active_vus)

            task = asyncio.create_task(_run_arrival(slot_id, sc_cfg))
            spawned_tasks.add(task)
            task.add_done_callback(spawned_tasks.discard)
            await asyncio.sleep(0)

        if spawned_tasks:
            await asyncio.gather(*list(spawned_tasks), return_exceptions=True)

        for slot_id, vu_scenarios in slot_scenarios.items():
            await self._teardown_vu_scenarios(
                run_id=run_id,
                vu_id=slot_id,
                vu_scenarios=vu_scenarios,
                shared_state=slot_states.get(slot_id, {}),
                aggregator=aggregator,
                all_records=all_records,
            )

    async def run(self, *, run_id: str | None = None) -> tuple[RunSummary, list[RequestRecord]]:
        """Execute the configured stress test plan and return ``(RunSummary, records)``."""
        resolved_run_id = run_id or (
            f"run-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        )
        stages = build_schedule(self.plan.load)
        total_dur = total_duration(stages)

        run_started_wall = time.time()
        run_started_mono = time.monotonic()

        aggregator = MetricsAggregator(
            run_id=resolved_run_id,
            plan=self.plan,
            started_at=run_started_wall,
        )
        all_records: list[RequestRecord] = []
        state = _RunState()
        bg_stop_event = asyncio.Event()
        bg_tasks: list[asyncio.Task[None]] = []

        def _start_bg() -> None:
            ticker_task = asyncio.create_task(
                self._run_ticker(
                    run_id=resolved_run_id,
                    stages=stages,
                    total_dur=total_dur,
                    run_started_mono=run_started_mono,
                    stop_event=bg_stop_event,
                    state=state,
                    aggregator=aggregator,
                )
            )
            bg_tasks.append(ticker_task)

            if (
                self.health_probe is not None
                and self.plan.target.health_poll_interval_seconds > 0.0
            ):
                health_task = asyncio.create_task(
                    self._run_health_poller(
                        run_started_mono=run_started_mono,
                        stop_event=bg_stop_event,
                        aggregator=aggregator,
                    )
                )
                bg_tasks.append(health_task)

        try:
            if self.plan.load.model == "closed_vu":
                await self._run_closed_vu(
                    run_id=resolved_run_id,
                    stages=stages,
                    total_dur=total_dur,
                    run_started_mono=run_started_mono,
                    state=state,
                    aggregator=aggregator,
                    all_records=all_records,
                    start_bg=_start_bg,
                )
            else:
                await self._run_open_rps(
                    run_id=resolved_run_id,
                    stages=stages,
                    total_dur=total_dur,
                    run_started_mono=run_started_mono,
                    state=state,
                    aggregator=aggregator,
                    all_records=all_records,
                    start_bg=_start_bg,
                )
        finally:
            bg_stop_event.set()
            if bg_tasks:
                await asyncio.gather(*bg_tasks, return_exceptions=True)

        run_ended_wall = time.time()

        # Reconcile peak active VU / concurrency samples captured between ticker ticks.
        for sec, peak_vus in sorted(state.peak_vus_by_sec.items()):
            target_val = state.target_by_sec.get(sec)
            if target_val is None:
                _, _, target_val = target_load_at(stages, self.plan.load.shape, float(sec))
            aggregator.record_active_vus(sec, peak_vus, target_val)

        cursor = 0.0
        for idx, stage in enumerate(stages):
            start_ts = run_started_wall + cursor
            cursor += stage.duration_seconds
            end_ts = run_started_wall + cursor
            if idx == len(stages) - 1:
                end_ts = max(end_ts, run_ended_wall)
            aggregator.record_stage_window(
                stage_index=idx,
                label=stage.label or f"stage-{idx}",
                target_load=stage.target,
                start_ts=start_ts,
                end_ts=end_ts,
            )

        aggregator.set_metadata("seed", self.plan.load.seed)
        aggregator.set_metadata("dropped_arrivals", state.dropped_arrivals)
        aggregator.set_metadata("stage_count", len(stages))
        if state.dropped_arrivals > 0:
            aggregator.add_note(
                f"Open-loop concurrency cap ({self.plan.load.max_open_concurrency}) saturated: "
                f"{state.dropped_arrivals} arrival(s) dropped."
            )

        summary = aggregator.finalize(ended_at=run_ended_wall)
        return summary, all_records
