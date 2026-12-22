"""Load schedule synthesis and instantaneous target-load interpolation."""

from __future__ import annotations

from collections.abc import Sequence

from agentstress.config import LoadProfileConfig, LoadStageConfig
from agentstress.models import LoadShape


def _scale_target(base: float, factor: float, *, is_vu: bool) -> float:
    raw = base * factor
    if is_vu:
        return float(max(1, round(raw)))
    return round(max(0.0, raw), 6)


def build_schedule(load: LoadProfileConfig) -> list[LoadStageConfig]:
    """Build ordered load stages from explicit stages or synthesize from shape & base load."""
    if load.stages:
        return list(load.stages)

    is_vu = load.model == "closed_vu"
    base = float(load.vus) if is_vu else float(load.rps)
    dur = float(load.duration_seconds)

    if load.shape == "constant":
        return [
            LoadStageConfig(
                label="constant",
                duration_seconds=dur,
                target=base,
            )
        ]

    if load.shape == "ramp":
        cooldown_target = _scale_target(base, 0.25, is_vu=is_vu)
        return [
            LoadStageConfig(
                label="warmup",
                duration_seconds=dur * 0.25,
                target=base,
            ),
            LoadStageConfig(
                label="sustain",
                duration_seconds=dur * 0.60,
                target=base,
            ),
            LoadStageConfig(
                label="cooldown",
                duration_seconds=dur * 0.15,
                target=cooldown_target,
            ),
        ]

    if load.shape == "step":
        step_dur = dur * 0.25
        factors = (0.25, 0.5, 1.0, 1.5)
        return [
            LoadStageConfig(
                label=f"step-{idx + 1}",
                duration_seconds=step_dur,
                target=_scale_target(base, factor, is_vu=is_vu),
            )
            for idx, factor in enumerate(factors)
        ]

    if load.shape == "spike":
        baseline_target = _scale_target(base, 0.3, is_vu=is_vu)
        spike_target = _scale_target(base, 2.0, is_vu=is_vu)
        return [
            LoadStageConfig(
                label="baseline",
                duration_seconds=dur * 0.20,
                target=baseline_target,
            ),
            LoadStageConfig(
                label="spike",
                duration_seconds=dur * 0.25,
                target=spike_target,
            ),
            LoadStageConfig(
                label="recovery",
                duration_seconds=dur * 0.35,
                target=baseline_target,
            ),
            LoadStageConfig(
                label="post-baseline",
                duration_seconds=dur * 0.20,
                target=baseline_target,
            ),
        ]

    if load.shape == "soak":
        edge_target = _scale_target(base, 0.5, is_vu=is_vu)
        return [
            LoadStageConfig(
                label="warmup",
                duration_seconds=dur * 0.10,
                target=edge_target,
            ),
            LoadStageConfig(
                label="soak",
                duration_seconds=dur * 0.80,
                target=base,
            ),
            LoadStageConfig(
                label="cooldown",
                duration_seconds=dur * 0.10,
                target=edge_target,
            ),
        ]

    raise ValueError(f"Unsupported load shape: {load.shape}")


def total_duration(stages: Sequence[LoadStageConfig]) -> float:
    """Return total duration in seconds across all scheduled stages."""
    return sum(stage.duration_seconds for stage in stages)


def target_load_at(
    stages: list[LoadStageConfig],
    shape: LoadShape,
    elapsed: float,
) -> tuple[int, str, float]:
    """Return ``(stage_index, stage_label, target_load)`` at ``elapsed`` seconds.

    Uses smooth linear interpolation across stage transitions for ``shape == "ramp"``
    (starting from ``0.0`` on stage 0 and from the previous stage's target on subsequent
    stages) and exact step targets for ``step`` / ``spike`` / ``constant`` / ``soak``.
    """
    if not stages:
        raise ValueError("stages must not be empty")

    clamped_elapsed = max(0.0, float(elapsed))
    cursor = 0.0
    stage_idx = len(stages) - 1
    stage_elapsed = stages[-1].duration_seconds

    for idx, stage in enumerate(stages):
        if clamped_elapsed < cursor + stage.duration_seconds:
            stage_idx = idx
            stage_elapsed = clamped_elapsed - cursor
            break
        cursor += stage.duration_seconds

    stage = stages[stage_idx]
    label = stage.label or f"stage-{stage_idx}"

    if shape == "ramp":
        start_target = 0.0 if stage_idx == 0 else stages[stage_idx - 1].target
        end_target = stage.target
        progress = min(max(stage_elapsed / stage.duration_seconds, 0.0), 1.0)
        target = start_target + (end_target - start_target) * progress
        return stage_idx, label, target

    return stage_idx, label, float(stage.target)
