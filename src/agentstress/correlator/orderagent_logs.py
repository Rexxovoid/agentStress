"""White-box log correlator for OrderAgent sanitized diagnostics and evolution decisions."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from agentstress.models import CorrelatedBreakdown, LatencyStats, RequestRecord, StageTimings

_BOTTLENECK_STAGES: tuple[tuple[str, str], ...] = (
    ("selection_ms", "llm_selection"),
    ("retrieval_ms", "rag_retrieval"),
    ("binding_ms", "rag_binding"),
    ("tool_ms", "tool_execution"),
    ("client_overhead_ms", "network_or_queue_overhead"),
)


def _round_ms(value: float) -> float:
    return round(value, 4)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute exact linear-interpolation percentile on a non-empty sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    rank = (q / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(sorted_vals[lo])
    weight = rank - lo
    return float(sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight)


def compute_latency_stats(samples: Sequence[float]) -> LatencyStats:
    """Compute exact LatencyStats from raw millisecond samples without external dependencies."""
    valid = [float(x) for x in samples if isinstance(x, int | float) and math.isfinite(x)]
    if not valid:
        return LatencyStats()
    sorted_vals = sorted(valid)
    n = len(sorted_vals)
    mean_val = sum(sorted_vals) / n
    variance = sum((x - mean_val) ** 2 for x in sorted_vals) / n
    return LatencyStats(
        count=n,
        min_ms=_round_ms(sorted_vals[0]),
        max_ms=_round_ms(sorted_vals[-1]),
        mean_ms=_round_ms(mean_val),
        stddev_ms=_round_ms(math.sqrt(variance)),
        p50_ms=_round_ms(_percentile(sorted_vals, 50.0)),
        p75_ms=_round_ms(_percentile(sorted_vals, 75.0)),
        p90_ms=_round_ms(_percentile(sorted_vals, 90.0)),
        p95_ms=_round_ms(_percentile(sorted_vals, 95.0)),
        p99_ms=_round_ms(_percentile(sorted_vals, 99.0)),
        p999_ms=_round_ms(_percentile(sorted_vals, 99.9)),
    )


def _to_nonneg_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def _seconds_to_ms(value: Any) -> float | None:
    sec = _to_nonneg_float(value)
    if sec is None:
        return None
    return _round_ms(sec * 1000.0)


def _extract_duration_ms(
    mapping: Mapping[str, Any],
    *,
    second_keys: Sequence[str] = ("seconds", "elapsed_seconds", "duration_seconds"),
    ms_keys: Sequence[str] = ("ms", "duration_ms", "elapsed_ms", "latency_ms"),
) -> float | None:
    for key in second_keys:
        if key in mapping:
            ms = _seconds_to_ms(mapping.get(key))
            if ms is not None:
                return ms
    for key in ms_keys:
        if key in mapping:
            ms = _to_nonneg_float(mapping.get(key))
            if ms is not None:
                return _round_ms(ms)
    return None


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _extract_error_code(error_obj: Any) -> str | None:
    if isinstance(error_obj, str):
        return _clean_str(error_obj)
    if isinstance(error_obj, Mapping):
        for key in ("code", "error_code", "type", "error_type", "name"):
            val = _clean_str(error_obj.get(key))
            if val is not None:
                return val
    return None


def _is_chat_endpoint(endpoint: str) -> bool:
    if not endpoint:
        return False
    parsed = urlparse(endpoint)
    path = (parsed.path or endpoint).rstrip("/")
    return path == "/api/chat" or path.endswith("/api/chat")


def _safe_read_json_dict(base_dir: Path, request_id: str) -> dict[str, Any] | None:
    """Safely read `<base_dir>/<request_id>.json`, blocking path traversal and bad JSON."""
    if not request_id or "/" in request_id or "\\" in request_id or request_id in (".", ".."):
        return None
    if Path(request_id).name != request_id:
        return None
    candidate = base_dir / f"{request_id}.json"
    try:
        resolved_base = base_dir.resolve()
        resolved_candidate = candidate.resolve()
        if not resolved_candidate.is_relative_to(resolved_base):
            return None
        if not resolved_candidate.is_file():
            return None
        data = json.loads(resolved_candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _parse_recent_decision(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Parse one item from `/api/admin/evolution/overview` -> `recent_decisions`."""
    timings_raw = entry.get("timings")
    timings = timings_raw if isinstance(timings_raw, Mapping) else {}

    binding_ms = _seconds_to_ms(timings.get("binding_seconds"))
    retrieval_ms = _seconds_to_ms(timings.get("retrieval_seconds"))
    selection_ms = _seconds_to_ms(timings.get("selection_seconds"))
    rag_total_ms = _seconds_to_ms(timings.get("rag_total_seconds"))
    tool_ms = _seconds_to_ms(timings.get("tool_seconds"))
    server_turn_ms = _seconds_to_ms(timings.get("turn_seconds"))

    return {
        "binding_ms": binding_ms,
        "retrieval_ms": retrieval_ms,
        "selection_ms": selection_ms,
        "rag_total_ms": rag_total_ms,
        "tool_ms": tool_ms,
        "server_turn_ms": server_turn_ms,
        "answer_source": _clean_str(entry.get("answer_source")),
        "decision_scope": _clean_str(entry.get("decision_scope")),
        "server_error_code": _clean_str(entry.get("error_code")),
        "skip_reason": _clean_str(entry.get("skip_reason")),
    }


def _iter_rag_entries(rag_diagnostics: Any) -> list[tuple[str, Mapping[str, Any]]]:
    entries: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(rag_diagnostics, list):
        for item in rag_diagnostics:
            if isinstance(item, Mapping):
                stage = _clean_str(item.get("stage")) or ""
                entries.append((stage, item))
    elif isinstance(rag_diagnostics, Mapping):
        if "stage" in rag_diagnostics:
            stage = _clean_str(rag_diagnostics.get("stage")) or ""
            entries.append((stage, rag_diagnostics))
        else:
            for key, value in rag_diagnostics.items():
                if isinstance(value, Mapping):
                    stage = _clean_str(value.get("stage")) or str(key)
                    entries.append((stage, value))
    return entries


def _parse_agent_log(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Parse `<log_dir>/agent/{request_id}.json` into normalized millisecond fields."""
    timings_raw = payload.get("timings")
    timings = timings_raw if isinstance(timings_raw, Mapping) else {}

    binding_acc: list[float] = []
    retrieval_acc: list[float] = []
    selection_acc: list[float] = []
    selected_fallback_acc: list[float] = []
    rag_finished_acc: list[float] = []

    answer_source = _clean_str(payload.get("answer_source"))
    decision_scope = _clean_str(payload.get("decision_scope"))
    skip_reason = _clean_str(payload.get("skip_reason"))
    server_error_code = _clean_str(payload.get("error_code"))

    rag_meta_priority: dict[str, int] = {
        "rag_finished": 4,
        "selected": 3,
        "experience_linkage": 2,
    }
    meta_scores: dict[str, int] = {
        "answer_source": 1 if answer_source else 0,
        "decision_scope": 1 if decision_scope else 0,
        "skip_reason": 1 if skip_reason else 0,
        "server_error_code": 1 if server_error_code else 0,
    }

    for stage, item in _iter_rag_entries(payload.get("rag_diagnostics")):
        if stage == "binding_metrics":
            ms = _extract_duration_ms(
                item,
                second_keys=("binding_seconds", "seconds", "elapsed_seconds", "duration_seconds"),
            )
            if ms is not None:
                binding_acc.append(ms)
        elif stage == "retrieval_metrics":
            ms = _extract_duration_ms(
                item,
                second_keys=(
                    "retrieval_seconds",
                    "seconds",
                    "elapsed_seconds",
                    "duration_seconds",
                ),
            )
            if ms is not None:
                retrieval_acc.append(ms)
        elif stage == "selection_metrics":
            ms = _extract_duration_ms(
                item,
                second_keys=(
                    "selection_seconds",
                    "seconds",
                    "elapsed_seconds",
                    "duration_seconds",
                ),
            )
            if ms is not None:
                selection_acc.append(ms)
        elif stage == "rag_finished":
            ms = _extract_duration_ms(
                item,
                second_keys=(
                    "rag_total_seconds",
                    "total_seconds",
                    "seconds",
                    "elapsed_seconds",
                    "duration_seconds",
                ),
            )
            if ms is not None:
                rag_finished_acc.append(ms)
        elif stage == "selected":
            ms = _extract_duration_ms(
                item,
                second_keys=(
                    "selection_seconds",
                    "seconds",
                    "elapsed_seconds",
                    "duration_seconds",
                ),
            )
            if ms is not None:
                selected_fallback_acc.append(ms)

        prio = rag_meta_priority.get(stage, 1)
        cand_source = _clean_str(item.get("answer_source"))
        if cand_source and prio >= meta_scores["answer_source"]:
            answer_source = cand_source
            meta_scores["answer_source"] = prio

        cand_scope = _clean_str(item.get("decision_scope"))
        if cand_scope and prio >= meta_scores["decision_scope"]:
            decision_scope = cand_scope
            meta_scores["decision_scope"] = prio

        cand_skip = _clean_str(item.get("skip_reason"))
        if cand_skip and prio >= meta_scores["skip_reason"]:
            skip_reason = cand_skip
            meta_scores["skip_reason"] = prio

        cand_err = _clean_str(item.get("error_code")) or _extract_error_code(item.get("error"))
        if cand_err and prio >= meta_scores["server_error_code"]:
            server_error_code = cand_err
            meta_scores["server_error_code"] = prio

    # Tool execution diagnostics
    tool_acc: list[float] = []
    tool_diag = payload.get("tool_execution_diagnostics")
    tool_items: list[Mapping[str, Any]] = []
    if isinstance(tool_diag, list):
        tool_items = [x for x in tool_diag if isinstance(x, Mapping)]
    elif isinstance(tool_diag, Mapping):
        tool_items = [tool_diag]

    for item in tool_items:
        stage = _clean_str(item.get("stage"))
        if stage is not None and stage != "tool_execution":
            continue
        ms = _extract_duration_ms(
            item,
            second_keys=("tool_seconds", "seconds", "elapsed_seconds", "duration_seconds"),
        )
        if ms is not None:
            tool_acc.append(ms)
        if server_error_code is None:
            server_error_code = _clean_str(item.get("error_code")) or _extract_error_code(
                item.get("error")
            )

    # Steps fallback for tool timings & diagnostic labels
    steps = payload.get("steps")
    if isinstance(steps, list):
        step_tool_acc: list[float] = []
        for step in steps:
            if not isinstance(step, Mapping):
                continue
            if not tool_acc and (
                _clean_str(step.get("stage")) == "tool_execution"
                or _clean_str(step.get("tool")) is not None
            ):
                ms = _extract_duration_ms(
                    step,
                    second_keys=("tool_seconds", "seconds", "elapsed_seconds", "duration_seconds"),
                )
                if ms is not None:
                    step_tool_acc.append(ms)
            if answer_source is None:
                answer_source = _clean_str(step.get("answer_source"))
            if decision_scope is None:
                decision_scope = _clean_str(step.get("decision_scope"))
            if skip_reason is None:
                skip_reason = _clean_str(step.get("skip_reason"))
            if server_error_code is None:
                server_error_code = _clean_str(step.get("error_code"))
        if not tool_acc and step_tool_acc:
            tool_acc = step_tool_acc

    # State inspection (support_error_code / return_error_code + metadata fallback)
    state = payload.get("state")
    if isinstance(state, Mapping):
        if server_error_code is None:
            for key in ("support_error_code", "return_error_code", "error_code"):
                val = _clean_str(state.get(key))
                if val is not None:
                    server_error_code = val
                    break
        if answer_source is None:
            answer_source = _clean_str(state.get("answer_source"))
        if decision_scope is None:
            decision_scope = _clean_str(state.get("decision_scope"))
        if skip_reason is None:
            skip_reason = _clean_str(state.get("skip_reason"))

    # Top-level error fallback
    if server_error_code is None:
        server_error_code = _extract_error_code(payload.get("error"))

    binding_ms = (
        _round_ms(sum(binding_acc))
        if binding_acc
        else _seconds_to_ms(timings.get("binding_seconds"))
    )
    retrieval_ms = (
        _round_ms(sum(retrieval_acc))
        if retrieval_acc
        else _seconds_to_ms(timings.get("retrieval_seconds"))
    )
    selection_ms = (
        _round_ms(sum(selection_acc))
        if selection_acc
        else (
            _round_ms(sum(selected_fallback_acc))
            if selected_fallback_acc
            else _seconds_to_ms(timings.get("selection_seconds"))
        )
    )
    rag_total_ms = (
        _round_ms(sum(rag_finished_acc))
        if rag_finished_acc
        else _seconds_to_ms(timings.get("rag_total_seconds"))
    )
    tool_ms = (
        _round_ms(sum(tool_acc)) if tool_acc else _seconds_to_ms(timings.get("tool_seconds"))
    )
    server_turn_ms = _seconds_to_ms(timings.get("turn_seconds"))
    if server_turn_ms is None:
        server_turn_ms = _extract_duration_ms(
            payload,
            second_keys=("turn_seconds", "seconds", "elapsed_seconds", "duration_seconds"),
        )

    return {
        "binding_ms": binding_ms,
        "retrieval_ms": retrieval_ms,
        "selection_ms": selection_ms,
        "rag_total_ms": rag_total_ms,
        "tool_ms": tool_ms,
        "server_turn_ms": server_turn_ms,
        "answer_source": answer_source,
        "decision_scope": decision_scope,
        "server_error_code": server_error_code,
        "skip_reason": skip_reason,
    }


def _parse_request_log(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Parse `<log_dir>/requests/{request_id}.json`."""
    server_turn_ms = _extract_duration_ms(
        payload,
        second_keys=("seconds", "turn_seconds", "elapsed_seconds", "duration_seconds"),
    )
    error_code = _clean_str(payload.get("error_type")) or _extract_error_code(payload.get("error"))
    return {
        "binding_ms": None,
        "retrieval_ms": None,
        "selection_ms": None,
        "rag_total_ms": None,
        "tool_ms": None,
        "server_turn_ms": server_turn_ms,
        "answer_source": None,
        "decision_scope": None,
        "server_error_code": error_code,
        "skip_reason": None,
    }


def _merge_stage_data(*sources: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge stage fields by priority order (first non-None value wins per field)."""
    fields = (
        "binding_ms",
        "retrieval_ms",
        "selection_ms",
        "rag_total_ms",
        "tool_ms",
        "server_turn_ms",
        "answer_source",
        "decision_scope",
        "server_error_code",
        "skip_reason",
    )
    merged: dict[str, Any] = {field: None for field in fields}
    for src in sources:
        if not src:
            continue
        for field in fields:
            if merged[field] is None and src.get(field) is not None:
                merged[field] = src[field]

    # Derive rag_total_ms from sub-stages if rag_finished / rag_total_seconds was omitted
    if merged["rag_total_ms"] is None:
        parts = [
            merged[k]
            for k in ("binding_ms", "retrieval_ms", "selection_ms")
            if merged[k] is not None
        ]
        if parts:
            merged["rag_total_ms"] = _round_ms(sum(parts))

    return merged


def _sorted_counts(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])))


def determine_primary_bottleneck(
    matched_requests: int,
    *,
    binding_ms: LatencyStats,
    retrieval_ms: LatencyStats,
    selection_ms: LatencyStats,
    tool_ms: LatencyStats,
    client_overhead_ms: LatencyStats,
) -> str:
    """Identify the dominant bottleneck stage using coverage-weighted mean & P95 shares."""
    if matched_requests <= 0:
        return "insufficient_data"

    stage_stats: dict[str, LatencyStats] = {
        "selection_ms": selection_ms,
        "retrieval_ms": retrieval_ms,
        "binding_ms": binding_ms,
        "tool_ms": tool_ms,
        "client_overhead_ms": client_overhead_ms,
    }

    mean_weights: dict[str, float] = {}
    p95_weights: dict[str, float] = {}
    for field_name, label in _BOTTLENECK_STAGES:
        stats = stage_stats[field_name]
        if stats.count <= 0:
            mean_weights[label] = 0.0
            p95_weights[label] = 0.0
            continue
        coverage = min(1.0, stats.count / matched_requests)
        mean_weights[label] = max(0.0, stats.mean_ms) * coverage
        p95_weights[label] = max(0.0, stats.p95_ms) * coverage

    total_mean = sum(mean_weights.values())
    total_p95 = sum(p95_weights.values())
    if total_mean <= 0.0 and total_p95 <= 0.0:
        return "insufficient_data"

    best_label = "insufficient_data"
    best_share = -1.0
    for _, label in _BOTTLENECK_STAGES:
        mean_share = (mean_weights[label] / total_mean) if total_mean > 0.0 else 0.0
        p95_share = (p95_weights[label] / total_p95) if total_p95 > 0.0 else 0.0
        combined_share = 0.6 * mean_share + 0.4 * p95_share
        if combined_share > best_share:
            best_share = combined_share
            best_label = label

    return best_label if best_share > 0.0 else "insufficient_data"


def correlate_orderagent_logs(
    records: list[RequestRecord],
    *,
    log_dir: str | Path | None = None,
    recent_decisions: list[dict[str, Any]] | None = None,
) -> CorrelatedBreakdown:
    """Correlate client RequestRecords with OrderAgent server-side stage timings and diagnostics.

    Sources are merged in priority order for each record targeting `/api/chat` or carrying a
    `request_id`:
      1. `recent_decisions` snapshot from `/api/admin/evolution/overview`
      2. `<log_dir>/agent/{request_id}.json`
      3. `<log_dir>/requests/{request_id}.json`

    Mutates matched `RequestRecord` objects in place by attaching `record.stage_timings`, and
    returns an aggregated `CorrelatedBreakdown`.
    """
    decisions_by_id: dict[str, dict[str, Any]] = {}
    if recent_decisions:
        for entry in recent_decisions:
            if not isinstance(entry, Mapping):
                continue
            req_id = _clean_str(entry.get("request_id"))
            if req_id is None:
                continue
            parsed = _parse_recent_decision(entry)
            if req_id in decisions_by_id:
                decisions_by_id[req_id] = _merge_stage_data(parsed, decisions_by_id[req_id])
            else:
                decisions_by_id[req_id] = parsed

    base_log_path = Path(log_dir) if log_dir is not None else None
    agent_dir = (base_log_path / "agent") if base_log_path is not None else None
    requests_dir = (base_log_path / "requests") if base_log_path is not None else None

    binding_samples: list[float] = []
    retrieval_samples: list[float] = []
    selection_samples: list[float] = []
    rag_total_samples: list[float] = []
    tool_samples: list[float] = []
    server_turn_samples: list[float] = []
    client_overhead_samples: list[float] = []

    answer_sources: Counter[str] = Counter()
    decision_scopes: Counter[str] = Counter()
    server_error_codes: Counter[str] = Counter()
    skip_reasons: Counter[str] = Counter()

    total_chat_requests = 0
    eligible_non_chat_with_id = 0
    matched_requests = 0
    matched_non_chat = 0

    for record in records:
        is_chat = _is_chat_endpoint(record.endpoint)
        if is_chat:
            total_chat_requests += 1

        req_id = _clean_str(record.request_id)
        if not is_chat and req_id is None:
            continue
        if not is_chat and req_id is not None:
            eligible_non_chat_with_id += 1
        if req_id is None:
            continue

        decision_data = decisions_by_id.get(req_id)
        agent_payload = (
            _safe_read_json_dict(agent_dir, req_id) if agent_dir is not None else None
        )
        request_payload = (
            _safe_read_json_dict(requests_dir, req_id) if requests_dir is not None else None
        )

        agent_data = _parse_agent_log(agent_payload) if agent_payload is not None else None
        request_data = _parse_request_log(request_payload) if request_payload is not None else None

        if decision_data is None and agent_data is None and request_data is None:
            continue

        merged = _merge_stage_data(decision_data, agent_data, request_data)
        if all(value is None for value in merged.values()):
            continue

        server_turn_ms = merged["server_turn_ms"]
        client_overhead_ms: float | None = None
        if server_turn_ms is not None:
            client_overhead_ms = _round_ms(max(0.0, float(record.latency_ms) - server_turn_ms))

        timings = StageTimings(
            binding_ms=merged["binding_ms"],
            retrieval_ms=merged["retrieval_ms"],
            selection_ms=merged["selection_ms"],
            rag_total_ms=merged["rag_total_ms"],
            tool_ms=merged["tool_ms"],
            server_turn_ms=server_turn_ms,
            client_overhead_ms=client_overhead_ms,
            answer_source=merged["answer_source"],
            decision_scope=merged["decision_scope"],
            server_error_code=merged["server_error_code"],
            skip_reason=merged["skip_reason"],
        )
        record.stage_timings = timings
        matched_requests += 1
        if not is_chat:
            matched_non_chat += 1

        if timings.binding_ms is not None:
            binding_samples.append(timings.binding_ms)
        if timings.retrieval_ms is not None:
            retrieval_samples.append(timings.retrieval_ms)
        if timings.selection_ms is not None:
            selection_samples.append(timings.selection_ms)
        if timings.rag_total_ms is not None:
            rag_total_samples.append(timings.rag_total_ms)
        if timings.tool_ms is not None:
            tool_samples.append(timings.tool_ms)
        if timings.server_turn_ms is not None:
            server_turn_samples.append(timings.server_turn_ms)
        if timings.client_overhead_ms is not None:
            client_overhead_samples.append(timings.client_overhead_ms)

        if timings.answer_source is not None:
            answer_sources[timings.answer_source] += 1
        if timings.decision_scope is not None:
            decision_scopes[timings.decision_scope] += 1
        if timings.server_error_code is not None:
            server_error_codes[timings.server_error_code] += 1
        if timings.skip_reason is not None:
            skip_reasons[timings.skip_reason] += 1

    if total_chat_requests > 0:
        denominator = total_chat_requests + matched_non_chat
        match_rate = round(min(1.0, matched_requests / denominator), 6)
    elif eligible_non_chat_with_id > 0:
        match_rate = round(min(1.0, matched_requests / eligible_non_chat_with_id), 6)
    else:
        match_rate = 0.0

    binding_stats = compute_latency_stats(binding_samples)
    retrieval_stats = compute_latency_stats(retrieval_samples)
    selection_stats = compute_latency_stats(selection_samples)
    rag_total_stats = compute_latency_stats(rag_total_samples)
    tool_stats = compute_latency_stats(tool_samples)
    server_turn_stats = compute_latency_stats(server_turn_samples)
    client_overhead_stats = compute_latency_stats(client_overhead_samples)

    primary_bottleneck = determine_primary_bottleneck(
        matched_requests,
        binding_ms=binding_stats,
        retrieval_ms=retrieval_stats,
        selection_ms=selection_stats,
        tool_ms=tool_stats,
        client_overhead_ms=client_overhead_stats,
    )

    return CorrelatedBreakdown(
        matched_requests=matched_requests,
        total_chat_requests=total_chat_requests,
        match_rate=match_rate,
        binding_ms=binding_stats,
        retrieval_ms=retrieval_stats,
        selection_ms=selection_stats,
        rag_total_ms=rag_total_stats,
        tool_ms=tool_stats,
        server_turn_ms=server_turn_stats,
        client_overhead_ms=client_overhead_stats,
        answer_sources=_sorted_counts(answer_sources),
        decision_scopes=_sorted_counts(decision_scopes),
        server_error_codes=_sorted_counts(server_error_codes),
        skip_reasons=_sorted_counts(skip_reasons),
        primary_bottleneck=primary_bottleneck,
    )
