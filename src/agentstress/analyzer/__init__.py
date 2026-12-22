"""Deep performance diagnostics engine and Perfetto/Chrome Trace exporter."""

from __future__ import annotations

from agentstress.analyzer.diagnostics import (
    CapacityEstimate,
    DiagnosticFinding,
    DiagnosticInsights,
    analyze_run,
)
from agentstress.analyzer.trace_export import export_perfetto_trace

__all__ = [
    "CapacityEstimate",
    "DiagnosticFinding",
    "DiagnosticInsights",
    "analyze_run",
    "export_perfetto_trace",
]
