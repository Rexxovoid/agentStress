"""Client-side self-observability monitor for asyncio event-loop lag and RSS memory.

Uses only Python stdlib OS primitives (no ``psutil`` dependency) so benchmark runs
can prove the load generator itself was not event-loop starved or memory-saturated.
"""

from __future__ import annotations

import asyncio
import math
import sys
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from types import TracebackType

from pydantic import BaseModel, ConfigDict

P95_SATURATION_THRESHOLD_MS = 50.0
MAX_SATURATION_THRESHOLD_MS = 200.0
_BYTES_PER_MIB = 1024.0 * 1024.0


class LoopMonitorSnapshot(BaseModel):
    """Aggregated client event-loop lag and process RSS summary."""

    model_config = ConfigDict(extra="ignore")

    samples: int = 0
    mean_lag_ms: float = 0.0
    p95_lag_ms: float = 0.0
    max_lag_ms: float = 0.0
    rss_mb_peak: float | None = None
    rss_mb_latest: float | None = None
    generator_saturated: bool = False


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile over a pre-sorted sequence."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    weight = rank - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * weight


@lru_cache(maxsize=1)
def _load_windows_rss_reader() -> Callable[[], int | None]:
    """Bind Win32 GetProcessMemoryInfo once for low-overhead RSS polling."""
    import ctypes
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p

    try:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_mem_info = psapi.GetProcessMemoryInfo
    except OSError:
        get_mem_info = kernel32.K32GetProcessMemoryInfo

    get_mem_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    ]
    get_mem_info.restype = wintypes.BOOL

    handle = kernel32.GetCurrentProcess()
    struct_size = ctypes.sizeof(_ProcessMemoryCounters)

    def _read_bytes() -> int | None:
        counters = _ProcessMemoryCounters()
        counters.cb = struct_size
        if not get_mem_info(handle, ctypes.byref(counters), struct_size):
            return None
        return int(counters.WorkingSetSize)

    return _read_bytes


def _read_windows_rss_mb() -> float | None:
    """Read current WorkingSetSize in MiB on Windows via ctypes."""
    try:
        rss_bytes = _load_windows_rss_reader()()
        if rss_bytes is None or rss_bytes <= 0:
            return None
        return round(rss_bytes / _BYTES_PER_MIB, 3)
    except Exception:
        return None


def _read_proc_status_rss_mb(path: Path = Path("/proc/self/status")) -> float | None:
    """Parse current VmRSS from Linux procfs ``/proc/self/status``."""
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    for line in content.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) < 2:
                return None
            try:
                value = float(parts[1])
            except ValueError:
                return None
            if value <= 0:
                return None
            unit = parts[2].lower() if len(parts) >= 3 else "kb"
            if unit == "kb":
                return round(value / 1024.0, 3)
            if unit == "mb":
                return round(value, 3)
            if unit == "gb":
                return round(value * 1024.0, 3)
            if unit == "b":
                return round(value / _BYTES_PER_MIB, 3)
            return round(value / 1024.0, 3)
    return None


def _read_rusage_rss_mb() -> float | None:
    """Read peak RSS in MiB via POSIX ``resource.getrusage``."""
    try:
        import resource

        ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if ru_maxrss <= 0:
            return None
        # macOS reports ru_maxrss in bytes; Linux and other POSIX report KiB.
        if sys.platform == "darwin":
            return round(ru_maxrss / _BYTES_PER_MIB, 3)
        return round(ru_maxrss / 1024.0, 3)
    except Exception:
        return None


def get_process_rss_mb() -> float | None:
    """Return current process RSS memory in MiB, or ``None`` if unavailable.

    Uses Win32 ``GetProcessMemoryInfo`` via ``ctypes`` on Windows, and prefers
    live ``VmRSS`` from ``/proc/self/status`` with ``resource.getrusage`` fallback
    on POSIX platforms. Never raises on unsupported environments.
    """
    if sys.platform == "win32":
        return _read_windows_rss_mb()

    rss_mb = _read_proc_status_rss_mb()
    if rss_mb is not None:
        return rss_mb
    return _read_rusage_rss_mb()


class EventLoopMonitor:
    """Background asyncio task that samples event-loop scheduling lag and RSS memory."""

    def __init__(
        self,
        interval_seconds: float = 0.05,
        *,
        p95_threshold_ms: float = P95_SATURATION_THRESHOLD_MS,
        max_threshold_ms: float = MAX_SATURATION_THRESHOLD_MS,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be > 0")
        if p95_threshold_ms <= 0 or max_threshold_ms <= 0:
            raise ValueError("saturation thresholds must be > 0")

        self.interval_seconds = interval_seconds
        self.p95_threshold_ms = p95_threshold_ms
        self.max_threshold_ms = max_threshold_ms

        self._lags_ms: list[float] = []
        self._rss_peak_mb: float | None = None
        self._rss_latest_mb: float | None = None
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._last_snapshot: LoopMonitorSnapshot | None = None

    @property
    def is_running(self) -> bool:
        """Whether the background monitoring task is currently active."""
        return self._running and self._task is not None and not self._task.done()

    @property
    def last_snapshot(self) -> LoopMonitorSnapshot | None:
        """Snapshot produced by the most recent ``stop()`` call, if any."""
        return self._last_snapshot

    async def __aenter__(self) -> EventLoopMonitor:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.stop()

    async def start(self) -> None:
        """Start sampling event-loop lag and process RSS in a background task."""
        if self.is_running:
            return

        self._lags_ms.clear()
        self._rss_peak_mb = None
        self._rss_latest_mb = None
        self._last_snapshot = None
        self._running = True

        self._record_rss()
        self._task = asyncio.create_task(
            self._run(),
            name="agentstress-event-loop-monitor",
        )
        # Yield once so the monitor arms its first timer before start() returns.
        await asyncio.sleep(0)

    async def stop(self) -> LoopMonitorSnapshot:
        """Stop the background monitor task and return the final snapshot."""
        task = self._task
        self._running = False

        if task is None and self._last_snapshot is not None:
            return self._last_snapshot

        if task is not None:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            self._task = None

        self._record_rss()
        self._last_snapshot = self._build_snapshot()
        return self._last_snapshot

    def snapshot(self) -> LoopMonitorSnapshot:
        """Return the current live snapshot, or the final snapshot once stopped."""
        if not self.is_running and self._last_snapshot is not None:
            return self._last_snapshot
        return self._build_snapshot()

    def _record_rss(self) -> None:
        rss_mb = get_process_rss_mb()
        if rss_mb is None:
            return
        self._rss_latest_mb = rss_mb
        if self._rss_peak_mb is None or rss_mb > self._rss_peak_mb:
            self._rss_peak_mb = rss_mb

    def _record_lag(self, actual_dt: float) -> None:
        lag_ms = max(0.0, (actual_dt - self.interval_seconds) * 1000.0)
        self._lags_ms.append(lag_ms)
        self._record_rss()

    async def _run(self) -> None:
        interval = self.interval_seconds
        while self._running:
            started = time.perf_counter()
            try:
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                actual_dt = time.perf_counter() - started
                if actual_dt > interval:
                    self._record_lag(actual_dt)
                break
            actual_dt = time.perf_counter() - started
            self._record_lag(actual_dt)

    def _build_snapshot(self) -> LoopMonitorSnapshot:
        count = len(self._lags_ms)
        if count == 0:
            mean_lag = 0.0
            p95_lag = 0.0
            max_lag = 0.0
        else:
            sorted_lags = sorted(self._lags_ms)
            mean_lag = round(sum(sorted_lags) / count, 3)
            p95_lag = round(_percentile(sorted_lags, 95.0), 3)
            max_lag = round(sorted_lags[-1], 3)

        saturated = (
            p95_lag > self.p95_threshold_ms or max_lag > self.max_threshold_ms
        )
        return LoopMonitorSnapshot(
            samples=count,
            mean_lag_ms=mean_lag,
            p95_lag_ms=p95_lag,
            max_lag_ms=max_lag,
            rss_mb_peak=self._rss_peak_mb,
            rss_mb_latest=self._rss_latest_mb,
            generator_saturated=saturated,
        )
