"""Small-process guard for computationally heavy V6 research routes."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import gc
from datetime import datetime, timezone
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Any, Iterator
from urllib.parse import parse_qs
import os
import json
import logging

from starlette.responses import JSONResponse

logger = logging.getLogger("eurusd_v6.runtime")
PROCESS_STARTED_AT = datetime.now(timezone.utc)
MEMORY_SAFETY_MARGIN_MB = 64.0
MAX_SINGLE_RESERVATION_FRACTION = 0.5
DEFAULT_CURRENCY_REFRESH_MEMORY_ESTIMATE_MB = 200.0


def rss_mb() -> float | None:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    try:
        import psutil  # optional; the V6 runtime does not require it
        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def release_process_memory() -> dict[str, Any]:
    """Collect completed-job objects and return free glibc heap pages to the OS."""
    collected = gc.collect()
    trimmed = False
    try:
        libc = ctypes.CDLL("libc.so.6")
        malloc_trim = libc.malloc_trim
        malloc_trim.argtypes = [ctypes.c_size_t]
        malloc_trim.restype = ctypes.c_int
        trimmed = bool(malloc_trim(0))
    except (OSError, AttributeError):
        trimmed = False
    return {
        "gc_collected": int(collected),
        "malloc_trimmed": trimmed,
        "rss_mb_after": rss_mb(),
    }


def memory_limit() -> tuple[float, str]:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path, "r", encoding="utf-8").read().strip()
            if raw != "max":
                value = int(raw)
                if 64 * 1024 * 1024 < value < 1 << 60:
                    return value / (1024.0 * 1024.0), path
        except (OSError, ValueError):
            continue
    return 512.0, "conservative_default"


def uptime_seconds() -> float:
    return max(0.0, (datetime.now(timezone.utc) - PROCESS_STARTED_AT).total_seconds())


def boot_log_line() -> str:
    return (
        f"v6_process_started_at={PROCESS_STARTED_AT.isoformat()} "
        f"rss_mb={rss_mb()} memory_limit_mb={memory_limit()[0]:.1f}"
    )


def estimate_forecast_path_mb(simulations: int, horizon_bars: int) -> float:
    # The V6 stress harness measured approximately 41-421 MB additional RSS
    # across the documented request-size range. This linear envelope is anchored
    # to those measurements instead of the earlier 13x + 32 MB overestimate.
    # Forecast simulation dimensions and sample counts are never reduced.
    matrix_mb = max(0, int(simulations)) * max(0, int(horizon_bars)) * 8 / (1024.0 * 1024.0)
    return 10.0 + 11.25 * matrix_mb


class HeavyGateRejected(RuntimeError):
    def __init__(self, reason: str, *, status: str = "busy", retry_after: int = 30):
        self.status_code = 503
        self.retry_after = max(1, int(retry_after))
        self.payload = {
            "status": status,
            "reason": reason,
            "retry_after_seconds": self.retry_after,
            "trading_enabled": False,
        }
        super().__init__(reason)


class HeavyWorkGate:
    """Single-slot research gate with low-overhead, observe-only resource telemetry."""

    def __init__(self) -> None:
        self._semaphore = BoundedSemaphore(1)
        self._lock = Lock()
        self._active: dict[str, Any] | None = None
        self._recent: list[dict[str, Any]] = []
        self._rejections: dict[str, int] = {}

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **(self._active or {
                    "status": "idle", "name": None, "started_at": None,
                    "estimated_memory_mb": None,
                }),
                "recent_runs": [dict(item) for item in self._recent[-20:]],
                "rejection_counts": dict(self._rejections),
                "telemetry_sample_interval_seconds": 2,
            }

    @contextmanager
    def _measure(self, name: str, estimated_memory_mb: float | None,
                 memory_limit_mb: float, admission_wait_seconds: float):
        from threading import Event, Thread

        rss_start = rss_mb()
        peak = {"rss_mb": rss_start}
        stop = Event()

        def sample():
            while not stop.wait(2.0):
                current = rss_mb()
                if current is not None and (peak["rss_mb"] is None or current > peak["rss_mb"]):
                    peak["rss_mb"] = current
                    with self._lock:
                        if self._active is not None and self._active.get("name") == name:
                            self._active["peak_rss_mb"] = round(current, 1)

        sampler = Thread(target=sample, name="v6-memory-observer", daemon=True)
        started = monotonic()
        with self._lock:
            self._active = {
                "status": "running", "name": name,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "estimated_memory_mb": None if estimated_memory_mb is None else round(estimated_memory_mb, 1),
                "rss_at_start_mb": None if rss_start is None else round(rss_start, 1),
                "peak_rss_mb": None if rss_start is None else round(rss_start, 1),
                "memory_limit_mb": round(memory_limit_mb, 1),
                "admission_wait_seconds": round(admission_wait_seconds, 4),
            }
        sampler.start()
        error_type = None
        try:
            yield
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            stop.set()
            sampler.join(timeout=0.1)
            rss_end = rss_mb()
            if rss_end is not None and (peak["rss_mb"] is None or rss_end > peak["rss_mb"]):
                peak["rss_mb"] = rss_end
            duration = max(0.0, monotonic() - started)
            record = {
                "name": name,
                "estimated_memory_mb": None if estimated_memory_mb is None else round(estimated_memory_mb, 1),
                "rss_start_mb": None if rss_start is None else round(rss_start, 1),
                "rss_end_mb": None if rss_end is None else round(rss_end, 1),
                "rss_delta_mb": None if rss_start is None or rss_end is None else round(rss_end-rss_start, 1),
                "peak_rss_mb": None if peak["rss_mb"] is None else round(peak["rss_mb"], 1),
                "memory_limit_mb": round(memory_limit_mb, 1),
                "admission_wait_seconds": round(admission_wait_seconds, 4),
                "duration_seconds": round(duration, 3),
                "error_type": error_type,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            with self._lock:
                self._recent.append(record)
                self._recent = self._recent[-100:]
                self._active = None
            logger.info("v6_resource_run %s", json.dumps(record, sort_keys=True))

    @contextmanager
    def reserve(self, name: str, estimated_memory_mb: float = 0.0) -> Iterator[None]:
        requested_at = monotonic()
        if not self._semaphore.acquire(blocking=False):
            active = self.snapshot()
            reason = f"heavy_slot_occupied:{active.get('name') or 'another_job'}"
            with self._lock:
                self._rejections[reason] = self._rejections.get(reason, 0) + 1
            raise HeavyGateRejected(reason)
        try:
            limit = memory_limit()[0]
            estimate = max(0.0, float(estimated_memory_mb))
            rejection_reason = None
            with self._lock:
                rss = rss_mb()
                if rss is not None:
                    available_budget = max(
                        0.0,
                        min(
                            limit * MAX_SINGLE_RESERVATION_FRACTION,
                            limit - MEMORY_SAFETY_MARGIN_MB - rss,
                        ),
                    )
                    if estimate > available_budget:
                        rejection_reason = (
                            f"memory_reservation_exceeds_available_budget:"
                            f"rss={rss:.1f}MB estimate={estimate:.1f}MB "
                            f"available_budget={available_budget:.1f}MB "
                            f"safety_margin={MEMORY_SAFETY_MARGIN_MB:.1f}MB "
                            f"limit={limit:.1f}MB"
                        )
                        self._rejections["memory_pressure"] = (
                            self._rejections.get("memory_pressure", 0) + 1
                        )
            if rejection_reason is not None:
                raise HeavyGateRejected(
                    rejection_reason, status="memory_pressure", retry_after=60
                )
            with self._measure(name, estimate, limit, monotonic()-requested_at):
                yield
        finally:
            self._semaphore.release()

    @contextmanager
    def slot(self, name: str, wait_seconds: float = 0.0) -> Iterator[None]:
        requested_at = monotonic()
        acquired = self._semaphore.acquire(timeout=max(0.0, float(wait_seconds)))
        if not acquired:
            reason = f"heavy_slot_wait_timeout:{name}"
            with self._lock:
                self._rejections[reason] = self._rejections.get(reason, 0) + 1
            raise HeavyGateRejected(reason)
        try:
            with self._measure(name, None, memory_limit()[0], monotonic()-requested_at):
                yield
        finally:
            self._semaphore.release()


HEAVY = HeavyWorkGate()


class HeavyRouteGateMiddleware:
    """Serialize known heavy research routes and reject requests that exceed live memory."""

    _HANDLED_IN_ROUTE = {"/v6/forecast-path", "/v6/research/msm-rolling-backtest"}

    def __init__(self, app):
        self.app = app

    @staticmethod
    def _number(query: dict, name: str, default: int) -> int:
        try:
            return int(query.get(name, [str(default)])[0])
        except (TypeError, ValueError, IndexError):
            return default

    @classmethod
    def _reservation(cls, path: str, query: dict) -> tuple[str, float] | None:
        if path in cls._HANDLED_IN_ROUTE:
            return None
        if path == "/v6/walk-forward-model-validation":
            origins = cls._number(query, "max_origins", 100)
            training = cls._number(query, "minimum_training_candles", 300)
            return "walk-forward-model-validation", 40.0 + 0.15 * origins + 0.005 * training
        if path == "/v6/walk-forward-tar-validation":
            simulations = cls._number(query, "simulation_count", 20000)
            bootstrap = cls._number(query, "bootstrap_replicates", 2000)
            origins = cls._number(query, "max_origins", 20)
            # Conservative request-size estimate; high sample counts are rejected
            # with 503 when the live process cannot reserve them, never truncated.
            return "walk-forward-tar-validation", 45.0 + 0.001 * simulations + 0.002 * bootstrap + 0.15 * origins
        if path == "/v6/walk-forward-path-backtest":
            simulations = cls._number(query, "simulations", 500)
            horizon = cls._number(query, "horizon_bars", 24)
            origins = cls._number(query, "max_origins", 20)
            return "walk-forward-path-backtest", estimate_forecast_path_mb(simulations, horizon) + 0.25 * origins
        if path == "/v6/adaptive-accuracy":
            origins = cls._number(query, "max_origins", 80)
            training = cls._number(query, "minimum_training_candles", 400)
            return "adaptive-accuracy-validation", 48.0 + 0.25 * origins + 0.004 * training
        if path == "/v6/research/arima-rolling-backtest":
            origins = cls._number(query, "origins", 3)
            horizon = cls._number(query, "horizon_bars", 72)
            return "arima-rolling-backtest", 64.0 + 12.0 * origins + 0.25 * horizon
        if path == "/v6/outcome-probabilities":
            simulations = cls._number(query, "simulations", 20000)
            horizon = cls._number(query, "horizon_bars", 24)
            return "outcome-probabilities", estimate_forecast_path_mb(simulations, horizon)
        if path == "/v6/outcome-validation":
            simulations = cls._number(query, "simulations", 3000)
            origins = cls._number(query, "max_origins", 100)
            horizon = cls._number(query, "horizon_bars", 24)
            return "outcome-validation", 40.0 + 0.002 * simulations + 0.35 * origins + 0.02 * horizon
        # Authenticated mutation endpoints enforce their own secret and lease
        # checks before doing work. Do not let admission control mask a 401/409.
        return None

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()
        if method not in {"GET", "POST"}:
            await self.app(scope, receive, send)
            return
        query_string = scope.get("query_string", b"")
        query = parse_qs(query_string.decode("utf-8", errors="ignore")) if query_string else {}
        reservation = self._reservation(path, query)
        if reservation is None:
            await self.app(scope, receive, send)
            return
        name, estimate_mb = reservation
        try:
            with HEAVY.reserve(name, estimate_mb):
                await self.app(scope, receive, send)
        except HeavyGateRejected as rejection:
            response = JSONResponse(
                status_code=rejection.status_code,
                content={"detail": rejection.payload},
                headers={"Retry-After": str(rejection.retry_after)},
            )
            await response(scope, receive, send)

