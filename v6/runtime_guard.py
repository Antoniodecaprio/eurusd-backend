"""Small-process guard for computationally heavy V6 research routes."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Any, Iterator
import os

PROCESS_STARTED_AT = datetime.now(timezone.utc)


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
    # Claude's supplied harness measured 41-421 MB additional RSS across the
    # documented request sizes. That is roughly 11.5-12.2 matrix-equivalents.
    # Use 13x plus 32 MB workspace and refuse rather than silently shrink a job.
    matrix_mb = max(0, int(simulations)) * max(0, int(horizon_bars)) * 8 / (1024.0 * 1024.0)
    return 32.0 + 13.0 * matrix_mb


class HeavyGateRejected(RuntimeError):
    def __init__(self, reason: str, *, status: str = "busy_or_memory_pressure", retry_after: int = 30):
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
    def __init__(self) -> None:
        self._semaphore = BoundedSemaphore(1)
        self._lock = Lock()
        self._active: dict[str, Any] | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._active or {
                "status": "idle", "name": None, "started_at": None,
                "estimated_memory_mb": None,
            })

    @contextmanager
    def reserve(self, name: str, estimated_memory_mb: float = 0.0) -> Iterator[None]:
        if not self._semaphore.acquire(blocking=False):
            active = self.snapshot()
            raise HeavyGateRejected(
                f"heavy_slot_occupied:{active.get('name') or 'another_job'}"
            )
        try:
            rss = rss_mb()
            limit = memory_limit()[0]
            estimate = max(0.0, float(estimated_memory_mb))
            # Keep an explicit margin for interpreter/native-library allocations.
            if rss is not None and rss + estimate + 48.0 > limit:
                raise HeavyGateRejected(
                    f"memory_reservation_exceeds_limit:rss={rss:.1f}MB "
                    f"estimate={estimate:.1f}MB limit={limit:.1f}MB",
                    status="memory_pressure",
                    retry_after=60,
                )
            with self._lock:
                self._active = {
                    "status": "running", "name": name,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "estimated_memory_mb": round(estimate, 1),
                    "rss_at_start_mb": None if rss is None else round(rss, 1),
                    "memory_limit_mb": round(limit, 1),
                }
            yield
        finally:
            with self._lock:
                self._active = None
            self._semaphore.release()

    @contextmanager
    def slot(self, name: str, wait_seconds: float = 0.0) -> Iterator[None]:
        acquired = self._semaphore.acquire(timeout=max(0.0, float(wait_seconds)))
        if not acquired:
            raise HeavyGateRejected(f"heavy_slot_wait_timeout:{name}")
        try:
            with self._lock:
                self._active = {
                    "status": "running", "name": name,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                    "estimated_memory_mb": None,
                    "rss_at_start_mb": None if rss_mb() is None else round(rss_mb(), 1),
                    "memory_limit_mb": round(memory_limit()[0], 1),
                }
            yield
        finally:
            with self._lock:
                self._active = None
            self._semaphore.release()


HEAVY = HeavyWorkGate()


class HeavyRouteGateMiddleware:
    """Optional ASGI middleware hook; route-level reservations remain authoritative."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        await self.app(scope, receive, send)
