"""Bounded in-process research queue with deduplication and stale-while-revalidate results."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import heapq
from threading import RLock
from time import monotonic
from typing import Any, Callable

from .runtime_guard import HEAVY, HeavyGateRejected

# A single worker preserves the existing CPU/memory execution profile. Only a
# small number of distinct requests may wait behind it; duplicate keys coalesce.
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v6-research")
_LOCK = RLock()
MAX_QUEUED_RESEARCH_JOBS = 4
MAX_RESEARCH_QUEUE_WAIT_SECONDS = 300
DEFAULT_RESEARCH_MEMORY_ESTIMATE_MB = 96.0


class ResearchJobRegistry:
    def __init__(
        self,
        *,
        max_queued: int = MAX_QUEUED_RESEARCH_JOBS,
        max_queue_wait_seconds: float = MAX_RESEARCH_QUEUE_WAIT_SECONDS,
        executor: Any = None,
        gate: Any = None,
    ):
        self._jobs: dict[tuple, dict[str, Any]] = {}
        self._max_queued = max(0, int(max_queued))
        self._max_queue_wait_seconds = max(1.0, float(max_queue_wait_seconds))
        self._executor = executor or _EXECUTOR
        self._gate = gate or HEAVY
        self._queue: list[tuple[int, int, tuple]] = []
        self._sequence = 0
        self._running_key: tuple | None = None

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def _queued_count(self) -> int:
        return sum(1 for job in self._jobs.values() if job.get("state") == "queued")

    def _expire_queued_locked(self) -> None:
        now = monotonic()
        for job in self._jobs.values():
            queued_at = job.get("queued_monotonic")
            if (
                job.get("state") == "queued"
                and queued_at is not None
                and now - queued_at >= self._max_queue_wait_seconds
            ):
                reason = "research_queue_wait_timeout"
                payload = {
                    "status": "busy",
                    "reason": reason,
                    "retry_after_seconds": 30,
                    "trading_enabled": False,
                }
                job.update({
                    "state": "failed",
                    "error": {
                        "type": "HeavyGateRejected",
                        "message": reason,
                        "is_value_error": False,
                        "payload": payload,
                        "retry_after_seconds": 30,
                    },
                    "completed_monotonic": now,
                    "duration_seconds": None,
                    "failure_reported": False,
                })

    def _dispatch_locked(self) -> None:
        self._expire_queued_locked()
        if self._running_key is not None:
            return
        while self._queue:
            _priority, _sequence, key = heapq.heappop(self._queue)
            job = self._jobs.get(key)
            if not job or job.get("state") != "queued":
                continue
            self._running_key = key
            job["state"] = "running"
            job["started_at"] = self._now()
            job["started_monotonic"] = monotonic()
            job["future"] = self._executor.submit(self._run, key, job)
            return

    def _run(self, key: tuple, job: dict[str, Any]) -> None:
        try:
            with self._gate.reserve(
                f"research:{job['name']}", job["estimated_memory_mb"]
            ):
                value = job["producer"]()
            with _LOCK:
                job.update({
                    "result": value, "error": None,
                    "computed_at": self._now(), "completed_monotonic": monotonic(),
                    "duration_seconds": round(monotonic() - job["started_monotonic"], 3),
                })
        except Exception as exc:
            error = {
                "type": type(exc).__name__,
                "message": (str(exc) or type(exc).__name__)[:240],
                "is_value_error": isinstance(exc, ValueError),
            }
            if isinstance(exc, HeavyGateRejected):
                error["payload"] = dict(exc.payload)
                error["retry_after_seconds"] = exc.retry_after
            with _LOCK:
                if job.get("result") is None:
                    job["error"] = error
                    job["completed_monotonic"] = monotonic()
                    job["duration_seconds"] = round(monotonic() - job["started_monotonic"], 3)
                else:
                    # A failed refresh must not make an old successful result fresh.
                    job["refresh_error"] = error
        finally:
            with _LOCK:
                job["state"] = "complete" if job.get("result") is not None else "failed"
                if self._running_key == key:
                    self._running_key = None
                self._dispatch_locked()

    def request(
        self,
        key: tuple,
        name: str,
        producer: Callable[[], Any],
        *,
        ttl_seconds: int,
        priority: int = 10,
        estimated_memory_mb: float = DEFAULT_RESEARCH_MEMORY_ESTIMATE_MB,
    ):
        with _LOCK:
            self._expire_queued_locked()
            job = self._jobs.setdefault(key, {"_key": key})
            job.setdefault("_key", key)
            now = monotonic()
            completed_at = job.get("completed_monotonic")
            result = job.get("result")
            age = None if completed_at is None else max(0.0, now - completed_at)
            stale = result is not None and (age is None or age > ttl_seconds)
            state = job.get("state")
            if result is not None and not stale:
                return self._view(job, "complete", age, ttl_seconds, stale=False, refreshing=False)
            if state in {"queued", "running"}:
                return self._view(
                    job, "stale" if result is not None else state,
                    age, ttl_seconds, stale=stale, refreshing=True,
                )
            # Report a first-run failure to one polling response before allowing retry.
            if result is None and state == "failed" and job.get("error"):
                if not job.get("failure_reported", False):
                    job["failure_reported"] = True
                    return self._view(job, "failed", age, ttl_seconds, stale=False, refreshing=False)

            if self._queued_count() >= self._max_queued and self._running_key is not None:
                return {
                    "state": "queue_full", "result": result, "error": None,
                    "refresh_error": job.get("refresh_error"),
                    "started_at": job.get("started_at"),
                    "computed_at": job.get("computed_at"),
                    "elapsed_seconds": None, "age_seconds": None if age is None else round(age, 1),
                    "duration_seconds": job.get("duration_seconds"),
                    "stale": bool(stale), "refreshing": False,
                    "ttl_seconds": ttl_seconds, "queued_jobs": self._queued_count(),
                    "queue_capacity": self._max_queued,
                    "max_queue_wait_seconds": self._max_queue_wait_seconds,
                    "retry_after_seconds": 30,
                }

            self._sequence += 1
            job.update({
                "name": name, "producer": producer,
                "priority": int(priority),
                "estimated_memory_mb": max(0.0, float(estimated_memory_mb)),
                "state": "queued", "started_at": None,
                "started_monotonic": None, "error": None,
                "refresh_error": None, "failure_reported": False,
                "queued_at": self._now(),
                "queued_monotonic": monotonic(),
            })
            heapq.heappush(self._queue, (int(priority), self._sequence, key))
            self._dispatch_locked()
            return self._view(
                job, "stale" if result is not None else job["state"],
                age, ttl_seconds, stale=stale, refreshing=True,
            )

    def _view(self, job, state, age, ttl, *, stale, refreshing):
        # Preserve the existing API vocabulary while tracking "running" internally.
        if state == "running":
            state = "computing"
        queued_position = None
        queue_wait_seconds = None
        if job.get("queued_monotonic") is not None:
            queue_end = job.get("started_monotonic") or monotonic()
            queue_wait_seconds = round(
                max(0.0, queue_end - job["queued_monotonic"]), 1
            )
        if job.get("state") == "queued":
            queued = sorted(
                (item[0], item[1], item[2]) for item in self._queue
                if self._jobs.get(item[2], {}).get("state") == "queued"
            )
            queued_position = next(
                (index + 1 for index, item in enumerate(queued)
                 if item[2] == job.get("_key")),
                None,
            )
        return {
            "state": state,
            "result": job.get("result"),
            "error": job.get("error"),
            "refresh_error": job.get("refresh_error"),
            "started_at": job.get("started_at"),
            "queued_at": job.get("queued_at"),
            "queued_position": queued_position,
            "queue_wait_seconds": queue_wait_seconds,
            "max_queue_wait_seconds": self._max_queue_wait_seconds,
            "priority": job.get("priority"),
            "estimated_memory_mb": job.get("estimated_memory_mb"),
            "computed_at": job.get("computed_at"),
            "elapsed_seconds": None if job.get("started_monotonic") is None else round(max(0.0, monotonic()-job["started_monotonic"]), 1),
            "age_seconds": None if age is None else round(age, 1),
            "duration_seconds": job.get("duration_seconds"),
            "stale": bool(stale),
            "refreshing": bool(refreshing),
            "ttl_seconds": ttl,
            "queued_jobs": self._queued_count(),
            "queue_capacity": self._max_queued,
        }


RESEARCH_JOBS = ResearchJobRegistry()


def default_research_ttl_seconds() -> int:
    return 21600
