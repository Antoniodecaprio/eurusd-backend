"""In-process background jobs with deduplication and stale-while-revalidate results."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from threading import RLock
from time import monotonic
from typing import Any, Callable

from .runtime_guard import HEAVY, HeavyGateRejected

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v6-research")
_LOCK = RLock()


class ResearchJobRegistry:
    def __init__(self):
        self._jobs: dict[tuple, dict[str, Any]] = {}

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def request(self, key: tuple, name: str, producer: Callable[[], Any], *, ttl_seconds: int):
        with _LOCK:
            job = self._jobs.setdefault(key, {})
            now = monotonic()
            completed_at = job.get("completed_monotonic")
            result = job.get("result")
            age = None if completed_at is None else max(0.0, now - completed_at)
            stale = result is not None and (age is None or age > ttl_seconds)
            running = bool(job.get("future") and not job["future"].done())
            if result is not None and not stale:
                return self._view(job, "complete", age, ttl_seconds, stale=False, refreshing=False)
            if running:
                return self._view(job, "computing" if result is None else "stale", age, ttl_seconds, stale=stale, refreshing=True)
            # A failed first run must be visible to one polling response. The next
            # request may retry; do not silently relaunch forever on every poll.
            if result is None and job.get("future") and job["future"].done() and job.get("error"):
                if not job.get("failure_reported", False):
                    job["failure_reported"] = True
                    return self._view(job, "failed", age, ttl_seconds, stale=False, refreshing=False)
            job.update({
                "name": name, "started_at": self._now(), "started_monotonic": now,
                "error": None, "refresh_error": None, "failure_reported": False,
            })

            def run():
                try:
                    with HEAVY.slot(f"research:{name}", wait_seconds=1.0):
                        value = producer()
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
                            # Keep the old successful vintage's original age and
                            # computed_at; a failed refresh must not make stale data fresh.
                            job["refresh_error"] = error

            job["future"] = _EXECUTOR.submit(run)
            return self._view(job, "computing" if result is None else "stale", age, ttl_seconds, stale=stale, refreshing=True)

    def _view(self, job, state, age, ttl, *, stale, refreshing):
        return {
            "state": state,
            "result": job.get("result"),
            "error": job.get("error"),
            "refresh_error": job.get("refresh_error"),
            "started_at": job.get("started_at"),
            "computed_at": job.get("computed_at"),
            "elapsed_seconds": None if job.get("started_monotonic") is None else round(max(0.0, monotonic()-job["started_monotonic"]), 1),
            "age_seconds": None if age is None else round(age, 1),
            "duration_seconds": job.get("duration_seconds"),
            "stale": bool(stale),
            "refreshing": bool(refreshing),
            "ttl_seconds": ttl,
        }


RESEARCH_JOBS = ResearchJobRegistry()


def default_research_ttl_seconds() -> int:
    return 21600
