"""Read-only V6 process and workload diagnostics."""
from __future__ import annotations

from fastapi import APIRouter

from .runtime_guard import HEAVY, PROCESS_STARTED_AT, memory_limit, rss_mb, uptime_seconds
from . import scheduler_state

router = APIRouter()


@router.get("/v6/ops/runtime")
def runtime_diagnostics():
    rss = rss_mb()
    limit, source = memory_limit()
    return {
        "service": "eurusd-v6",
        "process": {
            "started_at_utc": PROCESS_STARTED_AT.isoformat(),
            "uptime_seconds": round(uptime_seconds(), 1),
            "rss_mb": None if rss is None else round(rss, 1),
            "memory_limit_mb": round(limit, 1),
            "memory_limit_source": source,
        },
        "heavy_work": HEAVY.snapshot(),
        "schedulers": scheduler_state.all_snapshots(),
        "trading_enabled": False,
    }
