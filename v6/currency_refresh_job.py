"""Run the hourly currency-derived refresh in a short-lived child process.

The fit imports scikit-learn and friends. A Python process never unloads them,
so running it inside the web server left that memory in use until a restart.
A child process returns all of it to the operating system when it exits.
The forecast itself is persisted to Supabase, which is what the API reads.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger("eurusd_v6.currency_refresh_job")

RESULT_MARKER = "V6_CURRENCY_REFRESH_RESULT "
TIMEOUT_SECONDS = 600
_ROOT = Path(__file__).resolve().parents[1]
# Only these reach the parent: the full forecast is large and already persisted.
_RESULT_KEYS = (
    "status", "reason", "forecast_preserved", "issued_at", "candle_close_at",
    "refresh_stage_timings_ms",
)


def isolation_enabled() -> bool:
    raw = os.getenv("V6_CURRENCY_REFRESH_ISOLATED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def summarize(result: Any) -> Any:
    if not isinstance(result, dict):
        return None
    summary = {key: result[key] for key in _RESULT_KEYS if key in result}
    diagnostics = result.get("diagnostics") or {}
    kept = {
        key: diagnostics[key]
        for key in ("reason", "refresh_stage_timings_ms")
        if key in diagnostics
    }
    if kept:
        summary["diagnostics"] = kept
    return summary


def run_isolated(timeframe: str = "H1", horizon_bars: int = 72) -> Any:
    """Run one refresh in a child process and return its summary."""
    env = dict(os.environ)
    # Fewer allocator arenas and maths threads keep the child's peak small.
    for name, value in (
        ("MALLOC_ARENA_MAX", "2"), ("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"),
    ):
        env.setdefault(name, value)
    completed = subprocess.run(
        [sys.executable, "-m", "v6.currency_refresh_job", timeframe, str(int(horizon_bars))],
        cwd=_ROOT, env=env, stdout=subprocess.PIPE, text=True,
        timeout=TIMEOUT_SECONDS, check=False,
    )
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_MARKER):
            return json.loads(line[len(RESULT_MARKER):])
    # A negative code means a signal, e.g. -9 when the system ran out of memory.
    raise RuntimeError(f"currency_refresh_child_exited_{completed.returncode}")


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO)
    timeframe = argv[0] if argv else "H1"
    horizon_bars = int(argv[1]) if len(argv) > 1 else 72
    from v6.forecast_api import refresh_currency_derived_forecast

    secret = os.getenv("V6_CURRENCY_REFRESH_SECRET", "").strip()
    try:
        summary = summarize(refresh_currency_derived_forecast(secret, timeframe, horizon_bars))
    except Exception as exc:
        logger.exception("Currency refresh failed in child process")
        summary = {"status": "refresh_failed", "reason": f"refresh_error:{type(exc).__name__}"}
    print(RESULT_MARKER + json.dumps(summary, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
