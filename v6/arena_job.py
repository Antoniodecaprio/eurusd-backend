"""Six-hour EUR/USD Forecast Arena job.

The same entry point is used by an external cron runner or the V6 process
scheduler. A database lease prevents duplicate cycles if both are ever active.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from .aire.store import AIREStore
from .forecast_arena import ArenaStore, arena_history, run_forecast_cycle, settle_matured
from .market_data import fetch_timeframe


ARENA_JOB_LEASE_KEY = "forecast-arena-six-hour-cycle"


def run_once(now: datetime | None = None) -> dict:
    """Settle matured forecasts and issue a new H1 cycle when six hours are due."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)

    lease_store = AIREStore()
    owner_token = uuid4().hex
    if not lease_store.acquire_lease(ARENA_JOB_LEASE_KEY, owner_token, lease_seconds=1800):
        return {"job_status": "skipped_existing_lease", "reason": "another_arena_cycle_holds_the_lease"}

    try:
        candles, metadata = fetch_timeframe("H1", minimum_candles=400)
        settlement = settle_matured(candles)
        recent = arena_history(days=2, limit=20)
        latest = max((r["issued_at"] for r in recent["records"]), default=None)
        if latest:
            parsed = datetime.fromisoformat(latest.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            if current - parsed.astimezone(timezone.utc) < timedelta(hours=6):
                return {
                    "job_status": "settled_only_no_new_cycle_due",
                    "latest_issued_at": latest,
                    "settlement": settlement,
                    "storage_mode": ArenaStore().storage_mode,
                }

        result = run_forecast_cycle(candles, metadata, "H1")
        forecast = result.get("forecast") or {}
        standalone = forecast.get("standalone_models") or {}
        arima = standalone.get("ARIMA") or {}
        return {
            "job_status": "issued",
            "cycle_id": forecast.get("cycle_id"),
            "storage_mode": result.get("storage_mode"),
            "settlement": settlement,
            "arima_status": arima.get("status"),
            "arima_reason": arima.get("reason"),
            "arima_diagnostics": arima.get("diagnostics"),
        }
    finally:
        lease_store.release_lease(ARENA_JOB_LEASE_KEY, owner_token)


def main() -> None:
    print(run_once())


if __name__ == "__main__":
    main()
