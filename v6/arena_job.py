"""Six-hour Render Cron entry point for the EUR/USD Forecast Arena."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from .forecast_arena import ArenaStore, arena_history, run_forecast_cycle, settle_matured
from .market_data import fetch_timeframe

def main() -> None:
    candles, metadata = fetch_timeframe("H1", minimum_candles=400)
    settlement = settle_matured(candles)
    recent = arena_history(days=2, limit=20)
    latest = max((r["issued_at"] for r in recent["records"]), default=None)
    now = datetime.now(timezone.utc)
    if latest:
        parsed = datetime.fromisoformat(latest.replace("Z", "+00:00"))
        if now - parsed < timedelta(hours=6):
            print({"job_status": "settled_only_no_new_cycle_due",
                   "latest_issued_at": latest, "settlement": settlement,
                   "storage_mode": ArenaStore().storage_mode})
            return
    result = run_forecast_cycle(candles, metadata, "H1")
    print({"job_status": "issued", "cycle_id": result["forecast"]["cycle_id"],
           "storage_mode": result["storage_mode"], "settlement": settlement})

if __name__ == "__main__":
    main()
