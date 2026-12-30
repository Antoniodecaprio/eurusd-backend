"""Six-hour EUR/USD Forecast Arena job.

The same entry point is used by an external cron runner or the V6 process
scheduler. A database lease prevents duplicate cycles if both are ever active.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from .aire.store import AIREStore
from .forecast_arena import ArenaStore, arena_history, run_forecast_cycle, settle_matured
from .market_cache import fetch_timeframe


ARENA_JOB_LEASE_KEY = "arena-forecast-cycle"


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
        candles, metadata = fetch_timeframe("H1", minimum_candles=400, fresh=True)
        settlement = settle_matured(candles)
        recent = arena_history(days=2, limit=20)
        latest_record = max(
            recent["records"], key=lambda record: record["issued_at"], default=None
        )
        latest = latest_record.get("issued_at") if latest_record else None
        if latest_record and latest:
            parsed = datetime.fromisoformat(latest.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            latest_cycle_id = (
                latest_record.get("id")
                or latest_record.get("cycle_id")
                or (latest_record.get("payload") or {}).get("cycle_id")
            )
            if current - parsed.astimezone(timezone.utc) < timedelta(hours=6):
                health = lease_store.model_health()
                arima_health = next(
                    (item for item in health.get("models", []) if item.get("model_id") == "ARIMA"),
                    None,
                )
                arima_latest = (arima_health or {}).get("latest") or {}
                arima_is_current_and_healthy = bool(
                    arima_health
                    and arima_health.get("health") == "healthy"
                    and arima_latest.get("cycle_id") == latest_cycle_id
                )
            else:
                arima_is_current_and_healthy = False
            if (
                current - parsed.astimezone(timezone.utc) < timedelta(hours=6)
                and arima_is_current_and_healthy
            ):
                return {
                    "job_status": "settled_only_no_new_cycle_due",
                    "latest_issued_at": latest,
                    "latest_cycle_id": latest_cycle_id,
                    "settlement": settlement,
                    "storage_mode": ArenaStore().storage_mode,
                }

        result = run_forecast_cycle(candles, metadata, "H1")
        forecast = result.get("forecast") or {}
        standalone = forecast.get("standalone_models") or {}
        arima = standalone.get("ARIMA") or {}

        # Keep the cron/process runner's telemetry path identical to the
        # authenticated API runner. A forecast vintage without aire_model_runs
        # rows cannot update model health and must remain visibly degraded.
        telemetry_status = "degraded"
        telemetry_reason = None
        recorded_count = 0
        expected_count = 0
        try:
            from .forecast_api import _build_aire_model_run_rows

            cycle_id = forecast.get("cycle_id")
            if not cycle_id:
                raise ValueError("arena_forecast_cycle_id_missing")
            run_rows = _build_aire_model_run_rows(forecast)
            expected_count = len(run_rows)
            recorded_count = lease_store.record_model_runs(cycle_id, run_rows)
            telemetry_status = "recorded" if recorded_count == expected_count else "partial"
        except Exception as telemetry_exc:
            telemetry_reason = type(telemetry_exc).__name__

        return {
            "job_status": "issued",
            "cycle_id": forecast.get("cycle_id"),
            "storage_mode": result.get("storage_mode"),
            "settlement": settlement,
            "arima_status": arima.get("status"),
            "arima_reason": arima.get("reason"),
            "arima_diagnostics": arima.get("diagnostics"),
            "aire_telemetry_status": telemetry_status,
            "aire_telemetry_reason": telemetry_reason,
            "aire_telemetry_recorded_count": recorded_count,
            "aire_telemetry_expected_count": expected_count,
        }
    finally:
        lease_store.release_lease(ARENA_JOB_LEASE_KEY, owner_token)


def main() -> None:
    print(run_once())


if __name__ == "__main__":
    main()
