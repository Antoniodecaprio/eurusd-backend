"""Single-cycle EUR/USD Forecast Arena runner for Actions and opt-in Render fallback.

Each horizon run creates a durable attempt before acquiring the shared lease.
The attempt ledger, lease, and immutable forecast origin prevent duplicate
work across Actions reruns and other application processes.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import os
from uuid import uuid4

from .aire.store import AIREStore
from .forecast_arena import ArenaStore, arena_history, run_forecast_cycle, settle_matured
from .intelligence.prepare import attach_intelligence
from .market_cache import fetch_timeframe

ARENA_JOB_LEASE_KEY = "arena-forecast-cycle"


def run_once(
    now: datetime | None = None,
    horizon_bars: int = 72,
    *,
    runner: str = "render_process_scheduler",
    request_id: str | None = None,
    required_source: str | None = None,
) -> dict:
    """Settle mature vintages, then issue an immutable 24- or 72-bar cycle."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    horizon = int(horizon_bars)
    if horizon not in (24, 72):
        raise ValueError("Forecast Arena supports horizon_bars=24 or 72")

    from .arena_attempts import ArenaAttemptStore
    attempt_store = ArenaAttemptStore()
    durable_request_id = ArenaAttemptStore.request_id(request_id, runner, horizon)
    attempt, is_new_attempt = attempt_store.start(
        request_id=durable_request_id,
        runner=runner,
        horizon_bars=horizon,
        timeframe="H1",
        lease_key=ARENA_JOB_LEASE_KEY,
    )
    if not is_new_attempt:
        return {
            "job_status": "duplicate_attempt_ignored",
            "attempt_id": attempt.get("id"),
            "attempt_status": attempt.get("status"),
            "cycle_id": attempt.get("cycle_id"),
            "horizon_bars": horizon,
        }

    lease_store = None
    owner_token = uuid4().hex
    lease_acquired = False
    try:
        lease_store = AIREStore()
        if not lease_store.acquire_lease(ARENA_JOB_LEASE_KEY, owner_token, lease_seconds=600):
            terminal = attempt_store.finish(
                str(attempt["id"]), "skipped_existing_lease",
                failure_reason="another_arena_cycle_holds_the_lease",
                details={"lease_was_acquired": False, "horizon_bars": horizon},
            )
            if not terminal:
                raise RuntimeError("arena_attempt_terminal_update_not_confirmed")
            return {
                "job_status": "skipped_existing_lease",
                "reason": "another_arena_cycle_holds_the_lease",
                "horizon_bars": horizon,
            }
        lease_acquired = True

        if required_source == "Twelve Data" and not os.getenv("TWELVE_DATA_KEY", "").strip():
            raise RuntimeError("twelve_data_key_not_configured")
        candles, metadata = fetch_timeframe("H1", minimum_candles=400)
        # Refuse before settlement too, so one provider never scores another's vintages.
        if required_source and (
            metadata.get("source") != required_source or metadata.get("stale_cache_fallback")
        ):
            raise RuntimeError("arena_required_candle_source_unavailable")
        settlement = settle_matured(candles)
        recent = arena_history(days=2, limit=40, horizon_bars=horizon)
        latest_record = max(recent["records"], key=lambda row: row["issued_at"], default=None)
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
                terminal = attempt_store.finish(
                    str(attempt["id"]), "succeeded",
                    cycle_id=str(latest_cycle_id) if latest_cycle_id else None,
                    details={
                        "new_cycle_issued": False,
                        "horizon_bars": horizon,
                        "settlement": settlement,
                        "reason": "six_hour_cycle_not_due",
                    },
                )
                if not terminal:
                    raise RuntimeError("arena_attempt_terminal_update_not_confirmed")
                return {
                    "job_status": "settled_only_no_new_cycle_due",
                    "latest_issued_at": latest,
                    "latest_cycle_id": latest_cycle_id,
                    "settlement": settlement,
                    "horizon_bars": horizon,
                    "storage_mode": ArenaStore().storage_mode,
                }

        intelligence_status = attach_intelligence(candles, metadata)
        result = run_forecast_cycle(candles, metadata, "H1", horizon_bars=horizon)
        forecast = result.get("forecast") or {}
        cycle_id = forecast.get("cycle_id")
        if not cycle_id:
            raise ValueError("arena_forecast_cycle_id_missing")
        standalone = forecast.get("standalone_models") or {}
        arima = standalone.get("ARIMA") or {}

        telemetry_status = "degraded"
        telemetry_reason = None
        recorded_count = 0
        expected_count = 0
        try:
            from .forecast_api import _build_aire_model_run_rows
            run_rows = _build_aire_model_run_rows(forecast)
            expected_count = len(run_rows)
            recorded_count = lease_store.record_model_runs(cycle_id, run_rows)
            telemetry_status = "recorded" if recorded_count == expected_count else "partial"
        except Exception as telemetry_exc:
            telemetry_reason = type(telemetry_exc).__name__

        terminal = attempt_store.finish(
            str(attempt["id"]), "succeeded",
            cycle_id=str(cycle_id),
            origin_candle_open_utc=forecast.get("origin_candle_open_utc"),
            details={
                "new_cycle_issued": result.get("status") != "already_recorded",
                "horizon_bars": horizon,
                "intelligence_snapshot": intelligence_status.get("snapshot"),
                "intelligence_focus": intelligence_status.get("focus"),
                "aire_telemetry_status": telemetry_status,
                "aire_telemetry_recorded_count": recorded_count,
                "aire_telemetry_expected_count": expected_count,
            },
        )
        if not terminal:
            raise RuntimeError("arena_attempt_terminal_update_not_confirmed")
        return {
            "job_status": "issued" if result.get("status") != "already_recorded" else "already_recorded",
            "cycle_id": cycle_id,
            "horizon_bars": horizon,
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
    except Exception as exc:
        try:
            terminal = attempt_store.finish(
                str(attempt["id"]), "failed",
                error_type=type(exc).__name__,
                error_message=str(exc)[:500],
                failure_reason="arena_cycle_failed",
                details={"horizon_bars": horizon},
            )
            if not terminal:
                raise RuntimeError("arena_attempt_failure_update_not_confirmed")
        except Exception as journal_exc:
            # Preserve the original failure as the cause while making the
            # missing terminal acknowledgement visible to the scheduler.
            raise RuntimeError(
                "arena_attempt_failure_update_not_confirmed"
            ) from journal_exc
        raise
    finally:
        if lease_acquired and lease_store is not None:
            try:
                lease_store.release_lease(ARENA_JOB_LEASE_KEY, owner_token)
            except Exception:
                # The durable attempt remains present; the 10-minute database
                # lease naturally expires if shutdown prevents release.
                pass


def main(argv: list[str] | None = None) -> int:
    """Run a bounded Arena cycle with log output restricted to safe metadata."""
    parser = argparse.ArgumentParser(description="Run one EUR/USD Forecast Arena cycle.")
    parser.add_argument("--horizon-bars", type=int, choices=(24, 72), default=72)
    parser.add_argument("--runner", default="github_actions")
    parser.add_argument("--request-id", default=None)
    args = parser.parse_args(argv)

    try:
        result = run_once(
            horizon_bars=args.horizon_bars,
            runner=args.runner,
            request_id=args.request_id,
            required_source="Twelve Data",
        )
        status = str(result.get("job_status") or "unknown")
        if status == "duplicate_attempt_ignored":
            if result.get("attempt_status") == "succeeded":
                print(f"Forecast Arena H1/{args.horizon_bars}: duplicate successful attempt reused.")
                return 0
            raise RuntimeError("duplicate_attempt_not_successful")
        if status == "skipped_existing_lease":
            raise RuntimeError("arena_cycle_lease_already_held")
        if status not in {
            "issued", "already_recorded", "settled_only_no_new_cycle_due",
        }:
            raise RuntimeError("arena_cycle_terminal_status_not_successful")
        print(f"Forecast Arena H1/{args.horizon_bars}: {status}.")
        return 0
    except Exception as exc:
        # Do not print exception text or traceback: provider errors can embed
        # request details. The attempt ledger stores a bounded failure record.
        print(f"Forecast Arena H1/{args.horizon_bars}: failed ({type(exc).__name__}).")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
