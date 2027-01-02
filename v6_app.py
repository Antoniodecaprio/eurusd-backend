"""EUR/USD v6 staging API.

The V6 staging API exposes market-data readiness, timestamped research forecast
paths and historical walk-forward diagnostics. It does not execute trades.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timezone, timedelta
from typing import Any
import logging
import os
import sys
import json
import gc
import asyncio
import threading
import time

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from starlette.background import BackgroundTask

from v6.market_cache import fetch_market_snapshot
from v6.provider_comparison import (
    fetch_provider_evidence,
    redact_biquote_raw_observations,
)
from v6.forecast_api import router as forecast_router
from v6.forecast_path_api import router as forecast_path_router
from v6.technical_context import chart_router as chart_analysis_router
from v6.adaptive_accuracy import router as adaptive_accuracy_router
from v6.aire import AIRE_VERSION, MODEL_SPECS
from v6.intelligence.api import router as intelligence_router
from v6.aire.api import router as aire_readonly_router
from v6.macro_live import router as macro_live_router
from v6.arima_jobs import router as arima_jobs_router
from v6 import currency_refresh_job, scheduler_state
from v6.ops_api import router as ops_router
from v6.live_twelvedata import router as live_twelvedata_router
from v6.synthetic_api import (
    router as synthetic_fx_router,
    _safe_capture_status as _safe_synthetic_capture_status,
)
from v6.synthetic_capture import (
    get_capture_service as get_synthetic_capture_service,
    start_capture_service,
    stop_capture_service,
)
from v6.bybit_stream import (
    get_bybit_stream_service,
    start_bybit_stream,
    stop_bybit_stream,
)
from v6.runtime_guard import (
    HEAVY, HeavyGateRejected, HeavyRouteGateMiddleware, PROCESS_STARTED_AT,
    DEFAULT_CURRENCY_REFRESH_MEMORY_ESTIMATE_MB, memory_limit, rss_mb,
    release_process_memory, uptime_seconds, boot_log_line,
)

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("eurusd_v6")

PROVIDER_PERSISTENCE_TIMEOUT_SECONDS = 5.5
PROVIDER_PERSISTENCE_REQUEST_TIMEOUT_SECONDS = 1.0


_MEM_PROFILE_ENABLED = os.getenv("V6_MEM_PROFILE", "").strip() == "1"
_MEM_PROFILED_STAGES: set[str] = set()
_MEM_PROFILE_LOCK = threading.Lock()


def _profile_object_bytes(value: Any, seen: set[int], budget: list[int], depth: int = 0) -> int:
    """Bounded recursive size estimate for known retained cache objects; never logs values."""
    if budget[0] <= 0 or depth > 8:
        return 0
    identity = id(value)
    if identity in seen:
        return 0
    seen.add(identity)
    budget[0] -= 1

    pandas_module = sys.modules.get("pandas")
    numpy_module = sys.modules.get("numpy")
    try:
        if pandas_module is not None and isinstance(value, pandas_module.DataFrame):
            return int(value.memory_usage(index=True, deep=True).sum())
        if pandas_module is not None and isinstance(value, pandas_module.Series):
            return int(value.memory_usage(index=True, deep=True))
        if numpy_module is not None and isinstance(value, numpy_module.ndarray):
            return int(value.nbytes)
    except Exception:
        return 0

    try:
        size = sys.getsizeof(value, 0)
    except Exception:
        size = 0
    if isinstance(value, dict):
        for index, (key, item) in enumerate(value.items()):
            if index >= 5000 or budget[0] <= 0:
                break
            size += _profile_object_bytes(key, seen, budget, depth + 1)
            size += _profile_object_bytes(item, seen, budget, depth + 1)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for index, item in enumerate(value):
            if index >= 5000 or budget[0] <= 0:
                break
            size += _profile_object_bytes(item, seen, budget, depth + 1)
    return int(size)


def _profile_retained_caches() -> dict[str, Any]:
    """Report counts and approximate bytes for known in-process result/data caches."""
    targets = {
        "market_cache": ("v6.market_cache", ("_CACHE",)),
        "market_data_cache": ("v6.market_data", ("_cache",)),
        "macro_cache": ("v6.macro_live", ("_CACHE",)),
        "fred_cache": ("v6.research_models", ("_FRED_CACHE",)),
        "arima_jobs": ("v6.arima_jobs", ("_JOBS",)),
        "msm_research_jobs": ("v6.job_runner", ("RESEARCH_JOBS", "_jobs")),
    }
    output: dict[str, Any] = {}
    for label, (module_name, attributes) in targets.items():
        module = sys.modules.get(module_name)
        value = module
        for attribute in attributes:
            value = getattr(value, attribute, None) if value is not None else None
        if value is None:
            continue
        try:
            entries = len(value)
        except Exception:
            entries = None
        size = _profile_object_bytes(value, set(), [20000])
        output[label] = {"entries": entries, "estimated_bytes": size}
    return output


def _log_v6_memory_profile(stage: str) -> None:
    if not _MEM_PROFILE_ENABLED:
        return
    packages = ("numpy", "pandas", "scipy", "statsmodels", "sklearn", "numba", "arch", "yfinance")
    # Startup imports can still be populating sys.modules on sibling threads.
    # Iterate over an atomic snapshot so a concurrent import cannot abort app startup.
    module_names = tuple(sys.modules.copy())
    loaded = {
        package: sum(
            1 for name in module_names
            if name == package or name.startswith(package + ".")
        )
        for package in packages
    }
    try:
        heavy = HEAVY.snapshot()
        recent_runs = heavy.get("recent_runs", [])[-3:]
    except Exception:
        recent_runs = []
    record = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rss_mb": rss_mb(),
        "memory_limit_mb": round(memory_limit()[0], 1),
        "loaded_heavy_modules": loaded,
        "retained_caches": _profile_retained_caches(),
        "recent_heavy_runs": recent_runs,
        "trading_enabled": False,
    }
    logger.info("v6_mem_profile %s", json.dumps(record, sort_keys=True))


def _log_v6_memory_profile_once(stage: str) -> None:
    if not _MEM_PROFILE_ENABLED:
        return
    with _MEM_PROFILE_LOCK:
        if stage in _MEM_PROFILED_STAGES:
            return
        _MEM_PROFILED_STAGES.add(stage)
    _log_v6_memory_profile(stage)

_currency_scheduler_started = False
_currency_scheduler_lock = threading.Lock()

_arena_scheduler_started = False
_arena_scheduler_lock = threading.Lock()
_arena_scheduler_state_lock = threading.Lock()
_arena_scheduler_state: dict[str, Any] = {
    "status": "initializing",
    "reason": "Forecast Arena scheduler has not completed startup.",
    "next_action": "Check the V6 Render staging startup log.",
    "last_attempt_at": None,
    "last_success_at": None,
    "last_cycle_id": None,
    "next_run_at": None,
    "control_plane": "V6 Render staging process",
    "cadence": "Every six hours at UTC boundaries while awake; catches up on the next Render Free instance wake.",
}
scheduler_state.init("forecast_arena", **_arena_scheduler_state)

_aire_scheduler_started = False
_aire_scheduler_lock = threading.Lock()
_aire_scheduler_state_lock = threading.Lock()
_aire_scheduler_state: dict[str, Any] = {
    "status": "initializing",
    "reason": "Render V6 process scheduler has not completed startup.",
    "next_action": "Check the Render V6 staging startup log.",
    "last_attempt_at": None,
    "last_success_at": None,
    "last_reflection_generated_at": None,
    "next_run_at": None,
    "control_plane": "Render V6 staging process",
    "cadence": "Daily at 02:30 UTC while the instance is awake; catch up on the next instance wake.",
}
scheduler_state.init("aire_reflection", **_aire_scheduler_state)
scheduler_state.init(
    "currency_forecast", status="initializing",
    reason="Currency forecast scheduler has not completed startup.",
    next_action="Check the V6 Render process startup log.",
    last_attempt_at=None, last_success_at=None, next_run_at=None,
    control_plane="V6 Render staging process", cadence="Hourly at :02 while the instance is awake.",
)


def _forecast_arena_scheduler_snapshot() -> dict[str, Any]:
    scheduler_state.init("forecast_arena", **_arena_scheduler_state)
    return scheduler_state.snapshot("forecast_arena")


def _set_forecast_arena_scheduler_state(**updates: Any) -> None:
    with _arena_scheduler_state_lock:
        _arena_scheduler_state.update(updates)
    scheduler_state.update("forecast_arena", **updates)


def _next_forecast_arena_run(now: datetime) -> datetime:
    """Return the next six-hour UTC boundary."""
    current = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    next_hour = ((current.hour // 6) + 1) * 6
    next_run = current.replace(minute=0, second=0, microsecond=0)
    if next_hour >= 24:
        return next_run.replace(hour=0) + timedelta(days=1)
    return next_run.replace(hour=next_hour)


def _run_due_forecast_arena_cycle() -> float | None:
    """Run one guarded Arena cycle and persist even pre-lease gate failures."""
    def record_scheduler_attempt(status: str, reason: str, error_type: str | None = None) -> None:
        try:
            from v6.arena_attempts import ArenaAttemptStore
            now = datetime.now(timezone.utc)
            slot = now.replace(hour=(now.hour // 6) * 6, minute=0, second=0, microsecond=0)
            store = ArenaAttemptStore()
            request_id = ArenaAttemptStore.request_id(
                f"render-scheduler-controller-{now.strftime('%Y%m%dT%H%M%S%fZ')}",
                "render_process_scheduler_controller",
                72,
            )
            attempt, created = store.start(
                request_id=request_id,
                runner="render_process_scheduler_controller",
                horizon_bars=72,
                timeframe="H1",
                lease_key="arena-forecast-cycle",
            )
            if created:
                terminal = store.finish(
                    str(attempt["id"]),
                    status,
                    error_type=error_type,
                    error_message=reason[:500],
                    failure_reason=reason[:160],
                    details={"recorded_before_model_execution": True, "scheduler_slot_utc": slot.isoformat()},
                )
                if not terminal:
                    logger.error("Forecast Arena controller attempt terminal write was not confirmed")
        except Exception:
            logger.exception("Could not persist pre-lease Forecast Arena scheduler attempt")

    run_once_started = False
    try:
        from v6.arena_job import run_once

        _set_forecast_arena_scheduler_state(
            status="synchronizing",
            reason="Forecast Arena is fetching completed H1 candles and evaluating due model runs.",
            next_action="Wait for the guarded six-hour model cycle to finish.",
            last_attempt_at=datetime.now(timezone.utc).isoformat(),
        )
        with HEAVY.reserve("forecast-arena-six-hour-cycle", 220.0):
            try:
                run_once_started = True
                result = run_once()
            finally:
                memory_cleanup = release_process_memory()
                logger.info("Forecast Arena post-cycle memory cleanup: %s", memory_cleanup)

        job_status = str(result.get("job_status", "unknown"))
        if job_status == "skipped_existing_lease":
            _set_forecast_arena_scheduler_state(
                status="synchronizing",
                reason="Another Arena runner holds the database lease.",
                next_action="Retry after the active Arena cycle releases its lease.",
            )
            return 300.0

        if job_status in {"settled_only_no_new_cycle_due", "already_recorded", "duplicate_attempt_ignored"}:
            from v6.aire.store import AIREStore

            health = AIREStore().model_health()
            arima_health = next(
                (item for item in health.get("models", []) if item.get("model_id") == "ARIMA"),
                None,
            )
            if arima_health and arima_health.get("health") == "healthy":
                _set_forecast_arena_scheduler_state(
                    status="operational",
                    reason="Matured outcomes were settled; the latest six-hour Arena cycle and ARIMA execution are healthy.",
                    next_action="The scheduler will check again at the next six-hour UTC boundary.",
                    last_success_at=datetime.now(timezone.utc).isoformat(),
                    last_arima_status="healthy",
                    last_arima_reason=None,
                )
            else:
                reason = (
                    (arima_health or {}).get("reason")
                    or "no_successful_arima_execution_recorded"
                )
                _set_forecast_arena_scheduler_state(
                    status="degraded",
                    reason=f"Latest Arena cycle is current, but ARIMA is not healthy: {reason}"[:300],
                    next_action="Inspect the latest ARIMA execution record; the scheduler will check again at the next six-hour UTC boundary.",
                    last_arima_status=(arima_health or {}).get("health", "unknown"),
                    last_arima_reason=reason,
                )
            return None

        if job_status == "issued":
            arima_status = str(result.get("arima_status") or "unavailable")
            telemetry_status = str(result.get("aire_telemetry_status") or "degraded")
            if arima_status == "available" and telemetry_status == "recorded":
                _set_forecast_arena_scheduler_state(
                    status="operational",
                    reason=None,
                    next_action="The latest Arena cycle completed, ARIMA returned a forecast, and all model-health records were persisted.",
                    last_success_at=datetime.now(timezone.utc).isoformat(),
                    last_cycle_id=result.get("cycle_id"),
                    last_arima_status=arima_status,
                    last_arima_reason=None,
                    last_aire_telemetry_status=telemetry_status,
                )
            else:
                reason = (
                    str(result.get("arima_reason") or "arima_forecast_unavailable")
                    if arima_status != "available"
                    else str(result.get("aire_telemetry_reason") or "aire_model_health_telemetry_not_fully_persisted")
                )[:240]
                _set_forecast_arena_scheduler_state(
                    status="degraded",
                    reason=f"ARIMA/AIRE cycle not fully healthy: {reason}",
                    next_action="Inspect ARIMA candidate-fit diagnostics and verify all AIRE model-run records were persisted; the scheduler will retry at the next six-hour boundary.",
                    last_cycle_id=result.get("cycle_id"),
                    last_arima_status=arima_status,
                    last_arima_reason=reason,
                    last_aire_telemetry_status=telemetry_status,
                )
            return None

        reason = f"forecast_arena_unexpected_job_status:{job_status}"
        _set_forecast_arena_scheduler_state(
            status="degraded",
            reason=reason,
            next_action="Inspect the Arena job result and Render logs; retrying in 15 minutes.",
        )
        return 900.0
    except HeavyGateRejected as rejection:
        gate_status = str(rejection.payload.get("status", "rejected"))
        reason = f"heavy_gate_{gate_status}"
        retry_seconds = 60.0 if gate_status == "memory_pressure" else 30.0
        _set_forecast_arena_scheduler_state(
            status="synchronizing",
            reason=reason,
            next_action=f"Another heavy task is active or memory is tight; retrying in {int(retry_seconds)} seconds.",
        )
        record_scheduler_attempt("deferred", reason, type(rejection).__name__)
        logger.warning("Forecast Arena cycle deferred: %s retry_seconds=%s", reason, retry_seconds)
        return max(300.0, retry_seconds)
    except Exception as exc:
        reason = f"forecast_arena_scheduler_error:{type(exc).__name__}"
        # run_once owns and records failures after its attempt row is created.
        # The controller records only failures that occur before run_once starts
        # (for example, a Render heavy-memory gate rejection).
        if not run_once_started:
            record_scheduler_attempt("failed", reason, type(exc).__name__)
        _set_forecast_arena_scheduler_state(
            status="degraded",
            reason=reason,
            next_action="Inspect Render logs and Supabase connectivity; retrying in 15 minutes.",
        )
        logger.exception("Forecast Arena scheduler failed")
        return 900.0


def _forecast_arena_scheduler(_sleep=time.sleep, _max_loops: int | None = None) -> None:
    """Run the six-hour Arena cycle on the existing V6 process, without a paid cron service."""
    _sleep(_scheduler_startup_delay_seconds())
    loops = 0
    while True:
        retry_seconds = _run_due_forecast_arena_cycle()
        now = datetime.now(timezone.utc)
        next_run = now + timedelta(seconds=retry_seconds) if retry_seconds else _next_forecast_arena_run(now)
        _set_forecast_arena_scheduler_state(
            next_run_at=next_run.isoformat(),
            last_heartbeat_at=now.isoformat(),
        )
        loops += 1
        if _max_loops is not None and loops >= _max_loops:
            return
        _sleep(max(1.0, (next_run - now).total_seconds()))


def _start_forecast_arena_scheduler() -> None:
    global _arena_scheduler_started
    enabled = os.getenv("V6_ARENA_RENDER_SCHEDULER_ENABLED", "false").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        _set_forecast_arena_scheduler_state(
            status="disabled",
            reason="In-process Arena scheduling is disabled; GitHub Actions owns the cycle schedule.",
            next_action="Review GitHub Actions workflow runs for the 24- and 72-bar Arena cycles.",
            next_run_at=None,
            control_plane="GitHub Actions",
            cadence="Scheduled by .github/workflows/v6-forecast-arena-cycle.yml",
        )
        logger.info("Forecast Arena in-process scheduler disabled; GitHub Actions is the scheduler.")
        return
    with _arena_scheduler_lock:
        if _arena_scheduler_started:
            return
        _arena_scheduler_started = True
    thread = threading.Thread(
        target=_forecast_arena_scheduler,
        name="v6-forecast-arena-six-hour-scheduler",
        daemon=True,
    )
    thread.start()


def _parse_utc_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _aire_reflection_due(latest_reflection: dict[str, Any] | None, now: datetime) -> bool:
    """Return whether today's UTC AIRE reflection is missing."""
    current = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    last = _parse_utc_timestamp(
        latest_reflection.get("generated_at") if isinstance(latest_reflection, dict) else None
    )
    return last is None or last.date() < current.date()


def _next_aire_reflection_run(now: datetime) -> datetime:
    """Daily 02:30 UTC schedule; an asleep free instance catches up on wake."""
    current = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    next_run = current.replace(hour=2, minute=30, second=0, microsecond=0)
    if next_run <= current:
        next_run += timedelta(days=1)
    return next_run


def _aire_scheduler_snapshot() -> dict[str, Any]:
    scheduler_state.init("aire_reflection", **_aire_scheduler_state)
    return scheduler_state.snapshot("aire_reflection")


def _set_aire_scheduler_state(**updates: Any) -> None:
    with _aire_scheduler_state_lock:
        _aire_scheduler_state.update(updates)
    scheduler_state.update("aire_reflection", **updates)


def _scheduler_startup_delay_seconds() -> float:
    """Let the waking instance serve its initial page load before scheduled refits."""
    raw = os.getenv("V6_SCHEDULER_STARTUP_DELAY_SECONDS", "").strip()
    try:
        return max(0.0, float(raw)) if raw else 20.0
    except ValueError:
        return 20.0


def _run_due_aire_reflection(secret: str) -> float | None:
    """Run at most one append-only AIRE reflection per UTC date.

    Returns seconds until a retry is warranted, or None until the next daily window.
    """
    now = datetime.now(timezone.utc)
    try:
        from v6.aire.store import AIREStore
        from v6.aire.api import trigger_daily_reflection

        latest = AIREStore().latest_reflection()
        latest_stamp = _parse_utc_timestamp(
            latest.get("generated_at") if isinstance(latest, dict) else None
        )
        if not _aire_reflection_due(latest, now):
            _set_aire_scheduler_state(
                status="operational",
                reason="AIRE reflection is already persisted for the current UTC date.",
                next_action="The scheduler will check again at 02:30 UTC; a sleeping free instance catches up on its next wake.",
                last_reflection_generated_at=latest_stamp.isoformat() if latest_stamp else None,
            )
            return None

        _set_aire_scheduler_state(
            status="synchronizing",
            reason="AIRE is generating today's append-only reflection from matured Forecast Arena outcomes.",
            next_action="Wait for the guarded reflection and database write to finish.",
            last_attempt_at=now.isoformat(),
        )
        with HEAVY.reserve("aire-reflection-scheduler", 80.0):
            result = trigger_daily_reflection(cron_secret=secret)
        state = str(result.get("status", "unknown")) if isinstance(result, dict) else "unknown"
        if state == "recorded":
            report = result.get("report") or {}
            report_stamp = _parse_utc_timestamp(report.get("generated_at")) or datetime.now(timezone.utc)
            _set_aire_scheduler_state(
                status="operational",
                reason=None,
                next_action="Next scheduled check: 02:30 UTC.",
                last_success_at=datetime.now(timezone.utc).isoformat(),
                last_reflection_generated_at=report_stamp.isoformat(),
            )
            logger.info(
                "AIRE daily reflection recorded report_id=%s evidence_count=%s",
                report.get("report_id"),
                report.get("evidence_count"),
            )
            return None
        if state == "skipped":
            reason = str(result.get("reason", "reflection_skipped"))
            if "lease" in reason.lower():
                _set_aire_scheduler_state(
                    status="synchronizing", reason=reason,
                    next_action="Retry after the existing AIRE database lease has expired or been released.",
                )
                logger.info("AIRE daily reflection skipped (lease) reason=%s", reason)
                return 900.0
            _set_aire_scheduler_state(
                status="waiting_for_evidence", reason=reason,
                next_action="Waiting for matured Forecast Arena outcomes; the next evidence check is in 6 hours.",
            )
            logger.info("AIRE daily reflection waiting for evidence reason=%s", reason)
            return 21600.0

        reason = str(result.get("reason", "reflection_not_recorded")) if isinstance(result, dict) else "reflection_not_recorded"
        _set_aire_scheduler_state(
            status="degraded",
            reason=reason,
            next_action="Inspect the reflection endpoint and Supabase lease/report writes; the scheduler will retry.",
        )
        logger.error("AIRE daily reflection did not record status=%s reason=%s", state, reason)
        return 900.0
    except HeavyGateRejected as rejection:
        reason = f"heavy_gate_{rejection.payload.get('status', 'rejected')}"
        _set_aire_scheduler_state(
            status="synchronizing", reason=reason,
            next_action="Another heavy computation holds the slot or memory is tight; retrying in 5 minutes.",
        )
        logger.warning("AIRE reflection deferred: %s", reason)
        return 300.0
    except Exception as exc:
        reason = f"aire_reflection_scheduler_error:{type(exc).__name__}"
        _set_aire_scheduler_state(
            status="degraded",
            reason=reason,
            next_action="Inspect Render logs and Supabase connectivity; the scheduler will retry in 15 minutes.",
        )
        logger.exception("AIRE daily reflection scheduler failed")
        return 900.0


def _aire_reflection_scheduler(_sleep=time.sleep, _max_loops: int | None = None) -> None:
    """Daily guarded reflection; catches up after a sleeping Render Free instance wakes."""
    secret = os.getenv("V6_ARENA_CRON_SECRET", "").strip()
    if not secret:
        _set_aire_scheduler_state(
            status="awaiting_credentials",
            reason="V6_ARENA_CRON_SECRET is not configured on the Render service.",
            next_action="Set the existing V6 Arena cron secret in the Render V6 staging service environment.",
        )
        logger.warning("AIRE reflection scheduler not started: V6_ARENA_CRON_SECRET missing")
        return

    _sleep(_scheduler_startup_delay_seconds())
    loops = 0
    while True:
        retry_seconds = _run_due_aire_reflection(secret)
        now = datetime.now(timezone.utc)
        next_run = now + timedelta(seconds=retry_seconds) if retry_seconds else _next_aire_reflection_run(now)
        _set_aire_scheduler_state(next_run_at=next_run.isoformat(), last_heartbeat_at=now.isoformat())
        loops += 1
        if _max_loops is not None and loops >= _max_loops:
            return
        _sleep(max(1.0, (next_run - now).total_seconds()))


def _start_aire_reflection_scheduler() -> None:
    global _aire_scheduler_started
    with _aire_scheduler_lock:
        if _aire_scheduler_started:
            return
        _aire_scheduler_started = True
    thread = threading.Thread(
        target=_aire_reflection_scheduler,
        name="v6-aire-daily-reflection-scheduler",
        daemon=True,
    )
    thread.start()


def _currency_forecast_scheduler(_sleep=time.sleep, _max_loops: int | None = None) -> None:
    """Refresh H1 currency research off the request path after each completed bar."""
    from v6.forecast_api import refresh_currency_derived_forecast

    secret = os.getenv("V6_CURRENCY_REFRESH_SECRET", "").strip()
    if not secret:
        scheduler_state.update("currency_forecast", status="awaiting_credentials", reason="V6_CURRENCY_REFRESH_SECRET is not configured.", next_action="Configure the existing V6 currency refresh secret in Render.")
        logger.warning("Currency forecast scheduler not started: refresh secret missing")
        return
    _sleep(_scheduler_startup_delay_seconds())
    scheduler_state.update("currency_forecast", status="operational", reason=None)
    loops = 0
    while True:
        attempted = datetime.now(timezone.utc)
        scheduler_state.update("currency_forecast", status="synchronizing", reason=None, last_attempt_at=attempted.isoformat())
        try:
            with HEAVY.reserve(
                "currency-forecast-refresh-scheduler",
                DEFAULT_CURRENCY_REFRESH_MEMORY_ESTIMATE_MB,
            ):
                if currency_refresh_job.isolation_enabled():
                    result = currency_refresh_job.run_isolated("H1", 72)
                else:
                    result = refresh_currency_derived_forecast(secret, "H1", 72)
            if isinstance(result, dict):
                diagnostics = result.get("diagnostics") or {}
                timings = result.get("refresh_stage_timings_ms") or {}
                if not timings:
                    timings = diagnostics.get("refresh_stage_timings_ms") or {}
                logger.info(
                    "Scheduled currency forecast refresh status=%s reason=%s "
                    "forecast_preserved=%s issued_at=%s market_fetch_ms=%s "
                    "fit_ms=%s total_ms=%s",
                    result.get("status", "unknown"),
                    str(result.get("reason") or diagnostics.get("reason") or "")[:160],
                    result.get("forecast_preserved", False),
                    result.get("issued_at"),
                    timings.get("market_data_fetch_ms"),
                    timings.get("model_fit_and_validation_ms"),
                    timings.get("total_refresh_ms"),
                )
            else:
                scheduler_state.update("currency_forecast", status="degraded", reason="non_object_refresh_response")
                logger.warning("Scheduled currency forecast refresh returned a non-object response")
            if isinstance(result, dict) and result.get("status") in {"refreshed", "available", "success", "unchanged", "cached", "already_current"}:
                scheduler_state.update("currency_forecast", status="operational", reason=None, last_success_at=datetime.now(timezone.utc).isoformat(), last_result=result.get("status"))
            elif isinstance(result, dict):
                scheduler_state.update("currency_forecast", status="awaiting_data" if result.get("status") in {"warming", "awaiting_data"} else "degraded", reason=str(result.get("reason") or result.get("status") or "refresh_not_confirmed")[:200], last_result=result.get("status"))
        except HeavyGateRejected as rejection:
            reason = f"heavy_gate_{rejection.payload.get('status', 'rejected')}"
            scheduler_state.update("currency_forecast", status="degraded", reason=reason, last_result="deferred")
            logger.warning("Scheduled currency forecast refresh deferred: %s", reason)
        except Exception as exc:
            scheduler_state.update("currency_forecast", status="degraded", reason=f"refresh_error:{type(exc).__name__}", last_result="error")
            logger.exception("Scheduled currency forecast refresh failed")
        now = datetime.now(timezone.utc)
        next_run = now.replace(minute=2, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(hours=1)
        scheduler_state.update("currency_forecast", next_run_at=next_run.isoformat(), last_heartbeat_at=now.isoformat())
        loops += 1
        if _max_loops is not None and loops >= _max_loops:
            return
        _sleep(max(1.0, (next_run - now).total_seconds()))


def _start_currency_forecast_scheduler() -> None:
    global _currency_scheduler_started
    with _currency_scheduler_lock:
        if _currency_scheduler_started:
            return
        _currency_scheduler_started = True
    thread = threading.Thread(
        target=_currency_forecast_scheduler,
        name="v6-currency-forecast-scheduler",
        daemon=True,
    )
    thread.start()


app = FastAPI(
    title="EUR/USD Distribution Forecaster v6",
    version="6.0.0-dev",
    description=(
        "v6 research/staging API. Timestamped forecast paths and trade-plan "
        "candidates are research outputs; broker execution is not enabled."
    ),
)

app.include_router(forecast_router)
app.include_router(forecast_path_router)
app.include_router(chart_analysis_router)
app.include_router(adaptive_accuracy_router)
app.include_router(intelligence_router)
app.include_router(aire_readonly_router)
app.include_router(macro_live_router)
app.include_router(arima_jobs_router)
app.include_router(ops_router)
app.include_router(synthetic_fx_router)
app.include_router(live_twelvedata_router)

# Registered before CORS so CORS remains the outer middleware and its headers
# are preserved on 503 admission-control responses.
app.add_middleware(HeavyRouteGateMiddleware)

async def _profile_forecast_path_after_response(existing_background=None):
    """Sample RSS after the response is sent, then after an explicit collection."""
    if existing_background is not None:
        await existing_background()
    await asyncio.sleep(2)
    _log_v6_memory_profile("forecast_path_after_response_2s_pre_gc")
    collected = gc.collect()
    record = {
        "stage": "forecast_path_after_gc",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "rss_mb": rss_mb(),
        "gc_collected": collected,
        "trading_enabled": False,
    }
    logger.info("v6_forecast_path_profile %s", json.dumps(record, sort_keys=True))


if _MEM_PROFILE_ENABLED:
    @app.middleware("http")
    async def _v6_memory_profile_middleware(request, call_next):
        response = await call_next(request)
        stage_by_path = {
            "/v6/forecast-path": "after_first_forecast",
            "/v6/adaptive-accuracy": "after_one_validation",
        }
        stage = stage_by_path.get(request.url.path)
        if stage:
            _log_v6_memory_profile_once(stage)
        if request.url.path == "/v6/forecast-path":
            response.background = BackgroundTask(_profile_forecast_path_after_response, response.background)
        return response


@app.on_event("startup")
def start_background_currency_scheduler() -> None:
    logger.info(boot_log_line())
    _log_v6_memory_profile("module_import_done")
    _start_currency_forecast_scheduler()
    _start_aire_reflection_scheduler()
    _start_forecast_arena_scheduler()
    start_capture_service()
    start_bybit_stream()
    _log_v6_memory_profile("startup_done")


@app.on_event("shutdown")
def stop_background_synthetic_capture() -> None:
    stop_bybit_stream()
    stop_capture_service()


origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or [],
    allow_credentials=bool(origins and "*" not in origins),
    allow_methods=["GET"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {
        "service": "EUR/USD Distribution Forecaster",
        "version": app.version,
        "environment": "staging",
        "mode": "research_only",
        "trading_enabled": False,
        "message": "v6 staging API is running.",
    }

@app.api_route("/health", methods=["GET", "HEAD"])
def health():
    return {
        "status": "ok",
        "service": "eurusd-v6",
        "version": app.version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

@app.get("/v6/status")
def status():
    return {
        "version": app.version,
        "environment": "staging",
        "mode": "research_only",
        "supported_timeframes": ["M15", "H1", "H4", "D1"],
        "market_data_provider": (
            "Twelve Data first when configured; Dukascopy historical M15/H1 fallback; "
            "Yahoo Finance best-effort fallback; certified BiQuote synthetic-cross H4/D1 fallback; "
            "persisted provider snapshot last resort"
        ),
        "market_data_fallback_order": [
            "Twelve Data (when configured)",
            "Dukascopy historical BID/ASK-derived midpoint candles for M15/H1; H4 is derived from H1",
            "Yahoo Finance best-effort fallback (D1 does not use Dukascopy)",
            "Certified BiQuote synthetic cross-route H4/D1 fallback only when direct provider data is unavailable or unready; never averaged with another source",
            "Persisted provider snapshot, explicitly marked stale",
        ],
        "market_data_sources": {
            "twelve_data": {
                "configured": bool(os.getenv("TWELVE_DATA_KEY", "").strip()),
                "role": "primary when configured",
                "supported_timeframes": ["M15", "H1", "D1"],
            },
            "dukascopy": {
                "adapter_enabled": True,
                "role": "historical fallback after Twelve Data; first available source when Twelve Data is not configured",
                "supported_timeframes": ["M15", "H1"],
                "historical_only": True,
                "realtime_stream": False,
                "bid_ask_available": True,
                "price_component": "midpoint_from_bid_ask",
                "spread_measure": "ask_minus_bid",
                "derived_timeframes": {"H4": "aggregated from completed H1 candles"},
            },
            "biquote_synthetic_cross": {
                "configured": os.getenv("V6_SYNTHETIC_STREAM_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"},
                "role": "quality-certified derived fallback for H4 and D1; direct providers remain preferred",
                "supported_timeframes": ["H4", "D1"],
                "routes": {
                    "GBP": "EUR/GBP × GBP/USD",
                    "JPY": "EUR/JPY ÷ USD/JPY",
                    "CHF": "EUR/CHF ÷ USD/CHF",
                },
                "price_semantics": "midpoint of causally reconstructed bid/ask cross quotes aggregated into OHLC",
                "d1_session_boundary": "UTC calendar day; not verified against every broker New York-close D1 candle",
                "source_independence_status": "not_verified_by_route_diversity",
                "route_independence_note": "All three reconstructed routes share the same BiQuote upstream feed; they are not independent provider confirmations.",
                "direct_eurusd_reference_used": False,
            },
            "yahoo_finance": {
                "configured": True,
                "role": "best-effort research fallback after Dukascopy for M15/H1; fallback for D1",
                "supported_timeframes": ["M15", "H1", "D1"],
                "availability": "best_effort",
            },
            "persisted_provider_snapshot": {
                "role": "last-resort outage fallback",
                "freshness": "stale_persisted; must not be represented as live",
            },
        },
        "forecast_models_enabled": True,
        "chart_analysis": {
            "enabled": True,
            "endpoint": "/v6/chart-analysis",
            "schema_version": "1.0",
            "supported_timeframes": ["M15", "H1", "H4", "D1"],
            "history_limit": 2000,
            "features": [
                "OHLC candles and provenance",
                "SMA EMA WMA RSI MACD ADX DI Stochastic CCI ATR",
                "Bollinger Keltner Donchian Ichimoku Parabolic SAR",
                "confirmed swing points, BOS/CHoCH and ATR-clustered support resistance",
                "Fibonacci retracements and extensions",
                "previous completed candle pivot levels",
                "conditional VWAP and volume profile only when provider volume exists",
            ],
            "signal_role": "descriptive_chart_context_not_a_calibrated_directional_vote",
        },
        "forecast_arena_enabled": True,
        "aire_architecture_registered": True,
        "aire_runtime_enabled": True,
        "aire_scheduler": "render_process_daily_reflection",
        "aire_scheduler_state": _aire_scheduler_snapshot()["status"],
        "aire_scheduler_configuration_source": "V6 Render staging process; daily 02:30 UTC while awake with catch-up on the next instance wake",
        "aire_scheduler_details": _aire_scheduler_snapshot(),
        "currency_forecast_scheduler": scheduler_state.snapshot("currency_forecast"),
        "forecast_arena_scheduler": _forecast_arena_scheduler_snapshot(),
        "synthetic_fx_capture": _safe_synthetic_capture_status(
            get_synthetic_capture_service().status()
        ),
        "bybit_kline_stream": get_bybit_stream_service().status(),
        "process": {
            "started_at_utc": PROCESS_STARTED_AT.isoformat(),
            "uptime_seconds": round(uptime_seconds(), 1),
            "rss_mb": None if rss_mb() is None else round(rss_mb(), 1),
            "memory_limit_mb": round(memory_limit()[0], 1),
        },
        "heavy_work": HEAVY.snapshot(),
        "flags_note": "Enabled flags describe configuration; observed scheduler and process state are reported separately.",
        "aire_reflection_enabled": True,
        "stacked_intelligence_enabled": True,
        "intelligence_memory": "supabase_persistent_snapshots",
        "focus_engine_enabled": True,
        "forecast_arena_horizon_hours": 72,
        "forecast_arena_refresh_hours": 6,
        "forecast_arena_review_days": 28,
        "forecast_arena_models": [spec.model_id for spec in MODEL_SPECS],
        "calendar_verified": False,
        "mt5_execution_enabled": False,
        "live_trading_enabled": False,
        "demo_risk_limit_pct": 0.5,
    }

@app.get("/v6/aire/architecture")
def aire_architecture():
    """Expose the registered system architecture without running models."""
    return {
        "service": "EUR/USD AIRE",
        "architecture_version": AIRE_VERSION,
        "status": "architecture_registered_render_process_scheduler_managed",
        "scheduler_control_plane": "Render V6 staging process",
        "forecast_arena_scheduler_state": _forecast_arena_scheduler_snapshot()["status"],
        "forecast_arena_scheduler_details": _forecast_arena_scheduler_snapshot(),
        "forecast_arena_scheduler_cadence": "Every six hours at UTC boundaries while awake; catches up on the next Render Free instance wake.",
        "scheduler_state": _aire_scheduler_snapshot()["status"],
        "scheduler_status": _aire_scheduler_snapshot()["status"],
        "scheduler_reason": _aire_scheduler_snapshot()["reason"],
        "scheduler_next_action": _aire_scheduler_snapshot()["next_action"],
        "scheduler_last_attempt_at": _aire_scheduler_snapshot()["last_attempt_at"],
        "scheduler_last_success_at": _aire_scheduler_snapshot()["last_success_at"],
        "scheduler_last_reflection_generated_at": _aire_scheduler_snapshot()["last_reflection_generated_at"],
        "scheduler_next_run_at": _aire_scheduler_snapshot()["next_run_at"],
        "scheduler_cadence": "Daily at 02:30 UTC while awake; catches up on the next Render Free instance wake.",
        "reflection_mode": "read_only",
        "automatic_model_promotion": False,
        "trading_enabled": False,
        "cadence": {
            "forecast_refresh_hours": 6,
            "settlement_horizon_hours": 72,
            "reflection_hours": 24,
            "model_review_days": 28,
        },
        "systems": [
            {
                "model_id": spec.model_id,
                "role": spec.role,
                "enabled": spec.enabled,
                "consumes_matured_evidence": spec.consumes_matured_evidence,
                "description": spec.description,
            }
            for spec in MODEL_SPECS
        ],
        "layers": [
            "data_acquisition_and_provenance", "persistent_intelligence_memory",
            "market_context_and_features", "independent_forecast_compute",
            "forecast_fusion", "aire_reflection_and_evaluation", "intelligence_focus_engine",
        ],
        "governance": {
            "independent_model_failure_isolation": True,
            "reflection_can_mutate_production": False,
            "promotion_requires_validation_and_approval": True,
        },
    }


@app.get("/v6/market-snapshot")
def market_snapshot(
    timeframe: str | None = Query(None, description="Optional single timeframe: M15, H1, H4 or D1"),
):
    """Fetch one requested timeframe, or all timeframes when omitted."""
    requested = ("M15", "H1", "H4", "D1") if timeframe is None else (timeframe.strip().upper(),)
    if any(value not in {"M15", "H1", "H4", "D1"} for value in requested):
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        result = fetch_market_snapshot(requested)
    except Exception as exc:
        logger.exception("Unexpected market snapshot failure")
        raise HTTPException(
            status_code=502,
            detail=f"Market snapshot failed: {type(exc).__name__}",
        ) from exc

    states = {
        timeframe: item.get("status", "unknown")
        for timeframe, item in result.get("timeframes", {}).items()
    }
    result["overall_status"] = (
        "market_closed" if states and all(v == "market_closed" for v in states.values())
        else "ready" if states and all(v == "ready" for v in states.values())
        else "partial_or_unavailable"
    )
    result["trading_enabled"] = False
    return result

@app.get("/v6/market-quality")
def market_quality():
    """Return compact per-timeframe diagnostics without candle arrays.

    This endpoint is intended for quick health review and sharing; it still
    fetches fresh provider data and does not cache or certify trading readiness.
    """
    try:
        result = fetch_market_snapshot(("M15", "H1", "H4", "D1"), include_candles=False)
    except Exception as exc:
        logger.exception("Unexpected market quality failure")
        raise HTTPException(
            status_code=502,
            detail=f"Market quality check failed: {type(exc).__name__}",
        ) from exc

    summary = {}
    for timeframe, item in result.get("timeframes", {}).items():
        metadata = item.get("metadata") or {}
        quality = metadata.get("quality") or {}
        # H4 includes its H1 source-quality report; retain the key diagnostic
        # fields without returning any candle arrays.
        summary[timeframe] = {
            "status": item.get("status", "unknown"),
            "source": quality.get("source", metadata.get("source", "unknown")),
            "candle_count": quality.get("candle_count"),
            "last_candle_close_utc": quality.get("last_candle_close_utc"),
            "age_seconds": quality.get("age_seconds"),
            "stale": quality.get("stale"),
            "market_session_status": quality.get("market_session_status"),
            "session_closed_candle_count": quality.get("session_closed_candle_count"),
            "source_fetched_at_utc": metadata.get("source_fetched_at_utc"),
            "provider_cache_status": metadata.get("provider_cache_status"),
            "provider_cache_age_seconds": metadata.get("provider_cache_age_seconds"),
            "provider_api_credits_used": metadata.get("provider_api_credits_used"),
            "provider_api_credits_left": metadata.get("provider_api_credits_left"),
            "persistent_snapshot_id": metadata.get("persistent_snapshot_id"),
            "persistent_snapshot_provider_family": metadata.get("persistent_snapshot_provider_family"),
            "market_data_cache_status": metadata.get("market_data_cache_status"),
            "market_data_cache_age_seconds": metadata.get("market_data_cache_age_seconds"),
            "stale_cache_fallback": metadata.get("stale_cache_fallback"),
            "source_cache_fallback": quality.get("source_cache_fallback"),
            "missing_interval_count": quality.get("missing_interval_count"),
            "missing_interval_interpretation": quality.get("missing_interval_interpretation"),
            "duplicate_count": quality.get("duplicate_count"),
            "invalid_count": quality.get("invalid_count"),
            "ready": quality.get("ready"),
            "reasons": quality.get("reasons", []),
            "session_boundary": quality.get("session_boundary"),
            "broker_alignment_verified": quality.get("broker_alignment_verified"),
            "base_quality": quality.get("base_quality"),
            "error": item.get("error"),
            "limitations": metadata.get("limitations", []),
        }

    statuses = [v["status"] for v in summary.values()]
    return {
        "service": "eurusd-v6",
        "version": app.version,
        "retrieved_at_utc": result.get("retrieved_at_utc"),
        "cache": result.get("cache"),
        "symbol": result.get("symbol"),
        "source": result.get("source"),
        "overall_status": (
            "market_closed" if statuses and all(s == "market_closed" for s in statuses)
            else "ready" if statuses and all(s == "ready" for s in statuses)
            else "partial_or_unavailable"
        ),
        "trading_enabled": False,
        "timeframes": summary,
    }


@app.get("/v6/market-snapshot-lite")
def market_snapshot_lite(
    timeframes: str = Query("M15,H1,H4,D1", description="Comma-separated: M15,H1,H4,D1"),
    limit: int = Query(100, ge=1, le=500, description="Candles per timeframe, maximum 500"),
):
    """Mobile-friendly snapshot: selected timeframes and bounded candle arrays."""
    requested = tuple(dict.fromkeys(
        part.strip().upper() for part in timeframes.split(",") if part.strip()
    ))
    allowed = {"M15", "H1", "H4", "D1"}
    if not requested or any(tf not in allowed for tf in requested):
        raise HTTPException(status_code=400, detail="Use one or more timeframes from M15,H1,H4,D1")

    try:
        result = fetch_market_snapshot(requested, include_candles=True)
    except Exception as exc:
        logger.exception("Unexpected compact market snapshot failure")
        raise HTTPException(
            status_code=502,
            detail=f"Market snapshot failed: {type(exc).__name__}",
        ) from exc

    for timeframe, item in result.get("timeframes", {}).items():
        candles = item.get("candles") or []
        item["candles_total_returnable"] = len(candles)
        item["candles_limit"] = limit
        item["candles"] = candles[-limit:]

    statuses = [item.get("status", "unknown") for item in result.get("timeframes", {}).values()]
    result["overall_status"] = (
        "market_closed" if statuses and all(status == "market_closed" for status in statuses)
        else "ready" if statuses and all(status == "ready" for status in statuses)
        else "partial_or_unavailable"
    )
    result["trading_enabled"] = False
    result["response_mode"] = "compact"
    result["note"] = "Candle arrays are capped per timeframe for mobile viewing; research data only."
    return result


@app.get("/v6/research/mathematical-benchmarks")
def mathematical_benchmarks(
    minimum_training_candles: int = Query(1200, ge=800, le=4000),
    max_origins: int = Query(400, ge=30, le=500),
    origin_step_bars: int = Query(6, ge=1, le=72),
    max_garch_origins: int = Query(2, ge=1, le=4),
    include_garch: bool = Query(False),
    release_final_holdout: bool = Query(False),
):
    """Research-only 72-completed-H1-bar point, probability and volatility benchmark."""
    from v6.mathematical_benchmarks import evaluate_mathematical_benchmarks
    try:
        candles, metadata = fetch_timeframe(
            "H1", minimum_candles=minimum_training_candles + 72 + 2
        )
        quality = metadata.get("quality") or {}
        if quality.get("ready") is False or quality.get("stale") is True:
            raise ValueError("market_data_quality_gate_failed")
        result = evaluate_mathematical_benchmarks(
            candles, timeframe="H1", horizon_bars=72,
            minimum_training_candles=minimum_training_candles,
            max_origins=max_origins, origin_step_bars=origin_step_bars,
            max_garch_origins=max_garch_origins,
            include_garch=include_garch,
            release_final_holdout=release_final_holdout,
        )
        result["data"] = {
            "source": metadata.get("source"),
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "quality": quality,
            "candle_count": int(len(candles)),
            "last_completed_candle_close_utc": quality.get("last_candle_close_utc"),
        }
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "mathematical_benchmark_unavailable",
            "reason": str(exc),
            "trading_enabled": False,
        }) from exc
    except Exception as exc:
        logger.exception("Mathematical benchmark evaluation failed")
        raise HTTPException(
            status_code=502,
            detail=f"Mathematical benchmark failed: {type(exc).__name__}",
        ) from exc


@app.get("/v6/research/arima-backtest")
def arima_backtest(
    horizons: str = Query("24,72", description="Comma-separated H1 horizons in bars; up to three values"),
    max_origins: int = Query(3, ge=2, le=6, description="Non-overlapping test origins per horizon"),
):
    """Run an opt-in, multi-horizon ARIMA vs random-walk walk-forward study."""
    from v6.market_data import fetch_timeframe
    from v6.research_models import backtest_arima_multiple_horizons

    try:
        requested_horizons = tuple(dict.fromkeys(
            int(part.strip()) for part in horizons.split(",") if part.strip()
        ))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Horizons must be comma-separated integers") from exc
    if not requested_horizons or len(requested_horizons) > 3 or any(
        horizon < 1 or horizon > 720 for horizon in requested_horizons
    ):
        raise HTTPException(
            status_code=400,
            detail="Provide one to three H1 horizons between 1 and 720 bars",
        )

    try:
        candles, metadata = fetch_timeframe("H1", minimum_candles=600)
        prices = candles["close"].to_numpy(dtype=float)
        result = backtest_arima_multiple_horizons(
            prices,
            horizons_bars=requested_horizons,
            max_origins=max_origins,
            min_train=600,
        )
        return {
            "service": "eurusd-v6",
            "research_only": True,
            "trading_enabled": False,
            "symbol": "EURUSD=X",
            "timeframe": "H1",
            "source": metadata.get("source"),
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "data_quality": metadata.get("quality"),
            "available_candles": int(len(prices)),
            "result": result,
        }
    except Exception as exc:
        logger.exception("ARIMA rolling-origin research failed")
        raise HTTPException(
            status_code=502,
            detail=f"ARIMA research failed: {type(exc).__name__}",
        ) from exc


def _persist_provider_evidence(result: dict[str, Any]) -> float:
    """Persist provider snapshots concurrently under a strict total deadline."""
    started = time.perf_counter()
    try:
        from v6.intelligence.data_fabric import build_provider_data_snapshots, snapshot_payload
        from v6.intelligence.store import IntelligenceStore

        snapshot_build_started = time.perf_counter()
        snapshots = build_provider_data_snapshots(result)
        snapshot_build_ms = (time.perf_counter() - snapshot_build_started) * 1000.0
        store_init_started = time.perf_counter()
        memory = IntelligenceStore(
            request_timeout=PROVIDER_PERSISTENCE_REQUEST_TIMEOUT_SECONDS
        )
        store_initialization_ms = (time.perf_counter() - store_init_started) * 1000.0
    except Exception as exc:
        logger.exception("Provider evidence memory persistence unavailable")
        result["intelligence_memory_status"] = "unavailable"
        result["intelligence_memory_error"] = type(exc).__name__
        return (time.perf_counter() - started) * 1000.0

    result["_intelligence_snapshot_ids"] = []
    expected_provider_count = len(
        result.get("configured_providers") or (result.get("providers") or {})
    )
    if not snapshots:
        result["intelligence_memory_status"] = "no_provider_observations"
        result["intelligence_memory_detail"] = {
            "providers": {},
            "expected_providers": expected_provider_count,
            "snapshot_build_ms": round(snapshot_build_ms, 1),
            "store_initialization_ms": round(store_initialization_ms, 1),
            "persistence_wait_ms": 0.0,
            "total_persistence_ms": round((time.perf_counter() - started) * 1000.0, 1),
        }
        return (time.perf_counter() - started) * 1000.0

    def persist_one(name: str, snapshot: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        try:
            saved = memory.save_snapshot(snapshot_payload(snapshot))
            state = "persisted" if saved else "already_present_or_not_confirmed"
            return name, {"snapshot_id": snapshot.snapshot_id, "status": state}
        except Exception as exc:
            return name, {
                "snapshot_id": snapshot.snapshot_id,
                "status": "failed",
                "error": type(exc).__name__,
            }

    # All observed providers are submitted together. With a short per-request
    # network timeout, this avoids serial two-provider batches extending the
    # foreground endpoint by 20–35 seconds on Supabase latency spikes.
    pool = ThreadPoolExecutor(
        max_workers=min(6, len(snapshots)),
        thread_name_prefix="provider-persist",
    )
    futures = {
        pool.submit(persist_one, name, snapshot): name
        for name, snapshot in snapshots.items()
    }
    # The deadline starts at function entry, not after snapshot building
    # and store initialization. Those setup costs consumed 1.8s in the first
    # live staging run and must not be added on top of the advertised cap.
    remaining_wait_seconds = max(
        0.0,
        PROVIDER_PERSISTENCE_TIMEOUT_SECONDS - (time.perf_counter() - started),
    )
    wait_started = time.perf_counter()
    done, pending = wait(
        list(futures),
        timeout=remaining_wait_seconds,
    )
    persistence_wait_ms = (time.perf_counter() - wait_started) * 1000.0
    detail: dict[str, dict[str, Any]] = {}
    snapshot_by_name = snapshots

    for future in done:
        name = futures[future]
        try:
            _, outcome = future.result()
        except Exception as exc:
            outcome = {
                "snapshot_id": snapshot_by_name[name].snapshot_id,
                "status": "failed",
                "error": type(exc).__name__,
            }
        detail[name] = outcome
        if outcome["status"] in {"persisted", "already_present_or_not_confirmed"}:
            result["_intelligence_snapshot_ids"].append(outcome["snapshot_id"])

    for future in pending:
        name = futures[future]
        cancelled = future.cancel()
        detail[name] = {
            "snapshot_id": snapshot_by_name[name].snapshot_id,
            "status": "timeout" if cancelled else "pending",
            "error": "provider_snapshot_persistence_deadline_exceeded",
            "deadline_seconds": PROVIDER_PERSISTENCE_TIMEOUT_SECONDS,
        }

        if not cancelled:
            def log_late_completion(completed, provider_name=name):
                try:
                    _, outcome = completed.result()
                    logger.info(
                        "v6_provider_snapshot_persistence_late_complete "
                        "provider=%s snapshot_id=%s status=%s",
                        provider_name,
                        outcome.get("snapshot_id"),
                        outcome.get("status"),
                    )
                except Exception:
                    logger.exception(
                        "Late provider snapshot persistence failed provider=%s",
                        provider_name,
                    )
            future.add_done_callback(log_late_completion)

    # Running requests have their own bounded connect/read timeout and are
    # allowed to finish safely; the API request itself never waits beyond the
    # total persistence deadline. Snapshot writes are idempotent.
    pool.shutdown(wait=False, cancel_futures=True)

    failed = sum(item["status"] in {"failed", "timeout"} for item in detail.values())
    pending_count = sum(item["status"] == "pending" for item in detail.values())
    saved = sum(item["status"] == "persisted" for item in detail.values())
    overall = (
        "unavailable" if failed == len(detail)
        else "partial" if failed or pending_count
        else "persisted" if saved == len(detail)
        else "already_present_or_not_confirmed"
    )
    result["intelligence_memory_status"] = overall
    result["intelligence_memory_detail"] = {
        "providers": detail,
        "observed_provider_count": len(detail),
        "expected_providers": expected_provider_count,
        "partial_observations": (
            len(detail) < expected_provider_count or bool(failed) or bool(pending_count)
        ),
        "request_timeout_seconds": PROVIDER_PERSISTENCE_REQUEST_TIMEOUT_SECONDS,
        "persistence_deadline_seconds": PROVIDER_PERSISTENCE_TIMEOUT_SECONDS,
        "snapshot_build_ms": round(snapshot_build_ms, 1),
        "store_initialization_ms": round(store_initialization_ms, 1),
        "persistence_wait_ms": round(persistence_wait_ms, 1),
        "total_persistence_ms": round((time.perf_counter() - started) * 1000.0, 1),
        "pending_provider_count": pending_count,
        "persistence_mode": "bounded_parallel_provider_snapshots",
    }
    return (time.perf_counter() - started) * 1000.0


@app.get("/v6/provider-evidence")
def provider_evidence(
    timeframe: str = Query("M15", description="M15, H1 or D1"),
):
    """Compare independent EUR/USD research-feed observations; no trading signal."""
    request_started = time.perf_counter()
    requested = timeframe.strip().upper()
    if requested not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        fetch_started = time.perf_counter()
        result = fetch_provider_evidence(requested)
        fetch_ms = (time.perf_counter() - fetch_started) * 1000.0
        # Persist BiQuote-derived observations for V6's internal research
        # archive, but do not turn the backend into a public raw-feed endpoint.
        # Its terms allow use inside our product and derived analytics, not
        # redistribution of its raw OHLC/tick feed.
        persistence_ms = _persist_provider_evidence(result)
        redact_biquote_raw_observations(result)
        result.pop("_source_snapshots", None)
        result["timings_ms"] = {
            "provider_fetch_ms": round(fetch_ms, 1),
            "comparison_ms": result.get("comparison_duration_ms"),
            "persistence_ms": round(persistence_ms, 1),
            "provider_requests": {
                name: timing.get("request_duration_ms")
                for name, timing in (result.get("provider_fetch_timings") or {}).items()
            },
        }
        total_ms = (time.perf_counter() - request_started) * 1000.0
        logger.info(
            "v6_provider_evidence_complete timeframe=%s total_ms=%.1f fetch_ms=%.1f comparison_ms=%.1f persistence_ms=%.1f "
            "retrieval_state=%s comparison_status=%s matched_candles=%s twelve_status=%s twelve_count=%s "
            "twelve_error=%s biquote_status=%s biquote_count=%s biquote_error=%s "
            "dukascopy_status=%s dukascopy_count=%s dukascopy_error=%s "
            "alpha_status=%s alpha_count=%s alpha_error=%s "
            "yahoo_status=%s yahoo_count=%s yahoo_error=%s "
            "provider_request_ms=%s memory_status=%s",
            requested, total_ms, fetch_ms,
            result.get("comparison_duration_ms") or 0.0,
            persistence_ms, result.get("retrieval_state"),
            result.get("comparison", {}).get("status"),
            result.get("comparison", {}).get("matched_candles"),
            result.get("providers", {}).get("Twelve Data", {}).get("status"),
            result.get("providers", {}).get("Twelve Data", {}).get("observations_returned"),
            result.get("providers", {}).get("Twelve Data", {}).get("error"),
            result.get("providers", {}).get("BiQuote", {}).get("status"),
            result.get("providers", {}).get("BiQuote", {}).get("total_observations"),
            result.get("providers", {}).get("BiQuote", {}).get("error"),
            result.get("providers", {}).get("Dukascopy", {}).get("status"),
            result.get("providers", {}).get("Dukascopy", {}).get("total_observations"),
            result.get("providers", {}).get("Dukascopy", {}).get("error"),
            result.get("providers", {}).get("Alpha Vantage", {}).get("status"),
            result.get("providers", {}).get("Alpha Vantage", {}).get("total_observations"),
            result.get("providers", {}).get("Alpha Vantage", {}).get("error"),
            result.get("providers", {}).get("Yahoo Finance", {}).get("status"),
            result.get("providers", {}).get("Yahoo Finance", {}).get("observations_returned"),
            result.get("providers", {}).get("Yahoo Finance", {}).get("error"),
            {
                name: timing.get("request_duration_ms")
                for name, timing in (result.get("provider_fetch_timings") or {}).items()
            },
            result.get("intelligence_memory_status"),
        )
        return result
    except Exception as exc:
        logger.exception("Unexpected provider evidence failure")
        raise HTTPException(
            status_code=502,
            detail=f"Provider evidence failed: {type(exc).__name__}",
        ) from exc