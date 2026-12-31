"""Forecast API routes for the v6 research service."""
from __future__ import annotations

import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime, time as _dt_time, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Header, HTTPException, Query
from fastapi.responses import JSONResponse

from .market_cache import fetch_timeframe
from .bybit_market_data import fetch_candles as fetch_bybit_candles
from .data_quality import interval_delta, normalise_candles, resample_completed
from .twelvedata import fetch_candles as fetch_twelvedata_candles
from .probabilistic_forecast import ForecastModelError, build_forecast, fit_adaptive
from .outcome_probabilities import outcome_probabilities
from .walk_forward import walk_forward_validation
from .outcome_backtest import walk_forward_outcome_validation
from .research_models import backtest_arima_rolling_origin, backtest_msm_rolling_origin

logger = logging.getLogger("eurusd_v6.forecast")
router = APIRouter()


@router.get("/v6/chart-candles")
def chart_candles(
    provider: str = Query("twelve_data"),
    timeframe: str = Query("H1"),
    limit: int = Query(300, ge=1, le=1000),
):
    """Return one explicitly selected provider's candles without hidden fallback mixing."""
    selected_provider = provider.strip().lower()
    tf = timeframe.strip().upper()
    if selected_provider not in {"twelve_data", "bybit"}:
        raise HTTPException(status_code=400, detail="Use provider=twelve_data or provider=bybit")
    if selected_provider == "bybit":
        try:
            result = fetch_bybit_candles(tf, limit=limit)
            from .bybit_stream import get_bybit_stream_service
            stream = get_bybit_stream_service().snapshot(tf)
            result["rest_candle_count"] = result.get("candle_count", 0)
            result["stream"] = {
                "status": stream.get("status"),
                "enabled": stream.get("enabled"),
                "connected": stream.get("connected"),
                "stream_fresh": stream.get("stream_fresh"),
                "latest_event_received_age_seconds": stream.get("latest_event_received_age_seconds"),
                "latest_source_event_age_seconds": stream.get("latest_source_event_age_seconds"),
                "last_message_at_utc": stream.get("last_message_at_utc"),
                "last_error": stream.get("last_error"),
                "merge_policy": "merge only fresh Bybit WebSocket events; REST history remains the historical backfill",
            }
            if stream.get("stream_fresh") and stream.get("candles"):
                merged = {
                    int(item["start_ms"]): dict(item)
                    for item in (result.get("candles") or [])
                    if item.get("start_ms") is not None
                }
                rest_server_ms = int(result.get("source_server_time_ms") or 0)
                for item in stream["candles"]:
                    start_ms = int(item["start_ms"])
                    existing = merged.get(start_ms)
                    stream_server_ms = int(item.get("server_timestamp_ms") or item.get("event_timestamp_ms") or 0)
                    # A WebSocket confirmation is authoritative for candle
                    # completion. Otherwise only replace same-bucket REST data
                    # when the stream event is at least as recent as the REST response.
                    if existing is None or item.get("is_complete") or stream_server_ms >= rest_server_ms:
                        merged[start_ms] = dict(item)
                merged_rows = sorted(merged.values(), key=lambda item: int(item["start_ms"]))[-limit:]
                result["candles"] = merged_rows
                result["latest_candle"] = merged_rows[-1] if merged_rows else None
                result["forming_candle"] = next(
                    (item for item in reversed(merged_rows) if item.get("is_forming")),
                    None,
                )
                result["latest_candle_is_forming"] = bool(
                    merged_rows and merged_rows[-1].get("is_forming")
                )
                result["candle_count"] = sum(
                    bool(item.get("is_complete")) for item in merged_rows
                )
                result["stream"]["merged"] = True
            else:
                result["stream"]["merged"] = False
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("Bybit chart candle request failed: %s", type(exc).__name__)
            raise HTTPException(status_code=502, detail=f"Bybit chart data unavailable: {type(exc).__name__}") from exc

    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Twelve Data chart supports M15, H1, H4 and D1")
    source_tf = "H1" if tf == "H4" else tf
    outputsize = min(5000, limit * (4 if tf == "H4" else 1) + 4)
    try:
        # This is intentionally not market_cache.fetch_timeframe(): the latter
        # arbitrates among providers, while a user-selected chart source must
        # return the selected provider or an explicit error.
        raw = fetch_twelvedata_candles(source_tf, outputsize=outputsize, allow_stale=False)
        now = pd.Timestamp.now(tz="UTC")
        source_fetched_at = raw.attrs.get("source_fetched_at_utc") or raw.attrs.get("retrieved_at_utc")
        source_cache_status = raw.attrs.get("cache_status", "unknown")
        source_cache_age = raw.attrs.get("cache_age_seconds")
        completed_source, source_quality = normalise_candles(
            raw, source_tf, "Twelve Data", now=now, minimum_candles=1,
        )
        if tf == "H4":
            derived = resample_completed(completed_source, "H1", "H4", now=now)
            candles, quality = normalise_candles(
                derived, "H4", "Twelve Data H1-to-H4 aggregation",
                now=now, minimum_candles=1,
            )
        else:
            candles, quality = completed_source, source_quality
        if candles.empty:
            raise ValueError("Twelve Data returned no valid completed candles")
        rows = [
            {
                "time": stamp.isoformat(), "open": float(row["open"]),
                "high": float(row["high"]), "low": float(row["low"]),
                "close": float(row["close"]), "is_forming": False, "is_complete": True,
            }
            for stamp, row in candles.tail(limit).iterrows()
        ]
        forming = None
        if tf != "H4" and not raw.empty:
            delta = interval_delta(tf)
            candidate_stamp = pd.Timestamp(raw.index[-1])
            candidate_stamp = (
                candidate_stamp.tz_localize("UTC")
                if candidate_stamp.tzinfo is None else candidate_stamp.tz_convert("UTC")
            )
            if candidate_stamp <= now and candidate_stamp + delta > now:
                candidate = raw.iloc[-1]
                source_columns = {str(column).strip().lower(): column for column in raw.columns}
                try:
                    values = {
                        name: float(candidate[source_columns[name]])
                        for name in ("open", "high", "low", "close")
                        if name in source_columns
                    }
                except (KeyError, TypeError, ValueError, OverflowError):
                    values = {}
                valid_forming = bool(
                    len(values) == 4
                    and all(np.isfinite(value) and value > 0 for value in values.values())
                    and values["high"] >= max(values["open"], values["close"], values["low"])
                    and values["low"] <= min(values["open"], values["close"], values["high"])
                )
                if valid_forming:
                    age_seconds = None
                    try:
                        fetched = pd.Timestamp(source_fetched_at)
                        fetched = fetched.tz_localize("UTC") if fetched.tzinfo is None else fetched.tz_convert("UTC")
                        age_seconds = max(0.0, (now - fetched).total_seconds())
                    except (TypeError, ValueError):
                        pass
                    forming = {
                        "time": candidate_stamp.isoformat(), **values,
                        "is_forming": True, "is_complete": False,
                        "provider_snapshot_age_seconds": age_seconds,
                        "observation_semantics": "provider REST snapshot of an unfinished OHLC interval; not a tick stream",
                    }
        return {
            "status": "available", "symbol": "EUR/USD", "provider": "Twelve Data",
            "provider_family": "twelve_data", "provider_instrument": "EUR/USD",
            "instrument_type": "OTC FX research price series", "timeframe": tf,
            "candles": rows + ([forming] if forming else []),
            "candle_count": len(rows), "latest_candle": forming or rows[-1],
            "latest_completed_candle": rows[-1], "forming_candle": forming,
            "latest_candle_is_forming": forming is not None,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_fetched_at_utc": source_fetched_at,
            "source_cache_status": source_cache_status,
            "source_cache_age_seconds": source_cache_age,
            "quality": quality.as_dict(),
            "source_semantics": {
                "price": "Twelve Data EUR/USD provider OHLC",
                "not_executable_broker_quote": True,
                "volume": "OTC FX volume unavailable or provider-specific; do not infer centralized traded volume",
                "forming_candle": "REST snapshot of the forming bar, not a continuous tick stream; local provider-snapshot age is reported, not a provider tick timestamp",
                "h4_method": "Aggregated locally from completed Twelve Data H1 candles only",
            },
            "cache": {"provider_cache_status": source_cache_status, "provider_cache_age_seconds": source_cache_age},
        }
    except Exception as exc:
        logger.warning("Twelve Data chart request failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail=f"Twelve Data chart data unavailable: {type(exc).__name__}") from exc


@router.get("/v6/chart-analysis")
def chart_analysis(
    provider: str = Query("twelve_data"),
    timeframe: str = Query("H1"),
    limit: int = Query(300, ge=1, le=1000),
):
    """Return causal indicators, confirmed structure and non-executable ATR study levels."""
    try:
        candles = chart_candles(provider=provider, timeframe=timeframe, limit=limit)
        from .chart_analysis import analyse_chart_candles
        return analyse_chart_candles(candles)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Chart analysis failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail=f"Chart analysis unavailable: {type(exc).__name__}") from exc


def _build_aire_model_run_rows(forecast_payload: dict) -> list[dict]:
    """Create one truthful telemetry row for every registered Arena model."""
    from .aire.registry import MODEL_SPECS

    try:
        issued = datetime.fromisoformat(str(forecast_payload.get("issued_at")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        issued = datetime.now(timezone.utc)
    rows = []
    for spec in MODEL_SPECS:
        collection = "supplementary_models" if spec.role == "supplementary" else "standalone_models"
        model = (forecast_payload.get(collection) or {}).get(spec.model_id)
        diagnostics = (model or {}).get("diagnostics") or {}
        runtime_ms = max(0.0, float(diagnostics.get("aire_runtime_ms", 0.0) or 0.0))
        if model is None:
            status, error_type, error_message = "failed", "ModelOutputMissing", "model_output_missing_from_forecast_payload"
        elif model.get("status") == "available":
            status, error_type, error_message = "succeeded", None, None
        else:
            status = "failed"
            error_type = "ModelExecutionTimeout" if diagnostics.get("execution_timed_out") else "ModelExecutionUnavailable"
            error_message = str(model.get("reason") or model.get("status") or "model_output_unavailable")[:500]
        def parse_time(value, fallback):
            try:
                return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            except (TypeError, ValueError):
                return fallback
        started = parse_time(diagnostics.get("aire_started_at_utc"), issued)
        completed = parse_time(diagnostics.get("aire_completed_at_utc"), issued + timedelta(milliseconds=runtime_ms))
        rows.append({
            "model_id": spec.model_id, "status": status,
            "started_at": started.isoformat(), "completed_at": completed.isoformat(),
            "duration_ms": runtime_ms, "forecast": model,
            "error_type": error_type, "error_message": error_message,
        })
    return rows


def _build_aire_model_health_rows(observed: dict) -> list[dict]:
    """Expose every registry entry with actionable, non-placeholder health state."""
    from .aire.registry import MODEL_SPECS

    observed_by_id = {item["model_id"]: item for item in (observed.get("models") or [])}
    dependencies = ["Forecast Arena model output", "Supabase aire_model_runs telemetry"]
    rows = []
    for spec in MODEL_SPECS:
        item = observed_by_id.get(spec.model_id)
        if item is None:
            rows.append({
                "model_id": spec.model_id, "role": spec.role, "description": spec.description,
                "health": "awaiting_data", "consecutive_failures": 0, "latest": None,
                "reason": "No persisted AIRE model-run record exists for this registered model yet.",
                "dependencies": dependencies, "last_successful_execution": None,
                "next_action": "Include this model in the next Arena telemetry batch and verify its persisted record.",
            })
            continue
        latest = item.get("latest") or {}
        health = item.get("health", "awaiting_data")
        row = dict(item)
        row.update({
            "role": spec.role, "description": spec.description,
            "reason": (
                latest.get("error_message") or latest.get("error_type") or "latest_model_execution_failed"
                if health in {"degraded", "failed"} else None
            ),
            "dependencies": dependencies,
            "last_successful_execution": item.get("last_successful_execution"),
            "next_action": (
                "Inspect the latest execution error and verify model inputs before the next staging run."
                if health in {"degraded", "failed"}
                else "Continue scheduled monitoring and score matured forecast outcomes."
            ),
        })
        rows.append(row)
    return rows


def _run_with_timeout(fetcher, timeframe: str, timeout_seconds: float = 20.0) -> dict:
    """Bound secondary provider work so it cannot hold the primary forecast cycle."""
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arena-provider-audit")
    future = pool.submit(fetcher, timeframe)
    try:
        result = future.result(timeout=max(0.05, float(timeout_seconds)))
        return result if isinstance(result, dict) else {"status": "degraded", "reason": "provider_comparison_invalid_response"}
    except FutureTimeoutError:
        future.cancel()
        return {"status": "degraded", "reason": f"provider_comparison_timeout_after_{timeout_seconds:g}_seconds"}
    except Exception as exc:
        return {"status": "degraded", "reason": f"provider_comparison_failed:{type(exc).__name__}"}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _require_arena_job_secret(value: Optional[str]) -> None:
    expected = os.getenv("V6_ARENA_CRON_SECRET", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="arena_job_secret_not_configured")
    if not value or not secrets.compare_digest(value, expected):
        raise HTTPException(status_code=401, detail="unauthorized_arena_job")


def _parse_horizons(horizons: Optional[str]):
    if not horizons:
        return None
    try:
        selected = [int(part.strip()) for part in horizons.split(",") if part.strip()]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="horizons must be comma-separated integers") from exc
    if not selected or any(h < 1 or h > 500 for h in selected):
        raise HTTPException(status_code=400, detail="horizons must contain integers from 1 to 500")
    return selected


@router.get("/v6/forecast")
def probabilistic_forecast(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizons: Optional[str] = Query(None, description="Comma-separated forecast bars; defaults vary by timeframe"),
):
    """Return an adaptive OU, drift or random-walk distribution."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=120)
        result = build_forecast(candles, tf, horizons=_parse_horizons(horizons))
        result["data"] = {
            "source": metadata.get("source"),
            "timeframe": tf,
            "candle_count": metadata.get("quality", {}).get("candle_count"),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "quality": metadata.get("quality"),
            "limitations": metadata.get("limitations", []),
        }
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "model_not_supported", "reason": str(exc),
            "forecast_available": False, "trading_enabled": False,
        }) from exc
    except Exception as exc:
        logger.exception("Probabilistic forecast failed")
        raise HTTPException(status_code=502, detail=f"Forecast data failure: {type(exc).__name__}") from exc


@router.get("/v6/research/currency-forecast")
def currency_derived_forecast(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(72, ge=1, le=240),
    fractional_features: bool = Query(
        False,
        description="Research challenger: add causal AFML fixed-width fractional-price features",
    ),
    rate_spread_ablation: bool = Query(
        False,
        description="Research challenger: compare cached US-euro yield spreads against the same model without them",
    ),
):
    """Serve the last persisted forecast; model fitting is performed by the scheduled worker."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        from .currency_store import load_currency_forecast
        cached = load_currency_forecast(
            timeframe=tf, horizon_bars=horizon_bars,
            fractional_features=fractional_features,
            rate_spread_ablation=rate_spread_ablation,
        )
        if cached is None:
            return {
                "status": "warming",
                "forecast_available": False,
                "reason": "no_persisted_forecast_yet; scheduled_refresh_must_complete",
                "timeframe": tf,
                "horizon_bars": horizon_bars,
                "trading_enabled": False,
            }
        issued_at = datetime.fromisoformat(
            str(cached["issued_at"]).replace("Z", "+00:00")
        )
        age_seconds = max(0.0, (datetime.now(timezone.utc) - issued_at).total_seconds())
        result = dict(cached.get("forecast") or {})
        result["issued_at"] = issued_at.isoformat()
        result["as_of"] = issued_at.isoformat()
        result["stale"] = age_seconds > 3900
        result["cache"] = {
            "status": "last_good_forecast",
            "age_seconds": round(age_seconds, 2),
            "candle_close_at": cached.get("candle_close_at"),
            "validation_summary_as_of": issued_at.isoformat(),
            "validation_summary": cached.get("validation_summary"),
            "served_from_persistent_cache": True,
        }
        result["trading_enabled"] = False
        return result
    except Exception as exc:
        logger.exception("Cached currency-derived forecast read failed")
        raise HTTPException(
            status_code=503,
            detail=f"Cached currency forecast unavailable: {type(exc).__name__}",
        ) from exc


@router.post("/v6/research/currency-forecast/refresh")
def refresh_currency_derived_forecast(
    x_v6_currency_refresh_secret: Optional[str] = Header(None),
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(72, ge=1, le=240),
):
    """Scheduled worker entry point: fetch, validate, refit and persist one forecast."""
    expected = os.getenv("V6_CURRENCY_REFRESH_SECRET", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="currency_refresh_secret_not_configured")
    if not x_v6_currency_refresh_secret or not secrets.compare_digest(
        x_v6_currency_refresh_secret, expected
    ):
        raise HTTPException(status_code=401, detail="unauthorized_currency_refresh")
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        refresh_started = __import__("time").perf_counter()
        candles, metadata = fetch_timeframe(tf, minimum_candles=900, fresh=True)
        market_fetch_ms = round((__import__("time").perf_counter() - refresh_started) * 1000, 2)
        from .currency_store import load_currency_forecast, save_currency_forecast
        cached = load_currency_forecast(timeframe=tf, horizon_bars=horizon_bars)
        latest_close_raw = metadata.get("quality", {}).get("last_candle_close_utc")
        if not latest_close_raw:
            return {
                "status": "refresh_failed",
                "forecast_preserved": bool(cached),
                "reason": "latest_completed_candle_timestamp_missing",
                "issued_at": cached.get("issued_at") if cached else None,
                "candle_close_at": None,
                "refresh_stage_timings_ms": {
                    "market_data_fetch_ms": market_fetch_ms,
                    "model_fit_and_validation_ms": None,
                    "total_refresh_ms": round(
                        (__import__("time").perf_counter() - refresh_started) * 1000, 2
                    ),
                },
                "trading_enabled": False,
            }
        try:
            latest_close_ts = pd.Timestamp(latest_close_raw)
            if latest_close_ts.tzinfo is None:
                raise ValueError("latest_completed_candle_timestamp_is_timezone_naive")
            latest_close = latest_close_ts.tz_convert("UTC").isoformat().replace("+00:00", "Z")
        except (TypeError, ValueError, OverflowError):
            return {
                "status": "refresh_failed",
                "forecast_preserved": bool(cached),
                "reason": "latest_completed_candle_timestamp_invalid",
                "issued_at": cached.get("issued_at") if cached else None,
                "candle_close_at": None,
                "refresh_stage_timings_ms": {
                    "market_data_fetch_ms": market_fetch_ms,
                    "model_fit_and_validation_ms": None,
                    "total_refresh_ms": round(
                        (__import__("time").perf_counter() - refresh_started) * 1000, 2
                    ),
                },
                "trading_enabled": False,
            }
        cached_close = None
        if cached and cached.get("candle_close_at"):
            try:
                cached_close_ts = pd.Timestamp(cached["candle_close_at"])
                if cached_close_ts.tzinfo is not None:
                    cached_close = (
                        cached_close_ts.tz_convert("UTC").isoformat().replace("+00:00", "Z")
                    )
            except (TypeError, ValueError, OverflowError):
                cached_close = None
        if cached and cached_close == latest_close:
            return {
                "status": "unchanged",
                "forecast_preserved": True,
                "reason": "latest_completed_candle_already_forecast",
                "issued_at": cached.get("issued_at"),
                "candle_close_at": latest_close,
                "refresh_stage_timings_ms": {
                    "market_data_fetch_ms": market_fetch_ms,
                    "model_fit_and_validation_ms": 0.0,
                    "total_refresh_ms": round(
                        (__import__("time").perf_counter() - refresh_started) * 1000, 2
                    ),
                },
                "trading_enabled": False,
            }
        from .currency_intelligence import fit_currency_derived_forecast
        fit_started = __import__("time").perf_counter()
        result = fit_currency_derived_forecast(
            candles, horizon_bars=horizon_bars, timeframe=tf,
        )
        fit_ms = round((__import__("time").perf_counter() - fit_started) * 1000, 2)
        result["data"] = {
            "source": metadata.get("source"),
            "timeframe": tf,
            "candle_count": metadata.get("quality", {}).get("candle_count"),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "quality": metadata.get("quality"),
        }
        result["trading_enabled"] = False
        if result.get("status") != "available":
            failed_timings = {
                "market_data_fetch_ms": market_fetch_ms,
                "model_fit_and_validation_ms": fit_ms,
                "total_refresh_ms": round((__import__("time").perf_counter() - refresh_started) * 1000, 2),
            }
            return {
                "status": "refresh_failed",
                "forecast_preserved": bool(cached),
                "reason": result.get("reason", "currency_forecast_unavailable"),
                "diagnostics": result.get("diagnostics", {}),
                "refresh_stage_timings_ms": failed_timings,
                "trading_enabled": False,
            }
        persist_started = __import__("time").perf_counter()
        saved = save_currency_forecast(
            result, timeframe=tf, horizon_bars=horizon_bars,
            candle_close_at=latest_close,
        )
        persist_ms = round((__import__("time").perf_counter() - persist_started) * 1000, 2)
        result.pop("_source_observations", None)
        result.pop("_source_observation_providers", None)
        refresh_timings = {
            "market_data_fetch_ms": market_fetch_ms,
            "model_fit_and_validation_ms": fit_ms,
            "forecast_persistence_ms": persist_ms,
            "total_refresh_ms": round((__import__("time").perf_counter() - refresh_started) * 1000, 2),
        }
        result.setdefault("diagnostics", {})["refresh_stage_timings_ms"] = refresh_timings
        return {
            "status": "refreshed" if saved.get("status") == "persisted" else "computed_not_persisted",
            "forecast_preserved": saved.get("status") != "persisted" and bool(cached),
            "persistence": saved,
            "issued_at": datetime.now(timezone.utc).isoformat(),
            "diagnostics": result.get("diagnostics", {}),
            "forecast": result,
            "refresh_stage_timings_ms": refresh_timings,
            "trading_enabled": False,
        }
    except Exception as exc:
        logger.exception("Scheduled currency-derived refresh failed")
        raise HTTPException(
            status_code=502,
            detail=f"Currency refresh failure: {type(exc).__name__}",
        ) from exc



@router.get("/v6/research/msm-rolling-backtest")
def msm_rolling_backtest(
    horizon_bars: int = Query(72, ge=1, le=240),
    origins: int = Query(8, ge=2, le=8),
):
    """Run the complete MSM rolling-origin workload asynchronously and cache its result."""
    from .job_runner import RESEARCH_JOBS, default_research_ttl_seconds

    def compute() -> dict:
        minimum_candles = 2501 + origins * horizon_bars
        candles, metadata = fetch_timeframe("H1", minimum_candles=minimum_candles, fresh=True)
        frame = candles.copy().sort_index()
        prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        prices = prices[np.isfinite(prices) & (prices > 0)]
        result = backtest_msm_rolling_origin(
            prices, horizon_bars=horizon_bars, max_origins=origins,
            min_train=2501, step_bars=horizon_bars,
        )
        result["data"] = {
            "source": metadata.get("source"), "timeframe": "H1",
            "candle_count": int(len(prices)),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
        }
        result["trading_enabled"] = False
        return result

    ttl = default_research_ttl_seconds()
    view = RESEARCH_JOBS.request(
        ("msm", horizon_bars, origins), "msm-rolling-backtest",
        compute, ttl_seconds=ttl,
    )
    workload = {
        "min_train": 2501, "origins": origins, "horizon_bars": horizon_bars,
        "step_bars": horizon_bars, "reduced": False,
    }
    if view["state"] == "queue_full" and view["result"] is None:
        retry_after = int(view.get("retry_after_seconds") or 30)
        raise HTTPException(
            status_code=503,
            detail={
                "status": "research_queue_full",
                "reason": "research_queue_capacity_reached",
                "queued_jobs": view.get("queued_jobs"),
                "queue_capacity": view.get("queue_capacity"),
                "retry_after_seconds": retry_after,
                "trading_enabled": False,
            },
            headers={"Retry-After": str(retry_after)},
        )
    if view["state"] == "failed" and view["result"] is None:
        error = view["error"] or {}
        detail = {
            "status": "msm_research_unavailable",
            "reason": error.get("message") or "msm_research_failed",
            "error_type": error.get("type"), "workload": workload,
            "trading_enabled": False,
        }
        if error.get("type") == "HeavyGateRejected":
            gate_payload = error.get("payload") or {}
            detail.update(gate_payload)
            retry_after = int(error.get("retry_after_seconds") or gate_payload.get("retry_after_seconds") or 30)
            raise HTTPException(status_code=503, detail=detail, headers={"Retry-After": str(retry_after)})
        raise HTTPException(status_code=422 if error.get("is_value_error") else 502, detail=detail)
    if view["result"] is None:
        return JSONResponse(
            status_code=202, headers={"Retry-After": "10"},
            content={
                "status": "queued" if view["state"] == "queued" else "computing",
                "reason": "msm_full_workload_waiting_for_research_slot" if view["state"] == "queued" else "msm_full_workload_running_in_background",
                "job": {
                    "state": view["state"],
                    "started_at": view["started_at"],
                    "queued_at": view.get("queued_at"),
                    "queued_position": view.get("queued_position"),
                    "queue_wait_seconds": view.get("queue_wait_seconds"),
                    "max_queue_wait_seconds": view.get("max_queue_wait_seconds"),
                    "elapsed_seconds": view["elapsed_seconds"],
                },
                "queue": {
                    "queued_jobs": view.get("queued_jobs"),
                    "capacity": view.get("queue_capacity"),
                    "priority": view.get("priority"),
                    "estimated_memory_mb": view.get("estimated_memory_mb"),
                },
                "workload": workload, "retry_after_seconds": 10,
                "note": "Full workload; nothing was reduced. Poll the same URL until status is no longer queued or computing.",
                "trading_enabled": False,
            },
        )
    result = dict(view["result"])
    result["cache"] = {
        "status": "stale_refreshing" if view["stale"] and view["refreshing"] else ("stale" if view["stale"] else "fresh"),
        "computed_at": view["computed_at"], "age_seconds": view["age_seconds"],
        "ttl_seconds": ttl, "refreshing": view["refreshing"],
        "refresh_error": view["refresh_error"],
        "compute_duration_seconds": view["duration_seconds"], "workload": workload,
    }
    return result




@router.get("/v6/research/arima-rolling-backtest")
def arima_rolling_backtest(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(72, ge=1, le=240),
    origins: int = Query(4, ge=2, le=6),
):
    """Run chronological ARIMA-versus-zero-drift random-walk validation; research only."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=1100)
        frame = candles.copy().sort_index()
        raw_prices = pd.to_numeric(frame["close"], errors="coerce")
        valid_mask = np.isfinite(raw_prices.to_numpy(dtype=float)) & (raw_prices.to_numpy(dtype=float) > 0)
        prices = raw_prices.to_numpy(dtype=float)[valid_mask]
        valid_times = frame.index[valid_mask]
        result = backtest_arima_rolling_origin(
            prices, horizon_bars=horizon_bars, max_origins=origins,
            min_train=600, step_bars=horizon_bars,
        )
        for row in result.get("observations", []):
            origin_index = int(row["origin_index"])
            target_index = origin_index + int(horizon_bars) - 1
            bar_delta = interval_delta(tf)
            row["origin_time"] = (pd.Timestamp(valid_times[origin_index - 1]) + bar_delta).isoformat()
            row["target_time"] = (pd.Timestamp(valid_times[target_index]) + bar_delta).isoformat()
        result["data"] = {
            "source": metadata.get("source"),
            "timeframe": tf,
            "candle_count": int(len(prices)),
            "first_completed_candle": pd.Timestamp(valid_times[0]).isoformat() if len(valid_times) else None,
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "evaluation_design": f"expanding_training_window; non-overlapping {int(horizon_bars)}-bar origins; identical origin and target pairs for ARIMA and random walk",
        }
        result["trading_enabled"] = False
        return result
    except ValueError as exc:        raise HTTPException(status_code=422, detail=str(exc)[:240]) from exc
    except Exception as exc:
        logger.exception("ARIMA rolling-origin research failed")
        raise HTTPException(status_code=502, detail=f"ARIMA research failure: {type(exc).__name__}") from exc


@router.get("/v6/outcome-probabilities")
def forecast_outcomes(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(24, ge=1, le=240),
    target_pips: float = Query(10.0, gt=0, le=500),
    adverse_pips: float = Query(10.0, gt=0, le=500),
    simulations: int = Query(20000, ge=1000, le=25000),
):
    """Return selected-model-conditional BUY/SELL/HOLD first-passage probabilities."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=120)
        frame = candles.copy().sort_index()
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
            raise ForecastModelError("timestamps_must_be_unique_datetime_index")
        prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(prices) & (prices > 0)
        valid_prices = prices[valid_mask]
        if len(valid_prices) < 120:
            raise ForecastModelError("insufficient_valid_completed_closes")
        fit = fit_adaptive(valid_prices)
        reference = float(valid_prices[-1])
        origin = float(valid_prices[-1])
        result = outcome_probabilities(
            fit, reference_price=reference, origin_price=origin, horizon_bars=horizon_bars,
            timeframe=tf, target_pips=target_pips, adverse_pips=adverse_pips,
            simulations=simulations,
        )
        result.update({
            "symbol": "EUR/USD",
            "model": fit["model"],
            "selected_model": fit["model"],
            "model_selection_reason": fit.get("selection_reason"),
            "ou_rejection_reason": fit.get("ou_rejection_reason"),
            "ou_candidate": ({
                "model": fit["ou_candidate"].get("model", "discrete_ou_ar1"),
                "available": fit["ou_candidate"].get("available", True),
                "selected": fit["ou_candidate"].get("selected", fit["model"] == "discrete_ou_ar1"),
                "admissible": fit["ou_candidate"].get("admissible", False),
                "status": fit["ou_candidate"].get("fit_status", "not_estimable"),
                "rejection_reason": fit["ou_candidate"].get("rejection_reason"),
                "diagnostics": fit["ou_candidate"].get("diagnostics"),
            } if fit.get("ou_candidate") else {
                "model": "discrete_ou_ar1", "available": False, "selected": False,
                "admissible": False, "status": "not_estimable",
                "rejection_reason": "OU candidate record was not produced",
                "diagnostics": None,
            }),
            "reference_basis": "latest_completed_close",
            "data": {
                "source": metadata.get("source"),
                "candle_count": metadata.get("quality", {}).get("candle_count"),
                "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
                "quality": metadata.get("quality"),
            },
            "trading_enabled": False,
        })
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "model_not_supported", "reason": str(exc),
            "forecast_available": False, "trading_enabled": False,
        }) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Outcome probability forecast failed")
        raise HTTPException(status_code=502, detail=f"Outcome forecast failure: {type(exc).__name__}") from exc


@router.get("/v6/forecast-validation")
def forecast_validation(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizons: Optional[str] = Query(None, description="Comma-separated forecast bars; defaults vary by timeframe"),
    max_origins: int = Query(250, ge=20, le=500),
):
    """Compare random-walk, drift and OU distributions on unseen candles."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=400)
        result = walk_forward_validation(            candles, tf, horizons=_parse_horizons(horizons), min_train=300,
            max_origins=max_origins,
        )
        result["data"] = {
            "source": metadata.get("source"),
            "candle_count": metadata.get("quality", {}).get("candle_count"),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "quality": metadata.get("quality"),
        }
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "validation_unavailable", "reason": str(exc), "trading_enabled": False
        }) from exc
    except Exception as exc:
        logger.exception("Walk-forward validation failed")
        raise HTTPException(status_code=502, detail=f"Validation data failure: {type(exc).__name__}") from exc


@router.get("/v6/outcome-validation")
def outcome_validation(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(24, ge=1, le=240),
    target_pips: float = Query(10.0, gt=0, le=500),
    adverse_pips: float = Query(10.0, gt=0, le=500),
    max_origins: int = Query(100, ge=20, le=250),
    simulations: int = Query(3000, ge=1000, le=10000),
    barrier_mode: str = Query("fixed_pips", description="fixed_pips or volatility_scaled"),
    profit_taking_multiplier: float = Query(1.0, gt=0.05, le=5.0),
    stop_loss_multiplier: float = Query(1.0, gt=0.05, le=5.0),
    volatility_lookback: int = Query(168, ge=24, le=2000),
    origin_sampling: str = Query("horizon_spaced", description="horizon_spaced or cusum"),
    cusum_threshold_multiplier: float = Query(1.0, gt=0.05, le=5.0),
    cusum_volatility_lookback: int = Query(168, ge=24, le=2000),
    event_price_mode: str = Query("close_only", description="close_only or ohlc_ambiguous_excluded"),
):
    """Walk-forward score BUY/SELL/HOLD barrier outcomes against unseen candles."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    if barrier_mode not in {"fixed_pips", "volatility_scaled"}:
        raise HTTPException(status_code=400, detail="Use barrier_mode=fixed_pips or volatility_scaled")
    if origin_sampling not in {"horizon_spaced", "cusum"}:
        raise HTTPException(status_code=400, detail="Use origin_sampling=horizon_spaced or cusum")
    if event_price_mode not in {"close_only", "ohlc_ambiguous_excluded"}:
        raise HTTPException(status_code=400, detail="Use event_price_mode=close_only or ohlc_ambiguous_excluded")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=400)
        result = walk_forward_outcome_validation(
            candles, tf, horizon_bars=horizon_bars, target_pips=target_pips,
            adverse_pips=adverse_pips, max_origins=max_origins, simulations=simulations,
            barrier_mode=barrier_mode,
            profit_taking_multiplier=profit_taking_multiplier,
            stop_loss_multiplier=stop_loss_multiplier,
            volatility_lookback=volatility_lookback,
            origin_sampling=origin_sampling,
            cusum_threshold_multiplier=cusum_threshold_multiplier,
            cusum_volatility_lookback=cusum_volatility_lookback,
            event_price_mode=event_price_mode,
        )
        result["data"] = {
            "source": metadata.get("source"),
            "candle_count": metadata.get("quality", {}).get("candle_count"),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "quality": metadata.get("quality"),
        }
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "outcome_validation_unavailable", "reason": str(exc),
            "trading_enabled": False,
        }) from exc
    except Exception as exc:
        logger.exception("Outcome walk-forward validation failed")
        raise HTTPException(status_code=502, detail=f"Outcome validation data failure: {type(exc).__name__}") from exc


@router.post("/v6/arena/run")
def arena_run(
    horizon_bars: int = 72,
    x_arena_cron_secret: Optional[str] = Header(None),
    x_arena_request_id: Optional[str] = Header(None),
):
    """Run one immutable 24- or 72-bar Arena vintage and durably record every attempt."""
    _require_arena_job_secret(x_arena_cron_secret)
    if horizon_bars not in (24, 72):
        raise HTTPException(status_code=400, detail="Forecast Arena supports horizon_bars=24 or 72")

    from uuid import uuid4
    from .arena_attempts import ArenaAttemptStore
    from .forecast_arena import run_forecast_cycle

    attempt_store = ArenaAttemptStore()
    # FastAPI supplies a Header sentinel when this function is invoked
    # directly by internal code/tests rather than through request injection.
    request_header = x_arena_request_id if isinstance(x_arena_request_id, str) else None
    request_id = ArenaAttemptStore.request_id(request_header, "authenticated_http", horizon_bars)
    attempt, is_new_attempt = attempt_store.start(
        request_id=request_id,
        runner="authenticated_http",
        horizon_bars=horizon_bars,
        timeframe="H1",
        lease_key="arena-forecast-cycle",
    )
    if not is_new_attempt:
        if attempt.get("status") == "succeeded":
            return {
                "status": "duplicate_request_ignored",
                "attempt": attempt,
                "cycle_id": attempt.get("cycle_id"),
                "horizon_bars": horizon_bars,
                "record_immutable": True,
            }
        raise HTTPException(
            status_code=409,
            detail={
                "status": "duplicate_request_in_progress_or_terminal",
                "request_id": request_id,
                "attempt_status": attempt.get("status"),
            },
            headers={"Retry-After": "30"},
        )

    lease_store = None
    lease_owner = str(uuid4())
    lease_acquired = False
    attempt_terminal = False

    def finish_attempt(status: str, **kwargs) -> None:
        nonlocal attempt_terminal
        try:
            updated = attempt_store.finish(str(attempt["id"]), status, **kwargs)
            attempt_terminal = bool(updated)
            if not attempt_terminal:
                logger.error("Forecast Arena attempt ledger did not confirm terminal status=%s", status)
        except Exception:
            logger.exception("Forecast Arena attempt ledger terminal update failed")

    try:
        from .aire.store import AIREStore
        lease_store = AIREStore()
        if not lease_store.acquire_lease("arena-forecast-cycle", lease_owner, lease_seconds=600):
            finish_attempt(
                "skipped_existing_lease",
                failure_reason="arena_cycle_lease_already_held",
                details={"retryable": False, "lease_was_acquired": False},
            )
            raise HTTPException(
                status_code=409,
                detail={
                    "status": "in_progress",
                    "reason": "arena_cycle_lease_already_held",
                    "next_action": "The active runner owns this cycle; the shared lease prevents a duplicate forecast.",
                },
                headers={"Retry-After": "30"},
            )
        lease_acquired = True

        candles, metadata = fetch_timeframe("H1", minimum_candles=400, fresh=True)
        intelligence_status = {"snapshot": "unavailable", "focus": "unavailable"}
        try:
            from .intelligence.data_fabric import build_data_snapshot, snapshot_payload
            from .intelligence.focus import build_focus_decision, focus_payload
            snapshot = build_data_snapshot(candles, metadata, symbol="EUR/USD", timeframe="H1")
            focus = build_focus_decision(candles, snapshot.snapshot_id, metadata.get("quality") or {})
            metadata["intelligence"] = {
                "snapshot_id": snapshot.snapshot_id,
                "focus_decision_id": focus.decision_id,
                "focus_priority": focus.priority,
                "focus_profile": focus.compute_profile,
                "focus_areas": [area.get("area") for area in focus.attention_areas],
                "provider_family": snapshot.provider_family,
                "source_independence_status": snapshot.independence_status,
                "provider_comparison": {"status": "deferred_until_forecast_persisted", "snapshot_ids": []},
            }
            intelligence_status.update({
                "snapshot_id": snapshot.snapshot_id, "focus_decision_id": focus.decision_id,
                "focus_priority": focus.priority, "focus_profile": focus.compute_profile,
                "focus_score": focus.focus_score,
            })
            try:
                from .intelligence.store import IntelligenceStore
                memory = IntelligenceStore()
                snapshot_saved = memory.save_snapshot(snapshot_payload(snapshot))
                focus_saved = memory.save_focus_decision(focus_payload(focus))
                intelligence_status["snapshot"] = "persisted" if snapshot_saved else "already_present_or_not_confirmed"
                intelligence_status["focus"] = "persisted" if focus_saved else "already_present_or_not_confirmed"
            except Exception as memory_exc:
                logger.exception("V6 intelligence memory persistence unavailable")
                intelligence_status.update({
                    "snapshot": "unavailable", "focus": "unavailable",
                    "persistence_error": type(memory_exc).__name__,
                })
        except Exception as intelligence_exc:
            logger.exception("V6 intelligence focus computation unavailable")
            intelligence_status["error"] = type(intelligence_exc).__name__

        from .runtime_guard import HEAVY, HeavyGateRejected

        try:
            # Reserve one heavy slot for the model fit. The 220 MB estimate
            # matches the existing scheduler budget and leaves headroom below
            # the 512 MB Render process limit.
            with HEAVY.reserve(f"forecast-arena-h1-{horizon_bars}", 220.0):
                result = run_forecast_cycle(candles, metadata, "H1", horizon_bars=horizon_bars)
        except HeavyGateRejected as rejection:
            finish_attempt(
                "deferred",
                failure_reason="heavy_gate_rejected",
                error_type=type(rejection).__name__,
                error_message=str(rejection)[:500],
                details={"gate": rejection.payload, "horizon_bars": horizon_bars},
            )
            raise HTTPException(
                status_code=503,
                detail={**rejection.payload, "cycle_attempt_status": "deferred"},
                headers={"Retry-After": str(rejection.retry_after)},
            ) from rejection
        forecast_payload = result.get("forecast") or {}
        cycle_id = forecast_payload.get("cycle_id")
        if not cycle_id:
            raise RuntimeError("arena_forecast_cycle_id_missing_after_run")

        # Persist AIRE model runs before marking the cycle attempt successful.
        try:
            run_rows = _build_aire_model_run_rows(forecast_payload)
            run_rows_count = len(run_rows)
            recorded_count = lease_store.record_model_runs(cycle_id, run_rows)
            telemetry_status = "recorded" if recorded_count == run_rows_count else "partial"
            result["aire_telemetry"] = {
                "status": telemetry_status, "recorded_count": recorded_count,
                "expected_count": run_rows_count, "cycle_id": cycle_id,
            }
            result["aire_telemetry_status"] = telemetry_status
        except Exception as telemetry_exc:
            logger.exception("AIRE telemetry failed after Arena forecast persistence")
            telemetry_status = "degraded"
            result["aire_telemetry"] = {
                "status": "degraded", "reason": type(telemetry_exc).__name__,
                "cycle_id": cycle_id,
            }
            result["aire_telemetry_status"] = "degraded"
            result["aire_telemetry_error"] = type(telemetry_exc).__name__

        finish_attempt(
            "succeeded",
            cycle_id=cycle_id,
            origin_candle_open_utc=forecast_payload.get("origin_candle_open_utc"),
            details={
                "forecast_record_persisted": True,
                "aire_telemetry_status": telemetry_status,
                "model_count": len(forecast_payload.get("standalone_models") or {}),
                "horizon_bars": horizon_bars,
            },
        )
        if not attempt_terminal:
            raise HTTPException(
                status_code=503,
                detail={
                    "status": "forecast_recorded_attempt_terminal_unconfirmed",
                    "cycle_id": cycle_id,
                    "next_action": "Retry with a new request ID; the immutable forecast origin will be reused.",
                },
                headers={"Retry-After": "30"},
            )

        intelligence_status["macro_source_series_memory_status"] = result.get("macro_source_series_memory_status", "not_available")
        intelligence_status["macro_source_series_snapshot_ids"] = result.get("macro_source_series_snapshot_ids", [])
        intelligence_status["currency_source_series_memory_status"] = result.get("currency_source_series_memory_status", "not_available")
        intelligence_status["currency_source_series_snapshot_ids"] = result.get("currency_source_series_snapshot_ids", [])
        intelligence_status["source_series_memory_status"] = result.get("source_series_memory_status", "not_available")
        intelligence_status["source_series_snapshot_ids"] = result.get("source_series_snapshot_ids", [])
        intelligence_status["source_series_errors"] = result.get("source_series_errors", {})
        result["intelligence_status"] = intelligence_status
        result["attempt"] = {
            "request_id": request_id,
            "status": "succeeded" if attempt_terminal else "terminal_update_not_confirmed",
            "horizon_bars": horizon_bars,
        }
        return result
    except HTTPException:
        if not attempt_terminal:
            finish_attempt("failed", error_type="HTTPException", failure_reason="arena_run_http_exception")
        raise
    except Exception as exc:
        finish_attempt(
            "failed",
            error_type=type(exc).__name__,
            error_message=str(exc)[:500],
            failure_reason="arena_forecast_cycle_failed",
        )
        logger.exception("Forecast Arena cycle failed")
        raise HTTPException(
            status_code=502,
            detail=f"Forecast Arena failed: {type(exc).__name__}: {str(exc)[:180]}",
        ) from exc
    finally:
        if lease_acquired and lease_store is not None:
            try:
                lease_store.release_lease("arena-forecast-cycle", lease_owner)
            except Exception:
                logger.exception("AIRE forecast-cycle lease release failed")
        try:
            from .runtime_guard import release_process_memory
            logger.info("Forecast Arena post-cycle memory cleanup: %s", release_process_memory())
        except Exception:
            logger.exception("Forecast Arena memory cleanup failed")


@router.post("/v6/arena/settle")
def arena_settle(x_arena_cron_secret: Optional[str] = Header(None)):
    """Score every matured 24- and 72-bar Arena forecast against completed H1 candles."""
    _require_arena_job_secret(x_arena_cron_secret)
    from .forecast_arena import settle_matured
    try:
        candles, _metadata = fetch_timeframe("H1", minimum_candles=120, fresh=True)
        return settle_matured(candles)
    except Exception as exc:
        logger.exception("Forecast Arena settlement failed")
        raise HTTPException(status_code=502, detail=f"Forecast settlement failed: {type(exc).__name__}") from exc


@router.post("/v6/chart-range/run")
def chart_range_run(x_arena_cron_secret: Optional[str] = Header(None)):
    """Scheduled-only H1 no-drift range issuance and settlement."""
    _require_arena_job_secret(x_arena_cron_secret)
    try:
        from .chart_range_job import run_scheduled_chart_range_cycle
        from .runtime_guard import HEAVY, HeavyGateRejected
        try:
            # The small reservation prevents the two-source archive read from
            # competing with a 220 MB Arena model fit on the 512 MB Render plan.
            with HEAVY.reserve("scheduled-chart-range-journal", 35.0):
                result = run_scheduled_chart_range_cycle()
        except HeavyGateRejected as rejection:
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "chart_range_deferred_by_resource_guard",
                    "gate": rejection.payload,
                },
                headers={"Retry-After": str(max(60, rejection.retry_after))},
            ) from rejection
        statuses = [
            (item or {}).get("status")
            for item in (result.get("sources") or {}).values()
        ]
        if statuses and any(value == "failed" for value in statuses):
            raise HTTPException(
                status_code=503,
                detail={
                    "reason": "chart_range_journal_unavailable",
                    "next_action": "Check the additive chart-range migration and source access.",
                },
            )
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Scheduled chart-range journal failed")
        raise HTTPException(
            status_code=502,
            detail=f"Chart-range journal failed: {type(exc).__name__}",
        ) from exc


@router.get("/v6/arena/history")
def arena_history_endpoint(
    days: int = Query(28, ge=1, le=365),
    limit: int = Query(500, ge=1, le=2000),
    horizon_bars: Optional[int] = Query(None, ge=24, le=72),
):
    """Return immutable forecast vintages, optionally for one exact H1 horizon."""
    from .forecast_arena import arena_history
    if horizon_bars is not None and horizon_bars not in (24, 72):
        raise HTTPException(status_code=400, detail="horizon_bars must be 24 or 72")
    try:
        return arena_history(days, limit, horizon_bars)
    except Exception as exc:
        logger.exception("Forecast Arena history failed")
        raise HTTPException(status_code=502, detail=f"Forecast history failed: {type(exc).__name__}") from exc


@router.get("/v6/arena/leaderboard")
def arena_leaderboard_endpoint(
    days: int = Query(28, ge=1, le=365),
    limit: int = Query(1000, ge=1, le=5000),
    horizon_bars: int = Query(72, ge=24, le=72),
):
    """Compare matured model results for one independent H1 horizon."""
    if horizon_bars not in (24, 72):
        raise HTTPException(status_code=400, detail="horizon_bars must be 24 or 72")
    from .forecast_arena import arena_leaderboard
    try:
        return arena_leaderboard(days, limit, horizon_bars)
    except Exception as exc:
        logger.exception("Forecast Arena leaderboard failed")
        raise HTTPException(status_code=502, detail=f"Forecast leaderboard failed: {type(exc).__name__}") from exc


_ARENA_LOOKBACK_DAYS = 4
_ARENA_STALL_OPEN_HOURS = 13.0


def _aire_utc(value) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _aire_fx_closed_hours(start: datetime, end: datetime) -> float:
    """Weekly FX closure, Friday 17:00 to Sunday 17:00 New York, inside [start,end]."""
    if end <= start:
        return 0.0
    ny = ZoneInfo("America/New_York")
    day = start.astimezone(ny).date() - timedelta(days=7)
    last = end.astimezone(ny).date() + timedelta(days=7)
    closed = 0.0
    while day <= last:
        if day.weekday() == 4:
            close = datetime.combine(day, _dt_time(17, 0), tzinfo=ny)
            reopen = datetime.combine(day + timedelta(days=2), _dt_time(17, 0), tzinfo=ny)
            low, high = max(start, close), min(end, reopen)
            if high > low:
                closed += (high - low).total_seconds() / 3600.0
        day += timedelta(days=1)
    return closed


def _aire_fx_open_hours(start: datetime, end: datetime) -> float:
    total = max(0.0, (end - start).total_seconds() / 3600.0)
    return max(0.0, total - _aire_fx_closed_hours(start, end))


def _aire_record_issued_at(record) -> Optional[datetime]:
    if not isinstance(record, dict):
        return None
    payload = record.get("payload") or record.get("forecast") or {}
    embedded = payload.get("issued_at") if isinstance(payload, dict) else None
    return _aire_utc(record.get("issued_at")) or _aire_utc(embedded)


@router.get("/v6/aire/health")
def aire_health():
    """Report observed Arena, reflection, currency and model state."""
    try:
        from . import scheduler_state
        from .aire.store import AIREStore
        from .forecast_arena import arena_history
        from .runtime_guard import PROCESS_STARTED_AT, uptime_seconds

        store = AIREStore()
        observed = store.model_health()
        model_rows = _build_aire_model_health_rows(observed)
        latest_reflection = store.latest_reflection()
        latest_arena = None
        latest_issued = None
        history_error = None
        try:
            history = arena_history(days=_ARENA_LOOKBACK_DAYS, limit=50)
            records = history.get("records") or []
            dated = [
                (stamp, record)
                for record in records
                if (stamp := _aire_record_issued_at(record)) is not None
            ]
            if dated:
                latest_issued, latest_arena = max(dated, key=lambda item: item[0])
            elif records:
                latest_arena = records[0]
        except Exception as exc:
            history_error = type(exc).__name__

        now = datetime.now(timezone.utc)
        open_hours = (
            None if latest_issued is None
            else round(_aire_fx_open_hours(latest_issued, now), 1)
        )
        latest_payload = (latest_arena or {}).get("payload") or (latest_arena or {}).get("forecast") or {}
        latest_cycle_id = (
            (latest_arena or {}).get("cycle_id")
            or (latest_payload.get("cycle_id") if isinstance(latest_payload, dict) else None)
            or (latest_arena or {}).get("id")
        )
        telemetry_complete = bool(latest_cycle_id) and all(
            ((item.get("latest") or {}).get("cycle_id") == latest_cycle_id)
            for item in model_rows
        )
        if history_error:
            scheduler_status = "degraded"
            scheduler_reason = f"latest_arena_cycle_lookup_failed:{history_error}"
        elif not latest_arena:
            scheduler_status = "stalled"
            scheduler_reason = (
                f"no_arena_vintage_in_last_{_ARENA_LOOKBACK_DAYS}_days: "
                "the Arena trigger has not produced a forecast or has not run"
            )
        elif open_hours is not None and open_hours > _ARENA_STALL_OPEN_HOURS:
            scheduler_status = "stalled"
            scheduler_reason = (
                f"latest_arena_vintage_is_{open_hours}_fx_open_hours_old "
                f"(threshold {_ARENA_STALL_OPEN_HOURS:g}; weekend closure excluded)"
            )
        elif not telemetry_complete:
            scheduler_status = "degraded"
            scheduler_reason = "The latest Arena forecast does not yet have telemetry for every registered model."
        else:
            scheduler_status = "operational"
            scheduler_reason = None

        health_values = [item.get("health") for item in model_rows]
        degraded_count = sum(value in {"degraded", "failed"} for value in health_values)
        awaiting_count = sum(value == "awaiting_data" for value in health_values)
        if degraded_count:
            model_health_status = "degraded"
        elif awaiting_count:
            model_health_status = "awaiting_data"
        else:
            model_health_status = "available"

        next_actions = {
            "stalled": (
                "Check the Arena GitHub Actions workflow run history, then restore its trigger; "
                "re-check this endpoint after a new vintage is stored."
            ),
            "degraded": "Complete missing model telemetry for the latest Arena cycle, then run AIRE reflection.",
        }
        issued_at = latest_issued.isoformat() if latest_issued else (latest_arena or {}).get("issued_at")
        reflection_state = scheduler_state.snapshot("aire_reflection") or {"status": "not_started_in_this_process"}
        currency_state = scheduler_state.snapshot("currency_forecast") or {"status": "not_started_in_this_process"}
        return {
            "service": "EUR/USD AIRE",
            "status": "available",
            "model_health": {
                "status": model_health_status, "model_count": len(model_rows),
                "degraded_count": degraded_count, "awaiting_data_count": awaiting_count,
                "models": model_rows,
            },
            "latest_reflection": latest_reflection,
            "autonomous_scheduler_enabled": scheduler_status == "operational",
            "autonomous_scheduler_evidence": "newest_stored_arena_vintage_and_model_telemetry",
            "scheduler_status": scheduler_status,
            "scheduler_control_plane": (
                "GitHub Actions for Arena cycles; Render V6 process threads for AIRE reflection "
                "and the hourly currency refit"
            ),
            "scheduler_control_plane_note": (
                "GitHub Actions run history is not queried by this service; Arena status is inferred "
                "from immutable stored vintages and model telemetry."
            ),
            "scheduler_workflow": ".github/workflows/forecast-arena.yml",
            "scheduler_last_arena_cycle_issued_at": issued_at,
            "scheduler_last_reflection_generated_at": (latest_reflection or {}).get("generated_at"),
            "scheduler_reason": scheduler_reason,
            "scheduler_next_action": next_actions.get(
                scheduler_status, "Continue scheduled Arena cycles and the daily AIRE reflection."
            ),
            "arena_cycle_trigger": {
                "status": scheduler_status, "reason": scheduler_reason,
                "latest_vintage_issued_at": issued_at,
                "fx_open_hours_since_latest_vintage": open_hours,
                "stall_threshold_fx_open_hours": _ARENA_STALL_OPEN_HOURS,
                "lookback_days": _ARENA_LOOKBACK_DAYS, "cadence_hours": 6,
            },
            "reflection_scheduler": reflection_state,
            "currency_forecast_scheduler": currency_state,
            "process": {
                "started_at_utc": PROCESS_STARTED_AT.isoformat(),
                "uptime_seconds": round(uptime_seconds(), 1),
                "note": "In-process scheduler state is lost when this process restarts or a free instance spins down.",
            },
            "automatic_model_promotion": False,
            "trading_enabled": False,
        }
    except Exception as exc:
        logger.exception("AIRE health read failed")
        raise HTTPException(
            status_code=503,
            detail={
                "status": "aire_health_unavailable", "reason": type(exc).__name__,
                "trading_enabled": False,
            },
        ) from exc




@router.post("/v6/aire/reflect")
def aire_reflect(x_arena_cron_secret: Optional[str] = Header(None)):
    """Generate and persist a read-only reflection over matured Arena evidence."""
    _require_arena_job_secret(x_arena_cron_secret)
    try:
        from .forecast_arena import arena_history
        from .aire.service import run_daily_reflection
        history = arena_history(days=28, limit=2000)
        return run_daily_reflection(history["records"])
    except Exception as exc:
        logger.exception("AIRE daily reflection failed")
        raise HTTPException(status_code=502, detail=f"AIRE reflection failed: {type(exc).__name__}") from exc