"""Forecast API routes for the v6 research service."""
from __future__ import annotations

import logging
import os
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Header, HTTPException, Query

from .market_data import fetch_timeframe
from .probabilistic_forecast import ForecastModelError, build_forecast, fit_adaptive
from .outcome_probabilities import outcome_probabilities
from .walk_forward import walk_forward_validation
from .outcome_backtest import walk_forward_outcome_validation
from .research_models import backtest_arima_rolling_origin

logger = logging.getLogger("eurusd_v6.forecast")
router = APIRouter()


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
):
    """Run the standalone currency-strength-derived EUR/USD research forecast."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=900)
        from .currency_intelligence import fit_currency_derived_forecast
        result = fit_currency_derived_forecast(
            candles, horizon_bars=horizon_bars, timeframe=tf
        )
        result["data"] = {
            "source": metadata.get("source"),
            "timeframe": tf,
            "candle_count": metadata.get("quality", {}).get("candle_count"),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "quality": metadata.get("quality"),
        }
        result["trading_enabled"] = False
        return result
    except Exception as exc:
        logger.exception("Currency-derived research forecast failed")
        raise HTTPException(status_code=502, detail=f"Currency research failure: {type(exc).__name__}") from exc


@router.get("/v6/research/arima-rolling-backtest")
def arima_rolling_backtest(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(72, ge=1, le=240),
    origins: int = Query(3, ge=2, le=8),
):
    """Opt-in ARIMA vs random-walk rolling-origin research; never changes live forecasts."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=900)
        frame = candles.copy().sort_index()
        prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        prices = prices[np.isfinite(prices) & (prices > 0)]
        result = backtest_arima_rolling_origin(
            prices, horizon_bars=horizon_bars, max_origins=origins,
            min_train=600, step_bars=horizon_bars,
        )
        result["data"] = {
            "source": metadata.get("source"),
            "timeframe": tf,
            "candle_count": int(len(prices)),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
        }
        result["trading_enabled"] = False
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)[:240]) from exc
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
        result = walk_forward_validation(
            candles, tf, horizons=_parse_horizons(horizons), min_train=300,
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
):
    """Walk-forward score BUY/SELL/HOLD barrier outcomes against unseen candles."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=400)
        result = walk_forward_outcome_validation(
            candles, tf, horizon_bars=horizon_bars, target_pips=target_pips,
            adverse_pips=adverse_pips, max_origins=max_origins, simulations=simulations,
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
def arena_run(x_arena_cron_secret: Optional[str] = Header(None)):
    """Issue and persist a frozen 72-hour model competition forecast."""
    _require_arena_job_secret(x_arena_cron_secret)
    from .forecast_arena import run_forecast_cycle
    from uuid import uuid4
    lease_store = None
    lease_owner = str(uuid4())
    lease_acquired = False
    try:
        # Atomic database lease prevents duplicate cycles when AIRE storage is
        # configured. If AIRE is unavailable, the Arena remains operational;
        # GitHub Actions concurrency is the fallback protection.
        try:
            from .aire.store import AIREStore
            candidate_store = AIREStore()
            if not candidate_store.acquire_lease("arena-forecast-cycle", lease_owner, lease_seconds=1800):
                return {"status": "skipped", "reason": "arena_cycle_lease_already_held"}
            lease_store = candidate_store
            lease_acquired = True
        except Exception as lease_exc:
            logger.warning("AIRE cycle lease unavailable; continuing under Arena scheduler concurrency: %s",
                           type(lease_exc).__name__)

        candles, metadata = fetch_timeframe("H1", minimum_candles=400)
        # Capture the exact input vintage and compute a transparent focus decision.
        # Persistence is best-effort: the Forecast Arena remains operational if
        # intelligence memory is temporarily unavailable, and reports that state.
        intelligence_status = {"snapshot": "unavailable", "focus": "unavailable"}
        try:
            from .intelligence.data_fabric import build_data_snapshot, snapshot_payload
            from .intelligence.focus import build_focus_decision, focus_payload
            snapshot = build_data_snapshot(candles, metadata, symbol="EUR/USD", timeframe="H1")
            focus = build_focus_decision(candles, snapshot.snapshot_id, metadata.get("quality") or {})
            # Focus is computed locally and applied even if persistent memory is
            # temporarily unavailable. Persistence is a separate best-effort step.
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
                "snapshot_id": snapshot.snapshot_id,
                "focus_decision_id": focus.decision_id,
                "focus_priority": focus.priority,
                "focus_profile": focus.compute_profile,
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
        result = run_forecast_cycle(candles, metadata, "H1")
        # Supplementary provider comparison is captured after the immutable
        # forecast is safely stored, so a slow secondary feed cannot delay it.
        try:
            from .provider_comparison import fetch_provider_evidence
            from .intelligence.data_fabric import build_provider_data_snapshots, snapshot_payload
            from .intelligence.store import IntelligenceStore
            provider_evidence = fetch_provider_evidence("H1")
            provider_snapshots = build_provider_data_snapshots(provider_evidence)
            memory = IntelligenceStore()
            provider_ids = []
            for provider_snapshot in provider_snapshots.values():
                memory.save_snapshot(snapshot_payload(provider_snapshot))
                provider_ids.append(provider_snapshot.snapshot_id)
            provider_comparison_status = {
                "status": (provider_evidence.get("comparison") or {}).get("status", "unknown"),
                "latest_close_difference_pips": (provider_evidence.get("comparison") or {}).get("latest_close_difference_pips"),
                "deviation_status": (provider_evidence.get("comparison") or {}).get("deviation_status"),
                "snapshot_ids": provider_ids,
            }
        except Exception as provider_memory_exc:
            logger.exception("Independent provider evidence capture unavailable")
            provider_comparison_status = {
                "status": "unavailable", "error": type(provider_memory_exc).__name__,
                "snapshot_ids": [],
            }
        intelligence_status["provider_comparison"] = provider_comparison_status
        intelligence_status["macro_source_series_memory_status"] = result.get("macro_source_series_memory_status", "not_available")
        intelligence_status["macro_source_series_snapshot_ids"] = result.get("macro_source_series_snapshot_ids", [])
        result["intelligence_status"] = intelligence_status
        # AIRE telemetry is best-effort: a telemetry failure must never
        # invalidate a forecast vintage already persisted by the Arena.
        try:
            from .aire.store import AIREStore
            forecast_payload = result.get("forecast", {})
            cycle_id = forecast_payload.get("cycle_id")
            issued_raw = forecast_payload.get("issued_at")
            issued = datetime.fromisoformat(issued_raw.replace("Z", "+00:00"))
            run_rows = []
            for model_id in ("ARIMA", "MSM", "TAR_SETAR", "MACRO_FAIR_VALUE", "BMA", "AFC"):
                if model_id in ("BMA", "AFC"):
                    model = (forecast_payload.get("supplementary_models") or {}).get(model_id)
                else:
                    model = (forecast_payload.get("standalone_models") or {}).get(model_id)
                if model is None:
                    status, runtime_ms = "not_implemented", 0.0
                else:
                    status = "succeeded" if model.get("status") == "available" else "failed"
                    runtime_ms = float((model.get("diagnostics") or {}).get("aire_runtime_ms", 0.0))
                diagnostics = (model or {}).get("diagnostics") or {}
                started_at = datetime.fromisoformat(diagnostics.get("aire_started_at_utc", issued.isoformat()))
                completed_at = datetime.fromisoformat(diagnostics.get("aire_completed_at_utc", (issued + timedelta(milliseconds=max(0.0, runtime_ms))).isoformat()))
                run_rows.append({
                    "model_id": model_id, "status": status,
                    "started_at": started_at.isoformat(),
                    "completed_at": completed_at.isoformat(),
                    "duration_ms": max(0.0, runtime_ms),
                    "forecast": model,
                    "error_type": "ForecastUnavailable" if status == "failed" else None,
                    "error_message": (model or {}).get("reason") if status == "failed" else None,
                })
            AIREStore().record_model_runs(cycle_id, run_rows)
            result["aire_telemetry_status"] = "recorded"
        except Exception as telemetry_exc:
            logger.exception("AIRE telemetry failed after Arena forecast persistence")
            result["aire_telemetry_status"] = "unavailable"
            result["aire_telemetry_error"] = type(telemetry_exc).__name__
        return result
    except Exception as exc:
        logger.exception("Forecast Arena cycle failed")
        raise HTTPException(status_code=502, detail=f"Forecast Arena failed: {type(exc).__name__}: {str(exc)[:180]}") from exc
    finally:
        if lease_acquired and lease_store is not None:
            try:
                lease_store.release_lease("arena-forecast-cycle", lease_owner)
            except Exception:
                logger.exception("AIRE forecast-cycle lease release failed")


@router.post("/v6/arena/settle")
def arena_settle(x_arena_cron_secret: Optional[str] = Header(None)):
    """Score every matured 72-hour forecast against completed H1 candles."""
    _require_arena_job_secret(x_arena_cron_secret)
    from .forecast_arena import settle_matured
    try:
        candles, _metadata = fetch_timeframe("H1", minimum_candles=120)
        return settle_matured(candles)
    except Exception as exc:
        logger.exception("Forecast Arena settlement failed")
        raise HTTPException(status_code=502, detail=f"Forecast settlement failed: {type(exc).__name__}") from exc


@router.get("/v6/arena/history")
def arena_history_endpoint(
    days: int = Query(28, ge=1, le=365),
    limit: int = Query(500, ge=1, le=2000),
):
    """Return immutable six-hour forecast vintages and their matured outcomes."""
    from .forecast_arena import arena_history
    try:
        return arena_history(days, limit)
    except Exception as exc:
        logger.exception("Forecast Arena history failed")
        raise HTTPException(status_code=502, detail=f"Forecast history failed: {type(exc).__name__}") from exc


@router.get("/v6/arena/leaderboard")
def arena_leaderboard_endpoint(
    days: int = Query(28, ge=1, le=365),
    limit: int = Query(1000, ge=1, le=5000),
):
    """Compare matured standalone and supplementary model results."""
    from .forecast_arena import arena_leaderboard
    try:
        return arena_leaderboard(days, limit)
    except Exception as exc:
        logger.exception("Forecast Arena leaderboard failed")
        raise HTTPException(status_code=502, detail=f"Forecast leaderboard failed: {type(exc).__name__}") from exc


@router.get("/v6/aire/health")
def aire_health():
    """Read-only operational overview for the autonomous operations layer."""
    try:
        from .aire.store import AIREStore
        from .aire.registry import MODEL_SPECS
        store = AIREStore()
        observed = store.model_health()
        observed_by_id = {item["model_id"]: item for item in observed["models"]}
        model_rows = []
        for spec in MODEL_SPECS:
            item = observed_by_id.get(spec.model_id)
            model_rows.append(item or {
                "model_id": spec.model_id, "health": "not_observed",
                "consecutive_failures": 0, "latest": None,
            })
        return {
            "service": "EUR/USD AIRE",
            "status": "available",
            "model_health": {"status": "available", "model_count": len(model_rows), "models": model_rows},
            "latest_reflection": store.latest_reflection(),
            "autonomous_scheduler_enabled": False,
            "automatic_model_promotion": False,
            "trading_enabled": False,
        }
    except Exception as exc:
        logger.exception("AIRE health read failed")
        raise HTTPException(status_code=503, detail=f"AIRE health unavailable: {type(exc).__name__}") from exc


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
