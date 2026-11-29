"""Forecast API routes for the v6 research service."""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from .market_data import fetch_timeframe
from .probabilistic_forecast import ForecastModelError, build_forecast
from .walk_forward import walk_forward_validation

logger = logging.getLogger("eurusd_v6.forecast")
router = APIRouter()


@router.get("/v6/forecast")
def probabilistic_forecast(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizons: Optional[str] = Query(None, description="Comma-separated forecast bars; defaults vary by timeframe"),
):
    """Return a conditional OU distribution from validated completed research candles."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        selected_horizons = None
        if horizons:
            try:
                selected_horizons = [int(part.strip()) for part in horizons.split(",") if part.strip()]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="horizons must be comma-separated integers") from exc
        candles, metadata = fetch_timeframe(tf, minimum_candles=120)
        result = build_forecast(candles, tf, horizons=selected_horizons)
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
            "status": "model_not_supported",
            "reason": str(exc),
            "forecast_available": False,
            "trading_enabled": False,
        }) from exc
    except Exception as exc:
        logger.exception("Probabilistic forecast failed")
        raise HTTPException(status_code=502, detail=f"Forecast data failure: {type(exc).__name__}") from exc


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
        selected_horizons = None
        if horizons:
            try:
                selected_horizons = [int(part.strip()) for part in horizons.split(",") if part.strip()]
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="horizons must be comma-separated integers") from exc
        candles, metadata = fetch_timeframe(tf, minimum_candles=400)
        result = walk_forward_validation(
            candles, tf, horizons=selected_horizons, min_train=300, max_origins=max_origins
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
