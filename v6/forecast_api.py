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
            return fetch_bybit_candles(tf, limit=limit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("Bybit chart candle request failed: %s", type(exc).__name__)
            raise HTTPException(status_code=502, detail=f"Bybit chart data unavailable: {type(exc).__name__}") from exc

    supported = {"M15", "H1", "H4", "D1"}
    if tf not in supported:
        raise HTTPException(status_code=400, detail="Twelve Data chart supports M15, H1, H4 and D1")
    source_tf = "H1" if tf == "H4" else tf
    outputsize = min(5000, limit * (4 if tf == "H4" else 1) + 4)
    try:
        # Strict provider path: do not call market_cache.fetch_timeframe here.
        # The general model resolver can fall back to Dukascopy/Yahoo; a source
        # selector in a chart must never silently change the user's selection.
        raw = fetch_twelvedata_candles(
            source_tf, outputsize=outputsize, allow_stale=False,
        )
        now = pd.Timestamp.now(tz="UTC")
        source_fetched_at = (
            raw.attrs.get("source_fetched_at_utc")
            or raw.attrs.get("retrieved_at_utc")
        )
        source_cache_status = raw.attrs.get("cache_status", "unknown")
        source_cache_age = raw.attrs.get("cache_age_seconds")

        completed_source, source_quality = normalise_candles(
            raw, source_tf, "Twelve Data", now=now, minimum_candles=1,
        )
        if tf == "H4":
            derived = resample_completed(
                completed_source, "H1", "H4", now=now,
            )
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
                "time": stamp.isoformat(),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "is_forming": False,
                "is_complete": True,
            }
            for stamp, row in candles.tail(limit).iterrows()
        ]

        # Some REST responses include a currently forming bar. Preserve it as
        # a separate, explicitly incomplete observation. It is not included in
        # the completed-candle count or technical-indicator input.
        forming = None
        if tf != "H4" and isinstance(raw, pd.DataFrame) and not raw.empty:
            delta = interval_delta(tf)
            candidate_stamp = pd.Timestamp(raw.index[-1])
            candidate_stamp = (
                candidate_stamp.tz_localize("UTC")
                if candidate_stamp.tzinfo is None else candidate_stamp.tz_convert("UTC")
            )
            if candidate_stamp <= now and candidate_stamp + delta > now:
                candidate = raw.iloc[-1]
                values = {}
                try:
                    values = {name: float(candidate[name]) for name in ("open", "high", "low", "close")}
                except (KeyError, TypeError, ValueError, OverflowError):
                    values = {}
                valid_forming = bool(
                    values
                    and all(np.isfinite(value) and value > 0 for value in values.values())
                    and values["high"] >= max(values["open"], values["close"], values["low"])
                    and values["low"] <= min(values["open"], values["close"], values["high"])
                )
                if valid_forming:
                    age_seconds = None
                    try:
                        fetched = pd.Timestamp(source_fetched_at)
                        if fetched.tzinfo is None:
                            fetched = fetched.tz_localize("UTC")
                        else:
                            fetched = fetched.tz_convert("UTC")
                        age_seconds = max(0.0, (now - fetched).total_seconds())
                    except (TypeError, ValueError):
                        pass
                    forming = {
                        "time": candidate_stamp.isoformat(),
                        **values,
                        "is_forming": True,
                        "is_complete": False,
                        "source_observation_age_seconds": age_seconds,
                        "observation_semantics": "provider REST snapshot of an unfinished OHLC interval; not a tick stream",
                    }

        return {
            "status": "available",
            "symbol": "EUR/USD",
            "provider": "Twelve Data",
            "provider_family": "twelve_data",
            "provider_instrument": "EUR/USD",
            "instrument_type": "OTC FX research price series",
            "timeframe": tf,
            "candles": rows + ([forming] if forming else []),
            "candle_count": len(rows),
            "latest_candle": forming or (rows[-1] if rows else None),
            "latest_completed_candle": rows[-1] if rows else None,
            "forming_candle": forming,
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
                "forming_candle": "A forming REST bar is a cached provider snapshot, not a continuous quote stream; age is reported separately.",
                "h4_method": "H4 is aggregated locally from four completed Twelve Data H1 candles; no other provider is used.",
            },
            "cache": {
                "provider_cache_status": source_cache_status,
                "provider_cache_age_seconds": source_cache_age,
            },
        }
    except Exception as exc:
        logger.warning("Twelve Data chart request failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail=f"Twelve Data chart data unavailable: {type(exc).__name__}",
        ) from exc


@router.get("/v6/chart-analysis")
def chart_analysis(provider: str = Query("twelve_data"), timeframe: str = Query("H1"), limit: int = Query(300, ge=1, le=1000)):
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