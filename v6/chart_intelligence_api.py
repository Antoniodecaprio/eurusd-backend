"""V6 chart-intelligence API: a provenance-preserving chart contract.

The endpoint composes completed research candles with existing causal chart
studies. Forecast distributions remain owned by /v6/forecast-path; this API
links that contract rather than refitting or duplicating the forecast engine.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from v6.chart_analysis import analyse_chart_candles
from v6.market_data import MarketDataError, fetch_timeframe

router = APIRouter()


def _confirmed_swings(frame: pd.DataFrame, window: int = 2) -> list[dict[str, Any]]:
    """Return symmetric fractal pivots; each pivot is known only after right bars close."""
    high = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    times = frame.index
    pivots: list[dict[str, Any]] = []
    for i in range(window, len(frame) - window):
        left_h, right_h = high[i-window:i], high[i+1:i+window+1]
        left_l, right_l = low[i-window:i], low[i+1:i+window+1]
        if high[i] > np.max(left_h) and high[i] >= np.max(right_h):
            pivots.append({"kind": "high", "price": float(high[i]), "time": pd.Timestamp(times[i]).isoformat(), "confirmation_time": pd.Timestamp(times[i+window]).isoformat()})
        if low[i] < np.min(left_l) and low[i] <= np.min(right_l):
            pivots.append({"kind": "low", "price": float(low[i]), "time": pd.Timestamp(times[i]).isoformat(), "confirmation_time": pd.Timestamp(times[i+window]).isoformat()})
    return sorted(pivots, key=lambda item: item["time"])


def build_fibonacci_overlay(frame: pd.DataFrame) -> dict[str, Any]:
    """Build retracement/extension references from the latest confirmed swing pair."""
    pivots = _confirmed_swings(frame.tail(300))
    if len(pivots) < 2:
        return {"status": "unavailable", "reason": "two_confirmed_opposing_swings_required", "levels": []}
    pair = None
    for right in range(len(pivots) - 1, 0, -1):
        left = pivots[right - 1]
        candidate = pivots[right]
        if left["kind"] != candidate["kind"] and left["price"] != candidate["price"]:
            pair = (left, candidate)
            break
    if pair is None:
        return {"status": "unavailable", "reason": "no_confirmed_opposing_swing_pair", "levels": []}
    first, second = pair
    low_pivot, high_pivot = (first, second) if first["price"] < second["price"] else (second, first)
    low_price, high_price = float(low_pivot["price"]), float(high_pivot["price"])
    if not np.isfinite([low_price, high_price]).all() or high_price <= low_price:
        return {"status": "unavailable", "reason": "invalid_swing_range", "levels": []}
    upward = first["kind"] == "low" and second["kind"] == "high"
    direction = "upswing" if upward else "downswing"
    span = high_price - low_price
    retracements = [0.236, 0.382, 0.5, 0.618, 0.786]
    extensions = [1.0, 1.272, 1.618, 2.0, 2.618]
    if upward:
        retracement_levels = [{"ratio": r, "price": high_price - span * r, "kind": "retracement"} for r in retracements]
        extension_levels = [{"ratio": r, "price": low_price + span * r, "kind": "extension"} for r in extensions]
    else:
        retracement_levels = [{"ratio": r, "price": low_price + span * r, "kind": "retracement"} for r in retracements]
        extension_levels = [{"ratio": r, "price": high_price - span * r, "kind": "extension"} for r in extensions]
    return {
        "status": "available",
        "method": "latest_two_confirmed_opposing_fractal_swings",
        "direction": direction,
        "anchors": {"first": first, "second": second, "low": low_pivot, "high": high_pivot},
        "swing_range": span,
        "levels": retracement_levels + extension_levels,
        "limitations": ["pivot is only available after two right-hand candles close", "levels are descriptive chart references, not standalone trade signals"],
    }


def build_chart_intelligence_payload(
    frame: pd.DataFrame,
    metadata: dict[str, Any],
    *,
    timeframe: str,
    limit: int = 300,
) -> dict[str, Any]:
    """Compose the stable frontend chart contract from validated market data."""
    if frame is None or frame.empty:
        raise ValueError("chart_requires_nonempty_candles")
    ordered = frame.sort_index()
    if not ordered.index.is_unique or not ordered.index.is_monotonic_increasing:
        raise ValueError("chart_candles_must_be_unique_and_chronological")
    selected = ordered.tail(limit)
    candles = [
        {
            "time": pd.Timestamp(timestamp).isoformat(),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "is_complete": True,
            "is_forming": False,
        }
        for timestamp, row in selected.iterrows()
    ]
    analysis = analyse_chart_candles({
        "provider": metadata.get("source"),
        "provider_family": metadata.get("provider_family"),
        "timeframe": timeframe,
        "candles": candles,
    })
    quality = metadata.get("quality") or {}
    if quality.get("stale") is True:
        market_status = "stale"
    elif quality.get("market_session_status") not in (None, "open"):
        market_status = "market_closed"
    elif quality.get("ready") is True:
        market_status = "ready"
    else:
        market_status = "not_ready"
    return {
        "schema_version": "1.0",
        "service": "eurusd-v6-chart-intelligence",
        "instrument": "EUR/USD",
        "timeframe": timeframe,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "market": {
            "status": market_status,
            "candles": candles,
            "returned_candle_count": len(candles),
            "total_available_candle_count": int(len(ordered)),
            "latest_completed_candle_open_utc": candles[-1]["time"],
            "latest_completed_candle_close_utc": quality.get("last_candle_close_utc"),
            "reference_price": candles[-1]["close"],
            "price_semantics": "last_completed_research_candle_close_not_executable_bid_ask",
        },
        "provenance": {
            "source": metadata.get("source"),
            "provider_family": metadata.get("provider_family"),
            "source_role": metadata.get("source_role"),
            "selected_source": metadata.get("selected_source", metadata.get("source")),
            "alternatives_considered": metadata.get("alternatives_considered", []),
            "pairwise_discrepancies": metadata.get("pairwise_discrepancies", []),
            "source_fetched_at_utc": metadata.get("source_fetched_at_utc"),
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "provider_cache_status": metadata.get("provider_cache_status"),
            "provider_cache_age_seconds": metadata.get("provider_cache_age_seconds"),
            "persistent_snapshot_id": metadata.get("persistent_snapshot_id"),
            "quality": quality,
            "limitations": metadata.get("limitations", []),
            "broker_alignment_verified": quality.get("broker_alignment_verified", False),
        },
        "studies": analysis,
        "overlays": {
            "fibonacci": build_fibonacci_overlay(selected),
            "support_resistance": (analysis.get("structure") or {}),
            "atr_trade_references": analysis.get("atr_levels"),
        },
        "capabilities": {
            "server_calculated": ["EMA20", "EMA50", "EMA200", "RSI14", "MACD", "ADX14", "DI14", "ATR14", "Bollinger20_2", "confirmed_fractal_swings", "Fibonacci_retracement", "Fibonacci_extension"],
            "manual_chart_objects": ["trendline", "horizontal_line", "ray", "parallel_channel", "fibonacci_retracement", "fibonacci_extension", "fibonacci_fan", "fibonacci_arcs", "fibonacci_time_zones", "pitchfork", "text_annotation", "long_position", "short_position"],
            "not_claimed_as_available_without_additional_data": ["consolidated_spot_fx_volume", "exchange_order_book_depth", "footprint", "bid_ask_delta"],
        },
        "linked_analytics": {
            "forecast_path": "/v6/forecast-path",
            "currency_derived_forecast": "/v6/currency-forecast/latest?timeframe=H1&horizon_bars=72",
            "forecast_validation": "/v6/walk-forward-model-validation",
            "path_backtest": "/v6/walk-forward-path-backtest",
            "market_quality": "/v6/market-quality",
            "note": "Forecast distributions and trade-plan simulations are served by their existing endpoints; this chart contract does not recompute them.",
        },
        "trading_enabled": False,
        "execution_enabled": False,
    }


@router.get("/v6/chart-intelligence")
def chart_intelligence(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    limit: int = Query(300, ge=30, le=500),
):
    """Return chart candles, causal studies, Fibonacci objects and data provenance."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        frame, metadata = fetch_timeframe(tf, minimum_candles=300)
        return build_chart_intelligence_payload(frame, metadata, timeframe=tf, limit=limit)
    except (MarketDataError, ValueError) as exc:
        raise HTTPException(status_code=503, detail={
            "status": "unavailable",
            "reason": str(exc),
            "timeframe": tf,
            "trading_enabled": False,
        }) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail={
            "status": "error",
            "reason": type(exc).__name__,
            "timeframe": tf,
            "trading_enabled": False,
        }) from exc


@router.get("/v6/currency-forecast/latest")
def latest_currency_derived_forecast(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(72, ge=2, le=240),
    fractional_features: bool = Query(False),
    rate_spread_ablation: bool = Query(False),
):
    """Read the persisted currency-derived forecast; never fit models on request."""
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    try:
        from v6.currency_store import load_currency_forecast

        stored = load_currency_forecast(
            timeframe=tf,
            horizon_bars=horizon_bars,
            fractional_features=fractional_features,
            rate_spread_ablation=rate_spread_ablation,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail={
            "status": "unavailable",
            "reason": f"currency_forecast_store_read_failed:{type(exc).__name__}",
            "timeframe": tf,
            "horizon_bars": horizon_bars,
        }) from exc
    if not isinstance(stored, dict):
        return {
            "status": "unavailable",
            "reason": "no_persisted_currency_derived_forecast",
            "timeframe": tf,
            "horizon_bars": horizon_bars,
            "forecast": None,
            "trading_enabled": False,
        }
    forecast = stored.get("forecast")
    if not isinstance(forecast, dict):
        return {
            "status": "unavailable",
            "reason": "persisted_forecast_payload_missing",
            "timeframe": tf,
            "horizon_bars": horizon_bars,
            "issued_at": stored.get("issued_at"),
            "candle_close_at": stored.get("candle_close_at"),
            "forecast": None,
            "trading_enabled": False,
        }
    return {
        "status": "available",
        "timeframe": tf,
        "horizon_bars": horizon_bars,
        "issued_at": stored.get("issued_at"),
        "candle_close_at": stored.get("candle_close_at"),
        "validation_summary": stored.get("validation_summary"),
        "forecast": forecast,
        "provenance": {
            "source": "persisted_v6_currency_intelligence_forecast",
            "training_runs_on_request": False,
            "fractional_features": fractional_features,
            "rate_spread_ablation": rate_spread_ablation,
        },
        "trading_enabled": False,
    }
