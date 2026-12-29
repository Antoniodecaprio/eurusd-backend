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
from v6.data_quality import interval_delta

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
        if (left["kind"] != candidate["kind"]
                and left["price"] != candidate["price"]
                and left["time"] != candidate["time"]):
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
    if not isinstance(limit, int) or isinstance(limit, bool) or not 30 <= limit <= 500:
        raise ValueError("chart_limit_must_be_between_30_and_500")
    required = {"open", "high", "low", "close"}
    if not required.issubset(frame.columns):
        raise ValueError("chart_candles_missing_ohlc_columns")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("chart_candles_must_be_unique_and_chronological")
    try:
        parsed_index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise ValueError("chart_candle_timestamps_must_be_valid") from exc
    if parsed_index.has_duplicates or not parsed_index.is_monotonic_increasing:
        raise ValueError("chart_candles_must_be_unique_and_chronological")
    ordered = frame.copy()
    ordered.index = parsed_index
    values = ordered[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("chart_ohlc_must_be_positive_and_finite")
    opens, highs, lows, closes = (values[:, i] for i in range(4))
    if ((highs < np.maximum.reduce([opens, lows, closes])).any()
            or (lows > np.minimum.reduce([opens, highs, closes])).any()):
        raise ValueError("chart_ohlc_relationships_invalid")
    ordered[["open", "high", "low", "close"]] = values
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
    # Keep sufficient historical warm-up for long-lookback studies (notably
    # EMA200), even when the visible chart requests fewer than 200 bars.
    analysis_frame = ordered.tail(max(limit, 500))
    analysis_candles = [
        {
            "time": pd.Timestamp(timestamp).isoformat(),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "is_complete": True,
            "is_forming": False,
        }
        for timestamp, row in analysis_frame.iterrows()
    ]
    analysis = analyse_chart_candles({
        "provider": metadata.get("source"),
        "provider_family": metadata.get("provider_family"),
        "timeframe": timeframe,
        "candles": analysis_candles,
    })
    visible_times = {row["time"] for row in candles}
    analysis["indicator_series"] = [
        row for row in analysis.get("indicator_series", [])
        if row.get("time") in visible_times
    ]
    analysis["indicator_warmup_candle_count"] = len(analysis_candles)
    quality = metadata.get("quality") or {}
    stale_fallback = bool(
        metadata.get("stale_cache_fallback")
        or quality.get("stale") is True
        or quality.get("source_cache_fallback") is True
    )
    session_status = str(quality.get("market_session_status") or "").strip().lower()
    if stale_fallback:
        market_status = "stale"
    elif session_status in {"closed", "market_closed", "weekend", "holiday"}:
        market_status = "market_closed"
    elif quality.get("ready") is True:
        market_status = "ready"
    else:
        market_status = "not_ready"
    reported_close = (
        quality.get("last_candle_close_utc")
        or metadata.get("last_completed_candle_close_utc")
    )
    expected_close = selected.index[-1] + interval_delta(timeframe)
    expected_close = pd.Timestamp(expected_close).tz_convert("UTC")
    reported_close_stamp = None
    alignment_difference_seconds = None
    if reported_close:
        try:
            reported_close_stamp = pd.Timestamp(reported_close)
            reported_close_stamp = (
                reported_close_stamp.tz_localize("UTC")
                if reported_close_stamp.tzinfo is None
                else reported_close_stamp.tz_convert("UTC")
            )
            alignment_difference_seconds = float(
                (expected_close - reported_close_stamp).total_seconds()
            )
        except (TypeError, ValueError):
            reported_close_stamp = None
    if reported_close_stamp is None:
        alignment_status = "unverified"
    elif abs(alignment_difference_seconds) < 1.0:
        alignment_status = "aligned"
    else:
        alignment_status = "mismatch"
    latest_close = expected_close.isoformat()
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
            "latest_completed_candle_close_utc": latest_close,
            "reference_price": candles[-1]["close"],
            "alignment_key": latest_close,
            "alignment_semantics": "join_forecast_origin_to_last_completed_candle_close_utc_not_candle_open",
            "forecast_origin_alignment": {
                "status": alignment_status,
                "expected_forecast_origin_utc": latest_close,
                "provider_reported_candle_close_utc": reported_close,
                "difference_seconds": alignment_difference_seconds,
            },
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
            "stale_cache_fallback": stale_fallback,
            "market_session_status": quality.get("market_session_status", "unknown"),
            "last_completed_candle_close_utc": latest_close,
            "limitations": metadata.get("limitations", []),
            "broker_alignment_verified": quality.get("broker_alignment_verified", False),
        },
        "studies": analysis,
        "overlays": {
            "fibonacci": build_fibonacci_overlay(ordered.tail(300)),
            "support_resistance": (analysis.get("structure") or {}),
            "atr_trade_references": analysis.get("atr_levels"),
        },
        "capabilities": {
            "server_calculated": [
                "EMA20", "EMA50", "EMA200", "RSI14", "MACD", "ADX14", "DI14",
                "ATR14", "Bollinger20_2", "confirmed_fractal_swings",
                "Fibonacci_retracement", "Fibonacci_extension",
            ],
            "manual_chart_objects": [
                {"type": "trendline", "category": "lines"},
                {"type": "horizontal_line", "category": "lines"},
                {"type": "ray", "category": "lines"},
                {"type": "vertical_line", "category": "lines"},
                {"type": "parallel_channel", "category": "channels"},
                {"type": "regression_trend", "category": "channels"},
                {"type": "rectangle", "category": "shapes"},
                {"type": "ellipse", "category": "shapes"},
                {"type": "arrow", "category": "annotations"},
                {"type": "text_annotation", "category": "annotations"},
                {"type": "price_range", "category": "measurement"},
                {"type": "date_range", "category": "measurement"},
                {"type": "long_position", "category": "risk_reward"},
                {"type": "short_position", "category": "risk_reward"},
                {"type": "fibonacci_retracement", "category": "fibonacci"},
                {"type": "fibonacci_extension", "category": "fibonacci"},
                {"type": "fibonacci_fan", "category": "fibonacci"},
                {"type": "fibonacci_arcs", "category": "fibonacci"},
                {"type": "fibonacci_time_zones", "category": "fibonacci"},
                {"type": "fibonacci_channel", "category": "fibonacci"},
                {"type": "pitchfork", "category": "andrews_pitchfork"},
                {"type": "schiff_pitchfork", "category": "andrews_pitchfork"},
                {"type": "gann_fan", "category": "gann"},
                {"type": "gann_box", "category": "gann"},
                {"type": "elliott_wave_labels", "category": "wave_analysis"},
            ],
            "manual_objects_are_client_drawings": True,
            "not_claimed_as_available_without_additional_data": [
                "consolidated_spot_fx_volume", "exchange_order_book_depth",
                "footprint", "bid_ask_delta", "reliable_spot_fx_vwap",
            ],
        },
        "linked_analytics": {
            "forecast_path": "/v6/forecast-path",
            "currency_derived_forecast": "/v6/research/currency-forecast?timeframe=H1&horizon_bars=72",
            "forecast_validation": "/v6/forecast-validation",
            "adaptive_accuracy": "/v6/adaptive-accuracy",
            "outcome_validation": "/v6/outcome-validation",
            "outcome_probabilities": "/v6/outcome-probabilities",
            "market_quality": "/v6/market-quality",
            "provider_selected_chart_candles": "/v6/chart-candles",
            "provider_selected_chart_analysis": "/v6/chart-analysis",
            "synthetic_fx_status": "/v6/synthetic-fx/status",
            "synthetic_fx_candles": "/v6/synthetic-fx/candles",
            "synthetic_fx_comparison": "/v6/synthetic-fx/compare",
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

