"""Causal, price-action-only market-structure context for EUR/USD.

This module does NOT observe a consolidated FX order book, executed aggressor
volume, or true absorption. It reports OHLC-derived proxies explicitly and is
advisory only: it must not alter the production forecast probability or signal.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) else None


def _true_range(frame):
    previous_close = frame["Close"].shift(1)
    return pd.concat([
        frame["High"] - frame["Low"],
        (frame["High"] - previous_close).abs(),
        (frame["Low"] - previous_close).abs(),
    ], axis=1).max(axis=1)


def _confirmed_pivots(frame, left=2, right=2):
    highs = frame["High"].to_numpy(dtype=float)
    lows = frame["Low"].to_numpy(dtype=float)
    pivots = []
    for i in range(left, len(frame) - right):
        high_window = highs[i-left:i+right+1]
        low_window = lows[i-left:i+right+1]
        if highs[i] >= np.max(high_window) and highs[i] > np.max(highs[i-left:i]):
            pivots.append({"side": "above", "price": float(highs[i]), "position": i})
        if lows[i] <= np.min(low_window) and lows[i] < np.min(lows[i-left:i]):
            pivots.append({"side": "below", "price": float(lows[i]), "position": i})
    return pivots


def _cluster_levels(pivots, side, spot, tolerance, minimum_touches=2, limit=4):
    candidates = sorted((p for p in pivots if p["side"] == side), key=lambda x: x["price"])
    clusters = []
    for pivot in candidates:
        match = next((c for c in clusters if abs(pivot["price"] - c["mean"]) <= tolerance), None)
        if match is None:
            prices = [pivot["price"]]
            clusters.append({"prices": prices, "mean": float(np.mean(prices))})
        else:
            match["prices"].append(pivot["price"])
            match["mean"] = float(np.mean(match["prices"]))
    output = []
    for cluster in clusters:
        price = float(np.mean(cluster["prices"]))
        if len(cluster["prices"]) < minimum_touches:
            continue
        if side == "above" and price <= spot:
            continue
        if side == "below" and price >= spot:
            continue
        output.append({
            "side": side,
            "price": round(price, 5),
            "touch_count": len(cluster["prices"]),
            "distance_pips": round(abs(price - spot) * 10000.0, 1),
            "evidence": "repeated_confirmed_OHLC_pivots",
        })
    output.sort(key=lambda item: item["distance_pips"])
    return output[:limit]


def analyze_market_structure(ohlc, max_bars=240):
    """Build descriptive liquidity/flow proxies from completed OHLC candles."""
    unavailable = {
        "status": "unavailable",
        "method": "OHLC_price_action_proxies",
        "data_quality": {
            "true_order_book_available": False,
            "executed_bid_ask_volume_available": False,
            "volume_confirmation_available": False,
            "limitations": [
                "Spot FX has no single consolidated order book.",
                "OHLC pivots are structural liquidity proxies, not observed resting orders.",
                "Candle close-location pressure is not aggressor-side order flow.",
            ],
        },
        "liquidity_zones": {"above": [], "below": []},
        "recent_sweeps": [],
        "pressure": None,
        "absorption_proxy": None,
    }
    if not isinstance(ohlc, pd.DataFrame) or ohlc.empty:
        return unavailable
    frame = ohlc.copy()
    aliases = {str(c).strip().lower(): c for c in frame.columns}
    required = ["open", "high", "low", "close"]
    if any(c not in aliases for c in required):
        return unavailable
    frame = frame.rename(columns={
        aliases["open"]: "Open", aliases["high"]: "High",
        aliases["low"]: "Low", aliases["close"]: "Close",
    })
    for column in ["Open", "High", "Low", "Close"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    valid = (
        (frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)
        & (frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1))
        & (frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1))
    )
    frame = frame.loc[valid].tail(max_bars).copy()
    if len(frame) < 30:
        result = dict(unavailable)
        result["status"] = "insufficient_history"
        result["data_quality"] = dict(unavailable["data_quality"])
        result["data_quality"]["valid_candles"] = int(len(frame))
        return result

    spot = float(frame["Close"].iloc[-1])
    atr = _finite(_true_range(frame).rolling(14, min_periods=14).mean().iloc[-1])
    if atr is None or atr <= 0:
        result = dict(unavailable)
        result["status"] = "insufficient_volatility_history"
        return result

    tolerance = max(0.15 * atr, 0.0002)
    pivots = _confirmed_pivots(frame)
    above = _cluster_levels(pivots, "above", spot, tolerance)
    below = _cluster_levels(pivots, "below", spot, tolerance)

    prior_high = frame["High"].shift(1).rolling(20, min_periods=20).max()
    prior_low = frame["Low"].shift(1).rolling(20, min_periods=20).min()
    bearish = (frame["High"] > prior_high) & (frame["Close"] < prior_high)
    bullish = (frame["Low"] < prior_low) & (frame["Close"] > prior_low)
    sweep_rows = []
    for i in range(max(20, len(frame) - 24), len(frame)):
        if bool(bearish.iloc[i]):
            sweep_rows.append({
                "type": "bearish_rejection_after_high_sweep",
                "timestamp": str(frame.index[i]),
                "reference_price": round(float(prior_high.iloc[i]), 5),
                "wick_excursion_pips": round(max(0.0, float(frame["High"].iloc[i] - prior_high.iloc[i])) * 10000.0, 1),
            })
        elif bool(bullish.iloc[i]):
            sweep_rows.append({
                "type": "bullish_rejection_after_low_sweep",
                "timestamp": str(frame.index[i]),
                "reference_price": round(float(prior_low.iloc[i]), 5),
                "wick_excursion_pips": round(max(0.0, float(prior_low.iloc[i] - frame["Low"].iloc[i])) * 10000.0, 1),
            })

    last = frame.iloc[-1]
    candle_range = max(float(last["High"] - last["Low"]), 1e-12)
    close_location = float(np.clip((last["Close"] - last["Low"]) / candle_range, 0.0, 1.0))
    body_fraction = float(abs(last["Close"] - last["Open"]) / candle_range)
    signed_pressure = float((2.0 * close_location - 1.0) * body_fraction)

    volume_column = aliases.get("volume") or aliases.get("tick_volume")
    volume_available = False
    volume_ratio = None
    if volume_column is not None and volume_column in frame.columns:
        volume = pd.to_numeric(frame[volume_column], errors="coerce")
        baseline = _finite(volume.rolling(24, min_periods=12).median().iloc[-1])
        current_volume = _finite(volume.iloc[-1])
        if current_volume is not None and baseline is not None and baseline > 0:
            volume_ratio = round(current_volume / baseline, 3)
            volume_available = True

    range_ratio = float(candle_range / atr)
    absorption_proxy = {
        "detected": bool(range_ratio >= 1.5 and body_fraction <= 0.30),
        "range_to_atr": round(range_ratio, 3),
        "body_fraction": round(body_fraction, 3),
        "volume_ratio_to_24bar_median": volume_ratio,
        "interpretation": "range_expansion_with_small_body_proxy_not_confirmed_absorption",
    }
    return {
        "status": "available",
        "method": "OHLC_price_action_proxies",
        "forecast_role": "advisory_context_only_not_used_to_change_probability_or_signal",
        "as_of": str(frame.index[-1]),
        "spot_reference": round(spot, 5),
        "atr_14": round(atr, 6),
        "liquidity_zones": {"above": above, "below": below},
        "recent_sweeps": sweep_rows[-8:],
        "pressure": {
            "close_location_value": round(close_location, 3),
            "body_fraction_of_range": round(body_fraction, 3),
            "signed_pressure_proxy": round(signed_pressure, 3),
            "interpretation": (
                "buying_pressure_proxy" if signed_pressure > 0.15 else
                "selling_pressure_proxy" if signed_pressure < -0.15 else
                "balanced_or_indeterminate"
            ),
        },
        "absorption_proxy": absorption_proxy,
        "data_quality": {
            "valid_candles": int(len(frame)),
            "true_order_book_available": False,
            "executed_bid_ask_volume_available": False,
            "volume_confirmation_available": bool(volume_available),
            "volume_field": str(volume_column) if volume_available else None,
            "volume_semantics": (
                "provider_volume_unverified_as_exchange_traded_volume"
                if volume_available else "unavailable"
            ),
            "limitations": [
                "Spot FX has no single consolidated order book.",
                "OHLC pivots are structural liquidity proxies, not observed resting orders.",
                "Close-location pressure is not aggressor-side order flow.",
                "Absorption cannot be confirmed without trade/quote-level data.",
            ],
        },
        "forecast_role": "advisory_context_only_not_used_to_change_probability_or_signal",
    }
