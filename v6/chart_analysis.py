"""Causal technical overlays and chart-study levels for the V6 chart.

Calculations use completed candles only. The latest forming candle remains a
visual object and is not allowed to confirm a signal or alter ATR levels.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .technical_context import TechnicalFeatureError, build_chart_analysis


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    # Wilder RSI edge cases: zero average loss with gains is 100; a flat
    # series with zero gain and loss is neutral at 50, not missing.
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50.0)
    return rsi


def analyse_chart_candles(payload: dict[str, Any]) -> dict[str, Any]:
    """Return indicators, pivots and ATR-based research levels from chart candles."""
    rows = payload.get("candles") or []
    completed = [
        row for row in rows
        if row.get("is_forming") is not True and row.get("is_complete", True) is not False
    ]
    common = {
        "provider": payload.get("provider"),
        "provider_family": payload.get("provider_family"),
        "provider_instrument": payload.get("provider_instrument"),
        "instrument_type": payload.get("instrument_type"),
        "timeframe": payload.get("timeframe"),
        "candles": rows,
        "candle_count": payload.get("candle_count", len(completed)),
        "completed_candle_count": len(completed),
        "latest_candle": payload.get("latest_candle"),
        "latest_completed_candle": payload.get("latest_completed_candle"),
        "forming_candle": payload.get("forming_candle"),
        "latest_candle_is_forming": payload.get("latest_candle_is_forming", False),
        "retrieved_at_utc": payload.get("retrieved_at_utc"),
        "source_fetched_at_utc": payload.get("source_fetched_at_utc"),
        "source_cache_status": payload.get("source_cache_status"),
        "source_cache_age_seconds": payload.get("source_cache_age_seconds"),
        "source_semantics": payload.get("source_semantics", {}),
        "quality": payload.get("quality", {}),
        "price_basis": (
            payload.get("source_semantics", {}).get("price_basis")
            or (
                "bybit_eurusdusdt_last_trade_derivative_not_otc_spot"
                if payload.get("provider_family") == "bybit_linear"
                else "provider_completed_ohlc_not_executable_bid_ask"
            )
        ),
        "trading_enabled": False,
    }
    if len(completed) < 30:
        return {
            **common,
            "status": "warming",
            "reason": "at_least_30_completed_candles_required",
            "forming_candle_excluded": True,
        }
    frame = pd.DataFrame(completed)
    raw_completed_count = len(frame)
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    invalid_timestamp_count = int(frame["time"].isna().sum())
    invalid_numeric_count = int(frame[["open", "high", "low", "close"]].isna().any(axis=1).sum())
    frame = frame.dropna(subset=["time", "open", "high", "low", "close"])
    nonpositive = (frame[["open", "high", "low", "close"]] <= 0).any(axis=1)
    valid_ohlc = (
        (frame["high"] >= frame[["open", "close", "low"]].max(axis=1))
        & (frame["low"] <= frame[["open", "close", "high"]].min(axis=1))
    )
    invalid_ohlc_count = int((nonpositive | ~valid_ohlc).sum())
    frame = frame[~nonpositive & valid_ohlc]
    duplicate_timestamp_count = int(frame["time"].duplicated(keep="last").sum())
    frame = frame.sort_values("time").drop_duplicates("time", keep="last")
    if len(frame) < 30:
        return {**common, "status": "warming", "reason": "insufficient_valid_completed_candles", "forming_candle_excluded": True}

    close, high, low = frame["close"], frame["high"], frame["low"]
    ema20 = close.ewm(span=20, adjust=False, min_periods=20).mean()
    ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
    ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # Wilder directional movement and ADX; these are descriptive trend-strength
    # measures, not calibrated trade probabilities.
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0.0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0.0), 0.0)
    smoothed_plus_dm = plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    plus_di = 100.0 * smoothed_plus_dm / atr14.replace(0.0, np.nan)
    minus_di = 100.0 * smoothed_minus_dm / atr14.replace(0.0, np.nan)
    directional_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / directional_sum
    adx14 = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi14 = _rsi(close)
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    latest = float(close.iloc[-1])
    last = lambda series: float(series.iloc[-1]) if pd.notna(series.iloc[-1]) else None
    atr = last(atr14)
    e20, e50, e200 = last(ema20), last(ema50), last(ema200)
    rsi = last(rsi14)
    hist = last(macd_hist)
    trend_bear = e20 is not None and e50 is not None and latest < e20 < e50
    trend_bull = e20 is not None and e50 is not None and latest > e20 > e50
    momentum_bear = rsi is not None and hist is not None and rsi < 50 and hist < 0
    momentum_bull = rsi is not None and hist is not None and rsi > 50 and hist > 0
    if trend_bear and momentum_bear:
        bias = "bearish"
    elif trend_bull and momentum_bull:
        bias = "bullish"
    else:
        bias = "mixed"

    # Confirmed swing levels: a pivot is included only after two right-hand
    # candles have closed, avoiding use of a still-forming local extreme.
    swings = []
    h_values, l_values = high.to_numpy(), low.to_numpy()
    for i in range(2, len(frame) - 2):
        if h_values[i] >= max(h_values[i-2:i+3]) and h_values[i] > max(h_values[i-2:i]) and h_values[i] > max(h_values[i+1:i+3]):
            swings.append({"type": "resistance", "price": float(h_values[i]), "time": pd.Timestamp(frame.iloc[i]["time"]).isoformat()})
        if l_values[i] <= min(l_values[i-2:i+3]) and l_values[i] < min(l_values[i-2:i]) and l_values[i] < min(l_values[i+1:i+3]):
            swings.append({"type": "support", "price": float(l_values[i]), "time": pd.Timestamp(frame.iloc[i]["time"]).isoformat()})
    supports = sorted((x for x in swings if x["type"] == "support" and x["price"] < latest), key=lambda x: latest - x["price"])
    resistances = sorted((x for x in swings if x["type"] == "resistance" and x["price"] > latest), key=lambda x: x["price"] - latest)
    levels = None
    if atr is not None and atr > 0 and bias in {"bullish", "bearish"}:
        direction = 1 if bias == "bullish" else -1
        entry_reference = latest
        stop = entry_reference - direction * atr
        target = entry_reference + direction * 1.5 * atr
        levels = {
            "status": "research_only_not_executable",
            "direction": bias,
            "reference_close": entry_reference,
            "atr14": atr,
            "stop_loss_reference": stop,
            "take_profit_reference": target,
            "risk_distance_pips": atr / 0.0001,
            "reward_distance_pips": 1.5 * atr / 0.0001,
            "reward_risk_before_costs": 1.5,
            "method": "1.0x ATR stop / 1.5x ATR target from last completed close",
            "limitations": [
                "not a broker bid/ask quote",
                "spread, commission, slippage and execution rules not included",
                "not an entry instruction; structure and live broker quote confirmation required",
            ],
        }
    forming = payload.get("forming_candle")
    indicator_series = []
    for index in range(max(0, len(frame) - 5000), len(frame)):
        stamp = str(frame.iloc[index]["time"])
        indicator_series.append({
            "time": stamp,
            "ema20": float(ema20.iloc[index]) if pd.notna(ema20.iloc[index]) else None,
            "ema50": float(ema50.iloc[index]) if pd.notna(ema50.iloc[index]) else None,
            "ema200": float(ema200.iloc[index]) if pd.notna(ema200.iloc[index]) else None,
            "bollinger_middle": float(bb_mid.iloc[index]) if pd.notna(bb_mid.iloc[index]) else None,
            "bollinger_upper": float(bb_mid.iloc[index] + 2 * bb_std.iloc[index]) if pd.notna(bb_mid.iloc[index]) and pd.notna(bb_std.iloc[index]) else None,
            "bollinger_lower": float(bb_mid.iloc[index] - 2 * bb_std.iloc[index]) if pd.notna(bb_mid.iloc[index]) and pd.notna(bb_std.iloc[index]) else None,
        })
    result = {
        **common,
        "status": "available",
        "provider": payload.get("provider"),
        "provider_family": payload.get("provider_family"),
        "timeframe": payload.get("timeframe"),
        "as_of_candle": pd.Timestamp(frame.iloc[-1]["time"]).isoformat(),
        "completed_candle_count": int(len(frame)),
        "forming_candle_excluded": True,
        "forming_candle_time": forming.get("time") if isinstance(forming, dict) else None,
        "last_completed_close": latest,
        "indicator_series": indicator_series,
        "indicator_series_cap": min(5000, len(indicator_series)),
        "directional_bias": bias,
        "trend": {
            "ema20": e20, "ema50": e50, "ema200": e200,
            "price_vs_ema20": "above" if e20 is not None and latest > e20 else "below" if e20 is not None else "unavailable",
            "ema_alignment": "bearish" if e20 is not None and e50 is not None and e20 < e50 else "bullish" if e20 is not None and e50 is not None and e20 > e50 else "mixed_or_unavailable",
        },
        "momentum": {
            "rsi14": rsi,
            "macd": last(macd_line),
            "macd_signal": last(macd_signal),
            "macd_histogram": hist,
        },
        "trend_strength": {
            "adx14": last(adx14),
            "plus_di14": last(plus_di),
            "minus_di14": last(minus_di),
            "classification": (
                "strong_trend" if last(adx14) is not None and last(adx14) >= 25.0
                else "weak_or_range_bound" if last(adx14) is not None
                else "warming"
            ),
            "convention": "ADX >= 25 is a conventional descriptive threshold; not a trade trigger",
        },
        "data_quality": {
            "raw_completed_rows": int(raw_completed_count),
            "valid_completed_rows": int(len(frame)),
            "invalid_timestamp_rows_removed": int(invalid_timestamp_count),
            "invalid_numeric_rows_removed": int(invalid_numeric_count),
            "invalid_ohlc_rows_removed": int(invalid_ohlc_count),
            "duplicate_timestamp_rows_removed": int(duplicate_timestamp_count),
        },
        "volatility": {
            "atr14": atr,
            "bollinger_middle": last(bb_mid),
            "bollinger_upper": float(bb_mid.iloc[-1] + 2 * bb_std.iloc[-1]) if pd.notna(bb_mid.iloc[-1]) and pd.notna(bb_std.iloc[-1]) else None,
            "bollinger_lower": float(bb_mid.iloc[-1] - 2 * bb_std.iloc[-1]) if pd.notna(bb_mid.iloc[-1]) and pd.notna(bb_std.iloc[-1]) else None,
        },
        "structure": {
            "nearest_supports": supports[:3],
            "nearest_resistances": resistances[:3],
            "confirmed_swings_only": True,
        },
        "atr_levels": levels,
        "trading_enabled": False,
    }

    # Use the canonical V6 technical-context implementation for the extended
    # chart study family. This keeps indicator formulas and confirmed structure
    # consistent with the research engine instead of maintaining a second set
    # of formulas in the API adapter.
    try:
        canonical = build_chart_analysis(
            frame.set_index("time").sort_index(),
            include_indicator_series=True,
        )
    except TechnicalFeatureError:
        canonical = None

    if canonical:
        source_series = canonical.get("indicator_series") or {}
        series_map = {
            "ema20": "ema_20",
            "ema50": "ema_50",
            "ema200": "ema_200",
            "sma20": "sma_20",
            "sma50": "sma_50",
            "wma20": "wma_20",
            "bollinger_middle": "bollinger_middle_20",
            "bollinger_upper": "bollinger_upper_20_2",
            "bollinger_lower": "bollinger_lower_20_2",
            "keltner_middle": "keltner_middle_20",
            "keltner_upper": "keltner_upper_20_2atr",
            "keltner_lower": "keltner_lower_20_2atr",
            "donchian_upper": "donchian_upper_20",
            "donchian_lower": "donchian_lower_20",
            "parabolic_sar": "parabolic_sar",
            "ichimoku_tenkan": "ichimoku_tenkan_9",
            "ichimoku_kijun": "ichimoku_kijun_26",
            "ichimoku_span_a_unshifted": "ichimoku_span_a_unshifted",
            "ichimoku_span_b_unshifted": "ichimoku_span_b_unshifted",
            "rsi14": "rsi_14",
            "macd": "macd",
            "macd_signal": "macd_signal",
            "macd_histogram": "macd_histogram",
            "adx14": "adx_14",
            "plus_di14": "plus_di_14",
            "minus_di14": "minus_di_14",
            "stochastic_k14": "stochastic_k_14",
            "stochastic_d3": "stochastic_d_3",
            "cci20": "cci_20",
            "atr14": "atr_14",
            "rolling_vwap24": "rolling_vwap_24",
        }
        rich_rows = []
        for index, candle in enumerate(canonical.get("candles") or []):
            item = {"time": candle["time"]}
            for public_name, source_name in series_map.items():
                values = source_series.get(source_name) or []
                item[public_name] = values[index] if index < len(values) else None
            rich_rows.append(item)

        rich_structure = canonical.get("structure") or {}
        result["indicator_schema_version"] = "2.0"
        result["indicator_series"] = rich_rows
        result["indicator_series_cap"] = min(5000, len(rich_rows))
        result["indicators_latest"] = canonical.get("indicators_latest") or {}
        result["structure"].update({
            "market_structure": rich_structure.get("market_structure"),
            "market_structure_event": rich_structure.get("market_structure_event"),
            "prior_swing_trend": rich_structure.get("prior_swing_trend"),
            "latest_confirmed_swing_high": rich_structure.get("latest_confirmed_swing_high"),
            "latest_confirmed_swing_low": rich_structure.get("latest_confirmed_swing_low"),
            "confirmed_swings": rich_structure.get("confirmed_swings", []),
            "support_resistance_levels": rich_structure.get("support_resistance_levels", []),
            "fibonacci": rich_structure.get("fibonacci"),
            "previous_bar_pivots": rich_structure.get("previous_bar_pivots"),
            "confirmation_policy": rich_structure.get("confirmation_policy"),
            "support_resistance_method": rich_structure.get("support_resistance_method"),
        })
        latest_indicators = canonical.get("indicators_latest") or {}
        # Use one canonical calculation for plotted series and headline metrics.
        # The legacy calculation used different warm-up rules, so metric cards
        # could disagree with the final plotted indicator value.
        result["trend"].update({
            "ema20": latest_indicators.get("ema_20"),
            "ema50": latest_indicators.get("ema_50"),
            "ema200": latest_indicators.get("ema_200"),
        })
        result["momentum"].update({
            "rsi14": latest_indicators.get("rsi_14"),
            "macd": latest_indicators.get("macd"),
            "macd_signal": latest_indicators.get("macd_signal"),
            "macd_histogram": latest_indicators.get("macd_histogram"),
        })
        result["trend_strength"].update({
            "adx14": latest_indicators.get("adx_14"),
            "plus_di14": latest_indicators.get("plus_di_14"),
            "minus_di14": latest_indicators.get("minus_di_14"),
        })
        result["volatility"].update({
            "atr14": latest_indicators.get("atr_14"),
            "atr14_pips": (
                float(latest_indicators["atr_14"]) / 0.0001
                if latest_indicators.get("atr_14") is not None else None
            ),
            "atr_percentile_100": latest_indicators.get("atr_percentile_100"),
        })
        result["volume_semantics"] = latest_indicators.get("volume_semantics")
        result["volume_profile_24_bins"] = latest_indicators.get("volume_profile_24_bins")
        result["data_quality"]["canonical_chart_candle_count"] = canonical.get("candle_count")
    else:
        result["indicator_schema_version"] = "1.0"
        result["indicators_latest"] = {}
        result["indicator_series_cap"] = min(5000, len(indicator_series))

    result["data"] = {
        "retrieved_at_utc": payload.get("retrieved_at_utc"),
        "source_fetched_at_utc": payload.get("source_fetched_at_utc"),
        "source_cache_status": payload.get("source_cache_status"),
        "source_cache_age_seconds": payload.get("source_cache_age_seconds"),
        "quality": payload.get("quality", {}),
        "price_basis": result["price_basis"],
        "source_semantics": payload.get("source_semantics", {}),
    }
    return result
