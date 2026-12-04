"""Descriptive technical context for V6 forecast paths.

Indicators are reported as features, not independent directional votes. All
calculations use completed OHLC candles supplied by the caller.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class TechnicalFeatureError(ValueError):
    """Invalid or insufficient OHLC input."""


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    result = 100 - 100 / (1 + rs)
    result = result.mask((loss == 0) & (gain > 0), 100.0)
    result = result.mask((gain == 0) & (loss > 0), 0.0)
    return result


def build_technical_context(candles: pd.DataFrame) -> dict[str, Any]:
    """Calculate trend, momentum, volatility and reversal context without voting.

    Expects chronological completed candles with high, low and close. Values
    are descriptive and must not be interpreted as calibrated probabilities.
    """
    required = {"high", "low", "close"}
    if candles is None or not isinstance(candles, pd.DataFrame) or not required.issubset(candles.columns):
        raise TechnicalFeatureError("ohlc_requires_high_low_close_columns")
    frame = candles.copy().sort_index()
    for col in required:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=list(required))
    frame = frame.loc[(frame["close"] > 0) & (frame["high"] >= frame["low"])]
    if len(frame) < 60:
        raise TechnicalFeatureError("technical_context_requires_at_least_60_valid_candles")

    high, low, close = frame["high"], frame["low"], frame["close"]
    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False, min_periods=60).mean()
    rsi = _rsi(close)
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_safe = atr.replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper, bb_lower = bb_mid + 2 * bb_std, bb_mid - 2 * bb_std
    latest = len(frame) - 1
    price = float(close.iloc[-1])
    atr_now = float(atr.iloc[-1])
    if not np.isfinite([price, atr_now]) .all() or atr_now <= 0:
        raise TechnicalFeatureError("technical_indicators_not_estimable")

    def value(series: pd.Series) -> float | None:
        item = series.iloc[-1]
        return float(item) if pd.notna(item) and np.isfinite(item) else None

    e20, e50, e200 = value(ema20), value(ema50), value(ema200)
    rsi_now, adx_now = value(rsi), value(adx)
    pdi, mdi = value(plus_di), value(minus_di)
    hist_now, hist_prev = value(macd_hist), value(macd_hist.iloc[:-1])
    upper, lower = value(bb_upper), value(bb_lower)
    bb_width = ((upper - lower) / price) if upper is not None and lower is not None else None
    atr_pct = atr_now / price
    atr_history = atr.dropna().tail(100)
    atr_percentile = float((atr_history <= atr_now).mean()) if len(atr_history) >= 20 else None

    aligned_up = bool(e20 is not None and e50 is not None and price > e20 > e50)
    aligned_down = bool(e20 is not None and e50 is not None and price < e20 < e50)
    long_term_up = bool(e200 is not None and price > e200)
    long_term_down = bool(e200 is not None and price < e200)
    if aligned_up and long_term_up:
        trend_state = "bullish_alignment"
    elif aligned_down and long_term_down:
        trend_state = "bearish_alignment"
    elif aligned_up or aligned_down:
        trend_state = "mixed_timeframe_alignment"
    else:
        trend_state = "range_or_transition"

    # Trend strength is an ADX descriptor, not a probability of continuation.
    trend_strength = (
        "strong" if adx_now is not None and adx_now >= 25
        else "developing" if adx_now is not None and adx_now >= 18
        else "weak_or_ranging" if adx_now is not None else "unavailable"
    )
    reversal_flags = []
    if rsi_now is not None and (rsi_now >= 70 or rsi_now <= 30):
        reversal_flags.append("rsi_extreme")
    if upper is not None and price >= upper:
        reversal_flags.append("upper_bollinger_extension")
    if lower is not None and price <= lower:
        reversal_flags.append("lower_bollinger_extension")
    if hist_now is not None and hist_prev is not None and hist_now * hist_prev < 0:
        reversal_flags.append("macd_histogram_zero_cross")
    if e20 is not None and abs(price - e20) >= 2 * atr_now:
        reversal_flags.append("price_extended_from_ema20")

    return {
        "status": "descriptive_only",
        "calibration": "technical indicators are not probabilities and do not independently generate a trade signal",
        "latest_completed_candle": frame.index[-1].isoformat() if hasattr(frame.index[-1], "isoformat") else str(frame.index[-1]),
        "price": price,
        "trend": {
            "state": trend_state,
            "strength": trend_strength,
            "adx_14": adx_now,
            "plus_di_14": pdi,
            "minus_di_14": mdi,
            "ema_20": e20,
            "ema_50": e50,
            "ema_200": e200,
            "ema_alignment_up": aligned_up,
            "ema_alignment_down": aligned_down,
        },
        "momentum": {
            "rsi_14": rsi_now,
            "macd": value(macd_line),
            "macd_signal": value(macd_signal),
            "macd_histogram": hist_now,
        },
        "volatility": {
            "atr_14_price": atr_now,
            "atr_14_pips": atr_now * 10000.0,
            "atr_fraction": atr_pct,
            "atr_percentile_100": atr_percentile,
            "bollinger_upper_20_2": upper,
            "bollinger_lower_20_2": lower,
            "bollinger_width_fraction": bb_width,
        },
        "reversal_risk_flags": reversal_flags,
        "reversal_risk_state": "elevated_context" if reversal_flags else "no_extreme_flag",
        "lookback_candles": int(len(frame)),
    }
