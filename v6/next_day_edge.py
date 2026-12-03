"""Next-day forecast edge research utilities.

This module is deliberately isolated from production forecast selection.
It defines volatility-scaled first-passage labels, conservative OHLC
ambiguity handling, prequential strategy scoring, and timestamp-safe
US-minus-German 2Y yield-spread features. It does not place trades.
"""
from __future__ import annotations

from typing import Any, Mapping
import numpy as np
import pandas as pd

PIP_SIZE = 0.0001
OUTCOME_CLASSES = ("buy", "sell", "hold", "ambiguous")


def atr_from_ohlc(candles: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder-style ATR using only current and prior completed OHLC bars."""
    required = {"high", "low", "close"}
    if candles is None or not required.issubset(candles.columns):
        raise ValueError("OHLC candles require high, low and close")
    if period < 2:
        raise ValueError("period must be >= 2")
    high = pd.to_numeric(candles["high"], errors="coerce")
    low = pd.to_numeric(candles["low"], errors="coerce")
    close = pd.to_numeric(candles["close"], errors="coerce")
    previous = close.shift(1)
    tr = pd.concat([(high - low), (high - previous).abs(),
                    (low - previous).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def volatility_barriers(
    reference_price: float, atr_price: float, *,
    atr_multiple: float = 1.0, min_pips: float = 20.0,
    max_pips: float = 250.0,
) -> dict[str, float]:
    """Symmetric EUR/USD barriers scaled to ATR and bounded for comparability."""
    values = (reference_price, atr_price, atr_multiple, min_pips, max_pips)
    if not all(np.isfinite(v) for v in values):
        raise ValueError("barrier inputs must be finite")
    if reference_price <= 0 or atr_price <= 0 or atr_multiple <= 0:
        raise ValueError("price, ATR and ATR multiple must be positive")
    if min_pips <= 0 or max_pips < min_pips:
        raise ValueError("invalid pip bounds")
    distance_pips = float(np.clip(atr_price * atr_multiple / PIP_SIZE,
                                  min_pips, max_pips))
    distance = distance_pips * PIP_SIZE
    return {"upper": reference_price + distance,
            "lower": reference_price - distance,
            "distance_pips": distance_pips,
            "atr_price": float(atr_price),
            "atr_multiple": float(atr_multiple)}


def classify_ohlc_first_touch(
    future: pd.DataFrame, *, reference_price: float,
    upper: float, lower: float,
) -> dict[str, Any]:
    """Classify first barrier touch from OHLC; same-bar dual touch is ambiguous.

    If both barriers are crossed in one candle, candle OHLC cannot reveal the
    intrabar ordering. The label is therefore 'ambiguous', never guessed.
    """
    if future is None or future.empty:
        return {"outcome": "unresolved", "bars_to_event": None}
    required = {"high", "low"}
    if not required.issubset(future.columns):
        raise ValueError("future candles require high and low")
    if not (0 < lower < reference_price < upper):
        raise ValueError("barriers must straddle a positive reference price")
    for i, row in enumerate(future.itertuples(index=False)):
        high = float(getattr(row, "high"))
        low = float(getattr(row, "low"))
        hit_up, hit_down = high >= upper, low <= lower
        if hit_up and hit_down:
            return {"outcome": "ambiguous", "bars_to_event": i + 1}
        if hit_up:
            return {"outcome": "buy", "bars_to_event": i + 1}
        if hit_down:
            return {"outcome": "sell", "bars_to_event": i + 1}
    return {"outcome": "hold", "bars_to_event": len(future)}


def attach_yield_spread(
    price_frame: pd.DataFrame, us_2y: pd.Series, de_2y: pd.Series, *,
    max_staleness: str = "5D",
) -> pd.DataFrame:
    """Attach last-known US2Y-DE2Y yields without looking ahead.

    Inputs must have timezone-aware or consistently naive DatetimeIndexes.
    Yields are forward-carried only from observations at or before each price
    timestamp and are rejected when older than max_staleness.
    """
    if not isinstance(price_frame.index, pd.DatetimeIndex):
        raise ValueError("price frame needs a DatetimeIndex")
    if not isinstance(us_2y.index, pd.DatetimeIndex) or not isinstance(de_2y.index, pd.DatetimeIndex):
        raise ValueError("yield series need DatetimeIndexes")
    if price_frame.index.tz != us_2y.index.tz or price_frame.index.tz != de_2y.index.tz:
        raise ValueError("price and yield timestamps must use matching timezone conventions")

    def clean(series: pd.Series, name: str) -> pd.DataFrame:
        values = pd.to_numeric(series, errors="coerce").dropna()
        values = values[~values.index.duplicated(keep="last")].sort_index()
        return pd.DataFrame({name: values.to_numpy()}, index=values.index)

    left = price_frame.copy()
    left["__timestamp"] = left.index
    left = left.sort_values("__timestamp")
    us = clean(us_2y, "us_2y")
    de = clean(de_2y, "de_2y")
    right = us.join(de, how="outer").sort_index().reset_index(names="yield_timestamp")
    merged = pd.merge_asof(left.reset_index(drop=True), right,
        left_on="__timestamp", right_on="yield_timestamp",
        direction="backward", tolerance=pd.Timedelta(max_staleness))
    merged["us_de_2y_spread"] = merged["us_2y"] - merged["de_2y"]
    merged["spread_change_1d"] = merged["us_de_2y_spread"].diff()
    merged["spread_change_5d"] = merged["us_de_2y_spread"].diff(5)
    rolling_mean = merged["us_de_2y_spread"].rolling(60, min_periods=20).mean()
    rolling_std = merged["us_de_2y_spread"].rolling(60, min_periods=20).std()
    merged["spread_zscore_60"] = (
        (merged["us_de_2y_spread"] - rolling_mean) /
        rolling_std.replace(0, np.nan)
    )
    merged["yield_data_age"] = merged["__timestamp"] - merged["yield_timestamp"]
    return merged.set_index("__timestamp").drop(columns=["yield_timestamp"])


def score_strategy_forecasts(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Score next-day direction forecasts against actual binary outcomes."""
    usable = []
    for row in rows:
        try:
            p = float(row["probability_up"])
            y = int(row["actual_up"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(p) and 0 <= p <= 1 and y in (0, 1):
            usable.append((p, y))
    if not usable:
        return {"status": "insufficient_evidence", "n": 0}
    p = np.clip(np.asarray([r[0] for r in usable]), 1e-9, 1 - 1e-9)
    y = np.asarray([r[1] for r in usable], dtype=float)
    brier = float(np.mean((p - y) ** 2))
    baseline_p = float(y.mean())
    baseline_brier = float(np.mean((baseline_p - y) ** 2))
    return {
        "status": "provisional" if len(y) < 30 else "evaluated",
        "n": int(len(y)),
        "directional_accuracy": float(np.mean((p >= 0.5) == (y == 1))),
        "brier_score": brier,
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "climatology_brier_score": baseline_brier,
        "brier_skill_score": (
            float(1.0 - brier / baseline_brier) if baseline_brier > 0 else None
        ),
        "mean_probability_up": float(p.mean()),
        "observed_up_frequency": baseline_p,
        "evidence_rule": "at least 30 non-overlapping matured next-day forecasts before evaluated status",
        "trading_enabled": False,
    }
