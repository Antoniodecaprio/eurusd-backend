"""Research-only outcome labels and volatility-scaled barrier utilities.

No trade execution is performed here. OHLC candles that touch both barriers
inside one bar are labelled ambiguous rather than assigning an invented order.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


PIP_SIZE = 0.0001


def atr_barriers(
    reference_price: float,
    atr: float,
    *,
    target_atr_multiple: float = 2.0,
    adverse_atr_multiple: float = 1.0,
    pip_size: float = PIP_SIZE,
    minimum_pips: float = 5.0,
    maximum_pips: float = 500.0,
) -> dict[str, float]:
    """Return symmetric-direction barrier distances scaled by ATR and clamped.

    Distances are bounded to prevent near-zero ATR producing unusable barriers
    or extreme volatility producing absurdly distant labels.
    """
    vals = (reference_price, atr, target_atr_multiple, adverse_atr_multiple,
            pip_size, minimum_pips, maximum_pips)
    if not all(np.isfinite(v) for v in vals):
        raise ValueError("all barrier inputs must be finite")
    if reference_price <= 0 or atr <= 0 or pip_size <= 0:
        raise ValueError("price, ATR and pip size must be positive")
    if target_atr_multiple <= 0 or adverse_atr_multiple <= 0:
        raise ValueError("ATR multiples must be positive")
    if minimum_pips <= 0 or maximum_pips < minimum_pips:
        raise ValueError("invalid pip bounds")

    min_distance, max_distance = minimum_pips * pip_size, maximum_pips * pip_size
    target = float(np.clip(atr * target_atr_multiple, min_distance, max_distance))
    adverse = float(np.clip(atr * adverse_atr_multiple, min_distance, max_distance))
    return {
        "reference_price": float(reference_price),
        "target_distance": target,
        "adverse_distance": adverse,
        "upper_barrier": float(reference_price + target),
        "lower_barrier": float(reference_price - adverse),
        "target_pips": float(target / pip_size),
        "adverse_pips": float(adverse / pip_size),
        "atr": float(atr),
    }


def classify_ohlc_first_touch(
    candles: pd.DataFrame,
    *,
    reference_price: float,
    upper_barrier: float,
    lower_barrier: float,
) -> dict[str, Any]:
    """Classify first touch using future OHLC; simultaneous same-bar touches ambiguous."""
    required = {"high", "low"}
    if candles is None or candles.empty or not required.issubset(candles.columns):
        raise ValueError("candles must contain non-empty high and low columns")
    if not all(np.isfinite(v) for v in (reference_price, upper_barrier, lower_barrier)):
        raise ValueError("barrier inputs must be finite")
    if not (0 < lower_barrier < reference_price < upper_barrier):
        raise ValueError("barriers must bracket a positive reference price")

    for timestamp, row in candles.iterrows():
        high, low = float(row["high"]), float(row["low"])
        if not np.isfinite(high) or not np.isfinite(low) or high < low:
            return {"outcome": "invalid_data", "touch_time": None,
                    "reason": "invalid_ohlc_range"}
        up_hit, down_hit = high >= upper_barrier, low <= lower_barrier
        if up_hit and down_hit:
            return {"outcome": "ambiguous", "touch_time": timestamp.isoformat()
                    if hasattr(timestamp, "isoformat") else str(timestamp),
                    "reason": "both_barriers_touched_in_same_candle"}
        if up_hit:
            return {"outcome": "buy", "touch_time": timestamp.isoformat()
                    if hasattr(timestamp, "isoformat") else str(timestamp),
                    "reason": "upper_barrier_first"}
        if down_hit:
            return {"outcome": "sell", "touch_time": timestamp.isoformat()
                    if hasattr(timestamp, "isoformat") else str(timestamp),
                    "reason": "lower_barrier_first"}
    return {"outcome": "hold", "touch_time": None,
            "reason": "neither_barrier_touched_within_horizon"}


def align_yield_spread(
    us_2y: pd.Series,
    de_2y: pd.Series,
    price_index: pd.DatetimeIndex,
    *,
    max_staleness_days: int = 7,
) -> pd.DataFrame:
    """Build timestamp-safe US-minus-German 2Y yield features.

    Inputs must contain observations indexed by their actual observation dates.
    Forward-fill is limited to max_staleness_days. This helper cannot infer
    publication timestamps; callers must shift observations to their known
    public-availability time before passing them in.
    """
    if not isinstance(price_index, pd.DatetimeIndex):
        raise ValueError("price_index must be a DatetimeIndex")
    if max_staleness_days < 0:
        raise ValueError("max_staleness_days must be non-negative")

    def clean(series: pd.Series, name: str) -> pd.Series:
        if not isinstance(series, pd.Series) or series.empty:
            raise ValueError(f"{name} series unavailable")
        out = pd.to_numeric(series, errors="coerce").dropna().sort_index()
        if not isinstance(out.index, pd.DatetimeIndex):
            raise ValueError(f"{name} index must be DatetimeIndex")
        if out.index.has_duplicates:
            out = out[~out.index.duplicated(keep="last")]
        # Standardise both series to timezone-naive UTC dates for safe merge.
        idx = out.index
        out.index = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
        return out

    us = clean(us_2y, "US 2Y").rename("us_2y")
    de = clean(de_2y, "German 2Y").rename("de_2y")
    target = price_index
    target = target.tz_convert("UTC").tz_localize(None) if target.tz is not None else target
    frame = pd.concat([us, de], axis=1).sort_index().reindex(target, method="ffill")
    age = pd.Series(target, index=target).to_frame("timestamp")
    for col in ("us_2y", "de_2y"):
        last_dates = pd.Series(
            np.where(frame[col].notna(), frame.index.astype("datetime64[ns]"), np.datetime64("NaT")),
            index=frame.index,
        )
        frame[f"{col}_age_days"] = (
            (pd.Series(frame.index, index=frame.index) - pd.to_datetime(last_dates)).dt.total_seconds() / 86400
        )
    frame["spread_us_minus_de_2y"] = frame["us_2y"] - frame["de_2y"]
    frame["spread_change_1d"] = frame["spread_us_minus_de_2y"].diff()
    frame["spread_change_5d"] = frame["spread_us_minus_de_2y"].diff(5)
    stale = (frame["us_2y_age_days"] > max_staleness_days) | (
        frame["de_2y_age_days"] > max_staleness_days
    )
    frame.loc[stale, ["spread_us_minus_de_2y", "spread_change_1d",
                      "spread_change_5d"]] = np.nan
    frame["available"] = frame["spread_us_minus_de_2y"].notna()
    frame.index = price_index
    return frame
