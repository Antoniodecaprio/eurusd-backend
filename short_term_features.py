"""Causal H1 EUR/USD return, volatility, regression and candle features."""
from __future__ import annotations
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "log_ret_3h", "log_ret_6h", "log_ret_12h", "log_ret_72h",
    "realized_vol_6h", "realized_vol_72h", "volatility_ratio_6_72",
    "reg_slope_24_norm", "reg_r2_24", "reg_slope_72_norm", "reg_r2_72",
    "candle_close_location", "candle_body_fraction", "candle_wick_imbalance",
    "utc_hour_sin", "utc_hour_cos", "utc_weekday_sin", "utc_weekday_cos",
]

def _rolling_regression(log_price: pd.Series, returns: pd.Series, window: int):
    x = np.arange(window, dtype=float)
    centered = x - x.mean()
    denominator = float(np.dot(centered, centered))
    slope = log_price.rolling(window, min_periods=window).apply(
        lambda values: float(np.dot(centered, values - values.mean()) / denominator),
        raw=True,
    )
    time_index = pd.Series(np.arange(len(log_price), dtype=float), index=log_price.index)
    r_squared = log_price.rolling(window, min_periods=window).corr(time_index).pow(2).clip(0.0, 1.0)
    vol = returns.rolling(window, min_periods=window).std()
    return (slope / vol.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan), r_squared

def build_short_term_features(frame: pd.DataFrame) -> pd.DataFrame:
    """All rolling windows are trailing and include only the current completed bar."""
    required = ("Open", "High", "Low", "Close")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required OHLC columns: {missing}")
    out = frame.copy()
    for name in required:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    close = out["Close"].where(out["Close"] > 0)
    log_price = np.log(close)
    returns = log_price.diff()
    for horizon in (3, 6, 12, 72):
        out[f"log_ret_{horizon}h"] = log_price.diff(horizon)
    for window in (6, 24, 72):
        out[f"realized_vol_{window}h"] = returns.rolling(window, min_periods=window).std()
    out["volatility_ratio_6_72"] = out["realized_vol_6h"] / out["realized_vol_72h"].replace(0.0, np.nan)
    for window in (24, 72):
        slope, r_squared = _rolling_regression(log_price, returns, window)
        out[f"reg_slope_{window}_norm"] = slope
        out[f"reg_r2_{window}"] = r_squared
    candle_range = (out["High"] - out["Low"]).where(
        (out["High"] > 0) & (out["Low"] > 0) & (out["High"] >= out["Low"])
    )
    body = (out["Close"] - out["Open"]).abs()
    upper_wick = out["High"] - out[["Open", "Close"]].max(axis=1)
    lower_wick = out[["Open", "Close"]].min(axis=1) - out["Low"]
    valid_range = candle_range.where(candle_range > 0)
    out["candle_close_location"] = ((out["Close"] - out["Low"]) / valid_range).clip(0.0, 1.0)
    out["candle_body_fraction"] = (body / valid_range).clip(0.0, 1.0)
    out["candle_wick_imbalance"] = ((upper_wick - lower_wick) / valid_range).clip(-1.0, 1.0)
    timestamps = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True, errors="coerce"))
    hour = pd.Series(timestamps.hour, index=out.index, dtype=float)
    weekday = pd.Series(timestamps.dayofweek, index=out.index, dtype=float)
    out["utc_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["utc_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["utc_weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
    out["utc_weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return out
