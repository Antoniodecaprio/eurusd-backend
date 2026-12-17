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

# Source-screened OHLC range-volatility inputs. These passed the
# Twelve Data H1 paired, fold-purged comparison against the prior weighted
# candidate (Brier/log-loss and calibration improved in all five folds).
# They are included in the V4.4 candidate model, while the overall model
# validation gate remains authoritative and currently does not pass.
SCREENED_FEATURE_COLUMNS = [
    "parkinson_vol_24",
    "garman_klass_vol_24",
    "rogers_satchell_vol_24",
    "downside_vol_24",
    "upside_vol_24",
]

# Remaining research-only candidates. They stay out of the directional model
# until separate source-matched, chronological ablations support promotion.
RESEARCH_FEATURE_COLUMNS = [
    "fracdiff_log_price_04_z72",
    "sign_entropy_48",
    "sign_transition_rate_48",
    "efficiency_ratio_24",
    "efficiency_ratio_72",
    "range_position_24",
    "range_position_72",
    "return_autocorr_24",
]
ALL_CANDIDATE_FEATURE_COLUMNS = SCREENED_FEATURE_COLUMNS + RESEARCH_FEATURE_COLUMNS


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


def _fractional_difference_weights(d: float, window: int) -> np.ndarray:
    weights = np.empty(window, dtype=float)
    weights[0] = 1.0
    for lag in range(1, window):
        weights[lag] = -weights[lag - 1] * (d - lag + 1.0) / lag
    return weights[::-1]


def _binary_entropy(probability: pd.Series) -> pd.Series:
    p = probability.clip(1e-12, 1.0 - 1e-12)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)) / np.log(2.0)
    return entropy.where(probability.notna())


def _range_position(close: pd.Series, high: pd.Series, low: pd.Series, window: int):
    prior_high = high.shift(1).rolling(window, min_periods=window).max()
    prior_low = low.shift(1).rolling(window, min_periods=window).min()
    width = (prior_high - prior_low).replace(0.0, np.nan)
    return ((close - prior_low) / width).clip(0.0, 1.0)


def build_short_term_features(frame: pd.DataFrame) -> pd.DataFrame:
    """All rolling windows are trailing and include only the current completed bar."""
    required = ("Open", "High", "Low", "Close")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing required OHLC columns: {missing}")
    out = frame.copy()
    for name in required:
        out[name] = pd.to_numeric(out[name], errors="coerce")
    valid_ohlc = (
        (out[list(required)] > 0).all(axis=1)
        & (out["High"] >= out[["Open", "Low", "Close"]].max(axis=1))
        & (out["Low"] <= out[["Open", "High", "Close"]].min(axis=1))
    )
    out.loc[~valid_ohlc, list(required)] = np.nan
    close = out["Close"].where(out["Close"] > 0)
    log_price = np.log(close)
    timestamps = None
    if isinstance(out.index, pd.DatetimeIndex):
        timestamps = pd.DatetimeIndex(pd.to_datetime(out.index, utc=True, errors="coerce"))
        hourly_steps = pd.Series(timestamps, index=out.index).diff()
        consecutive_h1 = hourly_steps.eq(pd.Timedelta(hours=1))
    else:
        # Some unit-test/offline frames have no clock index. Treat row order as
        # consecutive bars for price features, but do not invent UTC session data.
        consecutive_h1 = pd.Series(True, index=out.index, dtype=bool)
        if len(consecutive_h1):
            consecutive_h1.iloc[0] = False
    returns = log_price.diff().where(consecutive_h1)
    for horizon in (3, 6, 12, 72):
        contiguous_window = consecutive_h1.rolling(
            horizon, min_periods=horizon
        ).sum().eq(horizon)
        out[f"log_ret_{horizon}h"] = log_price.diff(horizon).where(contiguous_window)
    for window in (6, 24, 72):
        out[f"realized_vol_{window}h"] = returns.rolling(window, min_periods=window).std()
    out["volatility_ratio_6_72"] = out["realized_vol_6h"] / out["realized_vol_72h"].replace(0.0, np.nan)
    for window in (24, 72):
        slope, r_squared = _rolling_regression(log_price, returns, window)
        contiguous_window = consecutive_h1.rolling(
            window - 1, min_periods=window - 1
        ).sum().eq(window - 1)
        out[f"reg_slope_{window}_norm"] = slope.where(contiguous_window)
        out[f"reg_r2_{window}"] = r_squared.where(contiguous_window)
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
    if timestamps is not None:
        hour = pd.Series(timestamps.hour, index=out.index, dtype=float)
        weekday = pd.Series(timestamps.dayofweek, index=out.index, dtype=float)
        out["utc_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        out["utc_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        out["utc_weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
        out["utc_weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
    else:
        out[["utc_hour_sin", "utc_hour_cos", "utc_weekday_sin", "utc_weekday_cos"]] = np.nan

    # AFML-inspired fixed fractional differencing, computed only from trailing
    # log prices. The rolling z-score is also strictly backward-looking.
    frac_window = 96
    frac_weights = _fractional_difference_weights(0.4, frac_window)
    fracdiff = log_price.rolling(frac_window, min_periods=frac_window).apply(
        lambda values: float(np.dot(values, frac_weights)), raw=True
    )
    frac_contiguous = consecutive_h1.rolling(
        frac_window - 1, min_periods=frac_window - 1
    ).sum().eq(frac_window - 1)
    fracdiff = fracdiff.where(frac_contiguous)
    frac_mean = fracdiff.rolling(72, min_periods=72).mean()
    frac_std = fracdiff.rolling(72, min_periods=72).std()
    out["fracdiff_log_price_04_z72"] = (
        (fracdiff - frac_mean) / frac_std.replace(0.0, np.nan)
    )

    # Directional entropy and sign-transition rate measure choppiness, not
    # order flow. Zeros are excluded from the positive/negative proportion.
    positive = (returns > 0.0).astype(float).rolling(48, min_periods=48).sum()
    nonzero = returns.ne(0.0).astype(float).rolling(48, min_periods=48).sum()
    p_positive = (positive / nonzero.replace(0.0, np.nan)).where(nonzero > 0)
    out["sign_entropy_48"] = _binary_entropy(p_positive)
    sign = np.sign(returns)
    out["sign_transition_rate_48"] = sign.rolling(48, min_periods=48).apply(
        lambda values: float(np.mean(values[1:] != values[:-1])), raw=True
    )

    # Range-based volatility estimators use valid OHLC bars and are expressed
    # as per-hour standard deviations, without annualization.
    log_hl = np.log(out["High"] / out["Low"])
    log_co = np.log(out["Close"] / out["Open"])
    log_hc = np.log(out["High"] / out["Close"])
    log_ho = np.log(out["High"] / out["Open"])
    log_lc = np.log(out["Low"] / out["Close"])
    log_lo = np.log(out["Low"] / out["Open"])
    variance_estimators = {
        "parkinson_vol_24": log_hl.pow(2) / (4.0 * np.log(2.0)),
        "garman_klass_vol_24": 0.5 * log_hl.pow(2) - (2.0 * np.log(2.0) - 1.0) * log_co.pow(2),
        "rogers_satchell_vol_24": log_hc * log_ho + log_lc * log_lo,
    }
    for name, variance in variance_estimators.items():
        out[name] = variance.rolling(24, min_periods=24).mean().clip(lower=0.0).pow(0.5)
    out["downside_vol_24"] = returns.clip(upper=0.0).pow(2).rolling(24, min_periods=24).mean().pow(0.5)
    out["upside_vol_24"] = returns.clip(lower=0.0).pow(2).rolling(24, min_periods=24).mean().pow(0.5)

    for window in (24, 72):
        path_length = returns.abs().rolling(window, min_periods=window).sum()
        net_move = log_price.diff(window).where(
            consecutive_h1.rolling(window, min_periods=window).sum().eq(window)
        )
        out[f"efficiency_ratio_{window}"] = (
            net_move.abs() / path_length.replace(0.0, np.nan)
        ).clip(0.0, 1.0)
        out[f"range_position_{window}"] = _range_position(
            close, out["High"], out["Low"], window
        )
    out["return_autocorr_24"] = returns.rolling(24, min_periods=24).apply(
        lambda values: (
            float(np.corrcoef(values[:-1], values[1:])[0, 1])
            if np.std(values[:-1]) > 0.0 and np.std(values[1:]) > 0.0 else np.nan
        ),
        raw=True,
    )

    all_feature_columns = (
        FEATURE_COLUMNS + ALL_CANDIDATE_FEATURE_COLUMNS
    )
    out[all_feature_columns] = out[all_feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    return out
