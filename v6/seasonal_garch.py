"""H1 zero-drift paths with DST-aware intraday seasonality and GARCH volatility.

Uses only completed candles supplied by the caller. The intraday seasonal clock
is New York local time (IANA timezone), with a distinct FX week-open bucket.
This is a research range model, not a directional model or a broker quote.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

WEEK_OPEN = 24
MIN_RETURNS = 300
SEASONAL_SHRINKAGE_PRIOR_COUNT = 24
SEASONAL_TIMEZONE = "America/New_York"


def _conditional_variance(e2: np.ndarray, alpha: float, beta: float, initial: float) -> np.ndarray:
    """h[t] uses only squared innovations observed strictly before t."""
    omega = (1.0 - alpha - beta) * initial
    h = np.empty(len(e2) + 1, dtype=float)
    h[0] = initial
    for t in range(len(e2)):
        h[t + 1] = omega + alpha * e2[t] + beta * h[t]
    return h


def _fit(e: np.ndarray) -> tuple[float, float, float]:
    e2 = np.asarray(e, dtype=float) ** 2
    initial = float(np.mean(e2))
    if not np.isfinite(initial) or initial <= 1e-14:
        raise ValueError("seasonal_garch_invalid_initial_variance")

    def loss(parameters):
        alpha, beta = map(float, parameters)
        if alpha < 0 or beta < 0 or alpha + beta >= 0.999:
            return 1e100
        h = _conditional_variance(e2, alpha, beta, initial)[:-1]
        if not np.isfinite(h).all() or (h <= 1e-14).any():
            return 1e100
        return float(np.sum(np.log(h) + e2 / h))

    result = minimize(
        loss, np.array([0.05, 0.90]), method="Nelder-Mead",
        options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 500},
    )
    if not result.success:
        raise ValueError("seasonal_garch_optimizer_failed")
    alpha, beta = map(float, result.x)
    if (not np.isfinite([alpha, beta]).all() or alpha < 0 or beta < 0
            or alpha + beta >= 0.999):
        raise ValueError("seasonal_garch_optimizer_parameters_invalid")
    return initial, alpha, beta


def _hour_buckets(opens: pd.DatetimeIndex) -> np.ndarray:
    gaps = np.diff(opens.asi8)
    # A normal FX weekend closure is approximately 48 hours; shorter gaps
    # are missing bars/provider outages, not a separate seasonal bucket.
    weekend = gaps >= pd.Timedelta(hours=36).value
    if np.any(gaps > pd.Timedelta(hours=2).value) & np.any(~weekend & (gaps > pd.Timedelta(hours=2).value)):
        raise ValueError("seasonal_garch_unexpected_missing_candle_gap")
    # The bucket is based on the current candle's New York local start time.
    # tz_convert uses the historical DST offset for each timestamp, so 13:00
    # New York remains the same session hour in both EST and EDT.
    local_hours = opens.tz_convert(SEASONAL_TIMEZONE).hour
    return np.where(weekend, WEEK_OPEN, local_hours[1:]).astype(int)


def simulate_seasonal_garch(
    candles: pd.DataFrame, future_close_times, *, simulations: int = 5000, seed=None,
    return_diagnostics: bool = False,
):
    if not isinstance(candles, pd.DataFrame) or "close" not in candles:
        raise ValueError("seasonal_garch_close_column_required")
    close = pd.to_numeric(candles["close"], errors="coerce").to_numpy(dtype=float)
    opens = pd.DatetimeIndex(pd.to_datetime(candles.index, utc=True))
    if len(close) <= MIN_RETURNS:
        raise ValueError("seasonal_garch_insufficient_history")
    if not opens.is_monotonic_increasing or opens.has_duplicates:
        raise ValueError("seasonal_garch_timestamps_not_unique_chronological")
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("seasonal_garch_invalid_close")
    if simulations < 100:
        raise ValueError("seasonal_garch_invalid_simulation_count")

    returns = np.diff(np.log(close))
    if not np.isfinite(returns).all() or float(np.var(returns)) <= 1e-14:
        raise ValueError("seasonal_garch_degenerate_returns")
    buckets = _hour_buckets(opens)
    overall = float(np.mean(returns ** 2))
    seasonal = np.ones(25, dtype=float)
    counts = np.bincount(buckets, minlength=25)
    fallback = []
    for bucket in range(25):
        selected = returns[buckets == bucket]
        if len(selected) >= 20:
            raw_factor = np.sqrt(float(np.mean(selected ** 2)) / overall)
            shrinkage = float(len(selected) / (len(selected) + SEASONAL_SHRINKAGE_PRIOR_COUNT))
            seasonal[bucket] = np.exp(shrinkage * np.log(max(raw_factor, 1e-8)))
        else:
            fallback.append(bucket)
    seasonal = np.maximum(seasonal, 0.2)
    # Keep the weighted average seasonal variance at one. This makes the
    # filtered GARCH process preserve the unconditional training variance.
    seasonal_normalizer = float(np.sqrt(np.average(seasonal[buckets] ** 2)))
    if not np.isfinite(seasonal_normalizer) or seasonal_normalizer <= 0:
        raise ValueError("seasonal_garch_invalid_seasonal_normalizer")
    seasonal /= seasonal_normalizer

    adjusted = returns / seasonal[buckets]
    initial, alpha, beta = _fit(adjusted)
    conditional = _conditional_variance(adjusted ** 2, alpha, beta, initial)
    # h[t] is the variance known before adjusted return[t].
    standardized = adjusted / np.sqrt(conditional[:-1])
    standardized -= float(np.mean(standardized))
    z_sd = float(np.std(standardized))
    if not np.isfinite(z_sd) or z_sd <= 1e-10:
        raise ValueError("seasonal_garch_degenerate_standardized_residuals")
    standardized /= z_sd

    closes = pd.DatetimeIndex(pd.to_datetime(future_close_times, utc=True))
    if len(closes) == 0 or not closes.is_monotonic_increasing:
        raise ValueError("seasonal_garch_invalid_future_times")
    starts = closes - pd.Timedelta(hours=1)
    previous = pd.DatetimeIndex([opens[-1]]).append(starts[:-1])
    rng = np.random.default_rng(seed)
    paths = np.empty((simulations, len(starts)), dtype=float)
    level = np.full(simulations, np.log(close[-1]), dtype=float)
    variance = np.full(simulations, conditional[-1], dtype=float)
    omega = (1.0 - alpha - beta) * initial
    for step, start in enumerate(starts):
        gap = start - previous[step]
        if gap > pd.Timedelta(hours=36):
            bucket = WEEK_OPEN
        elif gap > pd.Timedelta(hours=2):
            raise ValueError("seasonal_garch_unexpected_future_gap")
        else:
            bucket = int(start.tz_convert(SEASONAL_TIMEZONE).hour)
        shock = np.sqrt(variance) * rng.choice(standardized, simulations)
        level += seasonal[bucket] * shock
        paths[:, step] = np.exp(level)
        variance = omega + alpha * shock ** 2 + beta * variance

    if not np.isfinite(paths).all() or (paths <= 0).any():
        raise ValueError("seasonal_garch_simulated_path_invalid")
    diagnostics = {
        "alpha": alpha, "beta": beta, "standardized_residual_count": int(len(standardized)),
        "seasonal_bucket_counts": counts.tolist(), "seasonal_fallback_buckets": fallback,
        "seasonal_factors": seasonal.tolist(), "week_open_bucket": WEEK_OPEN,
        "seasonal_time_basis": SEASONAL_TIMEZONE + "_local_hour_dst_aware",
        "seasonal_shrinkage_prior_count": SEASONAL_SHRINKAGE_PRIOR_COUNT,
        "seasonal_factors_normalized_mean_square": float(np.average(seasonal[buckets] ** 2)),
        "session_factor_scope": "single_New_York_local_hour_profile; London_and_Tokyo_effects_not_separately_identified",
        "event_effects_status": "not_modeled",
        "event_effects_limitation": "No historical point-in-time macro release calendar and first-release archive is connected to this volatility fit; do not add current calendar events as retrospective features.",
    }
    return (paths, diagnostics) if return_diagnostics else paths
