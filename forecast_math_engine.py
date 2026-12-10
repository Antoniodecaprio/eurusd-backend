"""Research-grade mathematical components for EUR/USD v4.4.

These functions are deliberately isolated from production endpoints until
walk-forward evidence demonstrates incremental value. Inputs are chronological
log returns or prices; no function fetches data or reads future observations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t


EPS = 1e-12


def _finite_1d(values: Iterable[float], name: str, minimum: int = 1) -> np.ndarray:
    x = np.asarray(list(values), dtype=float).reshape(-1)
    if len(x) < minimum or not np.isfinite(x).all():
        raise ValueError(f"{name} requires at least {minimum} finite observations")
    return x


@dataclass
class VolatilityFit:
    status: str
    model: str
    omega: float
    alpha: float
    beta: float
    degrees_freedom: float
    last_variance: float
    long_run_variance: float | None
    log_likelihood: float | None
    observations: int
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_garch_t(log_returns: Iterable[float], min_observations: int = 250) -> dict[str, Any]:
    """Fit GARCH(1,1) with standardized Student-t shocks by constrained MLE.

    Returns a deterministic EWMA fallback when the sample or optimizer is
    inadequate. Returns/variances are in decimal-return units.
    """
    r = _finite_1d(log_returns, "log_returns", minimum=30)
    r = r - float(np.mean(r))
    if len(r) < min_observations or float(np.var(r)) <= EPS:
        lam = 0.94
        v = float(np.var(r))
        for value in r:
            v = lam * v + (1.0 - lam) * float(value * value)
        return VolatilityFit(
            "fallback", "EWMA(0.94)", max(v * (1-lam), EPS), 1-lam, lam,
            8.0, max(v, EPS), None, None, len(r),
            "insufficient_history_or_near_zero_variance",
        ).to_dict()

    sample_var = max(float(np.var(r)), 1e-8)

    # Parameterization guarantees omega>0, alpha>=0, beta>=0,
    # alpha+beta<0.995 and degrees of freedom>2.
    def unpack(theta):
        omega = math.exp(float(np.clip(theta[0], -30, 5)))
        a_raw, b_raw = math.exp(float(np.clip(theta[1], -20, 20))), math.exp(float(np.clip(theta[2], -20, 20)))
        total = 0.995 * (a_raw + b_raw) / (1.0 + a_raw + b_raw)
        alpha = total * a_raw / (a_raw + b_raw)
        beta = total * b_raw / (a_raw + b_raw)
        df = 2.05 + math.exp(float(np.clip(theta[3], -5, 5)))
        return omega, alpha, beta, df

    def objective(theta):
        omega, alpha, beta, df = unpack(theta)
        variance = max(sample_var, EPS)
        ll = 0.0
        # Standardized t has unit variance.
        for value in r:
            z = value / math.sqrt(max(variance, EPS))
            ll += (
                math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0)
                - 0.5 * math.log(math.pi * (df - 2.0))
                - 0.5 * math.log(max(variance, EPS))
                - ((df + 1.0) / 2.0) * math.log1p((z * z) / (df - 2.0))
            )
            variance = omega + alpha * value * value + beta * variance
            if not math.isfinite(variance) or variance <= EPS:
                return 1e100
        return -ll if math.isfinite(ll) else 1e100

    persistence = 0.94
    theta0 = np.array([
        math.log(sample_var * (1-persistence)),
        math.log(0.06 / 0.88),
        math.log(0.88 / 0.06),
        math.log(8.0 - 2.05),
    ])
    try:
        fit = minimize(objective, theta0, method="L-BFGS-B",
                       bounds=[(-30, 5), (-12, 5), (-12, 8), (-3, 5)],
                       options={"maxiter": 1200, "ftol": 1e-10})
        omega, alpha, beta, df = unpack(fit.x)
        variance = sample_var
        for value in r:
            variance = omega + alpha * value * value + beta * variance
        if not fit.success or not np.isfinite([omega, alpha, beta, df, variance]).all():
            raise ArithmeticError("optimizer did not produce a stable solution")
        long_run = omega / (1.0 - alpha - beta) if alpha + beta < 1 else None
        return VolatilityFit(
            "success", "GARCH(1,1)-Student-t", omega, alpha, beta, df,
            max(float(variance), EPS), long_run, float(-fit.fun), len(r),
        ).to_dict()
    except Exception as exc:
        lam = 0.94
        variance = sample_var
        for value in r:
            variance = lam * variance + (1-lam) * float(value * value)
        return VolatilityFit(
            "fallback", "EWMA(0.94)", max(variance*(1-lam), EPS),
            1-lam, lam, 8.0, max(variance, EPS), None, None, len(r),
            type(exc).__name__,
        ).to_dict()


def kalman_local_trend(log_prices: Iterable[float], process_noise: float | None = None,
                       observation_noise: float | None = None) -> dict[str, Any]:
    """Causal two-state local-linear-trend Kalman filter on log prices.

    The final level/slope use observations only through the final supplied
    point. Noise parameters are fixed from the supplied training sample.
    """
    y = _finite_1d(log_prices, "log_prices", minimum=8)
    differences = np.diff(y)
    scale = max(float(np.var(differences)), 1e-10)
    q = float(process_noise if process_noise is not None else scale * 0.02)
    r = float(observation_noise if observation_noise is not None else scale * 0.5)
    if q <= 0 or r <= 0 or not np.isfinite([q, r]).all():
        raise ValueError("Kalman noise variances must be positive and finite")

    transition = np.array([[1.0, 1.0], [0.0, 1.0]])
    observation = np.array([[1.0, 0.0]])
    process_cov = np.diag([q * 0.25, q])
    state = np.array([y[0], 0.0])
    covariance = np.diag([max(scale, 1e-8), max(scale, 1e-8)])
    levels, slopes, innovations = [], [], []

    for value in y:
        predicted_state = transition @ state
        predicted_cov = transition @ covariance @ transition.T + process_cov
        innovation = float(value - (observation @ predicted_state)[0])
        innovation_var = float((observation @ predicted_cov @ observation.T)[0, 0] + r)
        gain = (predicted_cov @ observation.T)[:, 0] / max(innovation_var, EPS)
        state = predicted_state + gain * innovation
        covariance = (np.eye(2) - np.outer(gain, observation[0])) @ predicted_cov
        covariance = 0.5 * (covariance + covariance.T)
        levels.append(float(state[0]))
        slopes.append(float(state[1]))
        innovations.append(innovation)

    return {
        "status": "success", "model": "causal_local_linear_trend",
        "level_log": levels[-1], "slope_log_per_bar": slopes[-1],
        "level_price": float(math.exp(levels[-1])),
        "slope_bps_per_bar": float(slopes[-1] * 10000.0),
        "filtered_level_log": levels, "filtered_slope_log": slopes,
        "innovation_std": float(np.std(innovations, ddof=1)),
        "observations": len(y),
    }


def classify_market_regime(log_returns: Iterable[float], lookback: int = 96) -> dict[str, Any]:
    """Transparent descriptive regime label; never treated as a forecast."""
    r = _finite_1d(log_returns, "log_returns", minimum=max(lookback, 30))
    window = r[-lookback:]
    vol = float(np.std(window, ddof=1))
    history = np.asarray([np.std(r[max(0, i-lookback):i], ddof=1)
                          for i in range(lookback, len(r)+1)], dtype=float)
    positive_history = history[np.isfinite(history) & (history > EPS)]
    vol_reference = float(np.median(positive_history)) if len(positive_history) else vol
    vol_ratio = vol / max(vol_reference, EPS)
    trend_t = float(np.mean(window) / (np.std(window, ddof=1) / math.sqrt(len(window)) + EPS))
    directional_efficiency = float(abs(np.sum(window)) / (np.sum(np.abs(window)) + EPS))
    if vol_ratio >= 1.8:
        regime = "high_volatility"
    elif abs(trend_t) >= 2.0 and directional_efficiency >= 0.20:
        regime = "trending"
    else:
        regime = "range_or_uncertain"
    return {
        "regime": regime, "realized_volatility_per_bar": vol,
        "volatility_ratio": vol_ratio, "trend_t_statistic": trend_t,
        "directional_efficiency": directional_efficiency,
        "lookback": lookback, "role": "descriptive_model_routing_feature",
    }


def simulate_price_paths(
    spot: float, drift_per_bar: float, volatility_fit: dict[str, Any],
    horizon: int, simulations: int = 5000, seed: int = 42,
) -> dict[str, Any]:
    """Simulate conditional GARCH paths with standardized Student-t shocks.

    Returns median and central 50/90% bands at each future timestamp.
    """
    if not math.isfinite(float(spot)) or spot <= 0:
        raise ValueError("spot must be positive and finite")
    if not math.isfinite(float(drift_per_bar)):
        raise ValueError("drift_per_bar must be finite")
    if not isinstance(horizon, int) or not 1 <= horizon <= 1000:
        raise ValueError("horizon must be an integer from 1 to 1000")
    if not isinstance(simulations, int) or not 500 <= simulations <= 100000:
        raise ValueError("simulations must be an integer from 500 to 100000")

    omega = max(float(volatility_fit.get("omega", 0.0)), EPS)
    alpha = max(float(volatility_fit.get("alpha", 0.06)), 0.0)
    beta = max(float(volatility_fit.get("beta", 0.90)), 0.0)
    variance0 = max(float(volatility_fit.get("last_variance", 1e-6)), EPS)
    df = max(float(volatility_fit.get("degrees_freedom", 8.0)), 2.05)
    if alpha + beta >= 1.0:
        raise ValueError("GARCH persistence must be below one")

    rng = np.random.default_rng(seed)
    shocks = student_t.rvs(df, size=(simulations, horizon), random_state=rng)
    shocks *= math.sqrt((df - 2.0) / df)
    variance = np.full(simulations, variance0, dtype=float)
    log_price = np.full(simulations, math.log(float(spot)), dtype=float)
    paths = np.empty((simulations, horizon), dtype=float)
    for step in range(horizon):
        innovation = np.sqrt(np.maximum(variance, EPS)) * shocks[:, step]
        log_price += float(drift_per_bar) + innovation
        paths[:, step] = np.exp(np.clip(log_price, -50, 50))
        variance = omega + alpha * innovation * innovation + beta * variance

    quantiles = np.quantile(paths, [0.05, 0.25, 0.50, 0.75, 0.95], axis=0)
    result = {
        "status": "success", "simulations": simulations, "horizon_bars": horizon,
        "median": quantiles[2].tolist(), "lower_50": quantiles[1].tolist(),
        "upper_50": quantiles[3].tolist(), "lower_90": quantiles[0].tolist(),
        "upper_90": quantiles[4].tolist(),
        "p_final_above_spot": float(np.mean(paths[:, -1] > spot)),
        "simulation_method": "GARCH(1,1)-Student-t conditional paths",
        "random_seed": seed,
    }
    if include_samples:
        result["samples"] = paths.tolist()
    return result


def crps_ensemble(actual: float, samples: Iterable[float]) -> float:
    """Empirical CRPS: E|X-y| - 0.5 E|X-X'|, O(n log n)."""
    x = np.sort(_finite_1d(samples, "samples", minimum=2))
    if not math.isfinite(float(actual)):
        raise ValueError("actual must be finite")
    first = float(np.mean(np.abs(x - actual)))
    n = len(x)
    coefficients = 2.0 * np.arange(1, n + 1) - n - 1.0
    pair_half = float(np.sum(coefficients * x) / (n * n))
    return first - pair_half


def forecast_metrics(actual: Iterable[float], predicted: Iterable[float],
                     lower_50: Iterable[float] | None = None,
                     upper_50: Iterable[float] | None = None,
                     lower_90: Iterable[float] | None = None,
                     upper_90: Iterable[float] | None = None,
                     origin_prices: Iterable[float] | None = None) -> dict[str, Any]:
    """Point and interval metrics for aligned chronological forecast outcomes."""
    y = _finite_1d(actual, "actual", minimum=2)
    p = _finite_1d(predicted, "predicted", minimum=2)
    if len(y) != len(p):
        raise ValueError("actual and predicted must have equal lengths")
    error = p - y
    result = {
        "sample_count": len(y), "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error * error))),
        "bias": float(np.mean(error)),
    }
    if origin_prices is not None:
        origin = _finite_1d(origin_prices, "origin_prices", minimum=2)
        if len(origin) != len(y):
            raise ValueError("origin_prices must align with actual and predicted")
        result["directional_accuracy"] = float(
            np.mean(np.sign(p - origin) == np.sign(y - origin))
        )
    for label, low, high, target in (
        ("50", lower_50, upper_50, 0.50), ("90", lower_90, upper_90, 0.90)
    ):
        if low is None or high is None:
            continue
        lo, hi = _finite_1d(low, f"lower_{label}", minimum=2), _finite_1d(high, f"upper_{label}", minimum=2)
        if len(lo) != len(y) or len(hi) != len(y) or np.any(lo > hi):
            raise ValueError(f"{label}% interval arrays must align and lower<=upper")
        result[f"coverage_{label}"] = float(np.mean((y >= lo) & (y <= hi)))
        result[f"mean_width_{label}"] = float(np.mean(hi - lo))
        alpha = 1.0 - target
        below = np.maximum(lo - y, 0.0)
        above = np.maximum(y - hi, 0.0)
        result[f"winkler_{label}"] = float(np.mean((hi - lo) + (2.0 / alpha) * (below + above)))
    return result


def inverse_loss_weights(out_of_sample_losses: dict[str, float],
                         temperature: float = 1.0) -> dict[str, float]:
    """Softmax weights from strictly out-of-sample losses; lower is better."""
    if not out_of_sample_losses or temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("losses and a positive finite temperature are required")
    names, losses = [], []
    for name, value in out_of_sample_losses.items():
        loss = float(value)
        if math.isfinite(loss) and loss >= 0:
            names.append(str(name))
            losses.append(loss)
    if not names:
        raise ValueError("at least one finite non-negative loss is required")
    values = np.asarray(losses, dtype=float)
    logits = -(values - np.min(values)) / float(temperature)
    logits -= np.max(logits)
    weights = np.exp(logits)
    weights /= np.sum(weights)
    return {name: float(weight) for name, weight in zip(names, weights)}


def purged_walk_forward_splits(index: Iterable[Any], target_end_times: Iterable[Any],
                               min_train: int, test_size: int, step: int | None = None):
    """Yield expanding chronological folds, purging training targets crossing test start."""
    import pandas as pd

    idx = pd.DatetimeIndex(pd.to_datetime(index, utc=True, errors="coerce"))
    ends = pd.to_datetime(list(target_end_times), utc=True, errors="coerce")
    if len(idx) != len(ends) or min_train < 2 or test_size < 1:
        raise ValueError("index/target_end_times must align; train/test sizes must be positive")
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError("index must be strictly chronological and unique")
    stride = int(step or test_size)
    if stride < 1:
        raise ValueError("step must be positive")
    for test_start in range(min_train, len(idx) - test_size + 1, stride):
        test_end = test_start + test_size
        boundary = idx[test_start]
        train_positions = np.arange(test_start)
        train_positions = train_positions[ends[:test_start] < boundary]
        if len(train_positions) < min_train:
            continue
        yield train_positions, np.arange(test_start, test_end)
