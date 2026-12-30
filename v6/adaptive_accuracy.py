"""Nested walk-forward adaptive accuracy research for EUR/USD.

Hyperparameters are selected using an inner chronological validation segment
inside each outer training prefix. The selected configuration is then scored
on the next unseen horizon. No production model is mutated or promoted.

Performance design
------------------
A candidate forecast made from ``logs[:t]`` depends only on the data before
``t``. It does not depend on which outer origin is scoring it, and the drift
and volatility statistics inside it do not depend on the horizon (the horizon
only scales them in closed form). The previous implementation nevertheless
rebuilt every forecast from scratch (``np.diff``, ``np.quantile``, ``np.var``
on overlapping slices) for each outer origin, candidate and inner origin, which
was roughly 65,000 scalar forecasts for one default H1 run.

This version

1. computes the horizon-independent statistics once per origin, vectorised;
2. builds every candidate forecast, price error and Brier input once per
   (horizon, origin) as arrays;
3. reuses those arrays for candidate scoring, probability calibration and the
   random-walk baseline (which is simply the zero-drift row of the same grid).

The candidate grid, horizons, inner/outer validation origins, selection rule,
calibration, leakage protection and response schema are unchanged. The
transcendental functions still come from ``math`` so probabilities and prices
match the scalar reference bit for bit; see
``test_adaptive_accuracy_equivalence.py`` for the comparison against the
previous implementation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from math import ceil, erf, exp, log, sqrt
from typing import Any, Callable

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from .market_data import fetch_timeframe
from .probabilistic_forecast import BAR_MINUTES, ForecastModelError

router = APIRouter()
PIP = 0.0001
DRIFT_SHRINKAGES = (0.0, 0.25, 0.5, 0.75, 1.0)
VOLATILITY_WINDOWS = (50, 100, 200)
DRIFT_WINDOW = 200
INNER_START_FRACTION = 0.55
INNER_MIN_START = 200
MAX_INNER_ORIGINS = 80
MIN_INNER_ORIGINS = 10
_SQRT2 = sqrt(2.0)
_WINSOR_QUANTILES = (0.05, 0.95)
_CHUNK_ROWS = 1024  # bounds temporary memory when gathering rolling windows


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _forecast(train: np.ndarray, horizon: int, shrinkage: float, vol_window: int) -> tuple[float, float, float]:
    """Return log-price mean, variance and raw probability above current price.

    Scalar reference implementation. The fast path below reproduces it in bulk;
    this version is still used for origins that do not yet have a full window
    of history and by the equivalence tests.
    """
    returns = np.diff(train)
    if len(returns) < 30:
        raise ValueError("insufficient_returns")
    drift_window = min(200, len(returns))
    recent = returns[-drift_window:]
    drift = float(np.mean(recent)) * shrinkage
    sample = returns[-min(vol_window, len(returns)):]
    # Winsorise only the volatility estimator; retain the actual returns for drift.
    lo, hi = np.quantile(sample, [0.05, 0.95])
    robust = np.clip(sample, lo, hi)
    variance = float(np.var(robust, ddof=1)) * horizon
    if not np.isfinite(variance) or variance <= 1e-14:
        variance = max(float(np.var(sample, ddof=1)) * horizon, 1e-14)
    mean = float(train[-1] + horizon * drift)
    probability = _normal_cdf((mean - float(train[-1])) / sqrt(variance))
    return mean, variance, float(np.clip(probability, 1e-6, 1 - 1e-6))


def _platt_fit(probabilities: list[float], outcomes: list[float]) -> dict[str, Any]:
    """Fit a regularised two-parameter logistic calibration map on past forecasts."""
    if len(probabilities) < 30:
        return {"method": "identity_insufficient_history", "slope": 1.0, "intercept": 0.0, "n": len(probabilities)}
    x = np.log(np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6) /
               np.clip(1 - np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6))
    y = np.asarray(outcomes, dtype=float)
    design = np.column_stack([np.ones(len(x)), x])
    beta = np.array([0.0, 1.0])
    penalty = np.diag([1e-4, 1e-3])
    for _ in range(40):
        z = np.clip(design @ beta, -25, 25)
        fitted = 1.0 / (1.0 + np.exp(-z))
        weights = np.maximum(fitted * (1 - fitted), 1e-6)
        gradient = design.T @ (fitted - y) + penalty @ (beta - np.array([0.0, 1.0]))
        hessian = (design.T * weights) @ design + penalty
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        beta -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return {
        "method": "regularised_platt_scaling",
        "slope": float(beta[1]),
        "intercept": float(beta[0]),
        "n": int(len(x)),
    }


def _calibrate(probability: float, calibration: dict[str, Any]) -> float:
    if calibration["method"] == "identity_insufficient_history":
        return probability
    z = calibration["intercept"] + calibration["slope"] * log(probability / (1 - probability))
    z = float(np.clip(z, -25, 25))
    return float(1.0 / (1.0 + exp(-z)))


def _candidate_score(logs: np.ndarray, origins: list[int], horizon: int,
                     shrinkage: float, vol_window: int) -> dict[str, float]:
    """Scalar reference scorer. No longer on the hot path; kept for tests and audits."""
    errors, briers = [], []
    for origin in origins:
        mean, variance, probability = _forecast(logs[:origin], horizon, shrinkage, vol_window)
        actual = float(logs[origin + horizon - 1])
        actual_price, predicted_price = exp(actual), exp(mean)
        errors.append(abs(predicted_price - actual_price) / PIP)
        briers.append((probability - float(actual > logs[origin - 1])) ** 2)
    return {
        "mae_pips": float(np.mean(errors)),
        "brier": float(np.mean(briers)),
        "n": int(len(errors)),
    }


# --------------------------------------------------------------------------- #
# Bulk (vectorised) forecast machinery
# --------------------------------------------------------------------------- #

def _apply(func: Callable[[float], float], values: np.ndarray) -> np.ndarray:
    """Apply a ``math`` function element-wise so results equal the scalar reference exactly."""
    flat = np.ascontiguousarray(values, dtype=float).ravel()
    out = np.fromiter(map(func, flat.tolist()), dtype=float, count=flat.size)
    return out.reshape(np.shape(values))


def _origin_statistics(returns: np.ndarray, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Horizon-independent forecast inputs for every origin, computed in bulk.

    For the training set ``logs[:origin]`` (whose returns are
    ``returns[:origin - 1]``) this returns:

    * ``drift_mean``      - mean of the last ``DRIFT_WINDOW`` returns, shape (K,)
    * ``robust_variance`` - winsorised per-bar variance for each volatility
      window, shape (len(VOLATILITY_WINDOWS), K)
    * ``short``           - origins without a full window of history. Their
      values here are placeholders; the caller fills them with the scalar
      ``_forecast`` so edge-case behaviour is unchanged.
    """
    n_returns = origins - 1
    widest = max(DRIFT_WINDOW, *VOLATILITY_WINDOWS)
    short = n_returns < widest
    drift_mean = np.zeros(len(origins))
    robust_variance = np.ones((len(VOLATILITY_WINDOWS), len(origins)))
    full = np.flatnonzero(~short)
    windows = sorted(set(VOLATILITY_WINDOWS) | {DRIFT_WINDOW})
    for start in range(0, len(full), _CHUNK_ROWS):
        rows = full[start:start + _CHUNK_ROWS]
        ends = n_returns[rows]
        for window in windows:
            # Row i is returns[ends[i] - window : ends[i]], i.e. only data before the origin.
            sample = np.ascontiguousarray(returns[(ends - window)[:, None] + np.arange(window)])
            if window == DRIFT_WINDOW:
                drift_mean[rows] = sample.mean(axis=1)
            if window in VOLATILITY_WINDOWS:
                lo, hi = np.quantile(sample, _WINSOR_QUANTILES, axis=1)
                robust = np.clip(sample, lo[:, None], hi[:, None])
                robust_variance[VOLATILITY_WINDOWS.index(window), rows] = robust.var(axis=1, ddof=1)
    return drift_mean, robust_variance, short


@dataclass
class _CandidateTables:
    """Every candidate forecast for one horizon.

    ``S`` rows are drift shrinkages (grid first, then a zero-drift row if the
    grid does not already contain one), ``W`` the volatility windows and ``K``
    the sorted forecast origins (training set ``logs[:origin]``).
    """

    origins: np.ndarray          # (K,)
    mean_log: np.ndarray         # (S, K)  forecast log price
    variance: np.ndarray         # (W, K)  forecast variance over the horizon
    probability: np.ndarray      # (S, W, K) raw P(price above last observation)
    predicted_price: np.ndarray  # (S, K)
    error_pips: np.ndarray       # (S, K)  |forecast - realised| in pips
    actual_price: np.ndarray     # (K,)
    outcome: np.ndarray          # (K,)    1.0 if the target is above the last observation

    def positions(self, origins: Any) -> np.ndarray:
        origins = np.asarray(origins)
        pos = np.searchsorted(self.origins, origins)
        clipped = np.minimum(pos, len(self.origins) - 1)
        if not np.array_equal(self.origins[clipped], origins):
            raise RuntimeError("origin_missing_from_candidate_table")
        return pos


def _candidate_tables(
    logs: np.ndarray,
    returns: np.ndarray,
    origins: np.ndarray,
    horizon: int,
    drift_mean: np.ndarray,
    robust_variance: np.ndarray,
    short: np.ndarray,
    shrinkages: list[float],
) -> _CandidateTables:
    last = logs[origins - 1]
    actual_log = logs[origins + horizon - 1]
    with np.errstate(all="ignore"):
        drift = drift_mean[None, :] * np.asarray(shrinkages, dtype=float)[:, None]
        mean_log = last[None, :] + horizon * drift
        variance = robust_variance * horizon
        # Same degenerate-variance fallback as the scalar reference (rare: flat price feeds).
        degenerate = ~np.isfinite(variance) | (variance <= 1e-14)
        for j, k in zip(*np.nonzero(degenerate)):
            n = int(origins[k]) - 1
            sample = returns[n - min(VOLATILITY_WINDOWS[j], n):n]
            variance[j, k] = max(float(np.var(sample, ddof=1)) * horizon, 1e-14)
        z = (mean_log[:, None, :] - last[None, None, :]) / np.sqrt(variance)[None, :, :]
        probability = np.clip(0.5 * (1.0 + _apply(erf, z / _SQRT2)), 1e-6, 1 - 1e-6)

    for k in np.flatnonzero(short):
        train = logs[:origins[k]]
        for si, shrinkage in enumerate(shrinkages):
            for wi, window in enumerate(VOLATILITY_WINDOWS):
                m, v, p = _forecast(train, horizon, shrinkage, window)
                mean_log[si, k], variance[wi, k], probability[si, wi, k] = m, v, p

    predicted_price = _apply(exp, mean_log)
    actual_price = _apply(exp, actual_log)
    return _CandidateTables(
        origins=origins,
        mean_log=mean_log,
        variance=variance,
        probability=probability,
        predicted_price=predicted_price,
        error_pips=np.abs(predicted_price - actual_price[None, :]) / PIP,
        actual_price=actual_price,
        outcome=(actual_log > last).astype(float),
    )


def _plan_origins(n_logs: int, horizon: int, minimum_training_candles: int,
                  max_origins: int) -> tuple[list[int], list[tuple[int, np.ndarray]]]:
    """Outer origins and, for each, its inner validation origins (no model evaluation)."""
    outer_origins = list(range(minimum_training_candles, n_logs - horizon + 1, horizon))
    if len(outer_origins) > max_origins:
        stride = int(np.ceil(len(outer_origins) / max_origins))
        outer_origins = outer_origins[::stride]
    plan = []
    for outer in outer_origins:
        inner_start = max(INNER_MIN_START, int(outer * INNER_START_FRACTION))
        inner = np.arange(inner_start, outer - horizon + 1, horizon)[-MAX_INNER_ORIGINS:]
        plan.append((outer, inner))
    return outer_origins, plan


def _metrics(records: list[dict[str, float]]) -> dict[str, Any]:
    if not records:
        return {"status": "insufficient_evaluable_forecasts", "n": 0}
    actual = np.asarray([r["actual_price"] for r in records])
    predicted = np.asarray([r["predicted_price"] for r in records])
    error_pips = (predicted - actual) / PIP
    outcomes = np.asarray([r["outcome"] for r in records])
    probabilities = np.clip(np.asarray([r["probability"] for r in records]), 1e-8, 1 - 1e-8)
    result: dict[str, Any] = {
        "status": "evaluated",
        "n": int(len(records)),
        "mae_pips": float(np.mean(np.abs(error_pips))),
        "rmse_pips": float(np.sqrt(np.mean(error_pips ** 2))),
        "bias_pips": float(np.mean(error_pips)),
        "brier_score": float(np.mean((probabilities - outcomes) ** 2)),
        "log_loss": float(-np.mean(outcomes * np.log(probabilities) +
                                    (1 - outcomes) * np.log(1 - probabilities))),
        "directional_accuracy": float(np.mean((probabilities >= 0.5) == outcomes)),
        "mean_predicted_probability_up": float(probabilities.mean()),
        "observed_up_frequency": float(outcomes.mean()),
    }
    for level, z in (("50", 0.6744897501960817), ("90", 1.6448536269514722)):
        covered, widths = [], []
        for row in records:
            sd = sqrt(row["variance"])
            lo, hi = row["mean_log"] - z * sd, row["mean_log"] + z * sd
            actual_log = log(row["actual_price"])
            covered.append(float(lo <= actual_log <= hi))
            widths.append((exp(hi) - exp(lo)) / PIP)
        result[f"coverage_{level}"] = float(np.mean(covered))
        result[f"mean_interval_width_{level}_pips"] = float(np.mean(widths))
    return result


def _reliability(records: list[dict[str, float]], bins: int = 10) -> list[dict[str, Any]]:
    if not records:
        return []
    p = np.asarray([r["probability"] for r in records])
    y = np.asarray([r["outcome"] for r in records])
    edges = np.linspace(0, 1, bins + 1)
    output = []
    for i in range(bins):
        mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if mask.any():
            output.append({
                "lower": float(edges[i]), "upper": float(edges[i + 1]),
                "n": int(mask.sum()), "mean_probability": float(p[mask].mean()),
                "observed_frequency": float(y[mask].mean()),
            })
    return output


def _ms(seconds: float) -> float:
    return round(seconds * 1000.0, 1)




def _finite_sample_conformal_quantile(
    nonconformity_scores: list[float] | np.ndarray,
    *,
    nominal_coverage: float,
    minimum_samples: int = 30,
) -> dict[str, Any]:
    """Finite-sample split-conformal expansion from strictly prior residual scores.

    Returns the higher order statistic at ceil((n+1)*coverage). If that rank
    exceeds n, no finite adjustment exists and the result remains unavailable.
    """
    coverage = float(nominal_coverage)
    if not np.isfinite(coverage) or not 0.0 < coverage < 1.0:
        raise ValueError("nominal_coverage_must_be_between_zero_and_one")
    values = np.asarray(nonconformity_scores, dtype=float).reshape(-1)
    values = values[np.isfinite(values) & (values >= 0.0)]
    n = int(len(values))
    if n < int(minimum_samples):
        return {
            "status": "insufficient_calibration_sample",
            "n": n,
            "minimum_samples": int(minimum_samples),
            "adjustment_log_price": None,
            "finite_sample_rank_1_based": None,
        }
    rank = int(ceil((n + 1) * coverage))
    if rank > n:
        return {
            "status": "no_finite_conformal_quantile",
            "n": n,
            "minimum_samples": int(minimum_samples),
            "adjustment_log_price": None,
            "finite_sample_rank_1_based": rank,
        }
    adjustment = float(np.partition(values, rank - 1)[rank - 1])
    return {
        "status": "calibrated",
        "n": n,
        "minimum_samples": int(minimum_samples),
        "adjustment_log_price": adjustment,
        "finite_sample_rank_1_based": rank,
        "method": "finite_sample_higher_order_statistic",
    }


def _aci_update_alpha(
    alpha: float,
    *,
    target_miscoverage: float,
    observed_miss: bool,
    learning_rate: float = 0.05,
    minimum_alpha: float = 0.01,
    maximum_alpha: float = 0.90,
) -> float:
    """Prequential ACI update: reduce alpha after a miss, increase it after a hit."""
    values = [alpha, target_miscoverage, learning_rate, minimum_alpha, maximum_alpha]
    if not np.isfinite(values).all() or not 0.0 < minimum_alpha < maximum_alpha < 1.0:
        raise ValueError("invalid_aci_update_parameters")
    if not 0.0 < target_miscoverage < 1.0 or learning_rate <= 0:
        raise ValueError("invalid_aci_target_or_learning_rate")
    updated = float(alpha) + float(learning_rate) * (
        float(target_miscoverage) - float(bool(observed_miss))
    )
    return float(np.clip(updated, minimum_alpha, maximum_alpha))


def _range_nonconformity(actual_log: float, lower_log: float, upper_log: float) -> float:
    """Nonnegative log-price expansion needed to include the realised value."""
    if not np.isfinite([actual_log, lower_log, upper_log]).all() or lower_log > upper_log:
        raise ValueError("invalid_range_nonconformity_inputs")
    return float(max(lower_log - actual_log, actual_log - upper_log, 0.0))


def _range_pinball(actual_log: float, forecast_log: float, quantile: float) -> float:
    # Transform both log-price values back to EUR/USD before converting the
    # quantile loss to pips; this avoids treating one log basis point as one pip.
    error_pips = (exp(float(actual_log)) - exp(float(forecast_log))) / PIP
    return float(max(quantile * error_pips, (quantile - 1.0) * error_pips))



def adaptive_accuracy_validation(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    minimum_training_candles: int = 400,
    max_origins: int = 80,
    horizons: list[int] | None = None,
) -> dict[str, Any]:
    """Nested walk-forward tuning, probability calibration and untouched outer scoring."""
    clock = time.perf_counter
    started = clock()
    tf = timeframe.upper()
    defaults = {"M15": [1, 4, 16], "H1": [1, 4, 12, 24], "H4": [1, 2, 6], "D1": [1, 5, 10]}
    if tf not in defaults:
        raise ValueError("unsupported_timeframe")
    if minimum_training_candles < 300 or max_origins < 5:
        raise ValueError("minimum_training_candles_must_be_at_least_300_and_max_origins_at_least_5")
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_completed_candles")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ForecastModelError("timestamps_must_be_unique_datetime_index")
    prices_all = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(prices_all) & (prices_all > 0)
    prices = prices_all[valid]
    timestamps = frame.index[valid]
    if len(prices) <= minimum_training_candles + 30:
        raise ForecastModelError("insufficient_history_for_nested_validation")
    logs = np.log(prices)
    returns = np.diff(logs)
    selected_horizons = sorted(set(int(h) for h in (horizons or defaults[tf])))
    if not selected_horizons or any(h < 1 or h > 168 for h in selected_horizons):
        raise ValueError("invalid_horizons")

    # 1. Plan every outer/inner origin. Bookkeeping only: nothing is forecast yet.
    plans = {h: _plan_origins(len(logs), h, minimum_training_candles, max_origins)
             for h in selected_horizons}
    needed: dict[int, np.ndarray] = {}
    for h, (_, plan) in plans.items():
        usable = [np.append(inner, outer) for outer, inner in plan if len(inner) >= MIN_INNER_ORIGINS]
        if usable:
            needed[h] = np.unique(np.concatenate(usable))
    planned_at = clock()

    # 2. Horizon-independent statistics, once per distinct origin across all horizons.
    all_origins = np.empty(0, dtype=int)
    if needed:
        all_origins = np.unique(np.concatenate(list(needed.values())))
        drift_mean, robust_variance, short = _origin_statistics(returns, all_origins)
    statistics_at = clock()

    # The random-walk baseline is the zero-drift row of the same grid.
    shrinkages = list(DRIFT_SHRINKAGES)
    if 0.0 not in shrinkages:
        shrinkages.append(0.0)
    baseline_row = shrinkages.index(0.0)
    n_grid, n_windows = len(DRIFT_SHRINKAGES), len(VOLATILITY_WINDOWS)
    table_seconds = scoring_seconds = 0.0

    horizon_output: dict[str, Any] = {}
    for horizon in selected_horizons:
        outer_origins, plan = plans[horizon]
        adaptive_records: list[dict[str, float]] = []
        baseline_records: list[dict[str, float]] = []
        selected_counts: dict[str, int] = {}
        selected_by_origin: list[dict[str, Any]] = []
        calibration_methods: dict[str, int] = {}
        range_calibration_records: list[dict[str, Any]] = []
        range_evaluations: dict[int, list[dict[str, Any]]] = {50: [], 90: []}
        no_change_range_evaluations: dict[int, list[dict[str, Any]]] = {50: [], 90: []}
        aci_alpha = {50: 0.50, 90: 0.10}
        aci_alpha_history: dict[int, list[float]] = {50: [], 90: []}
        range_calibration_minimum = 30
        range_calibration_learning_rate = 0.05
        tuning_failures = 0

        # 3. Every candidate forecast for this horizon, built once.
        tables = None
        if horizon in needed:
            lap = clock()
            rows = np.searchsorted(all_origins, needed[horizon])
            tables = _candidate_tables(
                logs, returns, needed[horizon], horizon,
                drift_mean[rows], robust_variance[:, rows], short[rows], shrinkages,
            )
            table_seconds += clock() - lap

        lap = clock()
        for outer, inner in plan:
            if len(inner) < MIN_INNER_ORIGINS:
                tuning_failures += 1
                continue

            # Inner chronological validation: every inner target precedes `outer`.
            pos = tables.positions(inner)
            mae = np.take(tables.error_pips[:n_grid], pos, axis=1).mean(axis=1)
            brier = np.square(np.take(tables.probability[:n_grid], pos, axis=2)
                              - tables.outcome[pos]).mean(axis=2)
            # Candidates are ordered (shrinkage, window) as before; lexsort is stable, so ties
            # resolve exactly like the original sort on (MAE, Brier).
            order = np.lexsort((brier.reshape(-1), np.repeat(mae, n_windows)))
            best_i, best_j = divmod(int(order[0]), n_windows)
            best_shrinkage = DRIFT_SHRINKAGES[best_i]
            best_vol_window = VOLATILITY_WINDOWS[best_j]

            # Calibrators are fitted only on inner validation forecasts, all of which
            # precede the outer test target. They reuse the grid's forecasts.
            inner_outcomes = tables.outcome[pos]
            calibration = _platt_fit(tables.probability[best_i, best_j, pos], inner_outcomes)
            rw_calibration = _platt_fit(tables.probability[baseline_row, best_j, pos], inner_outcomes)
            for fitted_calibration in (calibration, rw_calibration):
                method = fitted_calibration["method"]
                calibration_methods[method] = calibration_methods.get(method, 0) + 1

            # Untouched outer scoring.
            k = int(tables.positions([outer])[0])
            actual_price = float(tables.actual_price[k])
            actual_log = float(log(actual_price))
            outcome = float(tables.outcome[k])
            current_mean_log = float(tables.mean_log[best_i, k])
            current_variance = float(tables.variance[best_j, k])
            current_sigma = sqrt(current_variance)
            raw_bounds = {
                50: (current_mean_log - 0.6744897501960817 * current_sigma,
                     current_mean_log + 0.6744897501960817 * current_sigma),
                90: (current_mean_log - 1.6448536269514722 * current_sigma,
                     current_mean_log + 1.6448536269514722 * current_sigma),
            }
            no_change_mean_log = float(tables.mean_log[baseline_row, k])
            no_change_bounds = {
                50: (no_change_mean_log - 0.6744897501960817 * current_sigma,
                     no_change_mean_log + 0.6744897501960817 * current_sigma),
                90: (no_change_mean_log - 1.6448536269514722 * current_sigma,
                     no_change_mean_log + 1.6448536269514722 * current_sigma),
            }
            # Previous outer targets must be fully matured before this origin.
            # Outer origins are horizon-spaced (or a larger multiple), so their
            # target windows cannot overlap one another.
            matured = [
                item for item in range_calibration_records
                if item["target_position"] < outer
                and outer - item["origin_position"] >= horizon
            ]
            calibrated_bounds: dict[int, tuple[float, float] | None] = {}
            calibration_details: dict[int, dict[str, Any]] = {}
            for level, target_alpha in ((50, 0.50), (90, 0.10)):
                quantile = _finite_sample_conformal_quantile(
                    [item["score_" + str(level)] for item in matured],
                    nominal_coverage=1.0 - aci_alpha[level],
                    minimum_samples=range_calibration_minimum,
                )
                calibration_details[level] = {
                    **quantile,
                    "adaptive_alpha": float(aci_alpha[level]),
                    "target_alpha": target_alpha,
                    "learning_rate": range_calibration_learning_rate,
                }
                if quantile["adjustment_log_price"] is None:
                    calibrated_bounds[level] = None
                else:
                    adjustment = float(quantile["adjustment_log_price"])
                    lower, upper = raw_bounds[level]
                    calibrated_bounds[level] = (lower - adjustment, upper + adjustment)

            adaptive_records.append({
                "actual_price": actual_price,
                "predicted_price": float(tables.predicted_price[best_i, k]),
                "mean_log": float(tables.mean_log[best_i, k]),
                "variance": float(tables.variance[best_j, k]),
                "probability": _calibrate(float(tables.probability[best_i, best_j, k]), calibration),
                "outcome": outcome,
            })
            # Record only the untouched outer forecast after its outcome has
            # matured. These residuals are eligible for later origins, never
            # for the forecast that generated them.
            current_range_record = {
                "origin_position": int(outer),
                "target_position": int(outer + horizon - 1),
                "forecast_origin": timestamps[outer - 1].isoformat(),
                "target_timestamp": timestamps[outer + horizon - 1].isoformat(),
                "score_50": _range_nonconformity(actual_log, *raw_bounds[50]),
                "score_90": _range_nonconformity(actual_log, *raw_bounds[90]),
            }
            range_calibration_records.append(current_range_record)
            for level, target_alpha in ((50, 0.50), (90, 0.10)):
                lower_raw, upper_raw = raw_bounds[level]
                raw_covered = bool(lower_raw <= actual_log <= upper_raw)
                calibrated = calibrated_bounds[level]
                evaluation = {
                    "origin_position": int(outer),
                    "target_position": int(outer + horizon - 1),
                    "raw_covered": raw_covered,
                    "raw_width_pips": float((exp(upper_raw) - exp(lower_raw)) / PIP),
                    "calibration_status": calibration_details[level]["status"],
                    "calibration_n": int(calibration_details[level]["n"]),
                    "alpha": float(aci_alpha[level]),
                    "raw_lower_log": lower_raw,
                    "raw_upper_log": upper_raw,
                    "actual_log": actual_log,
                }
                if calibrated is not None:
                    lower_cal, upper_cal = calibrated
                    calibrated_miss = not (lower_cal <= actual_log <= upper_cal)
                    evaluation.update({
                        "calibrated_covered": not calibrated_miss,
                        "calibrated_width_pips": float((exp(upper_cal) - exp(lower_cal)) / PIP),
                        "calibrated_lower_log": lower_cal,
                        "calibrated_upper_log": upper_cal,
                    })
                    aci_alpha[level] = _aci_update_alpha(
                        aci_alpha[level],
                        target_miscoverage=target_alpha,
                        observed_miss=calibrated_miss,
                        learning_rate=range_calibration_learning_rate,
                        minimum_alpha=max(0.01, 1.0 / (len(matured) + 1) + 1e-6),
                    )
                    aci_alpha_history[level].append(float(aci_alpha[level]))
                    quantile_level = target_alpha / 2.0
                    upper_quantile_level = 1.0 - quantile_level
                    evaluation["lower_pinball_pips"] = _range_pinball(actual_log, lower_cal, quantile_level)
                    evaluation["upper_pinball_pips"] = _range_pinball(actual_log, upper_cal, upper_quantile_level)
                range_evaluations[level].append(evaluation)
                baseline_lower, baseline_upper = no_change_bounds[level]
                no_change_range_evaluations[level].append({
                    "covered": bool(baseline_lower <= actual_log <= baseline_upper),
                    "width_pips": float((exp(baseline_upper) - exp(baseline_lower)) / PIP),
                })
            baseline_records.append({
                "actual_price": actual_price,
                "predicted_price": float(tables.predicted_price[baseline_row, k]),
                "mean_log": float(tables.mean_log[baseline_row, k]),
                "variance": float(tables.variance[best_j, k]),
                "probability": _calibrate(float(tables.probability[baseline_row, best_j, k]),
                                          rw_calibration),
                "outcome": outcome,
            })
            key = f"drift_shrinkage={best_shrinkage:.2f};volatility_window={best_vol_window}"
            selected_counts[key] = selected_counts.get(key, 0) + 1
            selected_by_origin.append({
                "forecast_origin": timestamps[outer - 1].isoformat(),
                "target_timestamp": timestamps[outer + horizon - 1].isoformat(),
                "drift_shrinkage": float(best_shrinkage),
                "volatility_window": int(best_vol_window),
            })

        adaptive_metrics = _metrics(adaptive_records)
        baseline_metrics = _metrics(baseline_records)
        scoring_seconds += clock() - lap

        def skill(metric: str) -> float | None:
            a, b = adaptive_metrics.get(metric), baseline_metrics.get(metric)
            return float(1 - a / b) if a is not None and b is not None and b > 0 else None

        range_metrics: dict[str, Any] = {}
        for level, nominal in ((50, 0.50), (90, 0.90)):
            observations = range_evaluations[level]
            calibrated_rows = [item for item in observations if "calibrated_covered" in item]
            raw_covered = [item["raw_covered"] for item in observations]
            raw_widths = [item["raw_width_pips"] for item in observations]
            calibrated_covered = [item["calibrated_covered"] for item in calibrated_rows]
            calibrated_widths = [item["calibrated_width_pips"] for item in calibrated_rows]
            lower_pinball = [item["lower_pinball_pips"] for item in calibrated_rows]
            upper_pinball = [item["upper_pinball_pips"] for item in calibrated_rows]
            no_change_rows = no_change_range_evaluations[level]
            range_metrics[str(level)] = {
                "nominal_coverage": nominal,
                "raw_simulation": {
                    "n": len(observations),
                    "coverage": float(np.mean(raw_covered)) if raw_covered else None,
                    "mean_width_pips": float(np.mean(raw_widths)) if raw_widths else None,
                },
                "zero_return_no_change_range": {
                    "n": len(no_change_rows),
                    "coverage": float(np.mean([item["covered"] for item in no_change_rows])) if no_change_rows else None,
                    "mean_width_pips": float(np.mean([item["width_pips"] for item in no_change_rows])) if no_change_rows else None,
                    "note": "Same outer origins and same selected volatility estimate; only the mean is fixed at no-change.",
                },
                "prequential_aci": {
                    "status": "evaluated" if calibrated_rows else "insufficient_matured_residuals",
                    "n": len(calibrated_rows),
                    "coverage": float(np.mean(calibrated_covered)) if calibrated_covered else None,
                    "mean_width_pips": float(np.mean(calibrated_widths)) if calibrated_widths else None,
                    "mean_lower_pinball_pips": float(np.mean(lower_pinball)) if lower_pinball else None,
                    "mean_upper_pinball_pips": float(np.mean(upper_pinball)) if upper_pinball else None,
                    "mean_matured_calibration_sample": (
                        float(np.mean([item["calibration_n"] for item in calibrated_rows]))
                        if calibrated_rows else None
                    ),
                    "mean_adaptive_alpha": (
                        float(np.mean([item["alpha"] for item in calibrated_rows]))
                        if calibrated_rows else None
                    ),
                    "final_adaptive_alpha": aci_alpha[level],
                    "adaptive_alpha_updates": len(aci_alpha_history[level]),
                },
            }
        horizon_output[str(horizon)] = {
            "horizon_bars": horizon,
            "outer_origins_attempted": len(outer_origins),
            "outer_origins_scored": len(adaptive_records),
            "tuning_failures": tuning_failures,
            "adaptive_model": adaptive_metrics,
            "random_walk_baseline": baseline_metrics,
            "skill_vs_random_walk": {
                "mae_skill": skill("mae_pips"),
                "rmse_skill": skill("rmse_pips"),
                "brier_skill": skill("brier_score"),
                "positive_means_improvement": True,
            },
            "selected_configuration_counts": selected_counts,
            "selected_configuration_by_origin": selected_by_origin,
            "probability_calibration": {
                "methods": calibration_methods,
                "reliability_bins": _reliability(adaptive_records),
                "calibration_is_fitted_inside_each_outer_training_prefix": True,
            },
            "range_calibration": {
                "status": "prequential_aci_evaluated" if any(range_metrics[str(level)]["prequential_aci"]["n"] for level in (50, 90)) else "insufficient_matured_residuals",
                "method": "prequential_nonoverlapping_finite_sample_conformal_expansion_with_aci_alpha_updates",
                "minimum_matured_residuals": range_calibration_minimum,
                "learning_rate": range_calibration_learning_rate,
                "target_windows_nonoverlapping": True,
                "calibration_residuals_used_only_after_target_maturity": True,
                "coverage_interpretation": "empirical long-run marginal coverage diagnostic under nonstationary time-series conditions; not a pointwise conditional coverage guarantee",
                "levels": range_metrics,
                "raw_outer_residual_count": len(range_calibration_records),
            },
        }

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "engine": "nested_walk_forward_adaptive_accuracy_v1",
        "validation_design": "outer_expanding_window_test_with_inner_chronological_hyperparameter_selection",
        "training_policy": "all tuning and calibration use data strictly before each outer forecast target",
        "candidate_grid": {
            "drift_shrinkage": list(DRIFT_SHRINKAGES),
            "volatility_windows": list(VOLATILITY_WINDOWS),
            "selection_objective": "inner_validation_price_MAE_then_Brier_tiebreak",
        },
        "horizons": horizon_output,
        "data_points": int(len(prices)),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "promotion_policy": "research_only_no_automatic_production_promotion",
        "trading_enabled": False,
        "timings_ms": {
            "origin_planning": _ms(planned_at - started),
            "rolling_statistics": _ms(statistics_at - planned_at),
            "candidate_forecasts": _ms(table_seconds),
            "selection_calibration_scoring": _ms(scoring_seconds),
            "validation_total": _ms(clock() - started),
        },
    }


@router.get("/v6/adaptive-accuracy")
def get_adaptive_accuracy(
    timeframe: str = Query("H1"),
    minimum_training_candles: int = Query(400, ge=300, le=5000),
    max_origins: int = Query(80, ge=5, le=300),
):
    """Run nested adaptive-accuracy validation on the configured research feed."""
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise HTTPException(status_code=422, detail="unsupported_timeframe")
    try:
        started = time.perf_counter()
        candles, metadata = fetch_timeframe(
            tf, minimum_candles=minimum_training_candles + 100
        )
        fetched = time.perf_counter()
        quality = metadata.get("quality", {})
        if quality.get("ready") is False or quality.get("stale") is True:
            raise ForecastModelError("market_data_quality_gate_failed")
        result = adaptive_accuracy_validation(
            candles, tf,
            minimum_training_candles=minimum_training_candles,
            max_origins=max_origins,
        )
        result["data"] = {
            "source": metadata.get("source"),
            "quality": quality,
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "limitations": metadata.get("limitations", []),
        }
        result["trading_enabled"] = False
        result["timings_ms"]["data_fetch"] = _ms(fetched - started)
        result["timings_ms"]["endpoint_total"] = _ms(time.perf_counter() - started)
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "adaptive_accuracy_unavailable",
            "reason": str(exc), "trading_enabled": False,
        }) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Adaptive accuracy validation failed: {type(exc).__name__}",
        ) from exc