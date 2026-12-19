"""Nested walk-forward adaptive accuracy research for EUR/USD.

Hyperparameters are selected using an inner chronological validation segment
inside each outer training prefix. The selected configuration is then scored
on the next unseen horizon. No production model is mutated or promoted.
"""
from __future__ import annotations

from math import erf, exp, log, sqrt
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from .market_data import fetch_timeframe
from .probabilistic_forecast import BAR_MINUTES, ForecastModelError

router = APIRouter()
PIP = 0.0001
DRIFT_SHRINKAGES = (0.0, 0.25, 0.5, 0.75, 1.0)
VOLATILITY_WINDOWS = (50, 100, 200)


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _forecast(train: np.ndarray, horizon: int, shrinkage: float, vol_window: int) -> tuple[float, float, float]:
    """Return log-price mean, variance and raw probability above current price."""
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


def adaptive_accuracy_validation(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    minimum_training_candles: int = 400,
    max_origins: int = 80,
    horizons: list[int] | None = None,
) -> dict[str, Any]:
    """Nested walk-forward tuning, probability calibration and untouched outer scoring."""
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
    selected_horizons = sorted(set(int(h) for h in (horizons or defaults[tf])))
    if not selected_horizons or any(h < 1 or h > 168 for h in selected_horizons):
        raise ValueError("invalid_horizons")

    horizon_output: dict[str, Any] = {}
    for horizon in selected_horizons:
        outer_origins = list(range(minimum_training_candles, len(logs) - horizon + 1, horizon))
        if len(outer_origins) > max_origins:
            stride = int(np.ceil(len(outer_origins) / max_origins))
            outer_origins = outer_origins[::stride]
        adaptive_records: list[dict[str, float]] = []
        baseline_records: list[dict[str, float]] = []
        selected_counts: dict[str, int] = {}
        selected_by_origin: list[dict[str, Any]] = []
        calibration_methods: dict[str, int] = {}
        tuning_failures = 0

        for outer in outer_origins:
            prefix = logs[:outer]
            inner_start = max(200, int(len(prefix) * 0.55))
            inner_origins = list(range(inner_start, len(prefix) - horizon + 1, horizon))
            if len(inner_origins) > 80:
                inner_origins = inner_origins[-80:]
            if len(inner_origins) < 10:
                tuning_failures += 1
                continue

            candidates = []
            for shrinkage in DRIFT_SHRINKAGES:
                for vol_window in VOLATILITY_WINDOWS:
                    score = _candidate_score(
                        prefix, inner_origins, horizon, shrinkage, vol_window
                    )
                    candidates.append((score["mae_pips"], score["brier"],
                                       shrinkage, vol_window, score["n"]))
            candidates.sort(key=lambda item: (item[0], item[1]))
            _, _, best_shrinkage, best_vol_window, inner_n = candidates[0]

            # Calibrator is fitted only on the inner validation forecasts, all of
            # which precede the outer test target.
            raw_probs, rw_raw_probs, inner_outcomes = [], [], []
            for inner in inner_origins:
                _, _, p = _forecast(prefix[:inner], horizon, best_shrinkage, best_vol_window)
                _, _, rw_p = _forecast(prefix[:inner], horizon, 0.0, best_vol_window)
                raw_probs.append(p)
                rw_raw_probs.append(rw_p)
                inner_outcomes.append(float(prefix[inner + horizon - 1] > prefix[inner - 1]))
            calibration = _platt_fit(raw_probs, inner_outcomes)
            rw_calibration = _platt_fit(rw_raw_probs, inner_outcomes)
            for fitted_calibration in (calibration, rw_calibration):
                method = fitted_calibration["method"]
                calibration_methods[method] = calibration_methods.get(method, 0) + 1

            mean, variance, raw_probability = _forecast(
                prefix, horizon, best_shrinkage, best_vol_window
            )
            probability = _calibrate(raw_probability, calibration)
            actual_log = float(logs[outer + horizon - 1])
            adaptive_records.append({
                "actual_price": exp(actual_log), "predicted_price": exp(mean),
                "mean_log": mean, "variance": variance,
                "probability": probability,
                "outcome": float(actual_log > prefix[-1]),
            })
            rw_mean, rw_variance, rw_raw_probability = _forecast(prefix, horizon, 0.0, best_vol_window)
            rw_probability = _calibrate(rw_raw_probability, rw_calibration)
            baseline_records.append({
                "actual_price": exp(actual_log), "predicted_price": exp(rw_mean),
                "mean_log": rw_mean, "variance": rw_variance,
                "probability": rw_probability,
                "outcome": float(actual_log > prefix[-1]),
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
        def skill(metric: str) -> float | None:
            a, b = adaptive_metrics.get(metric), baseline_metrics.get(metric)
            return float(1 - a / b) if a is not None and b is not None and b > 0 else None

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
        candles, metadata = fetch_timeframe(
            tf, minimum_candles=minimum_training_candles + 100
        )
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
