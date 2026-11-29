"""Leakage-safe walk-forward comparison of EUR/USD distribution baselines."""
from __future__ import annotations

from math import erf, exp, log, sqrt
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .probabilistic_forecast import ForecastModelError, fit_ou


def _cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Wilson interval; descriptive only because forecast outcomes may be dependent."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    radius = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return [float(max(0.0, center - radius)), float(min(1.0, center + radius))]


def _reliability_bins(records: list[dict[str, float]], bins: int = 10) -> list[dict[str, Any]]:
    """Equal-width reliability bins for P(close > origin); empty bins omitted."""
    if not records:
        return []
    probabilities = np.clip(np.array([r["probability_above"] for r in records], dtype=float), 0.0, 1.0)
    outcomes = np.array([r["event"] for r in records], dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    for i in range(bins):
        mask = (probabilities >= edges[i]) & (probabilities < edges[i + 1])
        if i == bins - 1:
            mask |= probabilities == 1.0
        count = int(mask.sum())
        if count == 0:
            continue
        observed = float(outcomes[mask].mean())
        result.append({
            "bin_lower": float(edges[i]),
            "bin_upper": float(edges[i + 1]),
            "n": count,
            "mean_predicted_probability": float(probabilities[mask].mean()),
            "observed_frequency": observed,
            "observed_frequency_wilson_95_ci": _wilson_interval(int(outcomes[mask].sum()), count),
        })
    return result


def _metrics(records: list[dict[str, float]]) -> dict[str, Any]:
    if not records:
        return {"status": "insufficient_evaluable_forecasts", "n": 0}
    actual = np.array([r["actual"] for r in records])
    median = np.array([r["median"] for r in records])
    errors = median - actual
    price_errors_pips = np.array([r["median_price"] - r["actual_price"] for r in records]) * 10000.0
    result: dict[str, Any] = {
        "status": "evaluated",
        "n": int(len(records)),
        "mae_log": float(np.mean(np.abs(errors))),
        "rmse_log": float(np.sqrt(np.mean(errors ** 2))),
        "mae_pips": float(np.mean(np.abs(price_errors_pips))),
        "rmse_pips": float(np.sqrt(np.mean(price_errors_pips ** 2))),
        "standardized_abs_error_q50": float(np.quantile([r["standardized_abs_error"] for r in records], 0.50)),
        "standardized_abs_error_q90": float(np.quantile([r["standardized_abs_error"] for r in records], 0.90)),
    }
    for level in ("50", "90"):
        covered = np.array([r[f"covered_{level}"] for r in records], dtype=float)
        widths = np.array([r[f"width_{level}"] for r in records])
        widths_pips = np.array([r[f"width_{level}_pips"] for r in records])
        result[f"coverage_{level}"] = float(covered.mean())
        result[f"mean_width_{level}_log"] = float(widths.mean())
        result[f"mean_width_{level}_pips"] = float(widths_pips.mean())
    outcomes = np.array([r["event"] for r in records], dtype=float)
    probabilities = np.clip(np.array([r["probability_above"] for r in records]), 1e-9, 1 - 1e-9)
    result["brier_score_above_origin"] = float(np.mean((probabilities - outcomes) ** 2))
    result["log_loss_above_origin"] = float(-np.mean(
        outcomes * np.log(probabilities) + (1 - outcomes) * np.log(1 - probabilities)
    ))
    result["observed_probability_above_origin"] = float(outcomes.mean())
    result["mean_forecast_probability_above_origin"] = float(probabilities.mean())
    result["probability_above_origin_reliability_bins"] = _reliability_bins(records)
    return result


def _distribution(model: str, train: np.ndarray, horizon: int) -> tuple[float, float, float]:
    """Return log median, log variance and P(future > origin) using training only."""
    returns = np.diff(train)
    if model == "ou":
        fitted = fit_ou(np.exp(train))
        phi, mu = fitted["phi"], fitted["theta_log"]
        variance = fitted["innovation_variance"] * (1 - phi ** (2 * horizon)) / (1 - phi ** 2)
        mean = mu + phi ** horizon * (train[-1] - mu)
    elif model == "random_walk":
        mean = float(train[-1])
        one_step_var = float(np.var(returns, ddof=1))
        variance = one_step_var * horizon
    elif model == "drift":
        drift = float(np.mean(returns))
        mean = float(train[-1] + horizon * drift)
        one_step_var = float(np.var(returns - drift, ddof=1))
        variance = one_step_var * horizon
    else:
        raise ValueError(f"Unknown model: {model}")
    if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 1e-14:
        raise ForecastModelError("invalid_forecast_distribution")
    sd = sqrt(variance)
    probability = _cdf((mean - train[-1]) / sd)
    return mean, variance, probability


def walk_forward_validation(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    horizons: Sequence[int] | None = None,
    min_train: int = 300,
    max_origins: int = 400,
) -> dict[str, Any]:
    """Expanding-window validation. Every forecast uses only candles before its origin.

    Origins are stepped by the forecast horizon to reduce overlap between target
    observations. Metrics are descriptive and not a claim of statistical
    significance; a later phase should add block-bootstrap uncertainty bands.
    """
    tf = timeframe.upper()
    defaults = {"M15": [1, 4, 16], "H1": [1, 4, 24], "H4": [1, 2, 6], "D1": [1, 5, 10]}
    if tf not in defaults:
        raise ValueError("timeframe must be M15, H1, H4 or D1")
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_completed_candles")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ForecastModelError("timestamps_must_be_unique_datetime_index")
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(prices) & (prices > 0)
    prices = prices[valid]
    timestamps = frame.index[valid]
    if len(prices) <= min_train + 10:
        raise ForecastModelError("insufficient_history_for_walk_forward")
    logs = np.log(prices)
    selected = sorted(set(int(h) for h in (horizons or defaults[tf])))
    if not selected or any(h < 1 or h > 500 for h in selected):
        raise ForecastModelError("invalid_horizons")

    output = {}
    for horizon in selected:
        origins = list(range(min_train, len(logs) - horizon + 1, horizon))
        if len(origins) > max_origins:
            stride = int(np.ceil(len(origins) / max_origins))
            origins = origins[::stride]
        records = {name: [] for name in ("random_walk", "drift", "ou")}
        ou_rejections: dict[str, int] = {}
        for origin in origins:
            train = logs[:origin]
            actual = float(logs[origin + horizon - 1])
            for model in records:
                try:
                    mean, variance, probability = _distribution(model, train, horizon)
                    sd = sqrt(variance)
                    row = {"actual": actual, "median": mean,
                           "actual_price": exp(actual), "median_price": exp(mean),
                           "event": float(actual > train[-1]),
                           "probability_above": probability,
                           "standardized_abs_error": abs(actual - mean) / sqrt(variance)}
                    for level, z in (("50", 0.6744897501960817), ("90", 1.6448536269514722)):
                        lo, hi = mean - z * sd, mean + z * sd
                        row[f"covered_{level}"] = float(lo <= actual <= hi)
                        row[f"width_{level}"] = hi - lo
                        row[f"width_{level}_pips"] = (exp(hi) - exp(lo)) * 10000.0
                    records[model].append(row)
                except ForecastModelError as exc:
                    if model == "ou":
                        key = str(exc).split(":")[0]
                        ou_rejections[key] = ou_rejections.get(key, 0) + 1
        output[str(horizon)] = {
            "horizon_bars": horizon,
            "origins_attempted": len(origins),
            "models": {name: _metrics(rows) for name, rows in records.items()},
            "ou_rejections": ou_rejections,
            "selection_note": "Out-of-sample model scores and interval calibration diagnostics; live selection requires adequate origins and coverage guardrails.",
        }

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "validation_method": "expanding_window_walk_forward",
        "training_window": "expanding; each origin uses observations strictly before its forecast target",
        "minimum_training_observations": min_train,
        "horizons": output,
        "data_points": int(len(logs)),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "limitations": [
            "Forecast origins are stepped by horizon to reduce overlapping targets.",
            "Results depend on the selected historical period and research-feed data quality.",
            "Coverage and scores are sample estimates; overlapping market regimes and serial dependence limit inference.",
            "The OU acceptance gate may reject some origins; rejection counts are reported rather than imputed.",
            "A lower score alone is insufficient: interval coverage and width must be considered together.",
        ],
        "trading_enabled": False,
    }
