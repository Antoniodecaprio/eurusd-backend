"""Shadow-only H1 realised-variance range challenger.

The model forecasts log realised variance over the next H completed H1 returns.
Every feature is available at its origin. Training labels are admitted only when
origin + H <= forecast origin (an explicit H-bar embargo). No chart/API surface
imports this module; it is research and evaluation only.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import log, pi
from typing import Any

import numpy as np

HORIZONS = (10, 24)
PARKINSON_DENOMINATOR = 4.0 * log(2.0)
EWMA_LAMBDA = 0.94
RIDGE_ALPHA = 10.0
DEFAULT_TRAIN_WINDOW = 1200
MIN_TRAIN = 240
MIN_CALIBRATION = 30
MAX_CALIBRATION = 250
EPS = 1e-12


@dataclass(frozen=True)
class ShadowForecast:
    origin_index: int
    horizon: int
    predicted_log_variance: float
    lower50_log_variance: float | None
    upper50_log_variance: float | None
    lower90_log_variance: float | None
    upper90_log_variance: float | None
    calibration_count: int
    model_status: str


def _timestamps(rows: list[dict[str, Any]]) -> list[datetime]:
    out = []
    for row in rows:
        value = str(row.get("time") or row.get("timestamp") or "")
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("candle timestamps must be timezone-aware")
        out.append(parsed)
    return out


def _features(candles: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return causal features, log returns and per-bar Parkinson variance."""
    n = len(candles)
    high = np.asarray([float(r["high"]) for r in candles], dtype=float)
    low = np.asarray([float(r["low"]) for r in candles], dtype=float)
    close = np.asarray([float(r["close"]) for r in candles], dtype=float)
    if not (np.isfinite(high).all() and np.isfinite(low).all() and np.isfinite(close).all()):
        raise ValueError("non-finite OHLC")
    if np.any(low <= 0) or np.any(high < low) or np.any(close <= 0):
        raise ValueError("invalid OHLC")
    times = _timestamps(candles)
    if any(times[i] >= times[i + 1] for i in range(n - 1)):
        raise ValueError("candles must have unique ascending timestamps")

    log_returns = np.zeros(n, dtype=float)
    log_returns[1:] = np.diff(np.log(close))
    cc_sq = log_returns * log_returns
    parkinson = np.maximum(np.log(high / low) ** 2 / PARKINSON_DENOMINATOR, EPS)

    def ewma(values: np.ndarray) -> np.ndarray:
        result = np.empty(n, dtype=float)
        result[0] = max(float(values[0]), EPS)
        for i in range(1, n):
            result[i] = EWMA_LAMBDA * result[i - 1] + (1.0 - EWMA_LAMBDA) * values[i]
        return np.maximum(result, EPS)

    p_ewma = ewma(parkinson)
    cc_ewma = ewma(cc_sq)
    p_mean24 = np.empty(n, dtype=float)
    p_mean120 = np.empty(n, dtype=float)
    for i in range(n):
        p_mean24[i] = max(float(np.mean(parkinson[max(0, i - 23):i + 1])), EPS)
        p_mean120[i] = max(float(np.mean(parkinson[max(0, i - 119):i + 1])), EPS)

    hours = np.asarray([t.hour for t in times], dtype=float)
    weekdays = np.asarray([t.weekday() for t in times], dtype=float)
    matrix = np.column_stack((
        np.log(parkinson),
        np.log(p_ewma),
        np.log(p_mean24),
        np.log(p_mean120),
        np.log(cc_ewma),
        np.sin(2.0 * pi * hours / 24.0),
        np.cos(2.0 * pi * hours / 24.0),
        np.sin(2.0 * pi * weekdays / 7.0),
        np.cos(2.0 * pi * weekdays / 7.0),
    ))
    return matrix, log_returns, parkinson


def _labels(log_returns: np.ndarray, horizon: int) -> np.ndarray:
    n = len(log_returns)
    target = np.full(n, np.nan, dtype=float)
    for origin in range(n - horizon):
        realised = float(np.sum(log_returns[origin + 1:origin + horizon + 1] ** 2))
        target[origin] = log(max(realised, EPS))
    return target


def _ridge_predict(x: np.ndarray, y: np.ndarray, query: np.ndarray, alpha: float) -> float:
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    z = (x - mean) / scale
    q = (query - mean) / scale
    design = np.column_stack((np.ones(len(z)), z))
    penalty = np.eye(design.shape[1], dtype=float) * float(alpha)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return float(beta[0] + q @ beta[1:])


def _scale(errors: list[float]) -> float:
    if len(errors) < 5:
        return 0.25
    value = float(np.std(np.asarray(errors[-MAX_CALIBRATION:], dtype=float), ddof=1))
    return max(value, 0.05)


def _bands(prediction: float, z_errors: list[float], raw_errors: list[float]) -> tuple[float | None, ...]:
    if len(z_errors) < MIN_CALIBRATION:
        return (None, None, None, None)
    values = np.asarray(z_errors[-MAX_CALIBRATION:], dtype=float)
    scale = _scale(raw_errors)
    q05, q25, q75, q95 = np.quantile(values, [0.05, 0.25, 0.75, 0.95])
    return (
        float(prediction + q25 * scale),
        float(prediction + q75 * scale),
        float(prediction + q05 * scale),
        float(prediction + q95 * scale),
    )


def _baseline_log_variance(candles, index, horizon, prepared):
    """Use the current chart range's exact hour-profiled no-drift scale."""
    from .chart_range import _profile, _spread
    times, prices, returns, hours, hourly_sum, hourly_count, total_sum, total_count = prepared
    profile = _profile(hours, hourly_sum, hourly_count, total_sum, total_count, "H1", index)
    scale = _spread(returns, hours, times, index, horizon, profile, "H1")
    return float(log(max((scale / float(prices[index])) ** 2, EPS)))


def _prepare_range_baseline(candles):
    from .chart_range import _stamp
    times = [_stamp(row.get("time") or row.get("timestamp")) for row in candles]
    prices = np.asarray([float(row["close"]) for row in candles], dtype=float)
    returns = np.zeros(len(candles), dtype=float)
    returns[1:] = np.diff(prices)
    squared = returns * returns
    hours = np.asarray([t.hour for t in times], dtype=np.int16)
    n = len(candles)
    total_sum = np.zeros(n + 1, dtype=float)
    total_count = np.zeros(n + 1, dtype=np.int32)
    total_sum[1:] = np.cumsum(squared * np.r_[0.0, np.ones(n - 1)])
    total_count[1:] = np.cumsum(np.r_[0, np.ones(n - 1, dtype=np.int32)])
    hourly_sum = np.zeros((24, n + 1), dtype=float)
    hourly_count = np.zeros((24, n + 1), dtype=np.int32)
    for hour in range(24):
        mask = (hours == hour) & (np.arange(n) > 0)
        hourly_sum[hour, 1:] = np.cumsum(squared * mask)
        hourly_count[hour, 1:] = np.cumsum(mask.astype(np.int32))
    return times, prices, returns, hours, hourly_sum, hourly_count, total_sum, total_count


def walk_forward_shadow(
    candles: list[dict[str, Any]],
    horizon: int,
    *,
    train_window: int = DEFAULT_TRAIN_WINDOW,
    min_train: int = MIN_TRAIN,
    ridge_alpha: float = RIDGE_ALPHA,
) -> dict[str, Any]:
    """Create leakage-safe OOS vintages and a current shadow forecast.

    At origin i, only training origins j with j + H <= i are used. Past OOS
    standardised errors enter calibration only after their H-bar outcome matures.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"unsupported H1 horizon: {horizon}")
    rows = sorted(
        [dict(r) for r in candles if r.get("is_complete", r.get("complete", True)) is True],
        key=lambda r: str(r.get("time") or r.get("timestamp") or ""),
    )
    if len(rows) < min_train + horizon + MIN_CALIBRATION + 2:
        return {"status": "insufficient_history", "horizon_bars": horizon, "rows": len(rows)}
    x, log_returns, _ = _features(rows)
    y = _labels(log_returns, horizon)
    n = len(rows)
    first_origin = min_train + horizon
    baseline_prepared = _prepare_range_baseline(rows)
    predictions: dict[int, float] = {}
    baseline_predictions: dict[int, float] = {}
    matured_model_errors: list[float] = []
    matured_baseline_errors: list[float] = []
    model_z: list[float] = []
    baseline_z: list[float] = []
    vintages: list[dict[str, Any]] = []

    for origin in range(first_origin, n):
        # The origin whose label has just matured becomes available now.
        matured = origin - horizon
        if matured in predictions and np.isfinite(y[matured]):
            residual = float(y[matured] - predictions[matured])
            prior_scale = _scale(matured_model_errors)
            matured_model_errors.append(residual)
            model_z.append(residual / prior_scale)
            base_residual = float(y[matured] - baseline_predictions[matured])
            base_scale = _scale(matured_baseline_errors)
            matured_baseline_errors.append(base_residual)
            baseline_z.append(base_residual / base_scale)

        train_end = origin - horizon + 1
        train_start = max(0, train_end - train_window)
        train_idx = np.arange(train_start, train_end, dtype=int)
        train_idx = train_idx[np.isfinite(y[train_idx])]
        if len(train_idx) < min_train:
            continue
        try:
            prediction = _ridge_predict(x[train_idx], y[train_idx], x[origin], ridge_alpha)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        baseline = _baseline_log_variance(rows, origin, horizon, baseline_prepared)
        if not (np.isfinite(prediction) and np.isfinite(baseline)):
            continue
        predictions[origin] = prediction
        baseline_predictions[origin] = baseline

        bands = _bands(prediction, model_z, matured_model_errors)
        baseline_bands = _bands(baseline, baseline_z, matured_baseline_errors)
        matured_actual = y[origin] if origin + horizon < n else np.nan
        record = {
            "origin_index": origin,
            "origin_candle_open_utc": rows[origin].get("time") or rows[origin].get("timestamp"),
            "horizon_bars": horizon,
            "predicted_log_variance": prediction,
            "lower50_log_variance": bands[0],
            "upper50_log_variance": bands[1],
            "lower90_log_variance": bands[2],
            "upper90_log_variance": bands[3],
            "calibration_count": len(model_z),
            "baseline_predicted_log_variance": baseline,
            "baseline_lower50_log_variance": baseline_bands[0],
            "baseline_upper50_log_variance": baseline_bands[1],
            "baseline_lower90_log_variance": baseline_bands[2],
            "baseline_upper90_log_variance": baseline_bands[3],
            "baseline_calibration_count": len(baseline_z),
            "actual_log_variance": float(matured_actual) if np.isfinite(matured_actual) else None,
            "outcome_matured": bool(np.isfinite(matured_actual)),
        }
        if record["outcome_matured"] and bands[0] is not None:
            record.update(_score_band(record, "model"))
            record.update(_score_band(record, "baseline"))
        vintages.append(record)

    if not vintages:
        return {"status": "insufficient_training", "horizon_bars": horizon, "rows": n}
    latest = vintages[-1]
    return {
        "status": "available" if latest["calibration_count"] >= MIN_CALIBRATION else "calibrating",
        "timeframe": "H1",
        "horizon_bars": horizon,
        "origin_candle_open_utc": latest["origin_candle_open_utc"],
        "predicted_log_variance": latest["predicted_log_variance"],
        "variance_forecast": float(np.exp(latest["predicted_log_variance"])),
        "lower50_variance": float(np.exp(latest["lower50_log_variance"])) if latest["lower50_log_variance"] is not None else None,
        "upper50_variance": float(np.exp(latest["upper50_log_variance"])) if latest["upper50_log_variance"] is not None else None,
        "lower90_variance": float(np.exp(latest["lower90_log_variance"])) if latest["lower90_log_variance"] is not None else None,
        "upper90_variance": float(np.exp(latest["upper90_log_variance"])) if latest["upper90_log_variance"] is not None else None,
        "calibration_count": latest["calibration_count"],
        "train_window": train_window,
        "ridge_alpha": ridge_alpha,
        "training_embargo_bars": horizon,
        "feature_names": [
            "parkinson_latest", "parkinson_ewma", "parkinson_mean_24",
            "parkinson_mean_120", "close_to_close_ewma",
            "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
        ],
        "vintages": vintages,
        "evaluation": _evaluation_summary(vintages),
        "shadow_only": True,
        "changes_user_visible_output": False,
    }


def _score_band(record: dict[str, Any], prefix: str) -> dict[str, Any]:
    actual = record.get("actual_log_variance")
    if actual is None:
        return {}
    output: dict[str, Any] = {}
    for level, alpha in (("50", 0.50), ("90", 0.10)):
        lower = record.get(f"{prefix}_lower{level}_log_variance")
        upper = record.get(f"{prefix}_upper{level}_log_variance")
        if lower is None or upper is None:
            continue
        score = (upper - lower) + (2.0 / alpha) * max(lower - actual, 0.0) + (2.0 / alpha) * max(actual - upper, 0.0)
        output[f"{prefix}_interval_score_{level}"] = float(score)
        output[f"{prefix}_covered_{level}"] = bool(lower <= actual <= upper)
    return output


def _evaluation_summary(vintages: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for prefix in ("model", "baseline"):
        scored = [r for r in vintages if f"{prefix}_interval_score_90" in r]
        result[prefix] = {
            "n": len(scored),
            "mean_interval_score_50": float(np.mean([r[f"{prefix}_interval_score_50"] for r in scored])) if scored else None,
            "mean_interval_score_90": float(np.mean([r[f"{prefix}_interval_score_90"] for r in scored])) if scored else None,
            "coverage_50": float(np.mean([r[f"{prefix}_covered_50"] for r in scored])) if scored else None,
            "coverage_90": float(np.mean([r[f"{prefix}_covered_90"] for r in scored])) if scored else None,
        }
    result["comparison"] = {
        "metric_target": "log_realised_variance",
        "same_origins": True,
        "note": "Baseline is the existing chart range engine's exact hour-profiled no-drift spread converted to log variance, calibrated on its own past OOS errors.",
    }
    return result
