"""Quantile return-distribution challenger for short-horizon EUR/USD forecasts.

The models are trained only on matured historical returns. They are evaluated on
the same purged chronological outer-fold origins as the directional engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_pinball_loss
from sklearn.pipeline import make_pipeline

QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


def fit_predict_quantiles(train, features, X_test, target_col="target_log_return"):
    """Fit five conditional quantiles and return monotone predictions in log-return units."""
    if target_col not in train:
        raise ValueError(f"Missing matured distribution target: {target_col}")
    X_train = train.loc[:, features].replace([np.inf, -np.inf], np.nan)
    X_eval = X_test.loc[:, features].replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(train[target_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y)
    if valid.sum() < 120:
        raise ValueError("At least 120 matured returns are required for quantile fitting.")
    X_train = X_train.loc[valid]
    y = y[valid]
    if np.nanstd(y) <= 1e-10:
        raise ValueError("Matured returns have insufficient variation for quantile fitting.")

    min_leaf = max(10, min(30, int(len(y) // 12)))
    forecasts = {}
    for index, quantile in enumerate(QUANTILES):
        estimator = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=60,
            learning_rate=0.035,
            max_leaf_nodes=5,
            l2_regularization=5.0,
            min_samples_leaf=min_leaf,
            random_state=6100 + index,
        )
        model = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            estimator,
        )
        model.fit(X_train, y)
        forecasts[str(quantile)] = np.asarray(model.predict(X_eval), dtype=float)

    matrix = np.column_stack([forecasts[str(q)] for q in QUANTILES])
    if not np.isfinite(matrix).all():
        raise ValueError("Quantile model returned non-finite predictions.")
    # Tree quantile regressors can cross. Monotone rearrangement preserves the
    # marginal forecasts while ensuring a valid ordered quantile function.
    matrix = np.sort(matrix, axis=1)
    return {
        "quantiles": {str(q): matrix[:, i] for i, q in enumerate(QUANTILES)},
        "baseline": {str(q): float(np.quantile(y, q)) for q in QUANTILES},
        "training_samples": int(len(y)),
        "method": "hist_gradient_boosting_quantile",
        "target": target_col,
        "units": "log_return",
    }


def evaluate_quantiles(actual, forecasts, baseline):
    """Score quantiles with pinball loss and report empirical central-interval coverage."""
    y = np.asarray(actual, dtype=float).reshape(-1)
    valid_y = np.isfinite(y)
    if not valid_y.any():
        return {"status": "not_evaluable", "sample_count": 0}
    y = y[valid_y]
    rows = []
    for q in QUANTILES:
        key = str(q)
        pred = np.asarray(forecasts[key], dtype=float).reshape(-1)[valid_y]
        base_values = np.asarray(baseline[key], dtype=float).reshape(-1)
        base = (
            np.full(len(y), float(base_values[0]))
            if base_values.size == 1 else base_values[valid_y]
        )
        valid = np.isfinite(pred)
        if not valid.any():
            continue
        loss = float(mean_pinball_loss(y[valid], pred[valid], alpha=q))
        base_loss = float(mean_pinball_loss(y[valid], base[valid], alpha=q))
        rows.append({
            "quantile": q,
            "pinball_loss": loss,
            "baseline_pinball_loss": base_loss,
            "skill_score": float(1.0 - loss / base_loss) if base_loss > 0 else None,
            "sample_count": int(valid.sum()),
        })
    if not rows:
        return {"status": "not_evaluable", "sample_count": 0}
    q05 = np.asarray(forecasts["0.05"], dtype=float).reshape(-1)[valid_y]
    q95 = np.asarray(forecasts["0.95"], dtype=float).reshape(-1)[valid_y]
    interval_valid = np.isfinite(q05) & np.isfinite(q95)
    coverage = float(np.mean((y[interval_valid] >= q05[interval_valid]) &
                             (y[interval_valid] <= q95[interval_valid]))) if interval_valid.any() else None
    width = float(np.mean(q95[interval_valid] - q05[interval_valid])) if interval_valid.any() else None
    return {
        "status": "evaluated",
        "sample_count": int(len(y)),
        "quantile_scores": rows,
        "mean_pinball_loss": float(np.mean([row["pinball_loss"] for row in rows])),
        "baseline_mean_pinball_loss": float(np.mean([row["baseline_pinball_loss"] for row in rows])),
        "mean_pinball_skill_score": (
            float(1.0 - np.mean([row["pinball_loss"] for row in rows]) /
                  np.mean([row["baseline_pinball_loss"] for row in rows]))
            if np.mean([row["baseline_pinball_loss"] for row in rows]) > 0 else None
        ),
        "central_90_interval_coverage": coverage,
        "central_90_interval_mean_width": width,
    }


def assess_distribution_quality(validation, min_sample_count=100, coverage_tolerance=0.05):
    """Prevent nominal quantile bands being presented as calibrated intervals."""
    validation = validation or {}
    sample_count = int(validation.get("sample_count") or 0)
    pinball_skill = validation.get("mean_pinball_skill_score")
    coverage = validation.get("central_90_interval_coverage")
    issues = []
    if validation.get("status") != "evaluated" or sample_count < min_sample_count:
        issues.append("insufficient_matured_oos_sample")
    if pinball_skill is None or not np.isfinite(float(pinball_skill)) or float(pinball_skill) <= 0.0:
        issues.append("quantile_model_does_not_beat_training_quantile_baseline")
    if coverage is None or not np.isfinite(float(coverage)):
        issues.append("central_90_coverage_unavailable")
    elif abs(float(coverage) - 0.90) > coverage_tolerance:
        issues.append(
            "nominal_90_interval_undercoverage"
            if float(coverage) < 0.90 else "nominal_90_interval_overcoverage"
        )
    return {
        "status": "candidate" if not issues else "not_validated",
        "issues": issues,
        "sample_count": sample_count,
        "mean_pinball_skill_score": (
            float(pinball_skill) if pinball_skill is not None and np.isfinite(float(pinball_skill)) else None
        ),
        "central_90_interval_coverage": (
            float(coverage) if coverage is not None and np.isfinite(float(coverage)) else None
        ),
        "nominal_interval": "Q05-Q95",
        "coverage_tolerance": float(coverage_tolerance),
    }


def probability_up_from_quantiles(quantiles):
    """Approximate P(return > 0) from a monotone terminal quantile curve.

    This is a distribution/classifier coherence diagnostic only. It is not a
    calibrated replacement for the independently evaluated directional model.
    """
    levels = np.asarray([0.05, 0.25, 0.50, 0.75, 0.95], dtype=float)
    keys = ("0.05", "0.25", "0.5", "0.75", "0.95")
    if not isinstance(quantiles, dict):
        return {"status": "unavailable", "probability_up": None, "lower_bound": None,
                "upper_bound": None, "method": "piecewise_linear_quantile_interpolation"}
    try:
        values = np.asarray([quantiles[key] for key in keys], dtype=float)
    except (KeyError, TypeError, ValueError):
        return {"status": "unavailable", "probability_up": None, "lower_bound": None,
                "upper_bound": None, "method": "piecewise_linear_quantile_interpolation"}
    if not np.isfinite(values).all():
        return {"status": "unavailable", "probability_up": None, "lower_bound": None,
                "upper_bound": None, "method": "piecewise_linear_quantile_interpolation"}
    values = np.sort(values)
    method = "piecewise_linear_quantile_interpolation"
    if values[0] > 0.0:
        return {"status": "lower_bound", "probability_up": None, "lower_bound": 0.95,
                "upper_bound": None, "method": method}
    if values[-1] < 0.0:
        return {"status": "upper_bound", "probability_up": None, "lower_bound": None,
                "upper_bound": 0.05, "method": method}
    for index in range(len(levels) - 1):
        lower_value, upper_value = values[index], values[index + 1]
        if lower_value <= 0.0 <= upper_value:
            if upper_value == lower_value:
                continue
            cdf_at_zero = levels[index] + (
                (0.0 - lower_value) / (upper_value - lower_value)
            ) * (levels[index + 1] - levels[index])
            return {
                "status": "interpolated",
                "probability_up": float(np.clip(1.0 - cdf_at_zero, 0.0, 1.0)),
                "lower_bound": None,
                "upper_bound": None,
                "method": method,
            }
    return {"status": "degenerate", "probability_up": None, "lower_bound": None,
            "upper_bound": None, "method": method}
