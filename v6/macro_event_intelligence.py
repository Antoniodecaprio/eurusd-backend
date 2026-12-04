"""Quantitative macro-event intelligence primitives for V6.

Research-only. This module does not fetch consensus data, issue trade signals, or
assume that a stronger economic release mechanically moves EUR/USD in one direction.
Callers must provide point-in-time observations and chronologically separated data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class MacroEventError(ValueError):
    """Invalid or insufficient macro-event research input."""


@dataclass
class LogisticModel:
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float
    training_rows: int
    base_rate: float


@dataclass
class RidgeReactionModel:
    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    intercept: float
    training_rows: int
    target_mean: float


def build_indicator_features(
    observations: pd.DataFrame,
    *,
    forecast_origin: pd.Timestamp,
    staleness_half_life_days: float = 30.0,
) -> pd.DataFrame:
    """Create point-in-time indicator surprise/momentum features.

    Required columns: indicator, actual, consensus, prior, forecast_error_std,
    available_at. Optional revision column is treated as an already-published
    revision adjustment. Rows available after forecast_origin are discarded.
    forecast_error_std must be estimated using only historical forecast errors.
    """
    required = {"indicator", "actual", "consensus", "prior",
                "forecast_error_std", "available_at"}
    if observations is None or observations.empty or not required.issubset(observations.columns):
        raise MacroEventError("indicator_observations_missing_required_columns")
    if not np.isfinite(staleness_half_life_days) or staleness_half_life_days <= 0:
        raise MacroEventError("staleness_half_life_must_be_positive")

    frame = observations.copy()
    frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True, errors="coerce")
    origin = pd.Timestamp(forecast_origin)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    frame = frame.loc[frame["available_at"].notna() & (frame["available_at"] <= origin)].copy()
    if frame.empty:
        raise MacroEventError("no_indicators_available_at_forecast_origin")

    for col in ("actual", "consensus", "prior", "forecast_error_std"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.loc[
        np.isfinite(frame["actual"]) & np.isfinite(frame["consensus"]) &
        np.isfinite(frame["prior"]) & np.isfinite(frame["forecast_error_std"]) &
        (frame["forecast_error_std"] > 0)
    ].copy()
    if frame.empty:
        raise MacroEventError("no_valid_indicator_observations")

    frame["surprise_z"] = (frame["actual"] - frame["consensus"]) / frame["forecast_error_std"]
    frame["momentum_z"] = (frame["actual"] - frame["prior"]) / frame["forecast_error_std"]
    if "revision" in frame.columns:
        revision = pd.to_numeric(frame["revision"], errors="coerce").fillna(0.0)
        frame["revision_z"] = revision / frame["forecast_error_std"]
    else:
        frame["revision_z"] = 0.0

    age_days = (origin - frame["available_at"]).dt.total_seconds() / 86400.0
    frame["freshness_weight"] = np.exp(-np.log(2.0) * age_days / staleness_half_life_days)
    # Preserve one latest known observation per indicator; no future values.
    frame = frame.sort_values("available_at").groupby("indicator", as_index=False).tail(1)
    cols = ["indicator", "available_at", "surprise_z", "momentum_z",
            "revision_z", "freshness_weight"]
    return frame[cols].sort_values("indicator").reset_index(drop=True)


def _prepare_matrix(features: pd.DataFrame, feature_names: list[str] | None = None):
    if features is None or features.empty:
        raise MacroEventError("training_features_empty")
    names = feature_names or list(features.select_dtypes(include=[np.number]).columns)
    if not names or any(name not in features.columns for name in names):
        raise MacroEventError("invalid_feature_names")
    x = features[names].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise MacroEventError("features_contain_non_finite_values")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return names, (x - mean) / scale, mean, scale


def fit_beat_probability_model(
    features: pd.DataFrame,
    beat_labels: pd.Series | np.ndarray,
    *,
    feature_names: list[str] | None = None,
    l2: float = 1.0,
    max_iter: int = 3000,
) -> LogisticModel:
    """Fit regularised binary logistic regression for release beat probability.

    Training rows must already be chronologically restricted to outcomes known
    before the evaluation period. This function deliberately does not split data.
    """
    names, x, mean, scale = _prepare_matrix(features, feature_names)
    y = np.asarray(beat_labels, dtype=float).reshape(-1)
    if len(y) != len(x) or len(y) < 30 or not np.isin(y, [0.0, 1.0]).all():
        raise MacroEventError("need_at_least_30_binary_training_labels")
    if not np.isfinite(l2) or l2 < 0 or max_iter < 100:
        raise MacroEventError("invalid_logistic_training_configuration")

    base = float(y.mean())
    intercept = float(np.log(np.clip(base, 1e-6, 1-1e-6) /
                             (1-np.clip(base, 1e-6, 1-1e-6))))
    weights = np.zeros(x.shape[1], dtype=float)
    # Full-batch gradient descent with conservative fixed learning rate.
    lr = 0.05
    for _ in range(max_iter):
        z = np.clip(x @ weights + intercept, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        error = p - y
        grad_w = (x.T @ error) / len(y) + l2 * weights / len(y)
        grad_b = float(error.mean())
        new_weights = weights - lr * grad_w
        new_intercept = intercept - lr * grad_b
        if max(np.max(np.abs(new_weights-weights)), abs(new_intercept-intercept)) < 1e-9:
            weights, intercept = new_weights, new_intercept
            break
        weights, intercept = new_weights, new_intercept
    return LogisticModel(names, mean, scale, weights, intercept, len(y), base)


def predict_beat_probability(model: LogisticModel, features: pd.DataFrame) -> dict[str, Any]:
    if not isinstance(model, LogisticModel):
        raise MacroEventError("invalid_logistic_model")
    if any(name not in features.columns for name in model.feature_names):
        raise MacroEventError("prediction_features_do_not_match_training")
    x = features[model.feature_names].to_numpy(dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if not np.isfinite(x).all():
        raise MacroEventError("prediction_features_contain_non_finite_values")
    z = np.clip(((x-model.mean)/model.scale) @ model.weights + model.intercept, -30, 30)
    p = 1.0/(1.0+np.exp(-z))
    return {
        "probability_beat": float(p[-1]),
        "probability_not_beat": float(1-p[-1]),
        "historical_training_base_rate": model.base_rate,
        "training_rows": model.training_rows,
        "feature_contributions_log_odds": {
            name: float(value*weight)
            for name, value, weight in zip(model.feature_names,
                ((x[-1]-model.mean)/model.scale), model.weights)
        },
        "calibration_status": "requires_chronological_out_of_sample_calibration",
    }


def fit_market_reaction_model(
    features: pd.DataFrame,
    forward_returns: pd.Series | np.ndarray,
    *,
    feature_names: list[str] | None = None,
    ridge: float = 10.0,
) -> RidgeReactionModel:
    """Fit a regularised linear challenger for forward FX returns after events.

    forward_returns must be measured from the event timestamp to one fixed,
    declared horizon. Do not mix horizons or use pre-event returns as labels.
    """
    names, x, mean, scale = _prepare_matrix(features, feature_names)
    y = np.asarray(forward_returns, dtype=float).reshape(-1)
    if len(y) != len(x) or len(y) < 30 or not np.isfinite(y).all():
        raise MacroEventError("need_at_least_30_finite_reaction_labels")
    if not np.isfinite(ridge) or ridge < 0:
        raise MacroEventError("invalid_ridge_penalty")
    target_mean = float(y.mean())
    centered = y - target_mean
    weights = np.linalg.solve(x.T @ x + ridge*np.eye(x.shape[1]), x.T @ centered)
    return RidgeReactionModel(names, mean, scale, weights, target_mean, len(y), target_mean)


def predict_market_reaction(model: RidgeReactionModel, features: pd.DataFrame) -> dict[str, Any]:
    if not isinstance(model, RidgeReactionModel):
        raise MacroEventError("invalid_reaction_model")
    if any(name not in features.columns for name in model.feature_names):
        raise MacroEventError("prediction_features_do_not_match_training")
    x = features[model.feature_names].to_numpy(dtype=float)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if not np.isfinite(x).all():
        raise MacroEventError("prediction_features_contain_non_finite_values")
    predicted = ((x-model.mean)/model.scale) @ model.weights + model.intercept
    return {
        "predicted_forward_return": float(predicted[-1]),
        "training_rows": model.training_rows,
        "target_mean_return": model.target_mean,
        "calibration_status": "requires_chronological_out_of_sample_validation",
    }


def probability_scores(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Return Brier score and log loss for binary probabilities."""
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    y = np.asarray(labels, dtype=float).reshape(-1)
    if len(p) != len(y) or len(y) == 0 or not np.isfinite(p).all():
        raise MacroEventError("invalid_probability_scoring_inputs")
    if not np.isin(y, [0.0, 1.0]).all() or np.any((p < 0) | (p > 1)):
        raise MacroEventError("probabilities_or_labels_out_of_range")
    clipped = np.clip(p, 1e-12, 1-1e-12)
    return {
        "n": int(len(y)),
        "brier_score": float(np.mean((p-y)**2)),
        "log_loss": float(-np.mean(y*np.log(clipped)+(1-y)*np.log(1-clipped))),
        "base_rate": float(y.mean()),
    }
