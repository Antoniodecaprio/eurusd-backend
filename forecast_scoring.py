"""Prequential scoring for persisted EUR/USD forecast outcomes.

This module is deliberately separate from model fitting and trade execution.
Only forecasts whose realized bar timestamp has passed are scored. Baseline
probabilities are estimated from earlier matured outcomes only.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "forecast_id",
    "forecast_origin_utc",
    "target_time_utc",
    "realized_time_utc",
    "horizon_candles",
    "origin_price",
    "target_price",
    "probability_up",
}


def _as_utc(values: pd.Series, field: str) -> pd.Series:
    parsed = pd.to_datetime(values, utc=True, errors="coerce")
    if parsed.isna().any():
        raise ValueError(f"{field} contains missing or invalid timestamps.")
    return parsed


def score_matured_forecasts(
    records: Iterable[dict] | pd.DataFrame,
    as_of_utc=None,
    min_prior_outcomes: int = 30,
    reliability_bins: int = 10,
) -> dict:
    """Score matured directional forecasts without using future outcomes in baselines.

    Expected columns include realized_time_utc and horizon_candles. A forecast is
    considered matured only when its realized candle timestamp <= as_of_utc.
    The comparison baseline is the empirical up-rate among earlier maturity
    cohorts with the same completed-candle horizon. Until enough prior
    outcomes exist, a neutral 0.5 baseline is used and explicitly reported.
    """
    if min_prior_outcomes < 1 or reliability_bins < 2:
        raise ValueError("min_prior_outcomes must be >= 1 and reliability_bins >= 2.")
    frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError("Missing forecast scoring columns: " + ", ".join(sorted(missing)))
    if frame.empty:
        return {"status": "insufficient_data", "reason": "no_forecasts", "sample_count": 0}

    frame = frame[list(REQUIRED_COLUMNS)].copy()
    frame["forecast_origin_utc"] = _as_utc(frame["forecast_origin_utc"], "forecast_origin_utc")
    frame["target_time_utc"] = _as_utc(frame["target_time_utc"], "target_time_utc")
    frame["realized_time_utc"] = _as_utc(frame["realized_time_utc"], "realized_time_utc")
    frame["horizon_candles"] = pd.to_numeric(frame["horizon_candles"], errors="coerce")
    for col in ("origin_price", "target_price", "probability_up"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[["origin_price", "target_price", "probability_up", "horizon_candles"]].isna().any().any():
        raise ValueError("Price and probability fields must be finite numbers.")
    numeric = frame[["origin_price", "target_price", "probability_up", "horizon_candles"]].to_numpy(float)
    if not np.isfinite(numeric).all() or (frame[["origin_price", "target_price"]] <= 0).any().any():
        raise ValueError("Prices must be positive and all numeric values finite.")
    if not frame["horizon_candles"].gt(0).all() or not np.equal(frame["horizon_candles"] % 1, 0).all():
        raise ValueError("horizon_candles must contain positive whole-number bar counts.")
    if not frame["probability_up"].between(0.0, 1.0).all():
        raise ValueError("probability_up must be between 0 and 1.")
    if (frame["target_time_utc"] <= frame["forecast_origin_utc"]).any():
        raise ValueError("Every target_time_utc must follow its forecast origin.")
    if frame["forecast_id"].isna().any() or frame["forecast_id"].duplicated().any():
        raise ValueError("forecast_id values must be present and unique.")

    as_of = pd.Timestamp.now(tz="UTC") if as_of_utc is None else pd.Timestamp(as_of_utc)
    as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    frame = frame.loc[frame["realized_time_utc"] <= as_of].copy()
    if frame.empty:
        return {"status": "insufficient_data", "reason": "no_matured_forecasts", "sample_count": 0}

    frame["horizon_candles"] = frame["horizon_candles"].astype(int)
    frame["actual_up"] = (frame["target_price"] > frame["origin_price"]).astype(int)
    frame = frame.sort_values(
        ["realized_time_utc", "forecast_origin_utc", "forecast_id"]
    ).reset_index(drop=True)
    # All forecasts sharing a target timestamp mature together. Score their
    # baselines against strictly earlier maturity cohorts, then add the whole
    # cohort to history. Row-by-row updates would let one forecast's outcome
    # leak into another forecast's baseline when target timestamps tie.
    baseline = np.full(len(frame), 0.5, dtype=float)
    prior_counts = np.zeros(len(frame), dtype=int)
    history: dict[float, list[int]] = {}
    for _, cohort in frame.groupby(["realized_time_utc", "horizon_candles"], sort=True):
        horizon = float(cohort["horizon_candles"].iloc[0])
        outcomes = history.setdefault(horizon, [])
        indices = cohort.index.to_numpy(dtype=int)
        prior_counts[indices] = len(outcomes)
        if len(outcomes) >= min_prior_outcomes:
            baseline[indices] = float(np.mean(outcomes))
        history[horizon] = outcomes + cohort["actual_up"].astype(int).tolist()
    frame["baseline_probability"] = baseline
    frame["baseline_prior_count"] = prior_counts

    y = frame["actual_up"].to_numpy(dtype=int)
    p = np.clip(frame["probability_up"].to_numpy(dtype=float), 1e-7, 1 - 1e-7)
    b = np.clip(frame["baseline_probability"].to_numpy(dtype=float), 1e-7, 1 - 1e-7)
    candidate_brier = float(np.mean((p - y) ** 2))
    baseline_brier = float(np.mean((b - y) ** 2))
    candidate_logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    baseline_logloss = float(-np.mean(y * np.log(b) + (1 - y) * np.log(1 - b)))
    bins = []
    edges = np.linspace(0.0, 1.0, reliability_bins + 1)
    for index in range(reliability_bins):
        mask = ((p >= edges[index]) & (p < edges[index + 1])
                if index < reliability_bins - 1
                else (p >= edges[index]) & (p <= edges[index + 1]))
        if mask.any():
            bins.append({
                "lower_probability": float(edges[index]),
                "upper_probability": float(edges[index + 1]),
                "count": int(mask.sum()),
                "mean_forecast_probability": float(np.mean(p[mask])),
                "observed_up_frequency": float(np.mean(y[mask])),
            })
    count = int(len(frame))
    return {
        "status": "scored",
        "sample_count": count,
        "as_of_utc": as_of.isoformat(),
        "matured_only": True,
        "baseline_method": "prequential_empirical_up_rate_by_completed_H1_candle_horizon; neutral_0.5_until_minimum_history",
        "minimum_prior_outcomes": int(min_prior_outcomes),
        "baseline_warmup_forecasts": int((frame["baseline_prior_count"] < min_prior_outcomes).sum()),
        "actual_up_rate": float(np.mean(y)),
        "candidate": {
            "brier_score": candidate_brier,
            "log_loss": candidate_logloss,
            "directional_accuracy_at_0_5": float(np.mean((p >= 0.5) == (y == 1))),
        },
        "baseline": {
            "brier_score": baseline_brier,
            "log_loss": baseline_logloss,
        },
        "brier_skill_score_vs_prequential_baseline": (
            float(1.0 - candidate_brier / baseline_brier) if baseline_brier > 0 else None
        ),
        "log_loss_skill_vs_prequential_baseline": (
            float(1.0 - candidate_logloss / baseline_logloss) if baseline_logloss > 0 else None
        ),
        "reliability_bins": bins,
        "horizon_candles": sorted(int(v) for v in frame["horizon_candles"].unique()),
        "limitations": [
            "Forecasts with overlapping target windows are not independent observations.",
            "Skill estimates are descriptive; confidence intervals require block-aware resampling.",
            "Exact completed-candle-horizon baselines may remain in neutral warmup for sparse horizon groups.",
        ],
    }
