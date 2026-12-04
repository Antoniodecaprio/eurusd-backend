"""Point-in-time macro data adapters and chronological challenger evaluation.

FRED/ALFRED observations are returned with conservative date-only availability:
an observation vintage dated D is treated as usable from 00:00 UTC on D+1.
Historical market consensus is not provided by FRED and must be ingested separately
with source and timestamp provenance.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .macro_event_intelligence import (
    MacroEventError, fit_beat_probability_model,
    predict_beat_probability, probability_scores,
)

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"


class MacroDataError(RuntimeError):
    """Macro data provider or provenance failure."""


def fetch_fred_vintages(
    series_id: str, *, api_key: str | None = None,
    observation_start: str | None = None, observation_end: str | None = None,
    timeout: int = 20,
) -> pd.DataFrame:
    """Fetch ALFRED vintages; use next UTC day as conservative availability."""
    key = (api_key or os.getenv("FRED_API_KEY", "")).strip()
    if not key:
        raise MacroDataError("fred_api_key_missing")
    params: dict[str, Any] = {
        "series_id": series_id, "api_key": key, "file_type": "json",
        "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
        "limit": 100000, "sort_order": "asc", "offset": 0,
    }
    if observation_start:
        params["observation_start"] = observation_start
    if observation_end:
        params["observation_end"] = observation_end
    try:
        all_rows: list[dict[str, Any]] = []
        while True:
            response = requests.get(FRED_OBSERVATIONS_URL, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            page_rows = payload.get("observations")
            if not isinstance(page_rows, list):
                raise MacroDataError("fred_observations_missing")
            all_rows.extend(page_rows)
            total_count = int(payload.get("count", len(all_rows)))
            if len(all_rows) >= total_count or not page_rows:
                break
            params["offset"] = len(all_rows)
        payload = {"observations": all_rows}
    except Exception as exc:
        raise MacroDataError(f"fred_request_failed:{type(exc).__name__}") from exc
    rows = payload.get("observations")
    if not isinstance(rows, list):
        raise MacroDataError("fred_observations_missing")
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=[
            "series_id", "observation_date", "value", "vintage_date",
            "available_at", "availability_precision", "source",
        ])
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["observation_date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True)
    frame["vintage_date"] = pd.to_datetime(frame["realtime_start"], errors="coerce", utc=True)
    frame = frame.loc[np.isfinite(frame["value"]) & frame["observation_date"].notna()
                      & frame["vintage_date"].notna()].copy()
    frame["available_at"] = frame["vintage_date"] + pd.Timedelta(days=1)
    frame["series_id"] = series_id
    frame["availability_precision"] = "date_only_conservative_next_utc_day"
    frame["source"] = "FRED/ALFRED"
    return frame[[
        "series_id", "observation_date", "value", "vintage_date",
        "available_at", "availability_precision", "source",
    ]].sort_values(["observation_date", "available_at"]).reset_index(drop=True)


def fetch_us_2y_yield_vintages(**kwargs: Any) -> pd.DataFrame:
    """US 2-year Treasury constant-maturity yield (FRED DGS2)."""
    return fetch_fred_vintages("DGS2", **kwargs)


def fetch_us_payroll_vintages(**kwargs: Any) -> pd.DataFrame:
    """US total nonfarm payroll level (PAYEMS); calculate changes within vintage."""
    return fetch_fred_vintages("PAYEMS", **kwargs)


def payroll_changes_from_vintages(vintages: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct monthly PAYEMS changes from internally consistent ALFRED snapshots.

    Each output row is calculated from two adjacent payroll levels that were both
    valid in the same vintage. This avoids differencing a revised current month
    against an older, unrevised prior month. Availability remains conservative:
    vintage date plus one UTC day.
    """
    required = {"observation_date", "value", "vintage_date"}
    if vintages is None or vintages.empty or not required.issubset(vintages.columns):
        raise MacroDataError("payroll_vintages_missing_required_columns")
    frame = vintages.copy()
    for col in ("observation_date", "vintage_date"):
        frame[col] = pd.to_datetime(frame[col], utc=True, errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    if "realtime_end" in frame.columns:
        frame["realtime_end"] = pd.to_datetime(frame["realtime_end"], utc=True, errors="coerce")
    else:
        frame["realtime_end"] = pd.Timestamp("9999-12-31", tz="UTC")
    frame = frame.loc[
        frame["observation_date"].notna() & frame["vintage_date"].notna()
        & frame["realtime_end"].notna() & np.isfinite(frame["value"])
    ].copy()
    if frame.empty:
        raise MacroDataError("no_valid_payroll_vintages")
    snapshots = []
    for vintage in sorted(frame["vintage_date"].drop_duplicates()):
        known = frame.loc[
            (frame["vintage_date"] <= vintage) & (frame["realtime_end"] >= vintage)
        ].sort_values(["observation_date", "vintage_date"])
        snapshot = known.drop_duplicates("observation_date", keep="last").sort_values("observation_date")
        if len(snapshot) < 2:
            continue
        snapshot = snapshot.copy()
        snapshot["payroll_change_thousands"] = snapshot["value"].diff()
        snapshot["prior_observation_date"] = snapshot["observation_date"].shift(1)
        snapshot = snapshot.dropna(subset=["payroll_change_thousands", "prior_observation_date"])
        snapshot["vintage_date"] = vintage
        snapshot["available_at"] = vintage + pd.Timedelta(days=1)
        snapshots.append(snapshot[[
            "observation_date", "prior_observation_date", "value",
            "payroll_change_thousands", "vintage_date", "available_at",
        ]])
    if not snapshots:
        return pd.DataFrame(columns=[
            "observation_date", "prior_observation_date", "value",
            "payroll_change_thousands", "vintage_date", "available_at",
        ])
    result = pd.concat(snapshots, ignore_index=True)
    return result.sort_values(["available_at", "observation_date"]).reset_index(drop=True)


def load_official_yield_csv(
    path: str | Path, *, series_name: str, source_name: str,
    availability_lag_days: int = 1,
) -> pd.DataFrame:
    """Load official CSV with observation_date,value and optional available_at.

    If no exact publication timestamp is present, apply a conservative lag.
    Preserve the source URL and downloaded file in the dataset manifest.
    """
    if availability_lag_days < 0:
        raise MacroDataError("availability_lag_days_must_be_nonnegative")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        raise MacroDataError(f"yield_csv_read_failed:{type(exc).__name__}") from exc
    if not {"observation_date", "value"}.issubset(frame.columns):
        raise MacroDataError("yield_csv_requires_observation_date_and_value")
    frame["observation_date"] = pd.to_datetime(frame["observation_date"], errors="coerce", utc=True)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.loc[frame["observation_date"].notna() & np.isfinite(frame["value"])].copy()
    if "available_at" in frame.columns:
        frame["available_at"] = pd.to_datetime(frame["available_at"], errors="coerce", utc=True)
        frame = frame.loc[frame["available_at"].notna()].copy()
        precision = "source_publication_timestamp"
    else:
        frame["available_at"] = (
            frame["observation_date"].dt.normalize()
            + pd.Timedelta(days=availability_lag_days + 1)
        )
        precision = f"date_only_plus_{availability_lag_days + 1}_utc_days"
    frame["series_name"] = series_name
    frame["source"] = source_name
    frame["availability_precision"] = precision
    return frame[[
        "series_name", "observation_date", "value", "available_at",
        "availability_precision", "source",
    ]].sort_values("available_at").reset_index(drop=True)


def expanding_window_beat_evaluation(
    features: pd.DataFrame, labels: pd.Series | np.ndarray, *,
    minimum_training_rows: int = 30, step: int = 1,
    feature_names: list[str] | None = None,
) -> dict[str, Any]:
    """Prequential expanding-window probability evaluation vs base-rate baseline."""
    y = np.asarray(labels, dtype=float).reshape(-1)
    if features is None or len(features) != len(y) or len(y) <= minimum_training_rows:
        raise MacroEventError("insufficient_chronological_rows_for_walk_forward")
    if minimum_training_rows < 30 or step < 1 or not np.isin(y, [0.0, 1.0]).all():
        raise MacroEventError("invalid_walk_forward_configuration")
    if isinstance(features.index, pd.DatetimeIndex) and (
        not features.index.is_monotonic_increasing or features.index.has_duplicates
    ):
        raise MacroEventError("walk_forward_index_must_be_unique_and_chronological")
    numeric = features.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise MacroEventError("walk_forward_features_contain_non_finite_values")
    predictions, baseline, actual, origins = [], [], [], []
    for test_index in range(minimum_training_rows, len(y), step):
        train_y = y[:test_index]
        model = fit_beat_probability_model(
            features.iloc[:test_index], train_y, feature_names=feature_names
        )
        predictions.append(predict_beat_probability(
            model, features.iloc[[test_index]]
        )["probability_beat"])
        baseline.append(float(train_y.mean()))
        actual.append(float(y[test_index]))
        origins.append(str(features.index[test_index]))
    if not actual:
        raise MacroEventError("walk_forward_produced_no_predictions")
    model_scores = probability_scores(np.asarray(predictions), np.asarray(actual))
    baseline_scores = probability_scores(np.asarray(baseline), np.asarray(actual))
    denominator = baseline_scores["brier_score"]
    return {
        "status": "evaluated", "method": "expanding_window_prequential",
        "predictions": len(actual), "first_test_index": origins[0],
        "last_test_index": origins[-1], "challenger": model_scores,
        "historical_base_rate_baseline": baseline_scores,
        "brier_skill_vs_base_rate": (
            float(1.0-model_scores["brier_score"]/denominator) if denominator > 0 else None
        ),
        "interpretation": "positive_brier_skill_is_better_than_base_rate; negative_is_worse",
    }


def expanding_window_reaction_evaluation(
    features: pd.DataFrame, forward_returns: pd.Series | np.ndarray, *,
    minimum_training_rows: int = 30, step: int = 1,
    feature_names: list[str] | None = None, ridge: float = 10.0,
) -> dict[str, Any]:
    """Evaluate fixed-horizon forward-return regression against zero-return baseline."""
    from .macro_event_intelligence import fit_market_reaction_model, predict_market_reaction
    y = np.asarray(forward_returns, dtype=float).reshape(-1)
    if features is None or len(features) != len(y) or len(y) <= minimum_training_rows:
        raise MacroEventError("insufficient_chronological_rows_for_reaction_walk_forward")
    if minimum_training_rows < 30 or step < 1 or not np.isfinite(y).all():
        raise MacroEventError("invalid_reaction_walk_forward_configuration")
    if isinstance(features.index, pd.DatetimeIndex) and (
        not features.index.is_monotonic_increasing or features.index.has_duplicates
    ):
        raise MacroEventError("reaction_walk_forward_index_must_be_unique_and_chronological")
    predicted, actual, baseline = [], [], []
    for test_index in range(minimum_training_rows, len(y), step):
        model = fit_market_reaction_model(
            features.iloc[:test_index], y[:test_index],
            feature_names=feature_names, ridge=ridge,
        )
        output = predict_market_reaction(model, features.iloc[[test_index]])
        predicted.append(output["predicted_forward_return"])
        actual.append(float(y[test_index]))
        baseline.append(float(np.mean(y[:test_index])))
    pred, truth, base_pred = np.asarray(predicted), np.asarray(actual), np.asarray(baseline)
    if len(truth) == 0:
        raise MacroEventError("reaction_walk_forward_produced_no_predictions")
    mae = float(np.mean(np.abs(pred-truth)))
    zero_mae = float(np.mean(np.abs(truth)))
    mean_baseline_mae = float(np.mean(np.abs(base_pred-truth)))
    directional_accuracy = float(np.mean(np.sign(pred) == np.sign(truth)))
    baseline_directional_accuracy = float(np.mean(np.sign(base_pred) == np.sign(truth)))
    return {
        "status": "evaluated", "method": "expanding_window_prequential",
        "predictions": int(len(truth)), "challenger_mae": mae,
        "zero_return_baseline_mae": zero_mae,
        "mae_skill_vs_zero": float(1.0-mae/zero_mae) if zero_mae > 0 else None,
        "historical_mean_baseline_mae": mean_baseline_mae,
        "mae_skill_vs_historical_mean": (
            float(1.0-mae/mean_baseline_mae) if mean_baseline_mae > 0 else None
        ),
        "directional_accuracy": directional_accuracy,
        "historical_mean_baseline_directional_accuracy": baseline_directional_accuracy,
        "directional_skill_vs_historical_mean": directional_accuracy-baseline_directional_accuracy,
        "warning": "Use one fixed event-to-return horizon and include realistic spread/slippage in strategy evaluation.",
    }
