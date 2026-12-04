"""Timestamped EUR/USD forecast paths and NFP release feature engineering.

Research-only primitives. Forecast distributions must be estimated from
chronological training data; this module does not fetch prices/consensus or
claim its illustrative paths are calibrated.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


class ForecastPathError(ValueError):
    """Invalid timestamped forecast or NFP input."""


def build_timestamped_forecast_path(
    *,
    reference_price: float,
    forecast_origin: Any,
    horizons_minutes: list[int],
    expected_log_returns: list[float],
    cumulative_log_return_std: list[float],
    confidence_levels: tuple[float, ...] = (0.50, 0.90),
) -> dict[str, Any]:
    """Build a median price path and central prediction bands at exact horizons.

    expected_log_returns and cumulative_log_return_std are cumulative from the
    same forecast origin, not per-step increments. Their estimates must be
    produced out-of-sample by the caller. Normal quantiles are a transparent
    baseline, not a claim that FX returns are normally distributed.
    """
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ForecastPathError("reference_price_must_be_positive_and_finite")
    origin = pd.Timestamp(forecast_origin)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    if not horizons_minutes or len(horizons_minutes) != len(expected_log_returns) or len(horizons_minutes) != len(cumulative_log_return_std):
        raise ForecastPathError("horizon_and_forecast_arrays_must_have_equal_nonzero_length")
    h = np.asarray(horizons_minutes, dtype=int)
    mu = np.asarray(expected_log_returns, dtype=float)
    sigma = np.asarray(cumulative_log_return_std, dtype=float)
    if (h <= 0).any() or not np.all(np.diff(h) > 0):
        raise ForecastPathError("horizons_must_be_positive_and_strictly_increasing")
    if not np.isfinite(mu).all() or not np.isfinite(sigma).all() or (sigma <= 0).any():
        raise ForecastPathError("returns_and_uncertainty_must_be_finite_with_positive_sigma")
    levels = tuple(sorted(set(float(x) for x in confidence_levels)))
    if not levels or any(x <= 0 or x >= 1 for x in levels):
        raise ForecastPathError("confidence_levels_must_be_between_zero_and_one")

    rows = []
    for minute, mean, std in zip(h, mu, sigma):
        row = {
            "timestamp": (origin + pd.Timedelta(minutes=int(minute))).isoformat(),
            "horizon_minutes": int(minute),
            "median_price": float(reference_price * np.exp(mean)),
            "expected_log_return": float(mean),
            "probability_up": float(norm.cdf(mean / std)),
            "return_std": float(std),
        }
        for level in levels:
            z = float(norm.ppf((1.0 + level) / 2.0))
            row[f"lower_{int(level*100)}"] = float(reference_price * np.exp(mean-z*std))
            row[f"upper_{int(level*100)}"] = float(reference_price * np.exp(mean+z*std))
        rows.append(row)
    return {
        "status": "research_forecast_path",
        "reference_price": float(reference_price),
        "forecast_origin": origin.isoformat(),
        "path": rows,
        "distribution_assumption": "normal_log_return_baseline; calibrate with out_of_sample residuals",
        "calibration_status": "unverified_until_walk_forward_validation",
    }


def build_nfp_release_features(
    releases: pd.DataFrame,
    *,
    forecast_origin: Any,
    error_scales: dict[str, float],
    staleness_half_life_days: float = 45.0,
) -> dict[str, Any]:
    """Build a point-in-time NFP surprise vector without collapsing components.

    Required rows use indicator names: payrolls, unemployment_rate,
    average_hourly_earnings, participation_rate, average_workweek.
    Each row requires actual, consensus, prior, available_at. Optional
    revised_prior is included as a separate revision feature. Error scales
    are historical forecast-error standard deviations, estimated only from
    releases available before forecast_origin.
    """
    required = {"indicator", "actual", "consensus", "prior", "available_at"}
    if releases is None or releases.empty or not required.issubset(releases.columns):
        raise ForecastPathError("nfp_release_missing_required_columns")
    origin = pd.Timestamp(forecast_origin)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    frame = releases.copy()
    frame["available_at"] = pd.to_datetime(frame["available_at"], utc=True, errors="coerce")
    frame = frame.loc[frame["available_at"].notna() & (frame["available_at"] <= origin)].copy()
    if frame.empty:
        raise ForecastPathError("no_nfp_components_available_at_origin")
    frame = frame.sort_values("available_at").groupby("indicator", as_index=False).tail(1)
    supported = {"payrolls", "unemployment_rate", "average_hourly_earnings", "participation_rate", "average_workweek"}
    frame = frame.loc[frame["indicator"].isin(supported)].copy()
    if frame.empty:
        raise ForecastPathError("no_supported_nfp_components")
    features = {}
    for _, row in frame.iterrows():
        name = str(row["indicator"])
        if name not in error_scales or not np.isfinite(error_scales[name]) or error_scales[name] <= 0:
            raise ForecastPathError(f"missing_valid_historical_error_scale:{name}")
        actual, consensus, prior = (float(row[k]) for k in ("actual", "consensus", "prior"))
        scale = float(error_scales[name])
        if not np.isfinite([actual, consensus, prior]).all():
            raise ForecastPathError(f"non_finite_nfp_value:{name}")
        raw_surprise = (actual-consensus)/scale
        raw_momentum = (actual-prior)/scale
        item = {
            "raw_surprise_z": float(raw_surprise),
            "raw_momentum_z": float(raw_momentum),
            "available_at": row["available_at"].isoformat(),
        }
        # Only the headline payroll count and unemployment rate receive a
        # provisional labour-strength polarity. Wages, participation and hours
        # are kept separate: their FX effect is conditional on inflation and
        # labour-supply context, so assigning a universal USD sign is unsafe.
        if name == "payrolls":
            item["labour_strength_surprise_z"] = float(raw_surprise)
            item["labour_strength_momentum_z"] = float(raw_momentum)
        elif name == "unemployment_rate":
            item["labour_strength_surprise_z"] = float(-raw_surprise)
            item["labour_strength_momentum_z"] = float(-raw_momentum)
        elif name == "average_hourly_earnings":
            item["wage_pressure_surprise_z"] = float(raw_surprise)
            item["wage_pressure_momentum_z"] = float(raw_momentum)
        elif name == "average_workweek":
            item["hours_demand_surprise_z"] = float(raw_surprise)
            item["hours_demand_momentum_z"] = float(raw_momentum)
        else:
            item["participation_surprise_z"] = float(raw_surprise)
            item["participation_momentum_z"] = float(raw_momentum)
        if "revised_prior" in frame.columns and pd.notna(row.get("revised_prior")):
            revised = float(row["revised_prior"])
            if not np.isfinite(revised):
                raise ForecastPathError(f"non_finite_nfp_revision:{name}")
            item["revision_z"] = float((revised-prior)/scale)
        features[name] = item
    return {
        "status": "point_in_time_nfp_features",
        "forecast_origin": origin.isoformat(),
        "components": features,
        "component_count": len(features),
        "interpretation": "component z-scores are separate; only payrolls and unemployment have provisional labour-strength polarity; FX effects require empirical calibration",
        "missing_components": sorted(supported-set(features)),
    }
