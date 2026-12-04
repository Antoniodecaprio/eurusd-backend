"""Research utilities for timestamped forecast paths, trade plans and scoring.

All functions are deterministic transformations of supplied data. They do not
fetch prices, invent consensus, place orders, or claim calibration. Callers
must supply point-in-time inputs and genuinely out-of-sample path simulations.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class ForecastProductError(ValueError):
    """Invalid forecast product input."""


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _validate_paths(paths: np.ndarray, timestamps: list[Any]) -> tuple[np.ndarray, list[str]]:
    values = np.asarray(paths, dtype=float)
    if values.ndim != 2 or values.shape[0] < 100 or values.shape[1] != len(timestamps):
        raise ForecastProductError("paths_require_at_least_100_simulations_and_matching_timestamps")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ForecastProductError("simulated_prices_must_be_positive_and_finite")
    parsed = [_utc(t) for t in timestamps]
    if not parsed or any(b <= a for a, b in zip(parsed, parsed[1:])):
        raise ForecastProductError("forecast_timestamps_must_be_strictly_increasing")
    return values, [t.isoformat() for t in parsed]


def summarise_simulated_paths(
    paths: np.ndarray,
    *,
    timestamps: list[Any],
    reference_price: float,
    confidence_levels: tuple[float, ...] = (0.50, 0.90),
) -> dict[str, Any]:
    """Summarise empirical simulated paths; avoids imposing Gaussian bands."""
    values, iso_times = _validate_paths(paths, timestamps)
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ForecastProductError("reference_price_must_be_positive_and_finite")
    levels = sorted(set(float(v) for v in confidence_levels))
    if not levels or any(v <= 0 or v >= 1 for v in levels):
        raise ForecastProductError("confidence_levels_must_be_between_zero_and_one")
    rows = []
    for j, timestamp in enumerate(iso_times):
        prices = values[:, j]
        row = {
            "timestamp": timestamp,
            "median_price": float(np.quantile(prices, 0.5)),
            "mean_price": float(np.mean(prices)),
            "probability_up": float(np.mean(prices > reference_price)),
            "probability_down": float(np.mean(prices < reference_price)),
            "simulation_count": int(values.shape[0]),
        }
        for level in levels:
            tail = (1.0-level)/2.0
            row[f"lower_{int(level*100)}"] = float(np.quantile(prices, tail))
            row[f"upper_{int(level*100)}"] = float(np.quantile(prices, 1.0-tail))
        rows.append(row)
    return {
        "status": "research_forecast_path",
        "reference_price": float(reference_price),
        "path": rows,
        "distribution_method": "empirical_quantiles_from_simulated_paths",
        "calibration_status": "must_be_verified_on_chronological_out_of_sample_forecasts",
    }


def derive_trade_plan(
    paths: np.ndarray,
    *,
    timestamps: list[Any],
    reference_price: float,
    direction: str,
    entry_price: float,
    stop_pips: float,
    target_pips: float,
    pip_size: float = 0.0001,
    round_trip_cost_pips: float = 1.2,
    minimum_tp_before_sl_probability: float = 0.60,
    minimum_net_reward_risk: float = 1.25,
) -> dict[str, Any]:
    """Derive a research trade plan from simulated price paths and first touches.

    Path prices are assumed to be executable mid-price approximations. The
    round_trip_cost_pips input is deducted from gross reward/risk; users must
    calibrate spread, commission and slippage for their broker. If both levels
    are crossed between sampled timestamps, the result is ambiguous and is
    conservatively counted as not reaching TP first.
    """
    values, iso_times = _validate_paths(paths, timestamps)
    if direction not in {"BUY", "SELL"}:
        raise ForecastProductError("direction_must_be_BUY_or_SELL")
    numeric = (reference_price, entry_price, stop_pips, target_pips, pip_size,
               round_trip_cost_pips, minimum_tp_before_sl_probability, minimum_net_reward_risk)
    if not all(np.isfinite(v) for v in numeric):
        raise ForecastProductError("trade_plan_inputs_must_be_finite")
    if reference_price <= 0 or entry_price <= 0 or pip_size <= 0 or stop_pips <= 0 or target_pips <= 0:
        raise ForecastProductError("prices_and_barrier_distances_must_be_positive")
    if round_trip_cost_pips < 0 or not 0 < minimum_tp_before_sl_probability <= 1 or minimum_net_reward_risk <= 0:
        raise ForecastProductError("invalid_cost_or_trade_threshold")
    sign = 1.0 if direction == "BUY" else -1.0
    stop = entry_price - sign*stop_pips*pip_size
    target = entry_price + sign*target_pips*pip_size
    # First sampled timestamp is the first possible decision point after origin.
    outcomes = []
    for path in values:
        outcome = "unresolved"
        for price in path:
            tp_hit = price >= target if direction == "BUY" else price <= target
            sl_hit = price <= stop if direction == "BUY" else price >= stop
            if tp_hit and sl_hit:
                outcome = "ambiguous"
                break
            if tp_hit:
                outcome = "tp_first"
                break
            if sl_hit:
                outcome = "sl_first"
                break
        outcomes.append(outcome)
    count = len(outcomes)
    p_tp = outcomes.count("tp_first") / count
    p_sl = outcomes.count("sl_first") / count
    p_ambiguous = outcomes.count("ambiguous") / count
    p_unresolved = outcomes.count("unresolved") / count
    net_reward = target_pips-round_trip_cost_pips
    net_risk = stop_pips+round_trip_cost_pips
    rr = net_reward/net_risk if net_risk > 0 else float("-inf")
    # Unresolved and ambiguous simulations are not counted as TP-first.
    eligible = p_tp >= minimum_tp_before_sl_probability and rr >= minimum_net_reward_risk and net_reward > 0
    return {
        "status": "candidate" if eligible else "no_trade",
        "direction": direction,
        "entry": float(entry_price),
        "stop_loss": float(stop),
        "take_profit": float(target),
        "stop_distance_pips": float(stop_pips),
        "target_distance_pips": float(target_pips),
        "round_trip_cost_assumption_pips": float(round_trip_cost_pips),
        "net_reward_risk": float(rr),
        "probability_tp_before_sl": float(p_tp),
        "probability_sl_before_tp": float(p_sl),
        "probability_ambiguous": float(p_ambiguous),
        "probability_unresolved": float(p_unresolved),
        "simulation_count": int(count),
        "decision_rule": {
            "minimum_tp_before_sl_probability": minimum_tp_before_sl_probability,
            "minimum_net_reward_risk": minimum_net_reward_risk,
        },
        "warning": "research_only; validate path calibration, executable bid/ask, spread, commission and slippage before use",
    }


def score_timestamped_forecast(
    forecast_path: list[dict[str, Any]],
    actual_prices: pd.Series,
    *,
    reference_price: float,
) -> dict[str, Any]:
    """Score one frozen forecast against actuals at matching timestamps."""
    if not forecast_path or not isinstance(actual_prices, pd.Series) or actual_prices.empty:
        raise ForecastProductError("forecast_and_actual_series_required")
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ForecastProductError("reference_price_must_be_positive_and_finite")
    actual = actual_prices.copy()
    actual.index = pd.to_datetime(actual.index, utc=True, errors="coerce")
    actual = pd.to_numeric(actual, errors="coerce")
    actual = actual.loc[actual.index.notna() & np.isfinite(actual)].sort_index()
    if actual.index.has_duplicates:
        actual = actual[~actual.index.duplicated(keep="last")]
    rows = []
    for item in forecast_path:
        stamp = _utc(item["timestamp"])
        if stamp not in actual.index:
            continue
        observed = float(actual.loc[stamp])
        median = float(item["median_price"])
        if not np.isfinite(median) or median <= 0 or observed <= 0:
            continue
        row = {"timestamp": stamp.isoformat(), "actual_price": observed,
               "median_price": median, "absolute_error_pips": abs(median-observed)*10000.0,
               "signed_error_pips": (median-observed)*10000.0,
               "direction_correct": bool((median > reference_price) == (observed > reference_price))}
        for level in (50, 90):
            lower, upper = item.get(f"lower_{level}"), item.get(f"upper_{level}")
            if lower is not None and upper is not None:
                row[f"covered_{level}"] = bool(float(lower) <= observed <= float(upper))
        rows.append(row)
    if not rows:
        raise ForecastProductError("no_actual_prices_at_forecast_timestamps")
    result = {
        "status": "provisional" if len(rows) < 30 else "evaluated",
        "matched_timestamps": len(rows),
        "mae_pips": float(np.mean([r["absolute_error_pips"] for r in rows])),
        "rmse_pips": float(np.sqrt(np.mean([r["signed_error_pips"]**2 for r in rows]))),
        "mean_signed_error_pips": float(np.mean([r["signed_error_pips"] for r in rows])),
        "directional_accuracy": float(np.mean([r["direction_correct"] for r in rows])),
        "timestamp_scores": rows,
    }
    for level in (50, 90):
        key = f"covered_{level}"
        available = [r[key] for r in rows if key in r]
        if available:
            result[f"interval_{level}_coverage"] = float(np.mean(available))
            result[f"interval_{level}_nominal"] = level/100.0
    return result
