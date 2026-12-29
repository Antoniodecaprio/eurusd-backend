"""Indicator-conditioned EUR/USD research scenarios.

Conditional paths are model hypotheses, not calibrated probabilities. The
adaptive forecast remains the anchor; trend structure can exert a larger but
bounded influence, while volatility is represented as a range envelope rather
than a fictitious directional signal.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .technical_context import build_technical_context


def _path(baseline: list[dict[str, Any]], prices: np.ndarray) -> list[dict[str, Any]]:
    return [
        {"timestamp": row["timestamp"], "median_price": float(price)}
        for row, price in zip(baseline, prices)
    ]


def build_factor_scenarios(
    candles: pd.DataFrame,
    fit: dict[str, Any],
    baseline_path: list[dict[str, Any]],
    reference_price: float,
    technical: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if candles is None or candles.empty or not baseline_path:
        raise ValueError("scenario_generation_requires_candles_and_baseline_path")
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("scenario_reference_price_must_be_positive")
    technical = technical if technical is not None else build_technical_context(candles)
    close = pd.to_numeric(candles["close"], errors="coerce").dropna()
    log_returns = np.diff(np.log(close.to_numpy(dtype=float)))
    if len(log_returns) < 60:
        raise ValueError("scenario_generation_requires_60_returns")

    recent_window = min(48, len(log_returns))
    long_window = min(240, len(log_returns))
    sigma = float(np.std(log_returns[-long_window:], ddof=1))
    short_sigma = float(np.std(log_returns[-recent_window:], ddof=1))
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(short_sigma):
        raise ValueError("scenario_volatility_not_estimable")

    trend = technical["trend"]
    momentum = technical["momentum"]
    volatility = technical["volatility"]
    missing_inputs: list[str] = []
    non_finite_inputs: list[str] = []

    def _indicator(container: dict[str, Any], key: str) -> float | None:
        value = container.get(key)
        if value is None:
            missing_inputs.append(key)
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            non_finite_inputs.append(key)
            return None
        if not np.isfinite(number):
            non_finite_inputs.append(key)
            return None
        return number

    atr_fraction = _indicator(volatility, "atr_fraction")
    ema20, ema50, ema200 = _indicator(trend, "ema_20"), _indicator(trend, "ema_50"), _indicator(trend, "ema_200")
    macd_hist = _indicator(momentum, "macd_histogram")
    rsi = _indicator(momentum, "rsi_14")
    adx = _indicator(trend, "adx_14")
    pdi, mdi = _indicator(trend, "plus_di_14"), _indicator(trend, "minus_di_14")

    # Build a structural score from distinct evidence families. No single
    # indicator is allowed to dominate, and ADX scales conviction, not direction.
    ema_fast_score = 0.0 if ema20 is None or ema50 is None else float(np.tanh(((ema20 - ema50) / reference_price) / max(sigma, 1e-12)))
    ema_slow_score = 0.0 if ema200 is None else float(np.tanh(((reference_price - ema200) / reference_price) / max(2.0 * sigma, 1e-12)))
    di_score = 0.0 if pdi is None or mdi is None else float(np.clip((float(pdi) - float(mdi)) / 40.0, -1.0, 1.0))
    macd_score = 0.0 if macd_hist is None else float(np.tanh((float(macd_hist) / reference_price) / max(sigma, 1e-12)))
    rsi_score = 0.0 if rsi is None else float(np.clip((float(rsi) - 50.0) / 25.0, -1.0, 1.0))
    raw_structure = 0.30 * ema_fast_score + 0.20 * ema_slow_score + 0.25 * di_score + 0.15 * macd_score + 0.10 * rsi_score
    trend_strength = float(np.clip(((float(adx) if adx is not None else 15.0) - 15.0) / 20.0, 0.0, 1.0))
    structure_score = float(np.tanh(1.5 * raw_structure)) * (0.30 + 0.70 * trend_strength)
    # A modest bounded adjustment: up to 0.25 innovation sigma per bar.
    trend_drift = float(np.clip(structure_score * 0.25 * sigma, -0.25 * sigma, 0.25 * sigma))
    if not (np.isfinite(structure_score) and np.isfinite(trend_drift) and np.isfinite(trend_strength)):
        raise ValueError("scenario_structure_not_finite")

    base_prices = np.asarray([float(row["median_price"]) for row in baseline_path], dtype=float)
    if not np.isfinite(base_prices).all() or np.any(base_prices <= 0):
        raise ValueError("scenario_baseline_prices_invalid")
    base_logs = np.log(base_prices)
    steps = len(base_logs)
    step_index = np.arange(1, steps + 1, dtype=float)

    # Scenario 1: current directional structure persists.
    continuation = np.exp(base_logs + trend_drift * step_index)
    scenarios: list[dict[str, Any]] = [{
        "id": "trend_continuation",
        "label": "Trend continuation",
        "status": "available",
        "assumption": "The current combined EMA, directional-index, MACD and RSI structure persists; adjustment is capped at 0.25 recent innovation sigma per bar.",
        "directional_score": structure_score,
        "per_bar_log_adjustment": trend_drift,
        "path": _path(baseline_path, continuation),
    }]

    # Scenario 2: the current impulse gradually loses influence.
    decay = np.power(0.94, step_index - 1.0)
    cumulative_fade = np.cumsum(trend_drift * decay)
    fade_prices = np.exp(base_logs + cumulative_fade)
    scenarios.append({
        "id": "trend_fade",
        "label": "Trend weakening / fade",
        "status": "available",
        "assumption": "Current directional pressure decays by 6% per forecast bar toward the adaptive baseline; this is a persistence stress test, not a reversal call.",
        "decay_per_bar": 0.94,
        "path": _path(baseline_path, fade_prices),
    })

    # Scenario 3: independent directional-pressure path from +DI/-DI.
    # Only publish it when the directional-index spread is meaningful.
    di_gap = None if pdi is None or mdi is None else float(pdi) - float(mdi)
    if di_gap is not None and abs(di_gap) >= 5.0:
        di_drift = float(np.clip((di_gap / 40.0) * trend_strength * 0.20 * sigma, -0.20 * sigma, 0.20 * sigma))
        di_prices = np.exp(base_logs + di_drift * step_index)
        scenarios.append({
            "id": "directional_pressure",
            "label": "Directional pressure (+DI / -DI)",
            "status": "available",
            "assumption": "Conditional path using the observed directional-index balance, scaled by ADX trend strength; it is shown separately to expose disagreement with the broader structure score.",
            "directional_index_gap": di_gap,
            "per_bar_log_adjustment": di_drift,
            "path": _path(baseline_path, di_prices),
        })
    else:
        scenarios.append({
            "id": "directional_pressure",
            "label": "Directional pressure (+DI / -DI)",
            "status": "insufficient_directional_separation",
            "assumption": "No separate directional-index path is drawn because +DI and -DI are not sufficiently separated.",
            "directional_index_gap": di_gap,
            "path": [],
        })

    # OU path remains gated by the existing stationarity/admissibility checks.
    ou = fit.get("ou_candidate") or {}
    ou_admissible = bool(ou.get("admissible")) and ou.get("phi") is not None and ou.get("theta_log") is not None
    if ou_admissible:
        phi, theta = float(ou["phi"]), float(ou["theta_log"])
        current_log = float(np.log(reference_price))
        reversion_prices = np.asarray([
            np.exp(theta + (phi ** n) * (current_log - theta))
            for n in range(1, steps + 1)
        ], dtype=float)
        scenarios.append({
            "id": "mean_reversion",
            "label": "Mean reversion",
            "status": "available",
            "assumption": "The fitted stationary OU relationship persists; included only because its admissibility gate passed.",
            "phi": phi,
            "equilibrium_price": float(np.exp(theta)),
            "path": _path(baseline_path, reversion_prices),
        })
    else:
        scenarios.append({
            "id": "mean_reversion",
            "label": "Mean reversion",
            "status": "not_admissible",
            "assumption": "No mean-reversion curve is drawn because the OU candidate did not pass its parameter admissibility gate.",
            "reason": ou.get("rejection_reason") or "OU candidate unavailable",
            "path": [],
        })

    # Volatility is a two-sided uncertainty envelope, not a directional median.
    # Use the actual simulated interval where available and widen/narrow it
    # according to recent-vs-long-run realized volatility, with strict bounds.
    vol_ratio = float(np.clip(short_sigma / sigma, 0.75, 1.75))
    lower_envelope, upper_envelope = [], []
    for row, center in zip(baseline_path, base_prices):
        low = row.get("lower_90")
        high = row.get("upper_90")
        if low is None or high is None:
            lower_envelope.append(None)
            upper_envelope.append(None)
            continue
        lower_envelope.append(float(center - (center - float(low)) * vol_ratio))
        upper_envelope.append(float(center + (float(high) - center) * vol_ratio))
    envelope_available = all(v is not None and np.isfinite(v) for v in lower_envelope + upper_envelope)
    scenarios.append({
        "id": "volatility_regime_envelope",
        "label": "Volatility regime envelope",
        "status": "available" if envelope_available else "intervals_unavailable",
        "assumption": "The simulation's 90% interval is scaled by the observed 48-bar versus 240-bar realized-volatility ratio; this changes dispersion, not directional expectation.",
        "recent_to_long_run_sigma_ratio": vol_ratio,
        "path": [
            {"timestamp": row["timestamp"], "lower_price": lo, "upper_price": hi}
            for row, lo, hi in zip(baseline_path, lower_envelope, upper_envelope)
        ] if envelope_available else [],
    })

    # Dynamic, bounded structural reliance: 25%-40%, with stronger ADX
    # increasing the weight. The technical score itself is already shrunk.
    structural_weight = float(0.25 + 0.15 * trend_strength)
    combined_prices = np.exp(base_logs + structural_weight * trend_drift * step_index)
    combined = _path(baseline_path, combined_prices)

    # Quantify disagreement among available median-path hypotheses. These
    # ranges are structural dispersion diagnostics, not prediction intervals.
    disagreement_paths=[("adaptive_baseline",base_prices)]
    for scenario in scenarios:
        scenario_path=scenario.get("path") or []
        if scenario.get("status")=="available" and len(scenario_path)==steps and all(
            isinstance(point,dict) and point.get("median_price") is not None for point in scenario_path
        ):
            disagreement_paths.append((
                str(scenario.get("id")),
                np.asarray([float(point["median_price"]) for point in scenario_path],dtype=float),
            ))
    disagreement_matrix=np.vstack([item[1] for item in disagreement_paths])
    disagreement_low=np.min(disagreement_matrix,axis=0)
    disagreement_high=np.max(disagreement_matrix,axis=0)
    disagreement_rows=[
        {
            "timestamp":baseline_path[i]["timestamp"],
            "lower_scenario_price":float(disagreement_low[i]),
            "upper_scenario_price":float(disagreement_high[i]),
            "scenario_range_pips":float((disagreement_high[i]-disagreement_low[i])*10000.0),
        }
        for i in range(steps)
    ]
    scenario_disagreement={
        "status":"available" if len(disagreement_paths)>=2 else "insufficient_scenario_paths",
        "scenario_count":len(disagreement_paths),
        "scenario_ids":[item[0] for item in disagreement_paths],
        "maximum_range_pips":float(np.max(disagreement_high-disagreement_low)*10000.0),
        "mean_range_pips":float(np.mean(disagreement_high-disagreement_low)*10000.0),
        "terminal_range_pips":float((disagreement_high[-1]-disagreement_low[-1])*10000.0),
        "path":disagreement_rows,
        "interpretation":"Range across conditional scenario medians; not a calibrated confidence interval or probability.",
    }

    factor_contributions = {
        "adaptive_baseline_weight": 1.0 - structural_weight,
        "technical_structure_weight": structural_weight,
        "technical_momentum_adjustment_weight": structural_weight,
        "mean_reversion_weight": 0.0,
        "macro_weight": 0.0,
        "macro_status": "not_incorporated_pending_point_in_time_feature_validation",
        "trend_structure": {
            "state": trend.get("state"),
            "strength": trend.get("strength"),
            "adx_14": adx,
            "plus_di_14": pdi,
            "minus_di_14": mdi,
            "directional_index_gap": di_gap,
            "ema_20": ema20,
            "ema_50": ema50,
            "ema_200": ema200,
            "ema_fast_score": ema_fast_score,
            "ema_slow_score": ema_slow_score,
            "macd_score": macd_score,
            "rsi_score": rsi_score,
            "structure_score": structure_score,
            "trend_log_adjustment_per_bar": trend_drift,
        },
        "volatility": {
            "realized_log_return_sigma_per_bar": sigma,
            "recent_48_bar_sigma_per_bar": short_sigma,
            "recent_to_long_run_sigma_ratio": vol_ratio,
            "atr_fraction": atr_fraction,
            "regime_percentile": volatility.get("atr_percentile_100"),
            "role": "sets the width of the conditional uncertainty envelope; does not create a directional bias",
        },
        "technical_inputs": {
            "ema_20": ema20,
            "ema_50": ema50,
            "ema_200": ema200,
            "macd_histogram": macd_hist,
            "rsi_14": rsi,
            "adx_14": adx,
            "plus_di_14": pdi,
            "minus_di_14": mdi,
            "momentum_score": structure_score,
            "momentum_log_adjustment_per_bar": trend_drift,
        },
        "input_integrity": {
            "missing_indicator_inputs": missing_inputs,
            "non_finite_indicator_inputs": non_finite_inputs,
            "treated_as": "missing (the existing None handling applies)",
        },
        "excluded_factors": [
            "FRED macro levels are excluded until point-in-time release availability and incremental walk-forward skill are verified.",
            "Calendar events are excluded from directional paths without confirmed actual, consensus and release timestamps.",
        ],
    }
    return {
        "status": "research_scenarios_available",
        "combined_factors_prediction": {
            "label": "Combined structural prediction",
            "method": "adaptive baseline plus dynamically weighted, volatility-scaled technical trend structure",
            "structural_weight": structural_weight,
            "calibration": "unverified_research_estimate",
            "path": combined,
        },
        "factor_scenarios": scenarios,
        "scenario_disagreement": scenario_disagreement,
        "factor_contributions": factor_contributions,
        "validation_status": "not_yet_walk_forward_validated",
        "notes": [
            "Trend continuation, trend fade and directional-pressure curves are conditional structural hypotheses, not calibrated probabilities.",
            "The volatility regime is displayed as a two-sided uncertainty envelope, not as a directional price forecast.",
            "Mean reversion is included only when the OU candidate passes admissibility checks.",
            "Macro remains excluded until point-in-time features demonstrate incremental out-of-sample value.",
        ],
    }
