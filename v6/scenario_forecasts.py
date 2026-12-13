"""Indicator-conditioned EUR/USD research scenarios.

These are conditional model paths, not calibrated real-world probabilities.
The selected adaptive forecast remains the anchor. Technical indicators perturb
that anchor through a conservative, volatility-scaled momentum adjustment.
A mean-reversion scenario is emitted only when the existing OU gate passes.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .technical_context import build_technical_context


def build_factor_scenarios(
    candles: pd.DataFrame,
    fit: dict[str, Any],
    baseline_path: list[dict[str, Any]],
    reference_price: float,
) -> dict[str, Any]:
    if candles is None or candles.empty or not baseline_path:
        raise ValueError("scenario_generation_requires_candles_and_baseline_path")
    technical = build_technical_context(candles)
    close = pd.to_numeric(candles["close"], errors="coerce").dropna()
    log_returns = np.diff(np.log(close.to_numpy(dtype=float)))
    if len(log_returns) < 60:
        raise ValueError("scenario_generation_requires_60_returns")

    sigma = float(np.std(log_returns[-min(240, len(log_returns)):], ddof=1))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("scenario_volatility_not_estimable")

    trend = technical["trend"]
    momentum = technical["momentum"]
    volatility = technical["volatility"]
    atr_fraction = float(volatility["atr_fraction"])
    ema20, ema50 = trend.get("ema_20"), trend.get("ema_50")
    macd_hist = momentum.get("macd_histogram")
    rsi = momentum.get("rsi_14")
    adx = trend.get("adx_14")

    # Normalize observable technical evidence by current market volatility.
    ema_component = 0.0 if ema20 is None or ema50 is None else (ema20 - ema50) / reference_price
    macd_component = 0.0 if macd_hist is None else macd_hist / reference_price
    rsi_component = 0.0 if rsi is None else (float(rsi) - 50.0) / 50.0 * atr_fraction
    raw_score = (ema_component + macd_component + rsi_component) / max(3.0 * sigma, 1e-12)
    trend_strength = float(np.clip(((float(adx) if adx is not None else 15.0) - 15.0) / 20.0, 0.0, 1.0))
    score = float(np.tanh(raw_score)) * (0.25 + 0.75 * trend_strength)
    # Hard shrinkage: indicators can move the conditional path only by a
    # fraction of one-bar innovation sigma; they cannot dominate the baseline.
    momentum_drift = float(np.clip(score * 0.20 * sigma, -0.20 * sigma, 0.20 * sigma))

    base_prices = [float(row["median_price"]) for row in baseline_path]
    base_logs = np.log(np.asarray(base_prices, dtype=float))
    steps = len(base_logs)
    momentum_prices = np.exp(base_logs + momentum_drift * np.arange(1, steps + 1))

    scenarios: list[dict[str, Any]] = [{
        "id": "momentum_continuation",
        "label": "Momentum continuation",
        "status": "available",
        "assumption": "Current EMA alignment, MACD pressure and RSI context persist; the indicator adjustment is heavily shrunk.",
        "directional_score": score,
        "per_bar_log_adjustment": momentum_drift,
        "path": [
            {"timestamp": row["timestamp"], "median_price": float(price)}
            for row, price in zip(baseline_path, momentum_prices)
        ],
    }]

    ou = fit.get("ou_candidate") or {}
    ou_admissible = bool(ou.get("admissible")) and ou.get("phi") is not None and ou.get("theta_log") is not None
    if ou_admissible:
        phi = float(ou["phi"])
        theta = float(ou["theta_log"])
        current_log = float(np.log(reference_price))
        reversion_prices = [
            float(np.exp(theta + (phi ** step) * (current_log - theta)))
            for step in range(1, steps + 1)
        ]
        scenarios.append({
            "id": "mean_reversion",
            "label": "Mean reversion",
            "status": "available",
            "assumption": "The fitted stationary OU relationship persists; included only because its admissibility gate passed.",
            "phi": phi,
            "equilibrium_price": float(np.exp(theta)),
            "path": [
                {"timestamp": row["timestamp"], "median_price": price}
                for row, price in zip(baseline_path, reversion_prices)
            ],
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

    # The combined line is deliberately anchored to the current adaptive
    # forecast. Only the conservative momentum adjustment is blended in;
    # unproven macro inputs and rejected OU candidates receive zero weight.
    blend_weight = 0.20
    combined_prices = np.exp(base_logs + blend_weight * momentum_drift * np.arange(1, steps + 1))
    combined = [
        {"timestamp": row["timestamp"], "median_price": float(price)}
        for row, price in zip(baseline_path, combined_prices)
    ]
    factor_contributions = {
        "adaptive_baseline_weight": 1.0 - blend_weight,
        "technical_momentum_adjustment_weight": blend_weight,
        "mean_reversion_weight": 0.0,
        "macro_weight": 0.0,
        "macro_status": "not_incorporated_pending_point_in_time_feature_validation",
        "volatility": {
            "realized_log_return_sigma_per_bar": sigma,
            "atr_fraction": atr_fraction,
            "regime_percentile": volatility.get("atr_percentile_100"),
            "role": "controls scenario dispersion and adjustment scale; does not independently create a directional bias",
        },
        "technical_inputs": {
            "ema_20": ema20,
            "ema_50": ema50,
            "macd_histogram": macd_hist,
            "rsi_14": rsi,
            "adx_14": adx,
            "momentum_score": score,
            "momentum_log_adjustment_per_bar": momentum_drift,
        },
        "excluded_factors": [
            "FRED macro levels are not used as directional inputs until point-in-time release availability and incremental walk-forward skill are verified.",
            "Calendar events without confirmed actual, consensus and release timestamps do not create directional paths.",
        ],
    }
    return {
        "status": "research_scenarios_available",
        "combined_factors_prediction": {
            "label": "Combined factors prediction",
            "method": "adaptive baseline plus conservative technical momentum adjustment",
            "calibration": "unverified_research_estimate",
            "path": combined,
        },
        "factor_scenarios": scenarios,
        "factor_contributions": factor_contributions,
        "validation_status": "not_yet_walk_forward_validated",
        "notes": [
            "Scenario curves are conditional possibilities, not calibrated probabilities or guaranteed outcomes.",
            "The ensemble is kept separate from factor-specific paths.",
            "The combined prediction uses no macro weight until point-in-time macro features demonstrate incremental out-of-sample value.",
        ],
    }
