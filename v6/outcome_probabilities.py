"""Model-conditional BUY/SELL/HOLD first-passage outcome probabilities.

These are forecast outcome probabilities, not trade recommendations. A BUY or
SELL outcome succeeds when its favourable price barrier is touched before its
opposing barrier within the horizon. HOLD means neither barrier is touched.
"""
from __future__ import annotations

from math import exp
from typing import Any

import numpy as np


def outcome_probabilities(
    fit: dict[str, Any],
    *,
    reference_price: float,
    horizon_bars: int,
    timeframe: str,
    target_pips: float = 10.0,
    adverse_pips: float = 10.0,
    simulations: int = 20000,
    seed: int = 1729,
    origin_price: float | None = None,
) -> dict[str, Any]:
    """Estimate first-passage probabilities using the selected Gaussian model.

    BUY/SELL barriers are measured from the forecast-origin reference price.
    HOLD is the residual event: neither barrier is reached before horizon.
    The result is conditional on the fitted Gaussian, constant-parameter OU
    model; it is not empirically calibrated until walk-forward scoring.
    """
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("reference_price must be finite and positive")
    if horizon_bars < 1 or horizon_bars > 500:
        raise ValueError("horizon_bars must be between 1 and 500")
    if not np.isfinite(target_pips) or target_pips <= 0:
        raise ValueError("target_pips must be positive")
    if not np.isfinite(adverse_pips) or adverse_pips <= 0:
        raise ValueError("adverse_pips must be positive")
    if simulations < 1000 or simulations > 100000:
        raise ValueError("simulations must be between 1000 and 100000")

    pip = 0.0001  # EUR/USD conventional pip
    origin_price = reference_price if origin_price is None else float(origin_price)
    if not np.isfinite(origin_price) or origin_price <= 0:
        raise ValueError("origin_price must be finite and positive")
    upper = origin_price + target_pips * pip
    lower = origin_price - adverse_pips * pip
    if lower <= 0:
        raise ValueError("adverse barrier is outside valid EUR/USD prices")

    model = fit.get("model", "discrete_ou_ar1")
    innovation_variance = float(fit["innovation_variance"])
    current = float(fit["last_log_price"])
    if innovation_variance <= 0:
        raise ValueError("invalid fitted innovation variance")
    if model == "discrete_ou_ar1":
        phi, theta = float(fit["phi"]), float(fit["theta_log"])
        if not 0.0 < phi < 1.0:
            raise ValueError("invalid fitted OU parameters")
    elif model in {"random_walk", "drift"}:
        drift = float(fit.get("drift_per_bar", 0.0))
    else:
        raise ValueError("unsupported forecast model")

    rng = np.random.default_rng(seed)
    state = np.full(simulations, current, dtype=float)
    active = np.ones(simulations, dtype=bool)
    buy = np.zeros(simulations, dtype=bool)
    sell = np.zeros(simulations, dtype=bool)
    # First passage is measured from the forecast origin, not the latest future step.
    sigma = float(np.sqrt(innovation_variance))

    for _ in range(horizon_bars):
        if not active.any():
            break
        count = int(active.sum())
        if model == "discrete_ou_ar1":
            state[active] = theta + phi * (state[active] - theta) + rng.normal(0.0, sigma, size=count)
        else:
            state[active] += drift + rng.normal(0.0, sigma, size=count)
        price = np.exp(state[active])
        buy_hit = price >= upper
        sell_hit = price <= lower
        active_indices = np.flatnonzero(active)
        buy[active_indices[buy_hit]] = True
        sell[active_indices[sell_hit]] = True
        active[active_indices[buy_hit | sell_hit]] = False

    p_buy = float(buy.mean())
    p_sell = float(sell.mean())
    p_hold = float(active.mean())
    # Counts partition all paths; normalize only for floating-point safety.
    total = p_buy + p_sell + p_hold
    probabilities = {
        "buy": p_buy / total,
        "sell": p_sell / total,
        "hold": p_hold / total,
    }
    return {
        "probabilities": probabilities,
        "event_definition": {
            "buy_success": "upper favourable barrier touched before lower adverse barrier within horizon",
            "sell_success": "lower favourable barrier touched before upper adverse barrier within horizon",
            "hold_success": "neither barrier touched within horizon",
            "reference_price": float(origin_price),
            "buy_target_price": float(upper),
            "sell_target_price": float(lower),
            "target_pips": float(target_pips),
            "adverse_pips": float(adverse_pips),
            "horizon_bars": int(horizon_bars),
            "timeframe": timeframe.upper(),
        },
        "model": model,
        "method": f"Monte Carlo first-passage simulation of fitted Gaussian {model} process",
        "simulations": int(simulations),
        "calibration_status": "model_conditional_not_yet_empirically_calibrated",
        "monte_carlo_sampling_error": {
            "method": "binomial_standard_error_for_each_event_probability",
            "standard_error": {name: float(np.sqrt(p * (1.0 - p) / simulations)) for name, p in probabilities.items()},
            "note": "Sampling error only; excludes parameter, model, data and regime uncertainty.",
        },
        "limitations": [
            "Barrier probabilities inherit the selected model's Gaussian and constant-parameter assumptions.",
            "Bid/ask spread, commission, slippage and broker execution are not included.",
            "HOLD means neither barrier was touched; it does not mean a trade is profitable or that no price movement occurred.",
            "Walk-forward outcome calibration is required before interpreting these as reliable success rates.",
        ],
    }
