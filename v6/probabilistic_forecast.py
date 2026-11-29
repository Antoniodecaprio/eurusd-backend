"""Probabilistic EUR/USD forecast engine.

Fits a discrete-time AR(1) representation of an OU process to completed
log-price observations. Mean reversion is reported only when the fitted
coefficient is statistically and numerically admissible. No trade signals.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import erf, exp, isfinite, log, sqrt
from typing import Any, Sequence

import numpy as np
import pandas as pd


MODEL = "discrete_ou_ar1"
DEFAULT_HORIZONS = {"M15": [1, 4, 16, 32, 96], "H1": [1, 4, 8, 24, 72],
                    "H4": [1, 2, 6, 12, 30], "D1": [1, 5, 10, 20, 60]}
BAR_MINUTES = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}


class ForecastModelError(ValueError):
    """Forecast cannot be estimated from the supplied observations."""


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _validate_prices(prices: Sequence[float], minimum: int = 120) -> np.ndarray:
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < minimum:
        raise ForecastModelError(f"insufficient_history: need at least {minimum} valid closes")
    if np.unique(values).size < 10:
        raise ForecastModelError("insufficient_price_variation")
    return np.log(values)


def fit_ou(prices: Sequence[float], *, min_observations: int = 120) -> dict[str, Any]:
    """OLS estimate x[t+1]=a+phi*x[t]+e[t], with conservative OU gates."""
    x = _validate_prices(prices, min_observations)
    previous, following = x[:-1], x[1:]
    design = np.column_stack((np.ones(len(previous)), previous))
    beta, _, rank, _ = np.linalg.lstsq(design, following, rcond=None)
    if rank < 2:
        raise ForecastModelError("model_not_identifiable")
    intercept, phi = float(beta[0]), float(beta[1])
    residuals = following - design @ beta
    n, k = len(residuals), 2
    dof = n - k
    if dof <= 0:
        raise ForecastModelError("insufficient_degrees_of_freedom")
    sigma2 = float(np.dot(residuals, residuals) / dof)
    if not isfinite(sigma2) or sigma2 <= 1e-14:
        raise ForecastModelError("innovation_variance_invalid")

    # Conventional OLS standard error; used as a guardrail, not a formal
    # unit-root test. The model explicitly labels this limitation.
    covariance = sigma2 * np.linalg.pinv(design.T @ design)
    phi_se = sqrt(max(float(covariance[1, 1]), 0.0))
    theta = intercept / (1.0 - phi) if abs(1.0 - phi) > 1e-10 else None
    diagnostics = {
        "observations": int(len(x)),
        "phi": phi,
        "phi_standard_error": phi_se,
        "innovation_sigma_log_per_bar": sqrt(sigma2),
        "r_squared": float(1.0 - np.sum(residuals ** 2) /
                            max(np.sum((following - following.mean()) ** 2), 1e-15)),
        "equilibrium_price": float(exp(theta)) if theta is not None and -20 < theta < 20 else None,
        "half_life_bars": float(log(0.5) / log(phi)) if 0 < phi < 1 else None,
    }
    # Reject unstable, explosive, negative, and weakly identified dynamics.
    if not 0.0 < phi < 1.0:
        raise ForecastModelError("mean_reversion_not_supported: fitted phi is outside (0,1)")
    if phi_se <= 0 or (1.0 - phi) < 1.96 * phi_se:
        raise ForecastModelError("mean_reversion_not_established: phi is not separated from one")
    if theta is None or not isfinite(theta) or abs(theta) > 20:
        raise ForecastModelError("equilibrium_estimate_unstable")

    return {
        "model": MODEL,
        "intercept": intercept,
        "phi": phi,
        "theta_log": theta,
        "innovation_variance": sigma2,
        "last_log_price": float(x[-1]),
        "diagnostics": diagnostics,
        "fit_status": "supported_with_caveats",
    }


def forecast_distribution(fit: dict[str, Any], *, timeframe: str,
                          horizons: Sequence[int] | None = None,
                          reference_price: float | None = None,
                          uncertainty_scale: float = 1.0,
                          calibration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return median and central 50/90% intervals plus event probabilities."""
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise ForecastModelError(f"unsupported_timeframe: {timeframe}")
    steps = list(horizons or DEFAULT_HORIZONS[tf])
    if not steps or any(int(h) != h or h < 1 or h > 1000 for h in steps):
        raise ForecastModelError("invalid_horizons")
    steps = sorted(set(int(h) for h in steps))
    phi, theta = fit["phi"], fit["theta_log"]
    variance = fit["innovation_variance"]
    last = fit["last_log_price"]
    equilibrium = fit["theta_log"]
    reference = float(reference_price) if reference_price is not None else exp(last)
    if not isfinite(reference) or reference <= 0:
        raise ForecastModelError("invalid_reference_price")
    ref_log = log(reference)

    rows = []
    for h in steps:
        mean = equilibrium + (phi ** h) * (last - equilibrium)
        var_h = variance * (1.0 - phi ** (2 * h)) / (1.0 - phi ** 2)
        sd = sqrt(max(var_h, 0.0)) * uncertainty_scale
        q25, q75 = 0.6744897501960817, 1.6448536269514722
        median = exp(mean)
        lower50, upper50 = exp(mean - q25 * sd), exp(mean + q25 * sd)
        lower90, upper90 = exp(mean - q75 * sd), exp(mean + q75 * sd)
        p_above = _normal_cdf((mean - ref_log) / sd) if sd > 0 else float(mean > ref_log)
        p_below = 1.0 - p_above
        rows.append({
            "horizon_bars": h,
            "horizon_minutes": h * BAR_MINUTES[tf],
            "median": median,
            "interval_50": {"lower": lower50, "upper": upper50},
            "interval_90": {"lower": lower90, "upper": upper90},
            "probability_above_reference": p_above,
            "probability_below_reference": p_below,
            "reference_price": reference,
            "forecast_log_mean": mean,
            "forecast_log_sigma": sd,
        })

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "model": MODEL,
        "status": "forecast_available",
        "reference_price": reference,
        "reference_basis": "latest_completed_close_unless_explicitly_supplied",
        "fit": {
            "phi": phi,
            "equilibrium_price": exp(equilibrium),
            "innovation_sigma_log_per_bar": sqrt(variance),
            "half_life_bars": fit["diagnostics"]["half_life_bars"],
            "observations": fit["diagnostics"]["observations"],
            "r_squared": fit["diagnostics"]["r_squared"],
            "status": fit["fit_status"],
        },
        "forecasts": rows,
        "uncertainty_note": "Intervals are conditional on a constant-parameter Gaussian AR(1)/OU approximation.",
        "limitations": [
            "OU mean reversion is a model assumption tested against fitted persistence, not a market law.",
            "OLS standard errors are guardrails, not a formal unit-root or structural-break test.",
            "Parameters can change across volatility and macroeconomic regimes.",
            "Research-feed candles are not executable broker prices.",
            "Probabilities are model-conditional and require walk-forward calibration before being treated as reliable.",
        ],
        "trading_enabled": False,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_forecast(candles: pd.DataFrame, timeframe: str, *,
                   horizons: Sequence[int] | None = None,
                   reference_price: float | None = None,
                   selected_model: str | None = None,
                   uncertainty_scale: float = 1.0,
                   calibration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a distribution from a chronologically ordered completed-close series."""
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_completed_candles")
    frame = candles.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ForecastModelError("candle_index_must_be_datetime")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ForecastModelError("duplicate_candle_timestamps")
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    if selected_model in (None, "ou"):
        fit = fit_ou(prices)
    else:
        returns = np.diff(np.log(prices))
        drift = float(np.mean(returns)) if selected_model == "drift" else 0.0
        variance = float(np.var(returns - drift, ddof=1))
        if selected_model not in {"random_walk", "drift"} or not isfinite(variance) or variance <= 1e-14:
            raise ForecastModelError("selected_model_not_supported")
        fit = {"model": selected_model, "drift_per_bar": drift,
               "innovation_variance": variance, "last_log_price": float(np.log(prices[-1])),
               "diagnostics": {"observations": int(len(prices)), "estimated_drift_log_per_bar": drift},
               "fit_status": "walk_forward_selected", "selection_reason": "Selected by walk-forward evidence."}
    return forecast_distribution(fit, timeframe=timeframe, horizons=horizons,
                                  reference_price=reference_price,
                                  uncertainty_scale=uncertainty_scale, calibration=calibration)
