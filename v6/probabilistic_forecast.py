"""Adaptive probabilistic EUR/USD forecast engine.

OU is used only when its conservative mean-reversion gate passes. Otherwise
use a random-walk baseline; a drift model is admitted only when its estimated
drift is statistically distinguishable from zero and directionally stable
across the two halves of the estimation sample. These are conditional models,
not guarantees or trading instructions.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import erf, exp, isfinite, log, sqrt
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .ou_refurbishment import DICKEY_FULLER_5PCT_CRITICAL, diagnose_ou_stability

MODEL = "discrete_ou_ar1"
DEFAULT_HORIZONS = {"M15": [1, 4, 16, 32, 96], "H1": [1, 4, 8, 24, 72],
                    "H4": [1, 2, 6, 12, 30], "D1": [1, 5, 10, 20, 60]}
BAR_MINUTES = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}
Z50, Z90 = 0.6744897501960817, 1.6448536269514722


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


def fit_ou_candidate(prices: Sequence[float], *, min_observations: int = 120) -> dict[str, Any]:
    """Estimate AR(1)/OU parameters and report admissibility without discarding the candidate."""
    x = _validate_prices(prices, min_observations)
    prev, nxt = x[:-1], x[1:]
    design = np.column_stack((np.ones(len(prev)), prev))
    beta, _, rank, _ = np.linalg.lstsq(design, nxt, rcond=None)
    if rank < 2:
        raise ForecastModelError("model_not_identifiable")
    intercept, phi = map(float, beta)
    residuals = nxt - design @ beta
    dof = len(residuals) - 2
    if dof <= 0:
        raise ForecastModelError("insufficient_degrees_of_freedom")
    variance = float(residuals @ residuals / dof)
    if not isfinite(variance) or variance <= 1e-14:
        raise ForecastModelError("innovation_variance_invalid")
    cov = variance * np.linalg.pinv(design.T @ design)
    phi_se = sqrt(max(float(cov[1, 1]), 0.0))
    theta = intercept / (1.0 - phi) if abs(1.0 - phi) > 1e-10 else None
    diagnostics = {
        "observations": int(len(x)), "phi": phi, "phi_standard_error": phi_se,
        "innovation_sigma_log_per_bar": sqrt(variance),
        "r_squared": float(1 - np.sum(residuals**2) /
                           max(np.sum((nxt - nxt.mean())**2), 1e-15)),
        "equilibrium_price": float(exp(theta)) if theta is not None and -20 < theta < 20 else None,
        "half_life_bars": float(log(0.5) / log(phi)) if 0 < phi < 1 else None,
    }
    reasons = []
    if not 0 < phi < 1:
        reasons.append("fitted_phi_outside_stationary_mean_reversion_range")
    if phi_se <= 0 or (1 - phi) < DICKEY_FULLER_5PCT_CRITICAL * phi_se:
        reasons.append("mean_reversion_not_established_phi_not_separated_from_one")
    if theta is None or not isfinite(theta) or abs(theta) > 20:
        reasons.append("equilibrium_estimate_unstable")
    supported = not reasons
    return {"model": MODEL, "intercept": intercept, "phi": phi, "theta_log": theta,
            "innovation_variance": variance, "last_log_price": float(x[-1]),
            "innovation_residuals": residuals.tolist(),
            "diagnostics": diagnostics, "admissible": supported,
            "rejection_reason": ";".join(reasons) if reasons else None,
            "fit_status": "supported_with_caveats" if supported else "candidate_only_not_admissible"}


def fit_ou(prices: Sequence[float], *, min_observations: int = 120) -> dict[str, Any]:
    """Return an OU fit only when conservative admissibility gates pass."""
    candidate = fit_ou_candidate(prices, min_observations=min_observations)
    if not candidate["admissible"]:
        raise ForecastModelError(candidate["rejection_reason"])
    candidate["stability_diagnostics"] = diagnose_ou_stability(prices)
    return candidate


def fit_baseline(prices: Sequence[float], *, allow_drift: bool = True) -> dict[str, Any]:
    """Fit RW baseline, admitting drift only with conservative evidence."""
    x = _validate_prices(prices)
    returns = np.diff(x)
    drift = float(np.mean(returns))
    variance = float(np.var(returns, ddof=1))
    if not isfinite(variance) or variance <= 1e-14:
        raise ForecastModelError("innovation_variance_invalid")
    half = len(returns) // 2
    first = float(np.mean(returns[:half]))
    second = float(np.mean(returns[half:]))
    se = sqrt(variance / len(returns))
    z = drift / se if se > 0 else 0.0
    # Conservative evidence gate: non-zero mean at ~95% and same direction
    # in both halves. Otherwise zero-drift random walk is the safer baseline.
    use_drift = bool(allow_drift and abs(z) >= 1.96 and first * second > 0)
    return {
        "model": "drift" if use_drift else "random_walk",
        "drift_per_bar": drift if use_drift else 0.0,
        "innovation_variance": variance,
        "innovation_residuals": (returns - (drift if use_drift else 0.0)).tolist(),
        "last_log_price": float(x[-1]),
        "diagnostics": {"observations": int(len(x)), "estimated_drift_log_per_bar": drift,
                        "drift_z_score": z, "first_half_drift": first,
                        "second_half_drift": second, "drift_admitted": use_drift},
        "fit_status": "drift_supported_with_caveats" if use_drift else "random_walk_baseline",
    }


def fit_adaptive(prices: Sequence[float]) -> dict[str, Any]:
    """Select only admissible OU; always retain an explicit OU research record."""
    try:
        candidate = fit_ou_candidate(prices)
        stability = diagnose_ou_stability(prices)
        candidate["stability_diagnostics"] = stability
        # Keep the existing selection gate unchanged until paired historical
        # evaluation validates a stricter multi-window gate.
        if candidate["admissible"]:
            candidate["selection_reason"] = (
                "OU passed the single-window admissibility gate; multi-window "
                f"stability status is {stability['status']} and is reported for monitoring."
            )
            candidate["ou_candidate"] = {**candidate, "available": True, "selected": True}
            return candidate
        candidate_record = {**candidate, "available": True, "selected": False}
        rejection_reason = candidate["rejection_reason"]
    except ForecastModelError as exc:
        rejection_reason = str(exc)
        candidate_record = {
            "model": MODEL, "available": False, "selected": False,
            "admissible": False, "fit_status": "not_estimable",
            "rejection_reason": rejection_reason, "diagnostics": None,
            "stability_diagnostics": {
                "status": "unavailable",
                "reasons": ["OU parameter fit was not estimable"],
            },
            "forecasts": [],
        }

    baseline = fit_baseline(prices)
    baseline["selection_reason"] = (
        "OU candidate was not selected (" + rejection_reason + "); selected "
        + baseline["model"] + " baseline. Drift is admitted only when its estimate "
        "is significant and directionally consistent across sample halves."
    )
    baseline["ou_rejection_reason"] = rejection_reason
    baseline["ou_candidate"] = candidate_record
    return baseline


def forecast_distribution(fit: dict[str, Any], *, timeframe: str,
                          horizons: Sequence[int] | None = None,
                          reference_price: float | None = None) -> dict[str, Any]:
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise ForecastModelError(f"unsupported_timeframe: {timeframe}")
    steps = list(horizons or DEFAULT_HORIZONS[tf])
    if not steps or any(int(h) != h or h < 1 or h > 1000 for h in steps):
        raise ForecastModelError("invalid_horizons")
    steps = sorted(set(map(int, steps)))
    model, last = fit["model"], float(fit["last_log_price"])
    reference = float(reference_price) if reference_price is not None else exp(last)
    if not isfinite(reference) or reference <= 0:
        raise ForecastModelError("invalid_reference_price")
    rows = []
    for h in steps:
        if model == MODEL:
            phi, theta = fit["phi"], fit["theta_log"]
            mean = theta + phi**h * (last - theta)
            var_h = fit["innovation_variance"] * (1 - phi**(2*h)) / (1 - phi**2)
        else:
            mean = last + float(fit["drift_per_bar"]) * h
            var_h = float(fit["innovation_variance"]) * h
        sd = sqrt(max(var_h, 0.0))
        median = exp(mean)
        rows.append({
            "horizon_bars": h, "horizon_minutes": h * BAR_MINUTES[tf],
            "median": median,
            "interval_50": {"lower": exp(mean-Z50*sd), "upper": exp(mean+Z50*sd)},
            "interval_90": {"lower": exp(mean-Z90*sd), "upper": exp(mean+Z90*sd)},
            "probability_above_reference": _normal_cdf((mean-log(reference))/sd) if sd > 0 else float(mean > log(reference)),
            "probability_below_reference": _normal_cdf((log(reference)-mean)/sd) if sd > 0 else float(mean < log(reference)),
            "reference_price": reference, "forecast_log_mean": mean, "forecast_log_sigma": sd,
        })
    fit_summary = {"observations": fit["diagnostics"]["observations"],
                   "status": fit["fit_status"], **fit["diagnostics"]}
    # Direct fit_ou callers do not pass through fit_adaptive, so preserve
    # their OU fit as the candidate record instead of dropping its diagnostics.
    ou_candidate = fit.get("ou_candidate")
    if ou_candidate is None and model == MODEL:
        ou_candidate = fit
    ou_candidate_rows = []
    if (ou_candidate and ou_candidate.get("available", True)
            and ou_candidate.get("phi") is not None
            and 0 < ou_candidate["phi"] < 1
            and ou_candidate.get("theta_log") is not None
            and isfinite(ou_candidate["theta_log"])
            and abs(ou_candidate["theta_log"]) < 20
            and isfinite(ou_candidate.get("innovation_variance", float("nan")))
            and ou_candidate["innovation_variance"] > 0):
        phi, theta = ou_candidate["phi"], ou_candidate["theta_log"]
        denominator = 1 - phi**2
        for h in steps:
            candidate_mean = theta + phi**h * (last - theta)
            candidate_var = ou_candidate["innovation_variance"] * (-np.expm1(2*h*log(phi))) / denominator
            if not isfinite(candidate_mean) or not isfinite(candidate_var) or candidate_var < 0:
                continue
            candidate_sd = sqrt(candidate_var)
            if abs(candidate_mean) + Z90*candidate_sd >= 700:
                continue
            ou_candidate_rows.append({
                "horizon_bars": h, "horizon_minutes": h * BAR_MINUTES[tf],
                "median": exp(candidate_mean),
                "interval_50": {"lower": exp(candidate_mean-Z50*candidate_sd), "upper": exp(candidate_mean+Z50*candidate_sd)},
                "interval_90": {"lower": exp(candidate_mean-Z90*candidate_sd), "upper": exp(candidate_mean+Z90*candidate_sd)},
                "forecast_log_mean": candidate_mean, "forecast_log_sigma": candidate_sd,
            })
    if model == MODEL:
        fit_summary.update({"phi": fit["phi"], "equilibrium_price": exp(fit["theta_log"]),
                            "half_life_bars": fit["diagnostics"]["half_life_bars"]})
    return {
        "symbol": "EUR/USD", "timeframe": tf, "model": model,
        "selected_model": model, "model_selection_reason": fit.get("selection_reason"),
        "ou_rejection_reason": fit.get("ou_rejection_reason"),
        "status": "forecast_available", "forecast_available": True,
        "reference_price": reference,
        "reference_basis": "latest_completed_close_unless_explicitly_supplied",
        "fit": fit_summary, "forecasts": rows,
        "ou_candidate": ({
            "model": MODEL,
            "available": ou_candidate.get("available", True),
            "selected": ou_candidate.get("selected", model == MODEL),
            "admissible": ou_candidate.get("admissible", False),
            "status": ou_candidate.get("fit_status", "not_estimable"),
            "rejection_reason": ou_candidate.get("rejection_reason"),
            "diagnostics": ou_candidate.get("diagnostics"),
            "stability_diagnostics": ou_candidate.get("stability_diagnostics", {
                "status": "not_evaluated", "reasons": ["stability diagnostic absent"]
            }),
            "forecasts": ou_candidate_rows,
            "forecast_note": (
                "Conditional OU distribution; selection still requires the admissibility gate and out-of-sample validation."
                if ou_candidate_rows else
                "OU was not estimable, or a stationary finite OU distribution could not be formed from the fitted parameters."
            )
        } if ou_candidate else {
            "model": MODEL, "available": False, "selected": False,
            "admissible": False, "status": "not_estimable",
            "rejection_reason": "OU candidate record was not produced",
            "diagnostics": None, "forecasts": [],
            "forecast_note": "No OU candidate estimate is available."
        }),
        "uncertainty_note": "Intervals are conditional on the selected constant-parameter Gaussian model; model and regime uncertainty are additional.",
        "limitations": [
            "OU candidate estimates and conditional distributions are reported when estimable even if the admissibility gate fails; candidate forecasts are not selected forecasts.",
            "Random walk is the fallback; drift requires significant and directionally stable sample evidence.",
            "Gaussian constant-parameter assumptions can fail during news shocks and structural regime changes.",
            "Research-feed candles are not executable broker prices.",
            "Probabilities are model-conditional, not empirically calibrated success rates.",
        ],
        "trading_enabled": False, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_forecast(candles: pd.DataFrame, timeframe: str, *,
                   horizons: Sequence[int] | None = None,
                   reference_price: float | None = None) -> dict[str, Any]:
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_completed_candles")
    frame = candles.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ForecastModelError("candle_index_must_be_datetime")
    frame = frame.sort_index()
    if frame.index.has_duplicates:
        raise ForecastModelError("duplicate_candle_timestamps")
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    fit = fit_adaptive(prices)
    return forecast_distribution(fit, timeframe=timeframe, horizons=horizons,
                                  reference_price=reference_price)
