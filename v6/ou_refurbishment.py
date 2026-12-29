"""OU refurbishment diagnostics: multi-window stability and residual-risk gates.

This module is intentionally additive. It does not replace the production V6
OU fitter until walk-forward evidence demonstrates an improvement.
"""
from __future__ import annotations

from math import exp, isfinite, log, sqrt
from typing import Any, Sequence

DICKEY_FULLER_5PCT_CRITICAL = 2.86

import numpy as np


def _fit_window(log_prices: np.ndarray) -> dict[str, float]:
    previous, following = log_prices[:-1], log_prices[1:]
    design = np.column_stack((np.ones(len(previous)), previous))
    beta, _, rank, _ = np.linalg.lstsq(design, following, rcond=None)
    if rank < 2:
        raise ValueError("ou_window_not_identifiable")
    intercept, phi = map(float, beta)
    residuals = following - design @ beta
    dof = len(residuals) - 2
    if dof <= 2:
        raise ValueError("ou_window_insufficient_degrees_of_freedom")
    variance = float(np.dot(residuals, residuals) / dof)
    if not isfinite(variance) or variance <= 1e-14:
        raise ValueError("ou_window_invalid_innovation_variance")
    covariance = variance * np.linalg.pinv(design.T @ design)
    phi_se = sqrt(max(float(covariance[1, 1]), 0.0))
    theta = intercept / (1.0 - phi) if abs(1.0 - phi) > 1e-10 else float("nan")
    centred = residuals - residuals.mean()
    sigma = sqrt(float(np.mean(centred ** 2)))
    if sigma > 0:
        excess_kurtosis = float(np.mean((centred / sigma) ** 4) - 3.0)
        tail_ratio = float(np.quantile(np.abs(centred), 0.99) / sigma)
    else:
        excess_kurtosis, tail_ratio = float("nan"), float("nan")
    return {
        "phi": phi, "phi_se": phi_se, "theta_log": theta,
        "innovation_sigma": sqrt(variance),
        "half_life_bars": log(0.5) / log(phi) if 0 < phi < 1 else float("nan"),
        "excess_kurtosis": excess_kurtosis, "abs_residual_p99_sigma": tail_ratio,
    }


def diagnose_ou_stability(
    prices: Sequence[float],
    *,
    windows: tuple[int, ...] = (240, 480, 960),
    minimum_window: int = 120,
) -> dict[str, Any]:
    """Assess whether OU parameters and residual risk persist across lookbacks.

    Statuses: supported, weak, unreliable, unavailable. Thresholds are
    conservative research heuristics, not universal statistical laws.
    """
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < minimum_window:
        return {
            "status": "unavailable", "available_windows": 0,
            "reasons": ["insufficient_history_for_stability_analysis"],
            "windows": {},
        }
    logs = np.log(values)
    requested = sorted({int(w) for w in windows if int(w) >= minimum_window})
    if not requested:
        raise ValueError("at_least_one_valid_window_is_required")

    results: dict[str, dict[str, float]] = {}
    failures: list[str] = []
    for width in requested:
        if len(logs) < width:
            continue
        try:
            results[str(width)] = _fit_window(logs[-width:])
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append(f"window_{width}:{str(exc)}")

    if not results:
        return {
            "status": "unavailable", "available_windows": 0,
            "reasons": failures or ["no_requested_window_fits_available"],
            "windows": {},
        }

    fits = list(results.values())
    reasons: list[str] = []
    admissible = [
        f for f in fits
        if 0 < f["phi"] < 1 and f["phi_se"] > 0
        and (1.0 - f["phi"]) >= DICKEY_FULLER_5PCT_CRITICAL * f["phi_se"]
        and isfinite(f["theta_log"]) and abs(f["theta_log"]) < 20
    ]
    if len(admissible) != len(fits):
        reasons.append("mean_reversion_not_established_in_every_available_window")

    phi_values = np.array([f["phi"] for f in fits], dtype=float)
    theta_values = np.array([f["theta_log"] for f in fits], dtype=float)
    phi_spread = float(np.ptp(phi_values)) if len(fits) > 1 else 0.0
    theta_spread = float(np.ptp(theta_values)) if len(fits) > 1 else 0.0
    theta_spread_pct = float(abs(exp(theta_spread) - 1.0)) if theta_spread < 20 else float("inf")
    if len(fits) > 1 and phi_spread > 0.15:
        reasons.append("phi_parameter_instability_across_windows")
    if len(fits) > 1 and theta_spread > log(1.02):
        reasons.append("equilibrium_varies_by_more_than_approximately_2_percent")

    half_lives = [f["half_life_bars"] for f in fits if isfinite(f["half_life_bars"])]
    if half_lives and max(half_lives) > max(requested) * 2:
        reasons.append("estimated_half_life_exceeds_twice_longest_lookback")

    kurtoses = [f["excess_kurtosis"] for f in fits if isfinite(f["excess_kurtosis"])]
    tail_ratios = [f["abs_residual_p99_sigma"] for f in fits if isfinite(f["abs_residual_p99_sigma"])]
    heavy_tails = bool(kurtoses and max(kurtoses) > 3.0) or bool(tail_ratios and max(tail_ratios) > 3.5)
    if heavy_tails:
        reasons.append("heavy_tailed_or_extreme_innovation_residuals")

    if len(results) < min(2, len(requested)):
        status = "weak"
        reasons.append("too_few_windows_for_stability_confirmation")
    elif len(admissible) != len(fits) or phi_spread > 0.15 or theta_spread > log(1.02):
        status = "unreliable"
    elif heavy_tails or failures:
        status = "weak"
    else:
        status = "supported"

    return {
        "status": status,
        "available_windows": len(results),
        "requested_windows": requested,
        "windows": results,
        "diagnostics": {
            "phi_range": [float(phi_values.min()), float(phi_values.max())],
            "phi_spread": phi_spread,
            "equilibrium_log_spread": theta_spread,
            "equilibrium_relative_spread_approx": theta_spread_pct,
            "half_life_range_bars": (
                [float(min(half_lives)), float(max(half_lives))] if half_lives else None
            ),
            "maximum_excess_kurtosis": max(kurtoses) if kurtoses else None,
            "maximum_abs_residual_p99_sigma": max(tail_ratios) if tail_ratios else None,
        },
        "reasons": reasons + failures,
        "interpretation": (
            "Multi-window evidence supports a relatively stable OU structure; "
            "this is not proof of out-of-sample forecast skill."
            if status == "supported" else
            "OU evidence is degraded or unavailable. Retain challenger models "
            "and do not treat this diagnostic as an automatic forecast selection."
        ),
    }


def _weighted_ar1(log_prices: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted AR(1) fit used by robust and rolling-equilibrium challengers."""
    prev, nxt = log_prices[:-1], log_prices[1:]
    design = np.column_stack((np.ones(len(prev)), prev))
    root_w = np.sqrt(np.maximum(weights, 1e-8))
    beta, _, rank, _ = np.linalg.lstsq(design * root_w[:, None], nxt * root_w, rcond=None)
    if rank < 2:
        raise ValueError("challenger_ar1_not_identifiable")
    intercept, phi = map(float, beta)
    residuals = nxt - design @ beta
    variance = float(np.average(residuals ** 2, weights=weights))
    if not isfinite(variance) or variance <= 1e-14:
        raise ValueError("challenger_invalid_variance")
    theta = intercept / (1.0 - phi) if abs(1.0 - phi) > 1e-8 else float("nan")
    return {
        "intercept": intercept, "phi": phi, "theta_log": theta,
        "innovation_variance": variance,
        "last_log_price": float(log_prices[-1]),
    }


def fit_robust_ou(prices: Sequence[float], *, iterations: int = 20,
                  huber_c: float = 1.5) -> dict[str, Any]:
    """Huber-IRLS OU challenger that limits the influence of isolated shocks."""
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < 120:
        raise ValueError("robust_ou_insufficient_history")
    logs = np.log(values)
    weights = np.ones(len(logs) - 1)
    fit: dict[str, float] = {}
    for _ in range(iterations):
        fit = _weighted_ar1(logs, weights)
        residuals = np.diff(logs) - (fit["intercept"] + fit["phi"] * logs[:-1])
        scale = 1.4826 * float(np.median(np.abs(residuals - np.median(residuals))))
        if not isfinite(scale) or scale <= 1e-10:
            break
        ratio = np.abs(residuals) / (huber_c * scale)
        updated = np.ones_like(ratio)
        mask = ratio > 1.0
        updated[mask] = 1.0 / ratio[mask]
        if float(np.max(np.abs(updated - weights))) < 1e-5:
            weights = updated
            break
        weights = updated
    fit = _weighted_ar1(logs, weights)
    phi, theta = fit["phi"], fit["theta_log"]
    admissible = bool(0 < phi < 1 and isfinite(theta) and abs(theta) < 20)
    return {
        "model": "robust_huber_ou",
        **fit,
        "admissible": admissible,
        "weight_min": float(weights.min()),
        "downweighted_observation_count": int(np.sum(weights < 0.999)),
        "innovation_scale_log": float(np.sqrt(fit["innovation_variance"])),
        "selection_status": "candidate_only",
        "note": "Robustness to outliers is not evidence of superior forecast accuracy.",
    }


def fit_rolling_equilibrium_ou(
    prices: Sequence[float], *, window: int = 480,
    minimum_window: int = 120,
) -> dict[str, Any]:
    """Recent-window OU challenger for markets whose equilibrium may drift."""
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < minimum_window:
        raise ValueError("rolling_ou_insufficient_history")
    logs = np.log(values)
    width = min(int(window), len(logs))
    if width < minimum_window:
        raise ValueError("rolling_ou_window_too_short")
    fit = _weighted_ar1(logs[-width:], np.ones(width - 1))
    phi, theta = fit["phi"], fit["theta_log"]
    admissible = bool(0 < phi < 1 and isfinite(theta) and abs(theta) < 20)
    return {
        "model": "rolling_equilibrium_ou",
        **fit,
        "window_bars": width,
        "admissible": admissible,
        "selection_status": "candidate_only",
        "note": "Recent-window equilibrium may adapt faster but can become noisy; validate out of sample.",
    }


def volatility_diagnostics(prices: Sequence[float], *, span: int = 48) -> dict[str, Any]:
    """Compare recent EWMA volatility with long-run return volatility."""
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < max(120, span * 2):
        return {"status": "unavailable", "reason": "insufficient_history"}
    returns = np.diff(np.log(values))
    recent = pd_ewma_variance(returns, span)
    long_run = float(np.var(returns, ddof=1))
    ratio = recent / long_run if long_run > 0 else float("nan")
    return {
        "status": "available",
        "ewma_span_bars": span,
        "recent_ewma_sigma": sqrt(max(recent, 0.0)),
        "long_run_sigma": sqrt(max(long_run, 0.0)),
        "volatility_ratio": float(ratio),
        "volatility_expanding": bool(isfinite(ratio) and ratio > 1.5),
        "volatility_compressed": bool(isfinite(ratio) and ratio < 0.67),
        "note": "Volatility state is a diagnostic; this alone does not prove a conditional-volatility model improves forecasts.",
    }


def pd_ewma_variance(values: np.ndarray, span: int) -> float:
    """Pandas-independent EWMA variance with a stable recursive update."""
    alpha = 2.0 / (span + 1.0)
    variance = float(np.var(values[:min(span, len(values))], ddof=1))
    for value in values[min(span, len(values)):]:
        variance = (1.0 - alpha) * variance + alpha * float(value) ** 2
    return variance
