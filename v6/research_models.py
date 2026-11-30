"""Research model candidates for the EUR/USD Forecast Arena.

These models produce conditional distributions, not trading instructions.
All fits use only observations available at the forecast origin.
"""
from __future__ import annotations

from math import erf, exp, isfinite, log, pi, sqrt
import os
from typing import Any

import numpy as np
import pandas as pd
import requests


def _cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(float(z) / sqrt(2.0)))


def _distribution(mean_log: float, variance_log: float, spot: float,
                  *, status: str = "available",
                  diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
    variance_log = max(float(variance_log), 1e-14)
    sd = sqrt(variance_log)
    reference_log = log(float(spot))
    median = exp(float(mean_log))
    return {
        "status": status,
        "mean_log_price": float(mean_log),
        "variance_log_price": float(variance_log),
        "median": median,
        "interval_50": {
            "lower": exp(float(mean_log) - 0.6744897501960817 * sd),
            "upper": exp(float(mean_log) + 0.6744897501960817 * sd),
        },
        "interval_90": {
            "lower": exp(float(mean_log) - 1.6448536269514722 * sd),
            "upper": exp(float(mean_log) + 1.6448536269514722 * sd),
        },
        "probability_up": _cdf((float(mean_log) - reference_log) / sd),
        "probability_down": _cdf((reference_log - float(mean_log)) / sd),
        "reference_price": float(spot),
        "diagnostics": diagnostics or {},
    }


def _valid_log_prices(prices: Any, minimum: int = 180) -> np.ndarray:
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < minimum:
        raise ValueError(f"insufficient_history: need {minimum}, got {len(values)}")
    return np.log(values)


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(x)), x])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("regression_not_identifiable")
    residuals = y - design @ beta
    return beta, residuals


def fit_msm(prices: Any, horizon_bars: int, *, max_iter: int = 60) -> dict[str, Any]:
    """Two-state Gaussian hidden-Markov regime model fitted by Baum-Welch.

    States represent distinct return/volatility regimes. The filtered state
    probabilities are propagated through the transition matrix to form the
    multi-step predictive distribution.
    """
    x = _valid_log_prices(prices)
    returns = np.diff(x)
    returns = returns[-2500:]
    if len(returns) < 150:
        raise ValueError("msm_insufficient_returns")

    q25, q75 = np.quantile(returns, [0.25, 0.75])
    means = np.array([q25, q75], dtype=float)
    global_var = max(float(np.var(returns)), 1e-10)
    variances = np.array([global_var, global_var * 2.0], dtype=float)
    transition = np.array([[0.96, 0.04], [0.04, 0.96]], dtype=float)
    initial = np.array([0.5, 0.5], dtype=float)
    last_ll = -np.inf

    for _ in range(max_iter):
        emission = np.empty((len(returns), 2), dtype=float)
        for state in range(2):
            var = max(float(variances[state]), 1e-10)
            emission[:, state] = np.exp(
                -0.5 * (np.log(2 * pi * var) + (returns - means[state]) ** 2 / var)
            )
        emission = np.maximum(emission, 1e-300)

        alpha = np.zeros_like(emission)
        scales = np.zeros(len(returns), dtype=float)
        alpha[0] = initial * emission[0]
        scales[0] = max(alpha[0].sum(), 1e-300)
        alpha[0] /= scales[0]
        for t in range(1, len(returns)):
            alpha[t] = (alpha[t - 1] @ transition) * emission[t]
            scales[t] = max(alpha[t].sum(), 1e-300)
            alpha[t] /= scales[t]

        beta = np.ones_like(emission)
        for t in range(len(returns) - 2, -1, -1):
            beta[t] = transition @ (emission[t + 1] * beta[t + 1])
            beta[t] /= max(scales[t + 1], 1e-300)

        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        xi_sum = np.zeros((2, 2), dtype=float)
        for t in range(len(returns) - 1):
            xi = (alpha[t, :, None] * transition *
                  (emission[t + 1] * beta[t + 1])[None, :])
            total = max(float(xi.sum()), 1e-300)
            xi_sum += xi / total

        initial = np.maximum(gamma[0], 1e-8)
        initial /= initial.sum()
        transition = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), 1e-8)
        for state in range(2):
            weights = gamma[:, state]
            mass = max(float(weights.sum()), 1e-8)
            means[state] = float(np.sum(weights * returns) / mass)
            variances[state] = max(
                float(np.sum(weights * (returns - means[state]) ** 2) / mass), 1e-10
            )
        ll = float(np.log(scales).sum())
        if abs(ll - last_ll) < 1e-7:
            break
        last_ll = ll

    # Stable state labels: state 0 has lower conditional mean return.
    order = np.argsort(means)
    means = means[order]
    variances = variances[order]
    transition = transition[np.ix_(order, order)]
    filtered = alpha[-1, order]
    filtered /= filtered.sum()

    state_prob = filtered.copy()
    expected_return = 0.0
    forecast_variance = 0.0
    for _ in range(int(horizon_bars)):
        state_prob = state_prob @ transition
        step_mean = float(state_prob @ means)
        step_second = float(state_prob @ (variances + means ** 2))
        expected_return += step_mean
        forecast_variance += max(step_second - step_mean ** 2, 1e-12)

    return _distribution(
        float(x[-1] + expected_return), forecast_variance, exp(float(x[-1])),
        diagnostics={
            "states": [
                {"mean_return_log_per_bar": float(means[i]),
                 "volatility_log_per_bar": float(sqrt(variances[i])),
                 "filtered_probability": float(filtered[i])}
                for i in range(2)
            ],
            "transition_matrix": transition.tolist(),
            "log_likelihood": last_ll,
            "iterations": _ + 1,
            "interpretation": "two-state Gaussian Markov regime model",
        },
    )


def fit_tar_setar(prices: Any, horizon_bars: int) -> dict[str, Any]:
    """Two-regime SETAR on returns, with lagged return as threshold variable."""
    x = _valid_log_prices(prices)
    returns = np.diff(x)[-3000:]
    lagged, target = returns[:-1], returns[1:]
    if len(target) < 150:
        raise ValueError("tar_insufficient_returns")

    best = None
    # Search a modest set of interior thresholds; each regime must have support.
    for threshold in np.quantile(lagged, np.linspace(0.25, 0.75, 11)):
        masks = [lagged <= threshold, lagged > threshold]
        if min(int(mask.sum()) for mask in masks) < 35:
            continue
        fits = []
        total_sse = 0.0
        for mask in masks:
            beta, residuals = _ols(lagged[mask], target[mask])
            sse = float(residuals @ residuals)
            fits.append((beta, residuals, sse))
            total_sse += sse
        if best is None or total_sse < best[0]:
            best = (total_sse, float(threshold), fits)

    if best is None:
        raise ValueError("tar_no_threshold_with_sufficient_regime_samples")

    _, threshold, fits = best
    current_return = float(returns[-1])
    expected_cumulative = 0.0
    variance = 0.0
    regime_trace = []
    for _ in range(int(horizon_bars)):
        regime = 0 if current_return <= threshold else 1
        beta, residuals, _sse = fits[regime]
        next_return = float(beta[0] + beta[1] * current_return)
        regime_variance = max(float(np.var(residuals, ddof=2)), 1e-10)
        expected_cumulative += next_return
        variance += regime_variance
        regime_trace.append(regime)
        current_return = next_return

    return _distribution(
        float(x[-1] + expected_cumulative), variance, exp(float(x[-1])),
        diagnostics={
            "threshold_lagged_return": threshold,
            "regime_coefficients": [
                {"intercept": float(item[0][0]), "lag_coefficient": float(item[0][1]),
                 "residual_sigma": float(sqrt(max(np.var(item[1], ddof=2), 1e-10))),
                 "observations": int(len(item[1]))}
                for item in fits
            ],
            "forecast_regime_path": regime_trace[:24],
            "regime_path_truncated": len(regime_trace) > 24,
            "threshold_search": "minimum in-sample SSE over 11 interior empirical quantiles",
        },
    )


def fit_arima(prices: Any, horizon_bars: int) -> dict[str, Any]:
    """Select a compact ARIMA specification by AICc; score it later out of sample.

    This is a transparent within-class specification search, not a claim that
    information-criterion selection guarantees the best forecasting model.
    """
    x = _valid_log_prices(prices)
    sample = x[-1800:]
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

        candidates = []
        failures = 0
        # Small, bounded search: stationary ARMA and first-difference ARIMA
        # candidates. Keep the search deterministic and affordable per cycle.
        for d in (0, 1):
            for p in range(4):
                for q in range(4):
                    if p == 0 and d == 0 and q == 0:
                        # A constant-only log-price model is not a useful FX benchmark.
                        continue
                    trend = "c" if d == 0 else "n"
                    try:
                        fitted_candidate = ARIMA(
                            sample, order=(p, d, q), trend=trend,
                            enforce_stationarity=True, enforce_invertibility=True,
                        ).fit(method_kwargs={"maxiter": 80})
                        n = int(fitted_candidate.nobs)
                        k = int(len(fitted_candidate.params))
                        aic = float(fitted_candidate.aic)
                        if not np.isfinite(aic) or n <= k + 1:
                            failures += 1
                            continue
                        aicc = aic + (2.0 * k * (k + 1)) / (n - k - 1)
                        converged = bool(getattr(fitted_candidate, "mle_retvals", {}).get("converged", True))
                        if not converged:
                            failures += 1
                            continue
                        candidates.append((float(aicc), (p, d, q), fitted_candidate))
                    except Exception:
                        failures += 1
        if not candidates:
            raise ValueError("arima_no_converged_candidate")
        candidates.sort(key=lambda item: item[0])
        aicc, order, fitted = candidates[0]
        prediction = fitted.get_forecast(steps=int(horizon_bars))
        mean = float(np.asarray(prediction.predicted_mean)[-1])
        variances = np.asarray(prediction.var_pred_mean, dtype=float)
        variance = float(variances[-1])
        if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 1e-14:
            raise ValueError("arima_nonfinite_forecast")

        residuals = np.asarray(fitted.resid, dtype=float)
        residuals = residuals[np.isfinite(residuals)]
        diagnostic_lag = min(24, max(1, len(residuals) // 5))
        try:
            lb = acorr_ljungbox(residuals, lags=[diagnostic_lag], return_df=True)
            ljung_box_p = float(lb["lb_pvalue"].iloc[-1])
        except Exception:
            ljung_box_p = None
        try:
            arch_p = float(het_arch(residuals, nlags=min(12, max(1, len(residuals)//10)))[1])
        except Exception:
            arch_p = None

        return _distribution(
            mean, variance, exp(float(x[-1])),
            diagnostics={
                "order": list(order),
                "selection_criterion": "AICc",
                "selected_aicc": float(aicc),
                "candidate_orders_searched": 31,
                "converged_candidates": len(candidates),
                "failed_or_nonconverged_candidates": failures,
                "training_observations": int(len(sample)),
                "ljung_box_p_value": ljung_box_p,
                "arch_lm_p_value": arch_p,
                "residual_diagnostics_warning": (
                    "Low diagnostic p-values indicate remaining serial correlation or conditional heteroskedasticity; "
                    "they are warnings, not automatic proof that another model forecasts better."
                ),
                "validation_requirement": "Compare this selected specification against random walk and alternatives using identical rolling-origin forecasts.",
                "converged": True,
                "warning": "ARIMA normal intervals are conditional on the fitted model and parameters; parameter and model-selection uncertainty are not included.",
            },
        )
    except Exception as exc:
        raise ValueError(f"arima_fit_failed:{type(exc).__name__}:{str(exc)[:120]}") from exc


_FRED_CACHE: dict[str, Any] = {}


def _fred_observations(series_id: str, api_key: str) -> pd.Series:
    key = f"{series_id}:{api_key[-4:]}"
    cached = _FRED_CACHE.get(key)
    if cached is not None:
        return cached.copy()
    response = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series_id, "api_key": api_key, "file_type": "json",
            "observation_start": "1999-01-01", "sort_order": "asc",
        },
        timeout=15,
    )
    response.raise_for_status()
    rows = response.json().get("observations", [])
    values = {
        pd.Timestamp(row["date"]): float(row["value"])
        for row in rows if row.get("value") not in (None, ".", "")
    }
    series = pd.Series(values, dtype=float).sort_index()
    if series.empty:
        raise ValueError(f"fred_series_empty:{series_id}")
    _FRED_CACHE[key] = series
    return series.copy()


def fit_macro_fair_value(prices: Any, horizon_bars: int,
                         timeframe: str = "H1") -> dict[str, Any]:
    """PPP-style macro fair value with an estimated error-correction speed.

    The model uses US CPI, euro-area HICP and FRED EUR/USD history. It does
    not manufacture a fair value if the required macro series are unavailable.
    """
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if not api_key:
        raise ValueError("macro_unavailable:FRED_API_KEY_not_configured")

    try:
        us_cpi = _fred_observations("CPIAUCSL", api_key)
        eu_cpi = _fred_observations("CP0000EZ19M086NEST", api_key)
        fx = _fred_observations("DEXUSEU", api_key)
    except Exception as exc:
        raise ValueError(f"macro_data_fetch_failed:{type(exc).__name__}") from exc

    monthly = pd.concat(
        {
            "us_cpi": us_cpi.resample("MS").last(),
            "eu_cpi": eu_cpi.resample("MS").last(),
            "fx": fx.resample("MS").mean(),
        }, axis=1,
    ).dropna()
    monthly = monthly[(monthly > 0).all(axis=1)]
    if len(monthly) < 60:
        raise ValueError("macro_insufficient_overlapping_monthly_observations")

    # Relative price-level anchor: one FX observation at the first common month.
    relative_price = (
        np.log(monthly["us_cpi"] / monthly["us_cpi"].iloc[0])
        - np.log(monthly["eu_cpi"] / monthly["eu_cpi"].iloc[0])
    )
    fair_value = float(monthly["fx"].iloc[0] * np.exp(relative_price.iloc[-1]))
    gap = np.log(monthly["fx"].to_numpy()) - np.log(
        monthly["fx"].iloc[0] * np.exp(relative_price.to_numpy())
    )
    beta, residuals = _ols(gap[:-1], gap[1:])
    intercept, phi = map(float, beta)
    residual_var = max(float(np.var(residuals, ddof=2)), 1e-10)
    gap_se = sqrt(residual_var / len(residuals))
    half_life_months = log(0.5) / log(phi) if 0 < phi < 1 else None

    x = _valid_log_prices(prices)
    spot = exp(float(x[-1]))
    monthly_bars = {"M15": 2880.0, "H1": 720.0, "H4": 180.0, "D1": 30.0}.get(timeframe.upper(), 720.0)
    gap_now = log(fair_value / spot)
    correction = 0.0
    status = "candidate_only_no_stable_error_correction"
    if 0 < phi < 1:
        monthly_fraction = float(horizon_bars) / monthly_bars
        correction = (1.0 - phi ** monthly_fraction) * gap_now
        status = "available_with_estimated_error_correction"

    returns = np.diff(x)
    one_bar_var = max(float(np.var(returns[-1000:], ddof=1)), 1e-10)
    variance = one_bar_var * int(horizon_bars)
    return _distribution(
        float(x[-1] + correction), variance, spot, status="available",
        diagnostics={
            "error_correction_status": status,
            "fair_value_price": fair_value,
            "fair_value_gap_pips": float((fair_value - spot) * 10000.0),
            "us_cpi_latest": float(monthly["us_cpi"].iloc[-1]),
            "euro_area_hicp_latest": float(monthly["eu_cpi"].iloc[-1]),
            "monthly_observations": int(len(monthly)),
            "gap_ar1_phi": phi,
            "gap_ar1_intercept": intercept,
            "gap_residual_sigma": float(sqrt(residual_var)),
            "half_life_months": half_life_months,
            "error_correction_supported": bool(0 < phi < 1),
            "macro_sources": ["FRED:CPIAUCSL", "FRED:CP0000EZ19M086NEST", "FRED:DEXUSEU"],
            "assumptions": [
                "PPP-style relative price-level anchor; not a tradable target.",
                "Short-horizon correction uses an estimated monthly gap persistence.",
                "No interest-rate differential is included in this first implementation.",
            ],
        },
    )


BASE_MODEL_RUNNERS = {
    "MSM": fit_msm,
    "TAR_SETAR": fit_tar_setar,
    "ARIMA": fit_arima,
}


def run_new_models(prices: Any, horizon_bars: int,
                   timeframe: str = "H1") -> dict[str, dict[str, Any]]:
    """Run each requested candidate independently; one failure never blocks peers."""
    results: dict[str, dict[str, Any]] = {}
    for model_id, runner in BASE_MODEL_RUNNERS.items():
        try:
            results[model_id] = runner(prices, horizon_bars)
        except Exception as exc:
            results[model_id] = {
                "status": "unavailable",
                "reason": str(exc)[:240],
                "diagnostics": {},
            }
    try:
        results["MACRO_FAIR_VALUE"] = fit_macro_fair_value(
            prices, horizon_bars, timeframe=timeframe
        )
    except Exception as exc:
        results["MACRO_FAIR_VALUE"] = {
            "status": "unavailable",
            "reason": str(exc)[:240],
            "diagnostics": {},
        }
    return results
