"""Unit-safe EUR/USD macro identities and conditional long-horizon forecasts.

FRED DEXUSEU is quoted as USD per EUR. For this quote, the real exchange
rate is S * P_EUR / P_US, and relative PPP gives S = exp(q) * P_US / P_EUR.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.stattools import adfuller, kpss


def _finite_number(value: float, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def real_exchange_rate_log(
    usd_per_eur: float, us_cpi: float, euro_cpi: float
) -> float:
    """Return log(S * P_EUR / P_US) for USD-per-EUR EUR/USD."""
    spot = _finite_number(usd_per_eur, "Spot")
    us = _finite_number(us_cpi, "US CPI")
    euro = _finite_number(euro_cpi, "Euro-area CPI")
    if spot <= 0 or us <= 0 or euro <= 0:
        raise ValueError("Spot and CPI levels must be positive.")
    return math.log(spot) + math.log(euro) - math.log(us)


def ppp_implied_usd_per_eur(
    real_rate_log_equilibrium: float, us_cpi: float, euro_cpi: float
) -> float:
    """Convert an equilibrium log real rate into a USD-per-EUR PPP level."""
    q_bar = _finite_number(real_rate_log_equilibrium, "Equilibrium real rate")
    us = _finite_number(us_cpi, "US CPI")
    euro = _finite_number(euro_cpi, "Euro-area CPI")
    if us <= 0 or euro <= 0:
        raise ValueError("CPI levels must be positive.")
    return math.exp(q_bar + math.log(us) - math.log(euro))


def inflation_differential_log_drift(
    us_inflation: float, euro_inflation: float, horizon_years: float
) -> float:
    """Relative-PPP log drift for USD per EUR over the requested horizon.

    Inflation inputs are annual rates expressed as decimals, not percentages.
    Compounding is respected through log(1 + inflation).
    """
    pi_us = _finite_number(us_inflation, "US inflation")
    pi_euro = _finite_number(euro_inflation, "Euro-area inflation")
    years = _finite_number(horizon_years, "Forecast horizon")
    if pi_us <= -1.0 or pi_euro <= -1.0:
        raise ValueError("Inflation assumptions must be greater than -100%.")
    if years < 0:
        raise ValueError("Forecast horizon must be non-negative.")
    return (math.log1p(pi_us) - math.log1p(pi_euro)) * years


def fit_real_rate_dynamics(
    q_history: np.ndarray | list[float],
    min_observations: int = 120,
    observation_dates=None,
) -> dict:
    """Fit real-rate dynamics using only transitions between adjacent months.

    Missing calendar months remain missing: they are not interpolated and a
    multi-month jump is never treated as a one-month return. Stationarity tests
    use the longest contiguous run; if it is too short, the conservative
    random-walk fallback is selected.
    """
    q = np.asarray(q_history, dtype=float).reshape(-1)
    if len(q) < min_observations:
        raise ValueError(f"At least {min_observations} valid monthly real-rate observations are required.")
    if not np.isfinite(q).all():
        raise ValueError("Real-rate history must contain only finite values.")
    if float(np.std(q)) <= 1e-12:
        raise ValueError("Real-rate history has insufficient variation.")

    if observation_dates is None:
        dates = None
        adjacent = np.ones(max(len(q) - 1, 0), dtype=bool)
    else:
        dates = pd.to_datetime(observation_dates)
        if len(dates) != len(q):
            raise ValueError("observation_dates must have the same length as q_history.")
        periods = dates.to_period("M")
        adjacent = np.asarray([(periods[i] - periods[i - 1]).n == 1 for i in range(1, len(periods))], dtype=bool)

    left = q[:-1][adjacent]
    right = q[1:][adjacent]
    if len(left) < 2:
        raise ValueError("Insufficient adjacent monthly observations to estimate real-rate dynamics.")
    design = np.column_stack([np.ones(len(left)), left])
    intercept, phi = np.linalg.lstsq(design, right, rcond=None)[0]
    residuals = right - (intercept + phi * left)
    innovation_std = float(np.std(residuals, ddof=2)) if len(residuals) > 2 else float("nan")

    # Find the longest uninterrupted run for unit-root/stationarity tests.
    if dates is None:
        stationarity_sample = q
    else:
        breaks = np.flatnonzero(~adjacent) + 1
        runs = np.split(q, breaks)
        stationarity_sample = max(runs, key=len)
    enough_contiguous = len(stationarity_sample) >= min_observations
    try:
        adf_p = float(adfuller(stationarity_sample, regression="c", autolag="AIC")[1]) if enough_contiguous else 1.0
    except (ValueError, np.linalg.LinAlgError):
        adf_p = 1.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_p = float(kpss(stationarity_sample, regression="c", nlags="auto")[1]) if enough_contiguous else 0.0
    except (ValueError, np.linalg.LinAlgError):
        kpss_p = 0.0

    stable_phi = bool(np.isfinite(phi) and 0.0 < phi < 1.0)
    stationary = bool(enough_contiguous and adf_p < 0.05 and kpss_p > 0.05 and stable_phi)
    difference_values = right - left
    difference_std = float(np.std(difference_values, ddof=1)) if len(difference_values) > 1 else 0.0
    if stationary and math.isfinite(innovation_std) and innovation_std > 0:
        q_bar = float(intercept / (1.0 - phi))
        return {
            "model_type": "AR(1)_mean_reverting", "stationary": True,
            "intercept": float(intercept), "phi": float(phi), "q_equilibrium": q_bar,
            "innovation_std_monthly": innovation_std, "difference_std_monthly": difference_std,
            "drift_monthly": 0.0, "adf_p_value": adf_p, "kpss_p_value": kpss_p,
            "sample_count": int(len(q)), "adjacent_transition_count": int(len(left)),
            "stationarity_sample_count": int(len(stationarity_sample)),
        }

    drift = float(np.mean(difference_values))
    standard_error = difference_std / math.sqrt(len(difference_values)) if difference_std > 0 else 0.0
    drift_t = abs(drift / standard_error) if standard_error > 0 else 0.0
    if drift_t <= 1.96:
        drift = 0.0
    return {
        "model_type": "random_walk_fallback", "stationary": False,
        "intercept": None, "phi": 1.0, "q_equilibrium": None,
        "innovation_std_monthly": float("nan"), "difference_std_monthly": difference_std,
        "drift_monthly": drift, "drift_t_statistic": float(drift_t),
        "adf_p_value": adf_p, "kpss_p_value": kpss_p,
        "sample_count": int(len(q)), "adjacent_transition_count": int(len(left)),
        "stationarity_sample_count": int(len(stationarity_sample)),
    }



def forecast_macro_from_history(
    *,
    spot: float,
    us_cpi: float,
    euro_cpi: float,
    q_history: np.ndarray | list[float],
    horizon_years: float,
    pi_us: float = 0.02,
    pi_euro: float = 0.02,
    fitted_dynamics: dict | None = None,
) -> dict:
    """Produce a conditional lognormal macro forecast and explicit diagnostics."""
    spot_value = _finite_number(spot, "Spot")
    us_value = _finite_number(us_cpi, "US CPI")
    euro_value = _finite_number(euro_cpi, "Euro-area CPI")
    years = _finite_number(horizon_years, "Forecast horizon")
    if spot_value <= 0 or us_value <= 0 or euro_value <= 0 or years <= 0:
        raise ValueError("Spot, CPI levels and forecast horizon must be positive.")

    current_q = real_exchange_rate_log(spot_value, us_value, euro_value)
    fit = fitted_dynamics if fitted_dynamics is not None else fit_real_rate_dynamics(q_history)
    months = years * 12.0

    if fit["stationary"]:
        phi = float(fit["phi"])
        q_bar = float(fit["q_equilibrium"])
        q_hat = q_bar + (phi ** months) * (current_q - q_bar)
        monthly_variance = float(fit["innovation_std_monthly"]) ** 2
        variance_q = monthly_variance * (1.0 - phi ** (2.0 * months)) / (1.0 - phi ** 2)
        half_life_years = math.log(0.5) / math.log(phi) / 12.0
        ppp_anchor = ppp_implied_usd_per_eur(q_bar, us_value, euro_value)
    else:
        q_hat = current_q + float(fit["drift_monthly"]) * months
        variance_q = float(fit["difference_std_monthly"]) ** 2 * months
        half_life_years = None
        ppp_anchor = None

    inflation_drift = inflation_differential_log_drift(pi_us, pi_euro, years)
    mean_log_change = (q_hat - current_q) + inflation_drift
    variance = max(float(variance_q), 0.0)
    std = math.sqrt(variance)
    log_spot = math.log(spot_value)

    if std > 1e-12:
        probability_up = float(norm.cdf(mean_log_change / std))
    elif mean_log_change > 0:
        probability_up = 1.0
    elif mean_log_change < 0:
        probability_up = 0.0
    else:
        probability_up = 0.5

    z90 = 1.6448536269514722
    z50 = 0.6744897501960817
    median_rate = math.exp(log_spot + mean_log_change)
    expected_rate = math.exp(log_spot + mean_log_change + 0.5 * variance)

    return {
        "current_q": current_q,
        "q_forecast": float(q_hat),
        "mean_log_change": float(mean_log_change),
        "variance_log_change": variance,
        "std_log_change": std,
        "p_up": probability_up,
        "median_rate": float(median_rate),
        "expected_rate": float(expected_rate),
        "ci_90_low": float(math.exp(log_spot + mean_log_change - z90 * std)),
        "ci_90_high": float(math.exp(log_spot + mean_log_change + z90 * std)),
        "ci_50_low": float(math.exp(log_spot + mean_log_change - z50 * std)),
        "ci_50_high": float(math.exp(log_spot + mean_log_change + z50 * std)),
        "ppp_equilibrium_estimate": ppp_anchor,
        "deviation_q": (
            float(current_q - fit["q_equilibrium"])
            if fit["stationary"] else 0.0
        ),
        "half_life_years": half_life_years,
        "macro_model": fit["model_type"],
        "macro_diagnostics": {
            "adf_p_value": float(fit["adf_p_value"]),
            "kpss_p_value": float(fit["kpss_p_value"]),
            "phi_monthly": float(fit["phi"]),
            "q_observations": int(fit["sample_count"]),
            "stationarity_confirmed": bool(fit["stationary"]),
            "estimated_q_drift_monthly": float(fit["drift_monthly"]),
            "inflation_differential_log_drift": float(inflation_drift),
            "interval_scope": (
                "Conditional q-process uncertainty only; excludes parameter, "
                "future-inflation and structural-break uncertainty."
            ),
        },
    }
