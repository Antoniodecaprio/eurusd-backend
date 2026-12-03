"""Unit-safe EUR/USD macro identities and conditional long-horizon forecasts.

FRED DEXUSEU is quoted as USD per EUR. For this quote, the real exchange
rate is S * P_EUR / P_US, and relative PPP gives S = exp(q) * P_US / P_EUR.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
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
    q_history: np.ndarray | list[float], min_observations: int = 120
) -> dict:
    """Select conservative AR(1) mean reversion or a random-walk fallback.

    AR(1) mean reversion is accepted only when ADF rejects a unit root, KPSS
    does not reject level stationarity, and the fitted AR coefficient is stable.
    Otherwise the real rate follows a random walk; estimated drift is retained
    only when its t-statistic exceeds 1.96 in absolute value.
    """
    q = np.asarray(q_history, dtype=float).reshape(-1)
    if len(q) < min_observations:
        raise ValueError(
            f"At least {min_observations} monthly real-rate observations are required."
        )
    if not np.isfinite(q).all():
        raise ValueError("Real-rate history must contain only finite values.")
    if float(np.std(q)) <= 1e-12:
        raise ValueError("Real-rate history has insufficient variation.")

    design = np.column_stack([np.ones(len(q) - 1), q[:-1]])
    intercept, phi = np.linalg.lstsq(design, q[1:], rcond=None)[0]
    residuals = q[1:] - (intercept + phi * q[:-1])
    innovation_std = float(np.std(residuals, ddof=2)) if len(residuals) > 2 else float("nan")

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="adfuller currently returns a plain tuple",
                category=FutureWarning,
            )
            try:
                adf_result = adfuller(
                    q, regression="c", autolag="AIC", result_object=False
                )
            except TypeError as exc:
                # statsmodels 0.14 does not expose result_object yet.
                if "result_object" not in str(exc):
                    raise
                adf_result = adfuller(q, regression="c", autolag="AIC")
        adf_p = float(adf_result[1])
    except (ValueError, np.linalg.LinAlgError):
        adf_p = 1.0

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_p = float(kpss(q, regression="c", nlags="auto")[1])
    except (ValueError, np.linalg.LinAlgError):
        # A failed stationarity check must not promote mean reversion.
        kpss_p = 0.0

    stable_phi = bool(np.isfinite(phi) and 0.0 < phi < 1.0)
    stationary = bool(adf_p < 0.05 and kpss_p > 0.05 and stable_phi)

    if stationary and math.isfinite(innovation_std) and innovation_std > 0:
        q_bar = float(intercept / (1.0 - phi))
        return {
            "model_type": "AR(1)_mean_reverting",
            "stationary": True,
            "intercept": float(intercept),
            "phi": float(phi),
            "q_equilibrium": q_bar,
            "innovation_std_monthly": innovation_std,
            "difference_std_monthly": float(np.std(np.diff(q), ddof=1)),
            "drift_monthly": 0.0,
            "adf_p_value": adf_p,
            "kpss_p_value": kpss_p,
            "sample_count": int(len(q)),
        }

    differences = np.diff(q)
    drift = float(np.mean(differences))
    difference_std = float(np.std(differences, ddof=1))
    # Newey-West HAC uncertainty for the mean monthly change. Macro q changes
    # can be serially correlated; an iid standard error would overstate drift
    # significance and make the random-walk fallback too trend-sensitive.
    n_diff = len(differences)
    centered = differences - drift
    max_lag = min(12, n_diff - 1)
    long_run_variance = float(np.dot(centered, centered) / n_diff)
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        autocovariance = float(np.dot(centered[lag:], centered[:-lag]) / n_diff)
        long_run_variance += 2.0 * weight * autocovariance
    standard_error = math.sqrt(max(long_run_variance, 0.0) / n_diff)
    drift_t = abs(drift / standard_error) if standard_error > 0 else 0.0
    if drift_t <= 1.96:
        drift = 0.0

    long_run_std = math.sqrt(max(long_run_variance, 0.0))
    return {
        "model_type": "random_walk_fallback",
        "stationary": False,
        "intercept": None,
        "phi": 1.0,
        "q_equilibrium": None,
        "innovation_std_monthly": float("nan"),
        "difference_std_monthly": difference_std,
        "long_run_std_monthly": long_run_std,
        "drift_monthly": drift,
        "drift_t_statistic": float(drift_t),
        "adf_p_value": adf_p,
        "kpss_p_value": kpss_p,
        "sample_count": int(len(q)),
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
        variance_q = float(
            fit.get("long_run_std_monthly", fit["difference_std_monthly"])
        ) ** 2 * months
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
