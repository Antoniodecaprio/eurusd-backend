"""Unit-safe macro identities for the EUR/USD real exchange rate.

FRED DEXUSEU is quoted as USD per EUR. Therefore the bilateral real
exchange rate is S * P_EUR / P_US, and long-run PPP implies
S = exp(q) * P_US / P_EUR.
"""
import math


def real_exchange_rate_log(usd_per_eur: float, us_cpi: float, euro_cpi: float) -> float:
    values = (usd_per_eur, us_cpi, euro_cpi)
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in values):
        raise ValueError("Spot and CPI levels must be finite and positive.")
    return math.log(float(usd_per_eur)) + math.log(float(euro_cpi)) - math.log(float(us_cpi))


def ppp_implied_usd_per_eur(real_rate_log_equilibrium: float,
                            us_cpi: float, euro_cpi: float) -> float:
    if not math.isfinite(float(real_rate_log_equilibrium)):
        raise ValueError("Equilibrium log real exchange rate must be finite.")
    if (not math.isfinite(float(us_cpi)) or not math.isfinite(float(euro_cpi))
            or float(us_cpi) <= 0 or float(euro_cpi) <= 0):
        raise ValueError("CPI levels must be finite and positive.")
    return math.exp(float(real_rate_log_equilibrium)
                    + math.log(float(us_cpi)) - math.log(float(euro_cpi)))


def inflation_differential_log_drift(us_inflation: float, euro_inflation: float,
                                     horizon_years: float) -> float:
    """Nominal USD-per-EUR drift implied by inflation under relative PPP."""
    values = (us_inflation, euro_inflation, horizon_years)
    if any(not math.isfinite(float(v)) for v in values) or float(horizon_years) < 0:
        raise ValueError("Inflation assumptions and horizon must be finite; horizon non-negative.")
    return (float(us_inflation) - float(euro_inflation)) * float(horizon_years)
