"""Optional policy-rate and sovereign-yield context for the EUR/USD macro engine.

These inputs are fetched directly from FRED at runtime. They are deliberately
kept separate from the core CPI/spot dataset: a missing or stale auxiliary
series must never make the production forecast fail.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd

RATE_SERIES = {
    "fed_effective": "DFF",
    "fed_funds_monthly": "FEDFUNDS",
    "ecb_deposit": "ECBDFR",
    "us_10y": "DGS10",
    "euro_10y": "IRLTLT01EZM156N",
}


def _clean_series(value) -> pd.Series:
    series = pd.Series(value).copy().dropna()
    if series.empty:
        return series
    index = pd.to_datetime(series.index, errors="coerce", utc=True)
    valid = ~index.isna()
    series = series.loc[valid].astype(float)
    series.index = index[valid].tz_convert(None).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index()
    return series[np.isfinite(series.to_numpy(dtype=float))]


def _latest(series: pd.Series, as_of: pd.Timestamp, max_age_days: int):
    clean = _clean_series(series)
    if clean.empty:
        return None
    clean = clean[clean.index <= as_of]
    if clean.empty:
        return None
    date = pd.Timestamp(clean.index[-1])
    value = float(clean.iloc[-1])
    age = max(0, int((as_of - date).days))
    return {
        "value": value,
        "observation_date": date.strftime("%Y-%m-%d"),
        "age_days": age,
        "fresh": age <= max_age_days,
    }


def _value_at_or_before(series: pd.Series, date: pd.Timestamp):
    clean = _clean_series(series)
    clean = clean[clean.index <= date]
    return float(clean.iloc[-1]) if not clean.empty else None


def build_rate_yield_context(
    series: Mapping[str, pd.Series] | None,
    as_of_date=None,
    max_age_days: int = 45,
) -> dict:
    """Build unit-safe rate/yield diagnostics without changing the core forecast.

    DFF minus ECBDFR is the short-rate differential in percentage points.
    DGS10 minus the OECD euro-area 10-year yield is the long-yield differential.
    A stale/missing euro-area yield is reported as unavailable, never replaced
    with zero or silently compared against a stale observation.
    """
    if as_of_date is None:
        as_of = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    else:
        as_of = pd.Timestamp(as_of_date)
        if as_of.tzinfo is not None:
            as_of = as_of.tz_convert("UTC").tz_localize(None)
        as_of = as_of.normalize()

    series = series or {}

    def latest(key):
        return _latest(series.get(key, pd.Series(dtype=float)), as_of, max_age_days)

    fed = latest("fed_effective")
    ecb = latest("ecb_deposit")
    fed_monthly = _latest(
        series.get("fed_funds_monthly", pd.Series(dtype=float)), as_of, 75
    )
    us10 = latest("us_10y")
    # OECD/FRED monthly observations are stamped at the start of the
    # reference month and published later; allow the normal release lag.
    euro10 = _latest(
        series.get("euro_10y", pd.Series(dtype=float)), as_of, 75
    )

    def fresh_value(item):
        return item["value"] if item and item["fresh"] else None

    fed_value = fresh_value(fed)
    ecb_value = fresh_value(ecb)
    us10_value = fresh_value(us10)
    euro10_value = fresh_value(euro10)

    policy_spread = (
        fed_value - ecb_value
        if fed_value is not None and ecb_value is not None else None
    )
    policy_spread_3m_change = None
    if policy_spread is not None:
        three_months_ago = as_of - pd.DateOffset(months=3)
        fed_prior = _value_at_or_before(series.get("fed_effective", pd.Series(dtype=float)), three_months_ago)
        ecb_prior = _value_at_or_before(series.get("ecb_deposit", pd.Series(dtype=float)), three_months_ago)
        if fed_prior is not None and ecb_prior is not None:
            policy_spread_3m_change = float(policy_spread - (fed_prior - ecb_prior))

    yield_spread = (
        us10_value - euro10_value
        if us10_value is not None and euro10_value is not None else None
    )
    us_term_spread = (
        us10_value - fed_value
        if us10_value is not None and fed_value is not None else None
    )

    # Continuous-compounding approximation to the covered-interest-parity
    # forward premium for S quoted as USD per EUR. This is a parity reference,
    # not an expected future spot return and is not added to the forecast.
    uip_log_carry = None
    if fed_value is not None and ecb_value is not None:
        if fed_value > -100.0 and ecb_value > -100.0:
            uip_log_carry = float(
                math.log1p(fed_value / 100.0)
                - math.log1p(ecb_value / 100.0)
            )

    # Compare FEDFUNDS with the average DFF over the same calendar
    # month; do not compare a monthly average with an unrelated latest day.
    crosscheck = None
    if fed_monthly and fed_monthly["fresh"]:
        monthly_date = pd.Timestamp(fed_monthly["observation_date"])
        daily_fed = _clean_series(series.get("fed_effective", pd.Series(dtype=float)))
        same_month = daily_fed[
            daily_fed.index.to_period("M") == monthly_date.to_period("M")
        ]
        if not same_month.empty:
            crosscheck = float(fed_monthly["value"] - same_month.mean())

    return {
        "status": "available" if policy_spread is not None else "partial_or_unavailable",
        "quote_convention": "USD per EUR",
        "policy_rate_differential_us_minus_euro_pp": (
            float(policy_spread) if policy_spread is not None else None
        ),
        "policy_rate_differential_change_3m_pp": policy_spread_3m_change,
        "short_rate_parity_carry_proxy_log_annualized": uip_log_carry,
        # Backward-compatible alias retained for any early test/client builds.
        "uip_log_carry_annualized": uip_log_carry,
        "us_10y_yield_pct": us10_value,
        "euro_area_10y_yield_pct": euro10_value,
        "10y_yield_differential_us_minus_euro_pp": (
            float(yield_spread) if yield_spread is not None else None
        ),
        "us_10y_minus_effective_fed_rate_pp": (
            float(us_term_spread) if us_term_spread is not None else None
        ),
        "fedfunds_vs_dff_crosscheck_pp": crosscheck,
        "sources": {
            "DFF": fed,
            "FEDFUNDS": fed_monthly,
            "ECBDFR": ecb,
            "DGS10": us10,
            "IRLTLT01EZM156N": euro10,
        },
        "freshness_policy_days": int(max_age_days),
        "forecast_use": {
            "policy_spread": "diagnostic and parity benchmark; not blended into spot forecast until walk-forward skill is demonstrated",
            "10y_yield_spread": "context only; unavailable when either country series is stale",
            "short_rate_parity_carry_proxy": "annualized overnight-rate differential reference; not a spot-price prediction or executable forward quote",
        },
    }
