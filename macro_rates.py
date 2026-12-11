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
    "us_cpi": "CPIAUCSL",
    "euro_cpi": "CP0000EZCCM086NEST",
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


def _vintage_cpi_yoy(vintages, idx, output_index):
    """Build CPI YoY inflation using only ALFRED releases available by each candle."""
    if not isinstance(vintages, pd.DataFrame) or vintages.empty:
        return None
    frame=vintages.copy()
    columns={str(col).strip().lower():col for col in frame.columns}
    date_col=columns.get("date") or columns.get("observation_date")
    release_col=columns.get("realtime_start") or columns.get("release_date")
    value_col=columns.get("value")
    if date_col is None or release_col is None or value_col is None:
        return None
    frame["__date"]=pd.to_datetime(frame[date_col],errors="coerce").dt.tz_localize(None).dt.normalize()
    frame["__release"]=pd.to_datetime(frame[release_col],errors="coerce").dt.tz_localize(None).dt.normalize()
    frame["__value"]=pd.to_numeric(frame[value_col],errors="coerce")
    frame=frame.dropna(subset=["__date","__release","__value"])
    frame=frame[np.isfinite(frame["__value"].to_numpy(dtype=float)) & (frame["__value"]>0)]
    if frame.empty:
        return None
    # ALFRED realtime_start is the release date; defer availability to the
    # following UTC calendar day to avoid using a release before its time of day.
    frame["__available"]=frame["__release"]+pd.Timedelta(days=1)
    frame=frame.sort_values(["__available","__date"],kind="stable")
    events=list(frame[["__available","__date","__value"]].itertuples(index=False,name=None))
    result=np.full(len(idx),np.nan,dtype=float)
    order=np.argsort(idx.asi8)
    known={}
    event_pos=0
    for output_pos in order:
        timestamp=idx[output_pos]
        while event_pos<len(events) and events[event_pos][0]<=timestamp:
            _,observation_date,value=events[event_pos]
            known[pd.Timestamp(observation_date)]=float(value)
            event_pos+=1
        if not known:
            continue
        latest_date=max(known)
        prior_date=latest_date-pd.DateOffset(months=12)
        current=known.get(latest_date)
        prior=known.get(prior_date)
        if current is not None and prior is not None and prior>0:
            result[output_pos]=(current/prior-1.0)*100.0
    return pd.Series(result,index=output_index,dtype=float)


def asof_values_from_series(series, idx, output_index, lag_days, stale_days):
    clean = _clean_series(series)
    if clean.empty:
        return pd.Series(np.nan, index=output_index, dtype=float)
    available = clean.index + pd.Timedelta(days=lag_days)
    positions = np.searchsorted(available.to_numpy(dtype="datetime64[ns]"),
                                idx.to_numpy(dtype="datetime64[ns]"), side="right") - 1
    values = np.full(len(idx), np.nan, dtype=float)
    valid = positions >= 0
    if valid.any():
        selected = positions[valid]
        ages = (idx[valid] - available.take(selected)).days
        fresh = ages <= stale_days
        values[np.flatnonzero(valid)[fresh]] = clean.to_numpy(dtype=float)[selected[fresh]]
    return pd.Series(values, index=output_index, dtype=float)


def build_rate_yield_feature_frame(
    index,
    series: Mapping[str, pd.Series] | None,
    daily_publication_lag_days: int = 1,
    monthly_publication_lag_days: int = 45,
    max_age_days: int = 45,
    daily_max_age_days: int = 10,
) -> pd.DataFrame:
    """Create point-in-time macro features for each market candle.

    Daily observations become usable one calendar day after their observation
    date; the monthly OECD euro-area yield is delayed by 45 days. Every value is
    selected strictly as-of each candle and stale values remain NaN. This is a
    conservative availability proxy, not an ALFRED vintage reconstruction.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(index, utc=True)).tz_convert(None)
    out = pd.DataFrame(index=index)
    source = series or {}

    def asof_values(key, lag_days, stale_days):
        clean = _clean_series(source.get(key, pd.Series(dtype=float)))
        if clean.empty:
            return pd.Series(np.nan, index=index, dtype=float)
        available_dates = clean.index + pd.Timedelta(days=lag_days)
        positions = np.searchsorted(
            available_dates.to_numpy(dtype="datetime64[ns]"),
            idx.to_numpy(dtype="datetime64[ns]"),
            side="right",
        ) - 1
        values = np.full(len(idx), np.nan, dtype=float)
        valid = positions >= 0
        if valid.any():
            selected = positions[valid]
            ages = (idx[valid] - available_dates.take(selected)).days
            fresh = ages <= stale_days
            target_positions = np.flatnonzero(valid)[fresh]
            values[target_positions] = clean.to_numpy(dtype=float)[selected[fresh]]
        return pd.Series(values, index=index, dtype=float)

    def asof_business_values(key, business_days, stale_days):
        clean = _clean_series(source.get(key, pd.Series(dtype=float)))
        if clean.empty:
            return pd.Series(np.nan, index=index, dtype=float)
        available_dates = clean.index + pd.offsets.BDay(business_days)
        positions = np.searchsorted(
            available_dates.to_numpy(dtype="datetime64[ns]"),
            idx.to_numpy(dtype="datetime64[ns]"), side="right"
        ) - 1
        values = np.full(len(idx), np.nan, dtype=float)
        valid = positions >= 0
        if valid.any():
            selected = positions[valid]
            ages = (idx[valid] - available_dates.take(selected)).days
            fresh = ages <= stale_days
            values[np.flatnonzero(valid)[fresh]] = clean.to_numpy(dtype=float)[selected[fresh]]
        return pd.Series(values, index=index, dtype=float)

    # DFF is published on the next business day; a two-business-day delay
    # protects date-only historical timestamps from intraday release leakage.
    fed = asof_business_values("fed_effective", 2, min(max_age_days, daily_max_age_days))
    # ECB policy-rate and US Treasury-yield observations are available after
    # their observation-day release; defer them by one business day.
    ecb = asof_business_values("ecb_deposit", 1, min(max_age_days, daily_max_age_days))
    us10 = asof_business_values("us_10y", 1, min(max_age_days, daily_max_age_days))
    # FEDFUNDS is a monthly effective-rate series. Use it only to fill gaps
    # in DFF, with a conservative monthly release delay; never replace valid DFF.
    fed_monthly_fallback = asof_values("fed_funds_monthly", 20, 45)
    fed = fed.combine_first(fed_monthly_fallback)
    euro10 = asof_values("euro_10y", monthly_publication_lag_days, 75)

    out["policy_rate_differential_us_euro_pp"] = fed - ecb
    # Compare with the latest observation at or before the calendar date
    # three months earlier. Row shifts are wrong for FX candles because weekends
    # and market closures mean 2,160 rows is not reliably 90 calendar days.
    three_month_cutoff = idx - pd.DateOffset(months=3)
    diff_values = out["policy_rate_differential_us_euro_pp"].to_numpy(dtype=float)
    diff_times = idx.to_numpy(dtype="datetime64[ns]")
    valid_diff_positions = np.flatnonzero(np.isfinite(diff_values))
    prior_values = np.full(len(idx), np.nan, dtype=float)
    if len(valid_diff_positions):
        valid_diff_times = diff_times[valid_diff_positions]
        prior_offsets = np.searchsorted(
            valid_diff_times,
            three_month_cutoff.to_numpy(dtype="datetime64[ns]"),
            side="right",
        ) - 1
        prior_valid = prior_offsets >= 0
        prior_values[prior_valid] = diff_values[
            valid_diff_positions[prior_offsets[prior_valid]]
        ]
    out["policy_rate_differential_change_3m_pp"] = (
        out["policy_rate_differential_us_euro_pp"].to_numpy(dtype=float) - prior_values
    )
    out["yield_differential_10y_us_euro_pp"] = us10 - euro10
    # CPI YoY inflation is point-in-time aligned using the same conservative
    # monthly publication delay. No output gap is invented.
    us_cpi = _clean_series(source.get("us_cpi", pd.Series(dtype=float)))
    euro_cpi = _clean_series(source.get("euro_cpi", pd.Series(dtype=float)))
    us_yoy = us_cpi.pct_change(12) * 100.0
    euro_yoy = euro_cpi.pct_change(12) * 100.0
    us_vintage_yoy = _vintage_cpi_yoy(source.get("us_cpi_vintages"), idx, index)
    euro_vintage_yoy = _vintage_cpi_yoy(source.get("euro_cpi_vintages"), idx, index)
    if us_vintage_yoy is not None:
        us_infl = us_vintage_yoy
    else:
        us_infl = asof_values_from_series(us_yoy, idx, index, 20, 45)
    if euro_vintage_yoy is not None:
        euro_infl = euro_vintage_yoy
    else:
        euro_infl = asof_values_from_series(euro_yoy, idx, index, 20, 45)
    us_rule = 2.0 + us_infl + 0.5 * (us_infl - 2.0)
    euro_rule = 2.0 + euro_infl + 0.5 * (euro_infl - 2.0)
    # Explicit inflation and ex-post real-policy-rate differentials. These are
    # point-in-time features: both policy rates and CPI vintages are selected
    # using only observations available at each candle.
    out["inflation_differential_us_euro_pp"] = us_infl - euro_infl
    out["ex_post_real_policy_rate_differential_us_euro_pp"] = (
        (fed - us_infl) - (ecb - euro_infl)
    )
    # These are long-yield-minus-policy-rate spreads, not conventional
    # 10y-minus-3m term spreads or estimated term premia. Keep names explicit.
    out["us_10y_minus_policy_rate_pp"] = us10 - fed
    out["euro_10y_minus_policy_rate_pp"] = euro10 - ecb

    # Keep the Taylor-implied rate differential distinct from the relative
    # policy-stance gap. With a common 2% neutral real rate and 2% target,
    # the inflation-only rule simplifies to 1 + 1.5 * inflation.
    out["taylor_rule_implied_rate_differential_us_euro_pp"] = us_rule - euro_rule
    out["taylor_rule_stance_gap_differential_us_euro_pp"] = (
        (fed - us_rule) - (ecb - euro_rule)
    )
    out.attrs["taylor_cpi_vintage_mode"] = "alfred" if us_vintage_yoy is not None and euro_vintage_yoy is not None else "publication_lag_proxy_latest_vintage"
    out.attrs["feature_lineage"] = {
        "policy_rate_differential_us_euro_pp": ["DFF", "ECBDFR", "FEDFUNDS_fallback"],
        "policy_rate_differential_change_3m_pp": ["DFF", "ECBDFR", "FEDFUNDS_fallback"],
        "yield_differential_10y_us_euro_pp": ["DGS10", "IRLTLT01EZM156N"],
        "inflation_differential_us_euro_pp": ["CPIAUCSL", "CP0000EZCCM086NEST"],
        "ex_post_real_policy_rate_differential_us_euro_pp": ["DFF", "ECBDFR", "CPIAUCSL", "CP0000EZCCM086NEST"],
        "us_10y_minus_policy_rate_pp": ["DGS10", "DFF"],
        "euro_10y_minus_policy_rate_pp": ["IRLTLT01EZM156N", "ECBDFR"],
        "taylor_rule_implied_rate_differential_us_euro_pp": ["CPIAUCSL", "CP0000EZCCM086NEST"],
        "taylor_rule_stance_gap_differential_us_euro_pp": ["DFF", "ECBDFR", "CPIAUCSL", "CP0000EZCCM086NEST"],
    }
    return out
