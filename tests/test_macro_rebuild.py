import math

import numpy as np
import pandas as pd
import pytest

from macro_data import build_macro_vintage_frame
from macro_math import (
    fit_real_rate_dynamics,
    forecast_macro_from_history,
    inflation_differential_log_drift,
    ppp_implied_usd_per_eur,
    real_exchange_rate_log,
)


def test_real_exchange_rate_uses_usd_per_eur_quote_convention():
    q = real_exchange_rate_log(1.20, 120.0, 100.0)
    assert q == pytest.approx(math.log(1.20) + math.log(100.0) - math.log(120.0))


def test_ppp_anchor_reconstructs_spot():
    spot = 1.20
    q = real_exchange_rate_log(spot, 120.0, 100.0)
    assert ppp_implied_usd_per_eur(q, 120.0, 100.0) == pytest.approx(spot)


def test_relative_ppp_drift_has_correct_direction_and_compounding():
    drift = inflation_differential_log_drift(0.03, 0.02, 1.0)
    assert drift > 0
    assert drift == pytest.approx(math.log1p(0.03) - math.log1p(0.02))
    assert math.exp(drift) > 1.0


@pytest.mark.parametrize(
    "args",
    [
        (0.0, 100.0, 100.0),
        (1.1, -1.0, 100.0),
        (float("nan"), 100.0, 100.0),
    ],
)
def test_real_rate_rejects_invalid_levels(args):
    with pytest.raises(ValueError):
        real_exchange_rate_log(*args)


def test_ppp_anchor_rejects_invalid_cpi():
    with pytest.raises(ValueError):
        ppp_implied_usd_per_eur(0.0, 100.0, 0.0)


def test_inflation_drift_rejects_invalid_assumptions():
    with pytest.raises(ValueError):
        inflation_differential_log_drift(-1.0, 0.02, 1.0)
    with pytest.raises(ValueError):
        inflation_differential_log_drift(0.02, 0.02, -1.0)


def test_stationary_synthetic_real_rate_is_recognized_as_mean_reverting():
    rng = np.random.default_rng(17)
    q = np.zeros(360)
    for i in range(1, len(q)):
        q[i] = 0.91 * q[i - 1] + rng.normal(0.0, 0.006)
    fit = fit_real_rate_dynamics(q)
    assert fit["model_type"] == "AR(1)_mean_reverting"
    assert fit["stationary"] is True
    assert 0.0 < fit["phi"] < 1.0


def test_random_walk_synthetic_real_rate_falls_back_conservatively():
    rng = np.random.default_rng(29)
    q = np.cumsum(rng.normal(0.0002, 0.006, 360))
    fit = fit_real_rate_dynamics(q)
    assert fit["model_type"] == "random_walk_fallback"
    assert fit["stationary"] is False


def test_forecast_intervals_are_ordered_and_probability_is_bounded():
    rng = np.random.default_rng(7)
    q = np.zeros(360)
    for i in range(1, len(q)):
        q[i] = 0.92 * q[i - 1] + rng.normal(0.0, 0.005)
    us = 120.0 * np.exp(np.arange(360) * 0.0025)
    ez = 100.0 * np.exp(np.arange(360) * 0.0018)
    spot = math.exp(q[-1] + math.log(us[-1]) - math.log(ez[-1]))
    result = forecast_macro_from_history(
        spot=spot,
        us_cpi=float(us[-1]),
        euro_cpi=float(ez[-1]),
        q_history=q,
        horizon_years=3.0,
        pi_us=0.02,
        pi_euro=0.02,
    )
    assert result["ci_90_low"] <= result["ci_50_low"] <= result["median_rate"]
    assert result["median_rate"] <= result["ci_50_high"] <= result["ci_90_high"]
    assert 0.0 <= result["p_up"] <= 1.0


def release_frame(dates, release_dates, values):
    return pd.DataFrame(
        {"date": pd.to_datetime(dates),
         "realtime_start": pd.to_datetime(release_dates),
         "value": values}
    )


def synthetic_releases(n=180):
    periods = pd.period_range("2000-01", periods=n, freq="M")
    spot_dates = periods.to_timestamp(how="end").normalize()
    spot_values = 1.10 + np.arange(n) * 0.0001
    spot = release_frame(spot_dates, spot_dates, spot_values)

    cpi_dates = periods.to_timestamp(how="start")
    us_values = 100.0 * np.exp(np.arange(n) * 0.0025)
    ez_values = 100.0 * np.exp(np.arange(n) * 0.0018)
    cpi_release_dates = (cpi_dates + pd.offsets.MonthBegin(1) + pd.Timedelta(days=14))
    us = release_frame(cpi_dates, cpi_release_dates, us_values)
    ez = release_frame(cpi_dates, cpi_release_dates, ez_values)
    return {"spot": spot, "us_cpi": us, "ez_cpi": ez}


def test_vintage_frame_never_uses_cpi_before_release_date():
    releases = synthetic_releases(24)
    frame = build_macro_vintage_frame(releases, "2000-05-31")
    may_row = frame.loc[pd.Timestamp("2000-05-31")]
    assert may_row["us_cpi_reference_date"] == pd.Timestamp("2000-04-01")


def test_vintage_frame_uses_only_revisions_published_by_origin():
    releases = synthetic_releases(24)
    us = releases["us_cpi"].copy()
    january = pd.Timestamp("2000-01-01")
    revision = pd.DataFrame(
        {"date": [january], "realtime_start": [pd.Timestamp("2000-06-15")],
         "value": [999.0]}
    )
    releases["us_cpi"] = pd.concat([us, revision], ignore_index=True)
    before = build_macro_vintage_frame(releases, "2000-05-31")
    after = build_macro_vintage_frame(releases, "2000-06-30")
    assert before.loc[pd.Timestamp("2000-05-31"), "us_cpi"] != 999.0
    assert after.loc[pd.Timestamp("2000-06-30"), "us_cpi"] == 999.0


def test_vintage_frame_rejects_missing_series_or_months():
    releases = synthetic_releases(24)
    with pytest.raises(ValueError, match="Missing release series"):
        build_macro_vintage_frame({"spot": releases["spot"]}, "2001-12-31")

    releases["spot"] = releases["spot"].drop(index=10)
    with pytest.raises(ValueError, match="missing calendar months"):
        build_macro_vintage_frame(releases, "2001-12-31")
