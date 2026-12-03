import math

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

import main
from main import get_macro_context, validate_macro_spot_freshness
from macro_data import (
    EUROSTAT_RELEASE_LAG_DAYS,
    _monthly_cpi_snapshot,
    _parse_eurostat_jsonstat,
    build_macro_vintage_frame,
)
from macro_validation import evaluate_macro_forecasts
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
    periods = pd.period_range("1999-12", periods=n, freq="M")
    spot_dates = periods.to_timestamp(how="end").normalize()
    rng = np.random.default_rng(2026)
    spot_values = 1.10 * np.exp(np.cumsum(rng.normal(0.0001, 0.012, n)))
    spot = release_frame(spot_dates, spot_dates, spot_values)

    cpi_periods = pd.period_range("1995-12", periods=n + 48, freq="M")
    cpi_dates = cpi_periods.to_timestamp(how="start")
    us_values = 100.0 * np.exp(np.arange(len(cpi_dates)) * 0.0025)
    ez_values = 100.0 * np.exp(np.arange(len(cpi_dates)) * 0.0018)
    us_release_dates = cpi_dates + pd.offsets.MonthBegin(1) + pd.Timedelta(days=14)
    ez_month_ends = cpi_dates + pd.offsets.MonthEnd(0)
    ez_release_dates = ez_month_ends + pd.Timedelta(days=EUROSTAT_RELEASE_LAG_DAYS)
    us = release_frame(cpi_dates, us_release_dates, us_values)
    ez = release_frame(cpi_dates, ez_release_dates, ez_values)
    return {"spot": spot, "us_cpi": us, "ez_cpi": ez}


def test_vintage_frame_never_uses_cpi_before_release_date():
    releases = synthetic_releases(24)
    frame = build_macro_vintage_frame(releases, "2001-05-31")
    may_row = frame.loc[pd.Timestamp("2001-05-31")]
    assert may_row["us_cpi_reference_date"] == pd.Timestamp("2001-03-01")
    assert may_row["ez_cpi_reference_date"] == pd.Timestamp("2001-03-01")
    us_snapshot = _monthly_cpi_snapshot(
        releases["us_cpi"], pd.Timestamp("2001-05-31"), "us"
    )
    ez_snapshot = _monthly_cpi_snapshot(
        releases["ez_cpi"], pd.Timestamp("2001-05-31"), "ez"
    )
    us_base = us_snapshot.loc[
        us_snapshot["us_cpi_reference_date"].dt.year == 1996, "us_cpi"
    ]
    ez_base = ez_snapshot.loc[
        ez_snapshot["ez_cpi_reference_date"].dt.year == 1996, "ez_cpi"
    ]
    assert us_base.mean() == pytest.approx(100.0)
    assert ez_base.mean() == pytest.approx(100.0)


def test_vintage_frame_uses_only_revisions_published_by_origin():
    releases = synthetic_releases(24)
    us = releases["us_cpi"].copy()
    january = pd.Timestamp("2001-01-01")
    revision = pd.DataFrame(
        {"date": [january], "realtime_start": [pd.Timestamp("2001-06-15")],
         "value": [999.0]}
    )
    releases["us_cpi"] = pd.concat([us, revision], ignore_index=True)
    before = build_macro_vintage_frame(releases, "2001-05-31")
    after = build_macro_vintage_frame(releases, "2001-06-30")
    assert before.loc[pd.Timestamp("2001-01-31"), "us_cpi_raw"] != 999.0
    assert after.loc[pd.Timestamp("2001-01-31"), "us_cpi_raw"] == 999.0


def test_vintage_frame_rejects_missing_series_or_months():
    releases = synthetic_releases(24)
    with pytest.raises(ValueError, match="Missing release series"):
        build_macro_vintage_frame({"spot": releases["spot"]}, "2001-12-31")
    missing_hicp = {key: value for key, value in releases.items() if key != "ez_cpi"}
    with pytest.raises(ValueError, match="Missing release series"):
        build_macro_vintage_frame(missing_hicp, "2001-12-31")

    releases["spot"] = releases["spot"].drop(index=10)
    with pytest.raises(ValueError, match="missing calendar months"):
        build_macro_vintage_frame(releases, "2001-12-31")



def test_macro_backtest_runs_all_horizons_with_point_in_time_data():
    releases = synthetic_releases(360)
    end_date = releases["spot"]["date"].max()
    report = evaluate_macro_forecasts(
        releases,
        horizons_years=(1, 3, 5),
        min_train_months=120,
        step_months=6,
        pi_us=0.02,
        pi_ez=0.02,
        as_of_date=end_date,
    )
    assert report["status"] == "success"
    assert report["evaluation"] == "ALFRED/Eurostat first-release point-in-time expanding-origin replay"
    assert set(report["horizons"]) == {"1", "3", "5"}
    for horizon in report["horizons"].values():
        assert horizon["status"] == "scored"
        assert horizon["sample_count"] >= 20
        assert set(horizon["models"]) == {"macro_model", "random_walk", "relative_ppp"}
        assert horizon["models"]["relative_ppp"]["mae_log_bps"] != pytest.approx(
            horizon["models"]["random_walk"]["mae_log_bps"]
        )
        diagnostics = horizon["probability_diagnostics"]
        assert 0.0 <= diagnostics["brier_score"] <= 1.0
        assert diagnostics["reliability_bins"]
        intervals = horizon["interval_diagnostics"]
        assert 0.0 <= intervals["coverage_90"] <= 1.0
        assert 0.0 <= intervals["coverage_50"] <= 1.0
        assert intervals["pinball_q05_log_bps"] >= 0.0
        assert intervals["pinball_q95_log_bps"] >= 0.0



def test_short_term_macro_context_requires_confirmed_stationarity():
    rng = np.random.default_rng(17)
    stationary = np.zeros(360)
    for i in range(1, len(stationary)):
        stationary[i] = 0.91 * stationary[i - 1] + rng.normal(0.0, 0.006)
    context = get_macro_context(pd.DataFrame({"q": stationary}))
    assert context["available"] is True
    assert context["model_type"] == "AR(1)_mean_reverting"
    assert context["bias"] in {"Bullish", "Bearish", "Neutral"}

    rng = np.random.default_rng(29)
    random_walk = np.cumsum(rng.normal(0.0002, 0.006, 360))
    unavailable = get_macro_context(pd.DataFrame({"q": random_walk}))
    assert unavailable["available"] is False
    assert unavailable["bias"] == "Unavailable"



def test_macro_spot_freshness_accepts_recent_and_rejects_stale_quotes():
    assert validate_macro_spot_freshness(
        {"observation_date": "2026-12-02"},
        now_utc="2026-12-03T12:00:00Z",
        max_age_days=7,
    ) == 1
    with pytest.raises(ValueError, match="stale"):
        validate_macro_spot_freshness(
            {"observation_date": "2026-11-20"},
            now_utc="2026-12-03T12:00:00Z",
            max_age_days=7,
        )


def test_macro_forecast_endpoint_preserves_response_contract(monkeypatch):
    index = pd.date_range("2026-11-30", periods=1, freq="ME")
    frame = pd.DataFrame(
        {
            "spot": [1.15],
            "us_cpi": [100.0],
            "ez_cpi": [100.0],
            "q": [math.log(1.15)],
        },
        index=index,
    )
    frame.attrs["vintage_method"] = "ALFRED point-in-time"
    frame.attrs["cpi_common_base_year"] = 1996
    frame.attrs["cpi_base_method"] = "Common base"
    frame.attrs["cpi_reference_month"] = "2026-09"
    frame.attrs["cpi_reference_age_months"] = 2
    frame.attrs["eurostat_hicp_dataset"] = "prc_hicp_fpd"
    frame.attrs["eurostat_release_lag_days"] = 35
    monkeypatch.setattr(main, "fetch_macro_releases_cached", lambda key: {"spot": pd.DataFrame()})
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda key: frame)
    monkeypatch.setattr(
        main,
        "latest_available_spot_release",
        lambda releases, now: {
            "spot": 1.15,
            "observation_date": "2026-12-02",
            "release_date": "2026-12-02",
        },
    )
    monkeypatch.setattr(
        main,
        "forecast_macro_from_history",
        lambda **kwargs: {
            "p_up": 0.57,
            "expected_rate": 1.18,
            "median_rate": 1.17,
            "ci_90_low": 1.10,
            "ci_90_high": 1.24,
            "ci_50_low": 1.14,
            "ci_50_high": 1.20,
            "expected_change_pct": 2.6,
            "median_change_pct": 1.7,
            "ppp_equilibrium_estimate": 1.16,
            "deviation_q": 0.01,
            "half_life_years": 2.0,
            "macro_model": "AR(1)_mean_reverting",
            "macro_diagnostics": {"stationarity_confirmed": True},
        },
    )
    response = TestClient(main.app).post(
        "/forecast",
        json={"horizon_years": 3.0, "pi_us": 0.02, "pi_ez": 0.02},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert payload["data"]["current_state"]["spot_rate"] == pytest.approx(1.15)
    assert payload["data"]["current_state"]["spot_observation_age_days"] <= 7
    assert payload["data"]["current_state"]["cpi_reference_month"] == "2026-09"
    assert payload["data"]["current_state"]["cpi_reference_age_months"] == 2
    assert payload["data"]["current_state"]["forecast_inflation_assumptions"]["us_annual"] == 0.02
    assert payload["data"]["current_state"]["forecast_inflation_assumptions"]["euro_area_annual"] == 0.02
    assert payload["data"]["forecast"]["median_rate"] == pytest.approx(1.17)
    assert payload["data"]["forecast"]["ci_50_low"] == pytest.approx(1.14)
    assert payload["data"]["forecast"]["ci_90_high"] == pytest.approx(1.24)
    assert payload["data"]["macro_diagnostics"]["stationarity_confirmed"] is True


def test_macro_forecast_endpoint_fails_closed_on_stale_fred_spot(monkeypatch):
    index = pd.date_range("2026-11-30", periods=1, freq="ME")
    frame = pd.DataFrame(
        {"spot": [1.15], "us_cpi": [100.0], "ez_cpi": [100.0], "q": [math.log(1.15)]},
        index=index,
    )
    monkeypatch.setattr(main, "fetch_macro_releases_cached", lambda key: {"spot": pd.DataFrame()})
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda key: frame)
    monkeypatch.setattr(
        main,
        "latest_available_spot_release",
        lambda releases, now: {
            "spot": 1.15,
            "observation_date": "2026-11-20",
            "release_date": "2026-11-20",
        },
    )
    response = TestClient(main.app).post("/forecast", json={"horizon_years": 3.0})
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "unavailable"



def eurostat_payload(time_codes, values):
    return {
        "id": ["freq", "unit", "coicop18", "release", "geo", "time"],
        "size": [1, 1, 1, 1, 1, len(time_codes)],
        "dimension": {
            "time": {
                "category": {
                    "index": {code: i for i, code in enumerate(time_codes)}
                }
            }
        },
        "value": values,
    }


def test_eurostat_jsonstat_parser_decodes_sparse_values_and_release_proxy():
    payload = eurostat_payload(
        ["1996-01", "1996-02", "1996-03"],
        {"0": 70.97, "1": 71.29, "2": 71.54},
    )
    parsed = _parse_eurostat_jsonstat(payload, "prc_hicp_fpd")
    assert len(parsed) == 3
    assert parsed.iloc[0]["date"] == pd.Timestamp("1996-01-01")
    assert parsed.iloc[0]["value"] == pytest.approx(70.97)
    assert parsed.iloc[0]["realtime_start"] == (
        pd.Timestamp("1996-01-31") + pd.Timedelta(days=35)
    )
    assert parsed.iloc[-1]["date"] == pd.Timestamp("1996-03-01")


def test_eurostat_jsonstat_parser_rejects_internal_missing_months():
    payload = eurostat_payload(
        ["1996-01", "1996-02", "1996-03"],
        {"0": 70.97, "2": 71.54},
    )
    with pytest.raises(ValueError, match="internal monthly HICP gaps"):
        _parse_eurostat_jsonstat(payload, "prc_hicp_fpd")


def test_eurostat_jsonstat_parser_rejects_invalid_values():
    payload = eurostat_payload(["1996-01"], {"0": 0.0})
    with pytest.raises(ValueError, match="invalid HICP"):
        _parse_eurostat_jsonstat(payload, "prc_hicp_fpd")



def test_macro_frame_reports_common_cpi_reference_and_age():
    releases = synthetic_releases(24)
    frame = build_macro_vintage_frame(releases, "2001-05-31")
    assert frame.attrs["cpi_reference_month"] == "2001-03"
    assert frame.attrs["cpi_reference_age_months"] == 2


def test_macro_frame_rejects_stale_common_cpi_reference():
    releases = synthetic_releases(24)
    with pytest.raises(ValueError, match="stale or future-dated"):
        build_macro_vintage_frame(releases, "2002-06-30")
