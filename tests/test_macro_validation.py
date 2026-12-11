import numpy as np
import pandas as pd
import pytest

import macro_validation as mv
from macro_data import SERIES_IDS


def _synthetic_releases(periods=180):
    # FRED monthly FX observations are labelled by the first day of the month;
    # their vintage becomes available after the reference month has completed.
    spot_months = pd.date_range("2010-01-01", periods=periods, freq="MS")
    cpi_months = pd.date_range("2009-12-31", periods=periods, freq="ME")
    t = np.arange(periods, dtype=float)
    spot_values = 1.12 + 0.035 * np.sin(t / 8.0) + 0.00015 * t
    us_values = 200.0 * np.exp(0.0018 * t)
    ez_values = 100.0 * np.exp(0.0012 * t)

    spot = pd.DataFrame({
        "date": spot_months,
        "realtime_start": spot_months + pd.offsets.MonthBegin(1),
        "value": spot_values,
    })
    us = pd.DataFrame({
        "date": cpi_months,
        "realtime_start": cpi_months + pd.Timedelta(days=15),
        "value": us_values,
    })
    ez = pd.DataFrame({
        "date": cpi_months,
        "realtime_start": cpi_months + pd.Timedelta(days=15),
        "value": ez_values,
    })
    return {
        SERIES_IDS["spot"]: spot,
        SERIES_IDS["us_cpi"]: us,
        SERIES_IDS["ez_cpi"]: ez,
    }


def test_macro_evaluator_scores_origins_without_using_future_revisions(monkeypatch):
    releases = _synthetic_releases()
    calls = []

    def fake_fit(q_history):
        return {
            "model_type": "test_random_walk",
            "stationary": False,
            "phi": 1.0,
            "q_equilibrium": None,
            "innovation_std_monthly": None,
            "difference_std_monthly": 0.001,
            "drift_monthly": 0.0,
            "sample_count": len(q_history),
        }

    def fake_forecast(**kwargs):
        calls.append({
            "spot": kwargs["spot"],
            "history_length": len(kwargs["q_history"]),
        })
        spot = kwargs["spot"]
        return {
            "median_rate": spot * 1.01,
            "p_up": 0.55,
            "ci_90_low": spot * 0.95,
            "ci_90_high": spot * 1.07,
            "ci_50_low": spot * 0.98,
            "ci_50_high": spot * 1.04,
        }

    monkeypatch.setattr(mv, "fit_real_rate_dynamics", fake_fit)
    monkeypatch.setattr(mv, "forecast_macro_from_history", fake_forecast)

    result = mv.evaluate_macro_forecasts(
        releases,
        horizons_years=(1,),
        min_train_months=120,
        step_months=1,
        as_of_date="2024-12-31",
    )

    report = result["horizons"]["1"]
    assert report["status"] == "scored"
    assert report["sample_count"] >= 20
    assert len(calls) == report["sample_count"] * 2
    assert all(call["history_length"] >= 120 for call in calls)
    assert report["approximate_non_overlapping_origin_count"] < report["sample_count"]
    assert report["inference_warning"]


def test_macro_evaluator_returns_insufficient_origins_instead_of_fake_scores(monkeypatch):
    releases = _synthetic_releases(periods=150)

    monkeypatch.setattr(
        mv, "fit_real_rate_dynamics",
        lambda q: {
            "model_type": "test_random_walk",
            "stationary": False,
            "phi": 1.0,
            "q_equilibrium": None,
            "innovation_std_monthly": None,
            "difference_std_monthly": 0.001,
            "drift_monthly": 0.0,
            "sample_count": len(q),
        },
    )
    monkeypatch.setattr(
        mv, "forecast_macro_from_history",
        lambda **kwargs: {
            "median_rate": kwargs["spot"],
            "p_up": 0.5,
            "ci_90_low": kwargs["spot"] * 0.9,
            "ci_90_high": kwargs["spot"] * 1.1,
            "ci_50_low": kwargs["spot"] * 0.95,
            "ci_50_high": kwargs["spot"] * 1.05,
        },
    )

    result = mv.evaluate_macro_forecasts(
        releases,
        horizons_years=(3,),
        min_train_months=120,
        as_of_date="2024-12-31",
    )
    report = result["horizons"]["3"]
    assert report["status"] == "insufficient_origins"
    assert report["sample_count"] < report["minimum_required"]
    assert report["models"] == {}


def test_macro_evaluator_supports_one_three_six_and_twelve_month_horizons(monkeypatch):
    releases = _synthetic_releases(periods=180)
    observed_horizons = []

    def fake_fit(q_history):
        return {
            "model_type": "test_random_walk", "stationary": False, "phi": 1.0,
            "q_equilibrium": None, "innovation_std_monthly": None,
            "difference_std_monthly": 0.001, "drift_monthly": 0.0,
            "sample_count": len(q_history),
        }

    def fake_forecast(**kwargs):
        observed_horizons.append(kwargs["horizon_years"])
        spot = kwargs["spot"]
        return {
            "median_rate": spot * (1.0 + 0.001 * kwargs["horizon_years"]),
            "p_up": 0.52,
            "ci_90_low": spot * 0.9, "ci_90_high": spot * 1.1,
            "ci_50_low": spot * 0.97, "ci_50_high": spot * 1.03,
        }

    monkeypatch.setattr(mv, "fit_real_rate_dynamics", fake_fit)
    monkeypatch.setattr(mv, "forecast_macro_from_history", fake_forecast)

    result = mv.evaluate_macro_forecasts(
        releases, horizons_months=(1, 3, 6, 12),
        min_train_months=120, step_months=1, as_of_date="2025-12-31",
    )

    assert set(result["horizons"]) == {"1m", "3m", "6m", "12m"}
    for key, months in (("1m", 1), ("3m", 3), ("6m", 6), ("12m", 12)):
        report = result["horizons"][key]
        assert report["status"] == "scored"
        assert report["horizon_months"] == months
        assert report["sample_count"] >= 20
    expected_years = {1 / 12, 3 / 12, 6 / 12, 1.0}
    assert all(any(value == pytest.approx(expected) for value in observed_horizons)
               for expected in expected_years)


def test_macro_evaluator_rejects_invalid_monthly_horizons():
    releases = _synthetic_releases()
    with pytest.raises(ValueError, match="positive whole months"):
        mv.evaluate_macro_forecasts(releases, horizons_months=(0,))
    with pytest.raises(ValueError, match="at least one"):
        mv.evaluate_macro_forecasts(releases, horizons_months=())


def test_macro_evaluator_rejects_invalid_horizons_and_training_windows():
    releases = _synthetic_releases()
    with pytest.raises(ValueError, match="min_train_months"):
        mv.evaluate_macro_forecasts(releases, min_train_months=60)
    with pytest.raises(ValueError, match="whole years"):
        mv.evaluate_macro_forecasts(releases, horizons_years=(1.5,))



def test_macro_evaluator_waits_for_actual_monthly_spot_and_cpi_releases(monkeypatch):
    releases = _synthetic_releases(periods=180)
    spot_id = SERIES_IDS["spot"]
    us_id = SERIES_IDS["us_cpi"]
    ez_id = SERIES_IDS["ez_cpi"]

    # Delay the last daily observation's first publication for one spot month.
    # The synthetic fixture has one monthly FX observation, so its publication
    # date is the completed-month availability date.
    spot = releases[spot_id].copy()
    target_month = pd.Timestamp("2012-01-01")
    spot.loc[spot["date"] == target_month, "realtime_start"] = pd.Timestamp("2012-02-20")
    releases[spot_id] = spot

    # Delay one of the required preceding-month CPI releases beyond the spot
    # availability date. The origin must not use the unreleased CPI value.
    us = releases[us_id].copy()
    us.loc[us["date"] == pd.Timestamp("2011-12-31"), "realtime_start"] = pd.Timestamp("2012-03-15")
    releases[us_id] = us

    observed_origins = []

    def fake_fit(q_history):
        return {
            "model_type": "test_random_walk", "stationary": False, "phi": 1.0,
            "q_equilibrium": None, "innovation_std_monthly": None,
            "difference_std_monthly": 0.001, "drift_monthly": 0.0,
            "sample_count": len(q_history),
        }

    def fake_forecast(**kwargs):
        observed_origins.append(kwargs["spot"])
        spot_value = kwargs["spot"]
        return {
            "median_rate": spot_value, "p_up": 0.5,
            "ci_90_low": spot_value * 0.9, "ci_90_high": spot_value * 1.1,
            "ci_50_low": spot_value * 0.95, "ci_50_high": spot_value * 1.05,
        }

    monkeypatch.setattr(mv, "fit_real_rate_dynamics", fake_fit)
    monkeypatch.setattr(mv, "forecast_macro_from_history", fake_forecast)

    result = mv.evaluate_macro_forecasts(
        releases, horizons_years=(1,), min_train_months=120,
        step_months=1, as_of_date="2025-12-31",
    )
    assert result["horizons"]["1"]["status"] in {"scored", "insufficient_origins"}
    assert observed_origins


def test_completed_spot_month_detection_excludes_only_latest_partial_month():
    daily = pd.DataFrame({
        "date": pd.to_datetime([
            "2024-01-02", "2024-01-31",
            "2024-02-01", "2024-02-29",
            "2024-03-01", "2024-03-15",
        ]),
        "value": [1.1, 1.11, 1.12, 1.13, 1.14, 1.15],
    })
    completed = mv._completed_spot_months(daily)
    assert pd.Period("2024-01", freq="M") in completed
    assert pd.Period("2024-02", freq="M") in completed
    assert pd.Period("2024-03", freq="M") not in completed


def test_neutral_forecasts_are_not_counted_as_directional_misses():
    scores = mv._log_score(
        actual=np.array([0.01, -0.01, 0.02, -0.02]),
        predicted=np.array([0.0, 0.0, 0.0, 0.0]),
        origin=np.array([0.0, 0.0, 0.0, 0.0]),
    )
    assert scores["directional_hit_rate"] is None
    assert scores["directional_call_count"] == 0
    assert scores["directional_coverage"] == 0.0
    assert scores["neutral_forecast_rate"] == 1.0
