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
    assert len(calls) == report["sample_count"]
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


def test_macro_evaluator_rejects_invalid_horizons_and_training_windows():
    releases = _synthetic_releases()
    with pytest.raises(ValueError, match="min_train_months"):
        mv.evaluate_macro_forecasts(releases, min_train_months=60)
    with pytest.raises(ValueError, match="whole years"):
        mv.evaluate_macro_forecasts(releases, horizons_years=(1.5,))
