import numpy as np
import pandas as pd

from distribution_forecast import (
    QUANTILES,
    assess_distribution_quality,
    evaluate_quantiles,
    fit_predict_quantiles,
    probability_up_from_quantiles,
)


def test_quantile_forecast_handles_partial_missing_features_and_is_ordered():
    rng = np.random.default_rng(42)
    n = 260
    x = rng.normal(size=n)
    z = rng.normal(size=n)
    returns = 0.00015 * x + 0.00025 * z + rng.standard_t(5, size=n) * 0.0008
    frame = pd.DataFrame({
        "x": x,
        "z": z,
        "optional_macro": rng.normal(size=n),
        "target_log_return": returns,
    })
    frame.loc[::4, "optional_macro"] = np.nan
    test = pd.DataFrame({
        "x": [0.3, -0.2],
        "z": [0.1, 0.4],
        "optional_macro": [np.nan, 0.2],
    })

    result = fit_predict_quantiles(frame, ["x", "z", "optional_macro"], test)
    matrix = np.column_stack([result["quantiles"][str(q)] for q in QUANTILES])

    assert matrix.shape == (2, 5)
    assert np.isfinite(matrix).all()
    assert np.all(np.diff(matrix, axis=1) >= 0)
    assert result["training_samples"] == n


def test_quantile_evaluation_compares_against_fold_specific_training_baseline():
    actual = np.array([-0.002, -0.001, 0.0002, 0.001, 0.003])
    forecasts = {
        str(q): np.full(len(actual), value)
        for q, value in zip(QUANTILES, [-0.003, -0.001, 0.0, 0.001, 0.002])
    }
    baseline = {
        str(q): np.full(len(actual), value)
        for q, value in zip(QUANTILES, [-0.004, -0.002, 0.0001, 0.002, 0.004])
    }

    result = evaluate_quantiles(actual, forecasts, baseline)

    assert result["status"] == "evaluated"
    assert result["sample_count"] == len(actual)
    assert len(result["quantile_scores"]) == 5
    assert 0.0 <= result["central_90_interval_coverage"] <= 1.0
    assert result["central_90_interval_mean_width"] >= 0.0
    assert np.isfinite(result["mean_pinball_loss"])


def test_distribution_quality_refuses_underperforming_undercovered_nominal_fan():
    result = assess_distribution_quality({
        "status": "evaluated",
        "sample_count": 1957,
        "mean_pinball_skill_score": -0.10,
        "central_90_interval_coverage": 0.62,
    })
    assert result["status"] == "not_validated"
    assert "quantile_model_does_not_beat_training_quantile_baseline" in result["issues"]
    assert "nominal_90_interval_undercoverage" in result["issues"]


def test_distribution_quality_requires_positive_skill_and_near_nominal_coverage():
    result = assess_distribution_quality({
        "status": "evaluated",
        "sample_count": 300,
        "mean_pinball_skill_score": 0.04,
        "central_90_interval_coverage": 0.89,
    })
    assert result["status"] == "candidate"
    assert result["issues"] == []


def test_distribution_quality_marks_small_sample_unvalidated():
    result = assess_distribution_quality({
        "status": "evaluated",
        "sample_count": 30,
        "mean_pinball_skill_score": 0.10,
        "central_90_interval_coverage": 0.90,
    })
    assert result["status"] == "not_validated"
    assert "insufficient_matured_oos_sample" in result["issues"]


def test_quantile_implied_probability_interpolates_zero_crossing():
    result = probability_up_from_quantiles({
        "0.05": -0.02, "0.25": -0.01, "0.5": 0.01,
        "0.75": 0.02, "0.95": 0.03,
    })
    assert result["status"] == "interpolated"
    assert result["probability_up"] == 0.625
    assert result["lower_bound"] is None
    assert result["upper_bound"] is None


def test_quantile_implied_probability_reports_tail_bounds_not_false_point_estimates():
    all_positive = probability_up_from_quantiles({
        "0.05": 0.001, "0.25": 0.002, "0.5": 0.003,
        "0.75": 0.004, "0.95": 0.005,
    })
    all_negative = probability_up_from_quantiles({
        "0.05": -0.005, "0.25": -0.004, "0.5": -0.003,
        "0.75": -0.002, "0.95": -0.001,
    })
    assert all_positive["status"] == "lower_bound"
    assert all_positive["lower_bound"] == 0.95
    assert all_positive["probability_up"] is None
    assert all_negative["status"] == "upper_bound"
    assert all_negative["upper_bound"] == 0.05
    assert all_negative["probability_up"] is None


def test_quantile_implied_probability_requires_all_finite_quantiles():
    result = probability_up_from_quantiles({
        "0.05": -0.01, "0.25": -0.005, "0.5": float("nan"),
        "0.75": 0.005, "0.95": 0.01,
    })
    assert result["status"] == "unavailable"
    assert result["probability_up"] is None
