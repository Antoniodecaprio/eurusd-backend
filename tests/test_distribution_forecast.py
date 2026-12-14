import numpy as np
import pandas as pd

from distribution_forecast import (
    QUANTILES,
    evaluate_quantiles,
    fit_predict_quantiles,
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
