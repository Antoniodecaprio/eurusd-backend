import numpy as np
import pandas as pd

from v6.adaptive_accuracy import adaptive_accuracy_validation, _platt_fit, _calibrate


def synthetic_frame(n=1100, seed=73):
    rng = np.random.default_rng(seed)
    log_price = np.empty(n)
    log_price[0] = np.log(1.08)
    for i in range(1, n):
        log_price[i] = log_price[i - 1] + 0.000025 + rng.normal(0, 0.0007)
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"close": np.exp(log_price)}, index=index)


def test_nested_accuracy_validation_scores_adaptive_and_baseline_on_same_origins():
    result = adaptive_accuracy_validation(
        synthetic_frame(), "H1",
        minimum_training_candles=400, max_origins=8, horizons=[1, 4],
    )
    assert result["engine"] == "nested_walk_forward_adaptive_accuracy_v1"
    for row in result["horizons"].values():
        assert row["outer_origins_scored"] > 0
        assert row["adaptive_model"]["n"] == row["random_walk_baseline"]["n"]
        assert "mae_skill" in row["skill_vs_random_walk"]
        assert row["selected_configuration_counts"]
        assert row["probability_calibration"]["calibration_is_fitted_inside_each_outer_training_prefix"]
        assert row["adaptive_model"]["mae_pips"] >= 0
        assert 0 <= row["adaptive_model"]["coverage_90"] <= 1
    assert result["trading_enabled"] is False


def test_platt_calibration_is_identity_until_enough_prior_observations():
    calibration = _platt_fit([0.6] * 12, [1.0, 0.0] * 6)
    assert calibration["method"] == "identity_insufficient_history"
    assert _calibrate(0.6, calibration) == 0.6


def test_platt_calibration_returns_bounded_probability():
    probabilities = np.linspace(0.1, 0.9, 100).tolist()
    outcomes = [float(p > 0.48) for p in probabilities]
    calibration = _platt_fit(probabilities, outcomes)
    calibrated = _calibrate(0.7, calibration)
    assert calibration["method"] == "regularised_platt_scaling"
    assert 0 < calibrated < 1


def test_future_observations_do_not_change_first_outer_forecast_selection():
    frame = synthetic_frame(n=900)
    altered = frame.copy()
    altered.iloc[400:, altered.columns.get_loc("close")] *= 1.05
    kwargs = dict(timeframe="H1", minimum_training_candles=400,
                  max_origins=5, horizons=[1])
    first = adaptive_accuracy_validation(frame, **kwargs)
    second = adaptive_accuracy_validation(altered, **kwargs)
    first_choice = first["horizons"]["1"]["selected_configuration_by_origin"][0]
    second_choice = second["horizons"]["1"]["selected_configuration_by_origin"][0]
    assert first_choice == second_choice
