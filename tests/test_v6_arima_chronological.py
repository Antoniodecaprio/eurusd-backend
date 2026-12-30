import numpy as np

from v6 import research_models


def test_arima_rolling_backtest_reports_direction_bias_and_random_walk_scores(monkeypatch):
    prices = np.linspace(1.10, 1.20, 420)
    prices[415] = prices[414] - 0.0002
    prices[419] = prices[418] + 0.0002

    def fake_fit(train, horizon):
        spot = float(train[-1])
        return {
            "status": "available",
            "median": spot + 0.0001,
            "interval_50": {"lower": spot - 0.0001, "upper": spot + 0.0001},
            "interval_90": {"lower": spot - 0.0001, "upper": spot + 0.0001},
            "probability_up": 0.7,
            "diagnostics": {},
        }

    monkeypatch.setattr(research_models, "fit_arima", fake_fit)
    result = research_models.backtest_arima_rolling_origin(
        prices, horizon_bars=4, max_origins=2, min_train=300, step_bars=4,
    )

    assert result["status"] == "available"
    assert result["successful_origins"] == 2
    assert result["origins_non_overlapping"] is True
    assert result["temporal_integrity"]["forecast_training_ends_before_origin"] is True
    assert result["temporal_integrity"]["evaluation_targets_used_for_model_fit"] is False
    assert result["arima"]["directional_accuracy"] == 0.5
    assert result["arima"]["directional_bias"] == 0.5
    assert result["arima"]["balanced_directional_accuracy"] == 0.5
    assert result["arima"]["directional_confusion"] == {
        "true_up_predicted_up": 1,
        "true_down_predicted_up": 1,
        "true_down_predicted_down": 0,
        "true_up_predicted_down": 0,
    }
    assert result["random_walk_baseline"]["directional_accuracy"] is None
    assert result["random_walk_baseline"]["brier_score"] == 0.25
    assert np.isclose(result["random_walk_baseline"]["log_loss"], np.log(2.0))
    assert result["arima"]["brier_score"] > result["random_walk_baseline"]["brier_score"]
    assert result["arima"]["brier_skill_vs_random_walk"] < 0.0
    assert len(result["observations"]) == 2
    assert result["observations"][0]["origin_index"] < result["observations"][1]["origin_index"]
    assert all(row["arima_90_interval_score_pips"] >= row["arima_90_interval_width_pips"]
               for row in result["observations"])
