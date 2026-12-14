import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from v6.walk_forward import walk_forward_tar_validation


def make_frame(n=380, seed=91):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.0008, size=n)
    prices = 1.08 * np.exp(np.cumsum(returns))
    index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"close": prices}, index=index)


def fake_distribution(train_prices, horizon, **kwargs):
    spot = float(train_prices[-1])
    spot_log = float(np.log(spot))
    median = float(np.exp(spot_log + 0.00005))
    return {
        "status": "available",
        "median": median,
        "mean_log_price": spot_log + 0.00005,
        "variance_log_price": 0.000004 * int(horizon),
        "probability_up": 0.52,
        "interval_50": {"lower": spot * 0.998, "upper": spot * 1.002},
        "interval_90": {"lower": spot * 0.995, "upper": spot * 1.005},
        "quantiles_log_return": {
            "q05": -0.002, "q25": -0.0008, "q50": 0.00005,
            "q75": 0.0009, "q95": 0.0022,
        },
        "diagnostics": {
            "converged": True,
            "threshold_lagged_return": 0.0,
            "threshold_percentile_in_training": 0.50,
            "regime_coefficients": [
                {"intercept": 0.0, "lag_coefficient": 0.05},
                {"intercept": 0.0, "lag_coefficient": 0.08},
            ],
            "regime_occupancy": [0.51, 0.49],
        },
    }


class TarWalkForwardTests(unittest.TestCase):
    @patch("v6.walk_forward.fit_arima", side_effect=fake_distribution)
    @patch("v6.walk_forward.fit_msm", side_effect=fake_distribution)
    @patch("v6.walk_forward.fit_tar_setar", side_effect=fake_distribution)
    def test_all_four_models_use_identical_origins_and_paired_comparisons(
        self, _tar, _msm, _arima
    ):
        result = walk_forward_tar_validation(
            make_frame(), horizons=[4], min_train=300, max_origins=20,
            simulation_count=1000, bootstrap_replicates=500,
        )
        row = result["horizons"]["4"]
        self.assertEqual(row["origins_attempted"], 20)
        for name in ("tar_setar", "random_walk", "msm", "arima"):
            self.assertEqual(row["models"][name]["n"], 20)
            self.assertEqual(row["models"][name]["failed_origins"], 0)
        self.assertEqual(row["paired_comparisons_vs_random_walk"]["tar_setar"]["common_origin_count"], 20)
        self.assertEqual(
            row["paired_comparisons_vs_random_walk"]["tar_setar"]["paired_loss_improvement"]["mae_pips"]["n"],
            20,
        )
        self.assertIn("pinball_loss", row["models"]["tar_setar"])
        self.assertIn("interval_score_90", row["models"]["tar_setar"])
        self.assertIn("low", row["performance_by_ex_ante_volatility_regime"]["tar_setar"])
        self.assertEqual(row["tar_parameter_stability"]["threshold"]["n_successful_origins"], 20)
        self.assertIn("threshold_percentile_in_training", row["tar_parameter_stability"])
        self.assertIn("regime_observation_counts", row["tar_parameter_stability"])
        self.assertEqual(
            row["origin_audit"][0]["model_forecasts"]["tar_setar"]["training_prefix_observations"],
            300,
        )
        self.assertEqual(
            row["origin_audit"][0]["model_forecasts"]["arima"]["effective_model_input_observations"],
            300,
        )
        self.assertEqual(len(row["chronological_period_metrics"]), 3)
        self.assertIn("historical_prevalence_brier_score", row["models"]["tar_setar"])
        self.assertIn("brier_skill_vs_historical_prevalence", row["models"]["tar_setar"])

    @patch("v6.walk_forward.fit_arima", side_effect=fake_distribution)
    @patch("v6.walk_forward.fit_msm", side_effect=fake_distribution)
    @patch("v6.walk_forward.fit_tar_setar", side_effect=ValueError("tar_fit_failed"))
    def test_failed_tar_origins_are_reported_and_not_imputed(self, _tar, _msm, _arima):
        result = walk_forward_tar_validation(
            make_frame(), horizons=[4], min_train=300, max_origins=20,
            simulation_count=1000, bootstrap_replicates=500,
        )
        row = result["horizons"]["4"]
        self.assertEqual(row["models"]["tar_setar"]["n"], 0)
        self.assertEqual(row["models"]["tar_setar"]["failed_origins"], 20)
        self.assertEqual(sum(row["failure_counts"]["tar_setar"].values()), 20)
        self.assertEqual(row["paired_comparisons_vs_random_walk"]["tar_setar"]["common_origin_count"], 0)

    @patch("v6.walk_forward.fit_arima", side_effect=fake_distribution)
    @patch("v6.walk_forward.fit_msm", side_effect=fake_distribution)
    @patch("v6.walk_forward.fit_tar_setar", side_effect=fake_distribution)
    def test_future_observations_cannot_change_first_origin_forecast(self, _tar, _msm, _arima):
        frame = make_frame()
        altered = frame.copy()
        altered.iloc[300:, altered.columns.get_loc("close")] *= 1.04
        kwargs = dict(
            timeframe="H1", horizons=[4], min_train=300, max_origins=20,
            simulation_count=1000, bootstrap_replicates=500,
        )
        first = walk_forward_tar_validation(frame, **kwargs)["horizons"]["4"]["origin_audit"][0]
        second = walk_forward_tar_validation(altered, **kwargs)["horizons"]["4"]["origin_audit"][0]
        self.assertEqual(first["origin"], second["origin"])
        self.assertEqual(first["model_forecasts"], second["model_forecasts"])
        self.assertEqual(
            first["model_forecasts"]["tar_setar"]["training_up_prevalence"],
            second["model_forecasts"]["tar_setar"]["training_up_prevalence"],
        )

    def test_rejects_duplicate_timestamps_and_invalid_sample_limit(self):
        frame = make_frame()
        frame.index = [frame.index[0]] * len(frame)
        with self.assertRaisesRegex(ValueError, "timestamps_must_be_unique"):
            walk_forward_tar_validation(frame, min_train=300, max_origins=20)
        with self.assertRaisesRegex(ValueError, "invalid_tar_validation_limits"):
            walk_forward_tar_validation(make_frame(), min_train=300, max_origins=4)


if __name__ == "__main__":
    unittest.main()
