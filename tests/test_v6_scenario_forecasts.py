import unittest

import numpy as np
import pandas as pd

from v6.scenario_forecasts import build_factor_scenarios


class FactorScenarioTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        returns = rng.normal(0.00002, 0.00018, 360)
        close = 1.08 * np.exp(np.cumsum(returns))
        spread = rng.uniform(0.00008, 0.00018, len(close))
        self.candles = pd.DataFrame({
            "open": close, "high": close + spread, "low": close - spread, "close": close
        }, index=pd.date_range("2025-01-01", periods=len(close), freq="1h", tz="UTC"))
        self.baseline = [
            {"timestamp": f"2026-12-13T{hour:02d}:00:00+00:00", "median_price": 1.08 + hour * 0.00001}
            for hour in range(1, 9)
        ]

    def test_combined_prediction_is_separate_from_factor_paths(self):
        result = build_factor_scenarios(
            self.candles,
            {"model": "random_walk", "ou_candidate": {"admissible": False, "rejection_reason": "test"}},
            self.baseline,
            1.08,
        )
        self.assertEqual(len(result["combined_factors_prediction"]["path"]), 8)
        self.assertEqual(result["factor_scenarios"][0]["id"], "momentum_continuation")
        self.assertEqual(result["factor_scenarios"][1]["status"], "not_admissible")
        self.assertEqual(result["factor_contributions"]["macro_weight"], 0.0)
        self.assertEqual(result["validation_status"], "not_yet_walk_forward_validated")

    def test_momentum_adjustment_is_shrunk_and_finite(self):
        result = build_factor_scenarios(
            self.candles,
            {"model": "random_walk", "ou_candidate": {"admissible": False}},
            self.baseline,
            1.08,
        )
        drift = result["factor_contributions"]["technical_inputs"]["momentum_log_adjustment_per_bar"]
        sigma = result["factor_contributions"]["volatility"]["realized_log_return_sigma_per_bar"]
        self.assertTrue(np.isfinite(drift))
        self.assertLessEqual(abs(drift), 0.20 * sigma + 1e-12)


if __name__ == "__main__":
    unittest.main()
