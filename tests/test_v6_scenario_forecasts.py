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
            {
                "timestamp": f"2026-12-13T{hour:02d}:00:00+00:00",
                "median_price": 1.08 + hour * 0.00001,
                "lower_90": 1.079 - hour * 0.00001,
                "upper_90": 1.081 + hour * 0.00001,
            }
            for hour in range(1, 9)
        ]

    def test_structural_scenarios_are_separate_and_finite(self):
        result = build_factor_scenarios(
            self.candles,
            {"model": "random_walk", "ou_candidate": {"admissible": False, "rejection_reason": "test"}},
            self.baseline,
            1.08,
        )
        self.assertEqual(len(result["combined_factors_prediction"]["path"]), 8)
        ids = {item["id"] for item in result["factor_scenarios"]}
        self.assertTrue({"trend_continuation", "trend_fade", "directional_pressure", "mean_reversion", "volatility_regime_envelope"}.issubset(ids))
        self.assertEqual(next(x for x in result["factor_scenarios"] if x["id"] == "mean_reversion")["status"], "not_admissible")
        self.assertEqual(result["factor_contributions"]["macro_weight"], 0.0)
        self.assertEqual(result["validation_status"], "not_yet_walk_forward_validated")
        for scenario in result["factor_scenarios"]:
            for point in scenario.get("path", []):
                for key in ("median_price", "lower_price", "upper_price"):
                    if key in point:
                        self.assertTrue(np.isfinite(point[key]))

    def test_trend_weight_is_bounded_and_above_previous_blend(self):
        result = build_factor_scenarios(
            self.candles,
            {"model": "random_walk", "ou_candidate": {"admissible": False}},
            self.baseline,
            1.08,
        )
        weight = result["combined_factors_prediction"]["structural_weight"]
        self.assertGreaterEqual(weight, 0.25)
        self.assertLessEqual(weight, 0.40)
        self.assertGreater(weight, 0.20)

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
        self.assertLessEqual(abs(drift), 0.25 * sigma + 1e-12)

    def test_volatility_is_not_a_directional_median(self):
        result = build_factor_scenarios(
            self.candles,
            {"ou_candidate": {"admissible": False}},
            self.baseline,
            1.08,
        )
        envelope = next(x for x in result["factor_scenarios"] if x["id"] == "volatility_regime_envelope")
        self.assertEqual(envelope["status"], "available")
        self.assertIn("lower_price", envelope["path"][0])
        self.assertIn("upper_price", envelope["path"][0])
        self.assertNotIn("median_price", envelope["path"][0])


if __name__ == "__main__":
    unittest.main()
