"""Focused regression tests for the independent ARIMA engine."""
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from arima_engine import forecast_arima


class IndependentARIMATests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261201)
        noise = rng.normal(0.0, 0.01, 180)
        values = np.zeros(180, dtype=float)
        for i in range(1, len(values)):
            values[i] = 0.72 * values[i - 1] + noise[i]
        self.series = pd.Series(
            values + 4.5,
            index=pd.date_range("2011-01-31", periods=180, freq="ME"),
        )

    def test_forecast_runs_without_regime_or_msm_argument(self):
        result = forecast_arima(self.series, steps=6, max_p=1, max_q=1)
        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["forecast"]), 6)
        self.assertEqual(len(result["lower_90"]), 6)
        self.assertEqual(len(result["upper_90"]), 6)
        self.assertTrue(all(
            lo <= mid <= hi
            for lo, mid, hi in zip(
                result["lower_90"], result["forecast"], result["upper_90"]
            )
        ))

    def test_validation_is_diagnostic_not_a_forecast_gate(self):
        result = forecast_arima(self.series, steps=3, max_p=1, max_q=1)
        self.assertEqual(result["status"], "success")
        self.assertIn(
            result["validation"]["status"],
            {"completed", "unavailable", "insufficient_holdout"},
        )
        self.assertIn("role", result["validation"])

    def test_invalid_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            forecast_arima(self.series, steps=0)

    def test_short_history_is_rejected_with_clear_message(self):
        with self.assertRaisesRegex(ValueError, "at least 48"):
            forecast_arima(self.series.iloc[:30], steps=3)


if __name__ == "__main__":
    unittest.main()
