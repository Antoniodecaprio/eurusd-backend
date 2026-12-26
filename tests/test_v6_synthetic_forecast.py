import unittest

import numpy as np
import pandas as pd

from v6.synthetic_forecast import (
    SyntheticForecastError,
    fit_synthetic_challenger,
)


class SyntheticForecastTests(unittest.TestCase):
    def make_data(self, n=620):
        rng = np.random.default_rng(42)
        returns = rng.normal(0.00001, 0.00055, n)
        close = 1.08 * np.exp(np.cumsum(returns))
        open_price = close / np.exp(returns)
        dates = pd.date_range("2026-01-05", periods=n, freq="15min", tz="UTC")
        direct = pd.DataFrame({
            "open": open_price,
            "high": np.maximum(close, open_price) * (1.0 + rng.uniform(0.00002, 0.00025, n)),
            "low": np.minimum(close, open_price) * (1.0 - rng.uniform(0.00002, 0.00025, n)),
            "close": close,
        }, index=dates)
        route_rows = {}
        for route, scale in (("GBP", 0.00001), ("JPY", 0.00002), ("CHF", 0.000015)):
            noise = rng.normal(0.0, scale, n)
            values = close * np.exp(noise)
            route_rows[route] = [
                {
                    "time": timestamp.isoformat().replace("+00:00", "Z"),
                    "open": float(values[i - 1] if i else values[i]),
                    "high": float(values[i] * 1.0001),
                    "low": float(values[i] * 0.9999),
                    "close": float(values[i]),
                    "relative_spread_bps_median": 0.8,
                    "model_eligible": True,
                    "complete": True,
                }
                for i, timestamp in enumerate(dates)
            ]
        return direct, route_rows

    def test_challenger_is_paired_walk_forward_and_never_promotes(self):
        direct, routes = self.make_data()
        result = fit_synthetic_challenger(
            direct, routes, horizon_bars=4, timeframe="M15",
            minimum_training_size=100, minimum_oos_origins=10,
            maximum_oos_origins=25,
        )
        self.assertEqual(result["status"], "research_challenger_evaluated")
        self.assertGreaterEqual(result["oos_origin_count"], 10)
        self.assertEqual(
            result["baseline_direct_only"]["observations"],
            result["challenger_direct_plus_synthetic"]["observations"],
        )
        self.assertIn("brier_score", result["challenger_direct_plus_synthetic"])
        self.assertIn("log_loss", result["challenger_direct_plus_synthetic"])
        self.assertIn("expected_calibration_error", result["challenger_direct_plus_synthetic"])
        self.assertFalse(result["promotion_authorized"])
        self.assertFalse(result["main_forecast_modified"])
        self.assertFalse(result["trading_enabled"])
        self.assertIsNotNone(result["current_synthetic_challenger_probability_up"])

    def test_challenger_requires_two_certified_routes(self):
        direct, routes = self.make_data()
        with self.assertRaisesRegex(SyntheticForecastError, "two_certified"):
            fit_synthetic_challenger(
                direct, {"GBP": routes["GBP"]},
                horizon_bars=4, timeframe="M15",
                minimum_training_size=100, minimum_oos_origins=10,
            )

    def test_ineligible_synthetic_rows_do_not_enter_features(self):
        direct, routes = self.make_data()
        for route in routes:
            for row in routes[route]:
                row["model_eligible"] = False
        with self.assertRaisesRegex(SyntheticForecastError, "two_certified"):
            fit_synthetic_challenger(
                direct, routes, horizon_bars=4, timeframe="M15",
                minimum_training_size=100, minimum_oos_origins=10,
            )

    def test_immature_direct_target_tail_is_not_scored(self):
        direct, routes = self.make_data()
        result = fit_synthetic_challenger(
            direct, routes, horizon_bars=4, timeframe="M15",
            minimum_training_size=100, minimum_oos_origins=10,
            maximum_oos_origins=25,
        )
        latest_feature_available_at = direct.index[-1] + pd.Timedelta(minutes=15)
        self.assertLess(
            pd.Timestamp(result["validation_origins"][-1]),
            latest_feature_available_at,
        )
        self.assertNotIn(
            latest_feature_available_at.isoformat(),
            result["validation_origins"],
        )
        self.assertEqual(
            pd.Timestamp(result["current_probability_origin"]),
            latest_feature_available_at,
        )


if __name__ == "__main__":
    unittest.main()
