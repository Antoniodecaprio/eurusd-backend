import unittest

import numpy as np
import pandas as pd

from v6.synthetic_forecast import (
    SyntheticForecastError,
    _make_features,
    _normalise_direct,
    fit_synthetic_challenger,
)


class SyntheticForecastTests(unittest.TestCase):
    def make_data(self, n=620):
        rng = np.random.default_rng(42)
        returns = rng.normal(0.00001, 0.00055, n)
        close = 1.08 * np.exp(np.cumsum(returns))
        open_price = close / np.exp(returns)
        latest_open = pd.Timestamp.now(tz="UTC").floor("15min") - pd.Timedelta(minutes=15)
        dates = pd.date_range(end=latest_open, periods=n, freq="15min")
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
        self.assertEqual(
            result["current_probability_status"],
            "available_research_challenger_only",
        )
        self.assertTrue(result["current_input_fresh"])


    def test_two_routes_remain_usable_when_third_route_has_a_missing_bar(self):
        direct, routes = self.make_data()
        target_index = 300
        target_time = direct.index[target_index] + pd.Timedelta(minutes=15)
        routes["CHF"] = [
            row for row in routes["CHF"]
            if row["time"] != direct.index[target_index].isoformat().replace("+00:00", "Z")
        ]
        normalized_direct = _normalise_direct(direct, "M15")
        _, augmented, diagnostics = _make_features(
            normalized_direct, routes, "M15"
        )
        self.assertEqual(diagnostics["routes_used"], ["CHF", "GBP", "JPY"])
        self.assertEqual(augmented.loc[target_time, "synthetic_route_coverage"], 2.0)
        self.assertFalse(augmented.loc[target_time].isna().any())

    def test_synthetic_aggregates_require_two_routes_at_each_feature_time(self):
        direct, routes = self.make_data()
        target_index = 300
        target_time = direct.index[target_index] + pd.Timedelta(minutes=15)
        for route in ("JPY", "CHF"):
            routes[route] = [
                row for row in routes[route]
                if row["time"] != direct.index[target_index].isoformat().replace("+00:00", "Z")
            ]
        normalized_direct = _normalise_direct(direct, "M15")
        _, augmented, _ = _make_features(normalized_direct, routes, "M15")
        self.assertEqual(augmented.loc[target_time, "synthetic_route_coverage"], 1.0)
        self.assertTrue(pd.isna(augmented.loc[target_time, "synthetic_route_return_1_median"]))
        self.assertTrue(pd.isna(augmented.loc[target_time, "synthetic_route_log_dispersion"]))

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


    def test_historical_oos_evaluation_does_not_emit_current_probability_from_stale_direct_data(self):
        direct, routes = self.make_data()
        direct.index = direct.index - pd.Timedelta(days=2)
        for route in routes:
            for row in routes[route]:
                stamp = pd.Timestamp(row["time"]) - pd.Timedelta(days=2)
                row["time"] = stamp.isoformat().replace("+00:00", "Z")
        result = fit_synthetic_challenger(
            direct, routes, horizon_bars=4, timeframe="M15",
            minimum_training_size=100, minimum_oos_origins=10,
            maximum_oos_origins=16,
        )
        self.assertEqual(result["status"], "research_challenger_evaluated")
        self.assertEqual(result["current_probability_status"], "stale_direct_input")
        self.assertIsNone(result["current_synthetic_challenger_probability_up"])
        self.assertGreater(result["current_input_age_seconds"], 60 * 60)
        self.assertGreater(result["oos_origin_count"], 0)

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
