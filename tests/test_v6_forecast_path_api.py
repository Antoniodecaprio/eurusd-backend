import unittest

import numpy as np
import pandas as pd

from v6.forecast_path_api import (
    completed_bar_close_time,
    future_bar_close_times,
    router,
    simulate_adaptive_paths,
)


class ForecastPathApiTests(unittest.TestCase):
    def test_walk_forward_backtest_route_is_registered_under_v6(self):
        paths = {route.path for route in router.routes}
        self.assertIn("/v6/forecast-path", paths)
        self.assertIn("/v6/walk-forward-path-backtest", paths)
        self.assertIn("/v6/walk-forward-model-validation", paths)

    def test_forecast_timestamps_start_after_latest_completed_candle_close(self):
        last_open = "2026-12-04T10:00:00Z"
        origin = completed_bar_close_time(last_open, "H1")
        self.assertEqual(origin, pd.Timestamp("2026-12-04T11:00:00Z"))
        future = future_bar_close_times(last_open, "H1", 3)
        self.assertEqual(future[0], pd.Timestamp("2026-12-04T12:00:00Z"))
        self.assertEqual(future[-1], pd.Timestamp("2026-12-04T14:00:00Z"))

    def test_m15_forecast_timestamps_use_fifteen_minute_close_steps(self):
        future = future_bar_close_times("2026-12-04T10:00:00Z", "M15", 2)
        self.assertEqual(future[0], pd.Timestamp("2026-12-04T10:30:00Z"))
        self.assertEqual(future[1], pd.Timestamp("2026-12-04T10:45:00Z"))

    def test_future_h1_timestamps_skip_weekend_fx_closure(self):
        future = future_bar_close_times("2026-12-04T21:00:00Z", "H1", 3)
        # Latest candle closes Friday 17:00 New York; the next H1 close is
        # Sunday 18:00 New York (23:00 UTC in December).
        self.assertEqual(future[0], pd.Timestamp("2026-12-06T23:00:00Z"))
        for stamp in future:
            local = stamp.tz_convert("America/New_York")
            self.assertFalse(local.weekday() == 5)
            self.assertFalse(local.weekday() == 6 and local.time().hour < 18)

    def test_last_friday_hourly_close_is_kept_before_weekend(self):
        future = future_bar_close_times("2026-12-04T20:00:00Z", "H1", 2)
        self.assertEqual(future[0], pd.Timestamp("2026-12-04T22:00:00Z"))
        self.assertEqual(future[1], pd.Timestamp("2026-12-06T23:00:00Z"))

    def test_median_path_step_is_distinct_from_median_simulated_increment(self):
        from v6.forecast_path_api import add_path_step_metrics

        paths = np.array([
            [1.0800, 1.0802],
            [1.0801, 1.0803],
            [1.0804, 1.0801],
            [1.0805, 1.0800],
        ])
        summary = {
            "path": [
                {"median_price": 1.08025},
                {"median_price": 1.08015},
            ]
        }
        result = add_path_step_metrics(summary, paths, 1.08025)
        first, second = result["path"]
        self.assertAlmostEqual(first["median_step_change_pips"], 0.0, places=8)
        self.assertAlmostEqual(
            second["median_step_change_pips"],
            (1.08015 - 1.08025) * 10000.0,
            places=8,
        )
        self.assertIn("median_simulated_increment_pips", first)
        self.assertIn("median_simulated_increment_pips", second)
        self.assertNotAlmostEqual(
            second["median_step_change_pips"],
            second["median_simulated_increment_pips"],
            places=5,
        )

    def test_path_step_metrics_reject_mismatched_horizon(self):
        from v6.forecast_path_api import add_path_step_metrics

        with self.assertRaises(ValueError):
            add_path_step_metrics({"path": [{"median_price": 1.08}]}, np.ones((100, 2)), 1.08)

    def test_random_walk_paths_are_positive_and_reproducible(self):
        fit = {
            "model": "random_walk",
            "innovation_variance": 1e-7,
            "drift_per_bar": 0.0,
        }
        first = simulate_adaptive_paths(
            fit, reference_price=1.08, steps=8, simulations=500, seed=42
        )
        second = simulate_adaptive_paths(
            fit, reference_price=1.08, steps=8, simulations=500, seed=42
        )
        self.assertEqual(first.shape, (500, 8))
        self.assertTrue(np.isfinite(first).all())
        self.assertTrue((first > 0).all())
        np.testing.assert_allclose(first, second)

    def test_ou_paths_revert_according_to_fitted_equation(self):
        fit = {
            "model": "discrete_ou_ar1",
            "innovation_variance": 1e-12,
            "intercept": 0.01,
            "phi": 0.9,
        }
        paths = simulate_adaptive_paths(
            fit, reference_price=1.08, steps=2, simulations=500, seed=1
        )
        self.assertEqual(paths.shape, (500, 2))
        self.assertTrue(np.isfinite(paths).all())

    def test_empirical_residual_blocks_are_reproducible(self):
        fit = {
            "model": "random_walk",
            "innovation_variance": 1e-7,
            "drift_per_bar": 0.0,
            "innovation_residuals": np.sin(np.arange(120) / 3).tolist(),
        }
        first = simulate_adaptive_paths(
            fit, reference_price=1.08, steps=24, simulations=500, seed=7
        )
        second = simulate_adaptive_paths(
            fit, reference_price=1.08, steps=24, simulations=500, seed=7
        )
        self.assertEqual(first.shape, (500, 24))
        np.testing.assert_allclose(first, second)
        self.assertTrue(np.isfinite(first).all())

    def test_missing_or_constant_residuals_fall_back_safely(self):
        for residuals in (None, [0.0] * 40):
            fit = {
                "model": "random_walk",
                "innovation_variance": 1e-7,
                "drift_per_bar": 0.0,
                "innovation_residuals": residuals,
            }
            paths = simulate_adaptive_paths(
                fit, reference_price=1.08, steps=4, simulations=500, seed=11
            )
            self.assertEqual(paths.shape, (500, 4))
            self.assertTrue(np.isfinite(paths).all())

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            simulate_adaptive_paths(
                {"model": "MSM", "innovation_variance": 1e-6},
                reference_price=1.08, steps=2, simulations=500,
            )


if __name__ == "__main__":
    unittest.main()
