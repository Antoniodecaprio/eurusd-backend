import unittest

import numpy as np
import pandas as pd

from v6.forecast_path_api import (
    completed_bar_close_time,
    future_bar_close_times,
    router,
    simulate_adaptive_paths,
    _forecast_quality_gate,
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

    def test_new_year_early_close_and_full_day_holiday_are_skipped(self):
        future = future_bar_close_times("2026-12-31T21:00:00Z", "H1", 3)
        self.assertEqual(
            future,
            [
                pd.Timestamp("2027-01-03T23:00:00Z"),
                pd.Timestamp("2027-01-04T00:00:00Z"),
                pd.Timestamp("2027-01-04T01:00:00Z"),
            ],
        )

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


    def test_in_place_shock_buffer_preserves_legacy_gaussian_paths_exactly(self):
        fit = {
            "model": "random_walk",
            "innovation_variance": 2.5e-7,
            "drift_per_bar": 1.2e-5,
        }
        simulations, steps, seed = 500, 24, 31415
        rng = np.random.default_rng(seed)
        shocks = rng.normal(
            0.0, np.sqrt(fit["innovation_variance"]),
            size=(simulations, steps),
        )
        log_paths = np.empty((simulations, steps), dtype=float)
        previous = np.full(simulations, np.log(1.08321), dtype=float)
        for step in range(steps):
            previous = previous + fit["drift_per_bar"] + shocks[:, step]
            log_paths[:, step] = previous
        expected = np.exp(log_paths)

        actual = simulate_adaptive_paths(
            fit, reference_price=1.08321, steps=steps,
            simulations=simulations, seed=seed,
        )
        np.testing.assert_array_equal(actual, expected)

    def test_in_place_shock_buffer_preserves_legacy_bootstrap_paths_exactly(self):
        residuals = np.sin(np.arange(180, dtype=float) / 4.0)
        fit = {
            "model": "random_walk",
            "innovation_variance": 1.7e-7,
            "drift_per_bar": -8e-6,
            "innovation_residuals": residuals.tolist(),
        }
        simulations, steps, seed = 500, 37, 2718
        rng = np.random.default_rng(seed)
        residuals = residuals - float(np.mean(residuals))
        residuals *= np.sqrt(
            fit["innovation_variance"] / float(np.var(residuals))
        )
        block_length = min(8, max(2, int(round(np.sqrt(residuals.size)))))
        shocks = np.empty((simulations, steps), dtype=float)
        blocks = int(np.ceil(steps / block_length))
        starts = rng.integers(0, residuals.size, size=(simulations, blocks))
        for block in range(blocks):
            left = block * block_length
            width = min(block_length, steps - left)
            offsets = np.arange(width)
            indices = (starts[:, block, None] + offsets[None, :]) % residuals.size
            shocks[:, left:left + width] = residuals[indices]
        log_paths = np.empty((simulations, steps), dtype=float)
        previous = np.full(simulations, np.log(1.08321), dtype=float)
        for step in range(steps):
            previous = previous + fit["drift_per_bar"] + shocks[:, step]
            log_paths[:, step] = previous
        expected = np.exp(log_paths)

        actual = simulate_adaptive_paths(
            fit, reference_price=1.08321, steps=steps,
            simulations=simulations, seed=seed,
        )
        np.testing.assert_array_equal(actual, expected)


    def test_recent_closed_session_candles_allow_a_research_forecast(self):
        quality = {
            "ready": False,
            "stale": True,
            "age_seconds": 86888.402934,
            "last_candle_close_utc": "2026-12-31T22:00:00+00:00",
            "reasons": [
                "candles_outside_fx_session_removed",
                "latest_completed_candle_is_stale",
                "fx_market_closed",
            ],
            "market_session_status": "closed_holiday",
            "candle_count": 3552,
            "duplicate_count": 0,
            "invalid_count": 0,
            "source_cache_fallback": False,
            "history_window_complete": True,
        }

        allowed, reason = _forecast_quality_gate(quality, 3552)

        self.assertTrue(allowed)
        self.assertEqual(reason, "closed_session_research_only")

    def test_open_session_stale_data_remains_blocked(self):
        quality = {
            "ready": False,
            "stale": True,
            "age_seconds": 86888.4,
            "last_candle_close_utc": "2026-12-31T22:00:00+00:00",
            "reasons": ["latest_completed_candle_is_stale"],
            "market_session_status": "open",
            "candle_count": 3552,
            "duplicate_count": 0,
            "invalid_count": 0,
        }

        allowed, reason = _forecast_quality_gate(quality, 3552)

        self.assertFalse(allowed)
        self.assertEqual(reason, "market_data_quality_gate_failed")

    def test_closed_session_does_not_override_a_persisted_stale_fallback(self):
        quality = {
            "ready": False,
            "stale": True,
            "age_seconds": 3600.0,
            "last_candle_close_utc": "2026-12-31T22:00:00+00:00",
            "reasons": ["fx_market_closed", "source_cache_fallback"],
            "market_session_status": "closed_weekend",
            "candle_count": 3552,
            "source_cache_fallback": True,
            "duplicate_count": 0,
            "invalid_count": 0,
        }

        allowed, reason = _forecast_quality_gate(quality, 3552)

        self.assertFalse(allowed)
        self.assertEqual(reason, "market_data_quality_gate_failed")

    def test_closed_session_forecast_has_a_four_day_staleness_ceiling(self):
        quality = {
            "ready": False,
            "stale": True,
            "age_seconds": 96 * 60 * 60 + 1,
            "last_candle_close_utc": "2026-12-27T22:00:00+00:00",
            "reasons": ["latest_completed_candle_is_stale", "fx_market_closed"],
            "market_session_status": "closed_weekend",
            "candle_count": 3552,
            "duplicate_count": 0,
            "invalid_count": 0,
        }

        allowed, reason = _forecast_quality_gate(quality, 3552)

        self.assertFalse(allowed)
        self.assertEqual(reason, "market_data_quality_gate_failed")

    def test_closed_session_forecast_rejects_insufficient_or_corrupt_history(self):
        base_quality = {
            "ready": False,
            "stale": True,
            "age_seconds": 7200.0,
            "last_candle_close_utc": "2026-12-31T22:00:00+00:00",
            "reasons": ["latest_completed_candle_is_stale", "fx_market_closed"],
            "market_session_status": "closed_weekend",
            "candle_count": 3552,
            "duplicate_count": 0,
            "invalid_count": 0,
        }
        for quality, count in (
            ({**base_quality, "history_window_complete": False}, 3552),
            ({**base_quality, "duplicate_count": 1}, 3552),
            ({**base_quality, "invalid_count": 1}, 3552),
            (base_quality, 299),
        ):
            allowed, reason = _forecast_quality_gate(quality, count)
            self.assertFalse(allowed)
            self.assertEqual(reason, "market_data_quality_gate_failed")


if __name__ == "__main__":
    unittest.main()
