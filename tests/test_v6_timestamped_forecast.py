import unittest

import numpy as np
import pandas as pd

from v6.timestamped_forecast import (
    ForecastPathError,
    build_nfp_release_features,
    build_timestamped_forecast_path,
)


class TimestampedForecastTests(unittest.TestCase):
    def test_forecast_path_has_exact_timestamps_and_ordered_bands(self):
        result = build_timestamped_forecast_path(
            reference_price=1.08,
            forecast_origin="2026-12-04T10:00:00Z",
            horizons_minutes=[60, 240],
            expected_log_returns=[0.0002, -0.0001],
            cumulative_log_return_std=[0.0005, 0.001],
        )
        first, second = result["path"]
        self.assertEqual(first["timestamp"], "2026-12-04T11:00:00+00:00")
        self.assertLess(first["lower_50"], first["median_price"])
        self.assertLess(first["median_price"], first["upper_50"])
        self.assertLess(first["lower_90"], first["lower_50"])
        self.assertGreater(first["upper_90"], first["upper_50"])
        self.assertGreater(first["probability_up"], 0.5)
        self.assertLess(second["probability_up"], 0.5)

    def test_forecast_path_rejects_non_monotonic_horizons(self):
        with self.assertRaises(ForecastPathError):
            build_timestamped_forecast_path(
                reference_price=1.08,
                forecast_origin="2026-12-04T10:00:00Z",
                horizons_minutes=[60, 30],
                expected_log_returns=[0.0, 0.0],
                cumulative_log_return_std=[0.001, 0.002],
            )

    def test_nfp_features_keep_components_separate_and_normalise_signs(self):
        releases = pd.DataFrame({
            "indicator": ["payrolls", "unemployment_rate", "average_hourly_earnings"],
            "actual": [180, 4.1, 0.2],
            "consensus": [160, 4.2, 0.3],
            "prior": [150, 4.3, 0.2],
            "available_at": [
                "2026-12-04T13:30:00Z",
                "2026-12-04T13:30:00Z",
                "2026-12-04T13:30:00Z",
            ],
        })
        result = build_nfp_release_features(
            releases,
            forecast_origin="2026-12-04T13:31:00Z",
            error_scales={"payrolls": 20, "unemployment_rate": 0.1, "average_hourly_earnings": 0.1},
        )
        components = result["components"]
        self.assertAlmostEqual(components["payrolls"]["raw_surprise_z"], 1.0)\n        self.assertAlmostEqual(components["payrolls"]["labour_strength_surprise_z"], 1.0)
        self.assertAlmostEqual(components["unemployment_rate"]["raw_surprise_z"], -1.0)\n        self.assertAlmostEqual(components["unemployment_rate"]["labour_strength_surprise_z"], 1.0)
        self.assertAlmostEqual(components["average_hourly_earnings"]["raw_surprise_z"], -1.0)\n        self.assertNotIn("labour_strength_surprise_z", components["average_hourly_earnings"])\n        self.assertAlmostEqual(components["average_hourly_earnings"]["wage_pressure_surprise_z"], -1.0)
        self.assertEqual(result["component_count"], 3)

    def test_nfp_excludes_future_components(self):
        releases = pd.DataFrame({
            "indicator": ["payrolls"],
            "actual": [180], "consensus": [160], "prior": [150],
            "available_at": ["2026-12-04T14:00:00Z"],
        })
        with self.assertRaises(ForecastPathError):
            build_nfp_release_features(
                releases,
                forecast_origin="2026-12-04T13:59:00Z",
                error_scales={"payrolls": 20},
            )


if __name__ == "__main__":
    unittest.main()
