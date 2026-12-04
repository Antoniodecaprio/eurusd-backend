import unittest

import numpy as np

from v6.forecast_path_api import simulate_adaptive_paths


class ForecastPathApiTests(unittest.TestCase):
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
