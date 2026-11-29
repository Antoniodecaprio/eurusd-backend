import unittest

import numpy as np

from v6.probabilistic_forecast import fit_ou
from v6.outcome_probabilities import outcome_probabilities


def simulate_ou(n=1800, phi=0.94, seed=17):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = np.log(1.08)
    equilibrium = np.log(1.10)
    for i in range(1, n):
        x[i] = equilibrium + phi * (x[i - 1] - equilibrium) + rng.normal(0, 0.0015)
    return np.exp(x)


class OutcomeProbabilityTests(unittest.TestCase):
    def test_three_probabilities_partition_unity(self):
        prices = simulate_ou()
        fit = fit_ou(prices)
        result = outcome_probabilities(
            fit, reference_price=float(prices[-1]), horizon_bars=24,
            timeframe="H1", simulations=5000, seed=7,
        )
        probabilities = result["probabilities"]
        self.assertEqual(set(probabilities), {"buy", "sell", "hold"})
        self.assertAlmostEqual(sum(probabilities.values()), 1.0, places=12)
        self.assertTrue(all(0 <= value <= 1 for value in probabilities.values()))

    def test_seed_makes_simulation_reproducible(self):
        prices = simulate_ou()
        fit = fit_ou(prices)
        args = dict(reference_price=float(prices[-1]), horizon_bars=12,
                    timeframe="H1", simulations=3000, seed=11)
        first = outcome_probabilities(fit, **args)
        second = outcome_probabilities(fit, **args)
        self.assertEqual(first["probabilities"], second["probabilities"])


    def test_paths_first_barrier_classification(self):
        from v6.outcome_probabilities import outcome_probabilities
        # Fit dictionary is directly supplied to isolate barrier-path mechanics.
        fit = {"phi": 0.95, "theta_log": np.log(1.1),
                "innovation_variance": 1e-6, "last_log_price": np.log(1.1)}
        out = outcome_probabilities(fit, reference_price=1.1, origin_price=1.1,
            horizon_bars=4, timeframe="H1", target_pips=10, adverse_pips=10,
            simulations=2000, seed=1)
        p = out["probabilities"]
        self.assertAlmostEqual(p["buy"] + p["sell"] + p["hold"], 1.0)
        self.assertIn("monte_carlo_sampling_error", out)

    def test_invalid_barrier_and_horizon_rejected(self):
        prices = simulate_ou()
        fit = fit_ou(prices)
        with self.assertRaises(ValueError):
            outcome_probabilities(fit, reference_price=1.08, horizon_bars=0, timeframe="H1")
        with self.assertRaises(ValueError):
            outcome_probabilities(fit, reference_price=1.08, horizon_bars=5,
                                  timeframe="H1", target_pips=0)


if __name__ == "__main__":
    unittest.main()
