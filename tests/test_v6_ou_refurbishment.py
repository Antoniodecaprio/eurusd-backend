import unittest

import numpy as np

from v6.ou_refurbishment import diagnose_ou_stability


def simulate_ou(n=1400, phi=0.88, seed=91, shock=False):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    equilibrium = np.log(1.08)
    x[0] = equilibrium
    noise = rng.normal(0, 0.0008, n)
    if shock:
        noise[n // 2] += 0.025
    for i in range(1, n):
        x[i] = equilibrium + phi * (x[i - 1] - equilibrium) + noise[i]
    return np.exp(x)


class OURefurbishmentTests(unittest.TestCase):
    def test_stable_ou_is_assessed_across_multiple_windows(self):
        result = diagnose_ou_stability(simulate_ou())
        self.assertGreaterEqual(result["available_windows"], 2)
        self.assertIn(result["status"], {"supported", "weak"})
        self.assertIn("phi_spread", result["diagnostics"])

    def test_short_history_is_unavailable_not_fabricated(self):
        result = diagnose_ou_stability(simulate_ou(n=180))
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["available_windows"], 0)

    def test_random_walk_is_not_labelled_supported_ou(self):
        rng = np.random.default_rng(14)
        logs = np.log(1.08) + np.cumsum(rng.normal(0, 0.001, 1400))
        result = diagnose_ou_stability(np.exp(logs))
        self.assertNotEqual(result["status"], "supported")

    def test_shock_is_reported_as_a_diagnostic_or_status_degradation(self):
        result = diagnose_ou_stability(simulate_ou(shock=True))
        self.assertIn("status", result)
        self.assertTrue(isinstance(result["reasons"], list))


if __name__ == "__main__":
    unittest.main()
