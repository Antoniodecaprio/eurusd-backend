import unittest
import numpy as np

from v6.research_models import (
    fit_msm, fit_tar_setar, fit_arima, diagnose_arima_order_stability,
)


def synthetic_prices(n=900, seed=7):
    rng = np.random.default_rng(seed)
    # Two volatility states and mild conditional return persistence.
    returns = np.zeros(n)
    state = 0
    for i in range(1, n):
        if rng.random() < 0.025:
            state = 1 - state
        sigma = 0.0007 if state == 0 else 0.0018
        returns[i] = 0.08 * returns[i-1] + rng.normal(0, sigma)
    return 1.08 * np.exp(np.cumsum(returns))


class ResearchModelTests(unittest.TestCase):
    def test_msm_returns_valid_distribution(self):
        result = fit_msm(synthetic_prices(), 24)
        self.assertEqual(result["status"], "available")
        self.assertGreater(result["median"], 0)
        self.assertAlmostEqual(result["probability_up"] + result["probability_down"], 1.0, places=6)
        self.assertEqual(len(result["diagnostics"]["states"]), 2)

    def test_tar_returns_valid_distribution(self):
        result = fit_tar_setar(synthetic_prices(), 24)
        self.assertEqual(result["status"], "available")
        self.assertGreater(result["median"], 0)
        self.assertAlmostEqual(result["probability_up"] + result["probability_down"], 1.0, places=6)

    def test_arima_returns_valid_distribution(self):
        result = fit_arima(synthetic_prices(), 24)
        self.assertEqual(result["status"], "available")
        self.assertGreater(result["median"], 0)
        self.assertAlmostEqual(result["probability_up"] + result["probability_down"], 1.0, places=6)
        diagnostics = result["diagnostics"]
        self.assertIn(diagnostics["evidence_status"], {"supported", "weak", "unreliable"})
        self.assertEqual(diagnostics["order_stability_windows"], [])
        self.assertEqual(diagnostics["diagnostic_fit_count"], 0)
        self.assertFalse(diagnostics["expensive_diagnostics_enabled"])
        self.assertIn("residual_excess_kurtosis", diagnostics)
        self.assertIn("evidence_warnings", diagnostics)



    def test_run_new_models_keeps_arima_independent_of_msm(self):
        from unittest.mock import patch
        from v6.research_models import run_new_models

        def fail_msm(prices, horizon):
            raise RuntimeError("MSM diagnostic failure")

        def fail_tar(prices, horizon):
            raise RuntimeError("TAR diagnostic failure")

        def good_arima(prices, horizon):
            return {
                "status": "available",
                "median": 1.09,
                "probability_up": 0.6,
                "probability_down": 0.4,
                "diagnostics": {"order": [1, 1, 1]},
            }

        with patch.dict(
            "v6.research_models.BASE_MODEL_RUNNERS",
            {"MSM": fail_msm, "TAR_SETAR": fail_tar, "ARIMA": good_arima},
        ):
            results = run_new_models(synthetic_prices(), 24)

        self.assertEqual(results["MSM"]["status"], "unavailable")
        self.assertEqual(results["TAR_SETAR"]["status"], "unavailable")
        self.assertEqual(results["ARIMA"]["status"], "available")
        self.assertAlmostEqual(results["ARIMA"]["probability_up"] + results["ARIMA"]["probability_down"], 1.0)

    def test_arima_expensive_order_stability_is_opt_in(self):
        prices = synthetic_prices()
        result = diagnose_arima_order_stability(prices, (1, 0, 1))
        self.assertEqual(result["diagnostic_fits"], 34)
        self.assertEqual(len(result["order_stability_windows"]), 2)
        self.assertEqual(result["order_stability_required_windows"], 2)
        self.assertEqual(
            result["order_stability_valid_windows"],
            sum(w["selection_available"] for w in result["order_stability_windows"]),
        )
        if result["order_stability_valid_windows"] == 2:
            self.assertEqual(result["order_stability_status"], "complete")
            self.assertIsNotNone(result["order_stability_rate"])
        else:
            self.assertEqual(
                result["order_stability_status"],
                "inconclusive_insufficient_valid_windows",
            )
            self.assertIsNone(result["order_stability_rate"])
        self.assertEqual(
            result["diagnostic_fits"],
            sum(w["attempted_fits"] for w in result["order_stability_windows"]),
        )


if __name__ == "__main__":
    unittest.main()
