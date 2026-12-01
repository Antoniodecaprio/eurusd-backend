import unittest
from threading import Event
from time import sleep
from unittest.mock import patch
from unittest.mock import patch as mock_patch
import numpy as np

from v6.research_models import (
    fit_msm, fit_tar_setar, fit_arima, diagnose_arima_order_stability, run_new_models,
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
    def test_run_new_models_starts_arima_without_waiting_for_msm(self):
        arima_started = Event()
        def slow_msm(prices, horizon):
            self.assertTrue(arima_started.wait(2), "ARIMA start was blocked by MSM")
            return {"status": "available", "median": 1.08, "diagnostics": {}}
        def arima(prices, horizon):
            arima_started.set()
            return {"status": "available", "median": 1.081, "diagnostics": {}}
        macro = {"status": "available", "median": 1.079, "diagnostics": {}}
        with patch("v6.research_models.BASE_MODEL_RUNNERS", {"MSM": slow_msm, "ARIMA": arima}), \
             patch("v6.research_models.fit_macro_fair_value", return_value=macro):
            results = run_new_models(synthetic_prices(), 72)
        self.assertEqual(results["MSM"]["status"], "available")
        self.assertEqual(results["ARIMA"]["status"], "available")
        self.assertTrue(arima_started.is_set())
        self.assertIn("aire_runtime_ms", results["ARIMA"]["diagnostics"])

    def test_timed_out_msm_is_marked_unavailable_while_arima_completes(self):
        def slow_msm(prices, horizon):
            sleep(0.2)
            return {"status": "available", "median": 1.08, "diagnostics": {}}
        def arima(prices, horizon):
            return {"status": "available", "median": 1.081, "diagnostics": {}}
        macro = {"status": "available", "median": 1.079, "diagnostics": {}}
        with patch("v6.research_models.BASE_MODEL_RUNNERS", {"MSM": slow_msm, "ARIMA": arima}), \
             patch("v6.research_models.fit_macro_fair_value", return_value=macro), \
             patch.dict("os.environ", {"AIRE_MODEL_TIMEOUT_SECONDS": "0.05"}):
            results = run_new_models(synthetic_prices(), 72)
        self.assertEqual(results["MSM"]["status"], "unavailable")
        self.assertIn("timeout", results["MSM"]["reason"])
        self.assertEqual(results["ARIMA"]["status"], "available")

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

    def test_arima_expensive_order_stability_is_opt_in(self):
        prices = synthetic_prices()
        result = diagnose_arima_order_stability(prices, (1, 0, 1))
        self.assertEqual(result["diagnostic_fits"], 34)
        self.assertEqual(len(result["order_stability_windows"]), 2)


if __name__ == "__main__":
    unittest.main()
