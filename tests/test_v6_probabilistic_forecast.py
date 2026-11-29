import unittest

import numpy as np
import pandas as pd

from v6.probabilistic_forecast import (
    ForecastModelError, fit_ou, fit_ou_candidate, fit_adaptive, forecast_distribution, build_forecast,
)


def simulate_ou(n=1800, phi=0.94, seed=17):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = np.log(1.08)
    equilibrium = np.log(1.10)
    sigma = 0.0015
    for i in range(1, n):
        x[i] = equilibrium + phi * (x[i - 1] - equilibrium) + rng.normal(0, sigma)
    return np.exp(x)


class ProbabilisticForecastTests(unittest.TestCase):
    def test_ou_fit_recovers_persistent_mean_reversion(self):
        fit = fit_ou(simulate_ou())
        self.assertGreater(fit["phi"], 0.90)
        self.assertLess(fit["phi"], 0.98)
        self.assertEqual(fit["fit_status"], "supported_with_caveats")

    def test_forecast_intervals_are_nested_and_probabilities_sum(self):
        fit = fit_ou(simulate_ou())
        result = forecast_distribution(fit, timeframe="H1", horizons=[1, 4, 24])
        self.assertEqual(result["status"], "forecast_available")
        for row in result["forecasts"]:
            self.assertLess(row["interval_90"]["lower"], row["interval_50"]["lower"])
            self.assertLess(row["interval_50"]["lower"], row["median"])
            self.assertLess(row["median"], row["interval_50"]["upper"])
            self.assertLess(row["interval_50"]["upper"], row["interval_90"]["upper"])
            self.assertAlmostEqual(
                row["probability_above_reference"] + row["probability_below_reference"], 1.0
            )

    def test_random_walk_like_series_does_not_get_forced_into_ou(self):
        rng = np.random.default_rng(8)
        log_prices = np.log(1.08) + np.cumsum(rng.normal(0, 0.001, 1800))
        with self.assertRaises(ForecastModelError):
            fit_ou(np.exp(log_prices))


    def test_rejected_ou_candidate_is_still_reported_with_diagnostics_and_distribution(self):
        rng = np.random.default_rng(8)
        log_prices = np.log(1.08) + np.cumsum(rng.normal(0, 0.001, 1800))
        prices = np.exp(log_prices)
        candidate = fit_ou_candidate(prices)
        self.assertFalse(candidate["admissible"])
        self.assertIn("phi", candidate["diagnostics"])
        self.assertIn("phi_standard_error", candidate["diagnostics"])
        self.assertIn("innovation_sigma_log_per_bar", candidate["diagnostics"])
        self.assertIn("rejection_reason", candidate)
        adaptive = fit_adaptive(prices)
        self.assertEqual(adaptive["model"], "random_walk")
        self.assertIn("ou_candidate", adaptive)
        result = forecast_distribution(adaptive, timeframe="H1", horizons=[1, 4, 24])
        self.assertFalse(result["ou_candidate"]["admissible"])
        self.assertEqual(len(result["ou_candidate"]["forecasts"]), 3)
        self.assertIn("half_life_bars", result["ou_candidate"]["diagnostics"])

    def test_flat_and_short_series_fail_closed(self):
        with self.assertRaises(ForecastModelError):
            fit_ou(np.ones(300) * 1.08)
        with self.assertRaises(ForecastModelError):
            fit_ou(np.linspace(1.08, 1.09, 40))

    def test_build_forecast_rejects_duplicate_timestamps(self):
        prices = simulate_ou(300)
        index = pd.date_range("2025-01-01", periods=300, freq="h", tz="UTC").to_list()
        index[-1] = index[-2]
        frame = pd.DataFrame({"close": prices}, index=pd.DatetimeIndex(index))
        with self.assertRaisesRegex(ForecastModelError, "duplicate"):
            build_forecast(frame, "H1")


if __name__ == "__main__":
    unittest.main()
