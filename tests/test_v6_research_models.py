import unittest
from threading import Event
from time import sleep
from unittest.mock import patch
import numpy as np

from v6.research_models import (
    fit_msm, fit_tar_setar, fit_arima, diagnose_arima_order_stability,
    _arima_heavy_tail_distribution, run_new_models, backtest_arima_rolling_origin,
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
            sleep(1.0)
            return {"status": "available", "median": 1.08, "diagnostics": {}}
        def arima(prices, horizon):
            return {"status": "available", "median": 1.081, "diagnostics": {}}
        macro = {"status": "available", "median": 1.079, "diagnostics": {}}
        with patch("v6.research_models.BASE_MODEL_RUNNERS", {"MSM": slow_msm, "ARIMA": arima}), \
             patch("v6.research_models.fit_macro_fair_value", return_value=macro), \
             patch.dict("os.environ", {"AIRE_MODEL_TIMEOUT_SECONDS": "0.5"}):
            results = run_new_models(synthetic_prices(), 72)
        self.assertEqual(results["MSM"]["status"], "unavailable")
        self.assertIn("timeout", results["MSM"]["reason"])
        self.assertEqual(results["ARIMA"]["status"], "available")

    def test_currency_model_is_registered_without_changing_existing_models(self):
        from unittest.mock import patch
        def quick_model(prices, horizon):
            return {"status": "available", "median": float(prices[-1]),
                    "variance_log_price": 1e-6, "interval_90": {"lower": 1.0, "upper": 2.0},
                    "diagnostics": {}}
        currency = {"status": "unavailable", "reason": "test_feed_down", "diagnostics": {}}
        macro = {"status": "unavailable", "diagnostics": {}}
        with patch("v6.research_models.BASE_MODEL_RUNNERS", {"ARIMA": quick_model}), patch("v6.research_models.fit_macro_fair_value", return_value=macro), patch("v6.currency_intelligence.fit_currency_derived_forecast", return_value=currency):
            results = run_new_models(
                synthetic_prices(), 72, currency_candles=__import__("pandas").DataFrame(
                    {"close": synthetic_prices(900)},
                    index=__import__("pandas").date_range("2025-01-01", periods=900, freq="h", tz="UTC")
                )
            )
        self.assertEqual(results["ARIMA"]["status"], "available")
        self.assertEqual(results["CURRENCY_DERIVED"]["status"], "unavailable")

    def test_fred_parser_keeps_only_finite_observations(self):
        from v6.research_models import _parse_fred_observations
        parsed = _parse_fred_observations({
            "observations": [
                {"date": "2024-01-01", "value": "100.5"},
                {"date": "2024-02-01", "value": "."},
                {"date": "2024-03-01", "value": "NaN"},
                {"date": "invalid", "value": "101"},
                {"date": "2024-04-01", "value": "101.2"},
            ]
        }, "TESTSERIES")
        self.assertEqual(len(parsed), 2)
        self.assertEqual(float(parsed.iloc[0]), 100.5)
        self.assertEqual(float(parsed.iloc[-1]), 101.2)

    def test_fred_parser_reports_api_error_without_echoing_secret(self):
        from v6.research_models import _parse_fred_observations
        with self.assertRaisesRegex(ValueError, "fred_api_error:TESTSERIES:code_400"):
            _parse_fred_observations({
                "error_code": 400,
                "error_message": "bad api key: DO_NOT_LEAK",
            }, "TESTSERIES")

    def test_fred_parser_rejects_missing_observations(self):
        from v6.research_models import _parse_fred_observations
        with self.assertRaisesRegex(ValueError, "fred_invalid_response:TESTSERIES:observations_missing"):
            _parse_fred_observations({}, "TESTSERIES")

    def test_fred_cache_expires_and_returns_copies(self):
        from v6 import research_models as module
        module._FRED_CACHE.clear()
        first = module._parse_fred_observations({
            "observations": [{"date": "2024-01-01", "value": "100"}]
        }, "TESTSERIES")
        clock = [100.0]
        with patch("v6.research_models.requests.get") as get:
            response = get.return_value
            response.json.return_value = {
                "observations": [{"date": "2024-01-01", "value": "101"}]
            }
            response.raise_for_status.return_value = None
            with patch("v6.research_models.perf_counter", side_effect=lambda: clock[0]), patch.dict("os.environ", {"FRED_CACHE_TTL_SECONDS": "15"}):
                module._FRED_CACHE["TESTSERIES"] = (90.0, first)
                cached = module._fred_observations("TESTSERIES", "test-key")
                cached.iloc[0] = 999.0
                self.assertEqual(float(module._FRED_CACHE["TESTSERIES"][1].iloc[0]), 100.0)
                clock[0] = 116.0
                refreshed = module._fred_observations("TESTSERIES", "test-key")
            self.assertEqual(float(refreshed.iloc[0]), 101.0)
            self.assertEqual(get.call_count, 1)
        module._FRED_CACHE.clear()

    def test_macro_fetch_error_preserves_sanitized_fred_series_code(self):
        from v6.research_models import fit_macro_fair_value
        prices = synthetic_prices()
        with patch.dict("os.environ", {"FRED_API_KEY": "test-key"}), patch("v6.research_models._fred_observations", side_effect=ValueError(
                 "fred_api_error:CPIAUCSL:code_400"
             )):
            with self.assertRaisesRegex(
                ValueError, "macro_data_fetch_failed:fred_api_error:CPIAUCSL:code_400"
            ):
                fit_macro_fair_value(prices, 72)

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
        self.assertIn("aicc_ensemble", diagnostics)
        self.assertGreaterEqual(diagnostics["aicc_ensemble_effective_count"], 1.0)
        self.assertIn(diagnostics["garch_challenger_status"], {"available", "unavailable"})
        if diagnostics["garch_challenger_status"] == "available":
            challenger = diagnostics["garch_challenger"]
            self.assertEqual(challenger["diagnostics"]["volatility_model"], "GARCH(1,1)-Student-t")
            self.assertTrue(challenger["diagnostics"]["garch_converged"])
            self.assertGreater(challenger["variance_log_price"], 0.0)
        self.assertEqual(diagnostics["forecast_distribution_method"], "aicc_specification_mixture_student_t_ewma")
        self.assertGreater(diagnostics["effective_student_t_degrees_of_freedom"], 4.0)
        self.assertLessEqual(diagnostics["effective_student_t_degrees_of_freedom"], 200.0)
        self.assertLess(result["interval_90"]["lower"], result["interval_50"]["lower"])
        self.assertLess(result["interval_50"]["lower"], result["median"])
        self.assertLess(result["median"], result["interval_50"]["upper"])
        self.assertLess(result["interval_50"]["upper"], result["interval_90"]["upper"])


    def test_arima_robust_distribution_responds_to_recent_volatility(self):
        rng = np.random.default_rng(19)
        quiet = rng.normal(0.0, 0.0005, 1200)
        clustered = quiet.copy()
        clustered[-80:] = rng.normal(0.0, 0.0018, 80)
        base = _arima_heavy_tail_distribution(
            np.log(1.09), 0.00002, 1.09, 72, quiet
        )
        stressed = _arima_heavy_tail_distribution(
            np.log(1.09), 0.00002, 1.09, 72, clustered
        )
        self.assertGreater(
            stressed["diagnostics"]["volatility_adjustment_applied"],
            base["diagnostics"]["volatility_adjustment_applied"],
        )
        self.assertGreater(stressed["interval_90"]["upper"] - stressed["interval_90"]["lower"],
                           base["interval_90"]["upper"] - base["interval_90"]["lower"])

    def test_arima_robust_distribution_probabilities_are_complements(self):
        rng = np.random.default_rng(23)
        residuals = rng.standard_t(df=5, size=1000) * 0.0006
        result = _arima_heavy_tail_distribution(
            np.log(1.08), 0.00003, 1.08, 72, residuals
        )
        self.assertAlmostEqual(
            result["probability_up"] + result["probability_down"], 1.0, places=10
        )

    def test_arima_rolling_backtest_uses_non_overlapping_origins_and_baseline(self):
        prices = synthetic_prices(n=1000)
        def fake_arima(train, horizon):
            spot = float(train[-1])
            return {
                "status": "available",
                "median": spot * 1.001,
                "interval_90": {"lower": spot * 0.99, "upper": spot * 1.01},
                "diagnostics": {"garch_challenger": {"status": "unavailable"}},
            }
        with patch("v6.research_models.fit_arima", side_effect=fake_arima):
            result = backtest_arima_rolling_origin(
                prices, horizon_bars=24, max_origins=3, min_train=600
            )
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["successful_origins"], 3)
        self.assertTrue(result["origins_non_overlapping"])
        self.assertIn("mae", result["arima"])
        self.assertIn("mae", result["random_walk_baseline"])
        self.assertEqual(result["arima"]["interval_90_coverage"], 1.0)

    def test_arima_expensive_order_stability_is_opt_in(self):
        prices = synthetic_prices()
        result = diagnose_arima_order_stability(prices, (1, 0, 1))
        self.assertEqual(result["diagnostic_fits"], 34)
        self.assertEqual(len(result["order_stability_windows"]), 2)


if __name__ == "__main__":
    unittest.main()
