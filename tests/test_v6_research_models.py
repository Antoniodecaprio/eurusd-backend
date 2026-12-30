import unittest
from threading import Event
from time import sleep
from unittest.mock import patch
import numpy as np

import v6.research_models as research_models
from v6.research_models import (
    fit_msm, fit_tar_setar, fit_arima, diagnose_arima_order_stability,
    _arima_heavy_tail_distribution, run_new_models, backtest_arima_rolling_origin,
    _msm_expectation, ARIMA_CANDIDATE_PQ, _select_arima_differencing_order,
    _tar_setar_predictive_paths, _msm_conditional_innovation_diagnostics,
    _arima_candidate_specs,
    _msm_expectation_python, _msm_expectation_numba_kernel, _MSM_NUMBA_AVAILABLE,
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


def test_macro_monthly_alignment_lags_cpi_by_one_observation_month():
    import pandas as pd
    from v6.research_models import _macro_monthly_alignment

    dates = pd.to_datetime(
        ["2026-01-01", "2026-02-01", "2026-03-01"], utc=True
    )
    us_cpi = pd.Series([100.0, 101.0, 102.0], index=dates)
    euro_cpi = pd.Series([110.0, 111.0, 112.0], index=dates)
    fx_dates = pd.date_range("2026-01-01", periods=90, freq="D", tz="UTC")
    fx = pd.Series([1.08] * len(fx_dates), index=fx_dates)

    aligned = _macro_monthly_alignment(us_cpi, euro_cpi, fx)
    february = aligned.loc[pd.Timestamp("2026-02-01", tz="UTC")]
    march = aligned.loc[pd.Timestamp("2026-03-01", tz="UTC")]
    assert february["us_cpi"] == 100.0
    assert february["eu_cpi"] == 110.0
    assert march["us_cpi"] == 101.0
    assert march["eu_cpi"] == 111.0


class ResearchModelTests(unittest.TestCase):
    def test_arima_horizons_execute_concurrently_and_keep_requested_order(self):
        from threading import Barrier
        from v6.research_models import backtest_arima_multiple_horizons

        barrier = Barrier(2, timeout=5)

        def fake_backtest(prices, *, horizon_bars, max_origins, min_train):
            barrier.wait()
            return {
                "status": "available",
                "horizon_bars": horizon_bars,
                "requested_origins": max_origins,
                "min_train": min_train,
            }

        with patch("v6.research_models.backtest_arima_rolling_origin", side_effect=fake_backtest):
            result = backtest_arima_multiple_horizons(
                np.array([1.08, 1.081]), horizons_bars=(72, 24),
                max_origins=3, min_train=600,
            )

        self.assertEqual(list(result["results_by_horizon"]), ["72", "24"])
        self.assertEqual(result["results_by_horizon"]["72"]["horizon_bars"], 72)
        self.assertEqual(result["results_by_horizon"]["24"]["horizon_bars"], 24)
        self.assertEqual(result["results_by_horizon"]["24"]["requested_origins"], 3)

    def test_arena_msm_preserves_full_fit_workload(self):
        quick = {"status": "available", "median": 1.08, "diagnostics": {}}
        with patch("v6.research_models.fit_msm", return_value=quick) as fit, \
             patch("v6.research_models.BASE_MODEL_RUNNERS", {"MSM": fit, "ARIMA": lambda p, h: quick}), \
             patch("v6.research_models.fit_macro_fair_value", return_value=quick):
            run_new_models(synthetic_prices(), 72)
        fit.assert_called_once()
        self.assertNotIn("max_iter", fit.call_args.kwargs)
        self.assertNotIn("n_starts", fit.call_args.kwargs)
        self.assertIsNotNone(fit.call_args.kwargs["cancel_event"])

    def test_msm_predictive_moments_match_brute_force_path_enumeration(self):
        from itertools import product
        from v6.research_models import _msm_predictive_moments

        initial = np.array([0.37, 0.63])
        means = np.array([-0.00012, 0.00021])
        variances = np.array([1.7e-7, 8.2e-7])
        transition = np.array([[0.91, 0.09], [0.16, 0.84]])
        horizon = 5

        expected = 0.0
        second_moment = 0.0
        for previous_state in range(2):
            for path in product(range(2), repeat=horizon):
                probability = initial[previous_state] * transition[previous_state, path[0]]
                for step in range(1, horizon):
                    probability *= transition[path[step - 1], path[step]]
                path_mean = float(sum(means[state] for state in path))
                path_variance = float(sum(variances[state] for state in path))
                expected += probability * path_mean
                second_moment += probability * (path_variance + path_mean ** 2)

        reference_variance = second_moment - expected ** 2
        actual_mean, actual_variance = _msm_predictive_moments(
            initial, means, variances, transition, horizon
        )
        self.assertAlmostEqual(actual_mean, expected, places=14)
        self.assertAlmostEqual(actual_variance, reference_variance, places=14)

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

    def test_arena_candidates_run_concurrently_without_a_two_worker_queue(self):
        from threading import Barrier

        gate = Barrier(4)
        def concurrent_model(prices, horizon):
            gate.wait(timeout=3)
            return {"status": "available", "median": 1.08, "diagnostics": {}}

        def macro_runner(*args, **kwargs):
            gate.wait(timeout=3)
            return {"status": "available", "median": 1.08, "diagnostics": {}}

        with patch(
            "v6.research_models.BASE_MODEL_RUNNERS",
            {
                "MSM": concurrent_model,
                "TAR_SETAR": concurrent_model,
                "ARIMA": concurrent_model,
            },
        ), patch(
            "v6.research_models.fit_macro_fair_value",
            side_effect=macro_runner,
        ):
            results = run_new_models(synthetic_prices(), 72)

        self.assertEqual(
            {name: item["status"] for name, item in results.items()},
            {
                "MSM": "available",
                "TAR_SETAR": "available",
                "ARIMA": "available",
                "MACRO_FAIR_VALUE": "available",
            },
        )

    def test_arena_warms_native_dependencies_before_starting_workers(self):
        from threading import Event
        warmed = Event()

        def quick_model(prices, horizon):
            self.assertTrue(warmed.is_set())
            return {"status": "available", "median": float(prices[-1]), "diagnostics": {}}

        with patch("v6.research_models._warm_arena_model_dependencies", side_effect=warmed.set), \
             patch("v6.research_models.BASE_MODEL_RUNNERS", {"ARIMA": quick_model}), \
             patch("v6.research_models.fit_macro_fair_value", return_value={"status": "available", "median": 1.08, "diagnostics": {}}):
            results = run_new_models(synthetic_prices(), 72)

        self.assertEqual(results["ARIMA"]["status"], "available")
        self.assertTrue(warmed.is_set())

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
        with patch("v6.research_models.requests.Session.get") as get:
            response = get.return_value
            response.json.return_value = {
                "observations": [{"date": "2024-01-01", "value": "101"}]
            }
            response.raise_for_status.return_value = None
            with patch("v6.research_models.perf_counter", side_effect=lambda: clock[0]), patch.dict("os.environ", {"FRED_CACHE_TTL_SECONDS": "15"}):
                module._FRED_CACHE["TESTSERIES:1999-01-01"] = (90.0, first)
                cached = module._fred_observations("TESTSERIES", "test-key")
                cached.iloc[0] = 999.0
                self.assertEqual(float(module._FRED_CACHE["TESTSERIES:1999-01-01"][1].iloc[0]), 100.0)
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

    def test_msm_expectation_matches_reference_forward_backward(self):
        returns = np.diff(np.log(synthetic_prices(n=520, seed=29)))
        means = np.array([-0.00002, 0.00003])
        variances = np.array([2.5e-7, 1.8e-6])
        transition = np.array([[0.93, 0.07], [0.11, 0.89]])
        initial = np.array([0.4, 0.6])
        floor = 1e-12
        actual = _msm_expectation(returns, means, variances, transition, initial, floor)
        n = len(returns)
        emission = np.empty((n, 2))
        for state in range(2):
            var = max(float(variances[state]), floor)
            emission[:, state] = -0.5 * (
                np.log(2.0 * np.pi * var) + (returns - means[state]) ** 2 / var
            )
        log_transition = np.log(np.maximum(transition, 1e-300))
        alpha = np.zeros((n, 2))
        scales = np.zeros(n)
        raw = np.log(np.maximum(initial, 1e-300)) + emission[0]
        shift = float(np.max(raw))
        scales[0] = shift + np.log(np.exp(raw - shift).sum())
        alpha[0] = np.exp(raw - scales[0])
        for t in range(1, n):
            raw = np.empty(2)
            for j in range(2):
                terms = np.log(np.maximum(alpha[t - 1], 1e-300)) + log_transition[:, j]
                m = float(np.max(terms))
                raw[j] = m + np.log(np.exp(terms - m).sum()) + emission[t, j]
            shift = float(np.max(raw))
            scales[t] = shift + np.log(np.exp(raw - shift).sum())
            alpha[t] = np.exp(raw - scales[t])
        beta = np.ones((n, 2))
        for t in range(n - 2, -1, -1):
            for i in range(2):
                terms = log_transition[i] + emission[t + 1] + np.log(np.maximum(beta[t + 1], 1e-300))
                m = float(np.max(terms))
                beta[t, i] = np.exp(m + np.log(np.exp(terms - m).sum()) - scales[t + 1])
        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        xi_sum = np.zeros((2, 2))
        for t in range(n - 1):
            xi = alpha[t, :, None] * transition * (np.exp(emission[t + 1]) * beta[t + 1])[None, :]
            xi_sum += xi / max(float(xi.sum()), 1e-300)
        reference = (float(scales.sum()), alpha, gamma, xi_sum)
        self.assertAlmostEqual(actual[0], reference[0], places=8)
        np.testing.assert_allclose(actual[1], reference[1], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(actual[2], reference[2], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(actual[3], reference[3], rtol=1e-9, atol=1e-10)

    def test_arima_candidate_grid_is_bounded_and_explicit(self):
        self.assertEqual(len(ARIMA_CANDIDATE_PQ), 5)
        self.assertEqual(len(set(ARIMA_CANDIDATE_PQ)), 5)
        self.assertIn((1, 1), ARIMA_CANDIDATE_PQ)
        self.assertIn((1, 0), ARIMA_CANDIDATE_PQ)
        level_specs = _arima_candidate_specs(0)
        integrated_specs = _arima_candidate_specs(1)
        self.assertEqual(len(level_specs), 5)
        self.assertTrue(all(spec[3] == "c" for spec in level_specs))
        self.assertEqual(len(integrated_specs), 10)
        self.assertEqual({spec[3] for spec in integrated_specs}, {"n", "t"})

    def test_arima_candidate_grid_includes_random_walk_and_drift_baselines(self):
        integrated = _arima_candidate_specs(1)
        self.assertIn((0, 1, 0, "n"), integrated)
        self.assertIn((0, 1, 0, "t"), integrated)
        self.assertEqual(len(integrated), 10)

    def test_arima_baseline_retries_with_powell_after_nonconvergence(self):
        class FitResult:
            nobs = 200
            params = np.array([0.0001])
            aic = -100.0

            def __init__(self, converged):
                self.mle_retvals = {"converged": converged, "iterations": 2}

        class FakeModel:
            def __init__(self):
                self.calls = []

            def fit(self, **kwargs):
                self.calls.append(kwargs)
                return FitResult(converged=len(self.calls) > 1)

        model = FakeModel()
        fitted, attempts = research_models._fit_arima_baseline_with_retry(model)
        self.assertTrue(fitted.mle_retvals["converged"])
        self.assertEqual([item["optimizer"] for item in attempts], ["lbfgs", "powell"])
        self.assertEqual(model.calls[1]["method_kwargs"]["method"], "powell")
        self.assertEqual(model.calls[1]["method_kwargs"]["maxiter"], 120)
        np.testing.assert_allclose(model.calls[1]["start_params"], np.array([0.0001]))

    def test_arima_baseline_retry_does_not_hide_double_failure(self):
        class FitResult:
            nobs = 200
            params = np.array([0.0001])
            aic = -100.0
            mle_retvals = {"converged": False}

        class FakeModel:
            def fit(self, **kwargs):
                return FitResult()

        with self.assertRaisesRegex(ValueError, "arima_baseline_optimizer_retries_exhausted"):
            research_models._fit_arima_baseline_with_retry(FakeModel())

    def test_arima_differencing_is_selected_before_aicc_order_search(self):
        with (
            patch("statsmodels.tsa.stattools.adfuller", return_value=(0.0, 0.01, 1, 100, {}, 0.0)),
            patch("statsmodels.tsa.stattools.kpss", return_value=(0.0, 0.10, 2, {})),
        ):
            d, diagnostics = _select_arima_differencing_order(np.arange(120, dtype=float))
        self.assertEqual(d, 0)
        self.assertTrue(diagnostics["level_stationarity_supported"])

        with (
            patch("statsmodels.tsa.stattools.adfuller", return_value=(0.0, 0.40, 1, 100, {}, 0.0)),
            patch("statsmodels.tsa.stattools.kpss", return_value=(0.2, 0.01, 2, {})),
        ):
            d, diagnostics = _select_arima_differencing_order(np.arange(120, dtype=float))
        self.assertEqual(d, 1)
        self.assertFalse(diagnostics["level_stationarity_supported"])

    def test_msm_tail_diagnostics_detect_heavy_tails_and_abrupt_moves(self):
        from v6.research_models import _return_tail_diagnostics
        rng = np.random.default_rng(441)
        gaussian = rng.normal(0.0, 1.0, 20000)
        heavy = rng.standard_t(df=3, size=20000)
        gaussian_stats = _return_tail_diagnostics(gaussian)
        heavy_stats = _return_tail_diagnostics(heavy)
        self.assertGreater(heavy_stats["excess_kurtosis"], gaussian_stats["excess_kurtosis"])
        self.assertGreater(
            heavy_stats["exceedance_rate_over_3sigma"],
            gaussian_stats["exceedance_rate_over_3sigma"],
        )
        shock = gaussian.copy()
        shock[-1] = 12.0
        shock_stats = _return_tail_diagnostics(shock)
        self.assertGreater(shock_stats["maximum_absolute_return_in_sigma"], 8.0)
        self.assertGreater(shock_stats["exceedance_rate_over_5sigma"], 0.0)

    def test_msm_tail_diagnostics_reject_degenerate_or_short_samples(self):
        from v6.research_models import _return_tail_diagnostics
        with self.assertRaisesRegex(ValueError, "tail_diagnostics_insufficient_returns"):
            _return_tail_diagnostics(np.arange(10, dtype=float))
        with self.assertRaisesRegex(ValueError, "tail_diagnostics_zero_variance"):
            _return_tail_diagnostics(np.ones(30, dtype=float))

    def test_msm_returns_valid_distribution(self):
        result = fit_msm(synthetic_prices(), 24)
        self.assertEqual(result["status"], "available")
        self.assertGreater(result["median"], 0)
        self.assertAlmostEqual(result["probability_up"] + result["probability_down"], 1.0, places=6)
        self.assertEqual(len(result["diagnostics"]["states"]), 2)
        diagnostics = result["diagnostics"]
        self.assertEqual(
            diagnostics["expectation_backend"],
            "numba_nopython" if research_models._MSM_NUMBA_AVAILABLE else "python_reference_fallback",
        )
        self.assertGreater(diagnostics["expectation_evaluations"], 0)
        self.assertGreater(diagnostics["expectation_seconds"], 0.0)
        self.assertGreater(diagnostics["fit_seconds"], diagnostics["expectation_seconds"])
        self.assertEqual(diagnostics["estimation_return_observations"], 899)

    def test_msm_numba_expectation_matches_python_reference_on_full_window(self):
        if not _MSM_NUMBA_AVAILABLE:
            self.skipTest("Numba is not installed in this environment")
        returns = np.diff(np.log(synthetic_prices(n=2501, seed=314)))
        means = np.array([-0.00002, 0.00003])
        variances = np.array([2.5e-7, 1.8e-6])
        transition = np.array([[0.93, 0.07], [0.11, 0.89]])
        initial = np.array([0.4, 0.6])
        floor = 1e-12

        accelerated = _msm_expectation(
            returns, means, variances, transition, initial, floor
        )
        reference = _msm_expectation_python(
            returns, means, variances, transition, initial, floor
        )

        self.assertAlmostEqual(accelerated[0], reference[0], places=8)
        np.testing.assert_allclose(accelerated[1], reference[1], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(accelerated[2], reference[2], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(accelerated[3], reference[3], rtol=1e-9, atol=1e-10)
        self.assertTrue(_msm_expectation_numba_kernel.nopython_signatures)

    def test_tar_recursive_paths_match_independent_two_step_enumeration(self):
        # Exact finite-support reference enumerates all residual paths.
        threshold = 0.0
        fits = [
            (np.array([0.0, 0.0]), np.array([-0.2, 0.0, 0.2]), 0.08),
            (np.array([0.0, 0.0]), np.array([-0.4, 0.0, 0.4]), 0.32),
        ]
        current = 0.1
        paths = []
        for first_residual in fits[1][1]:
            first = first_residual
            first_regime = 0 if first <= threshold else 1
            for second_residual in fits[first_regime][1]:
                second = second_residual
                paths.append(first + second)
        reference = np.asarray(paths, dtype=float)
        actual = _tar_setar_predictive_paths(
            current, threshold, fits, 2, simulation_count=200000, random_seed=17
        )
        self.assertAlmostEqual(float(actual.mean()), float(reference.mean()), delta=0.004)
        self.assertAlmostEqual(float(actual.var()), float(reference.var()), delta=0.008)
        self.assertGreater(float(actual.var()), 0.0)

    def test_tar_simulation_rejects_invalid_horizon_and_distribution(self):
        fits = [
            (np.array([0.0, 0.0]), np.array([-0.1, 0.1, 0.0]), 0.02),
            (np.array([0.0, 0.0]), np.array([-0.2, 0.2, 0.0]), 0.08),
        ]
        with self.assertRaisesRegex(ValueError, "tar_invalid_horizon"):
            _tar_setar_predictive_paths(0.1, 0.0, fits, 0)
        invalid = [(np.array([np.nan, 0.0]), np.array([-0.1, 0.1, 0.0]), 0.02), fits[1]]
        with self.assertRaisesRegex(ValueError, "tar_invalid_regime_distribution"):
            _tar_setar_predictive_paths(0.1, 0.0, invalid, 2)

    def test_tar_forecast_reports_recursive_uncertainty_diagnostics(self):
        result = fit_tar_setar(synthetic_prices(), 24, simulation_count=5000, random_seed=31)
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["predictive_distribution_method"],
                         "recursive_regime_conditioned_empirical_residual_bootstrap")
        self.assertEqual(diagnostics["simulation_paths"], 5000)
        self.assertFalse(diagnostics["parameter_uncertainty_included"])
        self.assertTrue(0.0 <= result["probability_up"] <= 1.0)
        self.assertTrue(0.0 <= result["probability_down"] <= 1.0)
        self.assertLess(result["interval_90"]["lower"], result["interval_50"]["lower"])
        self.assertLess(result["interval_50"]["lower"], result["median"])
        self.assertLess(result["median"], result["interval_50"]["upper"])
        self.assertLess(result["interval_50"]["upper"], result["interval_90"]["upper"])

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
        self.assertEqual(
            diagnostics["candidate_orders_searched"],
            len(_arima_candidate_specs(diagnostics["order"][1])),
        )
        self.assertEqual(len({order[1] for order in diagnostics["candidate_orders"]}), 1)
        self.assertIn("differencing_selection", diagnostics)
        self.assertEqual(diagnostics["candidate_orders_searched"], len(diagnostics["candidate_orders"]))
        self.assertEqual(diagnostics["candidate_search_profile"], "bounded_aicc_grid_with_random_walk_baseline_and_optimizer_retry_v5")
        self.assertEqual(diagnostics["candidate_maxiter"], 40)
        self.assertEqual(diagnostics["input_price_scale"], 10000.0)
        self.assertEqual(diagnostics["input_price_scale_units"], "log_price_basis_points")
        self.assertEqual(diagnostics["runtime_versions"]["statsmodels"], "0.14.6")
        self.assertIn("python", diagnostics["runtime_versions"])
        self.assertIn("scipy", diagnostics["runtime_versions"])
        self.assertEqual(len(diagnostics["candidate_fit_summaries"]), diagnostics["candidate_orders_searched"])
        if diagnostics["order"][1] == 1:
            self.assertIn(diagnostics["selected_trend"], {"n", "t"})
            self.assertEqual(diagnostics["drift_candidate_count"], 5)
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


    def test_msm_rolling_backtest_uses_non_overlapping_origins_and_random_walk(self):
        from v6.research_models import backtest_msm_rolling_origin
        prices = synthetic_prices(n=900, seed=31)
        def fake_fit(train, horizon, random_seed=2026):
            spot = float(train[-1])
            return {
                "status": "available",
                "median": spot * 1.0002,
                "interval_90": {"lower": spot * 0.995, "upper": spot * 1.005},
                "diagnostics": {
                    "states": [
                        {"volatility_log_per_bar": 0.0004, "long_run_occupancy": 0.8},
                        {"volatility_log_per_bar": 0.0012, "long_run_occupancy": 0.2},
                    ],
                    "transition_matrix": [[0.96, 0.04], [0.12, 0.88]],
                    "log_likelihood": 120.0,
                    "iterations": 300,
                    "successful_initializations": 8,
                },
            }
        with patch("v6.research_models.fit_msm", side_effect=fake_fit) as fit:
            result = backtest_msm_rolling_origin(
                prices, horizon_bars=24, max_origins=3, min_train=600
            )
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["successful_origins"], 3)
        self.assertTrue(result["origins_non_overlapping"])
        self.assertEqual(fit.call_count, 3)
        self.assertEqual(result["workload"]["fit_iterations"], 300)
        self.assertEqual(result["workload"]["initialization_starts"], 8)
        self.assertEqual(result["workload"]["simulation_paths_per_origin"], 20000)
        self.assertEqual(result["runtime"]["backends"], ["unknown"])
        self.assertGreaterEqual(result["runtime"]["total_fit_seconds"], 0.0)
        self.assertEqual(len(result["observations"]), 3)
        self.assertTrue(all(row["fit_runtime_seconds"] >= 0.0 for row in result["observations"]))
        self.assertAlmostEqual(
            result["regime_stability"]["high_to_low_volatility_ratio"]["mean"], 3.0
        )
        self.assertIn("msm_mae_skill_vs_random_walk", result)
        self.assertEqual(
            result["regime_stability"]["high_regime_persistence"]["mean"], 0.88
        )


    def test_arima_rolling_backtest_uses_non_overlapping_origins_and_baseline(self):
        prices = synthetic_prices(n=1000)
        def fake_arima(train, horizon):
            spot = float(train[-1])
            return {
                "status": "available",
                "median": spot * 1.001,
                "interval_50": {"lower": spot * 0.995, "upper": spot * 1.005},
                "interval_90": {"lower": spot * 0.99, "upper": spot * 1.01},
                "probability_up": 0.6,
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
        # The zero-drift random walk is a price baseline, not a directional call.
        self.assertIsNone(result["random_walk_baseline"]["directional_accuracy"])
        self.assertEqual(result["arima"]["interval_90_coverage"], 1.0)
        self.assertEqual(result["arima"]["interval_50_coverage"], 1.0)
        expected_brier = float(np.mean([
            (0.6 - float(row["arima_realized_up"])) ** 2
            for row in result["observations"]
        ]))
        self.assertAlmostEqual(result["arima"]["brier_score"], expected_brier, places=6)
        self.assertGreater(result["arima"]["log_loss"], 0.0)
        self.assertGreater(result["arima"]["interval_90_mean_width_pips"], 0.0)
        self.assertIn("brier_skill_vs_50pct", result["arima"])

    def test_arima_multi_horizon_backtest_runs_independent_horizon_evaluations(self):
        from v6.research_models import backtest_arima_multiple_horizons
        prices = synthetic_prices(n=1200)
        def fake_backtest(values, horizon_bars, *, max_origins, min_train):
            return {
                "status": "available",
                "horizon_bars": horizon_bars,
                "successful_origins": max_origins,
            }
        with patch("v6.research_models.backtest_arima_rolling_origin", side_effect=fake_backtest) as runner:
            result = backtest_arima_multiple_horizons(
                prices, horizons_bars=(24, 72, 168), max_origins=4
            )
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["horizons_bars"], [24, 72, 168])
        self.assertEqual(runner.call_count, 3)
        self.assertEqual(
            [result["results_by_horizon"][str(h)]["horizon_bars"] for h in (24, 72, 168)],
            [24, 72, 168],
        )

    def test_arima_multi_horizon_backtest_rejects_excessive_or_empty_horizons(self):
        from v6.research_models import backtest_arima_multiple_horizons
        with self.assertRaisesRegex(ValueError, "invalid_horizons"):
            backtest_arima_multiple_horizons(synthetic_prices(), horizons_bars=())
        with self.assertRaisesRegex(ValueError, "invalid_horizons"):
            backtest_arima_multiple_horizons(synthetic_prices(), horizons_bars=(1, 2, 3, 4, 5))

    def test_v6_arima_backtest_route_uses_h1_closes_and_returns_source_quality(self):
        import pandas as pd
        from v6_app import arima_backtest
        frame = pd.DataFrame(
            {"close": np.linspace(1.07, 1.09, 800)},
            index=pd.date_range("2025-01-01", periods=800, freq="h", tz="UTC"),
        )
        quality = {"ready": True, "candle_count": 800, "source": "test research feed"}
        expected = {"status": "available", "horizons_bars": [24, 72]}
        with patch("v6.market_data.fetch_timeframe", return_value=(frame, {"source": "test research feed", "quality": quality, "retrieved_at_utc": "2026-12-20T00:00:00Z"})), \
             patch("v6.research_models.backtest_arima_multiple_horizons", return_value=expected) as backtest:
            result = arima_backtest(horizons="24,72", max_origins=3)
        self.assertEqual(result["source"], "test research feed")
        self.assertEqual(result["data_quality"], quality)
        self.assertEqual(result["available_candles"], 800)
        self.assertEqual(result["result"], expected)
        backtest.assert_called_once()
        np.testing.assert_allclose(
            backtest.call_args.args[0], frame["close"].to_numpy(dtype=float)
        )

    def test_v6_arima_backtest_route_rejects_invalid_horizons(self):
        from fastapi import HTTPException
        from v6_app import arima_backtest
        with self.assertRaises(HTTPException) as raised:
            arima_backtest(horizons="24,not-a-number", max_origins=3)
        self.assertEqual(raised.exception.status_code, 400)

    def test_arima_expensive_order_stability_is_opt_in(self):
        prices = synthetic_prices()
        result = diagnose_arima_order_stability(prices, (1, 0, 1))
        self.assertEqual(result["diagnostic_fits"], 34)
        self.assertEqual(len(result["order_stability_windows"]), 2)


if __name__ == "__main__":
    unittest.main()


def test_msm_conditional_innovations_use_prior_filtered_state_and_transition():
    returns = np.zeros(30, dtype=float)
    returns[1] = 1.0
    alpha = np.tile(np.array([0.7, 0.3]), (len(returns), 1))
    means = np.array([0.0, 0.0])
    variances = np.array([1.0, 4.0])
    transition = np.array([[0.9, 0.1], [0.2, 0.8]])
    result = _msm_conditional_innovation_diagnostics(
        returns, alpha, means, variances, transition
    )
    predicted_state_probability = np.array([0.7, 0.3]) @ transition
    expected_variance = predicted_state_probability @ variances
    expected_first_innovation = 1.0 / np.sqrt(expected_variance)
    assert result["observations"] == len(returns) - 1
    assert np.isclose(result["standardized_innovation_mean"], expected_first_innovation / (len(returns) - 1))
    assert result["method"].startswith("one_step_ahead_filtered_state_probabilities")
    assert set(result["autocorrelation"]).issubset({"1", "2", "5", "10"})


def test_msm_conditional_innovation_diagnostics_reject_invalid_filter_probabilities():
    returns = np.zeros(30, dtype=float)
    alpha = np.tile(np.array([0.7, 0.3]), (len(returns), 1))
    alpha[4] = [0.8, 0.8]
    with np.testing.assert_raises_regex(ValueError, "invalid_probabilities_or_parameters"):
        _msm_conditional_innovation_diagnostics(
            returns, alpha, [0.0, 0.0], [1.0, 2.0], [[0.9, 0.1], [0.2, 0.8]]
        )
