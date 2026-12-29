import unittest
import numpy as np
import pandas as pd

from v6.mathematical_benchmarks import (
    _ewma_one_bar_variance, _ewma_horizon_variance, _har_rv_forecast, _garch_t_forecast,
    _validate_h1_timestamps, _past_only_volatility_regime, _laplace_smoothed_prevalence,
    EWMA_LAMBDA, DAILY_EWMA_LAMBDA, H1_BARS_PER_ACTIVE_DAY,
    _moving_block_bootstrap_improvement, _metric_row, _skill_report, _wilson_lower_bound,
    _probability_skill_comparison,
    evaluate_mathematical_benchmarks,
)


class MathematicalBenchmarkTests(unittest.TestCase):
    def test_hourly_ewma_decay_preserves_daily_riskmetrics_half_life(self):
        self.assertAlmostEqual(
            EWMA_LAMBDA ** H1_BARS_PER_ACTIVE_DAY,
            DAILY_EWMA_LAMBDA,
            places=12,
        )
        self.assertGreater(EWMA_LAMBDA, DAILY_EWMA_LAMBDA)
        half_life = np.log(0.5) / np.log(EWMA_LAMBDA)
        daily_half_life = np.log(0.5) / np.log(DAILY_EWMA_LAMBDA)
        self.assertAlmostEqual(
            half_life / H1_BARS_PER_ACTIVE_DAY,
            daily_half_life,
            places=10,
        )

    def test_volatility_regime_uses_only_past_training_returns(self):
        rng = np.random.default_rng(101)
        returns = rng.normal(0.0, 0.0005, 500)
        result = _past_only_volatility_regime(returns)
        changed_after_origin = np.r_[returns, rng.normal(0.0, 0.02, 100)]
        same_at_origin = _past_only_volatility_regime(changed_after_origin[:len(returns)])
        self.assertEqual(result["label"], same_at_origin["label"])
        self.assertEqual(result["current_trailing_realized_variance"], same_at_origin["current_trailing_realized_variance"])
        self.assertFalse(result["uses_future_observations"])

    def test_laplace_prevalence_smoothing_prevents_extreme_small_sample_probabilities(self):
        too_short = _laplace_smoothed_prevalence([1, 1, 1, 1])
        all_up = _laplace_smoothed_prevalence([1, 1, 1, 1, 1])
        all_down = _laplace_smoothed_prevalence([0, 0, 0, 0, 0])
        balanced = _laplace_smoothed_prevalence([1, 0] * 15)
        self.assertEqual(too_short["probability_up"], 0.5)
        self.assertEqual(too_short["status"], "insufficient_history_fallback")
        self.assertAlmostEqual(all_up["probability_up"], 6.0 / 7.0)
        self.assertAlmostEqual(all_down["probability_up"], 1.0 / 7.0)
        self.assertAlmostEqual(balanced["probability_up"], 0.5)
        self.assertLess(all_up["probability_up"], 1.0)
        self.assertGreater(all_down["probability_up"], 0.0)

    def test_ewma_horizon_variance_accounts_for_expected_mean_reversion(self):
        returns = np.r_[np.full(450, 0.0002), np.full(50, 0.0015)]
        result = _ewma_horizon_variance(returns, horizon_bars=72)
        self.assertGreater(result["one_bar_variance"], result["long_run_variance"])
        self.assertLess(result["horizon_variance"], 72 * result["one_bar_variance"])
        self.assertGreater(result["horizon_variance"], 72 * result["long_run_variance"])

    def test_ewma_horizon_variance_is_causal(self):
        rng = np.random.default_rng(109)
        returns = rng.normal(0.0, 0.0006, 700)
        first = _ewma_horizon_variance(returns[:500], horizon_bars=72)
        changed_future = returns.copy()
        changed_future[500:] *= 20.0
        replay = _ewma_horizon_variance(changed_future[:500], horizon_bars=72)
        self.assertAlmostEqual(first["horizon_variance"], replay["horizon_variance"])

    def test_timestamp_validator_accepts_verified_christmas_early_close(self):
        index = pd.DatetimeIndex(["2026-12-24T21:00:00Z", "2026-12-27T22:00:00Z", "2026-12-27T23:00:00Z"])
        quality = _validate_h1_timestamps(index)
        self.assertEqual(quality["recognised_holiday_session_gap_count"], 1)
        self.assertEqual(quality["weekend_session_gap_count"], 0)

    def test_timestamp_validator_rejects_arbitrary_thursday_73_hour_gap(self):
        index = pd.DatetimeIndex(["2026-06-25T21:00:00Z", "2026-06-28T22:00:00Z"])
        with self.assertRaisesRegex(ValueError, "unexplained_h1_timestamp_gaps"):
            _validate_h1_timestamps(index)

    def test_ewma_variance_is_causal_and_positive(self):
        rng = np.random.default_rng(10)
        returns = rng.normal(0.0, 0.001, 500)
        first = _ewma_one_bar_variance(returns[:400])
        changed_future = returns.copy()
        changed_future[400:] *= 100.0
        self.assertAlmostEqual(first, _ewma_one_bar_variance(changed_future[:400]))
        self.assertGreater(first, 0.0)

    def test_har_rv_forecast_is_finite_and_uses_only_past_blocks(self):
        rng = np.random.default_rng(11)
        returns = rng.normal(0.0, 0.0007, 24 * 70)
        fit = _har_rv_forecast(returns)
        self.assertGreater(fit["variance"], 0.0)
        self.assertTrue(np.isfinite(fit["variance"]))
        self.assertEqual(len(fit["block_forecasts"]), 3)
        self.assertFalse(fit["uses_future_observations"])

    def test_neutral_half_probability_is_not_counted_as_a_bullish_directional_call(self):
        rows = []
        for i in range(30):
            rows.append({
                "actual_return": 0.001 if i % 2 else -0.001,
                "actual_up": int(i % 2 == 1),
                "mean": 0.0,
                "variance": 1e-5,
                "probability_up": 0.5,
                "realized_variance": 1e-5,
                "quantiles": {
                    "q05": -0.005, "q25": -0.002, "q50": 0.0,
                    "q75": 0.002, "q95": 0.005,
                },
            })
        result = _metric_row(rows)
        self.assertIsNone(result["directional_accuracy"])
        self.assertEqual(result["directional_call_count"], 0)
        self.assertEqual(result["directional_tie_count"], 30)
        self.assertEqual(result["directional_coverage"], 0.0)
        self.assertAlmostEqual(result["brier_score"], 0.25)

    def test_wilson_coverage_bound_accounts_for_sample_size(self):
        self.assertGreater(
            _wilson_lower_bound(27, 30),
            0.70,
        )
        self.assertLess(
            _wilson_lower_bound(24, 30),
            0.70,
        )
        self.assertIsNone(_wilson_lower_bound(0, 0))

    def test_moving_block_bootstrap_refuses_small_samples(self):
        result = _moving_block_bootstrap_improvement(np.ones(8), np.zeros(8))
        self.assertEqual(result["status"], "insufficient_independent_origins")
        self.assertIsNone(result["lower_95"])

    def test_moving_block_bootstrap_detects_paired_improvement(self):
        result = _moving_block_bootstrap_improvement(
            np.ones(40), np.zeros(40), replicates=300,
        )
        self.assertEqual(result["status"], "estimated")
        self.assertGreater(result["lower_95"], 0.0)
        self.assertEqual(result["n"], 40)

    def test_probability_skill_comparison_beats_prevalence_but_keeps_lockbox_unreleased(self):
        reference, candidate = [], []
        for i in range(500):
            outcome = int(i % 2 == 1)
            base = {
                "origin": str(i),
                "origin_position": i * 6,
                "actual_up": outcome,
                "probability_up": 0.65 if outcome else 0.35,
            }
            reference.append(dict(base))
            candidate.append({**base, "probability_up": 0.85 if outcome else 0.15})
        result = _probability_skill_comparison(candidate, reference)
        self.assertEqual(result["n_common_origins"], 500)
        self.assertGreater(result["development_brier_skill"], 0.0)
        self.assertGreaterEqual(result["positive_brier_skill_fold_count"], 2)
        self.assertTrue(result["robust_positive_bootstrap_all_block_lengths"])
        self.assertTrue(result["development_gate_passed"])
        self.assertEqual(result["final_holdout"]["status"], "not_released")
        self.assertFalse(result["promotion_gate_passed"])

    def test_probability_skill_comparison_can_confirm_after_explicit_holdout_release(self):
        reference, candidate = [], []
        for i in range(500):
            outcome = int(i % 2 == 1)
            base = {
                "origin": str(i),
                "origin_position": i * 6,
                "actual_up": outcome,
                "probability_up": 0.65 if outcome else 0.35,
            }
            reference.append(dict(base))
            candidate.append({**base, "probability_up": 0.85 if outcome else 0.15})
        result = _probability_skill_comparison(
            candidate, reference, include_final_holdout=True,
        )
        self.assertTrue(result["development_gate_passed"])
        self.assertEqual(result["final_holdout"]["status"], "released_confirmatory_only")
        self.assertGreater(result["final_holdout"]["brier_skill"], 0.0)
        self.assertTrue(result["final_holdout"]["log_loss_not_worse"])
        self.assertTrue(result["promotion_gate_passed"])


    def test_probability_skill_comparison_rejects_sparse_forecast_coverage(self):
        reference, candidate = [], []
        for i in range(500):
            y = int(i % 2 == 1)
            reference.append({
                "origin": str(i), "origin_position": i * 6,
                "actual_up": y, "probability_up": 0.65 if y else 0.35,
            })
            if i % 10 != 0:
                candidate.append({
                    "origin": str(i), "origin_position": i * 6,
                    "actual_up": y, "probability_up": 0.90 if y else 0.10,
                })
        result = _probability_skill_comparison(
            candidate, reference, include_final_holdout=True,
        )
        self.assertAlmostEqual(result["forecast_availability_rate"], 0.90)
        self.assertFalse(result["forecast_coverage_gate_passed"])
        self.assertFalse(result["development_gate_passed"])
        self.assertFalse(result["promotion_gate_passed"])

    def test_probability_skill_comparison_refuses_mismatched_origin_samples(self):
        reference = [{"origin": "a", "actual_up": 1, "probability_up": 0.6}]
        candidate = [{"origin": "b", "actual_up": 1, "probability_up": 0.9}]
        result = _probability_skill_comparison(candidate, reference)
        self.assertEqual(result["status"], "no_common_origins")
        self.assertEqual(result["n_common_origins"], 0)

    def test_skill_report_rejects_sparse_candidate_forecasts(self):
        baseline, candidate = [], []
        for i in range(500):
            y = int(i % 2 == 1)
            base = {
                "origin": str(i), "origin_position": i * 6,
                "actual_return": 0.001 if y else -0.001,
                "actual_up": y, "realized_variance": 1e-5,
                "mean": 0.0, "variance": 1e-5,
                "probability_up": 0.65 if y else 0.35,
                "quantiles": {"q05": -0.005, "q25": -0.002, "q50": 0.0, "q75": 0.002, "q95": 0.005},
            }
            baseline.append(dict(base))
            if i % 10 != 0:
                candidate.append({
                    **base,
                    "probability_up": 0.90 if y else 0.10,
                    "mean": base["actual_return"] * 0.5,
                })
        result = _skill_report(
            candidate, baseline, include_final_holdout=True,
        )
        self.assertAlmostEqual(result["forecast_availability_rate"], 0.90)
        self.assertFalse(result["forecast_coverage_gate_passed"])
        self.assertFalse(result["directional_development_gate_passed"])
        self.assertFalse(result["promotion_eligible"])

    def test_skill_report_intersects_identical_origin_timestamps_and_refuses_small_sample_promotion(self):
        base, candidate = [], []
        for i in range(40):
            row = {
                "origin": str(i),
                "actual_return": 0.001 if i % 2 else -0.001,
                "actual_up": int(i % 2 == 1),
                "realized_variance": 1e-5,
                "mean": 0.0,
                "variance": 1e-5,
                "probability_up": 0.5,
                "quantiles": {"q05": -0.005, "q25": -0.002, "q50": 0.0, "q75": 0.002, "q95": 0.005},
            }
            base.append(dict(row))
            changed = dict(row)
            changed["probability_up"] = 0.9 if i % 2 else 0.1
            changed["mean"] = changed["actual_return"] * 0.5
            candidate.append(changed)
        candidate = candidate[:-3] + [
            {**row, "origin": f"candidate_only_{i}"}
            for i, row in enumerate(candidate[-3:])
        ]
        result = _skill_report(candidate, base)
        self.assertEqual(result["n_common_origins"], 37)
        self.assertLess(result["development_n_origins"], 100)
        self.assertEqual(result["final_holdout"]["status"], "not_released")
        self.assertFalse(result["promotion_eligible"])

    def test_skill_report_allows_promotion_only_after_large_development_and_holdout_confirmation(self):
        baseline, candidate = [], []
        for i in range(500):
            actual = 0.001 if i % 2 else -0.001
            row = {
                "origin": str(i),
                "origin_position": i * 6,
                "actual_return": actual,
                "actual_up": int(actual > 0.0),
                "realized_variance": 1e-5,
                "mean": 0.0,
                "variance": 1e-5,
                "probability_up": 0.65 if actual > 0 else 0.35,
                "quantiles": {
                    "q05": -0.005, "q25": -0.002, "q50": 0.0,
                    "q75": 0.002, "q95": 0.005,
                },
            }
            better = dict(row)
            better["probability_up"] = 0.85 if actual > 0 else 0.15
            better["mean"] = actual * 0.5
            baseline.append(dict(row))
            candidate.append(better)
        result = _skill_report(candidate, baseline, include_final_holdout=True)
        self.assertEqual(result["development_n_origins"], 400)
        self.assertTrue(
            result["directional_development_gate_passed"],
            msg=str(result["gate_components"]),
        )
        self.assertEqual(result["final_holdout"]["status"], "released_confirmatory_only")
        self.assertGreater(result["final_holdout"]["skill_vs_zero_return"]["brier_skill"], 0.0)
        self.assertTrue(result["promotion_eligible"])


    def test_variance_only_small_sample_does_not_pass_variance_gate(self):
        baseline, candidate = [], []
        rng = np.random.default_rng(81)
        for i in range(40):
            actual = 0.001 if i % 2 else -0.001
            rv = 1.0e-5 * (0.8 + 0.4 * rng.random())
            base = {
                "origin": str(i),
                "actual_return": actual,
                "actual_up": int(actual > 0.0),
                "realized_variance": rv,
                "mean": 0.0,
                "variance": 2.0 * rv,
                "probability_up": 0.5,
                "quantiles": {
                    "q05": -0.009, "q25": -0.004, "q50": 0.0,
                    "q75": 0.004, "q95": 0.009,
                },
            }
            better = dict(base)
            better["variance"] = rv
            better["quantiles"] = {
                "q05": -0.003, "q25": -0.0015, "q50": 0.0,
                "q75": 0.0015, "q95": 0.003,
            }
            baseline.append(base)
            candidate.append(better)
        result = _skill_report(candidate, baseline)
        self.assertFalse(result["directional_development_gate_passed"])
        self.assertFalse(result["variance_distribution_development_gate_passed"])
        self.assertGreaterEqual(
            result["candidate"]["interval_90_coverage_wilson_lower_95"],
            0.70,
        )
        self.assertFalse(result["promotion_eligible"])
        self.assertEqual(result["final_holdout"]["status"], "not_released")
        self.assertLess(result["development_n_origins"], 100)

    def test_directional_promotion_requires_rmse_and_log_loss_non_degradation(self):
        baseline, candidate = [], []
        for i in range(40):
            actual = 0.001 if i % 2 else -0.001
            row = {
                "origin": str(i),
                "actual_return": actual,
                "actual_up": int(actual > 0.0),
                "realized_variance": 1e-5,
                "mean": 0.0,
                "variance": 1e-5,
                "probability_up": 0.5,
                "quantiles": {
                    "q05": -0.005, "q25": -0.002, "q50": 0.0,
                    "q75": 0.002, "q95": 0.005,
                },
            }
            baseline.append(dict(row))
            better_probability_but_bad_mean = dict(row)
            better_probability_but_bad_mean["probability_up"] = 0.9 if actual > 0 else 0.1
            better_probability_but_bad_mean["mean"] = -actual
            candidate.append(better_probability_but_bad_mean)
        result = _skill_report(candidate, baseline)
        self.assertFalse(result["directional_development_gate_passed"])
        self.assertFalse(result["promotion_eligible"])
        self.assertIn("directional_model", result["promotion_policy"])

    def test_full_research_benchmark_scores_candidates_against_zero_return(self):
        rng = np.random.default_rng(72)
        n = 2500
        returns = rng.normal(0.0, 0.00055, n - 1)
        for start in (800, 1600):
            returns[start:start + 120] *= 2.8
        close = 1.08 * np.exp(np.r_[0.0, np.cumsum(returns)])
        index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
        frame = pd.DataFrame({"close": close}, index=index)
        result = evaluate_mathematical_benchmarks(
            frame, minimum_training_candles=1200,
            max_origins=8, include_garch=False,
        )
        self.assertEqual(result["status"], "research_evaluated")
        self.assertEqual(result["zero_return_baseline"]["model"], "ZERO_RETURN_EWMA")
        self.assertGreater(result["origin_count_available"], 0)
        self.assertIn("SHRUNK_DRIFT_EWMA", result["models"])
        self.assertIn("HAR_RV_ZERO_DRIFT", result["models"])
        self.assertIn("PAST_PREVALENCE", result["models"])
        self.assertIn("historical_prevalence_baseline", result)
        self.assertIn("versus_historical_prevalence", result["models"]["SHRUNK_DRIFT_EWMA"])
        self.assertIn("qlike", result["zero_return_baseline"]["metrics"])
        self.assertEqual(result["origins"]["origin_step_bars"], 6)
        self.assertFalse(result["origins"]["final_holdout_released"])
        self.assertEqual(
            result["models"]["SHRUNK_DRIFT_EWMA"]["versus_zero_return_ewma"]["final_holdout"]["status"],
            "not_released",
        )
        self.assertFalse(result["automatic_promotion"])
        self.assertFalse(result["trading_enabled"])

    def test_student_t_garch_and_gjr_forecasts_pass_stationarity_and_distribution_checks(self):
        try:
            import arch  # noqa: F401
        except ImportError:
            self.skipTest("arch dependency unavailable")
        rng = np.random.default_rng(1234)
        returns = np.empty(1200, dtype=float)
        variance = 0.0006 ** 2
        omega = 0.04 * 0.0006 ** 2
        alpha, beta = 0.08, 0.88
        for i in range(len(returns)):
            shock = rng.standard_t(7) / np.sqrt(7.0 / 5.0)
            returns[i] = np.sqrt(variance) * shock
            variance = omega + alpha * returns[i] ** 2 + beta * variance
        for gjr, egarch in ((False, False), (True, False), (False, True)):
            result = _garch_t_forecast(
                returns, horizon_bars=72, gjr=gjr, egarch=egarch,
                simulations=500, seed=20261229,
            )
            self.assertGreater(result["variance"], 0.0)
            self.assertGreater(result["degrees_of_freedom"], 2.05)
            self.assertLess(result["stationarity_measure"], 0.999)
            self.assertEqual(result["convergence_flag"], 0)
            self.assertIn("q05", result["quantiles"])
            self.assertIn("q95", result["quantiles"])
            self.assertTrue(np.isfinite(result["probability_up"]))
            residual_diagnostics = result["residual_diagnostics"]
            self.assertGreater(residual_diagnostics["initial_arch_lm_pvalue"], -1.0)
            self.assertLessEqual(residual_diagnostics["initial_arch_lm_pvalue"], 1.0)
            self.assertGreater(residual_diagnostics["standardized_residual_ljung_box_pvalue"], -1.0)
            self.assertLessEqual(residual_diagnostics["standardized_residual_ljung_box_pvalue"], 1.0)
            self.assertGreaterEqual(residual_diagnostics["pre_fit_return_ljung_box_pvalue"], 0.0)
            self.assertLessEqual(residual_diagnostics["pre_fit_return_ljung_box_pvalue"], 1.0)
            self.assertIn(
                residual_diagnostics["adequacy_status"],
                {"residual_diagnostics_flagged", "no_5pct_residual_diagnostic_rejection"},
            )

    def test_directional_promotion_must_beat_historical_prevalence_separately_from_zero_return(self):
        baseline, candidate = [], []
        prevalence, candidate_prevalence = [], []
        for i in range(500):
            y = int(i % 2 == 1)
            base = {
                "origin": str(i), "origin_position": i * 6,
                "actual_up": y, "probability_up": 0.5,
            }
            baseline.append(dict(base))
            candidate.append({**base, "probability_up": 0.65 if y else 0.35})
            # A separate prevalence reference is deliberately better than the candidate.
            prevalence.append({**base, "probability_up": 0.90 if y else 0.10})
            candidate_prevalence.append({**base, "probability_up": 0.65 if y else 0.35})
        zero_check = _skill_report(
            [
                {
                    **row, "actual_return": 0.001 if row["actual_up"] else -0.001,
                    "mean": 0.0, "variance": 1e-5, "realized_variance": 1e-5,
                    "quantiles": {"q05":-0.005,"q25":-0.002,"q50":0.0,"q75":0.002,"q95":0.005},
                } for row in candidate
            ],
            [
                {
                    **row, "actual_return": 0.001 if row["actual_up"] else -0.001,
                    "mean": 0.0, "variance": 1e-5, "realized_variance": 1e-5,
                    "quantiles": {"q05":-0.005,"q25":-0.002,"q50":0.0,"q75":0.002,"q95":0.005},
                } for row in baseline
            ],
            include_final_holdout=True,
        )
        self.assertTrue(zero_check["directional_promotion_eligible"])
        prevalence_comparison = _probability_skill_comparison(
            candidate_prevalence, prevalence, include_final_holdout=True,
        )
        self.assertFalse(prevalence_comparison["promotion_gate_passed"])

    def test_garch_family_is_opt_in_and_origin_limited_by_default(self):
        import inspect
        signature = inspect.signature(evaluate_mathematical_benchmarks)
        self.assertFalse(signature.parameters["include_garch"].default)
        self.assertEqual(signature.parameters["max_garch_origins"].default, 2)
        with self.assertRaisesRegex(ValueError, "max_garch_origins_must_be_between_1_and_4"):
            evaluate_mathematical_benchmarks(
                pd.DataFrame(
                    {"close": np.linspace(1.0, 1.1, 1500)},
                    index=pd.date_range("2025-01-01", periods=1500, freq="h", tz="UTC"),
                ),
                include_garch=False,
                max_garch_origins=5,
            )

    def test_benchmark_rejects_non_h1_or_non_72_bar_request(self):
        index = pd.date_range("2025-01-01", periods=1500, freq="h", tz="UTC")
        frame = pd.DataFrame({"close": np.linspace(1.0, 1.1, len(index))}, index=index)
        with self.assertRaisesRegex(ValueError, "requires_H1_72_bar"):
            evaluate_mathematical_benchmarks(frame, timeframe="H4")


if __name__ == "__main__":
    unittest.main()
