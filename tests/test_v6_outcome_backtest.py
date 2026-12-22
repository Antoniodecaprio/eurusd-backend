import unittest
import numpy as np
import pandas as pd
from unittest.mock import patch

from v6.outcome_backtest import (
    _actual_event, _actual_event_ohlc, _score, _fit_multiclass_calibrator, _apply_multiclass_calibrator, _paired_block_bootstrap_brier, _calibration_evaluation, _blend_probability_rows, _select_baseline_shrinkage, _volatility_scaled_barriers, _cusum_event_origins,
    walk_forward_outcome_validation,
)


class OutcomeBacktestTests(unittest.TestCase):
    def test_baseline_shrinkage_selects_weight_using_only_calibration_rows(self):
        rows, baseline = [], []
        for i in range(60):
            actual = ("buy", "sell", "hold")[i % 3]
            probabilities = {"buy": 0.1, "sell": 0.1, "hold": 0.1}
            probabilities[actual] = 0.8
            rows.append({"origin": f"{i:04d}", "actual": actual,
                         "probabilities": probabilities})
            baseline.append({"origin": f"{i:04d}", "actual": actual,
                             "probabilities": {"buy": 1/3, "sell": 1/3, "hold": 1/3}})
        fitted = _select_baseline_shrinkage(rows, baseline)
        self.assertEqual(fitted["status"], "fitted")
        self.assertEqual(fitted["selected_alpha_model_weight"], 1.0)
        blended = _blend_probability_rows(rows, baseline, 0.7)
        for row in blended:
            self.assertAlmostEqual(sum(row["probabilities"].values()), 1.0, places=12)

    def test_paired_block_bootstrap_is_reproducible_and_paired(self):
        candidate = []
        baseline = []
        for i in range(30):
            actual = ("buy", "sell", "hold")[i % 3]
            candidate.append({
                "origin": str(i), "actual": actual,
                "probabilities": {"buy": 0.8 if actual == "buy" else 0.1,
                                  "sell": 0.8 if actual == "sell" else 0.1,
                                  "hold": 0.8 if actual == "hold" else 0.1},
            })
            baseline.append({
                "origin": str(i), "actual": actual,
                "probabilities": {"buy": 1/3, "sell": 1/3, "hold": 1/3},
            })
        first = _paired_block_bootstrap_brier(candidate, baseline, seed=91)
        second = _paired_block_bootstrap_brier(candidate, baseline, seed=91)
        self.assertEqual(first, second)
        self.assertEqual(first["status"], "evaluated")
        self.assertGreater(first["mean_brier_improvement"], 0.0)
        self.assertEqual(first["block_length_event_origins"], 3)

    def test_calibration_uses_sequential_non_overlapping_test_windows(self):
        rows, baseline = [], []
        for i in range(195):
            actual = ("buy", "sell", "hold")[i % 3]
            p = {"buy": 0.2, "sell": 0.2, "hold": 0.2}
            p[actual] = 0.6
            rows.append({"origin": f"{i:04d}", "actual": actual, "probabilities": p})
            baseline.append({
                "origin": f"{i:04d}", "actual": actual,
                "probabilities": {"buy": 1/3, "sell": 1/3, "hold": 1/3},
            })
        result = _calibration_evaluation(rows, baseline)
        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(result["fold_count"], 3)
        self.assertTrue(result["temporal_integrity"]["each_calibrator_uses_only_rows_before_its_test_block"])
        folds = result["folds"]
        self.assertLess(folds[0]["calibration_period"]["last_origin"], folds[0]["evaluation_period"]["first_origin"])
        self.assertLess(folds[1]["calibration_period"]["last_origin"], folds[1]["evaluation_period"]["first_origin"])
        self.assertLess(folds[2]["calibration_period"]["last_origin"], folds[2]["evaluation_period"]["first_origin"])
        self.assertEqual(result["pooled"]["raw_model_test"]["n"], 135)
        self.assertEqual(result["pooled"]["baseline_shrinkage_test"]["n"], 135)

    def test_multiclass_calibrator_requires_minimum_class_support(self):
        rows = [
            {"actual": "buy", "probabilities": {"buy": 0.6, "sell": 0.2, "hold": 0.2}}
            for _ in range(50)
        ]
        fitted = _fit_multiclass_calibrator(rows)
        self.assertEqual(fitted["status"], "insufficient_class_support")
        self.assertNotIn("temperature", fitted)

    def test_multiclass_calibrator_fits_and_preserves_probability_simplex(self):
        rng = np.random.default_rng(515)
        rows = []
        for i in range(90):
            actual = ("buy", "sell", "hold")[i % 3]
            raw = np.roll(np.asarray([0.62, 0.23, 0.15], dtype=float), i % 3)
            raw = np.clip(raw + rng.normal(0.0, 0.015, 3), 0.02, 0.95)
            raw = raw / raw.sum()
            rows.append({
                "actual": actual,
                "probabilities": dict(zip(("buy", "sell", "hold"), map(float, raw))),
            })
        fitted = _fit_multiclass_calibrator(rows)
        self.assertEqual(fitted["status"], "fitted")
        calibrated = _apply_multiclass_calibrator(rows, fitted)
        self.assertEqual(len(calibrated), len(rows))
        for row in calibrated:
            values = list(row["probabilities"].values())
            self.assertTrue(all(0.0 <= value <= 1.0 for value in values))
            self.assertAlmostEqual(sum(values), 1.0, places=12)

    def test_chronological_calibration_reports_no_sentinel_score_when_sample_is_small(self):
        rows = [
            {"origin": f"2026-01-{i+1:02d}", "actual": "hold",
             "probabilities": {"buy": 0.2, "sell": 0.2, "hold": 0.6}}
            for i in range(25)
        ]
        from v6.outcome_backtest import _calibration_evaluation
        result = _calibration_evaluation(rows, rows)
        self.assertEqual(result["status"], "insufficient_chronological_samples")
        self.assertIsNone(result["calibrated_metrics"])
        self.assertEqual(result["n"], 25)

    def test_close_first_touch_event_labels(self):
        self.assertEqual(_actual_event(np.array([1.1012, 1.0990]), 1.1000, 1.1010, 1.0990), "buy")
        self.assertEqual(_actual_event(np.array([1.0988, 1.1000]), 1.1000, 1.1010, 1.0990), "sell")
        self.assertEqual(_actual_event(np.array([1.1002, 1.1005]), 1.1000, 1.1010, 1.0990), "hold")

    def test_multiclass_score_and_bins(self):
        rows = [
            {"actual":"buy","probabilities":{"buy":0.7,"sell":0.2,"hold":0.1}},
            {"actual":"sell","probabilities":{"buy":0.2,"sell":0.7,"hold":0.1}},
            {"actual":"hold","probabilities":{"buy":0.1,"sell":0.2,"hold":0.7}},
        ]
        score = _score(rows)
        self.assertEqual(score["n"], 3)
        self.assertGreaterEqual(score["multiclass_brier_score"], 0)
        self.assertGreater(score["multiclass_log_loss"], 0)
        self.assertEqual(set(score["observed_frequency"]), {"buy","sell","hold"})

    def test_walk_forward_returns_scoring_structure(self):
        rng = np.random.default_rng(12)
        n = 1200
        returns = rng.normal(0, 0.0007, n)
        prices = 1.10 * np.exp(np.cumsum(returns))
        frame = pd.DataFrame({"close":prices}, index=pd.date_range("2024-01-01", periods=n, freq="h"))
        result = walk_forward_outcome_validation(frame,"H1",horizon_bars=12,min_train=300,
                                               max_origins=25,simulations=1000,seed=3)
        self.assertEqual(result["method"],"expanding_window_first_passage_walk_forward_close_only")
        self.assertIn("scoring",result)
        self.assertIn("historical_frequency_baseline",result)
        self.assertIn("model_rejections",result)


    def test_volatility_scaled_barriers_use_log_volatility_and_horizon_scaling(self):
        rng = np.random.default_rng(22)
        returns = rng.normal(0.0, 0.0006, 240)
        prices = 1.10 * np.exp(np.cumsum(returns))
        reference = float(prices[-1])
        short = _volatility_scaled_barriers(prices, reference, 12)
        long = _volatility_scaled_barriers(prices, reference, 48)

        self.assertGreater(short["target_pips"], 0.0)
        self.assertGreater(short["adverse_pips"], 0.0)
        self.assertAlmostEqual(
            long["target_horizon_log_volatility"] / short["target_horizon_log_volatility"],
            2.0,
            places=12,
        )
        self.assertAlmostEqual(
            short["upper_barrier_price"],
            reference + short["target_pips"] * 0.0001,
            places=10,
        )
        self.assertAlmostEqual(
            short["lower_barrier_price"],
            reference - short["adverse_pips"] * 0.0001,
            places=10,
        )

    def test_volatility_scaled_walk_forward_scores_matching_triple_barriers(self):
        rng = np.random.default_rng(31)
        n = 1400
        returns = rng.normal(0.0, 0.00065, n)
        returns[850:] = rng.normal(0.0, 0.00125, n - 850)
        prices = 1.10 * np.exp(np.cumsum(returns))
        frame = pd.DataFrame(
            {"close": prices},
            index=pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        )
        with patch(
            "v6.outcome_backtest.fit_adaptive",
            return_value={"model": "random_walk"},
        ), patch(
            "v6.outcome_backtest.outcome_probabilities",
            return_value={"probabilities": {"buy": 0.40, "sell": 0.35, "hold": 0.25}},
        ):
            result = walk_forward_outcome_validation(
                frame, "H1", horizon_bars=24, min_train=300,
                max_origins=25, simulations=1000, seed=9,
                barrier_mode="volatility_scaled",
                profit_taking_multiplier=1.25,
                stop_loss_multiplier=0.9,
                volatility_lookback=168,
            )

        self.assertEqual(
            result["method"],
            "expanding_window_afml_volatility_scaled_triple_barrier_walk_forward",
        )
        self.assertEqual(
            result["event_definition"]["barrier_method"], "volatility_scaled"
        )
        self.assertEqual(result["event_definition"]["profit_taking_multiplier"], 1.25)
        self.assertEqual(result["event_definition"]["stop_loss_multiplier"], 0.9)
        self.assertIn("scoring", result)
        self.assertIn("historical_frequency_baseline", result)
        self.assertGreater(len(result["scored_forecasts"]), 0)
        for row in result["scored_forecasts"]:
            self.assertEqual(row["barrier_mode"], "volatility_scaled")
            self.assertGreater(row["target_pips"], 0.0)
            self.assertGreater(row["adverse_pips"], 0.0)
            self.assertAlmostEqual(
                row["barrier_diagnostics"]["target_pips"], row["target_pips"]
            )

    def test_volatility_scaled_barriers_do_not_use_future_candles(self):
        rng = np.random.default_rng(41)
        n = 1100
        returns = rng.normal(0.0, 0.0006, n)
        prices = 1.10 * np.exp(np.cumsum(returns))
        frame = pd.DataFrame(
            {"close": prices},
            index=pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        )
        changed = frame.copy()
        changed.loc[changed.index[300]:, "close"] *= np.exp(
            np.linspace(0.0, 0.08, len(changed) - 300)
        )

        kwargs = dict(
            horizon_bars=24, min_train=300, max_origins=20,
            simulations=1000, seed=17, barrier_mode="volatility_scaled",
        )
        with patch(
            "v6.outcome_backtest.fit_adaptive",
            return_value={"model": "random_walk"},
        ), patch(
            "v6.outcome_backtest.outcome_probabilities",
            return_value={"probabilities": {"buy": 0.40, "sell": 0.35, "hold": 0.25}},
        ):
            original_result = walk_forward_outcome_validation(frame, "H1", **kwargs)
            changed_result = walk_forward_outcome_validation(changed, "H1", **kwargs)

        self.assertGreater(len(original_result["scored_forecasts"]), 0)
        first_original = original_result["scored_forecasts"][0]
        first_changed = changed_result["scored_forecasts"][0]
        self.assertEqual(first_original["origin"], first_changed["origin"])
        self.assertAlmostEqual(first_original["target_pips"], first_changed["target_pips"], places=12)
        self.assertAlmostEqual(first_original["adverse_pips"], first_changed["adverse_pips"], places=12)
        self.assertEqual(first_original["probabilities"], first_changed["probabilities"])


    def test_cusum_events_are_volatility_adaptive_and_horizon_spaced(self):
        rng = np.random.default_rng(101)
        returns = rng.normal(0.0, 0.0006, 1600)
        returns[800:] = rng.normal(0.0, 0.0011, 800)
        prices = 1.10 * np.exp(np.cumsum(returns))
        origins, diagnostics = _cusum_event_origins(
            prices, min_train=300, horizon_bars=48,
            volatility_lookback=168, threshold_multiplier=0.75,
        )

        self.assertGreater(diagnostics["candidate_event_count"], 0)
        self.assertGreater(len(origins), 0)
        self.assertEqual(diagnostics["horizon_spaced_event_count"], len(origins))
        self.assertTrue(diagnostics["no_forward_fill_or_future_volatility"])
        self.assertTrue(all(
            later - earlier >= 48 for earlier, later in zip(origins, origins[1:])
        ))

    def test_cusum_event_origins_do_not_change_when_future_prices_change(self):
        rng = np.random.default_rng(202)
        returns = rng.normal(0.0, 0.00055, 1400)
        prices = 1.10 * np.exp(np.cumsum(returns))
        changed = prices.copy()
        changed[600:] *= np.exp(np.linspace(0.0, 0.15, len(changed) - 600))

        kwargs = dict(
            min_train=300, horizon_bars=24,
            volatility_lookback=168, threshold_multiplier=0.8,
        )
        original, _ = _cusum_event_origins(prices, **kwargs)
        altered, _ = _cusum_event_origins(changed, **kwargs)
        original_prefix = [origin for origin in original if origin < 600]
        altered_prefix = [origin for origin in altered if origin < 600]
        self.assertEqual(original_prefix, altered_prefix)

    def test_cusum_sampling_is_reported_in_walk_forward_outcome_validation(self):
        rng = np.random.default_rng(303)
        returns = rng.normal(0.0, 0.00065, 1400)
        prices = 1.10 * np.exp(np.cumsum(returns))
        frame = pd.DataFrame(
            {"close": prices},
            index=pd.date_range("2024-01-01", periods=len(prices), freq="h", tz="UTC"),
        )
        with patch(
            "v6.outcome_backtest.fit_adaptive",
            return_value={"model": "random_walk"},
        ), patch(
            "v6.outcome_backtest.outcome_probabilities",
            return_value={"probabilities": {"buy": 0.40, "sell": 0.35, "hold": 0.25}},
        ):
            result = walk_forward_outcome_validation(
                frame, "H1", horizon_bars=24, min_train=300,
                max_origins=25, simulations=1000, seed=13,
                barrier_mode="volatility_scaled",
                origin_sampling="cusum",
                cusum_threshold_multiplier=0.8,
                cusum_volatility_lookback=168,
            )

        self.assertEqual(result["origin_sampling"], "cusum")
        self.assertGreater(
            result["sampling_diagnostics"]["candidate_event_count"], 0
        )
        self.assertGreater(len(result["scored_forecasts"]), 0)
        self.assertIn("cusum", result["method"])
        self.assertTrue(result["sampling_diagnostics"]["no_forward_fill_or_future_volatility"])


    def test_ohlc_first_touch_labels_gap_and_single_barrier_crosses(self):
        # A gap through a barrier is observed at the open before intrabar range.
        self.assertEqual(
            _actual_event_ohlc(
                np.array([[1.1012, 1.1020, 1.0980, 1.1005]]),
                1.1010, 1.0990,
            ),
            "buy",
        )
        self.assertEqual(
            _actual_event_ohlc(
                np.array([[1.0988, 1.1020, 1.0980, 1.1005]]),
                1.1010, 1.0990,
            ),
            "sell",
        )
        # When the open is between barriers, the first single-sided OHLC touch wins.
        self.assertEqual(
            _actual_event_ohlc(
                np.array([[1.1000, 1.1012, 1.0995, 1.1005]]),
                1.1010, 1.0990,
            ),
            "buy",
        )
        self.assertEqual(
            _actual_event_ohlc(
                np.array([[1.1000, 1.1005, 1.0988, 1.0995]]),
                1.1010, 1.0990,
            ),
            "sell",
        )

    def test_ohlc_same_bar_dual_touch_is_explicitly_ambiguous(self):
        self.assertEqual(
            _actual_event_ohlc(
                np.array([[1.1000, 1.1012, 1.0988, 1.1001]]),
                1.1010, 1.0990,
            ),
            "ambiguous",
        )

    def test_ohlc_time_barrier_without_horizontal_touch_is_hold(self):
        self.assertEqual(
            _actual_event_ohlc(
                np.array([
                    [1.1000, 1.1005, 1.0995, 1.1001],
                    [1.1001, 1.1007, 1.0994, 1.1002],
                ]),
                1.1010, 1.0990,
            ),
            "hold",
        )

    def test_ohlc_ambiguous_events_are_excluded_from_probability_scoring(self):
        rng = np.random.default_rng(707)
        n = 1000
        returns = rng.normal(0.0, 0.0006, n)
        close = 1.10 * np.exp(np.cumsum(returns))
        open_price = np.concatenate(([close[0]], close[:-1]))
        high = np.maximum(open_price, close) + 0.0010
        low = np.minimum(open_price, close) - 0.0010
        frame = pd.DataFrame(
            {"open": open_price, "high": high, "low": low, "close": close},
            index=pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"),
        )
        result = walk_forward_outcome_validation(
            frame, "H1", horizon_bars=12,
            target_pips=5.0, adverse_pips=5.0,
            min_train=300, max_origins=20, simulations=1000,
            event_price_mode="ohlc_ambiguous_excluded",
        )

        self.assertEqual(result["event_price_mode"], "ohlc_ambiguous_excluded")
        self.assertEqual(
            result["ambiguous_event_policy"],
            "same_bar_dual_horizontal_touch_excluded_from_scoring",
        )
        self.assertEqual(
            result["ambiguous_event_count"], result["origins_evaluated"]
        )
        self.assertEqual(result["scoring"]["n"], 0)
        self.assertEqual(result["scored_forecasts"], [])

    def test_ohlc_event_mode_rejects_missing_intrabar_data(self):
        rng = np.random.default_rng(808)
        close = 1.10 * np.exp(np.cumsum(rng.normal(0, 0.0005, 500)))
        frame = pd.DataFrame(
            {"close": close},
            index=pd.date_range("2024-01-01", periods=len(close), freq="h", tz="UTC"),
        )
        with self.assertRaisesRegex(
            Exception, "ohlc_event_mode_requires_open_high_low"
        ):
            walk_forward_outcome_validation(
                frame, "H1", horizon_bars=12, min_train=300,
                event_price_mode="ohlc_ambiguous_excluded",
            )


if __name__ == "__main__":
    unittest.main()
