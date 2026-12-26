import unittest

from v6.synthetic_validation import (
    SyntheticValidationError,
    compare_candle_series,
    rolling_origin_splits,
    score_directional_probabilities,
    score_prediction_intervals,
    propagate_two_leg_log_return_variance,
)


class SyntheticValidationTests(unittest.TestCase):
    def candles(self):
        return [
            {"time": "2026-12-01T10:00:00Z", "open": 1.1, "high": 1.102,
             "low": 1.099, "close": 1.101},
            {"time": "2026-12-01T10:15:00Z", "open": 1.101, "high": 1.103,
             "low": 1.100, "close": 1.102},
        ]

    def test_exact_timestamp_ohlc_comparison(self):
        left = self.candles()
        right = self.candles()
        right[0] = {**right[0], "close": 1.100}
        result = compare_candle_series(left, right, tolerance_pips=1.0)
        self.assertEqual(result["matched_candles"], 2)
        self.assertAlmostEqual(result["ohlc"]["close"]["mae_pips"], 5.0)
        self.assertEqual(result["ohlc"]["close"]["above_tolerance_count"], 1)

    def test_unmatched_candles_are_not_interpolated(self):
        left = self.candles()
        right = [self.candles()[0]]
        result = compare_candle_series(left, right)
        self.assertEqual(result["matched_candles"], 1)
        self.assertEqual(result["right_match_coverage"], 1.0)
        self.assertEqual(result["left_match_coverage"], 0.5)


    def test_equivalent_timezone_offsets_align_to_same_utc_instant(self):
        left = [{"time": "2026-12-01T10:00:00Z", "open": 1.1, "high": 1.102,
                 "low": 1.099, "close": 1.101}]
        right = [{"time": "2026-12-01T13:00:00+03:00", "open": 1.1, "high": 1.102,
                  "low": 1.099, "close": 1.101}]
        result = compare_candle_series(left, right)
        self.assertEqual(result["matched_candles"], 1)

    def test_naive_timestamp_rejected(self):
        left = [{"time": "2026-12-01T10:00:00", "open": 1.1, "high": 1.102,
                 "low": 1.099, "close": 1.101}]
        with self.assertRaisesRegex(SyntheticValidationError, "timezone-aware"):
            compare_candle_series(left, left)

    def test_duplicate_timestamps_rejected(self):
        rows = self.candles()
        with self.assertRaisesRegex(SyntheticValidationError, "duplicate"):
            compare_candle_series(rows + [rows[0]], self.candles())

    def test_invalid_ohlc_rejected(self):
        rows = self.candles()
        rows[0]["high"] = 1.0
        with self.assertRaisesRegex(SyntheticValidationError, "OHLC high"):
            compare_candle_series(rows, self.candles())


    def test_rolling_origin_rejects_insufficient_purge_gap(self):
        with self.assertRaisesRegex(SyntheticValidationError, "purge_gap"):
            rolling_origin_splits(
                30, minimum_training_size=10, horizon=5,
                label_horizon=8, purge_gap=7,
            )

    def test_rolling_origin_purges_one_row_for_one_step_label(self):
        folds = rolling_origin_splits(
            15, minimum_training_size=5, horizon=1, label_horizon=1
        )
        self.assertEqual(folds[0]["train_end_exclusive"], 5)
        self.assertEqual(folds[0]["test_start"], 6)
        self.assertEqual(folds[0]["purge_gap"], 1)

    def test_no_common_candles_has_no_error_metrics(self):
        left = self.candles()
        right = [
            {**row, "time": row["time"].replace("10:00", "11:00").replace("10:15", "11:15")}
            for row in self.candles()
        ]
        result = compare_candle_series(left, right)
        self.assertEqual(result["status"], "no_exact_timestamp_matches")
        self.assertEqual(result["matched_candles"], 0)
        self.assertIsNone(result["ohlc"])

    def test_brier_logloss_and_calibration(self):
        result = score_directional_probabilities(
            [0.8, 0.7, 0.2, 0.1], [1, 1, 0, 0], bins=5,
            baseline_probability=0.5,
        )
        self.assertAlmostEqual(result["brier_score"], 0.045)
        self.assertGreater(result["brier_skill_vs_climatology"], 0)
        self.assertEqual(sum(x["count"] for x in result["calibration_bins"]), 4)
        self.assertGreater(result["log_loss"], 0)
        self.assertAlmostEqual(result["brier_skill_vs_climatology"], 0.82)
        self.assertGreaterEqual(result["expected_calibration_error"], 0.0)


    def test_prediction_interval_coverage_width_and_score(self):
        result = score_prediction_intervals(
            actual=[1.0, 2.0, 3.0],
            lower=[0.5, 2.1, 2.5],
            upper=[1.5, 2.5, 3.5],
            nominal_coverage=0.8,
        )
        self.assertAlmostEqual(result["empirical_coverage"], 2 / 3)
        self.assertAlmostEqual(result["mean_interval_width"], 0.8)
        self.assertGreater(result["mean_interval_score"], result["mean_interval_width"])

    def test_invalid_prediction_interval_rejected(self):
        with self.assertRaises(SyntheticValidationError):
            score_prediction_intervals([1.0], [2.0], [1.0])

    def test_brier_skill_is_not_reported_without_origin_available_baseline(self):
        result = score_directional_probabilities([0.9, 0.1], [1, 0])
        self.assertIsNone(result["brier_skill_vs_climatology"])
        self.assertIsNone(result["baseline_probability"])

    def test_invalid_baseline_probability_rejected(self):
        with self.assertRaisesRegex(SyntheticValidationError, "baseline_probability"):
            score_directional_probabilities([0.5], [1], baseline_probability=1.5)

    def test_bad_probabilities_and_labels_rejected(self):
        with self.assertRaises(SyntheticValidationError):
            score_directional_probabilities([1.2], [1])
        with self.assertRaises(SyntheticValidationError):
            score_directional_probabilities([0.5], [2])


    def test_cross_return_variance_respects_product_and_ratio_covariance_sign(self):
        product = propagate_two_leg_log_return_variance(
            0.04, 0.09, 0.02, second_leg_sign=1
        )
        ratio = propagate_two_leg_log_return_variance(
            0.04, 0.09, 0.02, second_leg_sign=-1
        )
        self.assertAlmostEqual(product, 0.17)
        self.assertAlmostEqual(ratio, 0.09)

    def test_cross_return_variance_rejects_impossible_covariance(self):
        with self.assertRaisesRegex(SyntheticValidationError, "PSD bound"):
            propagate_two_leg_log_return_variance(
                0.01, 0.01, 0.02, second_leg_sign=1
            )

    def test_rolling_origin_folds_are_causal(self):
        folds = rolling_origin_splits(
            20, minimum_training_size=8, horizon=3, step=2
        )
        self.assertEqual(folds[0]["train_end_exclusive"], 8)
        self.assertEqual(folds[0]["test_start"], 11)
        self.assertEqual(folds[0]["purge_gap"], 3)
        self.assertEqual(folds[0]["label_horizon"], 3)
        self.assertTrue(all(
            x["train_end_exclusive"] + x["label_horizon"] - 1 < x["test_start"]
            for x in folds
        ))
        self.assertEqual(folds[-1]["test_end_exclusive"], 16)
        self.assertTrue(all(
            fold["test_end_exclusive"] - 1 + fold["label_horizon"] < 20
            for fold in folds
        ))


if __name__ == "__main__":
    unittest.main()
