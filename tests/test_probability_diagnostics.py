import unittest

import numpy as np

from probability_engine import _metric_bundle


class ProbabilityDiagnosticsTests(unittest.TestCase):
    def test_empty_validation_is_not_evaluable_not_zero(self):
        result = _metric_bundle([], [], [])
        self.assertEqual(result["status"], "not_evaluable")
        self.assertEqual(result["sample_count"], 0)
        self.assertIsNone(result["brier_score"])
        self.assertIsNone(result["log_loss"])
        self.assertIsNone(result["accuracy"])

    def test_probability_diagnostics_and_confusion_matrix(self):
        y = [0, 0, 1, 1]
        p = [0.10, 0.70, 0.80, 0.40]
        baseline = [0.50, 0.50, 0.50, 0.50]
        result = _metric_bundle(y, p, baseline)
        self.assertEqual(result["status"], "evaluated")
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["actual_up_rate"], 0.5)
        self.assertEqual(result["predicted_up_rate"], 0.5)
        self.assertEqual(result["confusion_matrix"], {
            "true_negative": 1,
            "false_positive": 1,
            "false_negative": 1,
            "true_positive": 1,
        })
        self.assertIsNotNone(result["roc_auc"])
        self.assertTrue(result["calibration_bins"])

    def test_single_class_has_no_roc_auc(self):
        result = _metric_bundle([1, 1, 1], [0.7, 0.8, 0.9], [0.5, 0.5, 0.5])
        self.assertIsNone(result["roc_auc"])
        self.assertEqual(result["actual_up_rate"], 1.0)

    def test_non_finite_rows_are_excluded_pairwise(self):
        result = _metric_bundle(
            [0, 1, 1],
            [0.2, np.nan, 0.8],
            [0.5, 0.5, 0.5],
        )
        self.assertEqual(result["sample_count"], 2)
        self.assertEqual(result["excluded_count"], 1)


if __name__ == "__main__":
    unittest.main()
