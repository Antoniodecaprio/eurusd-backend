import numpy as np
import pytest

from probability_engine import _metric_bundle


def test_empty_evaluation_is_null_and_not_zero():
    result = _metric_bundle([], [], [])
    assert result["status"] == "not_evaluable"
    assert result["sample_count"] == 0
    assert result["brier_score"] is None
    assert result["log_loss"] is None
    assert result["accuracy"] is None


def test_probability_diagnostics_and_confusion_matrix():
    result = _metric_bundle(
        [0, 0, 1, 1], [0.10, 0.70, 0.80, 0.40], [0.5, 0.5, 0.5, 0.5]
    )
    assert result["status"] == "evaluated"
    assert result["sample_count"] == 4
    assert result["confusion_matrix"] == {
        "true_negative": 1, "false_positive": 1,
        "false_negative": 1, "true_positive": 1,
    }
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["calibration_bins"]


def test_single_class_evaluation_has_no_roc_auc():
    result = _metric_bundle([1, 1, 1], [0.7, 0.8, 0.9], [0.5, 0.5, 0.5])
    assert result["roc_auc"] is None
    assert result["actual_up_rate"] == 1.0


def test_non_finite_rows_are_excluded_pairwise():
    result = _metric_bundle([0, 1, 1], [0.2, np.nan, 0.8], [0.5, 0.5, 0.5])
    assert result["sample_count"] == 2
    assert result["excluded_count"] == 1


def test_metric_input_lengths_must_match():
    with pytest.raises(ValueError, match="identical lengths"):
        _metric_bundle([0, 1], [0.2], [0.5, 0.5])


def test_invalid_binary_labels_are_rejected():
    with pytest.raises(ValueError, match="only 0 and 1"):
        _metric_bundle([0, 2], [0.2, 0.8], [0.5, 0.5])
