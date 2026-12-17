import numpy as np
import pytest
from probability_diagnostics import probability_reliability_diagnostics


def test_reliability_bins_report_empirical_frequency_and_block_intervals():
    y = np.array([1,0,1,0,1,1,0,1,0,1] * 12, dtype=float)
    p = np.array([0.72,0.68,0.75,0.65,0.71,0.8,0.62,0.77,0.69,0.73] * 12)
    result = probability_reliability_diagnostics(y, p, block_length=8, n_bootstrap=40)
    assert result["status"] == "evaluated"
    assert result["sample_count"] == len(y)
    assert sum(x["sample_count"] for x in result["probability_bins"]) == len(y)
    weighted_observed = sum(x["sample_count"] * x["observed_up_frequency"] for x in result["probability_bins"]) / len(y)
    assert weighted_observed == pytest.approx(y.mean())
    assert any(x["block_bootstrap_95_low"] is not None for x in result["probability_bins"])


def test_directional_confidence_uses_correct_side_for_down_predictions():
    y = np.array([1, 1, 0, 0], dtype=float)
    p = np.array([0.71, 0.72, 0.29, 0.28])
    result = probability_reliability_diagnostics(y, p, block_length=2, n_bootstrap=10)
    high = next(x for x in result["directional_confidence_bins"] if x["lower_confidence"] == 0.7)
    assert high["sample_count"] == 4
    assert high["observed_directional_accuracy"] == 1.0


def test_mismatched_arrays_are_rejected():
    with pytest.raises(ValueError, match="equal length"):
        probability_reliability_diagnostics([0, 1], [0.2])
