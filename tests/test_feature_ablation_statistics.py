import numpy as np

from scripts.evaluate_short_term_feature_ablation import (
    _paired_block_bootstrap_improvement,
)


def test_paired_block_bootstrap_detects_a_reliable_proper_score_improvement():
    y = np.tile(np.array([0, 1], dtype=int), 500)
    fold_id = np.repeat(np.arange(5), 200)
    baseline = {
        "research_validation_predictions": {
            "y_true": y.tolist(),
            "p_up": np.full(len(y), 0.4).tolist(),
            "fold_id": fold_id.tolist(),
        }
    }
    candidate_probability = np.where(y == 1, 0.99, 0.01)
    candidate = {
        "research_validation_predictions": {
            "y_true": y.tolist(),
            "p_up": candidate_probability.tolist(),
            "fold_id": fold_id.tolist(),
        }
    }

    result = _paired_block_bootstrap_improvement(
        baseline, candidate, block_length=20, n_bootstrap=200,
        familywise_alpha=0.01, seed=7,
    )
    assert result["status"] == "evaluated"
    assert result["brier_improvement"] > 0
    assert result["brier_improvement_ci_low"] > 0
    assert result["log_loss_improvement"] > 0
    assert result["log_loss_improvement_ci_low"] > 0
    assert result["calibration_ece_improvement"] > 0
    assert result["calibration_ece_improvement_ci_low"] > 0
    assert result["calibration_bias_improvement_ci_low"] > 0
    assert result["fold_brier_win_count"] == 5
    assert result["source_screen_pass"] is True
    assert result["promotion_allowed"] is False


def test_paired_block_bootstrap_rejects_mismatched_oos_origins():
    y = np.tile(np.array([0, 1], dtype=int), 100)
    fold_id = np.repeat(np.arange(5), 40)
    baseline = {
        "research_validation_predictions": {
            "y_true": y.tolist(),
            "p_up": np.full(len(y), 0.5).tolist(),
            "fold_id": fold_id.tolist(),
        }
    }
    candidate = {
        "research_validation_predictions": {
            "y_true": y[::-1].tolist(),
            "p_up": np.full(len(y), 0.4).tolist(),
            "fold_id": fold_id.tolist(),
        }
    }
    result = _paired_block_bootstrap_improvement(
        baseline, candidate, block_length=20, n_bootstrap=100,
    )
    assert result["status"] == "not_evaluable"
    assert "origins_mismatch" in result["reason"]
