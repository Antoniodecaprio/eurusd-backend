import numpy as np
import pandas as pd

from scripts.evaluate_short_term_feature_ablation import (
    _build_horizon_dataset,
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


def test_each_app_horizon_builds_its_own_labels_and_purge_window():
    rng = np.random.default_rng(20261215)
    n = 2400
    index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    close = 1.08 * np.exp(np.cumsum(rng.normal(0.0, 0.00045, n)))
    frame = pd.DataFrame({"Close": close, "x": rng.normal(size=n)}, index=index)

    for horizon in (24, 48, 72, 120, 168):
        train, folds = _build_horizon_dataset(frame, horizon)
        assert len(train) == n - horizon
        assert train["target_end_time"].iloc[0] == index[horizon]
        assert train["target_end_time"].iloc[-1] == index[-1]
        assert len(folds) >= 2
        assert all(
            pd.to_datetime(train_fold["target_end_time"], utc=True).max()
            < test_fold.index[0]
            for train_fold, test_fold in folds
        )
        assert all(len(test_fold) >= horizon for _, test_fold in folds)


def test_horizon_dataset_rejects_unsupported_bar_counts():
    index = pd.date_range("2025-01-01", periods=300, freq="h", tz="UTC")
    frame = pd.DataFrame({"Close": np.linspace(1.08, 1.10, len(index))}, index=index)
    with np.testing.assert_raises(ValueError):
        _build_horizon_dataset(frame, 36)
