import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import probability_engine as pe


def test_expanding_folds_purge_overlapping_target_windows():
    idx = pd.date_range("2025-01-01", periods=360, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "target": np.tile([0, 1], 180),
        "target_end_time": idx + pd.Timedelta(hours=72),
    }, index=idx)
    folds = pe._expanding_purged_folds(frame, n_folds=3, min_train=100, min_test=25)
    assert folds
    for train, test in folds:
        assert train["target_end_time"].max() < test.index[0]
        assert train.index.max() < test.index[0]


def test_drift_gate_is_bounded_and_penalizes_extreme_shift():
    train = np.column_stack([np.linspace(-1, 1, 200), np.linspace(1, 2, 200)])
    near = np.array([[0.0, 1.5]])
    far = np.array([[20.0, 30.0]])
    near_gate, near_score = pe._drift_gate(train, near)
    far_gate, far_score = pe._drift_gate(train, far)
    assert 0.0 <= far_gate <= near_gate <= 1.0
    assert far_score > near_score


def test_safe_probability_handles_single_class_estimator():
    model = LogisticRegression()
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    model.fit(X, y)
    p = pe._safe_probability(model, X)
    assert np.isfinite(p).all()
    assert ((p > 0) & (p < 1)).all()


def test_gated_calibration_is_identity_without_evidence():
    stack = {
        "calibrator": None,
        "calibration_gate": 0.0,
    }
    p = np.array([0.2, 0.7])
    out, drift_gate, drift_score = pe._apply_gated_calibration(
        p, stack, np.zeros((10, 2)), np.zeros((2, 2))
    )
    np.testing.assert_allclose(out, p)
    assert drift_gate == 0.0
    assert drift_score == 0.0


def test_single_class_inner_oof_uses_smoothed_prior_instead_of_logistic_crash():
    idx = pd.date_range("2026-01-01", periods=60, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "xgb": np.linspace(0.45, 0.55, 60),
        "rf": np.linspace(0.40, 0.60, 60),
        "target": np.zeros(60, dtype=int),
        "target_end_time": idx + pd.Timedelta(hours=72),
    }, index=idx)

    stack = pe._fit_stack_and_calibrator(frame, ["xgb", "rf"])
    assert stack["mode"] == "constant_prior_fallback"
    assert stack["calibration_status"] == "single_class_inner_oof_prevalence_fallback"
    assert stack["fallback_sample_count"] == 60
    assert 0.0 < stack["prior_probability"] < 0.5

    fitted = pe._fit_full_stack(frame, ["xgb", "rf"], stack)
    prediction = pe._predict_stack(
        {"xgb": np.array([0.5, 0.6]), "rf": np.array([0.5, 0.6])},
        fitted,
    )
    np.testing.assert_allclose(
        prediction,
        np.full(2, stack["prior_probability"]),
    )



def test_stack_predict_handles_constant_prior_fallback():
    prior = 0.37
    stack = {
        "mode": "constant_prior_fallback",
        "prior_probability": prior,
    }
    prediction = pe._stack_predict(
        {"xgb": np.array([0.45, 0.55]), "rf": np.array([0.40, 0.60])},
        stack,
    )
    np.testing.assert_allclose(prediction, np.full(2, prior))


def test_vectorized_moving_block_bootstrap_matches_reference_loop():
    y = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0], dtype=int)
    old_p = np.linspace(0.15, 0.85, len(y))
    new_p = np.linspace(0.75, 0.25, len(y))
    block_length = 3
    n_bootstrap = 25
    seed = 1234

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(y) / block_length))
    starts = np.arange(0, len(y) - block_length + 1)
    expected = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(s, s + block_length) for s in chosen])[:len(y)]
        old_brier = np.mean(np.square(y[idx] - old_p[idx]))
        new_brier = np.mean(np.square(y[idx] - new_p[idx]))
        expected[b] = old_brier - new_brier

    actual = pe._moving_block_brier_difference(
        y, old_p, new_p, block_length=block_length,
        n_bootstrap=n_bootstrap, seed=seed,
    )
    assert actual["low"] == pytest.approx(np.quantile(expected, 0.025))
    assert actual["high"] == pytest.approx(np.quantile(expected, 0.975))
    assert actual["probability_new_better"] == pytest.approx(np.mean(expected > 0))
    assert actual["mean_brier_improvement"] == pytest.approx(np.mean(expected))



def test_expanding_purged_folds_reports_single_class_after_purge():
    idx = pd.date_range("2026-01-01", periods=350, freq="h", tz="UTC")
    target = np.concatenate([np.zeros(300, dtype=int), np.ones(50, dtype=int)])
    frame = pd.DataFrame({
        "target": target,
        "target_end_time": idx + pd.Timedelta(hours=72),
    }, index=idx)
    diagnostics = []

    folds = pe._expanding_purged_folds(
        frame, n_folds=3, min_train=100, min_test=25,
        diagnostics=diagnostics,
    )

    assert folds == []
    assert any(item["reason"] == "single_class_after_purge" for item in diagnostics)
    assert all(item["status"] == "skipped" for item in diagnostics)


def test_validation_coverage_marks_partial_outer_folds_incomplete():
    partial = pe._validation_coverage(evaluated_count=4, expected_count=5)
    complete = pe._validation_coverage(evaluated_count=5, expected_count=5)

    assert partial == {
        "complete": False,
        "status": "partial",
        "evaluated_fold_count": 4,
        "expected_fold_count": 5,
    }
    assert complete["complete"] is True
    assert complete["status"] == "complete"


def test_base_learner_imputes_partial_optional_features_with_fold_local_pipeline():
    idx = pd.date_range("2026-01-01", periods=160, freq="h", tz="UTC")
    x = np.linspace(-1.0, 1.0, 160)
    frame = pd.DataFrame({"x": x, "optional": np.sin(x)}, index=idx)
    frame.loc[::5, "optional"] = np.nan
    y = (x > 0).astype(int)
    X_test = pd.DataFrame({"x": [0.2, -0.3], "optional": [np.nan, 0.1]})

    predictions, fitted = pe._fit_predict_bank(
        frame, y, X_test, {"logistic": lambda: LogisticRegression(max_iter=500)}
    )

    assert "logistic" in predictions
    assert "logistic" in fitted
    assert np.isfinite(predictions["logistic"]).all()
    assert ((predictions["logistic"] > 0.0) &
            (predictions["logistic"] < 1.0)).all()


def test_soft_vote_replaces_constant_prior_only_after_repeated_oos_improvement():
    good = {
        "brier_skill_score": 0.08,
        "log_loss": 0.68,
        "baseline_log_loss": 0.70,
    }
    assert pe._simple_vote_fallback_is_eligible(
        "constant_prior_fallback", good, [0.12, 0.03, -0.01, 0.08, 0.02]
    )
    assert not pe._simple_vote_fallback_is_eligible(
        "constant_prior_fallback", good, [0.12, -0.03, -0.01, 0.08, 0.02]
    )
    assert not pe._simple_vote_fallback_is_eligible(
        "multi_layer_stack", good, [0.12, 0.03, 0.01, 0.08, 0.02]
    )
    weak = {**good, "brier_skill_score": -0.01}
    assert not pe._simple_vote_fallback_is_eligible(
        "constant_prior_fallback", weak, [0.12, 0.03, 0.01, 0.08, 0.02]
    )


def test_natural_prior_meta_challenger_removes_class_balancing_from_meta_logistic():
    rng = np.random.default_rng(20261215)
    n = 720
    index = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    # An intentionally imbalanced target with weak, noisy base probabilities.
    target = (rng.random(n) < 0.25).astype(int)
    frame = pd.DataFrame({
        "xgb": np.clip(0.25 + rng.normal(0.0, 0.06, n), 0.01, 0.99),
        "rf": np.clip(0.27 + rng.normal(0.0, 0.07, n), 0.01, 0.99),
        "target": target,
        "target_end_time": index + pd.Timedelta(hours=72),
    }, index=index)

    balanced = pe._crossfit_meta(frame, ["xgb", "rf"], meta_class_weight="balanced")
    natural = pe._crossfit_meta(frame, ["xgb", "rf"], meta_class_weight=None)

    assert balanced[0] is not None
    assert natural[0] is not None
    # The unweighted meta-logistic output should reflect the 25% class prior
    # instead of artificially moving the positive class toward 50%.
    assert float(np.mean(balanced[0][:, 0])) > float(np.mean(natural[0][:, 0]) + 0.10)

    stack = {
        "mode": "multi_layer_stack",
        "l3": LogisticRegression().fit(np.array([[0.2, 0.3], [0.8, 0.7], [0.25, 0.4], [0.7, 0.8]]), [0, 1, 0, 1]),
        "calibrator": None,
        "calibration_gate": 0.0,
    }
    fitted = pe._fit_full_stack(frame, ["xgb", "rf"], stack, meta_class_weight=None)
    assert fitted["l2_linear"].class_weight is None


def test_base_factory_class_weight_can_be_disabled_for_probability_research():
    balanced = pe._base_factories()
    natural = pe._base_factories(base_class_weight=None)

    assert balanced["rf"]().class_weight == "balanced_subsample"
    assert balanced["extra_trees"]().class_weight == "balanced"
    assert balanced["logistic"]().named_steps["logisticregression"].class_weight == "balanced"

    assert natural["rf"]().class_weight is None
    assert natural["extra_trees"]().class_weight is None
    assert natural["logistic"]().named_steps["logisticregression"].class_weight is None



def test_class_support_gate_below_at_and_above_configured_minimum(monkeypatch):
    monkeypatch.setenv("PROBABILITY_MIN_CLASS_SUPPORT", "5")
    below, below_ok = pe._class_support([0] * 20 + [1] * 4)
    at, at_ok = pe._class_support([0] * 20 + [1] * 5)
    above, above_ok = pe._class_support([0] * 20 + [1] * 6)

    assert below == {"0": 20, "1": 4}
    assert below_ok is False
    assert at == {"0": 20, "1": 5}
    assert at_ok is True
    assert above == {"0": 20, "1": 6}
    assert above_ok is True


def test_purged_fold_skips_two_class_training_block_below_minority_support():
    idx = pd.date_range("2026-01-01", periods=240, freq="h", tz="UTC")
    # First eligible training block contains both labels, but only four positives.
    target = np.array([0] * 196 + [1] * 4 + [0, 1] * 20, dtype=int)
    frame = pd.DataFrame({
        "target": target,
        "target_end_time": idx,
    }, index=idx)
    diagnostics = []
    folds = pe._expanding_purged_folds(
        frame, n_folds=1, min_train=100, min_test=25,
        diagnostics=diagnostics, min_class_support=5,
    )

    assert folds == []
    assert any(
        item.get("reason") == "class_support_below_minimum"
        and item.get("train_class_counts") == {"0": 196, "1": 4}
        for item in diagnostics
    )


def test_single_layer_fallback_requires_minimum_support_in_both_classes(monkeypatch):
    monkeypatch.setenv("PROBABILITY_MIN_CLASS_SUPPORT", "5")
    idx = pd.date_range("2026-01-01", periods=60, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "xgb": np.linspace(0.45, 0.55, 60),
        "rf": np.linspace(0.40, 0.60, 60),
        "target": np.array([0] * 56 + [1] * 4, dtype=int),
        "target_end_time": idx + pd.Timedelta(hours=72),
    }, index=idx)

    stack = pe._fit_stack_and_calibrator(frame, ["xgb", "rf"])

    assert stack["mode"] == "constant_prior_fallback"
    assert stack["fallback_reason"] == "inner_oof_class_support_below_minimum"
    assert stack["fallback_class_counts"] == {"0": 56, "1": 4}
    assert stack["minimum_class_support"] == 5
    assert stack["calibration_gate"] == 0.0


def test_meta_crossfit_skips_nested_training_block_below_minority_support():
    idx = pd.date_range("2026-01-01", periods=720, freq="h", tz="UTC")
    # Aggregate OOF has ample observations of both classes, but the early
    # nested training block has only two positives after purging.
    target = np.array([0] * 100 + [1] * 2 + [0, 1] * 309, dtype=int)
    frame = pd.DataFrame({
        "xgb": np.linspace(0.25, 0.75, len(idx)),
        "rf": np.linspace(0.30, 0.70, len(idx)),
        "target": target,
        "target_end_time": idx + pd.Timedelta(hours=1),
    }, index=idx)
    diagnostics = []
    result = pe._crossfit_meta(
        frame, ["xgb", "rf"], min_class_support=5,
        diagnostics=diagnostics,
    )

    assert result[0] is not None
    assert any(
        item.get("reason") == "meta_class_support_below_minimum"
        and item.get("train_class_counts", {}).get("1", 0) < 5
        for item in diagnostics
    )


def test_minimum_class_support_configuration_rejects_invalid_values(monkeypatch):
    monkeypatch.setenv("PROBABILITY_MIN_CLASS_SUPPORT", "0")
    with pytest.raises(ValueError, match="positive integer"):
        pe._minimum_class_support()
    monkeypatch.setenv("PROBABILITY_MIN_CLASS_SUPPORT", "five")
    with pytest.raises(ValueError, match="positive integer"):
        pe._minimum_class_support()
