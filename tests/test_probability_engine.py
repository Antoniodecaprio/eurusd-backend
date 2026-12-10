import numpy as np
import pandas as pd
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


def test_single_class_oof_targets_use_prevalence_fallback():
    frame = pd.DataFrame({
        "model_a": np.linspace(0.2, 0.8, 60),
        "model_b": np.linspace(0.3, 0.7, 60),
        "target": np.zeros(60, dtype=int),
    })
    stack = pe._fit_stack_and_calibrator(frame, ["model_a", "model_b"])
    assert stack["mode"] == "constant_prior"
    assert 0.0 < stack["prior_probability"] < 0.5
    fitted = pe._fit_full_stack(frame, ["model_a", "model_b"], stack)
    predictions = pe._predict_stack(
        {"model_a": np.array([0.4, 0.6]), "model_b": np.array([0.5, 0.5])},
        fitted,
    )
    np.testing.assert_allclose(predictions, stack["prior_probability"])


def test_two_class_oof_with_single_class_meta_crossfit_uses_linear_fallback(monkeypatch):
    frame = pd.DataFrame({
        "model_a": np.linspace(0.2, 0.8, 80),
        "model_b": np.linspace(0.3, 0.7, 80),
        "target": np.tile([0, 1], 40),
    })
    monkeypatch.setattr(
        pe, "_crossfit_meta",
        lambda base_frame, names: (
            np.ones((40, 2)), np.zeros(40, dtype=int), None, None
        ),
    )
    stack = pe._fit_stack_and_calibrator(frame, ["model_a", "model_b"])
    assert stack["mode"] == "single_layer_fallback"
    assert stack["calibration_status"] == "insufficient_crossfit_history"
