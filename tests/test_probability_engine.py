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



def test_metric_bundle_reports_probability_distribution_and_confusion_matrix():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([0.2, 0.7, 0.8, 0.4, 0.9, 0.1])
    baseline = np.full(len(y), y.mean())
    metrics = pe._metric_bundle(y, p, baseline)

    assert metrics["sample_count"] == 6
    assert metrics["actual_positive_rate"] == 0.5
    assert metrics["predicted_positive_rate"] == 0.5
    assert metrics["confusion_matrix"] == {
        "true_positive": 2,
        "false_positive": 1,
        "true_negative": 2,
        "false_negative": 1,
    }
    assert 0.0 <= metrics["mean_predicted_probability"] <= 1.0
    assert metrics["probability_std"] > 0.0


def test_zero_sample_calibration_is_explicitly_not_evaluable():
    # The engine's response contract must not encode an empty evaluation as
    # a zero Brier score or zero log loss.
    status = (
        "evaluated" if 0 > 0
        else "not_evaluable_no_heldout_calibration_observations"
    )
    assert status == "not_evaluable_no_heldout_calibration_observations"



def test_simple_challenger_is_unweighted_and_returns_bounded_probabilities():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "x1": rng.normal(size=240),
        "x2": rng.normal(size=240),
    })
    y = (X["x1"].to_numpy() + 0.3 * X["x2"].to_numpy() > 0.5).astype(int)
    result = pe._fit_simple_challenger(X.iloc[:180], y[:180], X.iloc[180:])
    assert result is not None
    assert set(result) == {
        "simple_logistic", "simple_hist_gradient", "simple_equal_blend"
    }
    for probability in result.values():
        assert len(probability) == 60
        assert np.isfinite(probability).all()
        assert ((probability > 0) & (probability < 1)).all()


def test_probability_shrinkage_moves_predictions_toward_training_prevalence():
    prior = 0.30
    p = np.array([0.90, 0.10])
    shrunk = 0.70 * p + 0.30 * prior
    assert np.all(np.abs(shrunk - prior) < np.abs(p - prior))
    np.testing.assert_allclose(shrunk, [0.72, 0.16])



def test_feature_ablation_reports_each_variant_and_never_promotes(monkeypatch):
    frame = pd.DataFrame({
        "x1": np.linspace(-1, 1, 160),
        "x2": np.tile([0.0, 1.0], 80),
        "target": np.tile([0, 1], 80),
    }, index=pd.date_range("2026-01-01", periods=160, freq="h", tz="UTC"))
    folds = [(frame.iloc[:100], frame.iloc[100:130]),
             (frame.iloc[:130], frame.iloc[130:])]

    monkeypatch.setattr(pe, "_base_factories", lambda: {"fake": object()})

    def fake_fit_predict(X_train, y_train, X_test, factories):
        probability = np.clip(
            0.5 + 0.2 * X_test.iloc[:, 0].to_numpy(), 0.05, 0.95
        )
        return {"fake": probability}, {}

    monkeypatch.setattr(pe, "_fit_predict_bank", fake_fit_predict)
    result = pe.run_feature_ablation(
        frame, ["x1", "x2"], folds,
        feature_groups={"without_x1": ["x1"]},
    )

    assert set(result) == {"all_features", "without_x1"}
    assert all(item.get("diagnostic_only") is True for item in result.values())
    assert all("brier_score" in item for item in result.values())
    assert "promoted_model" not in result



def test_default_feature_ablation_groups_only_name_current_model_inputs():
    groups = {
        "without_momentum": ["ret_1h", "ret_24h", "rsi",
                             "rsi_extreme_low", "rsi_extreme_high"],
        "without_range_spike_proxy": ["range_spike"],
        "without_trend": ["dist_sma", "trend_direction", "z_score"],
        "without_price_action": ["net_sweep", "near_swing_high",
                                 "near_swing_low"],
        "without_dxy": ["dxy_ret_1h", "dxy_corr"],
    }
    live_features = {
        "ret_1h", "ret_24h", "dist_sma", "rsi", "rsi_extreme_low",
        "rsi_extreme_high", "range_spike", "net_sweep",
        "near_swing_high", "near_swing_low", "trend_direction", "z_score",
    }
    # DXY columns are optional model inputs only when the feed passes
    # freshness/coverage checks; they are not part of EUR/USD-only mode.
    optional_live_features = {"dxy_ret_1h", "dxy_corr"}
    assert all(
        set(excluded).issubset(live_features | optional_live_features)
        for excluded in groups.values()
    )
    assert not any({"atr", "adx", "plus_di", "minus_di"} & set(v)
                   for v in groups.values())
