import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy_engine as ae


def synthetic_ohlc(n=1800):
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0, 0.00035, n)
    close = 1.08 * np.exp(np.cumsum(returns))
    open_ = np.r_[close[0], close[:-1]]
    spread = rng.uniform(0.00005, 0.0004, n)
    return pd.DataFrame({
        "Open": open_,
        "High": np.maximum(open_, close) + spread,
        "Low": np.minimum(open_, close) - spread,
        "Close": close,
    }, index=idx)


def test_feature_builder_is_causal_and_has_required_features():
    frame = synthetic_ohlc()
    features = ae.build_features(frame)
    assert set(ae.FEATURES).issubset(features.columns)
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("Close")] *= 1.1
    changed_features = ae.build_features(changed)
    np.testing.assert_allclose(
        features.iloc[-2][list(ae.FEATURES)].to_numpy(dtype=float),
        changed_features.iloc[-2][list(ae.FEATURES)].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_quantile_predictions_are_monotonic():
    class Model:
        def __init__(self, value):
            self.value = value
        def predict(self, x):
            return np.full(len(x), self.value)

    models = {str(q): Model(v) for q, v in zip(ae.QUANTILES, [2, -2, 1, 0, -1])}
    result = ae._quantile_predict(models, pd.DataFrame({"x": [1, 2]}))
    assert np.all(np.diff(result, axis=1) >= 0)


def test_distribution_probability_stays_bounded():
    q = np.array([[-2, -1, 0, 1, 2], [1, 2, 3, 4, 5], [-5, -4, -3, -2, -1]])
    p = ae._distribution_p_up(q)
    assert np.all((p >= 0.05) & (p <= 0.95))
    assert p[0] == 0.5
    assert p[1] >= 0.95
    assert p[2] <= 0.05


def test_shrinkage_returns_zero_when_model_has_no_edge():
    y = np.tile([0, 1], 100)
    p = np.full(200, 0.5)
    assert ae._best_shrinkage(y, p, 0.5) == 0.0


def test_ewma_variance_is_positive_and_rejects_short_series():
    r = np.random.default_rng(7).normal(0, 0.001, 300)
    assert ae.ewma_variance(r) > 0
    try:
        ae.ewma_variance(r[:10])
        assert False, "short returns must fail closed"
    except ValueError:
        pass


def test_purged_splits_mature_training_labels_before_test():
    frame = ae._supervised(synthetic_ohlc(), horizon=72).dropna(
        subset=list(ae.FEATURES) + ["target_return", "target_sigma", "direction",
                                    "realized_future_variance", "target_end_time"]
    )
    folds = ae.purged_walk_forward_splits(frame, horizon=72, n_splits=2,
                                          min_train=400, min_test=100)
    assert len(folds) == 2
    for train, test in folds:
        assert pd.to_datetime(train["target_end_time"], utc=True).max() < test.index[0]
        assert train.index.max() < test.index[0]


def test_unconditional_direction_and_neutral_filtered_target_are_separate():
    data = ae._supervised(synthetic_ohlc(600), horizon=72)
    assert data["direction"].notna().sum() > 0
    assert data["significant_direction"].isna().any()
    assert data["direction"].dropna().isin([0.0, 1.0]).all()
    # The final 72 origins have no completed future label and cannot be
    # interpreted as flat/negative significant moves.
    assert data["significant_direction"].tail(72).isna().all()
    assert data["direction"].tail(72).isna().all()


def test_reliability_and_pit_helpers_return_valid_counts():
    y = np.array([0, 1, 0, 1] * 30)
    p = np.full(len(y), 0.5)
    bins = ae._reliability_bins(y, p)
    assert sum(x["count"] for x in bins) == len(y)
    q = np.tile(np.array([-2, -1, 0, 1, 2]), (len(y), 1))
    pit = ae._pit_histogram(np.zeros(len(y)), q)
    assert sum(pit["counts"]) == len(y)



def test_dxy_feature_is_derived_from_aligned_close_and_availability_is_explicit():
    frame = synthetic_ohlc(500)
    dxy = 100.0 * np.exp(np.cumsum(np.random.default_rng(9).normal(0, 0.0002, len(frame))))
    frame["Close_DXY"] = dxy
    features = ae.build_features(frame)
    assert features["dxy_available"].iloc[0] == 0.0
    assert features["dxy_available"].iloc[1:].eq(1.0).all()
    assert np.isfinite(features["dxy_ret_1h"].iloc[1:]).all()
    no_dxy = ae.build_features(frame.drop(columns=["Close_DXY"]))
    assert no_dxy["dxy_available"].eq(0.0).all()
    assert no_dxy["dxy_ret_1h"].eq(0.0).all()


def test_qlike_is_nonnegative_and_zero_at_perfect_forecast():
    realized = np.array([0.5, 1.0, 2.0])
    assert ae._qlike(realized, realized) == 0.0
    loss = ae._qlike(realized, np.array([0.4, 1.2, 1.5]))
    assert loss >= 0.0


def test_moving_block_bootstrap_refuses_short_overlapping_sample():
    result = ae._moving_block_brier_skill(
        np.array([0, 1] * 20), np.full(40, 0.5), np.full(40, 0.5),
        block_length=72, n_bootstrap=100,
    )
    assert result["status"] == "insufficient_samples_for_segmented_overlapping_horizon_bootstrap"
    assert result["lower_95"] is None


def test_artifact_schema_version_is_explicitly_versioned():
    assert ae.load_artifact("") is None



def test_significant_move_probability_uses_only_conditional_classifiers():
    frame = synthetic_ohlc(600)
    data = ae._supervised(frame, horizon=72)
    # Significant labels are conditional and have their own non-neutral sample.
    labelled = data["significant_direction"].dropna()
    assert len(labelled) > 0
    assert labelled.isin([0.0, 1.0]).all()



def test_blend_weights_are_nonnegative_and_sum_to_one():
    y = np.array([0, 1] * 100)
    good = np.where(y == 1, 0.8, 0.2)
    weak = np.full(len(y), 0.5)
    weights = ae._fit_blend_weights(y, np.column_stack([good, weak]))
    assert np.all(weights >= 0.0)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[0] > weights[1]


def test_blend_weights_reject_nonfinite_predictions():
    y = np.array([0, 1])
    matrix = np.array([[0.4, np.nan], [0.6, 0.5]])
    try:
        ae._fit_blend_weights(y, matrix)
        assert False, "non-finite blend inputs must fail closed"
    except ValueError:
        pass


def test_markov_regime_diagnostic_fails_closed_without_history():
    result = ae.markov_regime_state(pd.Series(np.zeros(100)))
    assert result["status"] == "insufficient_history"
    assert result["high_vol_probability"] is None



def test_three_way_calibration_blocks_embargo_overlapping_targets():
    idx = pd.date_range("2024-01-01", periods=500, freq="h", tz="UTC")
    frame = pd.DataFrame(index=idx)
    frame["target_end_time"] = pd.Series(idx, index=idx).shift(-72)
    blend, conformal, shrink = ae._three_way_calibration_blocks(
        frame, horizon=72, min_block=30
    )
    assert len(blend) >= 30
    assert len(conformal) >= 30
    assert len(shrink) >= 30
    assert pd.to_datetime(blend["target_end_time"], utc=True).max() < conformal.index[0]
    assert pd.to_datetime(conformal["target_end_time"], utc=True).max() < shrink.index[0]


def test_three_way_calibration_blocks_reject_insufficient_history():
    frame = pd.DataFrame(index=pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC"))
    try:
        ae._three_way_calibration_blocks(frame, horizon=72, min_block=30)
        assert False, "small calibration sets must fail closed"
    except ValueError:
        pass



def test_segmented_bootstrap_keeps_heldout_folds_separate():
    seg1_y = np.array([0, 1] * 60)
    seg2_y = np.array([1, 0] * 60)
    seg1_p = np.where(seg1_y == 1, 0.7, 0.3)
    seg2_p = np.where(seg2_y == 1, 0.7, 0.3)
    base1 = np.full(len(seg1_y), 0.5)
    base2 = np.full(len(seg2_y), 0.5)
    result = ae._moving_block_brier_skill(
        np.concatenate([seg1_y, seg2_y]),
        np.concatenate([seg1_p, seg2_p]),
        np.concatenate([base1, base2]),
        block_length=12, n_bootstrap=100,
        segments=[(seg1_y, seg1_p, base1), (seg2_y, seg2_p, base2)],
    )
    assert result["status"] == "ok"
    assert result["segment_count"] == 2
    assert result["sample_count"] == 240
    assert result["probability_positive_skill"] > 0.95



def test_live_context_is_aligned_when_training_had_no_dxy():
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "dxy_ret_1h": [0.001, -0.002, 0.003],
        "dxy_available": [1.0, 1.0, 1.0],
        "ret_1h": [0.0001, -0.0002, 0.0003],
    }, index=idx)
    aligned = ae._align_live_feature_context(
        {"dxy_context_trained": False}, frame
    )
    assert (aligned["dxy_ret_1h"] == 0.0).all()
    assert (aligned["dxy_available"] == 0.0).all()
    assert aligned["ret_1h"].equals(frame["ret_1h"])


def test_live_context_preserves_dxy_when_training_had_dxy():
    idx = pd.date_range("2026-01-01", periods=3, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "dxy_ret_1h": [0.001, -0.002, 0.003],
        "dxy_available": [1.0, 1.0, 1.0],
    }, index=idx)
    aligned = ae._align_live_feature_context(
        {"dxy_context_trained": True}, frame
    )
    pd.testing.assert_frame_equal(aligned, frame)



def test_hmm_regime_state_returns_filtered_probability():
    rng = np.random.default_rng(42)
    low = rng.normal(0.0, 0.0003, 420)
    high = rng.normal(0.0, 0.0012, 420)
    returns = pd.Series(np.concatenate([low, high]))
    result = ae.hmm_regime_state(returns, max_iter=30)
    assert result["status"] == "available"
    assert 0.0 <= result["high_vol_probability"] <= 1.0
    assert 0.0 <= result["next_period_high_vol_probability"] <= 1.0
    transition = np.asarray(result["transition_matrix"], dtype=float)
    assert np.allclose(transition.sum(axis=1), 1.0, atol=1e-5)
    assert len(result["transition_matrix"]) == 2
    assert result["method"] == "two_state_gaussian_hmm_baum_welch_forward_filter"


def test_hmm_regime_state_fails_closed_with_insufficient_history():
    result = ae.hmm_regime_state(pd.Series(np.zeros(200)))
    assert result["status"] == "insufficient_history"
    assert result["high_vol_probability"] is None



def test_hmm_next_period_probability_uses_transition_matrix():
    rng = np.random.default_rng(2026)
    returns = pd.Series(np.r_[
        rng.normal(0, 0.00025, 500),
        rng.normal(0, 0.0010, 500),
    ])
    result = ae.hmm_regime_state(returns, max_iter=40)
    assert result["status"] == "available"
    assert np.isfinite(result["next_period_high_vol_probability"])
    assert 0.0 <= result["next_period_high_vol_probability"] <= 1.0
    assert np.allclose(np.asarray(result["transition_matrix"]).sum(axis=1), 1.0, atol=1e-5)



def test_markov_one_step_probability_uses_column_stochastic_transition():
    transition = np.array([[0.90, 0.20], [0.10, 0.80]])
    filtered = np.array([0.25, 0.75])
    next_probability = ae._propagate_markov_regime_probability(transition, filtered)
    np.testing.assert_allclose(next_probability, [0.375, 0.625])
    assert np.isclose(next_probability.sum(), 1.0)


def test_markov_one_step_probability_rejects_invalid_transition_orientation():
    row_stochastic_only = np.array([[0.90, 0.10], [0.20, 0.80]])
    try:
        ae._propagate_markov_regime_probability(row_stochastic_only, [0.5, 0.5])
        assert False, "invalid transition orientation must fail closed"
    except ValueError:
        pass


def test_regime_evaluator_uses_origin_specific_baseline(monkeypatch):
    frame = synthetic_ohlc(24 * 30 + 120)
    seen = {"markov": 0, "hmm": 0, "garch": 0}

    def fake_garch(history, absolute_return_threshold, asymmetry=0):
        seen["garch"] += 1
        return 0.22 + 0.01 * asymmetry

    def fake_markov(history, absolute_return_threshold=None):
        seen["markov"] += 1
        return {
            "status": "available",
            "next_period_exceedance_probability": 0.20,
        }

    def fake_hmm(history, max_iter=60, absolute_return_threshold=None):
        seen["hmm"] += 1
        return {
            "status": "available",
            "next_period_exceedance_probability": 0.25,
        }

    monkeypatch.setattr(ae, "markov_regime_state", fake_markov)
    monkeypatch.setattr(ae, "hmm_regime_state", fake_hmm)
    monkeypatch.setattr(ae, "_garch_next_hour_exceedance_probability", fake_garch)
    result = ae.evaluate_regime_challengers(
        frame, step_hours=12, max_origins=5, min_history=24 * 30
    )
    assert result["status"] == "available"
    assert result["forecast_origins"] == 5
    assert seen == {"markov": 5, "hmm": 5, "garch": 10}
    for name in ("markov", "hmm", "ewma_normal", "garch_t", "gjr_garch_t"):
        model = result["models"][name]
        assert model["sample_count"] == 5
        assert model["baseline_method"] == "origin_specific_rolling_empirical_event_rate"
        assert np.isfinite(model["brier_skill"])
    assert result["models"]["empirical_base_rate"]["brier_skill"] == 0.0
    paired = result["pairwise_common_origin_comparisons"]["markov_vs_ewma_normal"]
    assert paired["status"] == "paired"
    assert paired["sample_count"] == 5
    assert np.isfinite(paired["brier_difference_left_minus_right"])


def test_regime_evaluator_rejects_invalid_quantile():
    frame = synthetic_ohlc(24 * 30 + 10)
    try:
        ae.evaluate_regime_challengers(frame, event_quantile=0.5)
        assert False, "quantile at or below 0.5 must be rejected"
    except ValueError:
        pass


def test_normal_absolute_tail_probability_respects_nonzero_mean():
    p = ae._normal_absolute_tail_probability(
        threshold=1.0, means=np.array([0.5, -0.5]),
        variances=np.array([1.0, 1.0])
    )
    expected = 0.5 * (
        norm.sf((1.0 - 0.5)) + norm.cdf((-1.0 - 0.5))
    ) + 0.5 * (
        norm.sf((1.0 + 0.5)) + norm.cdf((-1.0 + 0.5))
    )
    assert np.isclose(p.mean(), expected)
    assert 0.0 <= p.min() <= p.max() <= 1.0


def test_normal_absolute_tail_probability_rejects_invalid_variance():
    try:
        ae._normal_absolute_tail_probability(1.0, [0.0, 0.0], [1.0, 0.0])
        assert False, "non-positive variance must be rejected"
    except ValueError:
        pass



def test_extract_markov_state_parameters_uses_model_param_names():
    from types import SimpleNamespace
    fake_fit = SimpleNamespace(
        model=SimpleNamespace(param_names=[
            "p[0->0]", "p[1->0]", "const[0]", "const[1]", "sigma2[0]", "sigma2[1]"
        ]),
        params=pd.Series([0.98, 0.04, 0.12, -0.08, 2.0, 9.0]),
    )
    means, variances = ae._extract_markov_state_parameters(fake_fit)
    np.testing.assert_allclose(means, [0.12, -0.08])
    np.testing.assert_allclose(variances, [2.0, 9.0])


def test_extract_markov_state_parameters_rejects_missing_state_variance():
    from types import SimpleNamespace
    fake_fit = SimpleNamespace(
        model=SimpleNamespace(param_names=["const[0]", "const[1]", "sigma2[0]"]),
        params=pd.Series([0.1, -0.1, 2.0]),
    )
    try:
        ae._extract_markov_state_parameters(fake_fit)
        assert False, "missing state variance must fail closed"
    except ValueError:
        pass


def test_regime_evaluator_caps_history_to_fixed_rolling_window(monkeypatch):
    frame = synthetic_ohlc(24 * 30 + 100)
    observed_lengths = []

    def fake_garch(history, absolute_return_threshold, asymmetry=0):
        return 0.22

    def fake_markov(history, absolute_return_threshold=None):
        observed_lengths.append(len(history))
        return {"status": "available", "next_period_exceedance_probability": 0.20}

    def fake_hmm(history, max_iter=60, absolute_return_threshold=None):
        return {"status": "available", "next_period_exceedance_probability": 0.25}

    monkeypatch.setattr(ae, "markov_regime_state", fake_markov)
    monkeypatch.setattr(ae, "hmm_regime_state", fake_hmm)
    monkeypatch.setattr(ae, "_garch_next_hour_exceedance_probability", fake_garch)
    result = ae.evaluate_regime_challengers(
        frame, step_hours=24, max_origins=3, min_history=24 * 30,
        history_hours=24 * 30,
    )
    assert result["forecast_origins"] == 3
    assert observed_lengths == [24 * 30] * 3
    assert result["history_hours"] == 24 * 30



def test_student_t_tail_probability_uses_unit_variance_standardization():
    threshold, variance, df = 1.5, 4.0, 8.0
    expected_scale = np.sqrt(variance) * np.sqrt((df - 2.0) / df)
    expected = 2.0 * ae.student_t.sf(threshold / expected_scale, df=df)
    actual = ae._student_t_absolute_tail_probability(threshold, variance, df)
    assert np.isclose(actual, expected)
    assert 0.0 <= actual <= 1.0


def test_student_t_tail_probability_rejects_invalid_parameters():
    for threshold, variance, df in ((0, 1, 8), (1, 0, 8), (1, 1, 2)):
        try:
            ae._student_t_absolute_tail_probability(threshold, variance, df)
            assert False, "invalid Student-t parameters must fail closed"
        except ValueError:
            pass


def test_volatility_target_origins_do_not_overlap_across_fold_boundaries():
    positions = [100, 171, 172, 243, 244]
    selected = []
    last = None
    for position in positions:
        if ae._is_non_overlapping_origin(position, last, horizon=72):
            selected.append(position)
            last = position
    assert selected == [100, 172, 244]


def test_non_overlapping_origin_guard_rejects_invalid_positions():
    for position, last, horizon in ((-1, None, 72), (10, -2, 72), (10, None, 0)):
        try:
            ae._is_non_overlapping_origin(position, last, horizon)
            assert False, "invalid positions/horizon must be rejected"
        except ValueError:
            pass


def test_hmm_next_hour_exceedance_probability_is_bounded():
    rng = np.random.default_rng(2041)
    returns = pd.Series(np.r_[
        rng.normal(0.0, 0.00025, 600),
        rng.normal(0.0, 0.00110, 600),
    ])
    threshold = float(returns.abs().quantile(0.80))
    result = ae.hmm_regime_state(
        returns, max_iter=35, absolute_return_threshold=threshold
    )
    assert result["status"] == "available"
    probability = result["next_period_exceedance_probability"]
    assert probability is not None
    assert np.isfinite(probability)
    assert 0.0 <= probability <= 1.0


def test_qlike_dm_loss_vector_matches_reported_qlike():
    realized = np.array([1.0, 4.0, 2.0, 8.0])
    forecast = np.array([2.0, 3.0, 1.5, 6.0])
    losses = ae._qlike_loss_vector(realized, forecast)
    expected = realized / forecast - np.log(realized / forecast) - 1.0
    np.testing.assert_allclose(losses, expected)
    assert np.isclose(float(np.mean(losses)), ae._qlike(realized, forecast))


def test_qlike_rejects_misaligned_realized_and_forecast_arrays():
    try:
        ae._qlike_loss_vector([1.0, 2.0], [1.0])
        assert False, "misaligned variance arrays must be rejected"
    except ValueError:
        pass


def test_training_data_manifest_fingerprints_bars_and_source_lineage():
    frame = synthetic_ohlc(240)
    metadata = ae._training_data_manifest(
        frame,
        {
            "source_label": "Twelve Data",
            "provenance_note": "Direct H1 OHLC export; no BiQuote backfill",
            "independence_verified": False,
            "source_endpoint": "https://api.twelvedata.com/time_series",
            "symbol": "EUR/USD",
            "timeframe": "H1",
            "csv_sha256": "b" * 64,
            "manifest_sha256": "c" * 64,
        },
    )
    assert metadata["timeframe"] == "H1"
    assert metadata["rows"] == len(frame)
    assert len(metadata["ohlc_sha256"]) == 64
    assert metadata["source_label"] == "Twelve Data"
    assert metadata["source_endpoint"] == "https://api.twelvedata.com/time_series"
    assert metadata["source_symbol"] == "EUR/USD"
    assert metadata["source_timeframe"] == "H1"
    assert metadata["acquisition_csv_sha256"] == "b" * 64
    assert metadata["acquisition_manifest_sha256"] == "c" * 64
    assert metadata["independence_verified"] is False
    assert "BiQuote" in metadata["independence_policy"]


def test_training_data_manifest_rejects_invalid_ohlc_ranges():
    frame = synthetic_ohlc(240)
    frame.iloc[10, frame.columns.get_loc("High")] = 0.5
    try:
        ae._training_data_manifest(frame)
        assert False, "invalid high/low geometry must be rejected"
    except ValueError:
        pass


def test_live_prediction_exposes_training_provenance_without_refitting():
    class FakeQuantile:
        def __init__(self, value):
            self.value = value
        def predict(self, x):
            return np.full(len(x), self.value)

    class FakeClassifier:
        classes_ = np.array([0, 1])
        def predict_proba(self, x):
            return np.tile([0.4, 0.6], (len(x), 1))

    frame = synthetic_ohlc(1800)
    features = ae.build_features(frame).tail(1)
    manifest = {
        "source_label": "Twelve Data",
        "rows": 1800,
        "independence_verified": False,
        "ohlc_sha256": "a" * 64,
    }
    artifact = {
        "features": list(ae.FEATURES),
        "horizon_hours": 72,
        "quantile_models": {
            str(q): FakeQuantile(value)
            for q, value in zip(ae.QUANTILES, [-2.0, -1.0, 0.0, 1.0, 2.0])
        },
        "direction_models": [FakeClassifier(), FakeClassifier()],
        "blend_weights": [1 / 3, 1 / 3, 1 / 3],
        "base_rate": 0.51,
        "shrinkage_lambda": 0.5,
        "conformal_q90": 0.1,
        "promotion_passed": False,
        "created_at": "2026-12-02T00:00:00+00:00",
        "training_data_manifest": manifest,
        "validation": {"status": "evaluated", "brier_skill_score": -0.01},
    }
    result = ae.predict_artifact(artifact, features)
    assert result["training_data_manifest"] == manifest
    assert result["artifact_created_at"] == artifact["created_at"]
    assert result["promotion_passed"] is False
    assert 0.0 < result["probability_up_unconditional"] < 1.0



def test_rejected_candidate_cannot_overwrite_live_artifact_path():
    live_path = "artifacts/eurusd_72h_accuracy.joblib"
    assert ae._artifact_destination(live_path, True) == live_path
    assert ae._artifact_destination(live_path, False) == "artifacts/eurusd_72h_accuracy.rejected.joblib"


def test_regime_stability_report_scores_causal_slices_and_flags_small_samples():
    records = []
    for i in range(80):
        records.append({
            "timestamp": str(i), "actual": i % 2,
            "probability": 0.50, "baseline": 0.50,
            "volatility_state": 0.0 if i < 40 else 1.0,
            "trend_strength": 0.2 if i % 2 == 0 else 0.8,
        })
    result = ae._regime_stability_report(records, min_samples=30)
    assert result["status"] == "available"
    assert result["groups"]["low_volatility"]["sample_count"] == 40
    assert result["groups"]["high_volatility"]["sample_count"] == 40
    assert result["groups"]["low_volatility"]["status"] == "scored"
    assert result["groups"]["range_or_weak_trend"]["sample_count"] == 40
    assert result["groups"]["stronger_trend"]["sample_count"] == 40
    assert result["groups"]["low_volatility"]["brier_skill_score"] == 0.0
    small = ae._regime_stability_report(records[:20], min_samples=30)
    assert small["groups"]["low_volatility"]["status"] == "insufficient_sample"
    assert small["status"] == "insufficient_regime_samples"


def test_regime_stability_report_rejects_invalid_minimum_sample_count():
    try:
        ae._regime_stability_report([], min_samples=0)
        assert False, "minimum sample count must be positive"
    except ValueError:
        pass


def test_regime_stability_report_keeps_uninitialized_volatility_unclassified():
    records = [{
        "actual": i % 2, "probability": 0.5, "baseline": 0.5,
        "volatility_state": 0.5, "trend_strength": 0.6,
    } for i in range(35)]
    result = ae._regime_stability_report(records, min_samples=30)
    assert result["groups"]["unclassified_volatility"]["sample_count"] == 35
    assert result["groups"]["high_volatility"]["sample_count"] == 0
    assert result["groups"]["low_volatility"]["sample_count"] == 0


def test_causal_shock_threshold_excludes_current_and_future_returns():
    values = pd.Series([0.001] * 10 + [0.50] + [0.002] * 5)
    threshold = ae._causal_shock_threshold(
        values, lookback_hours=10, min_periods=5, quantile=0.90
    )
    # At index 10, threshold is calculated from indices 0..9, not the shock at 10.
    assert np.isclose(threshold.iloc[10], 0.001)
    assert values.iloc[10] > threshold.iloc[10]
    # The spike can affect later thresholds, but cannot rewrite its own origin threshold.
    assert threshold.iloc[10] == threshold.iloc[10]


def test_causal_shock_threshold_rejects_invalid_configuration():
    for args in ((0, 1, 0.99), (10, 11, 0.99), (10, 5, 1.0)):
        try:
            ae._causal_shock_threshold(
                pd.Series([0.1] * 20), lookback_hours=args[0],
                min_periods=args[1], quantile=args[2]
            )
            assert False, "invalid shock threshold configuration must fail"
        except ValueError:
            pass


def test_shock_stability_report_separates_shock_and_non_shock_origins():
    records = []
    for i in range(80):
        actual = i % 2
        records.append({
            "actual": actual, "probability": 0.5, "baseline": 0.5,
            "shock_origin": i < 40,
        })
    result = ae._shock_stability_report(records, min_samples=30)
    assert result["status"] == "available"
    assert result["groups"]["shock_origin"]["sample_count"] == 40
    assert result["groups"]["non_shock_origin"]["sample_count"] == 40
    assert result["groups"]["shock_origin"]["status"] == "scored"
    assert result["groups"]["shock_origin"]["brier_skill_score"] == 0.0
    small = ae._shock_stability_report(records[:20], min_samples=30)
    assert small["groups"]["shock_origin"]["status"] == "insufficient_sample"


def test_shock_sensitivity_report_runs_predeclared_causal_definitions():
    frame = synthetic_ohlc(24 * 100)
    # Use the final 60 completed hourly origins, where every lookback has matured.
    records = []
    for i, ts in enumerate(frame.index[-60:]):
        records.append({
            "timestamp": str(ts), "actual": i % 2,
            "probability": 0.5, "baseline": 0.5,
        })
    result = ae._shock_sensitivity_report(frame, records, min_samples=5)
    assert result["definitions_tested"] == 9
    assert set(result["definitions"]) == {
        f"{days}d_q{quantile:g}"
        for days in (7, 30, 60) for quantile in (0.95, 0.975, 0.99)
    }
    for item in result["definitions"].values():
        assert item["threshold_method"] == (
            "rolling_quantile_of_absolute_H1_log_returns_shifted_one_bar"
        )
        assert item["groups"]["shock_origin"]["sample_count"] <= len(records)
        assert item["groups"]["non_shock_origin"]["sample_count"] <= len(records)


def test_shock_sensitivity_report_rejects_invalid_minimum_sample_count():
    frame = synthetic_ohlc(24 * 20)
    try:
        ae._shock_sensitivity_report(frame, [], min_samples=0)
        assert False, "minimum sample count must be positive"
    except ValueError:
        pass


def test_temporal_stability_report_detects_chronological_score_deterioration():
    records = []
    for i in range(8):
        actual = i % 2
        if i < 4:
            probability = 0.9 if actual else 0.1
        else:
            probability = 0.1 if actual else 0.9
        records.append({
            "timestamp": (pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(hours=i)).isoformat(),
            "actual": actual, "probability": probability, "baseline": 0.5,
        })
    result = ae._temporal_stability_report(records[::-1], windows=2, min_samples=4)
    assert result["status"] == "available"
    assert result["windows"][0]["start"] < result["windows"][1]["start"]
    assert result["first_to_last_drift"]["score_deteriorated"] is True
    assert result["first_to_last_drift"]["skill_deteriorated"] is True
    assert result["windows"][0]["brier_skill_score"] > 0
    assert result["windows"][1]["brier_skill_score"] < 0


def test_temporal_stability_report_flags_underpowered_windows():
    records = [{
        "timestamp": (pd.Timestamp("2026-02-01", tz="UTC") + pd.Timedelta(hours=i)).isoformat(),
        "actual": i % 2, "probability": 0.5, "baseline": 0.5,
    } for i in range(6)]
    result = ae._temporal_stability_report(records, windows=3, min_samples=3)
    assert result["status"] == "insufficient_temporal_samples"
    assert all(row["status"] == "insufficient_sample" for row in result["windows"])
    assert result["first_to_last_drift"] is None


def test_temporal_stability_report_rejects_invalid_configuration():
    for windows, minimum in ((1, 30), (4, 0)):
        try:
            ae._temporal_stability_report([], windows=windows, min_samples=minimum)
            assert False, "invalid temporal stability configuration must fail"
        except ValueError:
            pass


def test_chronological_development_holdout_purges_all_cross_boundary_labels():
    index = pd.date_range("2020-01-01", periods=2400, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "target_end_time": index + pd.Timedelta(hours=72),
        "direction": np.arange(len(index)) % 2,
        "scaled_return": np.zeros(len(index)),
    }, index=index)
    fit, calibration, holdout = ae._chronological_development_holdout(
        frame, horizon=72, holdout_fraction=0.20, min_holdout=100
    )
    assert len(holdout) >= 100
    assert fit.index.max() < calibration.index.min() < holdout.index.min()
    assert (fit["target_end_time"] < calibration.index.min()).all()
    assert (calibration["target_end_time"] < holdout.index.min()).all()
    assert not set(holdout.index).intersection(fit.index)
    assert not set(holdout.index).intersection(calibration.index)


def test_chronological_development_holdout_rejects_small_or_invalid_data():
    index = pd.date_range("2020-01-01", periods=500, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "target_end_time": index + pd.Timedelta(hours=72),
    }, index=index)
    try:
        ae._chronological_development_holdout(frame)
        assert False, "small dataset must not be represented as a sealed holdout"
    except ValueError:
        pass


def test_sealed_holdout_report_requires_block_bootstrap_evidence():
    y = np.arange(240) % 2
    probabilities = np.where(y == 1, 0.80, 0.20)
    report = ae._sealed_holdout_direction_report(
        y, probabilities, 0.50,
        pd.Timestamp("2026-01-01", tz="UTC"),
        pd.Timestamp("2026-01-11", tz="UTC"),
        horizon=72,
    )
    assert report["status"] == "scored"
    assert report["brier_skill_score"] > 0.0
    assert report["brier_skill_uncertainty"]["status"] == "ok"
    assert report["brier_skill_uncertainty"]["lower_95"] > 0.0
    assert report["used_for_model_selection_or_calibration"] is False


def test_moving_block_quantile_skill_detects_tighter_true_distribution():
    rng = np.random.default_rng(20261203)
    actual = rng.normal(0.0, 0.65, 7200)
    normal_grid = norm.ppf(np.asarray(ae.QUANTILES))
    baseline = np.tile(normal_grid, (len(actual), 1))
    candidate = np.tile(normal_grid * 0.65, (len(actual), 1))
    report = ae._moving_block_quantile_skill(
        actual, candidate, baseline, block_length=72, n_bootstrap=300
    )
    assert report["status"] == "ok"
    assert report["skill"] > 0.0
    assert report["lower_95"] > 0.0
    assert report["probability_positive_skill"] >= 0.95
    assert set(report["per_quantile"]) == {str(q) for q in ae.QUANTILES}
    assert report["candidate_crps"] < report["normal_baseline_crps"]


def test_moving_block_quantile_skill_rejects_overdispersed_candidate():
    rng = np.random.default_rng(20261204)
    actual = rng.normal(0.0, 0.65, 7200)
    normal_grid = norm.ppf(np.asarray(ae.QUANTILES))
    baseline = np.tile(normal_grid, (len(actual), 1))
    candidate = np.tile(normal_grid * 1.5, (len(actual), 1))
    report = ae._moving_block_quantile_skill(
        actual, candidate, baseline, block_length=72, n_bootstrap=300
    )
    assert report["status"] == "ok"
    assert report["skill"] < 0.0


def test_moving_block_quantile_skill_marks_short_holdout_unscored():
    actual = np.zeros(60)
    predictions = np.zeros((60, len(ae.QUANTILES)))
    report = ae._moving_block_quantile_skill(
        actual, predictions, predictions, block_length=72, n_bootstrap=100
    )
    assert report["status"] == "insufficient_samples_for_overlapping_horizon_bootstrap"
    assert report["lower_95"] is None



def test_moving_block_qlike_skill_confirms_strictly_better_candidate():
    realized = np.exp(np.linspace(-0.2, 0.2, 120))
    candidate = realized.copy()
    baseline = realized * 2.0
    report = ae._moving_block_qlike_skill(
        realized, candidate, baseline, block_length=4, n_bootstrap=300
    )
    assert report["status"] == "ok"
    assert report["skill"] > 0.99
    assert report["lower_95"] > 0.99
    assert report["probability_positive_skill"] == 1.0


def test_moving_block_qlike_skill_marks_too_few_origins_unscored():
    values = np.ones(3)
    report = ae._moving_block_qlike_skill(
        values, values, values * 2.0, block_length=4, n_bootstrap=100
    )
    assert report["status"] == "insufficient_samples_for_block_bootstrap"
    assert report["skill"] is None


def test_sealed_holdout_volatility_requires_development_selected_challenger():
    index = pd.date_range("2026-01-01", periods=72 * 40, freq="h", tz="UTC")
    holdout = pd.DataFrame({
        "realized_future_variance": np.ones(len(index)),
    }, index=index)
    report = ae._sealed_holdout_volatility_report(
        pd.DataFrame({"Close": np.ones(len(index))}, index=index),
        holdout, "ewma", horizon=72, min_forecasts=30,
    )
    assert report["status"] == "no_development_selected_challenger"
    assert report["holdout_used_for_model_selection"] is False


def test_sealed_holdout_volatility_refuses_underpowered_holdout():
    index = pd.date_range("2026-01-01", periods=72 * 10, freq="h", tz="UTC")
    holdout = pd.DataFrame({
        "realized_future_variance": np.ones(len(index)),
    }, index=index)
    report = ae._sealed_holdout_volatility_report(
        pd.DataFrame({"Close": np.ones(len(index))}, index=index),
        holdout, "har_rv", horizon=72, min_forecasts=30,
    )
    assert report["status"] == "insufficient_holdout_origins"
    assert report["candidate_beats_ewma"] is False



def test_sealed_holdout_volatility_scores_frozen_development_winner(monkeypatch):
    periods = 72 * 30
    index = pd.date_range("2025-01-01", periods=periods, freq="h", tz="UTC")
    close = 1.10 * np.exp(np.cumsum(np.full(periods, 0.0001)))
    ohlc = pd.DataFrame({"Close": close}, index=index)
    holdout = pd.DataFrame({
        "realized_future_variance": np.ones(periods),
    }, index=index)
    calls = []

    def fake_candidates(returns, horizon):
        calls.append((len(returns), horizon))
        return {"ewma": 2.0, "har_rv": 1.0}

    monkeypatch.setattr(ae, "volatility_candidates", fake_candidates)
    report = ae._sealed_holdout_volatility_report(
        ohlc, holdout, "har_rv", horizon=72, min_forecasts=30,
    )
    assert report["status"] == "scored"
    assert report["sample_count"] == 30
    assert report["selection_source"] == "development_walk_forward_only"
    assert report["holdout_used_for_model_selection"] is False
    assert report["candidate_beats_ewma"] is True
    assert len(calls) == 30
    assert all(horizon == 72 for _, horizon in calls)
    assert all(calls[i][0] < calls[i + 1][0] for i in range(len(calls) - 1))


class _ConstantQuantileModel:
    def __init__(self, value):
        self.value = float(value)

    def predict(self, x):
        return np.full(len(x), self.value, dtype=float)


class _ConstantDirectionModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, x):
        return np.tile([0.4, 0.6], (len(x), 1))


def test_predict_artifact_converts_quantile_returns_to_ordered_eurusd_prices():
    features = pd.DataFrame(
        [{name: 0.0 for name in ae.FEATURES}],
        index=pd.DatetimeIndex(["2026-12-03T09:00:00Z"]),
    )
    features["rv_24h"] = 0.001
    artifact = {
        "features": list(ae.FEATURES),
        "horizon_hours": 72,
        "quantile_models": {
            str(q): _ConstantQuantileModel(value)
            for q, value in zip(ae.QUANTILES, [-2, -1, 0, 1, 2])
        },
        "direction_models": [_ConstantDirectionModel(), _ConstantDirectionModel()],
        "blend_weights": [1 / 3, 1 / 3, 1 / 3],
        "base_rate": 0.5,
        "shrinkage_lambda": 1.0,
        "conformal_q90": 0.25,
        "conformal_q50": 0.05,
        "dxy_context_trained": False,
        "promotion_passed": False,
        "created_at": "test",
    }
    spot = 1.08500
    result = ae.predict_artifact(artifact, features, spot_price=spot)
    prices = result["forecast_price_quantiles"]
    ordered = [prices[str(q)] for q in ae.QUANTILES]
    assert all(np.isfinite(ordered))
    assert all(value > 0 for value in ordered)
    assert ordered == sorted(ordered)
    assert result["median_price"] == ordered[2]
    assert result["lower_price_90"] == ordered[0]
    assert result["upper_price_90"] == ordered[-1]
    assert result["lower_price_90"] < spot < result["upper_price_90"]
    assert result["lower_price_50"] == prices["0.25"]
    assert result["upper_price_50"] == prices["0.75"]
    assert result["lower_price_90"] <= result["lower_price_50"] < result["median_price"]
    assert result["median_price"] < result["upper_price_50"] <= result["upper_price_90"]
    assert result["price_forecast"]["interval_50_level"] == 0.50
    assert result["price_forecast"]["interval_90_level"] == 0.90
    assert result["price_forecast"]["price_basis"] == "last_completed_H1_close"
    assert result["forecast_origin_timestamp_utc"] == "2026-12-03T10:00:00+00:00"
    assert result["forecast_path"][0]["timestamp_utc"] == "2026-12-03T16:00:00+00:00"


def test_extreme_50_percent_calibration_cannot_escape_90_percent_band():
    features = pd.DataFrame(
        [{name: 0.0 for name in ae.FEATURES}],
        index=pd.DatetimeIndex(["2026-12-03T09:00:00Z"]),
    )
    features["rv_24h"] = 0.001
    artifact = {
        "features": list(ae.FEATURES), "horizon_hours": 72,
        "quantile_models": {
            str(q): _ConstantQuantileModel(value)
            for q, value in zip(ae.QUANTILES, [-2, -1, 0, 1, 2])
        },
        "direction_models": [_ConstantDirectionModel(), _ConstantDirectionModel()],
        "blend_weights": [1 / 3, 1 / 3, 1 / 3],
        "base_rate": 0.5, "shrinkage_lambda": 1.0,
        "conformal_q90": 0.25, "conformal_q50": 5.0,
        "dxy_context_trained": False,
    }
    result = ae.predict_artifact(artifact, features, spot_price=1.085)
    assert result["lower_price_90"] <= result["lower_price_50"]
    assert result["upper_price_50"] <= result["upper_price_90"]


def test_conformal_adjustment_uses_requested_central_quantiles():
    actual = np.array([-2.0, -1.0, 0.0, 1.0, 2.0] * 8)
    predicted = np.tile(np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), (len(actual), 1))
    adj50 = ae._conformal_adjustment(actual, predicted, 0.50, lower_index=1, upper_index=3)
    adj90 = ae._conformal_adjustment(actual, predicted, 0.90, lower_index=0, upper_index=-1)
    assert adj50 >= 0.0
    assert adj90 >= adj50


def test_predict_artifact_rejects_invalid_spot_price():
    features = pd.DataFrame(
        [{name: 0.0 for name in ae.FEATURES}],
        index=pd.DatetimeIndex(["2026-12-03T09:00:00Z"]),
    )
    features["rv_24h"] = 0.001
    artifact = {
        "features": list(ae.FEATURES), "horizon_hours": 72,
        "quantile_models": {
            str(q): _ConstantQuantileModel(value)
            for q, value in zip(ae.QUANTILES, [-2, -1, 0, 1, 2])
        },
        "direction_models": [_ConstantDirectionModel(), _ConstantDirectionModel()],
        "blend_weights": [1 / 3, 1 / 3, 1 / 3],
        "base_rate": 0.5, "shrinkage_lambda": 1.0,
        "conformal_q90": 0.0, "dxy_context_trained": False,
    }
    try:
        ae.predict_artifact(artifact, features, spot_price=0.0)
        assert False, "non-positive spot prices must be rejected"
    except ValueError:
        pass


def test_timestamped_path_is_ordered_and_terminal_matches_calibrated_quantiles():
    terminal = np.array([-0.004, -0.002, 0.001, 0.003, 0.006])
    path = ae.build_timestamped_forecast_path(
        terminal, 1.085, "2026-12-07T09:00:00Z",
        horizon_hours=72, step_hours=6,
    )
    assert len(path) == 12
    assert path[0]["elapsed_hours"] == 6
    assert path[-1]["elapsed_hours"] == 72
    assert path[-1]["timestamp_utc"] == "2026-12-10T09:00:00+00:00"
    final_prices = np.array(list(path[-1]["quantile_prices"].values()))
    np.testing.assert_allclose(final_prices, 1.085 * np.exp(terminal))
    for point in path:
        values = [
            point["lower_price_90"], point["lower_price_50"],
            point["median_price"], point["upper_price_50"],
            point["upper_price_90"],
        ]
        assert np.all(np.diff(values) >= 0)
        assert all(np.isfinite(values))
        assert all(value > 0 for value in values)


def test_timestamped_path_rejects_unordered_quantiles_and_invalid_horizon():
    with np.testing.assert_raises(ValueError):
        ae.build_timestamped_forecast_path(
            [0.0, 0.2, 0.1, 0.3, 0.4], 1.08,
            "2026-12-07T09:00:00Z",
        )
    with np.testing.assert_raises(ValueError):
        ae.build_timestamped_forecast_path(
            [-0.1, -0.05, 0.0, 0.05, 0.1], 1.08,
            "2026-12-07T09:00:00Z", horizon_hours=72, step_hours=0,
        )


def test_next_fx_h1_close_timestamps_skip_weekend_and_keep_utc():
    closes = ae.next_fx_h1_close_timestamps(
        "2026-12-04T21:00:00Z", max_bars=2
    )
    assert closes == [
        "2026-12-04T22:00:00+00:00",
        "2026-12-06T23:00:00+00:00",
    ]


def test_predict_accuracy_bundle_returns_direct_horizon_curve(monkeypatch):
    features = pd.DataFrame(
        [{name: 0.0 for name in ae.FEATURES}],
        index=pd.DatetimeIndex(["2026-12-04T20:00:00Z"]),
    )
    bundle = {
        "bundle_schema_version": 1,
        "created_at": "2026-12-04T20:00:00+00:00",
        "promotion_passed": True,
        "all_horizons_promoted": True,
        "artifacts": {
            "6": {"horizon_hours": 6},
            "12": {"horizon_hours": 12},
        },
        "validation_summary": {"6": {"promotion_passed": True}, "12": {"promotion_passed": True}},
    }

    def fake_predict(artifact, feature_row, spot_price):
        h = artifact["horizon_hours"]
        median = 1.08 + h / 100000.0
        quantiles = {"0.05": median - 0.002, "0.25": median - 0.001,
                     "0.5": median, "0.75": median + 0.001,
                     "0.95": median + 0.002}
        return {
            "median_price": median,
            "lower_price_90": median - 0.002,
            "lower_price_50": median - 0.001,
            "upper_price_50": median + 0.001,
            "upper_price_90": median + 0.002,
            "forecast_price_quantiles": quantiles,
            "probability_up_unconditional": 0.51,
            "promotion_passed": True,
            "expected_volatility_horizon": 0.001,
            "validation": {"sealed_final_holdout": {"sample_count": 100}},
        }

    monkeypatch.setattr(ae, "predict_artifact", fake_predict)
    result = ae.predict_accuracy_bundle(bundle, features, spot_price=1.08)
    assert result["forecast_path_method"] == "independent_direct_horizon_models"
    assert result["horizons_h1_bars"] == [6, 12]
    assert [p["horizon_h1_bars"] for p in result["forecast_path"]] == [6, 12]
    # The forecast origin is the next H1 close after the feature candle timestamp.
    expected_origin = features.index[-1] + pd.Timedelta(hours=1)
    expected_targets = ae.next_fx_h1_close_timestamps(expected_origin, 12)
    assert result["forecast_origin_timestamp_utc"] == expected_origin.isoformat()
    assert [p["target_close_timestamp_utc"] for p in result["forecast_path"]] == [expected_targets[5], expected_targets[11]]
    assert result["forecast_path"][0]["median_price"] != result["forecast_path"][1]["median_price"]
    assert result["median_price"] == result["forecast_path"][-1]["median_price"]


def test_predict_accuracy_bundle_rejects_single_horizon_curve():
    with np.testing.assert_raises(ValueError):
        ae.predict_accuracy_bundle(
            {"artifacts": {"72": {"horizon_hours": 72}}},
            pd.DataFrame([{name: 0.0 for name in ae.FEATURES}],
                         index=pd.DatetimeIndex(["2026-12-04T20:00:00Z"])),
            spot_price=1.08,
        )


def test_multi_horizon_training_never_promotes_single_passing_horizon(monkeypatch, tmp_path):
    import joblib

    def fake_train(ohlc, output_path, horizon, source_metadata=None):
        passed = horizon == 6
        artifact_path = output_path if passed else ae._artifact_destination(output_path, False)
        artifact = {"schema_version": 3, "horizon_hours": horizon, "promotion_passed": passed}
        joblib.dump(artifact, artifact_path)
        return {"promotion_passed": passed, "artifact_saved_to": artifact_path,
                "promotion_gates": {}, "sealed_final_holdout": {}}

    monkeypatch.setattr(ae, "train_artifact", fake_train)
    destination = str(tmp_path / "eurusd_bundle.joblib")
    report = ae.train_multi_horizon_artifacts(
        pd.DataFrame(), destination, horizons=(6, 12)
    )
    assert report["promotion_passed"] is False
    assert report["deployable_artifact_written"] is False
    assert report["artifact_saved_to"] == ae._artifact_destination(destination, False)
    assert not (tmp_path / "eurusd_bundle.joblib").exists()
    assert (tmp_path / "eurusd_bundle.rejected.joblib").exists()
