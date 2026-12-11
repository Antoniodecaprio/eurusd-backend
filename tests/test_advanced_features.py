import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from advanced_features import build_advanced_feature_frame


def synthetic_ohlc(n=1100, seed=17):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.0007, n)
    close = 1.08 * np.exp(np.cumsum(returns))
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"Close": close}, index=index)


def test_all_advanced_models_produce_finite_live_features():
    frame = synthetic_ohlc()
    features, diagnostics = build_advanced_feature_frame(frame, calibration_size=500)
    expected = {
        "garch_conditional_vol", "egarch_conditional_vol",
        "kalman_drift", "kalman_innovation_z",
        "markov_low_vol_probability", "markov_high_vol_probability",
        "pca_factor_1", "pca_factor_2", "pca_factor_3",
    }
    assert set(features.columns) == expected
    assert set(diagnostics["models"]) == {"garch", "egarch", "kalman", "markov_regime_switching", "pca"}
    assert all(diagnostics["models"][name]["status"] in {"fitted", "filtered", "likelihood_fitted", "variance_ratio_fallback", "ewma_fallback", "quantile_initialized_fallback"} for name in diagnostics["models"])
    assert diagnostics["calibration_rows"] == 500
    assert features.iloc[-1].notna().all()
    assert features.iloc[-1]["markov_low_vol_probability"] + features.iloc[-1]["markov_high_vol_probability"] == pytest.approx(1.0)
    assert 0.0 <= features.iloc[-1]["markov_high_vol_probability"] <= 1.0
    assert features.iloc[-1]["garch_conditional_vol"] > 0
    assert features.iloc[-1]["egarch_conditional_vol"] > 0


def test_advanced_features_do_not_change_when_future_prices_are_modified():
    frame = synthetic_ohlc()
    altered = frame.copy()
    altered.iloc[850:, altered.columns.get_loc("Close")] *= np.exp(
        np.linspace(0.0, 0.12, len(altered)-850)
    )
    original_features, _ = build_advanced_feature_frame(frame, calibration_size=500)
    altered_features, _ = build_advanced_feature_frame(altered, calibration_size=500)
    pd.testing.assert_frame_equal(
        original_features.iloc[:850], altered_features.iloc[:850],
        check_exact=False, rtol=1e-9, atol=1e-12,
    )
