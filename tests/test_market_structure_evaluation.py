import numpy as np
import pandas as pd
import pytest

from evaluate_market_structure import build_dataset, purged_walk_forward


def make_candles(n=900):
    index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    t = np.arange(n, dtype=float)
    close = 1.10 + 0.0008 * np.sin(t / 11.0) + 0.0000005 * t
    open_ = close - 0.00008 * np.cos(t / 5.0)
    high = np.maximum(open_, close) + 0.00025
    low = np.minimum(open_, close) - 0.00025
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}, index=index)


def test_dataset_uses_forward_horizon_only_for_labels():
    frame = make_candles(120)
    _, features, labels, future_returns = build_dataset(frame, horizon=4)
    assert len(features) == len(labels) == len(future_returns)
    assert features.index.max() < frame.index[-1]
    assert set(labels.unique()).issubset({0.0, 1.0})


def test_features_at_time_t_do_not_change_when_future_rows_change():
    frame = make_candles(140)
    _, first_features, _, _ = build_dataset(frame.iloc[:100], horizon=3)
    changed_future = frame.copy()
    changed_future.iloc[100:, changed_future.columns.get_loc("Close")] *= 1.03
    changed_future.iloc[100:, changed_future.columns.get_loc("High")] *= 1.03
    changed_future.iloc[100:, changed_future.columns.get_loc("Open")] *= 1.03
    changed_future.iloc[100:, changed_future.columns.get_loc("Low")] *= 1.03
    _, second_features, _, _ = build_dataset(changed_future.iloc[:100], horizon=3)
    common = first_features.index.intersection(second_features.index)
    pd.testing.assert_frame_equal(first_features.loc[common], second_features.loc[common])


def test_walk_forward_rejects_too_small_dataset():
    features = pd.DataFrame({
        "return_1": np.random.default_rng(2).normal(size=100),
        "return_3": np.random.default_rng(3).normal(size=100),
        "return_6": np.random.default_rng(4).normal(size=100),
        "return_12": np.random.default_rng(5).normal(size=100),
        "realized_vol_24": np.random.default_rng(6).normal(size=100),
        "pressure_proxy": np.zeros(100),
        "pressure_available": np.ones(100),
        "above_liquidity_atr": np.ones(100),
        "below_liquidity_atr": np.ones(100),
        "bullish_sweep": np.zeros(100),
        "bearish_sweep": np.zeros(100),
        "absorption_proxy": np.zeros(100),
        "absorption_available": np.ones(100),
    })
    labels = pd.Series(np.tile([0, 1], 50))
    with pytest.raises(ValueError):
        purged_walk_forward(features, labels, horizon=6, folds=5, min_train=300)
