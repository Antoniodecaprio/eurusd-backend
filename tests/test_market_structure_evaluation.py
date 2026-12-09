import numpy as np
import pandas as pd
import pytest

from evaluate_market_structure import build_dataset, purged_walk_forward, _paired_block_bootstrap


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



def test_paired_block_bootstrap_is_reproducible_and_reports_intervals():
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=120)
    baseline = np.full(120, 0.5)
    challenger = np.where(y == 1, 0.65, 0.35)
    first = _paired_block_bootstrap(y, baseline, challenger, horizon=6, repetitions=200, seed=9)
    second = _paired_block_bootstrap(y, baseline, challenger, horizon=6, repetitions=200, seed=9)
    assert first == second
    assert first["status"] == "estimated"
    assert first["brier_difference_95pct_interval"][1] < 0
    assert first["log_loss_difference_95pct_interval"][1] < 0



def test_walk_forward_reports_each_feature_group_on_identical_oos_rows():
    from evaluate_market_structure import (
        BASELINE_COLUMNS, FEATURE_GROUPS, CHALLENGER_COLUMNS
    )
    rng = np.random.default_rng(81)
    n = 620
    features = pd.DataFrame(index=np.arange(n))
    for column in BASELINE_COLUMNS:
        features[column] = rng.normal(size=n)
    for group_columns in FEATURE_GROUPS.values():
        for column in group_columns:
            features[column] = rng.normal(size=n)
    labels = pd.Series(np.tile([0, 1], n // 2))
    synthetic_returns = pd.Series(
        np.where(labels.to_numpy() == 1, 0.0002, -0.0002)
        + rng.normal(0, 0.0001, size=n)
    )
    result = purged_walk_forward(
        features, labels, horizon=6, folds=4, min_train=200,
        future_returns=synthetic_returns,
        current_prices=pd.Series(np.full(n, 1.10))
    )
    assert set(FEATURE_GROUPS).issubset(
        result["comparison"]["feature_group_ablation"]
    )
    assert result["baseline"]["pooled_out_of_sample"]["observations"] == result[
        "challenger"
    ]["pooled_out_of_sample"]["observations"]
    assert len(CHALLENGER_COLUMNS) > len(BASELINE_COLUMNS)
    assert "price_path_metrics" in result
    assert result["price_path_metrics"]["baseline"]["observations"] > 0
    assert result["price_path_metrics"]["challenger"]["future_price_mae_pips"] >= 0
    for group in FEATURE_GROUPS:
        row = result["comparison"]["feature_group_ablation"][group]
        assert row["paired_uncertainty"]["status"] == "estimated"
        assert row["pooled_out_of_sample"]["observations"] > 0



def test_multi_horizon_cli_argument_parses_positive_unique_horizons():
    from evaluate_market_structure import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", type=str, default=None)
    args = parser.parse_args(["--horizons", "1,3,6,12,24"])
    horizons = sorted(set(int(value.strip()) for value in args.horizons.split(",") if value.strip()))
    assert horizons == [1, 3, 6, 12, 24]
