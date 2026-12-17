import numpy as np
import pandas as pd
import pytest

from short_term_fan import build_conditional_fan_path


def _prices(n=900, seed=29):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    # Mild volatility clustering keeps the block-bootstrap test realistic.
    shocks = rng.normal(0.0, 0.00035, n)
    shocks[500:] *= 1.8
    close = 1.08 * np.exp(np.cumsum(shocks))
    return pd.Series(close, index=index, name="Close")


def _quantiles():
    return {
        "0.05": -0.012,
        "0.25": -0.004,
        "0.5": 0.001,
        "0.75": 0.006,
        "0.95": 0.014,
    }


def test_fan_path_is_deterministic_monotone_and_anchored():
    prices = _prices()
    first = build_conditional_fan_path(
        prices, prices.iloc[-1], _quantiles(), 0.001,
        horizon_bars=72, simulations=1000, seed=71,
    )
    second = build_conditional_fan_path(
        prices, prices.iloc[-1], _quantiles(), 0.001,
        horizon_bars=72, simulations=1000, seed=71,
    )
    assert first == second
    assert first["status"] == "candidate_not_independently_calibrated"
    assert len(first["path"]) == 72
    final = first["path"][-1]
    assert final["q05"] < final["q25"] < final["q50"] < final["q75"] < final["q95"]
    np.testing.assert_allclose(
        [final["q05"], final["q25"], final["q50"], final["q75"], final["q95"]],
        [prices.iloc[-1] * np.exp(_quantiles()[key])
         for key in ("0.05", "0.25", "0.5", "0.75", "0.95")],
        rtol=0.025,
        atol=0.00001,
    )


def test_fan_path_rejects_missing_or_invalid_terminal_distribution():
    prices = _prices()
    with pytest.raises(ValueError, match="five terminal quantiles"):
        build_conditional_fan_path(prices, prices.iloc[-1], {"0.05": -0.01}, 0.0)
    bad = _quantiles()
    bad["0.5"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        build_conditional_fan_path(prices, prices.iloc[-1], bad, 0.0)


def test_fan_path_rejects_insufficient_or_invalid_market_history():
    short = _prices(100)
    with pytest.raises(ValueError, match="Insufficient"):
        build_conditional_fan_path(short, short.iloc[-1], _quantiles(), 0.0)
    prices = _prices()
    with pytest.raises(ValueError, match="positive"):
        build_conditional_fan_path(prices, 0.0, _quantiles(), 0.0)
def test_fan_bootstrap_does_not_bridge_missing_hourly_candles():
    prices = _prices()
    full = build_conditional_fan_path(
        prices, prices.iloc[-1], _quantiles(), 0.001,
        horizon_bars=72, simulations=300, seed=19,
    )
    gapped_prices = prices.drop(prices.index[400])
    gapped = build_conditional_fan_path(
        gapped_prices, gapped_prices.iloc[-1], _quantiles(), 0.001,
        horizon_bars=72, simulations=300, seed=19,
    )
    assert gapped["volatility_matching"]["eligible_block_count"] < (
        full["volatility_matching"]["eligible_block_count"]
    )
    assert len(gapped["path"]) == 72
