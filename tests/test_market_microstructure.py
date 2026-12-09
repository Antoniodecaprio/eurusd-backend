import numpy as np
import pandas as pd

from market_microstructure import analyze_market_structure


def synthetic_ohlc(n=180):
    index = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    x = np.arange(n, dtype=float)
    close = 1.10 + 0.0015 * np.sin(x / 4.0) + 0.000001 * x
    open_ = close - 0.0001 * np.cos(x / 3.0)
    high = np.maximum(open_, close) + 0.00035
    low = np.minimum(open_, close) - 0.00035
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close}, index=index)


def test_market_structure_is_explicitly_price_action_proxy_not_order_book():
    result = analyze_market_structure(synthetic_ohlc())
    assert result["status"] == "available"
    assert result["method"] == "OHLC_price_action_proxies"
    assert result["data_quality"]["true_order_book_available"] is False
    assert result["data_quality"]["executed_bid_ask_volume_available"] is False
    assert result["forecast_role"].endswith("not_used_to_change_probability_or_signal")


def test_pressure_proxy_is_bounded_and_has_explicit_semantics():
    pressure = analyze_market_structure(synthetic_ohlc())["pressure"]
    assert 0.0 <= pressure["close_location_value"] <= 1.0
    assert 0.0 <= pressure["body_fraction_of_range"] <= 1.0
    assert -1.0 <= pressure["signed_pressure_proxy"] <= 1.0
    assert pressure["interpretation"] in {
        "buying_pressure_proxy", "selling_pressure_proxy", "balanced_or_indeterminate"
    }


def test_missing_volume_is_reported_as_unavailable_not_zero():
    result = analyze_market_structure(synthetic_ohlc())
    assert result["data_quality"]["volume_confirmation_available"] is False
    assert result["absorption_proxy"]["volume_ratio_to_24bar_median"] is None


def test_invalid_or_insufficient_data_fails_closed():
    assert analyze_market_structure(pd.DataFrame())["status"] == "unavailable"
    short = analyze_market_structure(synthetic_ohlc(20))
    assert short["status"] == "insufficient_history"
    assert short["liquidity_zones"] == {"above": [], "below": []}


def test_nonpositive_or_invalid_candles_are_excluded():
    frame = synthetic_ohlc()
    frame.iloc[-1, frame.columns.get_loc("Close")] = -1.0
    result = analyze_market_structure(frame)
    assert result["status"] == "available"
    assert result["data_quality"]["valid_candles"] == len(frame) - 1
