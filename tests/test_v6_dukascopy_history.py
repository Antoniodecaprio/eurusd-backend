from datetime import datetime, timezone
from types import SimpleNamespace
import sys

import pandas as pd

import v6.dukascopy_data as provider


def test_5000_bar_history_window_accounts_for_forex_weekends():
    now = datetime(2026, 12, 30, 12, tzinfo=timezone.utc)
    m15_start, _ = provider._history_window("M15", 5000, now)
    h1_start, _ = provider._history_window("H1", 5000, now)
    assert (now.replace(hour=0, minute=0) - m15_start).days >= 80
    assert (now.replace(hour=0, minute=0) - h1_start).days >= 300
    h4_start, _ = provider._history_window("H4", 5000, now)
    d1_start, _ = provider._history_window("D1", 5000, now)
    assert (now.replace(hour=0, minute=0) - h4_start).days >= 1200
    assert (now.replace(hour=0, minute=0) - d1_start).days >= 7000
    assert provider._TIME_UNIT_NAMES["H4"] == ("HOUR", 4)
    assert provider._TIME_UNIT_NAMES["D1"] == ("DAY", 1)


def test_native_bid_candle_adapter_preserves_exact_provider_ohlc(monkeypatch):
    start = datetime(2026, 12, 29, tzinfo=timezone.utc)
    session = SimpleNamespace(send=lambda request, **kwargs: "sent")
    duka = SimpleNamespace(
        __path__=[],
        TimeUnit=SimpleNamespace(HOUR="hour", MINUTE="minute"),
        OfferSide=SimpleNamespace(BID="bid"),
        create_session=lambda retries=1: session,
    )
    candle = SimpleNamespace(
        timestamp=start, open=1.08, high=1.09, low=1.07, close=1.085
    )
    calls = []

    def fetch_candles(**kwargs):
        calls.append(kwargs)
        return [candle]

    duka.fetch_candles = fetch_candles
    monkeypatch.setitem(sys.modules, "dukascopy_python.instruments", SimpleNamespace(I_EUR_USD="EUR-USD"))
    frame = provider._fetch_native_bid_candles(
        duka, "EUR/USD", "H1", limit=5000,
        start=start, end=datetime(2026, 12, 30, tzinfo=timezone.utc),
    )
    assert len(frame) == 1
    assert frame.iloc[0]["Open"] == 1.08
    assert calls[0]["instrument"] == "EUR-USD"
    assert calls[0]["offer_side"] == "bid"
    assert calls[0]["validate_instrument_name"] is True
    assert calls[0]["version"] == 1


def test_currency_derived_component_bars_use_conservative_ohlc_envelope(monkeypatch):
    duka = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "dukascopy_python", duka)
    stamps = pd.date_range("2026-12-20", periods=3, freq="h", tz="UTC")
    first = pd.DataFrame({
        "Open": [0.85, 0.86, 0.87],
        "High": [0.86, 0.87, 0.88],
        "Low": [0.84, 0.85, 0.86],
        "Close": [0.855, 0.865, 0.875],
    }, index=stamps)
    second = pd.DataFrame({
        "Open": [1.25, 1.26, 1.27],
        "High": [1.26, 1.27, 1.28],
        "Low": [1.24, 1.25, 1.26],
        "Close": [1.255, 1.265, 1.275],
    }, index=stamps)

    def fake_fetch(_duka, instrument, timeframe, **kwargs):
        return first.copy() if instrument == "EUR/GBP" else second.copy()

    monkeypatch.setattr(provider, "_fetch_native_bid_candles", fake_fetch)
    provider.reset_history_cache_for_tests()
    frame = provider.fetch_currency_derived_candles("GBP", "H1", limit=5000)
    assert len(frame) == 3
    assert abs(frame.iloc[0]["Open"] - (0.85 * 1.25)) < 1e-12
    assert abs(frame.iloc[0]["High"] - (0.86 * 1.26)) < 1e-12
    assert abs(frame.iloc[0]["Low"] - (0.84 * 1.24)) < 1e-12
    assert frame.attrs["model_eligible"] is False
    assert frame.attrs["high_low_semantics"].startswith("conservative component-bar envelope")
    provider.reset_history_cache_for_tests()


def test_jpy_component_ratio_uses_conservative_high_low_bounds(monkeypatch):
    duka = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "dukascopy_python", duka)
    stamps = pd.date_range("2026-12-20", periods=2, freq="h", tz="UTC")
    eurjpy = pd.DataFrame({
        "Open": [160.0, 161.0], "High": [161.0, 162.0],
        "Low": [159.0, 160.0], "Close": [160.5, 161.5],
    }, index=stamps)
    usdjpy = pd.DataFrame({
        "Open": [150.0, 151.0], "High": [151.0, 152.0],
        "Low": [149.0, 150.0], "Close": [150.5, 151.5],
    }, index=stamps)

    monkeypatch.setattr(
        provider, "_fetch_native_bid_candles",
        lambda _duka, instrument, timeframe, **kwargs:
            eurjpy.copy() if instrument == "EUR/JPY" else usdjpy.copy(),
    )
    provider.reset_history_cache_for_tests()
    frame = provider.fetch_currency_derived_candles("JPY", "H1", limit=5000)
    assert abs(frame.iloc[0]["High"] - (161.0 / 149.0)) < 1e-12
    assert abs(frame.iloc[0]["Low"] - (159.0 / 151.0)) < 1e-12
    provider.reset_history_cache_for_tests()


def test_chf_component_ratio_uses_conservative_high_low_bounds(monkeypatch):
    duka = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "dukascopy_python", duka)
    stamps = pd.date_range("2026-12-20", periods=2, freq="h", tz="UTC")
    eurchf = pd.DataFrame({
        "Open": [0.95, 0.96], "High": [0.96, 0.97],
        "Low": [0.94, 0.95], "Close": [0.955, 0.965],
    }, index=stamps)
    usdchf = pd.DataFrame({
        "Open": [0.88, 0.89], "High": [0.89, 0.90],
        "Low": [0.87, 0.88], "Close": [0.885, 0.895],
    }, index=stamps)

    monkeypatch.setattr(
        provider, "_fetch_native_bid_candles",
        lambda _duka, instrument, timeframe, **kwargs:
            eurchf.copy() if instrument == "EUR/CHF" else usdchf.copy(),
    )
    provider.reset_history_cache_for_tests()
    frame = provider.fetch_currency_derived_candles("CHF", "H1", limit=5000)
    assert abs(frame.iloc[0]["Open"] - (0.95 / 0.88)) < 1e-12
    assert abs(frame.iloc[0]["High"] - (0.96 / 0.87)) < 1e-12
    assert abs(frame.iloc[0]["Low"] - (0.94 / 0.89)) < 1e-12
    assert frame.attrs["provider_family"] == "currency_derived_dukascopy"
    assert frame.attrs["forecast_eligible"] is False
    provider.reset_history_cache_for_tests()
