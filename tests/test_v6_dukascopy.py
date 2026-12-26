"""Regression tests for the optional Dukascopy historical feed adapter."""
from datetime import datetime, timezone
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pandas as pd

import v6.dukascopy_data as provider


def test_fetches_bid_and_ask_and_returns_midpoint(monkeypatch):
    provider.reset_cache_for_tests()
    stamp = datetime(2026, 12, 25, 10, tzinfo=timezone.utc)
    def candle(open_, high, low, close):
        return SimpleNamespace(timestamp=stamp, open=open_, high=high, low=low, close=close)

    session = SimpleNamespace(send=Mock(return_value="sent"))
    duka = SimpleNamespace(
        create_session=Mock(return_value=session),
        TimeUnit=SimpleNamespace(MINUTE="minute", HOUR="hour", DAY="day"),
        OfferSide=SimpleNamespace(BID="bid", ASK="ask"),
    )
    def fetch_candles(**kwargs):
        request = SimpleNamespace(headers={})
        assert kwargs["create_session"]().send(request) == "sent"
        assert request.headers["Origin"] == "https://chart.dukascopy.com"
        assert request.headers["Referer"] == "https://chart.dukascopy.com"
        if kwargs["offer_side"] == "bid":
            return [candle(1.1000, 1.1010, 1.0990, 1.1005)]
        return [candle(1.1002, 1.1012, 1.0992, 1.1007)]
    duka.fetch_candles = Mock(side_effect=fetch_candles)
    instruments = SimpleNamespace(I_EUR_USD="EUR/USD")
    monkeypatch.setitem(sys.modules, "dukascopy_python", duka)
    monkeypatch.setitem(sys.modules, "dukascopy_python.instruments", instruments)

    frame = provider.fetch_candles("H1")

    assert len(frame) == 1
    assert frame.iloc[0]["Open"] == 1.1001
    assert frame.iloc[0]["High"] == 1.1011
    assert frame.iloc[0]["Low"] == 1.0991
    assert frame.iloc[0]["Close"] == 1.1006
    assert frame.attrs["source"] == "Dukascopy historical feed"
    assert frame.attrs["historical_only"] is True
    assert frame.attrs["realtime_stream"] is False
    assert duka.fetch_candles.call_count == 2
    assert duka.create_session.call_count == 2
    provider.reset_cache_for_tests()


def test_unsupported_timeframe_is_rejected():
    try:
        provider.fetch_candles("M5")
    except ValueError as exc:
        assert "Unsupported Dukascopy timeframe" in str(exc)
    else:
        raise AssertionError("unsupported timeframe should fail")
