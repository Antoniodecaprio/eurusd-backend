"""Tests for timestamp-consistent Dukascopy midpoint candle construction."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import sys
from unittest.mock import Mock

import pandas as pd
import requests

import v6.dukascopy_data as provider


def _tick(timestamp, bid, ask):
    return SimpleNamespace(timestamp=timestamp, bid=bid, ask=ask)


def test_tick_aggregation_builds_true_midpoint_ohlc():
    start = datetime(2026, 12, 25, 10, 0, tzinfo=timezone.utc)
    ticks = [
        _tick(start, 1.1000, 1.1002),
        _tick(start + timedelta(minutes=2), 1.1020, 1.1022),
        _tick(start + timedelta(minutes=4), 1.0990, 1.0992),
        _tick(start + timedelta(minutes=6), 1.1010, 1.1012),
    ]
    frame = provider._aggregate_midpoint_ticks(
        ticks, "M15", now=start + timedelta(hours=1)
    )
    row = frame.iloc[0]
    assert row["Open"] == 1.1001
    assert row["High"] == 1.1021
    assert row["Low"] == 1.0991
    assert row["Close"] == 1.1011
    assert row["QuoteUpdates"] == 4


def test_fetches_same_timestamp_bid_ask_ticks_and_applies_chart_headers(monkeypatch):
    provider.reset_cache_for_tests()
    session = SimpleNamespace(send=Mock(return_value="sent"))
    duka = SimpleNamespace(create_session=Mock(return_value=session))
    def fetch_ticks(**kwargs):
        request = SimpleNamespace(headers={})
        assert kwargs["create_session"]().send(request) == "sent"
        assert request.headers["Origin"] == "https://chart.dukascopy.com"
        assert request.headers["Referer"] == "https://chart.dukascopy.com"
        start = kwargs["start"] + timedelta(hours=1)
        return [
            _tick(start, 1.1000, 1.1002),
            _tick(start + timedelta(minutes=2), 1.1020, 1.1022),
            _tick(start + timedelta(minutes=4), 1.0990, 1.0992),
            _tick(start + timedelta(minutes=6), 1.1010, 1.1012),
        ]
    duka.fetch_ticks = Mock(side_effect=fetch_ticks)
    monkeypatch.setitem(sys.modules, "dukascopy_python", duka)
    monkeypatch.setitem(
        sys.modules, "dukascopy_python.instruments",
        SimpleNamespace(I_EUR_USD="EUR/USD"),
    )

    frame = provider.fetch_candles("M15")
    assert not frame.empty
    assert frame.attrs["source"] == "Dukascopy historical bid/ask ticks"
    assert frame.attrs["price_component"] == "midpoint_from_same_timestamp_bid_ask_ticks"
    assert frame.attrs["historical_only"] is True
    assert frame.attrs["realtime_stream"] is False
    assert frame.attrs["tick_count"] >= 4
    assert duka.fetch_ticks.call_count >= 2
    assert duka.create_session.call_count == duka.fetch_ticks.call_count
    provider.reset_cache_for_tests()


def test_feed_v1_is_used_if_feed_v2_returns_403():
    from v6.dukascopy_data import _fetch_tick_chunk

    session = SimpleNamespace(send=Mock(return_value="sent"))
    duka = SimpleNamespace(create_session=Mock(return_value=session))
    calls = []
    def fetch_ticks(**kwargs):
        calls.append(kwargs["version"])
        request = SimpleNamespace(headers={})
        kwargs["create_session"]().send(request)
        if kwargs["version"] == 2:
            response = SimpleNamespace(status_code=403)
            raise requests.HTTPError("403 Client Error", response=response)
        return [_tick(kwargs["start"], 1.1, 1.1002)]
    duka.fetch_ticks = fetch_ticks
    start = datetime(2026, 12, 25, tzinfo=timezone.utc)
    ticks, version = _fetch_tick_chunk(duka, "EUR/USD", start, start + timedelta(days=1))
    assert version == 1
    assert calls == [2, 1]
    assert len(ticks) == 1


def test_unsupported_timeframe_is_rejected():
    try:
        provider.fetch_candles("M5")
    except ValueError as exc:
        assert "Unsupported Dukascopy timeframe" in str(exc)
    else:
        raise AssertionError("unsupported timeframe should fail")
