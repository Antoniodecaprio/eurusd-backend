"""Regression tests for Yahoo Finance chart-API candle retrieval."""
from unittest.mock import Mock, patch

import pandas as pd

from v6.provider_comparison import _fetch_yahoo


def _chart_payload():
    return {
        "chart": {
            "result": [{
                "timestamp": [1798286400, 1798290000],
                "indicators": {"quote": [{
                    "open": [1.17, 1.171],
                    "high": [1.172, 1.173],
                    "low": [1.169, 1.170],
                    "close": [1.171, 1.172],
                    "volume": [None, None],
                }]},
            }],
            "error": None,
        }
    }


@patch("v6.provider_comparison.requests.get")
def test_yahoo_chart_api_returns_timestamped_ohlc(mock_get):
    response = Mock()
    response.json.return_value = _chart_payload()
    response.raise_for_status.return_value = None
    mock_get.return_value = response

    frame = _fetch_yahoo("H1", "60m", "730d")

    assert len(frame) == 2
    assert list(frame.columns[:4]) == ["Open", "High", "Low", "Close"]
    assert str(frame.index.tz) == "UTC"
    assert frame.attrs["source"] == "Yahoo Finance (chart API)"
    assert mock_get.call_args.kwargs["timeout"] == (4, 8)
    assert "EURUSD=X" in mock_get.call_args.args[0]


@patch("v6.provider_comparison.requests.get")
def test_yahoo_chart_api_fails_over_to_second_host(mock_get):
    first = Mock()
    first.raise_for_status.side_effect = RuntimeError("primary host unavailable")
    second = Mock()
    second.json.return_value = _chart_payload()
    second.raise_for_status.return_value = None
    mock_get.side_effect = [first, second]

    frame = _fetch_yahoo("M15", "15m", "60d")

    assert len(frame) == 2
    assert mock_get.call_count == 2
    assert "query2.finance.yahoo.com" in mock_get.call_args.args[0]


@patch("v6.provider_comparison.requests.get")
def test_yahoo_chart_api_rejects_empty_result_from_both_hosts(mock_get):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"chart": {"result": [], "error": None}}
    mock_get.return_value = response

    try:
        _fetch_yahoo("H1", "60m", "730d")
    except RuntimeError as exc:
        assert "both hosts" in str(exc)
        assert "no result" in str(exc)
    else:
        raise AssertionError("empty Yahoo chart response must not be treated as candles")
