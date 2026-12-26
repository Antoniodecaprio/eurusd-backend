"""Regression tests for Yahoo Finance chart retrieval and rate-limit protection."""
from unittest.mock import Mock, patch

import pytest
import requests

import v6.provider_comparison as provider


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


@pytest.fixture(autouse=True)
def reset_yahoo_state():
    with provider._YAHOO_CACHE_LOCK:
        provider._YAHOO_CACHE.clear()
        provider._YAHOO_COOLDOWN_UNTIL = 0.0
        provider._YAHOO_COOLDOWN_REASON = None
        provider._YAHOO_429_STREAK = 0
    yield
    with provider._YAHOO_CACHE_LOCK:
        provider._YAHOO_CACHE.clear()
        provider._YAHOO_COOLDOWN_UNTIL = 0.0
        provider._YAHOO_429_STREAK = 0


@patch("v6.provider_comparison.requests.get")
def test_yahoo_chart_api_returns_timestamped_ohlc(mock_get):
    response = Mock()
    response.status_code = 200
    response.json.return_value = _chart_payload()
    response.raise_for_status.return_value = None
    mock_get.return_value = response

    frame = provider._fetch_yahoo("H1", "60m", "60d")

    assert len(frame) == 2
    assert list(frame.columns[:4]) == ["Open", "High", "Low", "Close"]
    assert str(frame.index.tz) == "UTC"
    assert frame.attrs["source"] == "Yahoo Finance (chart API)"
    assert mock_get.call_args.kwargs["timeout"] == (4, 8)
    assert "EURUSD=X" in mock_get.call_args.args[0]


@patch("v6.provider_comparison.requests.get")
def test_yahoo_chart_api_fails_over_on_non_rate_limit_transport_failure(mock_get):
    first = Mock()
    first.status_code = 503
    first.raise_for_status.side_effect = requests.HTTPError(
        "503 Service Unavailable", response=Mock(status_code=503)
    )
    second = Mock()
    second.status_code = 200
    second.json.return_value = _chart_payload()
    second.raise_for_status.return_value = None
    mock_get.side_effect = [first, second]

    frame = provider._fetch_yahoo("M15", "15m", "60d")

    assert len(frame) == 2
    assert mock_get.call_count == 2
    assert "query2.finance.yahoo.com" in mock_get.call_args.args[0]


@patch("v6.provider_comparison.requests.get")
def test_yahoo_429_does_not_trigger_second_host_or_immediate_retry(mock_get):
    response = Mock()
    response.status_code = 429
    response.headers = {"Retry-After": "120"}
    response.raise_for_status.side_effect = requests.HTTPError(
        "429 Too Many Requests", response=response
    )
    mock_get.return_value = response

    with pytest.raises(provider.YahooRateLimitError, match="HTTP 429"):
        provider._fetch_yahoo("H1", "60m", "60d")
    with pytest.raises(provider.YahooRateLimitError, match="cooldown active"):
        provider._fetch_yahoo("H1", "60m", "60d")

    assert mock_get.call_count == 1
    assert "query1.finance.yahoo.com" in mock_get.call_args.args[0]


@patch("v6.provider_comparison.requests.get")
def test_yahoo_long_retry_after_is_not_shortened(mock_get):
    response = Mock()
    response.status_code = 429
    response.headers = {"Retry-After": "1800"}
    response.raise_for_status.side_effect = requests.HTTPError(
        "429 Too Many Requests", response=response
    )
    mock_get.return_value = response

    with pytest.raises(provider.YahooRateLimitError, match="cooldown 1800s"):
        provider._fetch_yahoo("H1", "60m", "60d")

    assert provider._YAHOO_COOLDOWN_UNTIL - provider.time.monotonic() > 1700
    assert mock_get.call_count == 1


@patch("v6.provider_comparison.requests.get")
def test_yahoo_transient_failure_enters_cooldown_and_stops_repeated_requests(mock_get):
    mock_get.side_effect = requests.Timeout("provider timeout")

    with pytest.raises(RuntimeError, match="Yahoo Finance chart API failed"):
        provider._fetch_yahoo("H1", "60m", "60d")
    with pytest.raises(provider.YahooProviderCooldownError, match="cooldown active"):
        provider._fetch_yahoo("H1", "60m", "60d")

    assert mock_get.call_count == 2  # one attempt per hostname, then the circuit opens


@patch("v6.provider_comparison.requests.get")
def test_yahoo_transient_failure_uses_last_good_cache_with_original_timestamp(mock_get):
    success = Mock()
    success.status_code = 200
    success.json.return_value = _chart_payload()
    success.raise_for_status.return_value = None
    mock_get.side_effect = [
        success,
        requests.Timeout("query1 timeout"),
        requests.Timeout("query2 timeout"),
    ]

    with patch.dict(provider._YAHOO_CACHE_TTL_SECONDS, {"H1": 0}):
        first = provider._fetch_yahoo("H1", "60m", "60d")
        fallback = provider._fetch_yahoo("H1", "60m", "60d")

    assert mock_get.call_count == 3
    assert fallback.attrs["cache_status"] == "stale_if_error"
    assert fallback.attrs["stale_cache_fallback"] is True
    assert fallback.attrs["source_fetched_at_utc"] == first.attrs["source_fetched_at_utc"]


@patch("v6.provider_comparison.requests.get")
def test_successful_yahoo_response_is_cached(mock_get):
    response = Mock()
    response.status_code = 200
    response.json.return_value = _chart_payload()
    response.raise_for_status.return_value = None
    mock_get.return_value = response

    first = provider._fetch_yahoo("H1", "60m", "60d")
    second = provider._fetch_yahoo("H1", "60m", "60d")
    second.iloc[0, 0] = -1
    third = provider._fetch_yahoo("H1", "60m", "60d")

    assert mock_get.call_count == 1
    assert first.iloc[0, 0] == third.iloc[0, 0] == 1.17


@patch("v6.provider_comparison.requests.get")
def test_yahoo_chart_api_rejects_empty_result_from_both_hosts(mock_get):
    response = Mock()
    response.status_code = 200
    response.raise_for_status.return_value = None
    response.json.return_value = {"chart": {"result": [], "error": None}}
    mock_get.return_value = response

    with pytest.raises(RuntimeError, match="no result"):
        provider._fetch_yahoo("H1", "60m", "60d")
    assert mock_get.call_count == 2
