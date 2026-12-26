"""Tests for the authenticated OANDA v20 candle adapter."""
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import requests

import v6.oanda as provider


@pytest.fixture(autouse=True)
def reset_state():
    provider.reset_cache_for_tests()
    yield
    provider.reset_cache_for_tests()


def _payload():
    return {
        "candles": [
            {
                "time": "2026-11-25T09:00:00.000000000Z",
                "complete": True,
                "volume": 123,
                "mid": {"o": "1.1001", "h": "1.1004", "l": "1.0999", "c": "1.1002"},
            },
            {
                "time": "2026-11-25T10:00:00.000000000Z",
                "complete": False,
                "volume": 16,
                "mid": {"o": "1.1002", "h": "1.1008", "l": "1.1000", "c": "1.1007"},
            },
            {
                "time": "2026-11-25T08:00:00.000000000Z",
                "complete": True,
                "volume": 98,
                "mid": {"o": "1.0998", "h": "1.1002", "l": "1.0997", "c": "1.1001"},
            },
        ]
    }


def _response(status=200):
    response = Mock()
    response.status_code = status
    response.headers = {}
    response.json.return_value = _payload()
    return response


@patch("v6.oanda.requests.get")
def test_fetches_and_sorts_only_completed_midpoint_candles(mock_get):
    mock_get.return_value = _response()
    env = {
        "OANDA_API_TOKEN": "test-token",
        "OANDA_ACCOUNT_ID": "101-001-1234567-001",
        "OANDA_API_ENV": "practice",
    }
    with patch.dict("os.environ", env):
        frame = provider.fetch_candles("H1")

    assert len(frame) == 2
    assert frame.index.is_monotonic_increasing
    assert str(frame.index.tz) == "UTC"
    assert list(frame.columns[:4]) == ["Open", "High", "Low", "Close"]
    assert frame.attrs["source"] == "OANDA v20 (practice)"
    assert frame.attrs["price_component"] == "mid"
    assert "Volume" not in frame.columns
    assert frame["PriceCount"].tolist() == [98, 123]
    assert frame.attrs["activity_measure_column"] == "PriceCount"
    assert frame.attrs["activity_measure_semantics"] == "price_count"
    assert frame.attrs["activity_measure_definition"] == "number of prices created during the candle"
    assert frame.attrs["volume_semantics"] == "not_traded_volume"
    assert frame.attrs["traded_volume_available"] is False
    assert frame.attrs["centralized_traded_volume_available"] is False
    assert "api-fxpractice.oanda.com" in mock_get.call_args.args[0]
    assert mock_get.call_args.kwargs["params"]["granularity"] == "H1"
    assert mock_get.call_args.kwargs["params"]["price"] == "M"
    assert mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer test-token"



@patch("v6.oanda.requests.get")
def test_missing_or_invalid_oanda_price_count_is_not_fabricated_as_zero(mock_get):
    payload = _payload()
    payload["candles"][0]["volume"] = "not-a-count"
    payload["candles"][2].pop("volume")
    response = _response()
    response.json.return_value = payload
    mock_get.return_value = response
    env = {"OANDA_API_TOKEN": "test-token", "OANDA_ACCOUNT_ID": "test-account"}
    with patch.dict("os.environ", env):
        frame = provider.fetch_candles("H1")
    assert frame["PriceCount"].isna().all()
    assert "Volume" not in frame.columns
    assert frame.attrs["traded_volume_available"] is False

def test_missing_credentials_are_rejected():
    with patch.dict("os.environ", {}, clear=True):
        with pytest.raises(provider.OandaError, match="not configured"):
            provider.fetch_candles("H1")


@patch("v6.oanda.requests.get")
def test_429_sets_cooldown_and_suppresses_immediate_retry(mock_get):
    response = _response(429)
    response.headers = {"Retry-After": "90"}
    mock_get.return_value = response
    env = {"OANDA_API_TOKEN": "test-token", "OANDA_ACCOUNT_ID": "test-account"}
    with patch.dict("os.environ", env):
        with pytest.raises(provider.OandaRateLimitError, match="HTTP 429"):
            provider.fetch_candles("M15")
        with pytest.raises(provider.OandaRateLimitError, match="cooldown active"):
            provider.fetch_candles("M15")
    assert mock_get.call_count == 1


@patch("v6.oanda.requests.get")
def test_transient_timeout_enters_cooldown_and_suppresses_repeat(mock_get):
    mock_get.side_effect = requests.Timeout("network unavailable")
    env = {"OANDA_API_TOKEN": "test-token", "OANDA_ACCOUNT_ID": "test-account"}
    with patch.dict("os.environ", env):
        with pytest.raises(provider.OandaTransientError, match="timed out"):
            provider.fetch_candles("H1")
        with pytest.raises(provider.OandaCooldownError, match="cooldown active"):
            provider.fetch_candles("H1")
    assert mock_get.call_count == 1


@patch("v6.oanda.requests.get")
def test_auth_error_does_not_leak_token(mock_get):
    mock_get.return_value = _response(401)
    env = {"OANDA_API_TOKEN": "very-secret-token", "OANDA_ACCOUNT_ID": "test-account"}
    with patch.dict("os.environ", env):
        with pytest.raises(provider.OandaError) as caught:
            provider.fetch_candles("H1")
    assert "very-secret-token" not in str(caught.value)
