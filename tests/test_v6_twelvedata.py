"""Tests for Twelve Data candle cache, provenance and quota protection."""
from unittest.mock import Mock, patch

import pandas as pd
import pytest
import requests

import v6.twelvedata as provider


@pytest.fixture(autouse=True)
def reset_adapter_state():
    provider.reset_cache_for_tests()
    yield
    provider.reset_cache_for_tests()


def _payload():
    return {
        "meta": {"symbol": "EUR/USD", "interval": "1h"},
        "values": [
            {"datetime": "2026-11-25 09:00:00", "open": "1.1001",
             "high": "1.1004", "low": "1.0999", "close": "1.1002"},
            {"datetime": "2026-11-25 08:00:00", "open": "1.0998",
             "high": "1.1002", "low": "1.0997", "close": "1.1001"},
        ],
    }


def _success_response():
    response = Mock()
    response.status_code = 200
    response.headers = {"api-credits-used": "1", "api-credits-left": "7"}
    response.json.return_value = _payload()
    return response


@patch("v6.twelvedata.requests.get")
def test_success_is_cached_and_source_fetch_time_is_preserved(mock_get):
    mock_get.return_value = _success_response()
    with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}):
        first = provider.fetch_candles("H1")
        second = provider.fetch_candles("H1")

    assert mock_get.call_count == 1
    assert first.index.is_monotonic_increasing
    assert first.index.tz is not None
    assert first.attrs["cache_status"] == "miss"
    assert first.attrs["api_credits_used"] == 1
    assert first.attrs["api_credits_left"] == 7
    assert second.attrs["cache_status"] == "hit"
    assert second.attrs["source_fetched_at_utc"] == first.attrs["source_fetched_at_utc"]
    assert second.attrs["cache_age_seconds"] >= 0


@patch("v6.twelvedata.requests.get")
def test_http_429_respects_retry_after_and_suppresses_repeated_requests(mock_get):
    response = Mock()
    response.status_code = 429
    response.headers = {"Retry-After": "120", "api-credits-used": "8", "api-credits-left": "0"}
    response.json.return_value = {
        "code": 429, "message": "API credits per minute reached", "status": "error"
    }
    mock_get.return_value = response

    with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}):
        with pytest.raises(provider.TwelveDataRateLimitError, match="API credits per minute reached") as error:
            provider.fetch_candles("H1")
        assert "api_credits_used=8" in str(error.value)
        assert "api_credits_left=0" in str(error.value)
        assert provider._COOLDOWN_UNTIL - provider.monotonic() > 110
        with pytest.raises(provider.TwelveDataRateLimitError, match="cooldown active") as cooldown_error:
            provider.fetch_candles("H1")
        assert "API credits per minute reached" in str(cooldown_error.value)

    assert mock_get.call_count == 1


@patch("v6.twelvedata.requests.get")
def test_long_provider_retry_after_is_not_shortened_by_local_backoff(mock_get):
    response = Mock()
    response.status_code = 429
    response.headers = {"Retry-After": "1800"}
    mock_get.return_value = response

    with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}):
        with pytest.raises(provider.TwelveDataRateLimitError, match="HTTP 429"):
            provider.fetch_candles("M15")
    assert provider._COOLDOWN_UNTIL - provider.monotonic() > 1700
    assert mock_get.call_count == 1


@patch("v6.twelvedata.requests.get")
def test_expired_last_good_cache_is_returned_with_stale_provenance_after_429(mock_get):
    response_429 = Mock()
    response_429.status_code = 429
    response_429.headers = {"Retry-After": "120"}
    mock_get.side_effect = [_success_response(), response_429]

    with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.dict(
        provider._CACHE_TTL_SECONDS, {"H1": 0.0}
    ):
        first = provider.fetch_candles("H1")
        fallback = provider.fetch_candles("H1")

    assert mock_get.call_count == 2
    assert fallback.attrs["cache_status"] == "stale_if_error"
    assert fallback.attrs["stale_cache_fallback"] is True
    assert fallback.attrs["source_fetched_at_utc"] == first.attrs["source_fetched_at_utc"]
    assert "429" in fallback.attrs["last_fetch_error"]


@patch("v6.twelvedata.requests.get")
def test_local_per_minute_budget_prevents_excess_provider_requests(mock_get):
    mock_get.return_value = _success_response()
    env = {
        "TWELVE_DATA_KEY": "test-key",
        "TWELVE_DATA_REQUESTS_PER_MINUTE": "1",
        "TWELVE_DATA_DAILY_LIMIT": "800",
    }
    with patch.dict("os.environ", env):
        provider.fetch_candles("M15")
        with pytest.raises(provider.TwelveDataRateLimitError, match="minute budget reached"):
            provider.fetch_candles("H1")

    assert mock_get.call_count == 1


@patch("v6.twelvedata.requests.get")
def test_invalid_provider_credentials_enter_configuration_cooldown(mock_get):
    response = Mock()
    response.status_code = 401
    response.headers = {}
    response.json.return_value = {
        "code": 401, "message": "Invalid API key", "status": "error"
    }
    mock_get.return_value = response
    with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}):
        with pytest.raises(provider.TwelveDataConfigurationError, match="Invalid API key"):
            provider.fetch_candles("H1")
        with pytest.raises(provider.TwelveDataConfigurationError, match="cooldown active"):
            provider.fetch_candles("H1")
    assert mock_get.call_count == 1
    assert provider._COOLDOWN_UNTIL - provider.monotonic() > 290


@patch("v6.twelvedata.requests.get")
def test_transient_timeout_without_cache_suppresses_immediate_retries(mock_get):
    mock_get.side_effect = requests.Timeout("upstream timeout")
    with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}):
        with pytest.raises(provider.TwelveDataTransportError, match="timed out"):
            provider.fetch_candles("M15")
        with pytest.raises(provider.TwelveDataCooldownError, match="cooldown active"):
            provider.fetch_candles("M15")
    assert mock_get.call_count == 1


@patch("v6.twelvedata.requests.get")
def test_daily_basic_plan_limit_is_enforced_without_an_http_request(mock_get):
    today = provider.datetime.now(provider.timezone.utc).date()
    env = {
        "TWELVE_DATA_KEY": "test-key",
        "TWELVE_DATA_REQUESTS_PER_MINUTE": "8",
        "TWELVE_DATA_DAILY_LIMIT": "800",
    }
    with patch.dict("os.environ", env), patch.object(
        provider, "_DAILY_REQUEST_DATE", today
    ), patch.object(provider, "_DAILY_REQUEST_COUNT", 800):
        with pytest.raises(provider.TwelveDataRateLimitError, match="daily Basic-plan budget"):
            provider.fetch_candles("H1")
        with pytest.raises(provider.TwelveDataRateLimitError, match="cooldown active"):
            provider.fetch_candles("H1")
    mock_get.assert_not_called()


@patch("v6.twelvedata.requests.get")
def test_timeout_can_use_last_good_cache_but_preserves_original_fetch_time(mock_get):
    mock_get.side_effect = [_success_response(), requests.Timeout("upstream timeout")]

    with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.dict(
        provider._CACHE_TTL_SECONDS, {"H1": 0.0}
    ):
        first = provider.fetch_candles("H1")
        second = provider.fetch_candles("H1")

    assert mock_get.call_count == 2
    assert second.attrs["cache_status"] == "stale_if_error"
    assert second.attrs["source_fetched_at_utc"] == first.attrs["source_fetched_at_utc"]
    assert "TwelveDataTransportError" in second.attrs["last_fetch_error"]
