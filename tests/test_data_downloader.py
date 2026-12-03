import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_eurusd_h1 as downloader


class FakeResponse:
    def __init__(self, payload, status_code=200, headers=None):
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


def test_normalize_values_validates_and_sorts_ohlc():
    values = [
        {"datetime": "2026-01-01 01:00:00", "open": "1.08", "high": "1.081",
         "low": "1.079", "close": "1.0805"},
        {"datetime": "2026-01-01 00:00:00", "open": "1.079", "high": "1.081",
         "low": "1.078", "close": "1.08"},
    ]
    frame = downloader._normalize_values(values)
    assert frame.index.is_monotonic_increasing
    assert list(frame.columns) == ["Open", "High", "Low", "Close"]
    assert len(frame) == 2


def test_normalize_values_rejects_invalid_high_low_geometry():
    values = [{
        "datetime": "2026-01-01 00:00:00", "open": "1.08", "high": "1.07",
        "low": "1.079", "close": "1.081",
    }]
    with pytest.raises(ValueError):
        downloader._normalize_values(values)


def test_download_history_uses_bounded_utc_h1_requests(monkeypatch):
    calls = []
    values = [
        {"datetime": "2026-01-01 00:00:00", "open": "1.08", "high": "1.081",
         "low": "1.079", "close": "1.0805"},
        {"datetime": "2026-01-01 01:00:00", "open": "1.0805", "high": "1.082",
         "low": "1.080", "close": "1.081"},
    ]

    def fake_get(url, params, timeout):
        calls.append((url, params, timeout))
        return FakeResponse({"meta": {"symbol": "EUR/USD", "interval": "1h"}, "values": values})

    monkeypatch.setattr(downloader.requests, "get", fake_get)
    frame, request_count = downloader.download_history(
        "not-a-real-key", "2026-01-01 00:00:00", "2026-01-01 02:00:00",
        chunk_days=1, sleep_seconds=0,
    )
    assert request_count == 1
    assert len(frame) == 2
    assert calls[0][1]["symbol"] == "EUR/USD"
    assert calls[0][1]["interval"] == "1h"
    assert calls[0][1]["timezone"] == "UTC"
    assert calls[0][1]["order"] == "asc"


def test_download_history_rejects_oversized_chunks():
    with pytest.raises(ValueError):
        downloader.download_history(
            "key", "2026-01-01", "2026-06-01", chunk_days=121
        )


def test_get_with_retries_recovers_from_rate_limit(monkeypatch):
    responses = [
        FakeResponse({}, status_code=429, headers={"Retry-After": "3"}),
        FakeResponse({"values": []}),
    ]
    sleeps = []
    monkeypatch.setattr(downloader.requests, "get", lambda *args, **kwargs: responses.pop(0))
    monkeypatch.setattr(downloader.time, "sleep", lambda delay: sleeps.append(delay))
    response = downloader._get_with_retries({"symbol": "EUR/USD"}, max_retries=2)
    assert response.status_code == 200
    assert sleeps == [3.0]


def test_get_with_retries_fails_after_retry_budget(monkeypatch):
    monkeypatch.setattr(
        downloader.requests, "get",
        lambda *args, **kwargs: FakeResponse({}, status_code=503),
    )
    monkeypatch.setattr(downloader.time, "sleep", lambda delay: None)
    with pytest.raises(RuntimeError):
        downloader._get_with_retries({"symbol": "EUR/USD"}, max_retries=1)


def test_get_with_retries_recovers_from_connection_error(monkeypatch):
    attempts = {"count": 0}
    sleeps = []

    def fake_get(*args, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise downloader.requests.ConnectionError("temporary network failure")
        return FakeResponse({"values": []})

    monkeypatch.setattr(downloader.requests, "get", fake_get)
    monkeypatch.setattr(downloader.time, "sleep", lambda delay: sleeps.append(delay))
    response = downloader._get_with_retries({"symbol": "EUR/USD"}, max_retries=2)
    assert response.status_code == 200
    assert attempts["count"] == 2
    assert sleeps == [1.0]


def test_normalize_values_preserves_duplicate_timestamps_for_audit():
    candle = {"datetime": "2026-01-01 00:00:00", "open": "1.08",
              "high": "1.081", "low": "1.079", "close": "1.0805"}
    frame = downloader._normalize_values([candle, candle])
    assert len(frame) == 2
    assert frame.index.has_duplicates


def test_normalize_values_rejects_nonfinite_and_invalid_timestamp_rows():
    base = {"datetime": "2026-01-01 00:00:00", "open": "1.08",
            "high": "1.081", "low": "1.079", "close": "1.0805"}
    bad_price = dict(base, high="inf")
    bad_time = dict(base, datetime="not-a-time")
    with pytest.raises(ValueError, match="non-finite"):
        downloader._normalize_values([bad_price])
    with pytest.raises(ValueError, match="timestamps"):
        downloader._normalize_values([bad_time])


def test_download_history_assigns_inclusive_chunk_boundary_once(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        values = [
            {"datetime": "2026-01-01 23:00:00", "open": "1.08", "high": "1.081",
             "low": "1.079", "close": "1.0805"},
            {"datetime": "2026-01-02 00:00:00", "open": "1.0805", "high": "1.082",
             "low": "1.080", "close": "1.081"},
        ]
        return FakeResponse({"values": values})

    monkeypatch.setattr(downloader.requests, "get", fake_get)
    frame, count = downloader.download_history(
        "key", "2026-01-01 00:00:00", "2026-01-03 00:00:00",
        chunk_days=1, sleep_seconds=0,
    )
    assert count == 2
    assert len(frame) == 2
    assert not frame.index.has_duplicates



def test_rate_limit_without_retry_after_waits_for_minute_window(monkeypatch):
    responses = [
        FakeResponse({"message": "API credits exhausted"}, status_code=429),
        FakeResponse({"values": []}),
    ]
    sleeps = []
    monkeypatch.setattr(downloader.requests, "get", lambda *args, **kwargs: responses.pop(0))
    monkeypatch.setattr(downloader.time, "sleep", lambda delay: sleeps.append(delay))
    response = downloader._get_with_retries({"symbol": "EUR/USD"}, max_retries=1)
    assert response.status_code == 200
    assert sleeps == [65.0]


def test_rate_limit_exhaustion_reports_provider_reason_without_request_url(monkeypatch):
    monkeypatch.setattr(
        downloader.requests, "get",
        lambda *args, **kwargs: FakeResponse(
            {"message": "Daily API credits exhausted"}, status_code=429
        ),
    )
    monkeypatch.setattr(downloader.time, "sleep", lambda delay: None)
    with pytest.raises(RuntimeError, match="Daily API credits exhausted"):
        downloader._get_with_retries({"symbol": "EUR/USD"}, max_retries=1)


def test_rate_limit_prefers_provider_retry_after(monkeypatch):
    responses = [
        FakeResponse({}, status_code=429, headers={"Retry-After": "12"}),
        FakeResponse({"values": []}),
    ]
    sleeps = []
    monkeypatch.setattr(downloader.requests, "get", lambda *args, **kwargs: responses.pop(0))
    monkeypatch.setattr(downloader.time, "sleep", lambda delay: sleeps.append(delay))
    downloader._get_with_retries({"symbol": "EUR/USD"}, max_retries=1)
    assert sleeps == [12.0]
