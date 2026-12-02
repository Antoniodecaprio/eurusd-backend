import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_eurusd_h1 as downloader


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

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
    assert calls[0][1]["order"] == "ASC"


def test_download_history_rejects_oversized_chunks():
    with pytest.raises(ValueError):
        downloader.download_history(
            "key", "2026-01-01", "2026-06-01", chunk_days=121
        )
