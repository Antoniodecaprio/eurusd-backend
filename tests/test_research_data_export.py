import pandas as pd
import pytest

import fetch_eurusd_research_data as collector


def _values(timestamps):
    return [
        {"datetime": stamp.strftime("%Y-%m-%d %H:%M:%S"),
         "open": "1.1000", "high": "1.1100",
         "low": "1.0900", "close": "1.1050"}
        for stamp in timestamps
    ]


def test_exporter_requires_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("TWELVE_DATA_KEY", raising=False)
    monkeypatch.delenv("TWELVE_DATA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TWELVE_DATA_KEY"):
        collector.fetch_eurusd_h1(tmp_path / "candles.csv", 500)


def test_exporter_rejects_outputsize_outside_provider_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "test-key")
    with pytest.raises(ValueError):
        collector.fetch_eurusd_h1(tmp_path / "candles.csv", 5001)


def test_exporter_writes_clean_sorted_candles_and_metadata(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "test-key")
    timestamps = pd.date_range("2026-01-01", periods=500, freq="h")
    values = _values(timestamps[::-1])
    values.extend([
        {"datetime": "2026-01-01 02:00:00", "open": "1.10", "high": "1.09",
         "low": "1.11", "close": "1.105"},
        {"datetime": "not-a-date", "open": "1.10", "high": "1.11",
         "low": "1.09", "close": "1.105"},
    ])

    class Response:
        status_code = 200
        def json(self):
            return {"values": values}

    def fake_get(url, params, timeout):
        assert params["apikey"] == "test-key"
        assert params["symbol"] == "EUR/USD"
        assert params["interval"] == "1h"
        return Response()

    monkeypatch.setattr(collector.requests, "get", fake_get)
    output = tmp_path / "candles.csv"
    metadata = collector.fetch_eurusd_h1(output, 500)
    frame = pd.read_csv(output)
    assert len(frame) == 500
    assert frame["timestamp"].is_monotonic_increasing
    assert metadata["valid_candles"] == 500
    assert metadata["credential_saved"] is False
    assert metadata["requests_made"] == 1
    assert (tmp_path / "candles.metadata.json").exists()


def test_exporter_fetches_long_history_in_non_overlapping_chunks(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "test-key")
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        start = pd.Timestamp(params["start_date"], tz="UTC")
        end = pd.Timestamp(params["end_date"], tz="UTC")
        stamps = pd.date_range(start, end, freq="h")
        class Response:
            status_code = 200
            def json(self):
                return {"values": _values(stamps)}
        return Response()

    monkeypatch.setattr(collector.requests, "get", fake_get)
    output = tmp_path / "long.csv"
    metadata = collector.fetch_eurusd_h1(
        output, start_date="2026-01-01T00:00:00Z",
        end_date="2026-03-02T00:00:00Z", chunk_days=30,
    )
    frame = pd.read_csv(output)
    assert len(calls) == 3
    assert calls[0]["start_date"] == "2026-01-01 00:00:00"
    assert calls[1]["start_date"] == "2026-01-31 00:00:00"
    assert frame["timestamp"].is_monotonic_increasing
    assert frame["timestamp"].is_unique
    assert metadata["requests_made"] == 3


def test_exporter_rejects_oversized_chunk(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "test-key")
    with pytest.raises(ValueError, match="chunk_days"):
        collector.fetch_eurusd_h1(
            tmp_path / "x.csv", start_date="2026-01-01",
            end_date="2026-02-01", chunk_days=500
        )


def test_exporter_sanitizes_request_exception(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "secret-do-not-print")
    def fail(*args, **kwargs):
        raise collector.requests.RequestException("url contained secret-do-not-print")
    monkeypatch.setattr(collector.requests, "get", fail)
    with pytest.raises(RuntimeError) as error:
        collector.fetch_eurusd_h1(tmp_path / "candles.csv", 500)
    assert "secret-do-not-print" not in str(error.value)


def test_exporter_does_not_echo_provider_error_message_or_key(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "secret-do-not-print")
    class ErrorResponse:
        status_code = 200
        def json(self):
            return {"status": "error", "message": "invalid key secret-do-not-print"}
    monkeypatch.setattr(collector.requests, "get", lambda *args, **kwargs: ErrorResponse())
    with pytest.raises(RuntimeError) as error:
        collector.fetch_eurusd_h1(tmp_path / "candles.csv", 500)
    assert "secret-do-not-print" not in str(error.value)
