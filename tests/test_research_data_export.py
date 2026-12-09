import json
import pandas as pd
import pytest

import fetch_eurusd_research_data as collector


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
    class Response:
        status_code = 200
        def json(self):
            return {"values": [
                {"datetime": "2026-01-01 02:00:00", "open": "1.10", "high": "1.11", "low": "1.09", "close": "1.105"},
                {"datetime": "2026-01-01 01:00:00", "open": "1.10", "high": "1.11", "low": "1.09", "close": "1.105"},
                {"datetime": "2026-01-01 03:00:00", "open": "1.10", "high": "1.09", "low": "1.11", "close": "1.105"},
            ]}
    def fake_get(url, params, timeout):
        assert params["apikey"] == "test-key"
        return Response()
    monkeypatch.setattr(collector.requests, "get", fake_get)
    output = tmp_path / "candles.csv"
    # The exporter requires 500 valid candles; duplicate valid rows to exercise output.
    values = Response().json()["values"]
    values = values[:2] * 251
    class ManyResponse:
        status_code = 200
        def json(self):
            return {"values": values}
    monkeypatch.setattr(collector.requests, "get", lambda *args, **kwargs: ManyResponse())
    metadata = collector.fetch_eurusd_h1(output, 500)
    frame = pd.read_csv(output)
    assert len(frame) == 2
    assert frame["timestamp"].is_monotonic_increasing
    assert metadata["credential_saved"] is False
    assert (tmp_path / "candles.metadata.json").exists()


def test_exporter_sanitizes_request_exception(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "secret-do-not-print")
    def fail(*args, **kwargs):
        raise collector.requests.RequestException("url contained secret-do-not-print")
    monkeypatch.setattr(collector.requests, "get", fail)
    with pytest.raises(RuntimeError) as error:
        collector.fetch_eurusd_h1(tmp_path / "candles.csv", 500)
    assert "secret-do-not-print" not in str(error.value)


def test_exporter_does_not_echo_provider_error_url_or_key(monkeypatch, tmp_path):
    monkeypatch.setenv("TWELVE_DATA_KEY", "secret-do-not-print")
    class ErrorResponse:
        status_code = 200
        def json(self):
            return {"status": "error", "message": "invalid API key"}
    monkeypatch.setattr(collector.requests, "get", lambda *args, **kwargs: ErrorResponse())
    with pytest.raises(RuntimeError) as error:
        collector.fetch_eurusd_h1(tmp_path / "candles.csv", 500)
    assert "secret-do-not-print" not in str(error.value)
