import pandas as pd
import pytest

import fred_fetch


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_fetch_fred_series_parses_values_and_ignores_missing_observations(monkeypatch):
    captured = {}

    def fake_get(url, params, timeout):
        captured.update({"url": url, "params": params, "timeout": timeout})
        return FakeResponse({
            "observations": [
                {"date": "2026-01-01", "value": "4.25"},
                {"date": "2026-01-02", "value": "."},
                {"date": "2026-01-03", "value": "4.50"},
            ]
        })

    monkeypatch.setattr(fred_fetch.requests, "get", fake_get)
    result = fred_fetch.fetch_fred_series("DFF", "test-key")

    assert result.tolist() == [4.25, 4.5]
    assert result.index.tolist() == [
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-03"),
    ]
    assert captured["params"]["series_id"] == "DFF"
    assert captured["params"]["observation_start"] == "1999-01-01"
    assert captured["params"]["limit"] == 100000
    assert captured["timeout"] == fred_fetch.FRED_REQUEST_TIMEOUT


def test_fetch_fred_series_rejects_missing_key_and_provider_errors(monkeypatch):
    with pytest.raises(ValueError, match="API key"):
        fred_fetch.fetch_fred_series("DFF", "")

    monkeypatch.setattr(
        fred_fetch.requests,
        "get",
        lambda *args, **kwargs: FakeResponse({
            "error_code": 400,
            "error_message": "Bad series ID",
        }),
    )
    with pytest.raises(ValueError, match="Bad series ID"):
        fred_fetch.fetch_fred_series("NOT_A_SERIES", "test-key")


def test_fetch_fred_series_map_keeps_successful_series_when_one_source_fails(monkeypatch):
    def fake_fetch(series_id, api_key, observation_start):
        if series_id == "FAIL":
            raise TimeoutError("upstream timeout")
        return pd.Series(
            [1.0, 2.0],
            index=pd.date_range("2026-01-01", periods=2, freq="D"),
            name=series_id,
        )

    monkeypatch.setattr(fred_fetch, "fetch_fred_series", fake_fetch)
    result = fred_fetch.fetch_fred_series_map(
        {"spot": "DEXUSEU", "slow": "FAIL", "us_cpi": "CPIAUCSL"},
        "test-key",
        max_workers=3,
    )

    assert set(result) == {"spot", "us_cpi"}
    assert result["spot"].tolist() == [1.0, 2.0]


def test_fetch_fred_series_map_validates_worker_count_and_mapping():
    with pytest.raises(TypeError, match="mapping"):
        fred_fetch.fetch_fred_series_map([], "test-key")
    with pytest.raises(ValueError, match="max_workers"):
        fred_fetch.fetch_fred_series_map({"spot": "DEXUSEU"}, "test-key", max_workers=0)



def test_http_error_does_not_leak_fred_api_key_in_exception(monkeypatch):
    secret = "sensitive-fred-token"

    class FailingResponse:
        def raise_for_status(self):
            raise fred_fetch.requests.HTTPError(
                "400 Client Error for url: "
                f"https://api.stlouisfed.org/fred/series/observations?api_key={secret}"
            )

    monkeypatch.setattr(
        fred_fetch.requests,
        "get",
        lambda *args, **kwargs: FailingResponse(),
    )
    with pytest.raises(RuntimeError) as error:
        fred_fetch.fetch_fred_series("DFF", secret)

    assert "DFF" in str(error.value)
    assert secret not in str(error.value)
