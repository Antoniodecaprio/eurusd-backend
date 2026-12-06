import pandas as pd
import pytest

from scripts import run_macro_historical_evaluation as evaluation


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_fetch_all_vintages_paginates_and_preserves_validity_windows(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params.copy())
        if params["offset"] == 0:
            return FakeResponse({
                "count": 2,
                "observations": [{
                    "date": "2000-01-03",
                    "realtime_start": "2000-01-04",
                    "realtime_end": "2000-01-10",
                    "value": "1.0250",
                }],
            })
        return FakeResponse({
            "count": 2,
            "observations": [{
                "date": "2000-01-03",
                "realtime_start": "2000-01-11",
                "realtime_end": "9999-12-31",
                "value": "1.0300",
            }],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    frame = evaluation.fetch_all_vintages("DEXUSEU", "test-key")
    assert len(calls) == 2
    assert [call["offset"] for call in calls] == [0, 1]
    assert all(call["output_type"] == 1 for call in calls)
    assert list(frame.columns) == ["date", "realtime_start", "realtime_end", "value"]
    assert frame.iloc[-1]["value"] == pytest.approx(1.03)
    assert frame.iloc[-1]["realtime_end"] == pd.Timestamp("2262-04-11")


def test_fetch_all_vintages_fails_on_empty_page_before_reported_total(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({"count": 2, "observations": []})

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="empty page before completion"):
        evaluation.fetch_all_vintages("DEXUSEU", "test-key")


def test_fetch_all_vintages_fails_when_count_changes_between_pages(monkeypatch):
    def fake_get(url, params, timeout):
        if params["offset"] == 0:
            return FakeResponse({
                "count": 2,
                "observations": [{
                    "date": "2000-01-03",
                    "realtime_start": "2000-01-04",
                    "realtime_end": "9999-12-31",
                    "value": "1.0250",
                }],
            })
        return FakeResponse({"count": 3, "observations": [{
            "date": "2000-01-04",
            "realtime_start": "2000-01-05",
            "realtime_end": "9999-12-31",
            "value": "1.0260",
        }]})

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="total count changed"):
        evaluation.fetch_all_vintages("DEXUSEU", "test-key")


def test_fetch_all_vintages_rejects_duplicate_observation_vintage_keys(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({
            "count": 2,
            "observations": [
                {"date": "2000-01-03", "realtime_start": "2000-01-04",
                 "realtime_end": "9999-12-31", "value": "1.0250"},
                {"date": "2000-01-03", "realtime_start": "2000-01-04",
                 "realtime_end": "9999-12-31", "value": "1.0250"},
            ],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="duplicate observation/vintage keys"):
        evaluation.fetch_all_vintages("DEXUSEU", "test-key")
