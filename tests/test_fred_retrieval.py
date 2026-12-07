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


def test_fetch_current_snapshot_uses_provider_current_vintage_and_preserves_history(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params.copy())
        return FakeResponse({
            "count": 2,
            "observations": [
                {"date": "1999-01-04", "value": "1.18"},
                {"date": "2026-11-23", "value": "1.15"},
            ],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    frame = evaluation.fetch_current_snapshot("DEXUSEU", "test-key")
    assert len(calls) == 1
    # FRED defaults the real-time window to its own current date. Avoid the
    # runner UTC date, which can be one calendar day ahead in US time.
    assert "realtime_start" not in calls[0]
    assert "realtime_end" not in calls[0]
    assert calls[0]["observation_start"] == evaluation.START
    assert frame["date"].min() == pd.Timestamp("1999-01-04")
    assert frame["date"].max() == pd.Timestamp("2026-11-23")
    assert (frame["realtime_start"] == pd.Timestamp(evaluation.END)).all()
    assert (frame["realtime_end"] == pd.Timestamp("2262-04-11")).all()


def test_continuous_euro_area_hicp_series_is_selected():
    from macro_data import SERIES_IDS

    assert SERIES_IDS["ez_cpi"] == "CP0000EZCCM086NEST"


def test_fetch_all_vintages_counts_but_excludes_fred_dot_missing_values(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({
            "count": 2,
            "observations": [
                {
                    "date": "2000-01-03",
                    "realtime_start": "2000-01-04",
                    "realtime_end": "9999-12-31",
                    "value": "1.0250",
                },
                {
                    "date": "2000-01-04",
                    "realtime_start": "2000-01-05",
                    "realtime_end": "9999-12-31",
                    "value": ".",
                },
            ],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    frame = evaluation.fetch_all_vintages("DEXUSEU", "test-key")
    assert len(frame) == 1
    assert frame.iloc[0]["value"] == pytest.approx(1.025)
    assert frame.attrs["fred_reported_count"] == 2
    assert frame.attrs["fred_missing_value_count"] == 1
    assert frame.attrs["fred_usable_value_count"] == 1


def test_fetch_all_vintages_rejects_unexpected_nonnumeric_values(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({
            "count": 1,
            "observations": [{
                "date": "2000-01-03",
                "realtime_start": "2000-01-04",
                "realtime_end": "9999-12-31",
                "value": "not-a-number",
            }],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="malformed nonnumeric values"):
        evaluation.fetch_all_vintages("DEXUSEU", "test-key")


def test_spot_coverage_is_diagnostic_for_delayed_latest_observation():
    frame = pd.DataFrame({
        "date": pd.to_datetime(["1999-01-04", "2026-11-02", "2026-11-23"]),
        "value": [1.18, 1.15, 1.16],
    })
    result = evaluation.validate_spot_monthly_coverage(
        frame, "1990-01-01", "2026-12-06"
    )
    assert result["first_observation"] == "1999-01-04"
    assert result["last_observation"] == "2026-11-23"
    assert result["days_between_requested_end_and_last_observation"] == 13
    assert "monthly_observation_counts" in result
    assert "no observations are discarded" in result["note"]



def test_fetch_current_snapshot_rejects_malformed_values(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({
            "count": 2,
            "observations": [
                {"date": "1999-01-04", "value": "1.18"},
                {"date": "1999-01-05", "value": "bad-value"},
            ],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="malformed nonnumeric values"):
        evaluation.fetch_current_snapshot("DEXUSEU", "test-key")


def test_fetch_current_snapshot_rejects_duplicate_observation_dates(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({
            "count": 2,
            "observations": [
                {"date": "1999-01-04", "value": "1.18"},
                {"date": "1999-01-04", "value": "1.19"},
            ],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="duplicate observation dates"):
        evaluation.fetch_current_snapshot("DEXUSEU", "test-key")


def test_fetch_current_snapshot_counts_documented_missing_values(monkeypatch):
    def fake_get(url, params, timeout):
        return FakeResponse({
            "count": 2,
            "observations": [
                {"date": "1999-01-04", "value": "1.18"},
                {"date": "1999-01-05", "value": "."},
            ],
        })

    monkeypatch.setattr(evaluation.requests, "get", fake_get)
    frame = evaluation.fetch_current_snapshot("DEXUSEU", "test-key")
    assert len(frame) == 1
    assert frame.attrs["fred_reported_count"] == 2
    assert frame.attrs["fred_missing_value_count"] == 1
    assert frame.attrs["fred_usable_value_count"] == 1
