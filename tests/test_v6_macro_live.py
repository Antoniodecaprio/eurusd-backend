"""Regression tests for V6 live macro source reconciliation."""
from datetime import datetime, timedelta, timezone

from v6.macro_live import _cpi_event_actual, build_macro_context


def _bls():
    return {
        "status": "available",
        "periods_aligned": True,
        "headline": {"latest_period": "2026-10", "mom_percent": 0.2, "yoy_percent": 3.0},
        "core": {"latest_period": "2026-10", "mom_percent": 0.3, "yoy_percent": 3.1},
    }


def test_eur_cpi_event_never_uses_us_bls_actual_or_surprise():
    result = _cpi_event_actual(
        {"title": "French Consumer Price Index y/y", "currency": "EUR",
         "period": "2026-10", "forecast": "1.2"}, _bls()
    )
    assert result["status"] == "currency_or_country_mismatch"
    assert result["actual_percent"] is None
    assert result["surprise_percentage_points"] is None
    assert result["directional_fx_signal"] == "NOT_COMPUTED"


def test_usd_cpi_event_with_us_country_can_reconcile_matching_period():
    result = _cpi_event_actual(
        {"title": "US Core CPI y/y", "currency": "USD", "country": "United States",
         "period": "2026-10", "forecast": "3.0"}, _bls()
    )
    assert result["status"] == "matched_period"
    assert result["actual_percent"] == 3.1
    assert abs(result["surprise_percentage_points"] - 0.1) < 1e-12


def test_usd_event_explicitly_attributed_to_euro_area_is_rejected():
    result = _cpi_event_actual(
        {"title": "Consumer Price Index y/y", "currency": "USD", "country": "France",
         "period": "2026-10", "forecast": "1.2"}, _bls()
    )
    assert result["status"] == "currency_or_country_mismatch"
    assert result["actual_percent"] is None
    assert result["surprise_percentage_points"] is None


def test_build_macro_context_keeps_eur_cpi_visible_but_unmatched():
    now = datetime(2026, 12, 11, tzinfo=timezone.utc)
    calendar = {
        "status": "available", "provider": "ShowMyTrades",
        "server_time_utc": now.isoformat(), "retrieved_at_utc": now.isoformat(),
        "coverage_verified": True, "invalid_event_time_count": 0,
        "events": [
            {"title": "French CPI y/y", "currency": "EUR", "impact": "high",
             "datetime_utc": (now + timedelta(hours=1)).isoformat(),
             "period": "2026-10", "forecast": "1.2"},
            {"title": "US CPI y/y", "currency": "USD", "country": "United States",
             "impact": "high", "datetime_utc": (now + timedelta(hours=2)).isoformat(),
             "period": "2026-10", "forecast": "3.0"},
        ],
    }
    result = build_macro_context(calendar=calendar, bls=_bls(), retrieved_at_utc=now)
    reconciliations = {
        item["currency"]: item["official_reconciliation"]
        for item in result["cpi"]["calendar_reconciliation"]
    }
    assert reconciliations["EUR"]["status"] == "currency_or_country_mismatch"
    assert reconciliations["EUR"]["surprise_percentage_points"] is None
    assert reconciliations["USD"]["status"] == "matched_period"


from v6.macro_live import _calendar_coverage_verified


def test_calendar_coverage_accepts_small_provider_end_boundary_truncation():
    server = datetime(2026, 12, 11, 13, 28, 6, tzinfo=timezone.utc)
    start = server - timedelta(hours=6)
    end = server + timedelta(days=7) - timedelta(seconds=11)
    assert _calendar_coverage_verified(server, start, end, 7) is True


def test_calendar_coverage_rejects_materially_short_provider_window():
    server = datetime(2026, 12, 11, 13, 28, 6, tzinfo=timezone.utc)
    start = server - timedelta(hours=6)
    end = server + timedelta(days=7) - timedelta(minutes=2)
    assert _calendar_coverage_verified(server, start, end, 7) is False


def test_calendar_coverage_rejects_missing_or_invalid_boundaries():
    server = datetime(2026, 12, 11, 13, 28, 6, tzinfo=timezone.utc)
    start = server - timedelta(hours=6)
    end = server + timedelta(days=7)
    assert _calendar_coverage_verified(server, None, end, 7) is False
    assert _calendar_coverage_verified(server, start, None, 7) is False



def test_fred_context_reports_missing_runtime_credential(monkeypatch):
    from v6.macro_live import _fetch_fred_context

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    result = _fetch_fred_context()
    assert result["status"] == "awaiting_credentials"
    assert result["series"] == {}


def test_fred_context_fetches_and_labels_each_series(monkeypatch):
    import pandas as pd
    from unittest.mock import patch
    from v6.macro_live import _fetch_fred_context, FRED_CONTEXT_SERIES

    monkeypatch.setenv("FRED_API_KEY", "test-secret")
    calls = []

    def fake_observations(series_id, api_key):
        calls.append((series_id, api_key))
        return pd.Series(
            [100.0, 101.0],
            index=pd.to_datetime(["2026-09-01", "2026-10-01"], utc=True),
        )

    with patch("v6.research_models._fred_observations", side_effect=fake_observations), \
         patch("v6.intelligence.store.IntelligenceStore.save_source_series_snapshot", return_value=True) as save_snapshot:
        result = _fetch_fred_context()

    assert result["status"] == "available"
    assert result["persistence"]["status"] == "persisted"
    assert len(result["persistence"]["snapshot_ids"]) == 3
    assert save_snapshot.call_count == 3
    assert all(call.args[0]["observation_count"] == 2 for call in save_snapshot.call_args_list)
    assert len(calls) == 3
    assert result["series"]["us_headline_cpi"]["latest_value"] == 101.0
    assert result["series"]["euro_area_hicp"]["units"] == "index_2015_100"
    assert result["series"]["eur_usd_reference"]["units"] == "USD_per_EUR"
    assert "test-secret" not in str(result)
    assert {item[0] for item in calls} == {
        definition["series_id"] for definition in FRED_CONTEXT_SERIES.values()
    }


def test_fred_context_reports_partial_failure_without_hiding_valid_series(monkeypatch):
    import pandas as pd
    from unittest.mock import patch
    from v6.macro_live import _fetch_fred_context

    monkeypatch.setenv("FRED_API_KEY", "test-secret")

    def fake_observations(series_id, api_key):
        if series_id == "DEXUSEU":
            raise ValueError("fred_api_error:DEXUSEU:code_400")
        return pd.Series([100.0], index=pd.to_datetime(["2026-10-01"], utc=True))

    with patch("v6.research_models._fred_observations", side_effect=fake_observations):
        result = _fetch_fred_context()

    assert result["status"] == "degraded"
    assert result["series"]["us_headline_cpi"]["status"] == "available"
    assert result["series"]["eur_usd_reference"]["status"] == "failed"
    assert "test-secret" not in str(result)


def test_fred_context_keeps_live_data_available_when_supabase_persistence_fails(monkeypatch):
    import pandas as pd
    from unittest.mock import patch
    from v6.macro_live import _fetch_fred_context

    monkeypatch.setenv("FRED_API_KEY", "test-secret")
    series = pd.Series([100.0], index=pd.to_datetime(["2026-10-01"], utc=True))
    with patch("v6.research_models._fred_observations", return_value=series), \
         patch("v6.intelligence.store.IntelligenceStore.save_source_series_snapshot", side_effect=RuntimeError("database unavailable")):
        result = _fetch_fred_context()

    assert result["status"] == "available"
    assert result["series"]["us_headline_cpi"]["status"] == "available"
    assert result["persistence"]["status"] == "partial_or_failed"
    assert result["persistence"]["failures"]["us_headline_cpi"] == "RuntimeError"


def test_timezone_naive_consensus_timestamp_is_not_assumed_to_be_utc():
    result = _cpi_event_actual(
        {"title": "US Core CPI y/y", "currency": "USD", "country": "United States",
         "period": "2026-10", "forecast": "3.00",
         "forecast_updated_at": "2026-11-09T16:00:00"}, _bls()
    )
    assert "consensus_vintage_timestamp_missing" in result["reliability_reasons"]
    assert result["surprise_percentage_points"] is None
    assert result["reliable_surprise"] is False


def test_bls_release_schedule_parser_respects_daylight_saving_time():
    html = """
    <table>
      <tr><th>Reference Month</th><th>Release Date</th><th>Release Time</th></tr>
      <tr><td>March 2026</td><td>Apr. 10, 2026</td><td>08:30 AM</td></tr>
    </table>
    """
    result = _parse_bls_release_schedule_html(html)
    assert result["by_period"]["2026-03"]["release_timestamp_utc"] == "2026-04-10T12:30:00+00:00"
