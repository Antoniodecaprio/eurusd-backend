"""Regression tests for V6 live macro source reconciliation."""
from datetime import datetime, timedelta, timezone

from v6.macro_live import _cpi_event_actual, build_macro_context
import pytest
from v6 import macro_live as _macro_live


@pytest.fixture(autouse=True)
def isolate_fred_macro_context_cache():
    """Each source test must exercise its own provider result, not a prior test's cache."""
    with _macro_live._CACHE_LOCK:
        _macro_live._CACHE.pop("fred:macro_context", None)
    yield
    with _macro_live._CACHE_LOCK:
        _macro_live._CACHE.pop("fred:macro_context", None)


def _bls():
    return {
        "status": "available",
        "periods_aligned": True,
        "headline": {"latest_period": "2026-10", "mom_percent": 0.2, "yoy_percent": 3.0},
        "core": {"latest_period": "2026-10", "mom_percent": 0.3, "yoy_percent": 3.1},
        "retrieved_at_utc": "2026-12-11T12:00:00+00:00",
        "revision_policy": {"first_release_snapshot_available": False},
        "data_vintage": {"type": "current_api_vintage", "retrieved_at_utc": "2026-12-11T12:00:00+00:00"},
        "release_schedule": {"status": "available", "by_period": {"2026-10": {
            "release_timestamp_utc": "2026-11-10T13:30:00+00:00",
            "release_timestamp_local": "2026-11-10T08:30:00-05:00",
            "release_timezone": "America/New_York",
            "source_url": "https://www.bls.gov/schedule/news_release/cpi.htm"
        }}},
    }


def test_live_macro_context_fetches_independent_sources_concurrently(monkeypatch):
    from threading import Barrier
    from unittest.mock import patch
    from v6 import macro_live

    gate = Barrier(4)

    def response(provider):
        gate.wait(timeout=2)
        return {"status": "available", "provider": provider}

    with patch("v6.macro_live._fetch_calendar", side_effect=lambda days: response("calendar")), \
         patch("v6.macro_live._fetch_bls", side_effect=lambda: response("bls")), \
         patch("v6.macro_live._fetch_bls_release_schedule", side_effect=lambda: response("schedule")), \
         patch("v6.macro_live._fetch_fred_context", side_effect=lambda: response("fred")), \
         patch("v6.macro_live.build_macro_context", side_effect=lambda calendar, bls, retrieved_at_utc, days: {"calendar": calendar, "cpi": {}}), \
         patch("v6.macro_live._build_other_macro_inputs", return_value={"context": {"forecast_weight": 0.0}}):
        result = macro_live.live_macro_context(days=7)

    assert result["calendar"]["status"] == "available"
    assert result["fred"]["provider"] == "fred"
    assert result["other_macro_inputs"]["context"]["forecast_weight"] == 0.0
    assert result["source_health"]["calendar"] == "available"
    assert result["source_health"]["official_cpi"] == "available"
    assert result["source_health"]["fred"] == "available"


def test_live_macro_context_isolates_individual_provider_failures():
    from unittest.mock import patch
    from v6 import macro_live

    with patch("v6.macro_live._fetch_calendar", side_effect=TimeoutError()), \
         patch("v6.macro_live._fetch_bls", return_value={"status": "available"}), \
         patch("v6.macro_live._fetch_bls_release_schedule", return_value={"status": "available"}), \
         patch("v6.macro_live._fetch_fred_context", return_value={"status": "available", "series": {}, "derived_factors": {}}), \
         patch("v6.macro_live.build_macro_context", side_effect=lambda calendar, bls, retrieved_at_utc, days: {"calendar": calendar, "cpi": {}}), \
         patch("v6.macro_live._build_other_macro_inputs", return_value={}):
        result = macro_live.live_macro_context(days=7)

    assert result["calendar"]["status"] == "unavailable"
    assert result["calendar"]["error"] == "TimeoutError"
    assert result["source_health"]["calendar"] == "unavailable"
    assert result["source_health"]["fred"] == "available"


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
    assert result["status"] == "matched_values_vintages_unverified"
    assert result["actual_percent"] == 3.1
    assert abs(result["observed_difference_percentage_points"] - 0.1) < 1e-12
    assert result["surprise_percentage_points"] is None
    assert result["reliable_surprise"] is False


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
    assert reconciliations["USD"]["status"] == "matched_values_vintages_unverified"
    assert reconciliations["USD"]["reliable_surprise"] is False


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
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-role-key")
    calls = []

    def fake_observations(series_id, api_key, observation_start='1999-01-01'):
        calls.append((series_id, api_key, observation_start))
        return pd.Series(
            [100.0, 101.0],
            index=pd.to_datetime(["2026-09-01", "2026-10-01"], utc=True),
        )

    with patch("v6.research_models._fred_observations", side_effect=fake_observations), \
         patch("v6.macro_live._fetch_ecb_two_year_yield", return_value=pd.Series(
             [2.0, 2.1], index=pd.to_datetime(["2026-09-01", "2026-10-01"], utc=True)
         )), \
         patch("v6.intelligence.store.IntelligenceStore.save_source_series_snapshot", return_value=True) as save_snapshot:
        result = _fetch_fred_context()

    assert result["status"] == "available"
    assert result["persistence"]["status"] == "persisted"
    assert len(result["persistence"]["snapshot_ids"]) == len(FRED_CONTEXT_SERIES) + 1
    assert save_snapshot.call_count == len(FRED_CONTEXT_SERIES) + 1
    assert all(call.args[0]["observation_count"] >= 2 for call in save_snapshot.call_args_list)
    assert len(calls) == len(FRED_CONTEXT_SERIES)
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

    def fake_observations(series_id, api_key, observation_start='1999-01-01'):
        if series_id == "DEXUSEU":
            raise ValueError("fred_api_error:DEXUSEU:code_400")
        return pd.Series([100.0], index=pd.to_datetime(["2026-10-01"], utc=True))

    with patch("v6.research_models._fred_observations", side_effect=fake_observations), \
         patch("v6.macro_live._fetch_ecb_two_year_yield", return_value=pd.Series(
             [2.0], index=pd.to_datetime(["2026-10-01"], utc=True)
         )):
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
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-role-key")
    series = pd.Series([100.0], index=pd.to_datetime(["2026-10-01"], utc=True))
    with patch("v6.research_models._fred_observations", return_value=series), \
         patch("v6.macro_live._fetch_ecb_two_year_yield", return_value=series), \
         patch("v6.intelligence.store.IntelligenceStore.save_source_series_snapshot", side_effect=RuntimeError("database unavailable")):
        result = _fetch_fred_context()

    assert result["status"] == "available"
    assert result["series"]["us_headline_cpi"]["status"] == "available"
    assert result["persistence"]["status"] == "partial_or_failed"
    assert result["persistence"]["failures"]["us_headline_cpi"] == "RuntimeError"


from v6.macro_live import _parse_bls_release_schedule_html


def test_bls_release_schedule_parser_converts_eastern_time_to_utc():
    html = """<table><tr><th>Reference Month</th><th>Release Date</th><th>Release Time</th></tr>
    <tr><td>November 2026</td><td>Dec. 10, 2026</td><td>08:30 AM</td></tr></table>"""
    result = _parse_bls_release_schedule_html(html, retrieved_at=datetime(2026, 12, 13, tzinfo=timezone.utc))
    release = result["by_period"]["2026-11"]
    assert release["release_timestamp_utc"] == "2026-12-10T13:30:00+00:00"
    assert release["release_timezone"] == "America/New_York"


def test_bls_release_schedule_fetch_falls_back_to_second_official_bls_host():
    from unittest.mock import Mock, patch
    from requests import HTTPError
    from v6.macro_live import (
        _fetch_bls_release_schedule_uncached,
        BLS_CPI_SCHEDULE_FALLBACK_URL,
    )
    html = """<table><tr><th>Reference Month</th><th>Release Date</th><th>Release Time</th></tr>
    <tr><td>November 2026</td><td>Dec. 10, 2026</td><td>08:30 AM</td></tr></table>"""
    blocked = Mock()
    blocked.raise_for_status.side_effect = HTTPError("403 Forbidden")
    available = Mock()
    available.text = html
    available.raise_for_status.return_value = None
    with patch("v6.macro_live.requests.get", side_effect=[blocked, available]):
        result = _fetch_bls_release_schedule_uncached()
    assert result["status"] == "available"
    assert result["retrieval_attempts"] == 2
    assert result["source_url"] == BLS_CPI_SCHEDULE_FALLBACK_URL


def test_bls_release_schedule_parser_respects_daylight_saving_time():
    html = """<table><tr><th>Reference Month</th><th>Release Date</th><th>Release Time</th></tr>
    <tr><td>March 2026</td><td>Apr. 10, 2026</td><td>08:30 AM</td></tr></table>"""
    result = _parse_bls_release_schedule_html(html)
    assert result["by_period"]["2026-03"]["release_timestamp_utc"] == "2026-04-10T12:30:00+00:00"


def test_bls_release_metadata_is_attached_to_latest_cpi_period():
    result = build_macro_context(calendar=None, bls=_bls(), retrieved_at_utc=datetime(2026, 12, 11, tzinfo=timezone.utc))
    latest = result["cpi"]["latest_release"]
    assert latest["reference_period"] == "2026-10"
    assert latest["release_timestamp_utc"] == "2026-11-10T13:30:00+00:00"
    assert latest["actual_data_vintage"] == "current_api_vintage"
    assert latest["first_release_vintage_available"] is False
    assert latest["reliable_surprise"] is False
    assert latest["consensus"] is None


def test_cpi_difference_is_not_reliable_without_consensus_vintage():
    result = _cpi_event_actual(
        {"title": "US Core CPI y/y", "currency": "USD", "country": "United States",
         "period": "2026-10", "forecast": "3.0", "forecast_updated_at": None}, _bls()
    )
    assert result["observed_difference_percentage_points"] == 0.1
    assert result["surprise_percentage_points"] is None
    assert result["reliable_surprise"] is False
    assert "consensus_vintage_timestamp_missing_or_timezone_naive" in result["reliability_reasons"]


def test_cpi_difference_is_not_reliable_when_consensus_is_rounded_to_one_decimal():
    result = _cpi_event_actual(
        {"title": "US Core CPI y/y", "currency": "USD", "country": "United States",
         "period": "2026-10", "forecast": "3.0",
         "forecast_updated_at": "2026-11-09T16:00:00+00:00"}, _bls()
    )
    assert result["observed_difference_percentage_points"] == 0.1
    assert result["surprise_percentage_points"] is None
    assert "consensus_precision_too_coarse" in result["reliability_reasons"]


def test_timezone_naive_consensus_timestamp_is_not_assumed_to_be_utc():
    result = _cpi_event_actual(
        {"title": "US Core CPI y/y", "currency": "USD", "country": "United States",
         "period": "2026-10", "forecast": "3.00",
         "forecast_updated_at": "2026-11-09T16:00:00"}, _bls()
    )
    assert "consensus_vintage_timestamp_missing_or_timezone_naive" in result["reliability_reasons"]
    assert result["surprise_percentage_points"] is None
    assert result["reliable_surprise"] is False




def test_fred_context_registers_comparable_rate_and_broad_usd_factors():
    from v6.macro_live import FRED_CONTEXT_SERIES

    expected = {
        "us_2y_treasury_yield": ("DGS2", "daily"),
        "us_10y_treasury_yield": ("DGS10", "daily"),
        "euro_area_10y_government_yield": ("IRLTLT01EZM156N", "monthly"),
        "us_3m_treasury_bill": ("TB3MS", "monthly"),
        "euro_area_3m_interbank_rate": ("IR3TIB01EZM156N", "monthly"),
        "us_effective_federal_funds_rate": ("DFF", "daily"),
        "broad_usd_trade_weighted_index": ("DTWEXBGS", "daily"),
    }
    for name, (series_id, frequency) in expected.items():
        assert FRED_CONTEXT_SERIES[name]["series_id"] == series_id
        assert FRED_CONTEXT_SERIES[name]["frequency"] == frequency
        assert FRED_CONTEXT_SERIES[name]["units"]


def test_macro_yield_spreads_require_common_month_and_keep_context_only_weight():
    import pandas as pd
    from v6.macro_live import _matched_monthly_spread

    # US DGS10 is daily while the euro-area series is monthly. The helper
    # must compare monthly averages, not the final US observation of the month.
    us = pd.Series(
        [4.0, 4.2, 4.1],
        index=pd.to_datetime(["2026-10-01", "2026-10-30", "2026-11-30"], utc=True),
    )
    euro = pd.Series(
        [2.8, 2.7],
        index=pd.to_datetime(["2026-10-01", "2026-11-01"], utc=True),
    )
    result = _matched_monthly_spread(us, euro)
    assert result["status"] == "available_context_only"
    assert result["latest_common_observation_month"] == "2026-11"
    assert abs(result["spread_percentage_points"] - 1.4) < 1e-12
    assert result["forecast_weight"] == 0.0
    assert result["aggregation"] == "arithmetic monthly mean for both source series"
    assert result["availability_rule"] == (
        "observation_month_plus_one_calendar_month_plus_15_days"
    )
    assert result["observation_count"] == 2
    assert result["observations"][0]["available_at"] == "2026-11-15T00:00:00+00:00"
    assert result["observations"][1]["available_at"] == "2026-12-15T00:00:00+00:00"

    unmatched = _matched_monthly_spread(us, pd.Series([2.7], index=pd.to_datetime(["2026-12-01"], utc=True)))
    assert unmatched["status"] == "awaiting_available_common_observation_month"
    assert unmatched["spread_percentage_points"] is None

def test_macro_daily_yield_spread_requires_exact_common_dates():
    import pandas as pd
    from v6.macro_live import _matched_daily_spread

    us = pd.Series(
        [4.1, 4.2],
        index=pd.to_datetime(["2026-12-14", "2026-12-15"], utc=True),
    )
    euro = pd.Series(
        [2.0, 2.1],
        index=pd.to_datetime(["2026-12-14", "2026-12-16"], utc=True),
    )
    result = _matched_daily_spread(us, euro)
    assert result["status"] == "available_context_only"
    assert result["latest_common_observation_date"] == "2026-12-14"
    assert abs(result["spread_percentage_points"] - 2.1) < 1e-12
    assert result["availability_rule"] == "exact_common_business_date_plus_one_utc_day"
    assert result["observation_count"] == 1


def test_macro_inflation_differential_uses_common_months_and_yoy_rates():
    import pandas as pd
    from v6.macro_live import _matched_monthly_yoy_spread

    dates = pd.date_range("2025-01-01", periods=14, freq="MS", tz="UTC")
    us = pd.Series([100.0 + i for i in range(14)], index=dates)
    euro = pd.Series([110.0 + i * 0.5 for i in range(14)], index=dates)
    result = _matched_monthly_yoy_spread(us, euro)
    expected_us = (us.iloc[-1] / us.iloc[-13] - 1.0) * 100.0
    expected_euro = (euro.iloc[-1] / euro.iloc[-13] - 1.0) * 100.0
    assert result["status"] == "available_context_only"
    assert result["us_yoy_percent"] == expected_us
    assert result["euro_area_yoy_percent"] == expected_euro
    assert abs(result["spread_percentage_points"] - (expected_us - expected_euro)) < 1e-12
    assert result["forecast_weight"] == 0.0


def test_macro_growth_differential_uses_matching_quarters_and_annualised_qoq():
    import pandas as pd
    from v6.macro_live import _matched_quarterly_growth_spread

    dates = pd.date_range("2025-01-01", periods=7, freq="QS", tz="UTC")
    us = pd.Series([100.0 * (1.01 ** i) for i in range(len(dates))], index=dates)
    euro = pd.Series([100.0 * (1.005 ** i) for i in range(len(dates))], index=dates)
    result = _matched_quarterly_growth_spread(us, euro)
    assert result["status"] == "available_context_only"
    assert result["latest_common_observation_quarter"] == "2026Q3"
    assert result["us_annualised_qoq_growth_percent"] > result["euro_area_annualised_qoq_growth_percent"]
    assert result["availability_rule"] == "quarter_end_plus_45_days"
    assert result["forecast_weight"] == 0.0


def test_macro_context_reports_live_proxy_inputs_and_context_only_growth(monkeypatch):
    import pandas as pd
    from v6.macro_live import _build_other_macro_inputs

    index = pd.date_range("2025-01-01", periods=30, freq="MS", tz="UTC")
    monthly = pd.Series([100.0 + i for i in range(30)], index=index)
    daily_index = pd.date_range("2026-10-01", periods=24, freq="D", tz="UTC")
    dgs2 = pd.Series([4.0] * 24, index=daily_index)
    ecb2y = pd.Series([2.0] * 24, index=daily_index)
    fred = {
        "derived_factors": {
            "us_minus_euro_overnight_rate_proxy_spread": {
                "status": "available_context_only", "spread_percentage_points": 1.5,
                "us_value_percent": 4.0, "euro_area_value_percent": 2.5, "observations": [],
            },
            "us_minus_euro_2y_yield_spread": {
                "status": "available_context_only", "spread_percentage_points": 2.0,
                "us_value_percent": 4.0, "euro_area_value_percent": 2.0, "observations": [],
            },
            "us_minus_euro_inflation_yoy_spread": {
                "status": "available_context_only", "spread_percentage_points": 0.5,
                "us_yoy_percent": 3.0, "euro_area_yoy_percent": 2.5, "observations": [],
            },
            "us_minus_euro_real_gdp_qoq_annualised_spread": {
                "status": "available_context_only", "spread_percentage_points": 0.4,
                "us_annualised_qoq_growth_percent": 2.0,
                "euro_area_annualised_qoq_growth_percent": 1.6, "observations": [],
            },
        },
        "series": {
            "broad_usd_trade_weighted_index": {
                "observations": [
                    {"observation_date": d.isoformat(), "value": 100.0 + i}
                    for i, d in enumerate(daily_index)
                ]
            }
        },
    }
    result = _build_other_macro_inputs(fred)
    assert result["policy_rate_differential"]["spread_percentage_points"] == 1.5
    assert result["two_year_yield_differential"]["spread_percentage_points"] == 2.0
    assert result["euro_area_us_inflation_differential"]["spread_percentage_points"] == 0.5
    assert result["growth_differential"]["spread_percentage_points"] == 0.4
    assert result["broad_usd_context"]["status"] == "available_context_only"
    assert all(result[key]["forecast_weight"] == 0.0 for key in result)


def test_calendar_event_identity_timestamp_match_is_verified():
    from v6.macro_live import _event_identity_time_mismatch

    stamp = datetime(2026, 12, 15, 13, 30, tzinfo=timezone.utc)
    assert _event_identity_time_mismatch("usd-cpi.20261215T1330", stamp) is False


def test_calendar_event_identity_timestamp_mismatch_is_detected():
    from v6.macro_live import _event_identity_time_mismatch

    stamp = datetime(2026, 12, 16, 13, 30, tzinfo=timezone.utc)
    assert _event_identity_time_mismatch("usd-retail-sales.20261211T1330", stamp) is True


def test_calendar_event_identity_without_encoded_time_is_not_assumed_mismatched():
    from v6.macro_live import _event_identity_time_mismatch

    stamp = datetime(2026, 12, 15, 13, 30, tzinfo=timezone.utc)
    assert _event_identity_time_mismatch("provider-event-123", stamp) is False


def test_matched_monthly_spread_has_pandas_runtime_dependency_available():
    import pandas as pd
    from v6.macro_live import _matched_monthly_spread

    us = pd.Series([4.0], index=pd.to_datetime(["2026-11-01"], utc=True))
    euro = pd.Series([2.7], index=pd.to_datetime(["2026-11-01"], utc=True))
    result = _matched_monthly_spread(us, euro)
    assert result["status"] == "available_context_only"
    assert abs(result["spread_percentage_points"] - 1.3) < 1e-12
