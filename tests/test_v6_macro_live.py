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
