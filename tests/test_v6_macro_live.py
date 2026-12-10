import unittest
from datetime import datetime, timezone

from v6.macro_live import build_macro_context, _metric_from_index_rows


class LiveMacroContextTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc)
        self.calendar = {
            "status": "available",
            "provider": "ShowMyTrades",
            "retrieved_at_utc": "2026-12-10T14:00:00+00:00",
            "server_time_utc": "2026-12-10T14:00:00+00:00",
            "coverage_start_utc": "2026-12-10T00:00:00+00:00",
            "coverage_end_utc": "2026-12-17T14:00:00+00:00",
            "coverage_verified": True,
            "invalid_event_time_count": 0,
            "events": [{
                "id": "usd-core-cpi-mom.20261210T1330",
                "title": "Consumer Price Index ex Food & Energy MoM",
                "currency": "USD",
                "impact": "high",
                "datetime_utc": "2026-12-10T13:30:00+00:00",
                "period": "2026-11",
                "forecast": "0.2%",
                "previous": "0.3%",
                "actual": "",
                "status": "scheduled",
                "forecast_updated_at": "",
            }],
        }
        self.bls = {
            "status": "available",
            "provider": "US Bureau of Labor Statistics",
            "api": "BLS Public Data API v1",
            "retrieved_at_utc": "2026-12-10T14:00:00+00:00",
            "periods_aligned": True,
            "headline": {"latest_period": "2026-11", "mom_percent": -0.083},
            "core": {"latest_period": "2026-11", "mom_percent": 0.245},
            "limitations": [],
        }

    def test_calendar_consensus_is_reconciled_to_official_matching_period(self):
        result = build_macro_context(
            calendar=self.calendar, bls=self.bls,
            retrieved_at_utc=self.now, days=7,
        )
        reconciliation = result["cpi"]["calendar_reconciliation"][0]["official_reconciliation"]
        self.assertEqual(reconciliation["status"], "matched_period")
        self.assertAlmostEqual(reconciliation["actual_percent"], 0.245)
        self.assertAlmostEqual(reconciliation["calendar_consensus_percent"], 0.2)
        self.assertAlmostEqual(reconciliation["surprise_percentage_points"], 0.045)
        self.assertEqual(reconciliation["directional_fx_signal"], "NOT_COMPUTED")
        self.assertEqual(result["forecast_integration"]["status"], "context_only_not_used_in_forecast_path")

    def test_mismatched_period_does_not_create_actual_or_surprise(self):
        calendar = {**self.calendar, "events": [{**self.calendar["events"][0], "period": "2026-10"}]}
        result = build_macro_context(calendar=calendar, bls=self.bls, retrieved_at_utc=self.now)
        reconciliation = result["cpi"]["calendar_reconciliation"][0]["official_reconciliation"]
        self.assertEqual(reconciliation["status"], "awaiting_matching_official_period")
        self.assertIsNone(reconciliation["actual_percent"])
        self.assertIsNone(reconciliation["surprise_percentage_points"])

    def test_unverified_calendar_coverage_is_unknown_not_low(self):
        calendar = {**self.calendar, "coverage_verified": False}
        result = build_macro_context(calendar=calendar, bls=self.bls, retrieved_at_utc=self.now)
        self.assertEqual(result["calendar"]["event_risk"], "UNKNOWN")

    def test_missing_sources_remain_unavailable_without_directional_call(self):
        result = build_macro_context(calendar=None, bls=None, retrieved_at_utc=self.now)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["directional_fx_signal"], "NOT_COMPUTED")
        self.assertEqual(result["calendar"]["event_risk"], "UNKNOWN")
        self.assertFalse(result["trading_enabled"])

    def test_monthly_index_change_is_calculated_from_adjacent_periods(self):
        rows = [
            {"year": 2026, "month": 10, "period": "2026-10", "index": 100.0},
            {"year": 2026, "month": 11, "period": "2026-11", "index": 100.2},
        ]
        metric = _metric_from_index_rows(rows)
        self.assertAlmostEqual(metric["mom_percent"], 0.2)


if __name__ == "__main__":
    unittest.main()
