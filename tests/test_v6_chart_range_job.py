import os
import unittest
from unittest.mock import patch

import pandas as pd

from v6 import chart_range_job


class ChartRangeJobTests(unittest.TestCase):
    def test_biquote_loader_requests_only_certified_biquote_gbp_h1(self):
        rows = [
            {
                "time": "2026-12-30T10:00:00+00:00",
                "close": 1.10,
                "complete": True,
                "model_eligible": True,
                "forecast_feature_eligible": True,
            },
            {
                "time": "2026-12-30T11:00:00+00:00",
                "close": 1.11,
                "complete": True,
                "model_eligible": True,
                "forecast_feature_eligible": False,
            },
            {
                "time": "2026-12-30T12:00:00+00:00",
                "close": 1.12,
                "complete": False,
                "model_eligible": True,
                "forecast_feature_eligible": True,
            },
        ]
        with patch("v6.synthetic_archive.load_synthetic_candles", return_value=rows) as load:
            result = chart_range_job._biquote_gbp_rows(1000)
        load.assert_called_once_with(
            "GBP", "H1", limit=1000, model_eligible_only=True, series_kind="biquote"
        )
        self.assertEqual([row["close"] for row in result], [1.10])
        self.assertTrue(result[0]["forecast_feature_eligible"])

    def test_twelve_data_loader_uses_one_cached_direct_provider_request_and_excludes_forming_bar(self):
        frame = pd.DataFrame(
            {
                "Open": [1.10, 1.11],
                "High": [1.12, 1.13],
                "Low": [1.09, 1.10],
                "Close": [1.11, 1.12],
            },
            index=pd.to_datetime([
                "2026-12-30T10:00:00Z",
                "2026-12-30T11:00:00Z",
            ], utc=True),
        )
        frame.attrs.update({
            "source": "Twelve Data",
            "cache_status": "hit",
            "cache_age_seconds": 20.0,
            "source_fetched_at_utc": "2026-12-30T11:30:00+00:00",
        })
        with patch.dict(os.environ, {"TWELVE_DATA_KEY": "test-placeholder"}), \
             patch("v6.twelvedata.fetch_candles", return_value=frame) as fetch:
            rows, metadata = chart_range_job._twelve_data_h1_rows(1000)
        fetch.assert_called_once_with(
            "H1", outputsize=1000, fresh=False, allow_stale=False
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(metadata["provider"], "Twelve Data")
        self.assertEqual(metadata["cache_status"], "hit")
        self.assertTrue(all(row["is_complete"] for row in rows))

    def test_twelve_data_loader_does_not_call_provider_when_not_configured(self):
        with patch.dict(os.environ, {"TWELVE_DATA_KEY": ""}), \
             patch("v6.twelvedata.fetch_candles") as fetch:
            rows, metadata = chart_range_job._twelve_data_h1_rows(1000)
        self.assertEqual(rows, [])
        self.assertEqual(metadata["status"], "not_configured")
        fetch.assert_not_called()

    def test_weekend_stale_source_warming_is_nonfatal_to_scheduled_job(self):
        rows = [{
            "time": "2026-12-04T20:00:00+00:00",
            "open": 1.10, "high": 1.11, "low": 1.09, "close": 1.10,
            "is_complete": True, "model_eligible": True,
            "forecast_feature_eligible": True,
        }]
        stale = {
            "status": "warming",
            "reason": "stale_source_candles",
            "scored_now": 0,
            "skipped_for_gaps": 0,
        }
        with patch("v6.chart_range.ChartRangeStore"), \
             patch("v6.chart_range_job._biquote_gbp_rows", return_value=rows), \
             patch("v6.chart_range_job._twelve_data_h1_rows", return_value=(rows, {"status": "available", "provider": "Twelve Data"})), \
             patch("v6.chart_range_job.journal_and_score", return_value=stale):
            result = chart_range_job.run_scheduled_chart_range_cycle()

        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["sources"]["currency_derived_biquote_gbp_h1"]["reason"], "stale_source_candles")
        self.assertEqual(result["sources"]["twelve_data_h1"]["reason"], "stale_source_candles")
        self.assertFalse(result["component_history_recorded"])

    def test_scheduled_cycle_uses_only_the_two_approved_source_identities(self):
        biquote_rows = [{
            "time": "2026-12-30T10:00:00+00:00",
            "close": 1.10,
            "complete": True,
            "model_eligible": True,
            "forecast_feature_eligible": True,
        }]
        calls = []
        def fake_journal(rows, **kwargs):
            calls.append((rows, kwargs))
            return {"status": "available", "range_type": "no_drift"}

        with patch("v6.chart_range.ChartRangeStore"), \
             patch("v6.chart_range_job._biquote_gbp_rows", return_value=biquote_rows), \
             patch("v6.chart_range_job._twelve_data_h1_rows", return_value=(biquote_rows, {"status": "available", "provider": "Twelve Data"})), \
             patch("v6.chart_range_job.journal_and_score", side_effect=fake_journal):
            result = chart_range_job.run_scheduled_chart_range_cycle()

        identities = {
            (kwargs["provider"], kwargs["route"], kwargs["history_mode"], kwargs["timeframe"])
            for _rows, kwargs in calls
        }
        self.assertEqual(identities, {
            ("currency_derived", "GBP", "biquote", "H1"),
            ("twelve_data", "DIRECT", "native", "H1"),
        })
        self.assertEqual(len(calls), 2)
        self.assertFalse(result["component_history_recorded"])
        self.assertEqual(result["twelve_data_fetches_max"], 1)


if __name__ == "__main__":
    unittest.main()
