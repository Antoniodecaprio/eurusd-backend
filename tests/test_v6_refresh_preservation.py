import os
import unittest
from unittest.mock import patch

import pandas as pd

from v6.forecast_api import refresh_currency_derived_forecast


class CurrencyForecastRefreshPreservationTests(unittest.TestCase):
    def setUp(self):
        self.close_at = "2026-12-27T06:00:00Z"
        self.frame = pd.DataFrame(
            {"close": [1.08]},
            index=pd.DatetimeIndex([pd.Timestamp(self.close_at)]),
        )
        self.metadata = {
            "source": "Twelve Data",
            "quality": {
                "last_candle_close_utc": self.close_at,
                "candle_count": 900,
            },
        }

    @patch.dict(os.environ, {"V6_CURRENCY_REFRESH_SECRET": "test-secret"})
    @patch("v6.forecast_api.fetch_timeframe")
    @patch("v6.currency_store.load_currency_forecast")
    @patch("v6.currency_intelligence.fit_currency_derived_forecast")
    def test_same_latest_completed_candle_is_explicitly_preserved(
        self, fit, load, fetch
    ):
        load.return_value = {
            "candle_close_at": self.close_at,
            "issued_at": "2026-12-27T05:00:00Z",
        }
        fetch.return_value = (self.frame, self.metadata)

        result = refresh_currency_derived_forecast("test-secret", "H1", 72)

        self.assertEqual(result["status"], "unchanged")
        self.assertTrue(result["forecast_preserved"])
        self.assertEqual(result["candle_close_at"], self.close_at)
        self.assertEqual(result["reason"], "latest_completed_candle_already_forecast")
        self.assertIn("market_data_fetch_ms", result["refresh_stage_timings_ms"])
        self.assertEqual(result["refresh_stage_timings_ms"]["model_fit_and_validation_ms"], 0.0)
        fit.assert_not_called()
        load.assert_called_once_with(timeframe="H1", horizon_bars=72)

    @patch.dict(os.environ, {"V6_CURRENCY_REFRESH_SECRET": "test-secret"})
    @patch("v6.forecast_api.fetch_timeframe")
    @patch("v6.currency_store.load_currency_forecast")
    @patch("v6.currency_intelligence.fit_currency_derived_forecast")
    def test_missing_latest_candle_timestamp_does_not_claim_unchanged(
        self, fit, load, fetch
    ):
        load.return_value = {
            "candle_close_at": self.close_at,
            "issued_at": "2026-12-27T05:00:00Z",
        }
        metadata = {"source": "Twelve Data", "quality": {"candle_count": 900}}
        fetch.return_value = (self.frame, metadata)

        result = refresh_currency_derived_forecast("test-secret", "H1", 72)

        self.assertEqual(result["status"], "refresh_failed")
        self.assertTrue(result["forecast_preserved"])
        self.assertEqual(result["reason"], "latest_completed_candle_timestamp_missing")
        fit.assert_not_called()

    @patch.dict(os.environ, {"V6_CURRENCY_REFRESH_SECRET": "test-secret"})
    @patch("v6.forecast_api.fetch_timeframe")
    @patch("v6.currency_store.load_currency_forecast")
    @patch("v6.currency_intelligence.fit_currency_derived_forecast")

    @patch.dict(os.environ, {"V6_CURRENCY_REFRESH_SECRET": "test-secret"})
    @patch("v6.forecast_api.fetch_timeframe")
    @patch("v6.currency_store.load_currency_forecast")
    @patch("v6.currency_intelligence.fit_currency_derived_forecast")
    def test_timezone_naive_latest_candle_timestamp_fails_closed(
        self, fit, load, fetch
    ):
        load.return_value = {
            "candle_close_at": self.close_at,
            "issued_at": "2026-12-27T05:00:00Z",
        }
        metadata = {
            "source": "Twelve Data",
            "quality": {
                "last_candle_close_utc": "2026-12-27T06:00:00",
                "candle_count": 900,
            },
        }
        fetch.return_value = (self.frame, metadata)

        result = refresh_currency_derived_forecast("test-secret", "H1", 72)

        self.assertEqual(result["status"], "refresh_failed")
        self.assertTrue(result["forecast_preserved"])
        self.assertEqual(
            result["reason"],
            "latest_completed_candle_timestamp_invalid",
        )
        fit.assert_not_called()

    def test_failed_fit_does_not_claim_preservation_when_no_cached_forecast(
        self, fit, load, fetch
    ):
        load.return_value = None
        fetch.return_value = (self.frame, self.metadata)
        fit.return_value = {
            "status": "unavailable",
            "reason": "insufficient_model_history",
            "diagnostics": {},
        }

        result = refresh_currency_derived_forecast("test-secret", "H1", 72)

        self.assertEqual(result["status"], "refresh_failed")
        self.assertFalse(result["forecast_preserved"])
        self.assertEqual(result["reason"], "insufficient_model_history")


if __name__ == "__main__":
    unittest.main()
