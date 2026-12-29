import unittest

import numpy as np
import pandas as pd
from unittest.mock import patch

from v6.chart_intelligence_api import (
    build_chart_intelligence_payload, build_fibonacci_overlay,
    latest_currency_derived_forecast,
)


class ChartIntelligenceContractTests(unittest.TestCase):
    def setUp(self):
        count = 360
        index = pd.date_range("2026-01-01T00:00:00Z", periods=count, freq="1h")
        # Deterministic oscillating trend creates confirmed highs and lows.
        x = np.arange(count, dtype=float)
        close = 1.08 + 0.000002 * x + 0.0008 * np.sin(x / 9.0)
        open_ = np.r_[close[0], close[:-1]]
        high = np.maximum(open_, close) + 0.00012
        low = np.minimum(open_, close) - 0.00012
        self.frame = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=index)
        self.metadata = {
            "source": "Twelve Data",
            "provider_family": "twelve_data",
            "source_role": "selected_provider",
            "selected_source": "Twelve Data",
            "retrieved_at_utc": "2026-12-29T12:00:00+00:00",
            "quality": {"ready": True, "stale": False, "broker_alignment_verified": False},
            "limitations": ["research feed only"],
        }

    def test_payload_is_frontend_composable_and_preserves_provenance(self):
        result = build_chart_intelligence_payload(self.frame, self.metadata, timeframe="H1", limit=120)
        self.assertEqual(result["schema_version"], "1.0")
        self.assertEqual(result["instrument"], "EUR/USD")
        self.assertEqual(result["market"]["returned_candle_count"], 120)
        self.assertTrue(all(row["is_complete"] and not row["is_forming"] for row in result["market"]["candles"]))
        self.assertEqual(result["provenance"]["source"], "Twelve Data")
        self.assertFalse(result["trading_enabled"])
        self.assertIn("/v6/forecast-path", result["linked_analytics"]["forecast_path"])

    def test_fibonacci_levels_are_ordered_and_anchored_to_confirmed_swings(self):
        result = build_fibonacci_overlay(self.frame)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["method"], "latest_two_confirmed_opposing_fractal_swings")
        self.assertEqual(len(result["levels"]), 10)
        self.assertLess(result["anchors"]["first"]["time"], result["anchors"]["second"]["time"])
        self.assertTrue(all(level["price"] > 0 for level in result["levels"]))
        self.assertIn("confirmation_time", result["anchors"]["first"])

    def test_fibonacci_warms_without_enough_confirmed_swings(self):
        result = build_fibonacci_overlay(self.frame.iloc[:12])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["levels"], [])

    def test_chart_rejects_duplicate_or_unordered_timestamps(self):
        broken = pd.concat([self.frame, self.frame.iloc[[-1]]])
        with self.assertRaises(ValueError):
            build_chart_intelligence_payload(broken, self.metadata, timeframe="H1")

    @patch("v6.currency_store.load_currency_forecast")
    def test_currency_forecast_read_is_persisted_and_not_refit(self, loader):
        loader.return_value = {
            "issued_at": "2026-12-29T12:00:00+00:00",
            "candle_close_at": "2026-12-29T11:00:00+00:00",
            "validation_summary": {"status": "unvalidated"},
            "forecast": {"status": "available", "factors": {"eur_strength": 0.2}},
        }
        result = latest_currency_derived_forecast("H1", 72)
        self.assertEqual(result["status"], "available")
        self.assertFalse(result["provenance"]["training_runs_on_request"])
        self.assertEqual(result["forecast"]["factors"]["eur_strength"], 0.2)
        loader.assert_called_once()

    @patch("v6.currency_store.load_currency_forecast", return_value=None)
    def test_currency_forecast_missing_is_explicitly_unavailable(self, loader):
        result = latest_currency_derived_forecast("H1", 72)
        self.assertEqual(result["status"], "unavailable")
        self.assertIsNone(result["forecast"])
        self.assertFalse(result["trading_enabled"])

    def test_unready_source_is_not_presented_as_market_ready(self):
        metadata = {**self.metadata, "quality": {"ready": False, "stale": True}}
        result = build_chart_intelligence_payload(self.frame, metadata, timeframe="H1")
        self.assertEqual(result["market"]["status"], "not_ready")
        self.assertFalse(result["provenance"]["broker_alignment_verified"])


if __name__ == "__main__":
    unittest.main()
