import unittest
from unittest.mock import patch

from fastapi import HTTPException

import numpy as np
import pandas as pd

from v6.chart_intelligence_api import (
    build_chart_intelligence_payload, build_fibonacci_overlay, chart_intelligence,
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
            "quality": {
                "ready": True, "stale": False, "broker_alignment_verified": False,
                "market_session_status": "open",
                "last_candle_close_utc": (index[-1] + pd.Timedelta(hours=1)).isoformat(),
            },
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
        self.assertEqual(result["linked_analytics"]["forecast_validation"], "/v6/forecast-validation")
        self.assertEqual(result["linked_analytics"]["outcome_validation"], "/v6/outcome-validation")
        self.assertEqual(result["linked_analytics"]["outcome_probabilities"], "/v6/outcome-probabilities")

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

    def test_unordered_timestamps_are_rejected_not_silently_sorted(self):
        broken = self.frame.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "unique_and_chronological"):
            build_chart_intelligence_payload(broken, self.metadata, timeframe="H1")

    def test_invalid_ohlc_and_nonfinite_values_are_rejected(self):
        broken = self.frame.copy()
        broken.iloc[10, broken.columns.get_loc("high")] = broken.iloc[10]["low"] - 0.01
        with self.assertRaisesRegex(ValueError, "ohlc_relationships_invalid"):
            build_chart_intelligence_payload(broken, self.metadata, timeframe="H1")
        broken = self.frame.copy()
        broken.iloc[10, broken.columns.get_loc("close")] = np.nan
        with self.assertRaisesRegex(ValueError, "positive_and_finite"):
            build_chart_intelligence_payload(broken, self.metadata, timeframe="H1")

    def test_short_visible_window_keeps_ema200_warmup_and_aligned_series(self):
        result = build_chart_intelligence_payload(self.frame, self.metadata, timeframe="H1", limit=60)
        self.assertEqual(result["market"]["returned_candle_count"], 60)
        self.assertEqual(len(result["studies"]["indicator_series"]), 60)
        self.assertEqual(result["studies"]["indicator_warmup_candle_count"], 360)
        self.assertIsNotNone(result["studies"]["trend"]["ema200"])
        self.assertIsNotNone(result["studies"]["indicator_series"][-1]["ema200"])
        self.assertEqual(
            result["studies"]["indicator_series"][-1]["time"],
            result["market"]["candles"][-1]["time"],
        )

    def test_fibonacci_uses_swing_context_beyond_short_visible_window(self):
        result = build_chart_intelligence_payload(self.frame, self.metadata, timeframe="H1", limit=60)
        self.assertEqual(result["market"]["returned_candle_count"], 60)
        self.assertEqual(result["overlays"]["fibonacci"]["status"], "available")

    def test_fibonacci_downswing_retracements_and_extensions_follow_direction(self):
        count = 360
        index = pd.date_range("2026-01-01T00:00:00Z", periods=count, freq="1h")
        x = np.arange(count, dtype=float)
        close = 1.10 - 0.000002 * x + 0.0008 * np.sin(x / 9.0 + np.pi)
        open_ = np.r_[close[0], close[:-1]]
        down = pd.DataFrame({
            "open": open_, "high": np.maximum(open_, close) + 0.00012,
            "low": np.minimum(open_, close) - 0.00012, "close": close,
        }, index=index)
        result = build_fibonacci_overlay(down)
        self.assertEqual(result["direction"], "downswing")
        retracements = [item["price"] for item in result["levels"] if item["kind"] == "retracement"]
        extensions = [item["price"] for item in result["levels"] if item["kind"] == "extension"]
        self.assertTrue(all(price > result["anchors"]["low"]["price"] for price in retracements))
        self.assertTrue(all(price <= result["anchors"]["low"]["price"] for price in extensions))

    def test_chart_limit_is_bounded_in_contract_builder(self):
        for limit in (0, 29, 501):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "limit_must_be_between"):
                build_chart_intelligence_payload(self.frame, self.metadata, timeframe="H1", limit=limit)

    def test_alignment_key_is_completed_candle_close_not_open(self):
        result = build_chart_intelligence_payload(self.frame, self.metadata, timeframe="H1")
        expected = (self.frame.index[-1] + pd.Timedelta(hours=1)).isoformat()
        self.assertEqual(result["market"]["alignment_key"], expected)
        self.assertNotEqual(result["market"]["alignment_key"], result["market"]["latest_completed_candle_open_utc"])

    def test_forecast_origin_alignment_flags_metadata_disagreement(self):
        metadata = {
            **self.metadata,
            "quality": {
                **self.metadata["quality"],
                "last_candle_close_utc": "2026-12-29T00:00:00+00:00",
            },
        }
        result = build_chart_intelligence_payload(self.frame, metadata, timeframe="H1")
        alignment = result["market"]["forecast_origin_alignment"]
        self.assertEqual(alignment["status"], "mismatch")
        self.assertNotEqual(alignment["difference_seconds"], 0.0)

    def test_manual_drawing_catalogue_is_explicitly_not_server_analysis(self):
        result = build_chart_intelligence_payload(self.frame, self.metadata, timeframe="H1")
        capabilities = result["capabilities"]
        self.assertTrue(capabilities["manual_objects_are_client_drawings"])
        types = {item["type"] for item in capabilities["manual_chart_objects"]}
        self.assertIn("fibonacci_channel", types)
        self.assertIn("long_position", types)
        self.assertIn("elliott_wave_labels", types)
        self.assertIn("reliable_spot_fx_vwap", capabilities["not_claimed_as_available_without_additional_data"])

    def test_unknown_session_status_does_not_become_market_closed(self):
        metadata = {**self.metadata, "quality": {**self.metadata["quality"], "market_session_status": "unknown"}}
        result = build_chart_intelligence_payload(self.frame, metadata, timeframe="H1")
        self.assertEqual(result["market"]["status"], "ready")

    def test_closed_session_and_stale_fallback_are_distinguished(self):
        closed = {**self.metadata, "quality": {**self.metadata["quality"], "market_session_status": "closed"}}
        stale = {**self.metadata, "stale_cache_fallback": True}
        self.assertEqual(build_chart_intelligence_payload(self.frame, closed, timeframe="H1")["market"]["status"], "market_closed")
        self.assertEqual(build_chart_intelligence_payload(self.frame, stale, timeframe="H1")["market"]["status"], "stale")

    @patch("v6.chart_intelligence_api.fetch_timeframe")
    def test_endpoint_uses_existing_market_adapter_and_preserves_timeframe(self, fetch):
        fetch.return_value = (self.frame, self.metadata)
        result = chart_intelligence(timeframe="h1", limit=120)
        fetch.assert_called_once_with("H1", minimum_candles=300)
        self.assertEqual(result["timeframe"], "H1")
        self.assertEqual(result["market"]["returned_candle_count"], 120)

    def test_endpoint_rejects_unsupported_timeframe(self):
        with self.assertRaises(HTTPException) as raised:
            chart_intelligence(timeframe="M5", limit=120)
        self.assertEqual(raised.exception.status_code, 400)

    def test_unready_source_is_not_presented_as_market_ready(self):
        metadata = {**self.metadata, "quality": {"ready": False, "stale": True}}
        result = build_chart_intelligence_payload(self.frame, metadata, timeframe="H1")
        self.assertEqual(result["market"]["status"], "stale")
        self.assertFalse(result["provenance"]["broker_alignment_verified"])


if __name__ == "__main__":
    unittest.main()
