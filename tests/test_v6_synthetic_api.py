import unittest
from unittest.mock import patch

from fastapi import HTTPException

from v6.synthetic_api import (
    _assert_synthetic_research_access,
    _safe_capture_status,
    synthetic_fx_candles,
    synthetic_fx_chart_analysis,
    synthetic_fx_live,
)


class SyntheticApiSecurityTests(unittest.TestCase):
    def test_detailed_research_api_requires_configured_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(HTTPException) as raised:
                _assert_synthetic_research_access(None)
        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail, "synthetic_research_access_not_configured")

    def test_detailed_research_api_rejects_missing_or_wrong_key(self):
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            for supplied in (None, "wrong-secret"):
                with self.assertRaises(HTTPException) as raised:
                    _assert_synthetic_research_access(supplied)
                self.assertEqual(raised.exception.status_code, 401)

    def test_live_quote_api_requires_the_configured_synthetic_key(self):
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            with self.assertRaises(HTTPException) as raised:
                synthetic_fx_live(None)
        self.assertEqual(raised.exception.status_code, 401)

    @patch("v6.synthetic_capture.get_capture_service")
    def test_live_quote_api_returns_snapshot_only_after_key_validation(self, get_service):
        expected = {
            "status": "live",
            "direct_eurusd": {"mid": 1.0803, "fresh_for_live_analysis": True},
            "pip_changes": {"1m": {"status": "available", "change_pips": 3.0}},
            "trading_enabled": False,
        }
        service = get_service.return_value
        service.live_market_snapshot.return_value = expected
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            result = synthetic_fx_live("test-secret")
        self.assertEqual(result, expected)
        service.live_market_snapshot.assert_called_once_with()

    def test_detailed_research_api_accepts_correct_key(self):
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            _assert_synthetic_research_access("test-secret")


    def test_direct_route_is_accepted_as_separate_reference_candle_series(self):
        from v6.synthetic_api import _validated_route
        self.assertEqual(_validated_route("direct"), "DIRECT")

    def test_d1_synthetic_candle_endpoint_is_available_with_correct_session_note(self):
        rows = [{
            "time": "2026-12-21T00:00:00Z",
            "open": 1.08, "high": 1.081, "low": 1.079, "close": 1.0805,
            "complete": True, "model_eligible": True,
        }]
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}), \
             patch("v6.synthetic_api.load_synthetic_candles", return_value=rows):
            result = synthetic_fx_candles(
                route="GBP", timeframe="D1", limit=10,
                model_eligible_only=True, x_v6_synthetic_key="test-secret",
            )
        self.assertEqual(result["timeframe"], "D1")
        self.assertEqual(result["observations_returned"], 1)
        self.assertIn("UTC calendar day", result["session_boundary"])


    def test_public_status_removes_bid_ask_mid_and_spread_values(self):
        state = {
            "last_tick_by_symbol": {
                "EURGBP": {
                    "event_timestamp": "2026-12-26T10:00:00Z",
                    "available_at": "2026-12-26T10:00:00.1Z",
                    "source": "BiQuote:ScoreCM.com",
                    "bid": 0.855,
                    "ask": 0.856,
                }
            },
            "last_route_diagnostics": {
                "GBP": {
                    "event_timestamp": "2026-12-26T10:00:00Z",
                    "available_at": "2026-12-26T10:00:00.1Z",
                    "bid": 1.085,
                    "ask": 1.086,
                    "mid": 1.0855,
                    "spread": 0.001,
                    "component_skew_ms": 100,
                    "source_signature": ["BiQuote:ScoreCM.com"],
                }
            },
        }
        safe = _safe_capture_status(state)
        self.assertNotIn("bid", safe["last_tick_by_symbol"]["EURGBP"])
        self.assertNotIn("ask", safe["last_tick_by_symbol"]["EURGBP"])
        self.assertNotIn("bid", safe["last_route_diagnostics"]["GBP"])
        self.assertNotIn("mid", safe["last_route_diagnostics"]["GBP"])
        self.assertEqual(
            safe["last_route_diagnostics"]["GBP"]["component_skew_ms"], 100
        )


    def test_currency_derived_chart_returns_completed_cross_rate_candles_and_studies(self):
        import pandas as pd

        rows = []
        start = pd.Timestamp("2026-12-01T00:00:00Z")
        price = 1.08
        for index in range(240):
            close = price + 0.00002 * index + 0.00008 * ((index % 7) - 3)
            rows.append({
                "time": (start + pd.Timedelta(hours=index)).isoformat().replace("+00:00", "Z"),
                "open": close - 0.00003,
                "high": close + 0.00010,
                "low": close - 0.00010,
                "close": close,
                "complete": True,
                "model_eligible": index % 4 != 0,
                "archive_snapshot_id": "snapshot-test",
            })
        rows.append({
            "time": (start + pd.Timedelta(hours=240)).isoformat().replace("+00:00", "Z"),
            "open": 1.085, "high": 1.086, "low": 1.084, "close": 1.0855,
            "complete": False, "model_eligible": False,
        })
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            with patch("v6.synthetic_api.load_synthetic_candles", return_value=rows):
                result = synthetic_fx_chart_analysis(
                    route="GBP", timeframe="H1", limit=500,
                    x_v6_synthetic_key="test-secret",
                )
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["provider_family"], "currency_derived_cross_rate")
        self.assertEqual(result["route"], "GBP")
        self.assertEqual(result["route_formula"], "EUR/GBP × GBP/USD")
        self.assertEqual(result["completed_candle_count"], 240)
        self.assertEqual(result["latest_candle_time"], rows[-2]["time"])
        self.assertEqual(result["oldest_candle_time"], rows[0]["time"])
        self.assertEqual(result["archived_candle_count"], 241)
        self.assertEqual(result["model_eligible_candle_count"], 180)
        self.assertTrue(all(row["is_complete"] for row in result["candles"]))
        self.assertEqual(result["candles"][-1]["time"], rows[-2]["time"])
        self.assertEqual(result["indicator_schema_version"], "2.0")
        self.assertEqual(result["indicator_series"][-1]["time"], result["as_of_candle"])
        self.assertFalse(result["trading_enabled"])
        self.assertEqual(result["price_basis"], "currency_derived_cross_rate_mid_ohlc_not_broker_bid_ask")

    def test_currency_derived_chart_rejects_direct_reference_route(self):
        with patch.dict("os.environ", {"V6_SYNTHETIC_API_KEY": "test-secret"}):
            with self.assertRaises(HTTPException) as raised:
                synthetic_fx_chart_analysis(
                    route="DIRECT", timeframe="H1", limit=100,
                    x_v6_synthetic_key="test-secret",
                )
        self.assertEqual(raised.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
