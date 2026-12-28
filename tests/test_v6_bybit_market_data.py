import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from v6.bybit_market_data import fetch_candles
from v6_app import app


class BybitMarketDataTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 28, 12, 3, 30, tzinfo=timezone.utc)

    @patch("v6.bybit_market_data.requests.get")
    def test_parses_completed_and_forming_candles_without_relabelling(self, get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "retCode": 0,
            "retMsg": "OK",
            "time": 1798459410000,
            "result": {
                "list": [
                    ["1798459380000", "1.0670", "1.0674", "1.0668", "1.0672", "125.0", "133.4"],
                    ["1798459320000", "1.0665", "1.0671", "1.0662", "1.0670", "98.0", "105.1"],
                ]
            },
        }
        get.return_value = response
        result = fetch_candles("M1", limit=2, now=self.now)
        self.assertEqual(result["provider_instrument"], "EURUSDUSDT")
        self.assertEqual(result["provider_family"], "bybit_linear")
        self.assertTrue(result["candles"][-1]["is_forming"])
        self.assertFalse(result["candles"][-1]["is_complete"])
        self.assertTrue(result["candles"][0]["is_complete"])
        self.assertTrue(result["source_semantics"]["not_spot"])
        self.assertTrue(result["source_semantics"]["not_executable_broker_quote"])
        self.assertIn("not OTC spot", result["source_semantics"]["volume"])

    def test_rejects_unsupported_timeframe(self):
        with self.assertRaises(ValueError):
            fetch_candles("M2", now=self.now)

    def test_rejects_naive_clock(self):
        with self.assertRaises(ValueError):
            fetch_candles("M1", now=datetime(2026, 12, 28, 12, 3, 30))

    @patch("v6.forecast_api.fetch_bybit_candles")
    def test_chart_endpoint_selects_bybit_provider(self, fetch):
        fetch.return_value = {
            "status": "available",
            "provider": "Bybit",
            "provider_family": "bybit_linear",
            "candles": [{"time": "2026-12-28T12:03:00+00:00", "is_forming": True}],
        }
        response = TestClient(app).get("/v6/chart-candles?provider=bybit&timeframe=M1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["provider_family"], "bybit_linear")
        fetch.assert_called_once_with("M1", limit=300)

    def test_chart_endpoint_rejects_unknown_provider(self):
        response = TestClient(app).get("/v6/chart-candles?provider=unknown")
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
