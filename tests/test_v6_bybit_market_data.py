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
        self.assertIn("OTC FX volume", result["source_semantics"]["volume"])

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

    @patch("v6.bybit_stream.get_bybit_stream_service")
    @patch("v6.forecast_api.fetch_bybit_candles")
    def test_chart_endpoint_merges_fresh_confirmed_stream_candle(self, fetch, get_stream):
        start_ms = int(datetime(2026, 12, 29, 6, 3, tzinfo=timezone.utc).timestamp() * 1000)
        fetch.return_value = {
            "status": "available",
            "provider": "Bybit",
            "provider_family": "bybit_linear",
            "timeframe": "M1",
            "candles": [{
                "time": "2026-12-29T06:03:00+00:00",
                "start_ms": start_ms,
                "open": 1.0670, "high": 1.0673, "low": 1.0668, "close": 1.0671,
                "is_forming": True, "is_complete": False,
            }],
            "candle_count": 0,
            "source_server_time_ms": start_ms + 20_000,
        }
        stream_candle = {
            "time": "2026-12-29T06:03:00+00:00",
            "start_ms": start_ms,
            "open": 1.0670, "high": 1.0675, "low": 1.0668, "close": 1.0674,
            "is_forming": False, "is_complete": True,
            "event_timestamp_ms": start_ms + 50_000,
            "server_timestamp_ms": start_ms + 50_000,
        }
        fake_service = Mock()
        fake_service.snapshot.return_value = {
            "status": "fresh", "enabled": True, "connected": True,
            "stream_fresh": True, "latest_event_received_age_seconds": 1.0,
            "latest_source_event_age_seconds": 1.2,
            "last_message_at_utc": "2026-12-29T06:03:50+00:00",
            "last_error": None, "candles": [stream_candle],
        }
        get_stream.return_value = fake_service
        response = TestClient(app).get("/v6/chart-candles?provider=bybit&timeframe=M1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["candles"][-1]["close"], 1.0674)
        self.assertTrue(data["candles"][-1]["is_complete"])
        self.assertEqual(data["candle_count"], 1)
        self.assertTrue(data["stream"]["merged"])
        self.assertEqual(data["stream"]["latest_source_event_age_seconds"], 1.2)

    @patch("v6.forecast_api.fetch_timeframe", side_effect=AssertionError("hidden provider fallback called"))
    @patch("v6.forecast_api.fetch_twelvedata_candles")
    def test_twelve_data_chart_does_not_use_general_provider_fallback(self, fetch, fallback):
        import pandas as pd
        from datetime import timedelta
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        index = pd.date_range(end=pd.Timestamp(now) - pd.Timedelta(hours=1), periods=40, freq="h", tz="UTC")
        values = [1.08 + i * 0.00001 for i in range(len(index))]
        frame = pd.DataFrame({
            "Open": values,
            "High": [x + 0.0001 for x in values],
            "Low": [x - 0.0001 for x in values],
            "Close": [x + 0.00002 for x in values],
        }, index=index)
        frame.attrs.update({
            "source": "Twelve Data",
            "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
        })
        fetch.return_value = frame
        response = TestClient(app).get("/v6/chart-candles?provider=twelve_data&timeframe=H1&limit=20")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["provider_family"], "twelve_data")
        self.assertEqual(response.json()["provider"], "Twelve Data")
        fallback.assert_not_called()

    @patch("v6.forecast_api.fetch_timeframe", side_effect=AssertionError("hidden provider fallback called"))
    @patch("v6.forecast_api.fetch_twelvedata_candles")
    def test_twelve_data_forming_bar_exposes_snapshot_age_not_tick_age(self, fetch, fallback):
        import pandas as pd
        now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        index = pd.date_range(end=pd.Timestamp(now), periods=40, freq="h", tz="UTC")
        values = [1.08 + i * 0.00001 for i in range(len(index))]
        frame = pd.DataFrame({
            "Open": values,
            "High": [x + 0.0001 for x in values],
            "Low": [x - 0.0001 for x in values],
            "Close": [x + 0.00002 for x in values],
        }, index=index)
        fetched_at = datetime.now(timezone.utc) - pd.Timedelta(seconds=12)
        frame.attrs.update({
            "source": "Twelve Data",
            "source_fetched_at_utc": fetched_at.isoformat(),
            "cache_status": "hit",
            "cache_age_seconds": 12.0,
        })
        fetch.return_value = frame
        response = TestClient(app).get(
            "/v6/chart-candles?provider=twelve_data&timeframe=H1&limit=20"
        )
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertTrue(data["latest_candle_is_forming"])
        forming = data["forming_candle"]
        self.assertAlmostEqual(forming["provider_snapshot_age_seconds"], 12.0, delta=1.0)
        self.assertNotIn("source_observation_age_seconds", forming)
        fallback.assert_not_called()

    def test_chart_endpoint_rejects_unknown_provider(self):
        response = TestClient(app).get("/v6/chart-candles?provider=unknown")
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()