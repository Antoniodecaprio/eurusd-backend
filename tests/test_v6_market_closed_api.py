"""Tests for explicit FX market-closed API status."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from v6_app import app


class MarketClosedApiTests(unittest.TestCase):
    def test_market_endpoints_report_market_closed_not_provider_unavailable(self):
        client = TestClient(app)
        item = {
            "status": "market_closed",
            "metadata": {
                "source": "Twelve Data",
                "retrieved_at_utc": "2026-12-26T17:00:00+00:00",
                "quality": {
                    "timeframe": "H1",
                    "source": "Twelve Data",
                    "candle_count": 100,
                    "last_candle_close_utc": "2026-12-24T22:00:00+00:00",
                    "age_seconds": 240000.0,
                    "stale": True,
                    "market_session_status": "closed_weekend",
                    "session_closed_candle_count": 25,
                    "missing_interval_count": 0,
                    "ready": False,
                    "reasons": ["fx_market_closed"],
                },
            },
            "candles": [{
                "time": "2026-12-24T21:00:00+00:00",
                "open": 1.10, "high": 1.11, "low": 1.09, "close": 1.105,
            }],
        }
        result = {
            "symbol": "EUR/USD",
            "source": "Twelve Data primary",
            "retrieved_at_utc": "2026-12-26T17:00:00+00:00",
            "cache": {"status": "miss"},
            "timeframes": {"H1": item},
        }
        with patch("v6_app.fetch_market_snapshot", return_value=result):
            snapshot = client.get("/v6/market-snapshot")
            quality = client.get("/v6/market-quality")
            compact = client.get("/v6/market-snapshot-lite?timeframes=H1&limit=1")

        assert snapshot.status_code == 200
        assert snapshot.json()["overall_status"] == "market_closed"
        assert quality.status_code == 200
        assert quality.json()["overall_status"] == "market_closed"
        assert quality.json()["timeframes"]["H1"]["market_session_status"] == "closed_weekend"
        assert compact.status_code == 200
        assert compact.json()["overall_status"] == "market_closed"
        assert len(compact.json()["timeframes"]["H1"]["candles"]) == 1
