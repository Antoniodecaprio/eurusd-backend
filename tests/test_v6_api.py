import unittest
from fastapi.testclient import TestClient
from v6_app import app

class V6ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_status_enables_research_forecasts_but_disables_execution(self):
        data = self.client.get("/v6/status").json()
        self.assertFalse(data["mt5_execution_enabled"])
        self.assertFalse(data["live_trading_enabled"])
        self.assertTrue(data["forecast_models_enabled"])
        self.assertTrue(data["forecast_arena_enabled"])
        self.assertEqual(data["forecast_arena_horizon_hours"], 72)
        self.assertEqual(data["forecast_arena_refresh_hours"], 6)
        self.assertEqual(data["demo_risk_limit_pct"], 0.5)


    def test_market_quality_returns_compact_summary_without_candles(self):
        from unittest.mock import patch

        fake = {
            "symbol": "EURUSD=X",
            "source": "test",
            "retrieved_at_utc": "2026-11-27T00:00:00+00:00",
            "timeframes": {
                "M15": {
                    "status": "ready",
                    "metadata": {
                        "limitations": ["research feed"],
                        "quality": {
                            "candle_count": 200,
                            "last_candle_close_utc": "2026-11-27T00:00:00+00:00",
                            "age_seconds": 30,
                            "stale": False,
                            "missing_interval_count": 4,
                            "missing_interval_interpretation": "Raw elapsed-time gaps; not session-aware.",
                            "duplicate_count": 0,
                            "invalid_count": 0,
                            "ready": True,
                            "reasons": [],
                        },
                    },
                    "candles": [{"time": "should-not-be-returned"}],
                },
            },
        }
        with patch("v6_app.fetch_market_snapshot", return_value=fake):
            response = self.client.get("/v6/market-quality")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["timeframes"]["M15"]["candle_count"], 200)
        self.assertNotIn("candles", data["timeframes"]["M15"])
        self.assertFalse(data["trading_enabled"])


    def test_currency_forecast_research_endpoint_is_available_and_non_trading(self):
        from unittest.mock import patch
        fake = {
            "status": "available", "median": 1.09, "probability_up": 0.55,
            "diagnostics": {"model_family": "currency_strength_supervised_walk_forward_ensemble"},
        }
        with patch("v6.forecast_api.fetch_timeframe", return_value=("candles", {"source": "test", "quality": {}})), \
             patch("v6.currency_intelligence.fit_currency_derived_forecast", return_value=fake):
            response = self.client.get("/v6/research/currency-forecast?timeframe=H1&horizon_bars=72")
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json()["status"], {"available", "warming"})
        self.assertFalse(response.json()["trading_enabled"])

    def test_arena_mutation_endpoints_require_secret(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {"V6_ARENA_CRON_SECRET": "test-secret"}):
            self.assertEqual(self.client.post("/v6/arena/run").status_code, 401)
            self.assertEqual(self.client.post("/v6/arena/settle").status_code, 401)
            headers = {"X-Arena-Cron-Secret": "wrong"}
            self.assertEqual(self.client.post("/v6/arena/run", headers=headers).status_code, 401)
            headers = {"X-Arena-Cron-Secret": "test-secret"}
            with patch("v6.forecast_api.fetch_timeframe", return_value=("candles", {})), \
                 patch("v6.forecast_arena.run_forecast_cycle", return_value={"status": "recorded"}):
                self.assertEqual(self.client.post("/v6/arena/run", headers=headers).status_code, 200)

    def test_root_identifies_staging(self):
        data = self.client.get("/").json()
        self.assertEqual(data["version"], "6.0.0-dev")
        self.assertEqual(data["environment"], "staging")

if __name__ == "__main__":
    unittest.main()
