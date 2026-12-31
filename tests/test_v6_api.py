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

    def test_health_accepts_head_for_free_uptime_monitors(self):
        response = self.client.head("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"")
        self.assertEqual(response.headers.get("content-type"), "application/json")

    def test_status_enables_research_forecasts_but_disables_execution(self):
        data = self.client.get("/v6/status").json()
        self.assertFalse(data["mt5_execution_enabled"])
        self.assertFalse(data["live_trading_enabled"])
        self.assertTrue(data["forecast_models_enabled"])
        self.assertTrue(data["forecast_arena_enabled"])
        self.assertEqual(data["forecast_arena_horizon_hours"], 72)
        self.assertEqual(data["forecast_arena_refresh_hours"], 6)
        self.assertEqual(data["demo_risk_limit_pct"], 0.5)


    def test_status_reports_actual_provider_fallback_order_and_dukascopy_semantics(self):
        from unittest.mock import patch

        with patch.dict("os.environ", {
            "TWELVE_DATA_KEY": "test-key",
        }):
            data = self.client.get("/v6/status").json()

        self.assertIn("Dukascopy historical M15/H1 fallback", data["market_data_provider"])
        self.assertEqual(data["market_data_fallback_order"][0], "Twelve Data (when configured)")
        duka = data["market_data_sources"]["dukascopy"]
        self.assertTrue(duka["adapter_enabled"])
        self.assertTrue(duka["historical_only"])
        self.assertFalse(duka["realtime_stream"])
        self.assertTrue(duka["bid_ask_available"])
        self.assertEqual(duka["supported_timeframes"], ["M15", "H1"])
        self.assertEqual(duka["derived_timeframes"]["H4"], "aggregated from completed H1 candles")
        self.assertEqual(data["market_data_sources"]["twelve_data"]["role"], "primary when configured")
        self.assertNotIn("oanda", data["market_data_sources"])
        synthetic = data["market_data_sources"]["biquote_synthetic_cross"]
        self.assertEqual(synthetic["supported_timeframes"], ["H4", "D1"])
        self.assertEqual(synthetic["source_independence_status"], "not_verified_by_route_diversity")
        self.assertIn("same BiQuote upstream", synthetic["route_independence_note"])
        self.assertFalse(synthetic["direct_eurusd_reference_used"])
        self.assertIn("stale_persisted", data["market_data_sources"]["persisted_provider_snapshot"]["freshness"])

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
        from contextlib import nullcontext
        from unittest.mock import Mock, patch
        with patch.dict("os.environ", {"V6_ARENA_CRON_SECRET": "test-secret"}):
            self.assertEqual(self.client.post("/v6/arena/run").status_code, 401)
            self.assertEqual(self.client.post("/v6/arena/settle").status_code, 401)
            self.assertEqual(self.client.post("/v6/chart-range/run").status_code, 401)
            headers = {"X-Arena-Cron-Secret": "wrong"}
            self.assertEqual(self.client.post("/v6/arena/run", headers=headers).status_code, 401)
            headers = {"X-Arena-Cron-Secret": "test-secret"}
            fake_lease_store = Mock()
            fake_lease_store.acquire_lease.return_value = True
            fake_lease_store.record_model_runs.side_effect = lambda _cycle_id, rows: len(rows)
            with patch("v6.forecast_api.fetch_timeframe", return_value=("candles", {})), \
                 patch("v6.forecast_arena.run_forecast_cycle", return_value={
                     "status": "recorded",
                     "forecast": {
                         "cycle_id": "cycle-test",
                         "standalone_models": {},
                         "supplementary_models": {},
                     },
                 }), \
                 patch("v6.aire.store.AIREStore", return_value=fake_lease_store), \
                 patch("v6.runtime_guard.HEAVY.reserve", return_value=nullcontext()):
                response = self.client.post("/v6/arena/run", headers=headers)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["attempt"]["status"], "succeeded")
                fake_lease_store.acquire_lease.assert_called_once()
                fake_lease_store.release_lease.assert_called_once()
            with patch("v6.chart_range_job.run_scheduled_chart_range_cycle", return_value={
                "status": "complete",
                "scheduled_only": True,
                "sources": {},
            }), patch("v6.runtime_guard.HEAVY.reserve", return_value=nullcontext()):
                range_response = self.client.post("/v6/chart-range/run", headers=headers)
            self.assertEqual(range_response.status_code, 200)
            self.assertTrue(range_response.json()["scheduled_only"])

    def test_aire_reflection_schedule_is_due_when_no_current_day_report_exists(self):
        from datetime import datetime, timezone
        from v6_app import _aire_reflection_due

        now = datetime(2026, 12, 16, 13, 0, tzinfo=timezone.utc)
        self.assertTrue(_aire_reflection_due(None, now))
        self.assertTrue(_aire_reflection_due({"generated_at": "2026-12-15T23:59:59Z"}, now))
        self.assertFalse(_aire_reflection_due({"generated_at": "2026-12-16T00:43:32Z"}, now))
        self.assertTrue(_aire_reflection_due({"generated_at": "invalid"}, now))

    def test_aire_reflection_next_run_is_daily_at_0230_utc(self):
        from datetime import datetime, timezone
        from v6_app import _next_aire_reflection_run

        before = datetime(2026, 12, 16, 2, 0, tzinfo=timezone.utc)
        after = datetime(2026, 12, 16, 13, 0, tzinfo=timezone.utc)
        self.assertEqual(_next_aire_reflection_run(before).isoformat(), "2026-12-16T02:30:00+00:00")
        self.assertEqual(_next_aire_reflection_run(after).isoformat(), "2026-12-17T02:30:00+00:00")

    def test_root_identifies_staging(self):
        data = self.client.get("/").json()
        self.assertEqual(data["version"], "6.0.0-dev")
        self.assertEqual(data["environment"], "staging")

if __name__ == "__main__":
    unittest.main()
