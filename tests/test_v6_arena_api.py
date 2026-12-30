import os
import time
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException

from v6.forecast_api import (
    _build_aire_model_health_rows,
    _build_aire_model_run_rows,
    _run_with_timeout,
    arena_run,
)
from v6.aire.registry import MODEL_SPECS
from v6.aire.store import AIREStore


class V6ArenaOperationalTests(unittest.TestCase):
    def test_telemetry_rows_cover_every_registered_model(self):
        payload = {
            "cycle_id": "cycle-test",
            "issued_at": "2026-12-13T14:00:00+00:00",
            "standalone_models": {
                "CURRENCY_DERIVED": {
                    "status": "available",
                    "diagnostics": {"aire_runtime_ms": 12.0},
                },
            },
            "supplementary_models": {},
        }
        rows = _build_aire_model_run_rows(payload)
        by_id = {row["model_id"]: row for row in rows}
        self.assertEqual(set(by_id), {spec.model_id for spec in MODEL_SPECS})
        self.assertEqual(by_id["CURRENCY_DERIVED"]["status"], "succeeded")
        self.assertEqual(by_id["ARIMA"]["status"], "failed")
        self.assertEqual(by_id["ARIMA"]["error_type"], "ModelOutputMissing")

    def test_unobserved_models_report_awaiting_data_with_next_action(self):
        rows = _build_aire_model_health_rows({
            "models": [{
                "model_id": "ARIMA",
                "health": "degraded",
                "consecutive_failures": 2,
                "latest": {"cycle_id": "cycle-1", "status": "failed", "error_message": "fit_timeout"},
                "last_successful_execution": "2026-12-12T12:00:00+00:00",
            }]
        })
        by_id = {row["model_id"]: row for row in rows}
        missing = by_id["CURRENCY_DERIVED"]
        self.assertEqual(missing["health"], "awaiting_data")
        self.assertTrue(missing["reason"])
        self.assertTrue(missing["dependencies"])
        self.assertTrue(missing["next_action"])
        self.assertIsNone(missing["last_successful_execution"])
        self.assertEqual(by_id["ARIMA"]["reason"], "fit_timeout")
        self.assertEqual(by_id["ARIMA"]["last_successful_execution"], "2026-12-12T12:00:00+00:00")

    def test_provider_comparison_timeout_is_degraded_not_blocking(self):
        from threading import Event
        release = Event()
        def slow_fetch(_timeframe):
            release.wait(1.0)
            return {"status": "available"}
        try:
            result = _run_with_timeout(slow_fetch, "H1", timeout_seconds=0.01)
        finally:
            release.set()
        self.assertEqual(result["status"], "degraded")
        self.assertIn("timeout", result["reason"])

    def test_arena_lease_conflict_is_http_409_not_successful_skip(self):
        with patch.dict(os.environ, {"V6_ARENA_CRON_SECRET": "test-secret"}):
            with patch("v6.aire.store.AIREStore") as store_class:
                store = store_class.return_value
                store.acquire_lease.return_value = False
                with self.assertRaises(HTTPException) as caught:
                    arena_run(x_arena_cron_secret="test-secret")
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.headers["Retry-After"], "30")
        self.assertEqual(caught.exception.detail["reason"], "arena_cycle_lease_already_held")
        self.assertEqual(store.acquire_lease.call_args.kwargs["lease_seconds"], 1800)

    def test_model_health_includes_last_successful_execution(self):
        store = AIREStore.__new__(AIREStore)
        store._request = Mock(return_value=[
            {"model_id": "MSM", "cycle_id": "cycle-2", "status": "failed",
             "completed_at": "2026-12-13T12:00:00+00:00", "error_message": "fit_timeout"},
            {"model_id": "MSM", "cycle_id": "cycle-1", "status": "succeeded",
             "completed_at": "2026-12-12T12:00:00+00:00", "error_message": None},
        ])
        result = store.model_health()
        msm = next(row for row in result["models"] if row["model_id"] == "MSM")
        self.assertEqual(msm["last_successful_execution"], "2026-12-12T12:00:00+00:00")
        self.assertEqual(msm["latest"]["cycle_id"], "cycle-2")
        self.assertEqual(msm["reason"], "fit_timeout")


if __name__ == "__main__":
    unittest.main()
