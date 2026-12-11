"""Security and integration tests for the scheduled AIRE reflection endpoint."""
import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from v6.aire import api


class AIREReflectionEndpointTests(unittest.TestCase):
    def test_reflection_endpoint_fails_closed_without_server_secret(self):
        with patch.dict(os.environ, {"V6_ARENA_CRON_SECRET": ""}):
            with self.assertRaises(HTTPException) as caught:
                api.trigger_daily_reflection(cron_secret="any-token")

        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.detail, "aire_reflection_secret_not_configured")

    def test_reflection_endpoint_rejects_invalid_token_before_database_access(self):
        with patch.dict(os.environ, {"V6_ARENA_CRON_SECRET": "expected-secret"}):
            with self.assertRaises(HTTPException) as caught:
                api.trigger_daily_reflection(cron_secret="wrong-secret")

        self.assertEqual(caught.exception.status_code, 401)
        self.assertEqual(caught.exception.detail, "invalid_aire_reflection_secret")

    def test_reflection_endpoint_reads_arena_history_and_runs_reflection(self):
        records = [{"id": "forecast-1", "outcome": {"status": "scored"}}]
        with patch.dict(os.environ, {"V6_ARENA_CRON_SECRET": "expected-secret"}):
            with patch("v6.forecast_arena.ArenaStore") as arena_store:
                with patch("v6.aire.service.run_daily_reflection") as reflect:
                    arena_store.return_value.history.return_value = records
                    reflect.return_value = {
                        "status": "recorded",
                        "report": {"report_id": "test-report"},
                    }

                    result = api.trigger_daily_reflection(cron_secret="expected-secret")

        self.assertEqual(result["status"], "recorded")
        self.assertEqual(result["report"]["report_id"], "test-report")
        arena_store.return_value.history.assert_called_once()
        received_records = reflect.call_args.args[0]
        self.assertEqual(received_records, records)
        self.assertIsNotNone(reflect.call_args.kwargs["now"].tzinfo)

    def test_reflection_endpoint_reports_arena_store_failure(self):
        with patch.dict(os.environ, {"V6_ARENA_CRON_SECRET": "expected-secret"}):
            with patch("v6.forecast_arena.ArenaStore") as arena_store:
                arena_store.return_value.history.side_effect = RuntimeError("database unavailable")
                with self.assertRaises(HTTPException) as caught:
                    api.trigger_daily_reflection(cron_secret="expected-secret")

        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(caught.exception.detail, "aire_reflection_failed:RuntimeError")


if __name__ == "__main__":
    unittest.main()
