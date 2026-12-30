import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from v6 import arena_job


class ForecastArenaJobTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        self.lease_store = Mock()
        self.lease_store.acquire_lease.return_value = True

    def test_arena_job_skips_duplicate_cycle_but_still_settles(self):
        latest = (self.now - timedelta(hours=2)).isoformat()
        with (
            patch("v6.arena_job.AIREStore", return_value=self.lease_store),
            patch("v6.arena_job.fetch_timeframe", return_value=([], {"source": "test"})) as fetch,
            patch("v6.arena_job.settle_matured", return_value={"settled": 2}) as settle,
            patch("v6.arena_job.arena_history", return_value={"records": [{"issued_at": latest}]}),
            patch("v6.arena_job.ArenaStore") as arena_store,
            patch("v6.arena_job.run_forecast_cycle") as run_cycle,
        ):
            arena_store.return_value.storage_mode = "supabase"
            result = arena_job.run_once(self.now)

        self.assertEqual(result["job_status"], "settled_only_no_new_cycle_due")
        self.assertEqual(result["settlement"], {"settled": 2})
        fetch.assert_called_once_with("H1", minimum_candles=400)
        settle.assert_called_once_with([])
        run_cycle.assert_not_called()
        self.lease_store.release_lease.assert_called_once_with(
            arena_job.ARENA_JOB_LEASE_KEY,
            self.lease_store.release_lease.call_args.args[1],
        )

    def test_arena_job_records_new_cycle_and_arima_status(self):
        latest = (self.now - timedelta(hours=8)).isoformat()
        forecast = {
            "cycle_id": "cycle-new",
            "standalone_models": {
                "ARIMA": {
                    "status": "available",
                    "reason": None,
                    "diagnostics": {"order": [1, 1, 0]},
                }
            },
        }
        with (
            patch("v6.arena_job.AIREStore", return_value=self.lease_store),
            patch("v6.arena_job.fetch_timeframe", return_value=([1, 2, 3], {"source": "test"})),
            patch("v6.arena_job.settle_matured", return_value={"settled": 1}),
            patch("v6.arena_job.arena_history", return_value={"records": [{"issued_at": latest}]}),
            patch("v6.arena_job.run_forecast_cycle", return_value={"forecast": forecast, "storage_mode": "supabase"}) as run_cycle,
        ):
            result = arena_job.run_once(self.now)

        self.assertEqual(result["job_status"], "issued")
        self.assertEqual(result["cycle_id"], "cycle-new")
        self.assertEqual(result["arima_status"], "available")
        self.assertEqual(result["arima_diagnostics"], {"order": [1, 1, 0]})
        run_cycle.assert_called_once()
        self.lease_store.release_lease.assert_called_once()

    def test_arena_job_does_not_fetch_when_database_lease_is_held(self):
        self.lease_store.acquire_lease.return_value = False
        with (
            patch("v6.arena_job.AIREStore", return_value=self.lease_store),
            patch("v6.arena_job.fetch_timeframe") as fetch,
        ):
            result = arena_job.run_once(self.now)

        self.assertEqual(result["job_status"], "skipped_existing_lease")
        fetch.assert_not_called()
        self.lease_store.release_lease.assert_not_called()


if __name__ == "__main__":
    unittest.main()
