import unittest
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from v6 import arena_job


class ForecastArenaJobTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
        self.lease_store = Mock()
        self.lease_store.acquire_lease.return_value = True
        self.lease_store.record_model_runs.return_value = 7
        self.attempt_store_patcher = patch("v6.arena_attempts.ArenaAttemptStore")
        self.attempt_store_class = self.attempt_store_patcher.start()
        self.addCleanup(self.attempt_store_patcher.stop)
        self.attempt_store_class.request_id.return_value = "test-arena-attempt-h72"
        self.attempt_store = self.attempt_store_class.return_value
        self.attempt_store.start.return_value = ({"id": "attempt-test"}, True)
        self.attempt_store.finish.return_value = {"id": "attempt-test", "status": "succeeded"}

    def test_arena_job_skips_duplicate_cycle_but_still_settles(self):
        latest = (self.now - timedelta(hours=2)).isoformat()
        self.lease_store.model_health.return_value = {
            "models": [{
                "model_id": "ARIMA",
                "health": "healthy",
                "latest": {"cycle_id": "cycle-existing"},
            }]
        }
        with (
            patch("v6.arena_job.AIREStore", return_value=self.lease_store),
            patch("v6.arena_job.fetch_timeframe", return_value=([], {"source": "test"})) as fetch,
            patch("v6.arena_job.settle_matured", return_value={"settled": 2}) as settle,
            patch("v6.arena_job.arena_history", return_value={"records": [{"id": "cycle-existing", "issued_at": latest}]}),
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
            patch("v6.forecast_api._build_aire_model_run_rows", return_value=[{"model_id": str(i)} for i in range(7)]),
        ):
            result = arena_job.run_once(self.now)

        self.assertEqual(result["job_status"], "issued")
        self.assertEqual(result["cycle_id"], "cycle-new")
        self.assertEqual(result["arima_status"], "available")
        self.assertEqual(result["arima_diagnostics"], {"order": [1, 1, 0]})
        self.assertEqual(result["aire_telemetry_status"], "recorded")
        self.assertEqual(result["aire_telemetry_recorded_count"], 7)
        self.assertEqual(result["aire_telemetry_expected_count"], 7)
        run_cycle.assert_called_once()
        self.lease_store.record_model_runs.assert_called_once_with("cycle-new", [{"model_id": str(i)} for i in range(7)])
        self.lease_store.release_lease.assert_called_once()

    def test_arena_scheduler_uses_next_six_hour_utc_boundary(self):
        from v6_app import _next_forecast_arena_run

        self.assertEqual(
            _next_forecast_arena_run(datetime(2026, 12, 30, 17, 35, tzinfo=timezone.utc)),
            datetime(2026, 12, 30, 18, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            _next_forecast_arena_run(datetime(2026, 12, 30, 23, 10, tzinfo=timezone.utc)),
            datetime(2026, 12, 31, 0, 0, tzinfo=timezone.utc),
        )

    def test_arena_scheduler_retries_quickly_when_heavy_slot_is_busy(self):
        from v6.runtime_guard import HeavyGateRejected
        from v6_app import _run_due_forecast_arena_cycle

        with patch("v6_app.HEAVY.reserve", side_effect=HeavyGateRejected("heavy_slot_occupied")):
            retry = _run_due_forecast_arena_cycle()

        self.assertEqual(retry, 300.0)

    def test_arena_scheduler_waits_longer_for_memory_pressure(self):
        from v6.runtime_guard import HeavyGateRejected
        from v6_app import _run_due_forecast_arena_cycle

        with patch("v6_app.HEAVY.reserve", side_effect=HeavyGateRejected(
            "memory_reservation_exceeds_available_budget", status="memory_pressure"
        )):
            retry = _run_due_forecast_arena_cycle()

        self.assertEqual(retry, 300.0)

    def test_arena_scheduler_reports_arima_operational_only_after_available_fit(self):
        from v6_app import _run_due_forecast_arena_cycle, _forecast_arena_scheduler_snapshot

        with (
            patch("v6_app.HEAVY.reserve", return_value=nullcontext()),
            patch("v6.arena_job.run_once", return_value={
                "job_status": "issued",
                "cycle_id": "cycle-arima-healthy",
                "arima_status": "available",
                "arima_reason": None,
                "aire_telemetry_status": "recorded",
            }),
        ):
            retry = _run_due_forecast_arena_cycle()

        state = _forecast_arena_scheduler_snapshot()
        self.assertIsNone(retry)
        self.assertEqual(state["status"], "operational")
        self.assertEqual(state["last_cycle_id"], "cycle-arima-healthy")
        self.assertEqual(state["last_arima_status"], "available")

    def test_arena_scheduler_keeps_degraded_status_when_arima_fit_fails(self):
        from v6_app import _run_due_forecast_arena_cycle, _forecast_arena_scheduler_snapshot

        with (
            patch("v6_app.HEAVY.reserve", return_value=nullcontext()),
            patch("v6.arena_job.run_once", return_value={
                "job_status": "issued",
                "cycle_id": "cycle-arima-failed",
                "arima_status": "unavailable",
                "arima_reason": "arima_no_converged_candidate",
            }),
        ):
            retry = _run_due_forecast_arena_cycle()

        state = _forecast_arena_scheduler_snapshot()
        self.assertIsNone(retry)
        self.assertEqual(state["status"], "degraded")
        self.assertIn("arima_no_converged_candidate", state["reason"])

    def test_arena_job_retries_recent_cycle_when_arima_telemetry_is_degraded(self):
        latest = (self.now - timedelta(hours=1)).isoformat()
        self.lease_store.model_health.return_value = {
            "models": [{
                "model_id": "ARIMA",
                "health": "degraded",
                "latest": {"cycle_id": "cycle-recent"},
            }]
        }
        forecast = {
            "cycle_id": "cycle-retry",
            "standalone_models": {"ARIMA": {"status": "available"}},
        }
        with (
            patch("v6.arena_job.AIREStore", return_value=self.lease_store),
            patch("v6.arena_job.fetch_timeframe", return_value=([1, 2, 3], {"source": "test"})),
            patch("v6.arena_job.settle_matured", return_value={"settled": 0}),
            patch("v6.arena_job.arena_history", return_value={"records": [{"id": "cycle-recent", "issued_at": latest}]}),
            patch("v6.arena_job.run_forecast_cycle", return_value={"forecast": forecast, "storage_mode": "supabase"}),
            patch("v6.forecast_api._build_aire_model_run_rows", return_value=[{"model_id": "ARIMA"}]),
        ):
            self.lease_store.record_model_runs.return_value = 1
            result = arena_job.run_once(self.now)

        self.assertEqual(result["job_status"], "issued")
        self.assertEqual(result["cycle_id"], "cycle-retry")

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


    def test_run_once_records_the_requested_external_runner_identity(self):
        self.lease_store.acquire_lease.return_value = False
        self.attempt_store_class.request_id.return_value = "gha-run-1-h24"
        with patch("v6.arena_job.AIREStore", return_value=self.lease_store):
            result = arena_job.run_once(
                self.now,
                horizon_bars=24,
                runner="github_actions",
                request_id="gha-run-1-attempt-1-h24",
            )

        self.assertEqual(result["job_status"], "skipped_existing_lease")
        self.attempt_store_class.request_id.assert_called_once_with(
            "gha-run-1-attempt-1-h24", "github_actions", 24
        )
        self.attempt_store.start.assert_called_once_with(
            request_id="gha-run-1-h24",
            runner="github_actions",
            horizon_bars=24,
            timeframe="H1",
            lease_key=arena_job.ARENA_JOB_LEASE_KEY,
        )

    def test_render_arena_scheduler_is_disabled_by_default_flag(self):
        import v6_app

        with (
            patch.dict("os.environ", {"V6_ARENA_RENDER_SCHEDULER_ENABLED": "false"}),
            patch("v6_app.threading.Thread") as thread,
        ):
            v6_app._start_forecast_arena_scheduler()

        thread.assert_not_called()
        state = v6_app._forecast_arena_scheduler_snapshot()
        self.assertEqual(state["status"], "disabled")
        self.assertEqual(state["control_plane"], "GitHub Actions")


if __name__ == "__main__":
    unittest.main()
