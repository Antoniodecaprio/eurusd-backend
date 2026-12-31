import json
import os
import unittest
from unittest.mock import patch

from v6.arena_attempts import ArenaAttemptStore


class FakeResponse:
    def __init__(self, rows=None):
        self.rows = [] if rows is None else rows
        self.content = json.dumps(self.rows).encode("utf-8")

    def raise_for_status(self):
        return None

    def json(self):
        return self.rows


class ArenaAttemptStoreTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "SUPABASE_URL": "https://supabase.invalid",
            "SUPABASE_SERVICE_ROLE_KEY": "unit-test-placeholder",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.store = ArenaAttemptStore()

    def test_request_id_keeps_horizons_separate_and_bounds_length(self):
        self.assertEqual(
            ArenaAttemptStore.request_id("gha-run-12", "github_actions", 24),
            "gha-run-12:h24",
        )
        self.assertEqual(
            ArenaAttemptStore.request_id("gha-run-12", "github_actions", 72),
            "gha-run-12:h72",
        )
        long_value = "x" * 400
        bounded = ArenaAttemptStore.request_id(long_value, "github_actions", 72)
        self.assertLess(len(bounded), 100)
        self.assertTrue(bounded.endswith(":h72"))

    def test_start_persists_attempt_before_any_lease_work_and_is_idempotent(self):
        row = {
            "id": "attempt-1",
            "request_id": "gha-run:h24",
            "runner": "github_actions",
            "status": "running",
            "horizon_bars": 24,
        }
        with patch("requests.request", side_effect=[
            FakeResponse([]),  # stale running attempts
            FakeResponse([]),  # no existing request id
            FakeResponse([row]),  # immutable insert
        ]) as request:
            inserted, created = self.store.start(
                request_id="gha-run:h24",
                runner="github_actions",
                horizon_bars=24,
                lease_key="arena-forecast-cycle",
            )

        self.assertTrue(created)
        self.assertEqual(inserted["id"], "attempt-1")
        post_call = request.call_args_list[-1]
        self.assertEqual(post_call.args[0], "POST")
        self.assertEqual(post_call.kwargs["json"]["status"], "running")
        self.assertEqual(post_call.kwargs["json"]["horizon_bars"], 24)

    def test_duplicate_request_returns_existing_attempt_without_insert(self):
        row = {"id": "attempt-existing", "request_id": "gha-run:h72", "status": "succeeded"}
        with patch("requests.request", side_effect=[
            FakeResponse([]),  # stale running attempts
            FakeResponse([row]),  # existing id
        ]) as request:
            existing, created = self.store.start(
                request_id="gha-run:h72",
                runner="github_actions",
                horizon_bars=72,
                lease_key="arena-forecast-cycle",
            )

        self.assertFalse(created)
        self.assertEqual(existing["id"], "attempt-existing")
        self.assertEqual(request.call_count, 2)
        self.assertTrue(all(call.args[0] == "GET" for call in request.call_args_list))

    def test_stale_running_attempt_is_recorded_as_interrupted_failure(self):
        stale = {"id": "attempt-old", "request_id": "old-run:h72", "started_at": "2026-12-30T00:00:00Z"}
        updated = {"id": "attempt-old", "status": "failed", "failure_reason": "stale_running_attempt_recovered"}
        with patch("requests.request", side_effect=[FakeResponse([stale]), FakeResponse([updated])]) as request:
            changed = self.store.mark_stale(stale_after_minutes=30)

        self.assertEqual(changed, 1)
        patch_call = request.call_args_list[-1]
        self.assertEqual(patch_call.args[0], "PATCH")
        self.assertEqual(patch_call.kwargs["json"]["error_type"], "InterruptedAttempt")
        self.assertEqual(patch_call.kwargs["json"]["failure_reason"], "stale_running_attempt_recovered")

    def test_terminal_update_is_conditional_on_still_running(self):
        with patch("requests.request", return_value=FakeResponse([{"id": "attempt-1", "status": "failed"}])) as request:
            updated = self.store.finish(
                "attempt-1",
                "failed",
                error_type="FitError",
                error_message="fit failed",
                failure_reason="model_fit_failed",
            )
        self.assertEqual(updated["status"], "failed")
        self.assertEqual(request.call_args.kwargs["params"]["status"], "eq.running")

    def test_missing_attempt_table_falls_back_without_blocking_arena(self):
        from requests import HTTPError
        response = type("MissingTableResponse", (), {
            "status_code": 404,
            "text": "Could not find the arena_cycle_attempts table in the schema cache",
        })()
        error = HTTPError(response=response)
        with patch("requests.request", side_effect=error):
            attempt, created = self.store.start(
                request_id="pre-migration-table:h72",
                runner="github_actions",
                horizon_bars=72,
                lease_key="arena-forecast-cycle",
            )
        self.assertTrue(created)
        self.assertFalse(attempt["durable"])
        terminal = self.store.finish(attempt["id"], "failed", failure_reason="model_failed")
        self.assertEqual(terminal["failure_reason"], "model_failed")

    def test_missing_attempt_migration_keeps_existing_arena_path_available(self):
        with patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": ""}):
            store = ArenaAttemptStore()
        attempt, created = store.start(
            request_id="pre-migration-run:h24",
            runner="github_actions",
            horizon_bars=24,
            lease_key="arena-forecast-cycle",
        )
        self.assertTrue(created)
        self.assertFalse(attempt["durable"])
        terminal = store.finish(attempt["id"], "succeeded")
        self.assertEqual(terminal["status"], "succeeded")
        self.assertFalse(terminal["durable"])

    def test_finish_rejects_unknown_terminal_status(self):
        with self.assertRaises(ValueError):
            self.store.finish("attempt-1", "unknown")


if __name__ == "__main__":
    unittest.main()
