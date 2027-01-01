"""The Actions runner must prepare forecasts like the API and use only Twelve Data."""
import unittest
from unittest.mock import Mock, patch

from v6 import arena_job


class ArenaRunnerParityTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("v6.arena_attempts.ArenaAttemptStore")
        store_class = patcher.start()
        self.addCleanup(patcher.stop)
        self.attempts = store_class.return_value
        self.attempts.start.return_value = ({"id": "attempt"}, True)
        self.attempts.finish.return_value = {"id": "attempt"}
        self.lease = Mock()
        self.lease.acquire_lease.return_value = True
        self.lease.record_model_runs.return_value = 0

    def _run(self, metadata, key="test-key"):
        def attach(candles, meta):
            meta["intelligence"] = {"focus_profile": "deep"}
            return {"snapshot": "persisted", "focus": "persisted"}

        with (
            patch.dict("os.environ", {"TWELVE_DATA_KEY": key}),
            patch("v6.arena_job.AIREStore", return_value=self.lease),
            patch("v6.arena_job.fetch_timeframe", return_value=([], metadata)) as fetch,
            patch("v6.arena_job.settle_matured", return_value={}) as settle,
            patch("v6.arena_job.arena_history", return_value={"records": []}),
            patch("v6.arena_job.attach_intelligence", side_effect=attach),
            patch("v6.arena_job.run_forecast_cycle",
                  return_value={"forecast": {"cycle_id": "c1"}}) as cycle,
            patch("v6.forecast_api._build_aire_model_run_rows", return_value=[]),
        ):
            try:
                return arena_job.run_once(required_source="Twelve Data"), fetch, settle, cycle
            except RuntimeError as exc:
                return str(exc), fetch, settle, cycle

    def test_intelligence_is_attached_before_the_forecast(self):
        result, _, _, cycle = self._run({"source": "Twelve Data"})
        self.assertEqual(result["job_status"], "issued")
        self.assertEqual(cycle.call_args.args[1]["intelligence"], {"focus_profile": "deep"})

    def test_missing_key_records_no_forecast(self):
        result, fetch, settle, cycle = self._run({"source": "Twelve Data"}, key="")
        self.assertEqual(result, "twelve_data_key_not_configured")
        fetch.assert_not_called()
        settle.assert_not_called()
        cycle.assert_not_called()

    def test_other_or_stale_source_is_neither_scored_nor_forecast(self):
        for metadata in ({"source": "Dukascopy"},
                         {"source": "Twelve Data", "stale_cache_fallback": True}):
            result, _, settle, cycle = self._run(metadata)
            self.assertEqual(result, "arena_required_candle_source_unavailable")
            settle.assert_not_called()
            cycle.assert_not_called()


if __name__ == "__main__":
    unittest.main()
