import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi import HTTPException

import v6.arima_jobs as jobs


class _DeferredExecutor:
    def __init__(self):
        self.task = None

    def submit(self, function, *args):
        self.task = (function, args)
        return None


class ArimaResearchJobTests(unittest.TestCase):
    def setUp(self):
        with jobs._LOCK:
            jobs._JOBS.clear()
            jobs._INFLIGHT.clear()
        self.executor = _DeferredExecutor()
        self.executor_patch = patch.object(jobs, "_EXECUTOR", self.executor)
        self.executor_patch.start()

    def tearDown(self):
        self.executor_patch.stop()
        with jobs._LOCK:
            jobs._JOBS.clear()
            jobs._INFLIGHT.clear()

    def test_start_deduplicates_inflight_work_and_completed_job_preserves_result(self):
        started = jobs.start_arima_backtest_job(horizons="24,72", max_origins=3)
        repeated = jobs.start_arima_backtest_job(horizons="24,72", max_origins=3)

        self.assertEqual(started["status"], "queued")
        self.assertEqual(repeated["job_id"], started["job_id"])
        self.assertTrue(repeated["deduplicated"])
        self.assertEqual(started["storage_scope"], "current_render_process")
        queued = jobs.get_arima_backtest_job(started["job_id"])
        self.assertIn("elapsed_ms", queued)
        self.assertGreaterEqual(queued["elapsed_ms"], 0)

        candles = pd.DataFrame({
            "close": np.linspace(1.07, 1.09, 650),
        })
        metadata = {
            "source": "test-research-feed",
            "retrieved_at_utc": "2026-12-20T12:00:00+00:00",
            "quality": {"ready": True},
        }
        expected = {
            "status": "available",
            "results_by_horizon": {
                "24": {"status": "available"},
                "72": {"status": "available"},
            },
        }
        function, args = self.executor.task
        with patch.object(jobs, "fetch_timeframe", return_value=(candles, metadata)), \
             patch.object(jobs, "backtest_arima_multiple_horizons", return_value=expected):
            function(*args)

        completed = jobs.get_arima_backtest_job(started["job_id"])
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["stage"], "completed")
        self.assertEqual(completed["result"]["result"], expected)
        self.assertEqual(completed["result"]["available_candles"], 650)
        self.assertFalse(completed["result"]["trading_enabled"])
        self.assertGreaterEqual(completed["runtime_ms"], 0)

    def test_invalid_horizons_are_rejected_before_queuing(self):
        with self.assertRaises(HTTPException) as error:
            jobs.start_arima_backtest_job(horizons="0,72", max_origins=3)
        self.assertEqual(error.exception.status_code, 400)
        self.assertIsNone(self.executor.task)

    def test_unknown_or_expired_job_returns_not_found(self):
        with self.assertRaises(HTTPException) as error:
            jobs.get_arima_backtest_job("missing-job")
        self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
