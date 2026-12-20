"""Focused regressions for V6 workload and market-session handling."""
from datetime import datetime, timezone
import unittest

from v6.runtime_guard import estimate_forecast_path_mb
from v6.job_runner import ResearchJobRegistry
from v6.forecast_api import _aire_fx_open_hours


class V6RuntimeGuardTests(unittest.TestCase):
    def test_memory_estimate_scales_with_simulations_and_horizon(self):
        default = estimate_forecast_path_mb(5000, 72)
        wider = estimate_forecast_path_mb(20000, 72)
        longest = estimate_forecast_path_mb(20000, 240)
        self.assertGreater(default, 50.0)
        self.assertLess(default, 150.0)
        self.assertGreater(wider, default)
        self.assertGreater(longest, 450.0)

    def test_weekend_fx_closure_is_excluded_from_open_hours(self):
        # Friday 16:00 New York to Sunday 18:00 New York spans 50 wall-clock
        # hours, of which the Friday 17:00-Sunday 17:00 market closure is 48.
        start = datetime(2026, 12, 18, 21, 0, tzinfo=timezone.utc)
        end = datetime(2026, 12, 20, 23, 0, tzinfo=timezone.utc)
        self.assertAlmostEqual(_aire_fx_open_hours(start, end), 2.0, places=6)

    def test_weekday_fx_time_is_counted_as_open(self):
        start = datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
        end = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
        self.assertAlmostEqual(_aire_fx_open_hours(start, end), 24.0, places=6)

    def test_failed_background_job_is_reported_before_retry(self):
        registry = ResearchJobRegistry()
        attempts = []

        def producer():
            attempts.append(len(attempts) + 1)
            if len(attempts) == 1:
                raise RuntimeError("transient_failure")
            return {"value": "recovered"}

        key = ("test", "failure-state")
        first = registry.request(key, "test-job", producer, ttl_seconds=60)
        self.assertEqual(first["state"], "computing")
        registry._jobs[key]["future"].result(timeout=5)

        failed = registry.request(key, "test-job", producer, ttl_seconds=60)
        self.assertEqual(failed["state"], "failed")
        self.assertEqual(failed["error"]["message"], "transient_failure")

        retried = registry.request(key, "test-job", producer, ttl_seconds=60)
        self.assertEqual(retried["state"], "computing")
        registry._jobs[key]["future"].result(timeout=5)

        completed = registry.request(key, "test-job", producer, ttl_seconds=60)
        self.assertEqual(completed["state"], "complete")
        self.assertEqual(completed["result"], {"value": "recovered"})
        self.assertEqual(len(attempts), 2)


if __name__ == "__main__":
    unittest.main()
