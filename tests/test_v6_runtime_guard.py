"""Focused regressions for V6 workload and market-session handling."""
from datetime import datetime, timezone
import unittest

from v6.runtime_guard import estimate_forecast_path_mb
from v6.job_runner import ResearchJobRegistry
from v6.forecast_api import _aire_fx_open_hours


class V6RuntimeGuardTests(unittest.TestCase):
    def test_release_process_memory_collects_and_trims_native_heap(self):
        from unittest.mock import Mock, patch
        from v6.runtime_guard import release_process_memory

        libc = Mock()
        libc.malloc_trim.return_value = 1
        with (
            patch("v6.runtime_guard.gc.collect", return_value=5) as collect,
            patch("v6.runtime_guard.ctypes.CDLL", return_value=libc),
            patch("v6.runtime_guard.rss_mb", return_value=182.5),
        ):
            result = release_process_memory()

        collect.assert_called_once_with()
        libc.malloc_trim.assert_called_once_with(0)
        self.assertEqual(result["gc_collected"], 5)
        self.assertTrue(result["malloc_trimmed"])
        self.assertEqual(result["rss_mb_after"], 182.5)

    def test_memory_estimate_scales_with_simulations_and_horizon(self):
        default = estimate_forecast_path_mb(5000, 72)
        wider = estimate_forecast_path_mb(20000, 72)
        longest = estimate_forecast_path_mb(20000, 240)
        self.assertGreater(default, 40.0)
        self.assertLess(default, 42.0)
        self.assertGreater(wider, default)
        self.assertGreater(longest, 420.0)
        self.assertLess(longest, 430.0)

    def test_heavy_admission_respects_memory_headroom_and_half_limit_cap(self):
        from unittest.mock import patch
        from v6.runtime_guard import (
            DEFAULT_CURRENCY_REFRESH_MEMORY_ESTIMATE_MB,
            HeavyGateRejected, HeavyWorkGate,
        )

        self.assertEqual(DEFAULT_CURRENCY_REFRESH_MEMORY_ESTIMATE_MB, 200.0)
        self.assertGreaterEqual(DEFAULT_CURRENCY_REFRESH_MEMORY_ESTIMATE_MB, 163.3)
        self.assertLess(DEFAULT_CURRENCY_REFRESH_MEMORY_ESTIMATE_MB, 256.0)
        gate = HeavyWorkGate()
        with patch("v6.runtime_guard.rss_mb", return_value=300.0), patch(
            "v6.runtime_guard.memory_limit", return_value=(512.0, "test")
        ):
            with self.assertRaises(HeavyGateRejected) as caught:
                with gate.reserve("insufficient-headroom", 149.0):
                    pass
        self.assertIn("available_budget=148.0MB", str(caught.exception))
        self.assertEqual(gate.snapshot()["status"], "idle")

        with patch("v6.runtime_guard.rss_mb", return_value=100.0), patch(
            "v6.runtime_guard.memory_limit", return_value=(512.0, "test")
        ):
            with self.assertRaises(HeavyGateRejected) as capped:
                with gate.reserve("half-limit-cap", 257.0):
                    pass
        self.assertIn("available_budget=256.0MB", str(capped.exception))

        with patch("v6.runtime_guard.rss_mb", return_value=100.0), patch(
            "v6.runtime_guard.memory_limit", return_value=(512.0, "test")
        ):
            with gate.reserve("within-budget", 200.0):
                self.assertEqual(gate.snapshot()["name"], "within-budget")
        self.assertEqual(gate.snapshot()["status"], "idle")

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
        from contextlib import contextmanager

        class PassGate:
            @contextmanager
            def reserve(self, name, estimate):
                yield

        # This test verifies job state transitions, not host-specific RSS limits.
        registry = ResearchJobRegistry(gate=PassGate())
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

    def test_heavy_middleware_calls_wrapped_app_once(self):
        import asyncio
        from contextlib import contextmanager
        from unittest.mock import patch
        from v6.runtime_guard import HeavyRouteGateMiddleware

        class PassGate:
            @contextmanager
            def reserve(self, name, estimate):
                yield

        class App:
            def __init__(self):
                self.calls = 0

            async def __call__(self, scope, receive, send):
                self.calls += 1
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"{}"})

        app = App()
        messages = []
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            messages.append(message)

        scope = {
            "type": "http", "method": "GET",
            "path": "/v6/walk-forward-model-validation",
            "query_string": b"",
        }
        with patch("v6.runtime_guard.HEAVY", PassGate()):
            asyncio.run(HeavyRouteGateMiddleware(app)(scope, receive, send))
        self.assertEqual(app.calls, 1)
        self.assertEqual(messages[0]["status"], 200)

    def test_heavy_middleware_returns_retryable_503_when_busy(self):
        import asyncio
        import json
        from contextlib import contextmanager
        from unittest.mock import patch
        from v6.runtime_guard import HeavyGateRejected, HeavyRouteGateMiddleware

        class BusyGate:
            @contextmanager
            def reserve(self, name, estimate):
                raise HeavyGateRejected("heavy_slot_occupied:test")
                yield

        class App:
            def __init__(self):
                self.calls = 0

            async def __call__(self, scope, receive, send):
                self.calls += 1

        app = App()
        messages = []
        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}
        async def send(message):
            messages.append(message)

        scope = {
            "type": "http", "method": "GET",
            "path": "/v6/adaptive-accuracy",
            "query_string": b"",
        }
        with patch("v6.runtime_guard.HEAVY", BusyGate()):
            asyncio.run(HeavyRouteGateMiddleware(app)(scope, receive, send))
        self.assertEqual(app.calls, 0)
        self.assertEqual(messages[0]["status"], 503)
        body = json.loads(messages[1]["body"].decode("utf-8"))
        self.assertEqual(body["detail"]["status"], "busy")
        self.assertIn((b"retry-after", b"30"), messages[0]["headers"])


    def test_heavy_gate_records_completed_run_resource_telemetry(self):
        from unittest.mock import patch
        from v6.runtime_guard import HeavyWorkGate

        gate = HeavyWorkGate()
        readings = iter([100.0, 104.0, 107.0])
        with patch("v6.runtime_guard.rss_mb", side_effect=lambda: next(readings, 107.0)), \
             patch("v6.runtime_guard.memory_limit", return_value=(512.0, "test")):
            with gate.reserve("telemetry-test", 25.0):
                active = gate.snapshot()
                self.assertEqual(active["name"], "telemetry-test")
                self.assertEqual(active["estimated_memory_mb"], 25.0)

        snapshot = gate.snapshot()
        self.assertEqual(snapshot["status"], "idle")
        self.assertEqual(len(snapshot["recent_runs"]), 1)
        run = snapshot["recent_runs"][0]
        self.assertEqual(run["name"], "telemetry-test")
        self.assertEqual(run["rss_start_mb"], 104.0)
        self.assertEqual(run["rss_end_mb"], 107.0)
        self.assertEqual(run["rss_delta_mb"], 3.0)
        self.assertEqual(run["peak_rss_mb"], 107.0)
        self.assertEqual(run["estimated_memory_mb"], 25.0)
        self.assertGreaterEqual(run["duration_seconds"], 0.0)
        self.assertEqual(run["error_type"], None)

    def test_heavy_gate_records_failed_run_without_leaking_slot(self):
        from v6.runtime_guard import HeavyWorkGate

        gate = HeavyWorkGate()
        with self.assertRaisesRegex(RuntimeError, "expected"):
            with gate.slot("failed-test"):
                raise RuntimeError("expected")
        self.assertEqual(gate.snapshot()["status"], "idle")
        self.assertEqual(gate.snapshot()["recent_runs"][-1]["error_type"], "RuntimeError")
        with gate.slot("slot-released"):
            self.assertEqual(gate.snapshot()["name"], "slot-released")


if __name__ == "__main__":
    unittest.main()
