import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import v6_app


class ProviderPersistenceDeadlineTests(unittest.TestCase):
    def test_slow_snapshot_write_is_marked_pending_without_blocking_request(self):
        finished = threading.Event()
        snapshot = SimpleNamespace(snapshot_id="snapshot-test-1")

        def slow_save(_payload):
            time.sleep(0.15)
            finished.set()
            return True

        result = {
            "symbol": "EUR/USD",
            "timeframe": "H1",
            "configured_providers": ["Twelve Data"],
            "providers": {},
            "_source_snapshots": {"Twelve Data": [{"close": 1.1}]},
        }

        with (
            patch(
                "v6.intelligence.data_fabric.build_provider_data_snapshots",
                return_value={"Twelve Data": snapshot},
            ),
            patch(
                "v6.intelligence.data_fabric.snapshot_payload",
                return_value={"snapshot_id": snapshot.snapshot_id},
            ),
            patch("v6.intelligence.store.IntelligenceStore") as store_class,
            patch.object(v6_app, "PROVIDER_PERSISTENCE_TIMEOUT_SECONDS", 0.02),
        ):
            store_class.return_value.save_snapshot.side_effect = slow_save
            started = time.perf_counter()
            elapsed_ms = v6_app._persist_provider_evidence(result)
            elapsed_seconds = time.perf_counter() - started

        self.assertLess(elapsed_seconds, 0.25)
        self.assertGreaterEqual(elapsed_ms, 0)
        self.assertEqual(result["intelligence_memory_status"], "partial")
        self.assertEqual(
            result["intelligence_memory_detail"]["providers"]["Twelve Data"]["status"],
            "pending",
        )
        self.assertEqual(
            result["intelligence_memory_detail"]["pending_provider_count"], 1
        )
        # The write is allowed to finish after the bounded API wait. This keeps
        # the snapshot durable without making the client wait for slow storage.
        self.assertTrue(finished.wait(1.0))

    def test_snapshot_build_time_is_inside_total_persistence_deadline(self):
        finished = threading.Event()
        snapshot = SimpleNamespace(snapshot_id="snapshot-deadline-test")

        def slow_build(_result):
            time.sleep(0.08)
            return {"Twelve Data": snapshot}

        def slow_save(_payload):
            time.sleep(0.25)
            finished.set()
            return True

        result = {
            "symbol": "EUR/USD",
            "timeframe": "H1",
            "configured_providers": ["Twelve Data"],
            "providers": {},
            "_source_snapshots": {"Twelve Data": [{"close": 1.1}]},
        }

        with (
            patch(
                "v6.intelligence.data_fabric.build_provider_data_snapshots",
                side_effect=slow_build,
            ),
            patch(
                "v6.intelligence.data_fabric.snapshot_payload",
                return_value={"snapshot_id": snapshot.snapshot_id},
            ),
            patch("v6.intelligence.store.IntelligenceStore") as store_class,
            patch.object(v6_app, "PROVIDER_PERSISTENCE_TIMEOUT_SECONDS", 0.10),
        ):
            store_class.return_value.save_snapshot.side_effect = slow_save
            started = time.perf_counter()
            v6_app._persist_provider_evidence(result)
            elapsed_seconds = time.perf_counter() - started

        # The build consumed 80ms of the 100ms total cap; only the remaining
        # 20ms is available for snapshot writes. A fresh 100ms wait after build
        # would take ~180ms and fail this assertion.
        self.assertLess(elapsed_seconds, 0.16)
        self.assertGreaterEqual(
            result["intelligence_memory_detail"]["snapshot_build_ms"], 70.0
        )
        self.assertEqual(
            result["intelligence_memory_detail"]["pending_provider_count"], 1
        )
        self.assertTrue(finished.wait(1.0))

    def test_snapshot_store_uses_measured_request_timeout_and_budget(self):
        snapshot = SimpleNamespace(snapshot_id="snapshot-read-timeout-test")
        result = {
            "symbol": "EUR/USD",
            "timeframe": "H1",
            "configured_providers": ["Twelve Data"],
            "providers": {},
            "_source_snapshots": {"Twelve Data": [{"close": 1.1}]},
        }
        with (
            patch(
                "v6.intelligence.data_fabric.build_provider_data_snapshots",
                return_value={"Twelve Data": snapshot},
            ),
            patch(
                "v6.intelligence.data_fabric.snapshot_payload",
                return_value={"snapshot_id": snapshot.snapshot_id},
            ),
            patch("v6.intelligence.store.IntelligenceStore") as store_class,
        ):
            store_class.return_value.save_snapshot.return_value = True
            v6_app._persist_provider_evidence(result)

        store_class.assert_called_once_with(request_timeout=1.5)
        self.assertEqual(v6_app.PROVIDER_PERSISTENCE_REQUEST_TIMEOUT_SECONDS, 1.5)
        self.assertEqual(v6_app.PROVIDER_PERSISTENCE_TIMEOUT_SECONDS, 7.5)
        self.assertEqual(result["intelligence_memory_status"], "persisted")

    def test_large_snapshot_write_can_finish_above_old_one_second_cap(self):
        finished = threading.Event()
        snapshot = SimpleNamespace(snapshot_id="snapshot-380kb-test")

        def simulated_large_write(_payload):
            # Supabase's successful historical 380 KB chunk POST was measured
            # at about 960ms at the gateway, before the additional client
            # network round trip. The old 1.0s timeout was too marginal.
            time.sleep(1.15)
            finished.set()
            return True

        result = {
            "symbol": "EUR/USD",
            "timeframe": "H1",
            "configured_providers": ["Twelve Data"],
            "providers": {},
            "_source_snapshots": {"Twelve Data": [{"close": 1.1}]},
        }
        with (
            patch(
                "v6.intelligence.data_fabric.build_provider_data_snapshots",
                return_value={"Twelve Data": snapshot},
            ),
            patch(
                "v6.intelligence.data_fabric.snapshot_payload",
                return_value={"snapshot_id": snapshot.snapshot_id},
            ),
            patch("v6.intelligence.store.IntelligenceStore") as store_class,
        ):
            store_class.return_value.save_snapshot.side_effect = simulated_large_write
            v6_app._persist_provider_evidence(result)

        store_class.assert_called_once_with(request_timeout=1.5)
        self.assertEqual(result["intelligence_memory_status"], "persisted")
        self.assertTrue(finished.is_set())


if __name__ == "__main__":
    unittest.main()
