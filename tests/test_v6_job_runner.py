import unittest
from contextlib import contextmanager


class DeferredExecutor:
    def __init__(self):
        self.tasks = []

    def submit(self, fn, *args):
        self.tasks.append((fn, args))
        return None

    def run_next(self):
        fn, args = self.tasks.pop(0)
        fn(*args)


class RecordingGate:
    def __init__(self):
        self.reservations = []

    @contextmanager
    def reserve(self, name, estimate):
        self.reservations.append((name, estimate))
        yield


class ResearchJobQueueTests(unittest.TestCase):
    def test_queue_is_bounded_deduplicated_and_priority_ordered(self):
        from v6.job_runner import ResearchJobRegistry

        executor = DeferredExecutor()
        gate = RecordingGate()
        registry = ResearchJobRegistry(
            max_queued=2, executor=executor, gate=gate
        )

        first = registry.request(
            ("first",), "first", lambda: {"job": "first"}, ttl_seconds=60
        )
        self.assertEqual(first["state"], "computing")

        queued_low = registry.request(
            ("low",), "low", lambda: {"job": "low"},
            ttl_seconds=60, priority=20,
        )
        queued_high = registry.request(
            ("high",), "high", lambda: {"job": "high"},
            ttl_seconds=60, priority=5,
        )
        duplicate = registry.request(
            ("high",), "high", lambda: {"job": "duplicate"},
            ttl_seconds=60, priority=5,
        )
        rejected = registry.request(
            ("overflow",), "overflow", lambda: {"job": "overflow"},
            ttl_seconds=60,
        )

        self.assertEqual(queued_low["state"], "queued")
        self.assertEqual(queued_high["state"], "queued")
        self.assertEqual(duplicate["queued_jobs"], 2)
        self.assertEqual(rejected["state"], "queue_full")
        self.assertEqual(rejected["queued_jobs"], 2)

        executor.run_next()
        self.assertEqual(gate.reservations[-1][0], "research:first")
        self.assertEqual(executor.tasks[0][1][1]["name"], "high")

        executor.run_next()
        self.assertEqual(gate.reservations[-1][0], "research:high")
        self.assertEqual(executor.tasks[0][1][1]["name"], "low")

        executor.run_next()
        self.assertEqual(gate.reservations[-1][0], "research:low")

    def test_queued_job_expires_instead_of_waiting_indefinitely(self):
        from v6.job_runner import ResearchJobRegistry

        executor = DeferredExecutor()
        gate = RecordingGate()
        registry = ResearchJobRegistry(
            max_queued=1,
            max_queue_wait_seconds=5,
            executor=executor,
            gate=gate,
        )
        registry.request(
            ("active",), "active", lambda: {"ok": True}, ttl_seconds=60
        )
        queued_key = ("queued",)
        registry.request(
            queued_key, "queued", lambda: {"must_not_run": True},
            ttl_seconds=60,
        )
        registry._jobs[queued_key]["queued_monotonic"] -= 6.0

        expired = registry.request(
            queued_key, "queued", lambda: {"must_not_run": True},
            ttl_seconds=60,
        )
        self.assertEqual(expired["state"], "failed")
        self.assertEqual(expired["error"]["type"], "HeavyGateRejected")
        self.assertEqual(
            expired["error"]["payload"]["reason"],
            "research_queue_wait_timeout",
        )

        executor.run_next()
        self.assertEqual(executor.tasks, [])

    def test_job_uses_memory_reservation_before_running_producer(self):
        from v6.job_runner import ResearchJobRegistry

        executor = DeferredExecutor()
        gate = RecordingGate()
        registry = ResearchJobRegistry(executor=executor, gate=gate)
        result = registry.request(
            ("memory",), "memory", lambda: {"ok": True},
            ttl_seconds=60, estimated_memory_mb=128.0,
        )
        self.assertEqual(result["state"], "computing")
        executor.run_next()
        self.assertEqual(gate.reservations, [("research:memory", 128.0)])


if __name__ == "__main__":
    unittest.main()
