import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from v6.aire.reflection import build_reflection_report
from v6.aire.store import AIREStore
from v6.aire.service import run_daily_reflection


class AIREOperationsTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 1, 9, tzinfo=timezone.utc)

    def _record(self, issued, brier=0.1, direction=True):
        return {
            "issued_at": issued.isoformat(),
            "outcome": {
                "status": "scored",
                "models": {
                    "ARIMA": {
                        "status": "scored", "brier_score": brier,
                        "absolute_error_pips": 4.0, "signed_error_pips": -2.0,
                        "direction_correct": direction,
                    }
                },
            },
        }

    def test_reflection_includes_currency_derived_arena_model(self):
        record = self._record(self.now - timedelta(hours=72))
        record["outcome"]["models"]["CURRENCY_DERIVED"] = {
            "status": "scored", "brier_score": 0.12,
            "absolute_error_pips": 3.0, "signed_error_pips": 1.0,
            "direction_correct": True,
        }
        report = build_reflection_report(
            [record], window_start=self.now - timedelta(days=28), window_end=self.now
        )
        summaries = report.findings[0]["models"]
        self.assertIn("CURRENCY_DERIVED", summaries)
        self.assertEqual(summaries["CURRENCY_DERIVED"]["effective_matured_n"], 1)
        self.assertEqual(summaries["CURRENCY_DERIVED"]["evidence_status"], "provisional")

    def test_reflection_reports_effective_non_overlapping_sample_and_never_promotes(self):
        rows = [
            self._record(self.now - timedelta(hours=72 * n), brier=0.1 + n / 100)
            for n in range(1, 5)
        ]
        report = build_reflection_report(
            rows, window_start=self.now - timedelta(days=28), window_end=self.now
        )
        self.assertFalse(report.promotion_authorized)
        summary = report.findings[0]["models"]["ARIMA"]
        self.assertEqual(summary["effective_matured_n"], 4)
        self.assertEqual(summary["evidence_status"], "provisional")
        self.assertAlmostEqual(summary["mean_brier_score"], 0.125)
        self.assertAlmostEqual(summary["rmse_pips"], 2.0)

    def test_overlapping_vintages_are_not_counted_as_independent_reflection_evidence(self):
        rows = [
            self._record(self.now - timedelta(hours=6 * n))
            for n in range(12)
        ]
        report = build_reflection_report(
            rows, window_start=self.now - timedelta(days=28), window_end=self.now
        )
        summary = report.findings[0]["models"]["ARIMA"]
        self.assertEqual(summary["raw_matured_n"], 12)
        self.assertEqual(summary["effective_matured_n"], 1)

    def test_daily_reflection_skips_when_another_worker_holds_lease(self):
        fake_store = Mock()
        fake_store.acquire_lease.return_value = False
        with patch("v6.aire.service.AIREStore", return_value=fake_store):
            result = run_daily_reflection([], now=self.now)
        self.assertEqual(result["status"], "skipped")
        fake_store.save_reflection.assert_not_called()

    def test_daily_reflection_persists_report_and_releases_lease(self):
        fake_store = Mock()
        fake_store.acquire_lease.return_value = True
        with patch("v6.aire.service.AIREStore", return_value=fake_store):
            result = run_daily_reflection([], now=self.now)
        self.assertEqual(result["status"], "recorded")
        self.assertFalse(result["report"]["promotion_authorized"])
        fake_store.save_reflection.assert_called_once()
        fake_store.release_lease.assert_called_once()

    def test_daily_reflection_includes_data_memory_and_focus_health(self):
        fake_store = Mock()
        fake_store.acquire_lease.return_value = True
        fake_intelligence = Mock()
        fake_intelligence.recent_snapshots.return_value = [
            {"provider_family": "twelve_data", "independence_status": "provider_declared"},
            {"provider_family": "unknown_biquote_lineage", "independence_status": "unknown"},
        ]
        fake_intelligence.recent_source_series.return_value = [{"series_id": "FRED:CPIAUCSL"}]
        fake_intelligence.recent_focus.return_value = [
            {"priority": "high", "attention_areas": [{"area": "volatility_regime"}]}
        ]
        with patch("v6.aire.service.AIREStore", return_value=fake_store):
            with patch("v6.intelligence.store.IntelligenceStore", return_value=fake_intelligence):
                result = run_daily_reflection([], now=self.now)
        finding = next(x for x in result["report"]["findings"] if x["kind"] == "intelligence_stack_health")
        self.assertEqual(finding["market_snapshot_count"], 2)
        self.assertEqual(finding["macro_source_series_snapshot_count"], 1)
        self.assertEqual(finding["unknown_lineage_snapshot_count"], 1)
        self.assertEqual(finding["focus_priority_distribution"]["high"], 1)

    def test_daily_reflection_uses_stable_report_id_for_retries_same_utc_day(self):
        fake_store = Mock()
        fake_store.acquire_lease.return_value = True
        with patch("v6.aire.service.AIREStore", return_value=fake_store):
            first = run_daily_reflection([], now=self.now)
            second = run_daily_reflection([], now=self.now + timedelta(hours=3))
        self.assertEqual(first["report"]["report_id"], second["report"]["report_id"])
        self.assertEqual(fake_store.save_reflection.call_count, 2)

    def test_model_health_does_not_call_skipped_or_unavailable_run_healthy(self):
        store = object.__new__(AIREStore)
        now = datetime.now(timezone.utc).isoformat()
        rows = [
            {"model_id": "ARIMA", "status": "skipped", "completed_at": now},
            {"model_id": "MSM", "status": "succeeded", "completed_at": now},
        ]
        with patch.object(store, "_request", return_value=rows):
            health = store.model_health()
        models = {item["model_id"]: item for item in health["models"]}
        self.assertEqual(models["ARIMA"]["health"], "degraded")
        self.assertEqual(models["MSM"]["health"], "healthy")

    def test_model_health_marks_old_successful_execution_stale(self):
        store = object.__new__(AIREStore)
        old = (datetime.now(timezone.utc) - timedelta(hours=13)).isoformat()
        with patch.object(store, "_request", return_value=[
            {"model_id": "ARIMA", "status": "succeeded", "completed_at": old}
        ]):
            health = store.model_health()
        arima = health["models"][0]
        self.assertEqual(arima["health"], "stale")
        self.assertEqual(arima["reason"], "model_execution_stale_over_12h")
        self.assertGreater(arima["execution_age_hours"], 12)

    def test_model_health_counts_only_latest_consecutive_failure_streak(self):
        store = object.__new__(AIREStore)
        now = datetime.now(timezone.utc)
        rows = [
            {"model_id": "ARIMA", "status": "failed", "completed_at": (now - timedelta(minutes=5)).isoformat()},
            {"model_id": "ARIMA", "status": "failed", "completed_at": (now - timedelta(hours=1)).isoformat()},
            {"model_id": "ARIMA", "status": "succeeded", "completed_at": (now - timedelta(hours=2)).isoformat()},
            {"model_id": "MSM", "status": "succeeded", "completed_at": now.isoformat()},
            {"model_id": "MSM", "status": "failed", "completed_at": (now - timedelta(hours=1)).isoformat()},
        ]
        with patch.object(store, "_request", return_value=rows):
            health = store.model_health()
        models = {item["model_id"]: item for item in health["models"]}
        self.assertEqual(models["ARIMA"]["consecutive_failures"], 2)
        self.assertEqual(models["ARIMA"]["health"], "degraded")
        self.assertEqual(models["MSM"]["consecutive_failures"], 0)
        self.assertEqual(models["MSM"]["health"], "healthy")


if __name__ == "__main__":
    unittest.main()
