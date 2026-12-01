import unittest
import pandas as pd

from v6.intelligence.data_fabric import build_data_snapshot
from v6.intelligence.focus import build_focus_decision
from v6.intelligence.data_fabric import build_source_series_snapshot
from v6.forecast_arena import MODEL_IDS


class StackedIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "open": [1.08 + i * 0.0001 for i in range(200)],
            "high": [1.0802 + i * 0.0001 for i in range(200)],
            "low": [1.0798 + i * 0.0001 for i in range(200)],
            "close": [1.08 + i * 0.0001 for i in range(200)],
        }, index=pd.date_range("2026-01-01", periods=200, freq="h", tz="UTC"))

    def test_registry_contains_only_the_six_accepted_arena_systems(self):
        self.assertEqual(set(MODEL_IDS), {"ARIMA", "MSM", "TAR_SETAR", "MACRO_FAIR_VALUE", "BMA", "AFC"})

    def test_macro_source_series_snapshot_is_content_addressed(self):
        rows = [{"observed_at": "2026-01-01", "value": 100.0},
                {"observed_at": "2026-02-01", "value": 101.0}]
        first = build_source_series_snapshot("FRED:CPIAUCSL", rows)
        second = build_source_series_snapshot("FRED:CPIAUCSL", rows)
        self.assertEqual(first["snapshot_id"], second["snapshot_id"])
        self.assertEqual(first["observation_count"], 2)

    def test_snapshot_is_content_addressed_and_retains_observations(self):
        meta = {"source": "Twelve Data", "retrieved_at_utc": "2026-12-01T00:00:00+00:00",
                "quality": {"ready": True}}
        first = build_data_snapshot(self.frame, meta)
        second = build_data_snapshot(self.frame.copy(), meta)
        self.assertEqual(first.snapshot_id, second.snapshot_id)
        self.assertEqual(first.observation_count, 200)
        self.assertEqual(first.independence_status, "provider_declared")

    def test_biquote_without_lineage_is_not_declared_independent(self):
        snap = build_data_snapshot(self.frame, {"source": "BiQuote"})
        self.assertEqual(snap.independence_status, "unknown")
        self.assertEqual(snap.provider_family, "unknown_biquote_lineage")

    def test_explicit_upstream_lineage_marks_derived_source(self):
        snap = build_data_snapshot(self.frame, {"source": "BiQuote",
            "upstream_sources": ["Yahoo Finance"]})
        self.assertEqual(snap.independence_status, "derived")
        self.assertEqual(snap.provider_family, "yahoo finance")

    def test_focus_engine_flags_stale_data_and_never_gates_models(self):
        decision = build_focus_decision(self.frame, "snapshot-1",
            {"ready": False, "stale": True, "missing_interval_count": 0})
        self.assertEqual(decision.priority, "critical")
        self.assertFalse(decision.governance["can_block_standalone_models"])
        self.assertFalse(decision.governance["can_change_forecast_weights"])

    def test_focus_engine_produces_normal_monitoring_when_no_trigger_exists(self):
        stable = self.frame.copy()
        stable["close"] = [1.08 if i % 2 else 1.081 for i in range(len(stable))]
        decision = build_focus_decision(stable, "snapshot-2", {"ready": True, "stale": False})
        self.assertEqual(decision.priority, "normal")
        self.assertEqual(decision.attention_areas[0]["area"], "baseline_monitoring")


if __name__ == "__main__":
    unittest.main()
