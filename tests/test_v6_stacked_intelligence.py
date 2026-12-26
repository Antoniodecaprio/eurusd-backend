import unittest
import math
import pandas as pd
from unittest.mock import patch

from v6.intelligence.data_fabric import build_data_snapshot
from v6.intelligence.focus import build_focus_decision
from v6.intelligence.store import IntelligenceStore
from v6.intelligence.data_fabric import build_source_series_snapshot, build_provider_data_snapshots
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
        self.assertEqual(set(MODEL_IDS), {"ARIMA", "MSM", "TAR_SETAR", "MACRO_FAIR_VALUE", "CURRENCY_DERIVED", "BMA", "AFC"})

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

    def test_currency_probability_calibration_uses_only_matured_independent_outcomes(self):
        from datetime import datetime, timedelta, timezone
        from v6.forecast_arena import _calibrate_currency_probability
        issued = datetime(2025, 1, 1, tzinfo=timezone.utc)
        records = []
        for i in range(24):
            p = 0.7
            y = 1 if i % 4 else 0
            records.append({
                "issued_at": (issued + timedelta(hours=72*i)).isoformat(),
                "outcome": {"status": "scored", "models": {
                    "CURRENCY_DERIVED": {
                        "status": "scored", "probability_up": p, "actual_up": y
                    }
                }},
            })
        forecast = {"status": "available", "probability_up": 0.7,
                    "probability_down": 0.3, "median": 1.09,
                    "interval_90": {"lower": 1.08, "upper": 1.10}}
        result = _calibrate_currency_probability(
            forecast, records,
            as_of=issued + timedelta(days=100),
        )
        self.assertEqual(result["status"], "applied")
        self.assertEqual(result["effective_matured_outcomes"], 24)
        self.assertNotEqual(forecast["probability_up"], 0.7)
        self.assertEqual(forecast["median"], 1.09)
        self.assertEqual(forecast["interval_90"], {"lower": 1.08, "upper": 1.10})

    def test_currency_calibration_does_not_apply_with_small_sample(self):
        from datetime import datetime, timedelta, timezone
        from v6.forecast_arena import _calibrate_currency_probability
        issued = datetime(2025, 1, 1, tzinfo=timezone.utc)
        records = [{
            "issued_at": (issued + timedelta(hours=72*i)).isoformat(),
            "outcome": {"status": "scored", "models": {
                "CURRENCY_DERIVED": {
                    "status": "scored", "probability_up": 0.7, "actual_up": 1
                }
            }},
        } for i in range(10)]
        forecast = {"status": "available", "probability_up": 0.7}
        result = _calibrate_currency_probability(
            forecast, records, as_of=issued + timedelta(days=40)
        )
        self.assertEqual(result["status"], "not_applied")
        self.assertEqual(forecast["probability_up"], 0.7)

    def test_snapshot_storage_chunks_and_deduplicates_immutable_observations(self):
        store = object.__new__(IntelligenceStore)
        calls = []
        def fake_request(method, table, **kwargs):
            calls.append((method, table, kwargs))
            if table == "v6_data_snapshots":
                return [{"snapshot_id": kwargs["payload"]["snapshot_id"]}]
            return []
        observations = [{"time": f"2026-01-{(i % 28) + 1:02d}T00:00:00+00:00",
                         "open": 1.08, "high": 1.081, "low": 1.079, "close": 1.08}
                        for i in range(1200)]
        snapshot = {"snapshot_id": "snap-a", "provider_family": "twelve_data",
                    "timeframe": "H1", "observations": observations}
        with patch.object(store, "_request", side_effect=fake_request):
            self.assertTrue(store.save_snapshot(snapshot))
        chunk_calls = [call for call in calls if call[1] == "v6_data_observation_chunks"]
        self.assertEqual(len(chunk_calls), 1)
        self.assertEqual(len(chunk_calls[0][2]["payload"]), 3)
        manifest = next(call for call in calls if call[1] == "v6_data_snapshots")
        self.assertEqual(manifest[2]["payload"]["chunk_count"], 3)
        self.assertNotIn("observations", manifest[2]["payload"])
        links = next(call for call in calls if call[1] == "v6_snapshot_chunk_links")
        self.assertEqual([row["chunk_index"] for row in links[2]["payload"]], [0, 1, 2])

    def test_provider_comparison_preserves_both_independent_source_snapshots(self):
        row = {"candle_open_utc": "2026-12-01T00:00:00+00:00",
               "open": 1.08, "high": 1.081, "low": 1.079, "close": 1.0805,
               "retrieved_at_utc": "2026-12-01T00:15:02+00:00"}
        evidence = {
            "symbol": "EUR/USD", "timeframe": "H1",
            "retrieved_at_utc": "2026-12-01T01:00:00+00:00",
            "providers": {
                "Twelve Data": {
                    "quality": {"ready": True}, "source_fetched_at_utc": "2026-12-01T00:15:02+00:00",
                    "freshness_status": "fresh", "cache_status": "hit",
                    "cache_age_seconds": 30, "stale_cache_fallback": False,
                },
                "Yahoo Finance": {
                    "quality": {"ready": True}, "source_fetched_at_utc": "2026-12-01T00:14:00+00:00",
                    "freshness_status": "fresh", "cache_status": "hit",
                    "cache_age_seconds": 45, "stale_cache_fallback": False,
                },
            },
            "_source_snapshots": {"Twelve Data": [row], "Yahoo Finance": [row]},
        }
        snapshots = build_provider_data_snapshots(evidence)
        self.assertEqual(set(snapshots), {"Twelve Data", "Yahoo Finance"})
        self.assertNotEqual(snapshots["Twelve Data"].provider_family,
                            snapshots["Yahoo Finance"].provider_family)
        self.assertEqual(snapshots["Twelve Data"].retrieved_at, "2026-12-01T00:15:02+00:00")
        self.assertEqual(snapshots["Yahoo Finance"].retrieved_at, "2026-12-01T00:14:00+00:00")
        self.assertEqual(snapshots["Twelve Data"].quality["cache_status"], "hit")
        self.assertEqual(snapshots["Twelve Data"].quality["cache_age_seconds"], 30)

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

    def test_focus_engine_expands_diagnostics_only_for_elevated_volatility_with_ready_data(self):
        volatile = self.frame.copy()
        prices = [1.08]
        for i in range(199):
            magnitude = 0.0001 if i < 175 else 0.003
            sign = 1 if i % 2 else -1
            prices.append(prices[-1] * math.exp(magnitude * sign))
        volatile["close"] = prices
        decision = build_focus_decision(volatile, "snapshot-volatile",
            {"ready": True, "stale": False})
        self.assertEqual(decision.compute_profile, "expanded_diagnostics")
        self.assertIn("volatility_regime", [area["area"] for area in decision.attention_areas])
        self.assertFalse(decision.governance["can_block_standalone_models"])

    def test_focus_engine_produces_normal_monitoring_when_no_trigger_exists(self):
        stable = self.frame.copy()
        stable["close"] = [1.08 if i % 2 else 1.081 for i in range(len(stable))]
        decision = build_focus_decision(stable, "snapshot-2", {"ready": True, "stale": False})
        self.assertEqual(decision.priority, "normal")
        self.assertEqual(decision.attention_areas[0]["area"], "baseline_monitoring")


if __name__ == "__main__":
    unittest.main()
