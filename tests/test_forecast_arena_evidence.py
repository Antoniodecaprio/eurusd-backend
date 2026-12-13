import os
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from v6.forecast_arena import (
    ArenaStore, MIN_WEIGHT_OBSERVATIONS, _historical_weights, _metrics,
    _combine_distributions,
)


class ForecastArenaEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.as_of = datetime(2026, 11, 30, 12, tzinfo=timezone.utc)

    def records(self, n=10, spacing_hours=72):
        rows = []
        for i in range(n):
            issued = self.as_of - timedelta(hours=(n-i)*spacing_hours)
            rows.append({
                "issued_at": issued.isoformat(),
                "outcome": {
                    "status": "scored",
                    "models": {
                        "GOOD": {"status": "scored", "probability_up": 0.9, "actual_up": 1, "log_predictive_score": -0.2},
                        "WEAK": {"status": "scored", "probability_up": 0.1, "actual_up": 1, "log_predictive_score": -2.0},
                    },
                },
            })
        return rows

    def test_no_evidence_uses_equal_priors(self):
        weights = _historical_weights([], ["A", "B"], "BMA", as_of=self.as_of)
        self.assertEqual(weights, {"A": 0.5, "B": 0.5})

    def test_matured_prequential_evidence_changes_bma_weights(self):
        weights = _historical_weights(self.records(), ["GOOD", "WEAK"], "BMA", as_of=self.as_of)
        self.assertGreater(weights["GOOD"], weights["WEAK"])
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_immature_and_future_issued_records_do_not_change_weights(self):
        records = self.records()
        baseline = _historical_weights(records, ["GOOD", "WEAK"], "BMA", as_of=self.as_of)
        future = {
            "issued_at": (self.as_of + timedelta(hours=1)).isoformat(),
            "outcome": records[-1]["outcome"],
        }
        immature = {
            "issued_at": (self.as_of - timedelta(hours=1)).isoformat(),
            "outcome": {"status": "pending", "models": records[-1]["outcome"]["models"]},
        }
        changed = _historical_weights(records + [future, immature], ["GOOD", "WEAK"], "BMA", as_of=self.as_of)
        self.assertEqual(baseline, changed)

    def test_overlapping_six_hour_vintages_are_not_counted_as_independent(self):
        rows = self.records(n=MIN_WEIGHT_OBSERVATIONS, spacing_hours=6)
        weights = _historical_weights(rows, ["GOOD", "WEAK"], "BMA", as_of=self.as_of)
        self.assertEqual(weights, {"GOOD": 0.5, "WEAK": 0.5})

    def test_afc_uses_matured_brier_evidence(self):
        weights = _historical_weights(self.records(), ["GOOD", "WEAK"], "AFC", as_of=self.as_of)
        self.assertGreater(weights["GOOD"], weights["WEAK"])


    def test_leaderboard_uses_effective_non_overlapping_sample_size(self):
        rows = []
        for i in range(36):
            issued = self.as_of - timedelta(hours=(36-i)*6)
            rows.append({
                "issued_at": issued.isoformat(),
                "outcome": {"models": {"MODEL": {
                    "status": "scored", "actual_price": 1.1,
                    "median": 1.101, "probability_up": 0.6, "actual_up": 1,
                }}},
            })
        metrics = _metrics(rows, "MODEL")
        self.assertEqual(metrics["raw_matured_n"], 36)
        self.assertLess(metrics["n"], 30)
        self.assertEqual(metrics["status"], "provisional")

    def test_supabase_is_mandatory_and_no_local_fallback_exists(self):
        with patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": ""}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "arena_supabase_configuration_required"):
                ArenaStore()


    def test_supabase_insert_must_confirm_persisted_row(self):
        from unittest.mock import Mock
        store = object.__new__(ArenaStore)
        store.remote = ("https://example.supabase.co", "server-secret")
        record = {"id": "cycle-id", "issued_at": self.as_of.isoformat()}
        response = Mock()
        response.json.return_value = [{"id": "cycle-id"}]
        with patch("requests.post", return_value=response) as post:
            store.insert(record)
        response.raise_for_status.assert_called_once()
        self.assertIn("return=representation", post.call_args.kwargs["headers"]["Prefer"])

    def test_supabase_insert_rejects_unconfirmed_write(self):
        from unittest.mock import Mock
        store = object.__new__(ArenaStore)
        store.remote = ("https://example.supabase.co", "server-secret")
        response = Mock()
        response.json.return_value = []
        with patch("requests.post", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "arena_supabase_insert_not_confirmed"):
                store.insert({"id": "missing-row"})

    def test_combination_renormalises_only_available_components(self):
        distributions = {
            "A": {"status": "available", "median": 1.1, "variance_log_price": 0.01},
            "B": {"status": "unavailable"},
        }
        result = _combine_distributions(distributions, {"A": 0.2, "B": 0.8}, 1.1)
        self.assertEqual(result["diagnostics"]["weights"], {"A": 1.0})


    def test_bma_preserves_mixture_quantiles_and_component_event_probabilities(self):
        from math import log

        distributions = {
            "LOW": {
                "status": "available",
                "median": 0.8,
                "mean_log_price": log(0.8),
                "variance_log_price": 0.0004,
                "probability_up": 0.05,
            },
            "HIGH": {
                "status": "available",
                "median": 1.2,
                "mean_log_price": log(1.2),
                "variance_log_price": 0.0004,
                "probability_up": 0.90,
            },
        }
        result = _combine_distributions(
            distributions, {"LOW": 0.8, "HIGH": 0.2}, 1.0
        )

        # Event probability is the exact weighted average of component
        # probabilities, rather than a CDF from a collapsed Gaussian.
        self.assertAlmostEqual(result["probability_up"], 0.22, places=12)
        self.assertAlmostEqual(result["probability_down"], 0.78, places=12)

        # The mixture median stays in the dominant low-price component.
        # A moment-matched single Gaussian would place it near 0.87.
        self.assertLess(result["median"], 0.81)
        self.assertGreater(result["interval_90"]["upper"], 1.19)
        self.assertEqual(
            result["diagnostics"]["distribution_aggregation"],
            "weighted_mixture_of_component_gaussian_log_price_distributions",
        )
        self.assertEqual(
            len(result["diagnostics"]["predictive_components"]), 2
        )

    def test_mixture_log_predictive_density_uses_all_components(self):
        from math import log
        from v6.forecast_arena import _mixture_log_predictive_density

        components = [
            {
                "weight": 0.75,
                "mean_log_price": log(0.8),
                "variance_log_price": 0.0004,
            },
            {
                "weight": 0.25,
                "mean_log_price": log(1.2),
                "variance_log_price": 0.0004,
            },
        ]
        score = _mixture_log_predictive_density(log(0.8), components)
        self.assertIsNotNone(score)
        from math import isfinite
        self.assertTrue(isfinite(score))


if __name__ == "__main__":
    unittest.main()
