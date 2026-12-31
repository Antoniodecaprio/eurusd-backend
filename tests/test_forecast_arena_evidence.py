import os
import unittest
import numpy as np
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from v6.forecast_arena import (
    ArenaStore, MIN_WEIGHT_OBSERVATIONS, _historical_weights, _metrics,
    _combine_distributions, _build_input_synchronization_report,
    _forecast_log_predictive_score, _calibrate_model_probability,
    _forecast_cdf_at_log_price, _regime_aware_weights,
    _persist_source_series_snapshots, _pinball_loss_pips,
    _forecast_quantile_points, _build_reference_challengers,
    _resolve_bar_horizon_target, _non_overlapping_forecast_records,
    _eligible_ensemble_inputs, _sanitize_non_finite_json,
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

    def test_reference_challengers_keep_random_walk_separate_and_pool_disagreement(self):
        from math import log

        components = {
            "UP_MODEL": {
                "status": "available", "median": 1.12,
                "mean_log_price": log(1.12), "variance_log_price": 0.0004,
                "probability_up": 0.80,
            },
            "DOWN_MODEL": {
                "status": "available", "median": 1.08,
                "mean_log_price": log(1.08), "variance_log_price": 0.0004,
                "probability_up": 0.20,
            },
        }
        incumbent = {
            "reference_price": 1.10,
            "model": "random_walk",
            "forecasts": [{
                "horizon_bars": 72, "median": 1.10,
                "forecast_log_sigma": 0.01,
                "probability_above_reference": 0.50,
                "probability_below_reference": 0.50,
                "interval_50": {"lower": 1.09, "upper": 1.11},
                "interval_90": {"lower": 1.08, "upper": 1.12},
            }],
        }

        result = _build_reference_challengers(
            components, incumbent, 1.10,
            ewma_horizon_variance=0.0001,
            ewma_diagnostics={"method":"test_EWMA","decay":0.94},
        )
        self.assertEqual(set(result), {"RANDOM_WALK", "EQUAL_WEIGHT"})
        self.assertEqual(
            result["RANDOM_WALK"]["diagnostics"]["role"],
            "benchmark_not_directional_consensus_member",
        )
        # A zero-drift random walk must be centred exactly on spot, not inherit
        # the incumbent model's median or directional probability.
        self.assertAlmostEqual(result["RANDOM_WALK"]["median"], 1.10, places=12)
        self.assertAlmostEqual(result["RANDOM_WALK"]["probability_up"], 0.5, places=12)
        self.assertAlmostEqual(result["RANDOM_WALK"]["probability_down"], 0.5, places=12)
        self.assertEqual(result["RANDOM_WALK"]["diagnostics"]["drift_log_price"], 0.0)
        self.assertAlmostEqual(result["RANDOM_WALK"]["variance_log_price"], 0.0001, places=12)
        equal = result["EQUAL_WEIGHT"]
        self.assertEqual(equal["status"], "available")
        self.assertEqual(equal["diagnostics"]["weights"], {
            "UP_MODEL": 0.5, "DOWN_MODEL": 0.5,
        })
        self.assertAlmostEqual(equal["probability_up"], 0.5, places=8)
        self.assertFalse(equal["diagnostics"]["consensus_gate"])
        self.assertEqual(equal["diagnostics"]["component_count"], 2)
        self.assertGreater(equal["interval_90"]["upper"], 1.12)
        self.assertLess(equal["interval_90"]["lower"], 1.08)

    def test_reference_challenger_handles_unavailable_random_walk_and_empty_pool(self):
        result = _build_reference_challengers({}, {}, 1.10)
        self.assertEqual(result["RANDOM_WALK"]["status"], "unavailable")
        self.assertEqual(result["EQUAL_WEIGHT"]["status"], "unavailable")

    def test_random_walk_uses_independent_ewma_not_incumbent_sigma(self):
        incumbent = {"forecasts":[{"horizon_bars":72,"forecast_log_sigma":0.5}]}
        result = _build_reference_challengers(
            {}, incumbent, 1.10,
            ewma_horizon_variance=0.0004,
            ewma_diagnostics={"method":"independent_test_EWMA"},
        )
        walk = result["RANDOM_WALK"]
        self.assertEqual(walk["status"], "available")
        self.assertAlmostEqual(walk["variance_log_price"], 0.0004)
        self.assertFalse(walk["diagnostics"]["incumbent_uncertainty_used"])

    def test_exact_h1_target_counts_observed_bars_across_weekend(self):
        import pandas as pd
        index = pd.date_range("2026-01-02T00:00:00Z",periods=24,freq="h").append(
            pd.date_range("2026-01-04T23:00:00Z",periods=100,freq="h")
        )
        frame = pd.DataFrame({"close":np.exp(np.arange(len(index))*0.0001)},index=index)
        origin = index[20]
        target = _resolve_bar_horizon_target(frame,origin.isoformat(),72)
        self.assertIsNotNone(target)
        self.assertEqual(target["target_position"],92)
        self.assertEqual(target["target_candle_open_utc"],index[92].isoformat())
        self.assertGreater((index[92]-origin).total_seconds(),72*3600)
        self.assertEqual(target["realized_variance_return_count"],72)

    def test_exact_h1_target_rejects_invalid_exact_target_price(self):
        import pandas as pd
        index = pd.date_range("2026-01-01T00:00:00Z",periods=90,freq="h")
        prices = np.exp(np.arange(len(index))*0.0001)
        prices[72]=np.nan
        frame = pd.DataFrame({"close":prices},index=index)
        self.assertIsNone(_resolve_bar_horizon_target(frame,index[0].isoformat(),72))

    def test_exact_h1_target_accepts_a_flat_price_window(self):
        import pandas as pd
        index = pd.date_range("2026-01-01T00:00:00Z", periods=30, freq="h")
        frame = pd.DataFrame({"close": np.full(len(index), 1.10)}, index=index)
        target = _resolve_bar_horizon_target(frame, index[0].isoformat(), 24)
        self.assertIsNotNone(target)
        self.assertEqual(target["actual_price"], 1.10)
        self.assertEqual(target["realized_variance"], 0.0)
        self.assertEqual(target["realized_variance_return_count"], 24)

    def test_vintage_non_overlap_uses_exact_target_endpoints(self):
        records = [
            {"issued_at":"2026-01-02T21:00:00+00:00","outcome":{"status":"scored","origin_candle_open_utc":"2026-01-02T20:00:00+00:00","target_candle_open_utc":"2026-01-07T20:00:00+00:00"}},
            {"issued_at":"2026-01-05T21:00:00+00:00","outcome":{"status":"scored","origin_candle_open_utc":"2026-01-05T20:00:00+00:00","target_candle_open_utc":"2026-01-10T20:00:00+00:00"}},
            {"issued_at":"2026-01-08T21:00:00+00:00","outcome":{"status":"scored","origin_candle_open_utc":"2026-01-08T20:00:00+00:00","target_candle_open_utc":"2026-01-13T20:00:00+00:00"}},
        ]
        selected = _non_overlapping_forecast_records(records)
        self.assertEqual(len(selected),2)
        self.assertEqual(selected[1]["issued_at"],records[2]["issued_at"])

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
                    "covered_50": bool(i % 24 == 0),
                    "covered_90": True,
                    "interval_width_50_pips": 12.0,
                    "interval_width_90_pips": 24.0,
                    "pit_value": (i + 1) / 37.0,
                    "pinball_loss_pips": {
                        "q05": 5.0, "q25": 7.0, "q50": 9.0,
                        "q75": 11.0, "q95": 13.0,
                    },
                }}},
            })
        metrics = _metrics(rows, "MODEL")
        self.assertEqual(metrics["raw_matured_n"], 36)
        self.assertLess(metrics["n"], 30)
        self.assertEqual(metrics["status"], "provisional")
        self.assertAlmostEqual(metrics["interval_90_coverage"], 1.0)
        self.assertAlmostEqual(metrics["interval_50_coverage"], 2.0 / 3.0)
        self.assertEqual(metrics["mean_interval_90_width_pips"], 24.0)
        self.assertEqual(metrics["pit_diagnostics"]["status"], "descriptive_only")
        self.assertEqual(metrics["pit_diagnostics"]["evaluable_n"], metrics["n"])
        self.assertEqual(len(metrics["pit_diagnostics"]["histogram"]), 10)
        self.assertEqual(metrics["quantile_pinball_loss"]["status"], "evaluated")
        self.assertTrue(metrics["quantile_pinball_loss"]["lower_is_better"])
        self.assertEqual(
            metrics["quantile_pinball_loss"]["quantiles"]["q95"]["mean_pinball_loss_pips"],
            13.0,
        )
        self.assertEqual(
            metrics["quantile_pinball_loss"]["quantiles"]["q50"]["evaluable_n"],
            metrics["n"],
        )

    def test_24_and_72_bar_metrics_and_calibration_never_pool_evidence(self):
        combined = []
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        for horizon in (24, 72):
            spacing = timedelta(hours=horizon)
            for index in range(24):
                origin = start + timedelta(days=(0 if horizon == 24 else 50), hours=index * horizon)
                target = origin + spacing
                combined.append({
                    "issued_at": (origin + timedelta(minutes=1)).isoformat(),
                    "payload": {"target_horizon_bars": horizon},
                    "outcome": {
                        "status": "scored",
                        "origin_candle_open_utc": origin.isoformat(),
                        "target_candle_open_utc": target.isoformat(),
                        "models": {
                            "MODEL": {
                                "status": "scored",
                                "actual_price": 1.101,
                                "median": 1.100,
                                "probability_up": 0.7,
                                "actual_up": 1,
                                "covered_50": True,
                                "covered_90": True,
                            },
                        },
                    },
                })

        metrics_24 = _metrics(combined, "MODEL", horizon_bars=24)
        metrics_72 = _metrics(combined, "MODEL", horizon_bars=72)
        self.assertEqual(metrics_24["raw_matured_n"], 24)
        self.assertEqual(metrics_24["n"], 24)
        self.assertEqual(metrics_24["horizon_bars"], 24)
        self.assertEqual(metrics_72["raw_matured_n"], 24)
        self.assertEqual(metrics_72["n"], 24)
        self.assertEqual(metrics_72["horizon_bars"], 72)

        forecast_24 = {"status": "available", "probability_up": 0.7}
        calibrated_24 = _calibrate_model_probability(
            forecast_24, combined, "MODEL",
            as_of=start + timedelta(days=200),
            horizon_bars=24,
        )
        forecast_72 = {"status": "available", "probability_up": 0.7}
        calibrated_72 = _calibrate_model_probability(
            forecast_72, combined, "MODEL",
            as_of=start + timedelta(days=200),
            horizon_bars=72,
        )
        self.assertEqual(calibrated_24["effective_observations"], 24)
        self.assertEqual(calibrated_72["effective_observations"], 24)

    def test_supabase_is_mandatory_and_no_local_fallback_exists(self):
        with patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": ""}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "arena_supabase_configuration_required"):
                ArenaStore()


    def test_supabase_insert_must_confirm_persisted_row(self):
        from unittest.mock import Mock
        store = object.__new__(ArenaStore)
        store.remote = ("https://example.supabase.co", "unit-test-placeholder")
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
        with patch("requests.post", return_value=response), \
             patch("requests.get", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "arena_forecast_insert_not_confirmed"):
                store.insert({
                    "id": "missing-row",
                    "timeframe": "H1",
                    "horizon_bars": 72,
                    "origin_candle_open_utc": self.as_of.isoformat(),
                    "source": "Twelve Data",
                })

    def test_concurrent_arena_origin_insert_reuses_the_first_immutable_vintage(self):
        from unittest.mock import Mock
        store = object.__new__(ArenaStore)
        store.remote = ("https://example.supabase.co", "server-secret")
        conflict_response = Mock()
        conflict_response.json.return_value = []
        conflict_response.raise_for_status.return_value = None
        existing = {
            "id": "first-cycle",
            "payload": {"cycle_id": "first-cycle", "frozen": True},
        }
        with patch("requests.post", return_value=conflict_response), \
             patch.object(store, "get_by_origin", return_value=existing):
            saved = store.insert({
                "id": "second-cycle",
                "timeframe": "H1",
                "horizon_bars": 72,
                "origin_candle_open_utc": self.as_of.isoformat(),
                "source": "Twelve Data",
            })
        self.assertEqual(saved["id"], "first-cycle")
        self.assertTrue(saved["payload"]["frozen"])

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
            "weighted_mixture_of_component_gaussian_student_t_and_empirical_log_price_distributions",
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


    def test_cycle_input_report_checks_currency_timestamp_and_macro_vintage(self):
        from types import SimpleNamespace

        primary_open = datetime(2026, 12, 13, 12, tzinfo=timezone.utc)
        frame = SimpleNamespace(index=[primary_open])
        issued = primary_open + timedelta(minutes=3)
        metadata = {
            "source": "Twelve Data",
            "quality": {
                "ready": True,
                "stale": False,
                "last_candle_close_utc": "2026-12-13T13:00:00+00:00",
            },
            "intelligence": {"snapshot_id": "primary-snapshot-1"},
        }
        standalone = {
            "CURRENCY_DERIVED": {
                "status": "available",
                "diagnostics": {
                    "currency_strength": {
                        "latest": {
                            "observed_at": primary_open.isoformat(),
                            "eur_pair_coverage": 3,
                            "usd_pair_coverage": 4,
                        },
                    },
                    "pair_sources": {
                        "source_independence_status": "not_assumed",
                        "pair_metadata": {
                            "EURGBP": {
                                "provider": "Twelve Data",
                                "provider_family": "twelve_data",
                                "independence_status": "provider_declared",
                                "last_timestamp": primary_open.isoformat(),
                                "observations": 900,
                                "open_bars_excluded": True,
                            },
                        },
                    },
                },
            },
            "MACRO_FAIR_VALUE": {
                "status": "available",
                "diagnostics": {
                    "cpi_availability_alignment": "one_observation_month_lag_proxy",
                    "historical_revision_vintage_status": "current_revised_series_not_ALFRED_first_release_vintages",
                },
            },
        }
        report = _build_input_synchronization_report(
            frame, metadata, standalone, issued,
            ["CP0000EZ19M086NEST", "CPIAUCSL"],
            ["FX:EURGBP:latest_aligned_completed_bar", "FX:USDJPY:latest_aligned_completed_bar"],
        )
        self.assertTrue(report["synchronization_checks"]["primary_snapshot_available"])
        self.assertTrue(report["synchronization_checks"]["currency_feature_matches_primary_candle"])
        self.assertFalse(report["synchronization_checks"]["macro_first_release_vintages_verified"])
        self.assertEqual(
            report["macro_context"]["cpi_availability_alignment"],
            "one_observation_month_lag_proxy",
        )
        self.assertEqual(
            report["currency_cross_market"]["eur_pair_coverage"], 3
        )
        self.assertEqual(
            report["currency_cross_market"]["source_series_ids"],
            ["FX:EURGBP:latest_aligned_completed_bar", "FX:USDJPY:latest_aligned_completed_bar"],
        )
        self.assertEqual(
            report["macro_context"]["source_series_ids"],
            ["CP0000EZ19M086NEST", "CPIAUCSL"],
        )
        self.assertEqual(
            report["as_of_policy"]["all_model_outputs_frozen_before_issued_at"], True
        )

    def test_cycle_input_report_flags_currency_timestamp_mismatch(self):
        from types import SimpleNamespace

        primary_open = datetime(2026, 12, 13, 12, tzinfo=timezone.utc)
        older = primary_open - timedelta(hours=1)
        frame = SimpleNamespace(index=[primary_open])
        report = _build_input_synchronization_report(
            frame,
            {"quality": {}, "intelligence": {"snapshot_id": "snap"}},
            {
                "CURRENCY_DERIVED": {
                    "status": "available",
                    "diagnostics": {
                        "currency_strength": {
                            "latest": {"observed_at": older.isoformat()}
                        }
                    },
                }
            },
            primary_open + timedelta(minutes=2),
        )
        self.assertFalse(
            report["synchronization_checks"]["currency_feature_matches_primary_candle"]
        )


    def test_bma_preserves_student_t_tail_component(self):
        import math
        from v6.forecast_arena import _mixture_log_predictive_density

        result = _combine_distributions(
            {
                "ARIMA": {
                    "status": "available",
                    "median": 1.0,
                    "mean_log_price": 0.0,
                    "variance_log_price": 0.0004,
                    "probability_up": 0.5,
                    "diagnostics": {
                        "forecast_distribution_method": "aicc_specification_mixture_student_t_ewma",
                        "effective_student_t_degrees_of_freedom": 4.0,
                    },
                }
            },
            {"ARIMA": 1.0},
            1.0,
        )
        component = result["diagnostics"]["predictive_components"][0]
        self.assertEqual(component["distribution_family"], "student_t")
        self.assertEqual(component["degrees_of_freedom"], 4.0)

        tail_log_price = 0.10
        student_score = _mixture_log_predictive_density(
            tail_log_price, [component]
        )
        gaussian_score = _mixture_log_predictive_density(
            tail_log_price,
            [{
                "weight": 1.0,
                "mean_log_price": 0.0,
                "variance_log_price": 0.0004,
                "distribution_family": "gaussian",
            }],
        )
        self.assertTrue(math.isfinite(student_score))
        self.assertTrue(math.isfinite(gaussian_score))
        self.assertGreater(
            student_score, gaussian_score,
            "Student-t mixture should retain more probability in the far tail",
        )


    def test_standalone_arima_scoring_uses_its_student_t_likelihood(self):
        from v6.forecast_arena import _forecast_log_predictive_score

        forecast = {
            "median": 1.0,
            "mean_log_price": 0.0,
            "variance_log_price": 0.0004,
            "diagnostics": {
                "forecast_distribution_method": "aicc_specification_mixture_student_t_ewma",
                "effective_student_t_degrees_of_freedom": 4.0,
            },
        }
        student_score = _forecast_log_predictive_score(forecast, 0.10)
        gaussian_score = _forecast_log_predictive_score(
            {
                "median": 1.0,
                "mean_log_price": 0.0,
                "variance_log_price": 0.0004,
                "diagnostics": {},
            },
            0.10,
        )
        self.assertGreater(student_score, gaussian_score)


    def test_model_specific_calibration_uses_only_its_own_matured_outcomes(self):
        from datetime import datetime, timedelta, timezone

        issued = datetime(2025, 1, 1, tzinfo=timezone.utc)
        records = []
        for i in range(24):
            records.append({
                "issued_at": (issued + timedelta(hours=72 * i)).isoformat(),
                "outcome": {
                    "status": "scored",
                    "models": {
                        # BMA's own outcomes contradict its high raw probability.
                        "BMA": {
                            "status": "scored",
                            "probability_up": 0.70,
                            "actual_up": 0,
                        },
                        # Currency evidence points in the opposite direction.
                        "CURRENCY_DERIVED": {
                            "status": "scored",
                            "probability_up": 0.70,
                            "actual_up": 1,
                        },
                    },
                },
            })
        forecast = {
            "status": "available",
            "probability_up": 0.70,
            "probability_down": 0.30,
            "median": 1.09,
            "interval_90": {"lower": 1.08, "upper": 1.10},
        }
        result = _calibrate_model_probability(
            forecast, records, "BMA",
            as_of=issued + timedelta(days=100),
        )

        self.assertEqual(result["status"], "applied")
        self.assertEqual(result["model_id"], "BMA")
        self.assertLess(forecast["probability_up"], 0.70)
        self.assertAlmostEqual(
            forecast["probability_down"], 1.0 - forecast["probability_up"]
        )
        self.assertEqual(forecast["median"], 1.09)
        self.assertEqual(
            forecast["interval_90"], {"lower": 1.08, "upper": 1.10}
        )
        self.assertEqual(
            forecast["diagnostics"]["probability_calibration"]["evidence_source"],
            "matured_outcomes.models.BMA",
        )

    def test_model_specific_calibration_does_not_borrow_another_models_evidence(self):
        from datetime import datetime, timedelta, timezone

        issued = datetime(2025, 1, 1, tzinfo=timezone.utc)
        records = [{
            "issued_at": (issued + timedelta(hours=72 * i)).isoformat(),
            "outcome": {
                "status": "scored",
                "models": {
                    "CURRENCY_DERIVED": {
                        "status": "scored",
                        "probability_up": 0.95,
                        "actual_up": 1,
                    }
                },
            },
        } for i in range(30)]
        forecast = {
            "status": "available",
            "probability_up": 0.60,
            "probability_down": 0.40,
            "median": 1.10,
        }
        result = _calibrate_model_probability(
            forecast, records, "BMA",
            as_of=issued + timedelta(days=100),
        )

        self.assertEqual(result["status"], "not_applied")
        self.assertEqual(result["effective_observations"], 0)
        self.assertEqual(forecast["probability_up"], 0.60)
        self.assertEqual(forecast["probability_down"], 0.40)

    def test_model_specific_calibration_excludes_immature_and_overlapping_records(self):
        from datetime import datetime, timedelta, timezone

        issued = datetime(2025, 1, 1, tzinfo=timezone.utc)
        records = []
        # 24 six-hour records represent only two non-overlapping 72h horizons.
        for i in range(24):
            records.append({
                "issued_at": (issued + timedelta(hours=6 * i)).isoformat(),
                "outcome": {
                    "status": "scored",
                    "models": {
                        "ARIMA": {
                            "status": "scored",
                            "probability_up": 0.70,
                            "actual_up": 1,
                        }
                    },
                },
            })
        # A future-issued record must never enter calibration.
        records.append({
            "issued_at": (issued + timedelta(days=101)).isoformat(),
            "outcome": {
                "status": "scored",
                "models": {
                    "ARIMA": {
                        "status": "scored",
                        "probability_up": 0.70,
                        "actual_up": 1,
                    }
                },
            },
        })
        forecast = {"status": "available", "probability_up": 0.70}
        result = _calibrate_model_probability(
            forecast, records, "ARIMA",
            as_of=issued + timedelta(days=100),
        )
        self.assertEqual(result["status"], "not_applied")
        self.assertEqual(result["effective_observations"], 2)
        self.assertEqual(forecast["probability_up"], 0.70)


    def test_predictive_cdf_evaluator_respects_empirical_residual_distribution(self):
        mean = np.log(1.10)
        forecast = {
            "status": "available",
            "median": 1.10,
            "mean_log_price": mean,
            "variance_log_price": 0.0001,
            "diagnostics": {
                "distribution_method": "chronological_out_of_sample_empirical_residual_quantiles",
                "predictive_residual_samples_log_return": [-0.01, 0.0, 0.01],
            },
        }
        pit = _forecast_cdf_at_log_price(forecast, mean)
        self.assertAlmostEqual(pit, 0.5, places=12)

    def test_predictive_cdf_evaluator_respects_student_t_mixture_components(self):
        forecast = {
            "status": "available",
            "diagnostics": {
                "predictive_components": [{
                    "weight": 1.0,
                    "mean_log_price": 0.0,
                    "variance_log_price": 0.0004,
                    "distribution_family": "student_t",
                    "degrees_of_freedom": 4.0,
                }],
            },
        }
        pit = _forecast_cdf_at_log_price(forecast, 0.0)
        self.assertAlmostEqual(pit, 0.5, places=12)

    def test_bma_mixture_preserves_empirical_residual_component_for_pit(self):
        mean = np.log(1.10)
        component = {
            "status": "available",
            "median": 1.10,
            "mean_log_price": mean,
            "variance_log_price": 0.0001,
            "probability_up": 0.55,
            "diagnostics": {
                "distribution_method": "chronological_out_of_sample_empirical_residual_quantiles",
                "predictive_residual_samples_log_return": [-0.01, 0.0, 0.01],
            },
        }
        mixture = _combine_distributions(
            {"CURRENCY_DERIVED": component},
            {"CURRENCY_DERIVED": 1.0},
            1.10,
        )
        persisted = mixture["diagnostics"]["predictive_components"][0]
        self.assertEqual(persisted["distribution_family"], "empirical_residual")
        self.assertEqual(persisted["residual_samples_log_return"], [-0.01, 0.0, 0.01])
        pit = _forecast_cdf_at_log_price(mixture, mean)
        self.assertAlmostEqual(pit, 0.5, places=12)


    def _regime_records(self, n=50):
        rows = []
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        for i in range(n):
            high_regime = i < n // 2
            q_high = 0.95 if high_regime else 0.05
            # A is useful in the high-volatility state; B is useful in low-volatility.
            actual_up = 1
            if high_regime:
                p_a, p_b = 0.90, 0.10
                ll_a, ll_b = -0.10, -2.30
            else:
                p_a, p_b = 0.10, 0.90
                ll_a, ll_b = -2.30, -0.10
            issued = start + timedelta(hours=72 * i)
            rows.append({
                "issued_at": issued.isoformat(),
                "payload": {
                    "standalone_models": {
                        "MSM": {
                            "status": "available",
                            "diagnostics": {
                                "states": [
                                    {
                                        "volatility_log_per_bar": 0.0004,
                                        "filtered_probability": 1.0 - q_high,
                                    },
                                    {
                                        "volatility_log_per_bar": 0.0012,
                                        "filtered_probability": q_high,
                                    },
                                ],
                            },
                        },
                    },
                },
                "outcome": {
                    "status": "scored",
                    "models": {
                        "A": {
                            "status": "scored",
                            "probability_up": p_a,
                            "actual_up": actual_up,
                            "log_predictive_score": ll_a,
                        },
                        "B": {
                            "status": "scored",
                            "probability_up": p_b,
                            "actual_up": actual_up,
                            "log_predictive_score": ll_b,
                        },
                    },
                },
            })
        return rows

    def test_soft_regime_weights_change_with_current_msm_state_probability(self):
        records = self._regime_records()
        high_weights, high_diag = _regime_aware_weights(
            records, ["A", "B"], "BMA",
            current_high_volatility_probability=0.99,
            as_of=datetime(2025, 7, 1, tzinfo=timezone.utc),
        )
        low_weights, low_diag = _regime_aware_weights(
            records, ["A", "B"], "BMA",
            current_high_volatility_probability=0.01,
            as_of=datetime(2025, 7, 1, tzinfo=timezone.utc),
        )

        self.assertGreater(high_weights["A"], high_weights["B"])
        self.assertGreater(low_weights["B"], low_weights["A"])
        self.assertEqual(high_diag["status"], "applied")
        self.assertEqual(low_diag["status"], "applied")
        self.assertGreaterEqual(high_diag["effective_high_regime_observations"], 20)
        self.assertGreaterEqual(low_diag["effective_low_regime_observations"], 20)

    def test_regime_weighting_falls_back_to_global_when_current_msm_is_missing(self):
        records = self._regime_records()
        global_weights = _historical_weights(
            records, ["A", "B"], "BMA",
            as_of=datetime(2025, 7, 1, tzinfo=timezone.utc),
        )
        weights, diagnostics = _regime_aware_weights(
            records, ["A", "B"], "BMA",
            current_high_volatility_probability=None,
            as_of=datetime(2025, 7, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(weights, global_weights)
        self.assertEqual(diagnostics["status"], "global_fallback")
        self.assertEqual(
            diagnostics["reason"],
            "current_msm_high_volatility_probability_unavailable",
        )

    def test_regime_weighting_partially_pools_sparse_regime_evidence(self):
        records = self._regime_records(n=100)
        weights, diagnostics = _regime_aware_weights(
            records, ["A", "B"], "AFC",
            current_high_volatility_probability=0.90,
            as_of=datetime(2026, 1, 1, tzinfo=timezone.utc),
            pooling_strength=30.0,
        )
        self.assertEqual(diagnostics["status"], "applied")
        # Regime-local weights are blended with global weights; neither weight
        # may collapse to exactly zero under sparse regime information.
        self.assertGreater(weights["A"], 0.0)
        self.assertGreater(weights["B"], 0.0)
        self.assertGreater(
            diagnostics["high_regime"]["shrinkage_toward_regime_estimate"], 0.0
        )


    def test_regime_weighting_reports_global_fallback_when_both_regimes_are_sparse(self):
        records = self._regime_records(n=10)
        weights, diagnostics = _regime_aware_weights(
            records, ["A", "B"], "BMA",
            current_high_volatility_probability=0.85,
            as_of=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        global_weights = _historical_weights(
            records, ["A", "B"], "BMA",
            as_of=datetime(2025, 3, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(weights, global_weights)
        self.assertEqual(
            diagnostics["status"],
            "global_fallback_insufficient_regime_evidence",
        )
        self.assertTrue(diagnostics["high_regime"]["global_weights_used"])
        self.assertTrue(diagnostics["low_regime"]["global_weights_used"])


    def test_source_snapshot_persistence_records_macro_and_unverified_currency_lineage(self):
        class FakeIntelligenceStore:
            def __init__(self):
                self.snapshots = []

            def save_source_series_snapshot(self, snapshot):
                self.snapshots.append(snapshot)
                return True

        store = FakeIntelligenceStore()
        macro = {
            "FRED:CPIAUCSL": [
                {"observed_at": "2026-12-01T00:00:00+00:00", "value": 330.0}
            ],
        }
        currency = {
            "FX:EURGBP:latest_aligned_completed_bar": [
                {"observed_at": "2026-12-13T12:00:00+00:00", "value": 0.85}
            ],
        }
        providers = {
            "FX:EURGBP:latest_aligned_completed_bar": (
                "BiQuote; merged_live_and_archived_history; "
                "per_observation_upstream_lineage_unverified"
            )
        }
        result = _persist_source_series_snapshots(
            macro, currency, providers, intelligence_store=store
        )

        self.assertEqual(result["source_series_memory_status"], "persisted")
        self.assertEqual(result["macro_source_series_memory_status"], "persisted")
        self.assertEqual(result["currency_source_series_memory_status"], "persisted")
        self.assertEqual(len(result["source_series_snapshot_ids"]), 2)
        self.assertEqual(len(store.snapshots), 2)
        currency_snapshot = next(
            item for item in store.snapshots
            if item["series_id"].startswith("FX:")
        )
        self.assertIn("per_observation_upstream_lineage_unverified", currency_snapshot["provider"])

    def test_source_snapshot_persistence_reports_partial_family_failure(self):
        class FakeIntelligenceStore:
            def save_source_series_snapshot(self, snapshot):
                return snapshot["series_id"] != "FRED:BAD"

        result = _persist_source_series_snapshots(
            {
                "FRED:GOOD": [
                    {"observed_at": "2026-12-01T00:00:00+00:00", "value": 100.0}
                ],
                "FRED:BAD": [
                    {"observed_at": "2026-12-01T00:00:00+00:00", "value": 101.0}
                ],
            },
            {
                "FX:EURGBP:latest_aligned_completed_bar": [
                    {"observed_at": "2026-12-13T12:00:00+00:00", "value": 0.85}
                ],
            },
            {"FX:EURGBP:latest_aligned_completed_bar": "merged_lineage_unverified"},
            intelligence_store=FakeIntelligenceStore(),
        )
        self.assertEqual(result["macro_source_series_memory_status"], "partial")
        self.assertEqual(result["currency_source_series_memory_status"], "persisted")
        self.assertEqual(result["source_series_memory_status"], "partial")
        self.assertIn("FRED:BAD", result["source_series_errors"])

    def test_source_snapshot_persistence_reports_not_available_when_no_inputs_exist(self):
        result = _persist_source_series_snapshots({}, {}, {})
        self.assertEqual(result["source_series_memory_status"], "not_available")
        self.assertEqual(result["source_series_snapshot_ids"], [])
        self.assertEqual(result["macro_source_series_memory_status"], "not_available")
        self.assertEqual(result["currency_source_series_memory_status"], "not_available")


    def test_pinball_loss_is_asymmetric_and_measured_in_pips(self):
        self.assertAlmostEqual(
            _pinball_loss_pips(1.1010, 1.1000, 0.90),
            9.0,
            places=10,
        )
        self.assertAlmostEqual(
            _pinball_loss_pips(1.0990, 1.1000, 0.10),
            9.0,
            places=10,
        )

    def test_forecast_quantile_extraction_uses_issued_interval_endpoints(self):
        forecast = {
            "median": 1.1000,
            "interval_50": {"lower": 1.0990, "upper": 1.1010},
            "interval_90": {"lower": 1.0980, "upper": 1.1020},
        }
        self.assertEqual(
            _forecast_quantile_points(forecast),
            {
                "q05": 1.0980,
                "q25": 1.0990,
                "q50": 1.1000,
                "q75": 1.1010,
                "q95": 1.1020,
            },
        )


    def test_non_finite_distribution_parameters_are_unavailable_before_ensemble_weighting(self):
        forecasts = {
            "GOOD": {
                "status": "available", "median": 1.10,
                "variance_log_price": 0.0001, "diagnostics": {},
            },
            "BAD_MEDIAN": {
                "status": "available", "median": float("nan"),
                "variance_log_price": 0.0001, "diagnostics": {},
            },
            "BAD_VARIANCE": {
                "status": "available", "median": 1.11,
                "variance_log_price": float("inf"), "diagnostics": {},
            },
            "RECONSTRUCTED": {
                "status": "available", "median": 1.09,
                "variance_log_price": None,
                "interval_90": {"lower": 1.07, "upper": 1.12},
                "diagnostics": {},
            },
        }
        eligible = _eligible_ensemble_inputs(forecasts)

        self.assertEqual(set(eligible), {"GOOD", "RECONSTRUCTED"})
        self.assertEqual(forecasts["BAD_MEDIAN"]["status"], "unavailable")
        self.assertEqual(forecasts["BAD_MEDIAN"]["reason"], "non_finite_median")
        self.assertEqual(forecasts["BAD_VARIANCE"]["status"], "unavailable")
        self.assertEqual(
            forecasts["BAD_VARIANCE"]["reason"],
            "non_finite_variance_log_price",
        )
        self.assertEqual(
            forecasts["GOOD"]["diagnostics"]["distribution_validation"]["status"],
            "valid",
        )
        self.assertTrue(np.isfinite(eligible["RECONSTRUCTED"]["variance_log_price"]))

    def test_non_finite_diagnostics_are_null_and_field_names_are_recorded(self):
        record = {
            "payload": {
                "standalone_models": {
                    "MSM": {
                        "status": "unavailable",
                        "diagnostics": {
                            "optimizer": {
                                "objective": float("inf"),
                                "gradient_norm": np.float64(float("nan")),
                            }
                        },
                    }
                }
            }
        }
        cleaned, fields = _sanitize_non_finite_json(record)
        serialized = __import__("json").dumps(cleaned, allow_nan=False)

        self.assertIn("null", serialized)
        self.assertEqual(
            fields,
            [
                "record.payload.standalone_models.MSM.diagnostics.optimizer.objective",
                "record.payload.standalone_models.MSM.diagnostics.optimizer.gradient_norm",
            ],
        )


if __name__ == "__main__":
    unittest.main()
