import unittest
import numpy as np
import pandas as pd

from v6.currency_intelligence import (
    build_currency_features, _robust_cross_section, _parse_biquote,
    CurrencyIntelligenceError, _model_factories, CURRENCY_VALIDATION_ORIGIN_BUDGET,
    CURRENCY_MODEL_FIT_PROFILE, fit_currency_derived_forecast,
    _latest_aligned_pair_source_observations,
)


class CurrencyIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2025-01-01", periods=900, freq="h", tz="UTC")
        rng = np.random.default_rng(17)
        self.candles = pd.DataFrame(
            {"close": 1.08 * np.exp(np.cumsum(rng.normal(0, 0.0005, len(self.index))))},
            index=self.index,
        )
        self.histories = {}
        for pair in ("EURGBP", "EURJPY", "EURCHF", "EURAUD",
                     "USDJPY", "USDCHF", "USDCAD", "GBPUSD", "AUDUSD"):
            returns = rng.normal(0, 0.0004, len(self.index))
            self.histories[pair] = pd.Series(
                1.2 * np.exp(np.cumsum(returns)), index=self.index, name=pair
            )

    def test_currency_ensemble_uses_bounded_cpu_profile(self):
        factories = _model_factories()
        extra_trees = factories["extra_trees"]()
        gradient_boosting = factories["hist_gradient_boosting"]()
        self.assertEqual(extra_trees.n_estimators, 60)
        self.assertEqual(extra_trees.n_jobs, 1)
        self.assertEqual(gradient_boosting.max_iter, 50)
        self.assertEqual(CURRENCY_VALIDATION_ORIGIN_BUDGET, 4)
        self.assertEqual(CURRENCY_MODEL_FIT_PROFILE, "bounded_cpu_four_origin_v2")

    def test_currency_model_honours_pre_set_cancellation(self):
        from threading import Event
        cancel = Event()
        cancel.set()
        result = fit_currency_derived_forecast(self.candles, 72, "H1", cancel_event=cancel)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "currency_model_cancelled_after_timeout")

    def test_builds_synchronized_currency_strength_features(self):
        features, metadata = build_currency_features(self.candles, self.histories)
        self.assertEqual(features.index[-1], self.index[-1])
        self.assertIn("relative_strength_return", features)
        self.assertEqual(metadata["pair_count"], 9)
        self.assertNotIn("EURUSD", metadata["eur_pairs_used"] + metadata["usd_pairs_used"])
        self.assertTrue(np.isfinite(features.to_numpy()).all())

    def test_missing_cross_pair_timestamp_is_not_forward_filled(self):
        for pair in ("EURGBP", "EURJPY", "EURCHF"):
            self.histories[pair] = self.histories[pair].drop(self.index[-1])
        with self.assertRaises(CurrencyIntelligenceError):
            build_currency_features(self.candles, self.histories)

    def test_requires_minimum_currency_basket_coverage(self):
        reduced = {"EURGBP": self.histories["EURGBP"], "USDJPY": self.histories["USDJPY"]}
        with self.assertRaises(CurrencyIntelligenceError):
            build_currency_features(self.candles, reduced)

    def test_robust_cross_section_reports_missing_coverage(self):
        matrix = pd.DataFrame({"a": [0.1, np.nan], "b": [0.2, np.nan]})
        strength, dispersion, breadth = _robust_cross_section(matrix, 2)
        self.assertAlmostEqual(strength.iloc[0], 0.15)
        self.assertTrue(np.isnan(strength.iloc[1]))
        self.assertTrue(np.isnan(breadth.iloc[1]))

    def test_biquote_epoch_milliseconds_are_parsed(self):
        start = 1735689600000
        payload = {"bars": [
            {"openTime": start + i * 3600000, "close": str(1.08 + i * 0.00001), "isOpen": False}
            for i in range(120)
        ]}
        parsed = _parse_biquote("EURGBP", payload)
        self.assertEqual(parsed.index[0], pd.Timestamp("2025-01-01T00:00:00Z"))
        self.assertEqual(len(parsed), 120)


    def test_latest_pair_source_snapshot_requires_exact_primary_candle_timestamp(self):
        origin = self.index[-1]
        histories = {
            "EURGBP": pd.Series([0.85, 0.851], index=[self.index[-2], origin]),
            "USDJPY": pd.Series([149.1], index=[origin + pd.Timedelta(hours=1)]),
            "EURJPY": pd.Series([162.2], index=[origin.tz_localize(None)]),
        }
        observations, providers = _latest_aligned_pair_source_observations(
            histories,
            origin,
            {
                "EURGBP": {
                    "provider": "BiQuote",
                    "provider_family": "biquote",
                    "independence_status": "unverified",
                },
                "USDJPY": {"provider": "Twelve Data"},
                "EURJPY": {"provider": "Twelve Data"},
            },
        )

        self.assertEqual(
            set(observations),
            {
                "FX:EURGBP:latest_aligned_completed_bar",
                "FX:EURJPY:latest_aligned_completed_bar",
            },
        )
        self.assertEqual(
            observations["FX:EURGBP:latest_aligned_completed_bar"][0]["value"],
            0.851,
        )
        self.assertEqual(
            observations["FX:EURJPY:latest_aligned_completed_bar"][0]["observed_at"],
            origin.isoformat(),
        )
        self.assertIn(
            "per_observation_upstream_lineage_unverified",
            providers["FX:EURGBP:latest_aligned_completed_bar"],
        )

    def test_latest_pair_source_snapshot_does_not_claim_independent_provider_for_archive_only_pair(self):
        origin = self.index[-1]
        histories = {
            "EURGBP": pd.Series([0.85], index=[origin]),
        }
        observations, providers = _latest_aligned_pair_source_observations(
            histories, origin, {}
        )
        self.assertIn("FX:EURGBP:latest_aligned_completed_bar", observations)
        self.assertIn("unknown", providers["FX:EURGBP:latest_aligned_completed_bar"])
        self.assertIn(
            "per_observation_upstream_lineage_unverified",
            providers["FX:EURGBP:latest_aligned_completed_bar"],
        )


if __name__ == "__main__":
    unittest.main()
