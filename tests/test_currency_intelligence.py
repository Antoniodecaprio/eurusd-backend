import unittest
import numpy as np
import pandas as pd

from v6.currency_intelligence import (
    build_currency_features, _robust_cross_section, _parse_biquote,
    CurrencyIntelligenceError,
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


if __name__ == "__main__":
    unittest.main()
