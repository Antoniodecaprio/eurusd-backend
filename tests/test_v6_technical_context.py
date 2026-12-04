import unittest

import numpy as np
import pandas as pd

from v6.technical_context import TechnicalFeatureError, build_technical_context


class TechnicalContextTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        close = 1.08 + np.cumsum(rng.normal(0.00002, 0.00025, 320))
        spread = rng.uniform(0.00008, 0.00025, len(close))
        self.candles = pd.DataFrame(
            {
                "high": close + spread,
                "low": close - spread,
                "close": close,
                "open": close - rng.normal(0, 0.00005, len(close)),
                "volume": rng.integers(100, 1000, len(close)),
            },
            index=pd.date_range("2025-01-01", periods=len(close), freq="1h", tz="UTC"),
        )

    def test_returns_separate_trend_momentum_and_volatility_context(self):
        result = build_technical_context(self.candles)
        self.assertEqual(result["status"], "descriptive_only")
        self.assertIn(result["trend"]["state"], {
            "bullish_alignment", "bearish_alignment",
            "mixed_timeframe_alignment", "range_or_transition",
        })
        self.assertGreater(result["trend"]["ema_200"], 0)
        self.assertGreater(result["volatility"]["atr_14_pips"], 0)
        self.assertGreaterEqual(result["momentum"]["rsi_14"], 0)
        self.assertLessEqual(result["momentum"]["rsi_14"], 100)
        self.assertIn("reversal_risk_flags", result)

    def test_rejects_insufficient_history(self):
        with self.assertRaises(TechnicalFeatureError):
            build_technical_context(self.candles.iloc[:40])

    def test_does_not_return_directional_probability(self):
        result = build_technical_context(self.candles)
        self.assertNotIn("probability_up", result)
        self.assertNotIn("signal", result)


if __name__ == "__main__":
    unittest.main()
