import unittest
import numpy as np
import pandas as pd

from v6.next_day_edge import (
    atr_from_ohlc, volatility_barriers, classify_ohlc_first_touch,
    attach_yield_spread, score_strategy_forecasts,
)


class NextDayEdgeTests(unittest.TestCase):
    def test_atr_and_bounded_volatility_barriers(self):
        idx = pd.date_range("2025-01-01", periods=30, freq="h")
        frame = pd.DataFrame({
            "high": np.full(30, 1.1020),
            "low": np.full(30, 1.0980),
            "close": np.full(30, 1.1000),
        }, index=idx)
        atr = atr_from_ohlc(frame, period=5)
        self.assertTrue(np.isfinite(atr.iloc[-1]))
        barriers = volatility_barriers(1.1, 0.001, atr_multiple=1.0,
                                       min_pips=20, max_pips=250)
        self.assertAlmostEqual(barriers["distance_pips"], 10.0 if False else 20.0)
        self.assertGreater(barriers["upper"], 1.1)
        self.assertLess(barriers["lower"], 1.1)

    def test_ohlc_same_candle_dual_touch_is_ambiguous(self):
        future = pd.DataFrame({"high":[1.1020], "low":[1.0980]})
        result = classify_ohlc_first_touch(
            future, reference_price=1.1, upper=1.101, lower=1.099
        )
        self.assertEqual(result["outcome"], "ambiguous")

    def test_ohlc_first_touch_order_across_bars(self):
        future = pd.DataFrame({
            "high":[1.1005, 1.1012], "low":[1.0995, 1.1000]
        })
        result = classify_ohlc_first_touch(
            future, reference_price=1.1, upper=1.101, lower=1.099
        )
        self.assertEqual(result["outcome"], "buy")
        self.assertEqual(result["bars_to_event"], 2)

    def test_yield_merge_never_uses_future_observation(self):
        idx = pd.date_range("2025-01-01", periods=3, freq="D")
        prices = pd.DataFrame({"close":[1.1,1.101,1.102]}, index=idx)
        us = pd.Series([4.0,4.2], index=[idx[0],idx[2]])
        de = pd.Series([2.0,2.1], index=[idx[0],idx[2]])
        merged = attach_yield_spread(prices, us, de, max_staleness="2D")
        self.assertAlmostEqual(merged.iloc[0]["us_de_2y_spread"], 2.0)
        self.assertAlmostEqual(merged.iloc[1]["us_de_2y_spread"], 2.0)
        self.assertAlmostEqual(merged.iloc[2]["us_de_2y_spread"], 2.1)

    def test_strategy_scoring_and_skill(self):
        rows = [
            {"probability_up":0.8,"actual_up":1},
            {"probability_up":0.2,"actual_up":0},
            {"probability_up":0.7,"actual_up":1},
            {"probability_up":0.3,"actual_up":0},
        ]
        score = score_strategy_forecasts(rows)
        self.assertEqual(score["n"], 4)
        self.assertEqual(score["directional_accuracy"], 1.0)
        self.assertGreater(score["brier_skill_score"], 0)
        self.assertEqual(score["status"], "provisional")


if __name__ == "__main__":
    unittest.main()
