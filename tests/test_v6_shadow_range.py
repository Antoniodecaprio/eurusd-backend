import math
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np

from scripts import run_shadow_range
from v6 import shadow_range as sr
from v6.chart_range import _market_open, calculate_likely_range


def candles(count=900):
    stamp = datetime(2026, 1, 5, tzinfo=timezone.utc)
    rng = np.random.default_rng(7)
    previous, output = 1.085, []
    while len(output) < count:
        if _market_open(stamp):
            close = previous + float(rng.normal(0, 0.0004))
            output.append({
                "time": stamp.isoformat(), "high": max(previous, close) + 0.0001,
                "low": min(previous, close) - 0.0001, "close": close, "is_complete": True,
            })
            previous = close
        stamp += timedelta(hours=1)
    return output


class ShadowRangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = candles()
        cls.predictions = sr.model_predictions(cls.rows, 10)

    def test_features_and_predictions_use_no_future_candles(self):
        changed = [dict(r) for r in self.rows]
        for row in changed[600:]:
            for key in ("high", "low", "close"):
                row[key] *= 1.01
        x1, _, _ = sr._features(self.rows)
        x2, _, _ = sr._features(changed)
        np.testing.assert_allclose(x1[:600], x2[:600])
        np.testing.assert_allclose(self.predictions[:600], sr.model_predictions(changed, 10)[:600])
        self.assertEqual(
            sr.model_band(self.rows, self.predictions, 10, 599),
            sr.model_band(changed, sr.model_predictions(changed, 10), 10, 599),
        )

    def test_target_is_next_h_log_realised_variance(self):
        _, returns, _ = sr._features(self.rows[:80])
        y = sr._labels(returns, 10)
        self.assertAlmostEqual(float(y[0]), math.log(float(np.sum(returns[1:11] ** 2))))
        self.assertTrue(np.isnan(y[-10]))

    def test_comparison_uses_the_chart_method_on_the_same_origins(self):
        result = sr.backtest(self.rows, self.predictions, 10, every=25)
        self.assertGreater(result["origins"], 5)
        self.assertIn("interval_score_90_pips", result["model"])
        self.assertIn("interval_score_90_pips", result["current"])
        with patch("v6.chart_range._news_context", side_effect=AssertionError("no calendar")):
            band = sr.current_band(self.rows, 24, len(self.rows) - 1)
        with patch("v6.chart_range._news_context", return_value={"status": "unknown"}):
            full = calculate_likely_range(self.rows[-sr.CURRENT_RANGE_WINDOW:], "H1")
        self.assertEqual(band["upper90"], full["terminal"]["upper90"])

    def test_stored_bands_are_scored_unchanged_and_gaps_stay_unscored(self):
        origin = 700
        record = {
            "origin_candle_open_utc": self.rows[origin]["time"], "horizon_bars": 10,
            "bands": {"model": {"lower50": 1.0, "upper50": 1.2, "lower90": 0.9, "upper90": 1.3}},
        }
        outcome = sr.settle(record, self.rows)
        self.assertEqual(outcome["actual_price"], self.rows[origin + 10]["close"])
        self.assertTrue(outcome["model"]["covered_90"])
        self.assertIsNone(sr.settle(record, self.rows[:origin + 5] + self.rows[origin + 6:]))

    def test_only_one_live_forecast_is_stored_and_none_from_a_stale_feed(self):
        posted = []

        def request(method, table, **kwargs):
            if method == "POST":
                posted.append((table, kwargs["json"]))
            return []

        last = datetime.fromisoformat(self.rows[-1]["time"])
        with patch.object(run_shadow_range, "_request", side_effect=request), \
             patch.object(run_shadow_range, "backtest", return_value={}) as backtest_mock:
            run_shadow_range.run_source("twelve_data", self.rows, now=last + timedelta(hours=1.5))
            self.assertEqual([t for t, _ in posted], ["shadow_range_forecasts"] * 2)
            self.assertEqual([call.kwargs["every"] for call in backtest_mock.call_args_list], [10, 24])
            self.assertTrue(all(r["origin_candle_open_utc"] == self.rows[-1]["time"] for _, r in posted))
            posted.clear()
            run_shadow_range.run_source("twelve_data", self.rows, now=last + timedelta(days=3))
            self.assertEqual(posted, [])

    def test_missing_trading_hour_invalidates_affected_training_and_calibration_targets(self):
        gapped = self.rows[:701] + self.rows[702:]
        valid = sr._valid_label_mask(gapped, 10)
        # This origin's next ten rows cross the missing expected H1 candle.
        self.assertFalse(valid[692])
        # After the gap, a complete ten-bar trading-hour window is valid.
        self.assertTrue(valid[705])
        _, returns, _ = sr._features(gapped)
        # The first close after the missing candle is not treated as a one-hour return.
        self.assertTrue(np.isnan(returns[701]))
        labels = sr._labels(returns, 10, valid)
        self.assertTrue(np.isnan(labels[692]))
        self.assertTrue(np.isfinite(labels[705]))
        # Missing close-to-close returns are skipped, not injected as zero shocks.
        self.assertTrue(np.isfinite(sr._features(gapped)[0][:, 4]).all())

    def test_source_with_no_eligible_candles_is_reported_unavailable(self):
        result = run_shadow_range.run_source("gbp_derived", [])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "no_forecast_eligible_completed_candles")

    def test_invalid_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            sr.model_predictions(self.rows, 12)


if __name__ == "__main__":
    unittest.main()
