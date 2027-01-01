import math
import unittest
from datetime import datetime, timedelta, timezone

import numpy as np

from v6.shadow_range import _features, _labels, walk_forward_shadow


def candles(count=760):
    start = datetime(2026, 1, 5, tzinfo=timezone.utc)
    output = []
    previous = 1.085
    for i in range(count):
        stamp = start + timedelta(hours=i)
        change = 0.00010 * math.sin(i / 6.0) + 0.00004 * math.cos(i / 17.0)
        close = previous + change
        high = max(previous, close) + 0.00005 + 0.00001 * (i % 3)
        low = min(previous, close) - 0.00005 - 0.00001 * (i % 4)
        output.append({
            "time": stamp.isoformat(),
            "open": previous,
            "high": high,
            "low": low,
            "close": close,
            "is_complete": True,
        })
        previous = close
    return output


class ShadowRangeTests(unittest.TestCase):
    def test_features_are_causal_and_have_requested_inputs(self):
        rows = candles(320)
        x1, _, _ = _features(rows)
        changed = [dict(row) for row in rows]
        for row in changed[180:]:
            row["high"] *= 1.01
            row["low"] *= 0.99
            row["close"] *= 1.005
        x2, _, _ = _features(changed)
        self.assertEqual(x1.shape[1], 9)
        np.testing.assert_allclose(x1[:180], x2[:180])
        self.assertTrue(np.isfinite(x1).all())

    def test_target_is_next_h_log_realised_variance(self):
        rows = candles(80)
        _, returns, _ = _features(rows)
        y = _labels(returns, 10)
        expected = math.log(float(np.sum(returns[1:11] ** 2)))
        self.assertAlmostEqual(float(y[0]), expected)
        self.assertTrue(np.isnan(y[-10]))

    def test_walk_forward_has_h_bar_embargo_and_compares_current_range(self):
        rows = candles()
        for horizon in (10, 24):
            result = walk_forward_shadow(rows, horizon, min_train=180, train_window=400)
            self.assertIn(result["status"], {"available", "calibrating"})
            self.assertEqual(result["training_embargo_bars"], horizon)
            self.assertTrue(result["shadow_only"])
            self.assertFalse(result["changes_user_visible_output"])
            self.assertEqual(result["evaluation"]["comparison"]["same_origins"], True)
            self.assertGreater(len(result["vintages"]), 100)
            latest = result["vintages"][-1]
            self.assertEqual(latest["horizon_bars"], horizon)
            self.assertEqual(latest["origin_index"], len(rows) - 1)
            self.assertIn("baseline_predicted_log_variance", latest)

    def test_calibration_bands_are_absent_until_past_oos_errors_exist(self):
        result = walk_forward_shadow(candles(480), 10, min_train=180, train_window=300)
        first = result["vintages"][0]
        self.assertIsNone(first["lower50_log_variance"])
        calibrated = [r for r in result["vintages"] if r["lower50_log_variance"] is not None]
        self.assertTrue(calibrated)
        self.assertGreaterEqual(calibrated[0]["calibration_count"], 30)

    def test_invalid_horizon_is_rejected(self):
        with self.assertRaises(ValueError):
            walk_forward_shadow(candles(300), 12)


if __name__ == "__main__":
    unittest.main()
