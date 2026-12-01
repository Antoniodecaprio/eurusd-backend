import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from v6.walk_forward import walk_forward_msm_validation


def make_prices(n=760, seed=19):
    rng = np.random.default_rng(seed)
    returns = np.zeros(n)
    state = 0
    for i in range(1, n):
        if rng.random() < 0.025:
            state = 1 - state
        sigma = 0.0006 if state == 0 else 0.0017
        returns[i] = rng.normal(0.0, sigma)
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"close": 1.08 * np.exp(np.cumsum(returns))}, index=idx)


def fake_msm(train_prices, horizon_bars, **kwargs):
    # Deterministic forecast built only from the training prefix.
    spot = float(train_prices[-1])
    return {
        "status": "available",
        "median": spot * 1.0001,
        "interval_50": {"lower": spot * 0.995, "upper": spot * 1.005},
        "interval_90": {"lower": spot * 0.990, "upper": spot * 1.010},
        "probability_up": 0.53,
        "diagnostics": {"converged": True, "states": []},
    }


class MsmWalkForwardTests(unittest.TestCase):
    @patch("v6.walk_forward.fit_msm", side_effect=fake_msm)
    def test_scores_msm_and_random_walk_on_identical_origins(self, _mock):
        result = walk_forward_msm_validation(
            make_prices(), horizons=[4], min_train=300, max_origins=20
        )
        row = result["horizons"]["4"]
        self.assertEqual(row["common_successful_origins"], row["origins_attempted"])
        self.assertEqual(row["msm"]["n"], row["random_walk_same_origins"]["n"])
        self.assertIn("brier_score_up", row["msm"])
        self.assertIn("directional_accuracy_when_decisive", row["msm"])
        self.assertIn("coverage_50", row["msm"])
        self.assertIn("coverage_90", row["msm"])
        self.assertTrue(row["chronological_stability"])

    @patch("v6.walk_forward.fit_msm", side_effect=ValueError("msm_no_stable_converged_two_state_solution"))
    def test_failed_msm_origins_are_counted_not_imputed(self, _mock):
        result = walk_forward_msm_validation(
            make_prices(), horizons=[4], min_train=300, max_origins=12
        )
        row = result["horizons"]["4"]
        self.assertEqual(row["common_successful_origins"], 0)
        self.assertEqual(row["msm"]["n"], 0)
        self.assertEqual(row["random_walk_same_origins"]["n"], 0)
        self.assertEqual(
            sum(row["msm_rejections"].values()), row["origins_attempted"]
        )

    def test_rejects_invalid_prices_and_duplicate_timestamps(self):
        frame = make_prices()
        frame.index = [frame.index[0]] * len(frame)
        with self.assertRaisesRegex(ValueError, "timestamps_must_be_unique"):
            walk_forward_msm_validation(frame, min_train=300)


if __name__ == "__main__":
    unittest.main()
