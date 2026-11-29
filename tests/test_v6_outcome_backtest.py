import unittest
import numpy as np
import pandas as pd

from v6.outcome_backtest import _actual_event, _score, walk_forward_outcome_validation


class OutcomeBacktestTests(unittest.TestCase):
    def test_close_first_touch_event_labels(self):
        self.assertEqual(_actual_event(np.array([1.1012, 1.0990]), 1.1000, 1.1010, 1.0990), "buy")
        self.assertEqual(_actual_event(np.array([1.0988, 1.1000]), 1.1000, 1.1010, 1.0990), "sell")
        self.assertEqual(_actual_event(np.array([1.1002, 1.1005]), 1.1000, 1.1010, 1.0990), "hold")

    def test_multiclass_score_and_bins(self):
        rows = [
            {"actual":"buy","probabilities":{"buy":0.7,"sell":0.2,"hold":0.1}},
            {"actual":"sell","probabilities":{"buy":0.2,"sell":0.7,"hold":0.1}},
            {"actual":"hold","probabilities":{"buy":0.1,"sell":0.2,"hold":0.7}},
        ]
        score = _score(rows)
        self.assertEqual(score["n"], 3)
        self.assertGreaterEqual(score["multiclass_brier_score"], 0)
        self.assertGreater(score["multiclass_log_loss"], 0)
        self.assertEqual(set(score["observed_frequency"]), {"buy","sell","hold"})

    def test_walk_forward_returns_scoring_structure(self):
        rng = np.random.default_rng(12)
        n = 1200
        returns = rng.normal(0, 0.0007, n)
        prices = 1.10 * np.exp(np.cumsum(returns))
        frame = pd.DataFrame({"close":prices}, index=pd.date_range("2024-01-01", periods=n, freq="h"))
        result = walk_forward_outcome_validation(frame,"H1",horizon_bars=12,min_train=300,
                                               max_origins=25,simulations=1000,seed=3)
        self.assertEqual(result["method"],"expanding_window_first_passage_walk_forward_close_only")
        self.assertIn("scoring",result)
        self.assertIn("historical_frequency_baseline",result)
        self.assertIn("model_rejections",result)


if __name__ == "__main__":
    unittest.main()
