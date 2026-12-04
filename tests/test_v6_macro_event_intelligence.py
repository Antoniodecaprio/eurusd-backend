import unittest

import numpy as np
import pandas as pd

from v6.macro_event_intelligence import (
    MacroEventError,
    build_indicator_features,
    fit_beat_probability_model,
    fit_market_reaction_model,
    predict_beat_probability,
    predict_market_reaction,
    probability_scores,
)


class MacroEventIntelligenceTests(unittest.TestCase):
    def test_future_indicator_observations_are_excluded(self):
        origin = pd.Timestamp("2026-12-04T10:00:00Z")
        frame = pd.DataFrame({
            "indicator": ["claims", "ISM", "future"],
            "actual": [190000, 54.2, 1],
            "consensus": [200000, 52.3, 0],
            "prior": [203000, 52.4, 0],
            "forecast_error_std": [10000, 2.0, 1],
            "available_at": [
                "2026-12-03T12:00:00Z",
                "2026-12-01T15:00:00Z",
                "2026-12-04T13:30:00Z",
            ],
        })
        result = build_indicator_features(frame, forecast_origin=origin)
        self.assertEqual(set(result["indicator"]), {"claims", "ISM"})
        self.assertTrue((result["freshness_weight"] <= 1).all())

    def test_logistic_model_returns_bounded_probability(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(120, 2))
        p = 1/(1+np.exp(-(1.2*x[:, 0]-0.7*x[:, 1])))
        y = (rng.random(120) < p).astype(int)
        frame = pd.DataFrame(x, columns=["claims_surprise", "ism_surprise"])
        model = fit_beat_probability_model(frame, y, max_iter=1000)
        result = predict_beat_probability(model, frame.tail(1))
        self.assertGreaterEqual(result["probability_beat"], 0)
        self.assertLessEqual(result["probability_beat"], 1)
        self.assertEqual(result["training_rows"], 120)

    def test_market_reaction_model_predicts_finite_return(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(60, 2))
        y = 0.0004*x[:, 0]-0.0002*x[:, 1]+rng.normal(0, 0.0001, 60)
        frame = pd.DataFrame(x, columns=["nfp_surprise", "yield_change"])
        model = fit_market_reaction_model(frame, y)
        result = predict_market_reaction(model, frame.tail(1))
        self.assertTrue(np.isfinite(result["predicted_forward_return"]))

    def test_insufficient_history_is_rejected(self):
        frame = pd.DataFrame({"x": np.arange(10, dtype=float)})
        with self.assertRaises(MacroEventError):
            fit_beat_probability_model(frame, np.array([0, 1]*5))

    def test_probability_scores(self):
        result = probability_scores(np.array([0.8, 0.2]), np.array([1, 0]))
        self.assertAlmostEqual(result["brier_score"], 0.04)
        self.assertEqual(result["n"], 2)


if __name__ == "__main__":
    unittest.main()
