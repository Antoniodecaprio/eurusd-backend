import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from v6.macro_data_research import (
    MacroDataError,
    expanding_window_beat_evaluation,
    expanding_window_reaction_evaluation,
    load_official_yield_csv,
    payroll_changes_from_vintages,
)


class MacroDataResearchTests(unittest.TestCase):
    def test_yield_csv_uses_conservative_availability_lag(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "de_2y.csv"
            pd.DataFrame({
                "observation_date": ["2026-12-01", "2026-12-02"],
                "value": [2.1, 2.2],
            }).to_csv(path, index=False)
            result = load_official_yield_csv(
                path, series_name="DE_2Y", source_name="Bundesbank download",
                availability_lag_days=1,
            )
            self.assertEqual(
                result.loc[0, "available_at"],
                pd.Timestamp("2026-12-03T00:00:00Z"),
            )
            self.assertIn("date_only", result.loc[0, "availability_precision"])

    def test_yield_csv_rejects_missing_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            pd.DataFrame({"date": ["2026-12-01"], "yield": [2.1]}).to_csv(path, index=False)
            with self.assertRaises(MacroDataError):
                load_official_yield_csv(path, series_name="DE_2Y", source_name="source")

    def test_expanding_window_beat_evaluation_runs_prequentially(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(75, 2))
        p = 1/(1+np.exp(-(0.8*x[:, 0]-0.3*x[:, 1])))
        y = (rng.random(75) < p).astype(int)
        features = pd.DataFrame(x, columns=["a", "b"])
        result = expanding_window_beat_evaluation(
            features, y, minimum_training_rows=40, step=2,
            feature_names=["a", "b"],
        )
        self.assertEqual(result["predictions"], 18)
        self.assertIn("brier_skill_vs_base_rate", result)

    def test_expanding_window_reaction_evaluation_runs(self):
        rng = np.random.default_rng(321)
        x = rng.normal(size=(65, 2))
        y = 0.0003*x[:, 0]-0.0001*x[:, 1]+rng.normal(0, 0.0002, 65)
        features = pd.DataFrame(x, columns=["surprise", "yield_change"])
        result = expanding_window_reaction_evaluation(
            features, y, minimum_training_rows=40, step=2,
            feature_names=["surprise", "yield_change"],
        )
        self.assertEqual(result["predictions"], 13)
        self.assertIn("challenger_mae", result)

    def test_payroll_changes_use_same_vintage_for_both_months(self):
        vintages = pd.DataFrame({
            "observation_date": [
                "2026-01-01", "2026-02-01", "2026-01-01",
                "2026-02-01", "2026-03-01",
            ],
            "value": [100.0, 110.0, 102.0, 112.0, 120.0],
            "vintage_date": [
                "2026-02-01", "2026-02-01", "2026-03-01",
                "2026-03-01", "2026-03-01",
            ],
        })
        result = payroll_changes_from_vintages(vintages)
        feb_first = result[
            (result["observation_date"] == pd.Timestamp("2026-02-01T00:00:00Z"))
            & (result["available_at"] == pd.Timestamp("2026-02-02T00:00:00Z"))
        ]
        feb_revised = result[
            (result["observation_date"] == pd.Timestamp("2026-02-01T00:00:00Z"))
            & (result["available_at"] == pd.Timestamp("2026-03-02T00:00:00Z"))
        ]
        self.assertAlmostEqual(float(feb_first.iloc[0]["payroll_change_thousands"]), 10.0)
        self.assertAlmostEqual(float(feb_revised.iloc[0]["payroll_change_thousands"]), 10.0)
        self.assertEqual(
            feb_revised.iloc[0]["prior_observation_date"],
            pd.Timestamp("2026-01-01T00:00:00Z"),
        )


if __name__ == "__main__":
    unittest.main()
