import unittest

import numpy as np
import pandas as pd

from v6.forecast_products import evaluate_walk_forward_archive

from v6.walk_forward import (
    _distribution,
    generate_timestamped_path_archive,
    walk_forward_validation,
)


def make_frame(kind="ou", n=1400, seed=41):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = np.log(1.08)
    if kind == "ou":
        mu, phi, sigma = np.log(1.09), 0.94, 0.001
        for i in range(1, n):
            x[i] = mu + phi * (x[i - 1] - mu) + rng.normal(0, sigma)
    elif kind == "random_walk":
        for i in range(1, n):
            x[i] = x[i - 1] + rng.normal(0, 0.001)
    elif kind == "drift":
        for i in range(1, n):
            x[i] = x[i - 1] + 0.00008 + rng.normal(0, 0.001)
    elif kind == "break":
        for i in range(1, n):
            drift = 0.0005 if i > n // 2 else 0.0
            x[i] = x[i - 1] + drift + rng.normal(0, 0.001)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"close": np.exp(x)}, index=idx)


class WalkForwardValidationTests(unittest.TestCase):
    def test_walk_forward_compares_three_models_and_reports_denominators(self):
        result = walk_forward_validation(make_frame(), "H1", horizons=[1, 4], min_train=300)
        self.assertEqual(result["validation_method"], "expanding_window_walk_forward")
        for horizon in ("1", "4"):
            row = result["horizons"][horizon]
            self.assertGreater(row["origins_attempted"], 0)
            self.assertEqual(set(row["models"]), {"random_walk", "drift", "ou"})
            self.assertEqual(row["models"]["random_walk"]["n"], row["origins_attempted"])
            self.assertEqual(row["models"]["drift"]["n"], row["origins_attempted"])
            self.assertIn("ou_rejections", row)
            drift_comparison = row["drift_vs_random_walk_common_origins"]
            self.assertEqual(
                drift_comparison["drift"]["n"],
                drift_comparison["random_walk"]["n"],
            )
            self.assertIn("mae_skill", drift_comparison["drift"]["skill_vs_random_walk"])
            ou_comparison = row["ou_vs_random_walk_common_origins"]
            self.assertEqual(
                ou_comparison["ou"]["n"],
                ou_comparison["random_walk"]["n"],
            )
            self.assertIn("rmse_skill", ou_comparison["ou"]["skill_vs_random_walk"])
            self.assertGreaterEqual(row["models"]["random_walk"]["mae_pips"], 0)
            self.assertGreaterEqual(row["models"]["random_walk"]["coverage_90"], 0)
            self.assertLessEqual(row["models"]["random_walk"]["coverage_90"], 1)

    def test_timestamped_archive_is_point_in_time_and_scores_future_closes(self):
        frame = make_frame("random_walk", n=150, seed=19)
        # Supply valid high/low ranges around each close.
        frame["open"] = frame["close"].shift(1).fillna(frame["close"])
        frame["high"] = np.maximum(frame["open"], frame["close"]) + 0.0002
        frame["low"] = np.minimum(frame["open"], frame["close"]) - 0.0002
        result = generate_timestamped_path_archive(
            frame, "H1", horizon_bars=3, simulations=100,
            stride_bars=3, minimum_training_candles=120,
            max_origins=1, random_seed=9,
        )
        self.assertGreater(result["forecast_count"], 0)
        self.assertEqual(sum(result["selected_model_counts"].values()), result["forecast_count"])
        first = result["archive"][0]
        self.assertEqual(first["training_candle_count"], 120)
        origin = pd.Timestamp(first["forecast_origin"])
        self.assertGreater(pd.Timestamp(first["forecast_path"][0]["timestamp"]), origin)
        self.assertEqual(result["evaluation"]["horizon_unit"], "forecast_bars")
        self.assertGreater(result["evaluation"]["matched_forecast_points"], 0)
        self.assertIn("selected_trade_count", result["trade_evaluation"])
        self.assertIn("candidate_rejection_counts", result["trade_evaluation"])
        self.assertEqual(
            set(result["trade_evaluation"]["candidate_rejection_counts"]),
            {"BUY", "SELL"},
        )
        self.assertIn("direction_gate_pass_counts", result["trade_evaluation"])
        self.assertIn("sl_first_conservative_ambiguous", result["trade_evaluation"]["outcome_counts"])
        diagnostics = first["decision_diagnostics"]
        self.assertIn("terminal_probability_up", diagnostics)
        self.assertIn("recent_probability_next_bar_up", diagnostics)
        self.assertEqual(
            set(diagnostics["candidate_diagnostics"]),
            {"BUY", "SELL"},
        )
        self.assertTrue(all(
            "rejection_reasons" in item
            for item in diagnostics["candidate_diagnostics"].values()
        ))
        trade_metrics = result["trade_evaluation"]
        self.assertIn("configured_cost_performance", trade_metrics)
        self.assertIn("cost_sensitivity", trade_metrics)
        self.assertTrue(all(
            "total_net_pips_at_barrier" in item
            and "average_net_pips_per_resolved_trade" in item
            and "profit_factor_status" in item
            for item in trade_metrics["cost_sensitivity"]
        ))
        self.assertIn("does not re-run candidate selection", trade_metrics["cost_sensitivity_note"])

    def test_future_price_changes_do_not_change_first_origin_forecast(self):
        frame = make_frame("random_walk", n=150, seed=21)
        frame["open"] = frame["close"].shift(1).fillna(frame["close"])
        frame["high"] = np.maximum(frame["open"], frame["close"]) + 0.0002
        frame["low"] = np.minimum(frame["open"], frame["close"]) - 0.0002
        altered = frame.copy()
        altered.iloc[120:, altered.columns.get_loc("close")] *= 1.08
        altered.iloc[120:, altered.columns.get_loc("high")] *= 1.08
        altered.iloc[120:, altered.columns.get_loc("low")] *= 1.08
        kwargs = dict(
            timeframe="H1", horizon_bars=3, simulations=100,
            stride_bars=3, minimum_training_candles=120,
            max_origins=1, random_seed=13,
        )
        first = generate_timestamped_path_archive(frame, **kwargs)["archive"][0]
        second = generate_timestamped_path_archive(altered, **kwargs)["archive"][0]
        self.assertEqual(first["forecast_origin"], second["forecast_origin"])
        self.assertEqual(first["forecast_path"], second["forecast_path"])

    def test_random_walk_and_drift_baselines_are_always_evaluated(self):
        result = walk_forward_validation(make_frame("random_walk"), "H1", horizons=[1], min_train=300)
        models = result["horizons"]["1"]["models"]
        self.assertGreater(models["random_walk"]["n"], 0)
        self.assertGreater(models["drift"]["n"], 0)

    def test_ou_rejections_are_not_silently_counted_as_forecasts(self):
        result = walk_forward_validation(make_frame("random_walk"), "H1", horizons=[1], min_train=300)
        row = result["horizons"]["1"]
        self.assertEqual(row["models"]["ou"]["n"] + sum(row["ou_rejections"].values()), row["origins_attempted"])

    def test_training_distribution_uses_only_supplied_training_prefix(self):
        prefix = np.log(make_frame("ou", n=500)["close"].to_numpy())
        future_a = np.r_[prefix, np.log(1.2)]
        future_b = np.r_[prefix, np.log(0.9)]
        a = _distribution("random_walk", future_a[:500], 4)
        b = _distribution("random_walk", future_b[:500], 4)
        self.assertEqual(a, b)

    def test_structural_break_data_remains_evaluable_by_baselines(self):
        result = walk_forward_validation(make_frame("break"), "H1", horizons=[1, 4], min_train=300)
        for row in result["horizons"].values():
            self.assertGreater(row["models"]["random_walk"]["n"], 0)
            self.assertGreater(row["models"]["drift"]["n"], 0)


if __name__ == "__main__":
    unittest.main()


class SplitConformalArchiveTests(unittest.TestCase):
    def test_conformal_adjustment_uses_earlier_origins_and_scores_later_holdout(self):
        start=pd.Timestamp("2026-01-01T00:00:00Z")
        forecasts=[]
        actual_index=[]
        actual_values=[]
        for i in range(80):
            origin=start+pd.Timedelta(hours=i)
            target=origin+pd.Timedelta(hours=1)
            forecasts.append({
                "forecast_origin":origin.isoformat(),
                "reference_price":1.0,
                "forecast_path":[{
                    "timestamp":target.isoformat(),"median_price":1.001,
                    "lower_50":1.0005,"upper_50":1.0015,
                    "lower_90":1.0000,"upper_90":1.0010,
                    "probability_up":0.6,
                }],
                "baseline_probability_up":0.5,
                "baseline_probability_method":"origin_specific_training_prevalence_same_horizon",
            })
            actual_index.append(target)
            actual_values.append(1.002)
        actual=pd.Series(actual_values,index=pd.DatetimeIndex(actual_index))
        result=evaluate_walk_forward_archive(forecasts,actual)
        conformal=result["horizons"]["1"]["split_conformal_calibration"]["90"]
        self.assertEqual(conformal["status"],"chronological_holdout_evaluated")
        self.assertEqual(conformal["calibration_sample_count"],40)
        self.assertEqual(conformal["evaluation_sample_count"],40)
        self.assertEqual(conformal["raw_holdout_coverage"],0.0)
        self.assertEqual(conformal["conformal_holdout_coverage"],1.0)
        probability_baseline=result["horizons"]["1"]["probability_baseline"]
        self.assertGreater(probability_baseline["brier_skill_vs_training_prevalence"],0.0)
        self.assertEqual(probability_baseline["sample_count"],80)
