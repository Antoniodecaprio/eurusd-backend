import unittest

import numpy as np
import pandas as pd

from v6.forecast_products import (
    DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY,
    ForecastProductError,
    derive_trade_plan,
    evaluate_walk_forward_archive,
    score_timestamped_forecast,
    score_ohlc_barrier_outcome,
    simulate_ohlc_excursions,
    summarise_simulated_paths,
)


class ForecastProductsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.timestamps = pd.date_range("2026-12-04T10:00:00Z", periods=4, freq="1h").tolist()
        increments = rng.normal(0.00008, 0.00012, size=(500, 4))
        self.paths = 1.08 * np.exp(np.cumsum(increments, axis=1))

    def test_empirical_path_has_quantile_bands_and_probabilities(self):
        result = summarise_simulated_paths(
            self.paths, timestamps=self.timestamps, reference_price=1.08
        )
        self.assertEqual(len(result["path"]), 4)
        row = result["path"][0]
        self.assertLess(row["lower_50"], row["median_price"])
        self.assertLess(row["lower_90"], row["lower_50"])
        self.assertGreater(row["upper_90"], row["upper_50"])
        self.assertGreaterEqual(row["probability_up"], 0)
        self.assertLessEqual(row["probability_up"], 1)

    def test_vectorized_path_summary_matches_columnwise_reference(self):
        rng = np.random.default_rng(20261220)
        paths = 1.08 * np.exp(np.cumsum(
            rng.normal(0.00001, 0.00015, size=(2500, 12)), axis=1
        ))
        timestamps = pd.date_range(
            "2026-12-10T00:00:00Z", periods=12, freq="1h"
        ).tolist()
        result = summarise_simulated_paths(
            paths, timestamps=timestamps, reference_price=1.08
        )
        for column, row in enumerate(result["path"]):
            prices = paths[:, column]
            self.assertEqual(row["median_price"], float(np.quantile(prices, 0.5)))
            self.assertEqual(row["mean_price"], float(np.mean(prices)))
            self.assertEqual(row["probability_up"], float(np.mean(prices > 1.08)))
            self.assertEqual(row["probability_down"], float(np.mean(prices < 1.08)))
            for level in (0.50, 0.90):
                tail = (1.0 - level) / 2.0
                self.assertEqual(
                    row[f"lower_{int(level * 100)}"],
                    float(np.quantile(prices, tail)),
                )
                self.assertEqual(
                    row[f"upper_{int(level * 100)}"],
                    float(np.quantile(prices, 1.0 - tail)),
                )

    def test_trade_plan_uses_first_touch_and_costs(self):
        result = derive_trade_plan(
            self.paths, timestamps=self.timestamps, reference_price=1.08,
            direction="BUY", entry_price=1.08, stop_pips=8, target_pips=12,
            round_trip_cost_pips=1.0,
            minimum_tp_before_sl_probability=0.01,
            minimum_net_reward_risk=0.1,
        )
        self.assertIn(result["status"], {"candidate", "no_trade"})
        self.assertAlmostEqual(
            result["probability_tp_before_sl"] + result["probability_sl_before_tp"]
            + result["probability_ambiguous"] + result["probability_unresolved"], 1.0
        )
        self.assertAlmostEqual(result["net_reward_risk"], 11/9)

    def test_default_trade_threshold_is_55_percent_and_boundary_is_inclusive(self):
        self.assertEqual(DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY, 0.55)
        paths = np.full((100, 1), 1.0805)
        highs = np.full((100, 1), 1.0808)
        lows = np.full((100, 1), 1.0790)
        highs[:55] = 1.0816
        lows[:55] = 1.0800
        arguments = dict(
            paths=paths,
            timestamps=["2026-12-04T11:00:00Z"],
            reference_price=1.08,
            direction="BUY",
            entry_price=1.08,
            stop_pips=8,
            target_pips=15,
            round_trip_cost_pips=1.0,
            high_paths=highs,
            low_paths=lows,
        )
        result = derive_trade_plan(**arguments)
        self.assertAlmostEqual(result["probability_tp_before_sl"], 0.55)
        self.assertEqual(result["decision_rule"]["minimum_tp_before_sl_probability"], 0.55)
        self.assertEqual(result["status"], "candidate")

        stricter = derive_trade_plan(
            **arguments, minimum_tp_before_sl_probability=0.56,
        )
        self.assertEqual(stricter["status"], "no_trade")

    def test_ohlc_excursion_simulation_produces_ordered_ranges(self):
        rng = np.random.default_rng(19)
        close = 1.08 * np.exp(np.cumsum(rng.normal(0, 0.00008, 320)))
        open_ = np.r_[close[0], close[:-1]]
        wick_up = rng.uniform(0.0, 0.00008, len(close))
        wick_down = rng.uniform(0.0, 0.00008, len(close))
        candles = pd.DataFrame({
            "open": open_, "high": np.maximum(open_, close) + wick_up,
            "low": np.minimum(open_, close) - wick_down, "close": close,
        }, index=pd.date_range("2026-01-01", periods=len(close), freq="1h", tz="UTC"))
        high, low = simulate_ohlc_excursions(
            self.paths, candles, reference_price=1.08, seed=8
        )
        self.assertEqual(high.shape, self.paths.shape)
        self.assertEqual(low.shape, self.paths.shape)
        high_again, low_again = simulate_ohlc_excursions(
            self.paths, candles, reference_price=1.08, seed=8
        )
        np.testing.assert_allclose(high, high_again)
        np.testing.assert_allclose(low, low_again)
        previous = np.column_stack([np.full(500, 1.08), self.paths[:, :-1]])
        self.assertTrue((high >= np.maximum(self.paths, previous)).all())
        self.assertTrue((low <= np.minimum(self.paths, previous)).all())

    def test_ohlc_trade_plan_uses_candle_range_and_marks_double_touch(self):
        paths = np.full((100, 1), 1.0801)
        highs = np.full((100, 1), 1.0820)
        lows = np.full((100, 1), 1.0780)
        result = derive_trade_plan(
            paths, timestamps=["2026-12-04T11:00:00Z"], reference_price=1.08,
            direction="BUY", entry_price=1.08, stop_pips=10, target_pips=10,
            high_paths=highs, low_paths=lows,
            minimum_tp_before_sl_probability=0.01, minimum_net_reward_risk=0.1,
        )
        self.assertEqual(result["probability_ambiguous"], 1.0)
        self.assertEqual(result["probability_tp_before_sl"], 0.0)
        self.assertEqual(result["outcome_method"], "empirical_atr_normalised_simulated_ohlc_ranges")

    def test_first_sampled_stop_touch_is_not_counted_as_tp(self):
        paths = np.full((100, 1), 1.078)
        result = derive_trade_plan(
            paths, timestamps=["2026-12-04T11:00:00Z"], reference_price=1.08,
            direction="BUY", entry_price=1.08, stop_pips=10, target_pips=10,
            minimum_tp_before_sl_probability=0.01, minimum_net_reward_risk=0.1,
        )
        self.assertEqual(result["probability_sl_before_tp"], 1.0)
        self.assertEqual(result["probability_tp_before_sl"], 0.0)

    def test_forecast_scoring_matches_only_exact_timestamps(self):
        forecast = [{
            "timestamp": self.timestamps[0].isoformat(),
            "median_price": 1.081, "lower_50": 1.0805, "upper_50": 1.0815,
            "lower_90": 1.080, "upper_90": 1.082, "probability_up": 0.8,
        }]
        actual = pd.Series([1.0812], index=[self.timestamps[0]])
        result = score_timestamped_forecast(forecast, actual, reference_price=1.08)
        self.assertEqual(result["matched_timestamps"], 1)
        self.assertAlmostEqual(result["mae_pips"], 2.0)
        self.assertEqual(result["interval_90_coverage"], 1.0)
        self.assertAlmostEqual(result["probability_scoring"]["brier_score"], 0.04)
        self.assertEqual(result["probability_scoring"]["sample_count"], 1)
        self.assertAlmostEqual(result["probability_scoring"]["log_loss"], -np.log(0.8))

    def test_ohlc_barrier_scoring_marks_same_candle_double_touch_ambiguous(self):
        index = pd.date_range("2026-12-04T11:00:00Z", periods=2, freq="1h")
        candles = pd.DataFrame(
            {"high": [1.0820, 1.0830], "low": [1.0780, 1.0810]},
            index=index,
        )
        result = score_ohlc_barrier_outcome(
            candles, entry_timestamp="2026-12-04T10:00:00Z",
            direction="BUY", entry_price=1.0800, stop_pips=10, target_pips=10,
        )
        self.assertEqual(result["outcome"], "sl_first_conservative_ambiguous")
        self.assertEqual(result["ambiguous_candles"], 1)
        self.assertEqual(result["candles_examined"], 1)
        self.assertEqual(result["probability_interpretation"], "single_realised_setup_outcome_not_a_probability")

    def test_ohlc_barrier_scoring_can_include_candle_open_at_entry_time(self):
        index = pd.date_range("2026-12-04T10:00:00Z", periods=2, freq="1h")
        candles = pd.DataFrame(
            {"high": [1.0820, 1.0830], "low": [1.0780, 1.0810]},
            index=index,
        )
        result = score_ohlc_barrier_outcome(
            candles, entry_timestamp="2026-12-04T10:00:00Z",
            direction="BUY", entry_price=1.0800, stop_pips=10, target_pips=10,
            include_entry_timestamp_candle=True,
        )
        self.assertEqual(result["outcome"], "sl_first_conservative_ambiguous")
        self.assertTrue(result["entry_timestamp_candle_included"])

    def test_ohlc_barrier_scoring_ignores_entry_candle(self):
        index = pd.date_range("2026-12-04T10:00:00Z", periods=2, freq="1h")
        candles = pd.DataFrame(
            {"high": [1.0830, 1.0808], "low": [1.0770, 1.0805]},
            index=index,
        )
        result = score_ohlc_barrier_outcome(
            candles, entry_timestamp="2026-12-04T10:00:00Z",
            direction="BUY", entry_price=1.0800, stop_pips=10, target_pips=10,
        )
        self.assertEqual(result["outcome"], "unresolved")
        self.assertEqual(result["candles_examined"], 1)

    def test_walk_forward_archive_scores_by_forecast_lead_and_naive_baseline(self):
        origin1 = pd.Timestamp("2026-12-04T10:00:00Z")
        origin2 = pd.Timestamp("2026-12-04T11:00:00Z")
        actual = pd.Series(
            [1.0810, 1.0820, 1.0830],
            index=pd.to_datetime([
                "2026-12-04T11:00:00Z",
                "2026-12-04T12:00:00Z",
                "2026-12-04T13:00:00Z",
            ]),
        )
        forecasts = [
            {
                "forecast_origin": origin1.isoformat(),
                "reference_price": 1.0800,
                "forecast_path": [
                    {"timestamp": "2026-12-04T11:00:00Z", "median_price": 1.0808, "probability_up": 0.8},
                    {"timestamp": "2026-12-04T12:00:00Z", "median_price": 1.0818, "probability_up": 0.8},
                ],
            },
            {
                "forecast_origin": origin2.isoformat(),
                "reference_price": 1.0810,
                "forecast_path": [
                    {"timestamp": "2026-12-04T12:00:00Z", "median_price": 1.0818, "probability_up": 0.8},
                    {"timestamp": "2026-12-04T13:00:00Z", "median_price": 1.0828, "probability_up": 0.8},
                ],
            },
        ]
        result = evaluate_walk_forward_archive(forecasts, actual)
        self.assertEqual(result["forecasts_with_at_least_one_match"], 2)
        self.assertEqual(result["horizons"]["1"]["sample_count"], 2)
        self.assertEqual(result["horizons"]["2"]["sample_count"], 2)
        self.assertGreater(result["horizons"]["1"]["mae_skill_vs_random_walk"], 0)
        self.assertAlmostEqual(result["horizons"]["1"]["brier_score"], 0.04)

    def test_walk_forward_archive_rejects_forecast_points_at_or_before_origin(self):
        actual = pd.Series([1.081], index=pd.to_datetime(["2026-12-04T10:00:00Z"]))
        forecasts = [{
            "forecast_origin": "2026-12-04T10:00:00Z",
            "reference_price": 1.08,
            "forecast_path": [{"timestamp": "2026-12-04T10:00:00Z", "median_price": 1.081}],
        }]
        with self.assertRaises(ForecastProductError):
            evaluate_walk_forward_archive(forecasts, actual)

    def test_invalid_path_shape_rejected(self):
        with self.assertRaises(ForecastProductError):
            summarise_simulated_paths(
                np.ones((20, 2)), timestamps=self.timestamps[:2], reference_price=1.08
            )


    def test_vectorized_first_touch_matches_ordered_reference_loop(self):
        rng = np.random.default_rng(20261220)
        count, steps, entry = 2000, 96, 1.08
        increments = rng.normal(0.0, 0.00012, size=(count, steps))
        paths = entry * np.exp(np.cumsum(increments, axis=1))
        previous = np.column_stack((np.full(count, entry), paths[:, :-1]))
        highs = np.maximum(previous, paths) + rng.uniform(0.0, 0.00008, size=paths.shape)
        lows = np.minimum(previous, paths) - rng.uniform(0.0, 0.00008, size=paths.shape)
        timestamps = pd.date_range("2026-12-10T00:00:00Z", periods=steps, freq="1h").tolist()

        for direction in ("BUY", "SELL"):
            for use_ohlc in (False, True):
                kwargs = {"high_paths": highs, "low_paths": lows} if use_ohlc else {}
                actual = derive_trade_plan(
                    paths, timestamps=timestamps, reference_price=entry,
                    direction=direction, entry_price=entry, stop_pips=12,
                    target_pips=18, round_trip_cost_pips=1.2, **kwargs,
                )

                reference_counts = {
                    "tp_first": 0, "sl_first": 0,
                    "ambiguous": 0, "unresolved": 0,
                }
                for path_index, path in enumerate(paths):
                    outcome = "unresolved"
                    for step, price in enumerate(path):
                        if use_ohlc:
                            high, low = highs[path_index, step], lows[path_index, step]
                            tp_hit = high >= entry + 0.0018 if direction == "BUY" else low <= entry - 0.0018
                            sl_hit = low <= entry - 0.0012 if direction == "BUY" else high >= entry + 0.0012
                        else:
                            tp_hit = price >= entry + 0.0018 if direction == "BUY" else price <= entry - 0.0018
                            sl_hit = price <= entry - 0.0012 if direction == "BUY" else price >= entry + 0.0012
                        if tp_hit and sl_hit:
                            outcome = "ambiguous"
                            break
                        if tp_hit:
                            outcome = "tp_first"
                            break
                        if sl_hit:
                            outcome = "sl_first"
                            break
                    reference_counts[outcome] += 1

                for key, reference_key in (
                    ("probability_tp_before_sl", "tp_first"),
                    ("probability_sl_before_tp", "sl_first"),
                    ("probability_ambiguous", "ambiguous"),
                    ("probability_unresolved", "unresolved"),
                ):
                    self.assertEqual(actual[key], reference_counts[reference_key] / count)


if __name__ == "__main__":
    unittest.main()