import os
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd

from v6.forecast_path_api import (
    future_bar_close_times, timestamped_forecast_path,
    _select_trade_signal, _trade_barrier_distances,
)
from v6.probabilistic_forecast import fit_ou_candidate
from v6.seasonal_garch import simulate_seasonal_garch


def candles(n=3000, seed=5, busy_hours=(13, 14, 15)):
    index = pd.date_range("2026-01-05", periods=n * 2, freq="h", tz="UTC")
    index = index[index.weekday < 5][:n]
    sigma = np.where(index.hour.isin(busy_hours), 16e-4, 4e-4)
    close = 1.08 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, sigma)))
    opening = np.concatenate(([1.08], close[:-1]))
    return pd.DataFrame(
        {"open": opening, "high": np.maximum(opening, close) + 2e-4,
         "low": np.minimum(opening, close) - 2e-4, "close": close},
        index=index,
    )


class OuGateTests(unittest.TestCase):
    def test_pure_random_walks_are_rarely_called_mean_reverting(self):
        rng = np.random.default_rng(11)
        admitted = sum(
            fit_ou_candidate(1.08 * np.exp(np.cumsum(rng.normal(0, 8e-4, 1000))))["admissible"]
            for _ in range(400)
        )
        self.assertLess(admitted / 400, 0.10)

    def test_clear_mean_reversion_is_still_admitted(self):
        rng = np.random.default_rng(3)
        x = np.zeros(2000)
        for i in range(1, len(x)):
            x[i] = 0.9 * x[i - 1] + rng.normal(0, 8e-4)
        self.assertTrue(fit_ou_candidate(1.08 * np.exp(x))["admissible"])


class SeasonalGarchTests(unittest.TestCase):
    def setUp(self):
        self.frame = candles()
        self.times = future_bar_close_times(self.frame.index[-1], "H1", 48)

    def test_reproducible_positive_paths_and_diagnostics(self):
        first, diagnostics = simulate_seasonal_garch(
            self.frame, self.times, simulations=4000, seed=1, return_diagnostics=True,
        )
        second = simulate_seasonal_garch(self.frame, self.times, simulations=4000, seed=1)
        np.testing.assert_allclose(first, second)
        self.assertEqual(first.shape, (4000, 48))
        self.assertTrue((first > 0).all())
        self.assertEqual(diagnostics["standardized_residual_count"], len(self.frame) - 1)
        self.assertEqual(len(diagnostics["seasonal_bucket_counts"]), 25)
        self.assertTrue(np.isfinite([diagnostics["alpha"], diagnostics["beta"]]).all())

    def test_busy_hours_get_wider_steps(self):
        paths = simulate_seasonal_garch(self.frame, self.times, simulations=4000, seed=2)
        steps = np.std(np.diff(np.log(paths), axis=1), axis=0)
        hours = np.array([(t - pd.Timedelta(hours=1)).hour for t in self.times[1:]])
        busy = np.isin(hours, (13, 14, 15))
        self.assertGreater(steps[busy].mean(), 2.5 * steps[~busy].mean())

    def test_short_history_and_unexpected_gap_are_refused(self):
        with self.assertRaises(ValueError):
            simulate_seasonal_garch(self.frame.iloc[:100], self.times, simulations=500)
        broken = self.frame.copy()
        broken.index = broken.index.to_list()
        broken.index = pd.DatetimeIndex(
            [stamp + (pd.Timedelta(hours=2) if i > 1500 else pd.Timedelta(0))
             for i, stamp in enumerate(broken.index)]
        )
        with self.assertRaises(ValueError):
            simulate_seasonal_garch(broken, self.times, simulations=500)


class ForecastPathSwitchTests(unittest.TestCase):
    def run_endpoint(self, env, timeframe="H1"):
        metadata = {"source": "test", "quality": {"ready": True, "stale": False}}
        with patch.dict(os.environ, env), patch(
            "v6.forecast_path_api.fetch_timeframe", return_value=(candles(), metadata)
        ), patch(
            "v6.forecast_path_api.fit_adaptive",
            return_value={"model": "random_walk", "innovation_variance": 1e-7, "drift_per_bar": 0.0},
        ), patch(
            "v6.forecast_path_api.HEAVY.reserve", return_value=nullcontext(),
        ):
            return timestamped_forecast_path(
                timeframe=timeframe, horizon_bars=12, simulations=500, seed=4,
                round_trip_cost_pips=1.2,
            )

    def test_default_keeps_existing_simulator(self):
        response = self.run_endpoint({"V6_VOL_MODEL": ""})
        self.assertEqual(response["simulation"]["method"],
                         "conditional_adaptive_model_with_gaussian_innovations")
        self.assertIsNone(response["simulation"]["range_model_note"])

    def test_opt_in_uses_seasonal_garch_and_account_agnostic_signal(self):
        response = self.run_endpoint({"V6_VOL_MODEL": "seasonal_garch"})
        self.assertEqual(response["simulation"]["method"],
                         "seasonal_garch11_filtered_historical_simulation_zero_drift")
        self.assertEqual(len(response["forecast_path"]), 12)
        self.assertTrue(response["trading_enabled"])
        self.assertFalse(response["execution_enabled"])
        self.assertIn(response["trade_plan"]["signal"], {"BUY", "SELL", "HOLD"})
        self.assertEqual(response["execution_mode"], "manual_only")

    def test_opt_in_leaves_other_timeframes_alone(self):
        response = self.run_endpoint({"V6_VOL_MODEL": "seasonal_garch"}, timeframe="H4")
        self.assertEqual(response["simulation"]["range_model_note"],
                         "seasonal_garch_supports_h1_only")




class CostAwareBarrierTests(unittest.TestCase):
    def test_target_distance_covers_required_net_reward_risk(self):
        for atr, cost in ((3.0, 1.2), (12.0, 1.2), (80.0, 2.0), (140.0, 5.0)):
            stop, target, buffer = _trade_barrier_distances(atr, cost)
            net_rr = (target - cost) / (stop + cost)
            self.assertGreaterEqual(net_rr, 1.25)
            self.assertGreater(stop, 0.0)
            self.assertGreater(buffer, 0.0)

class TradeSignalSelectionTests(unittest.TestCase):
    def candidate(self, direction):
        return {
            "status": "candidate", "direction": direction,
            "probability_tp_before_sl": 0.62, "net_reward_risk": 1.5,
            "decision_rule": {
                "minimum_tp_before_sl_probability": 0.55,
                "minimum_net_reward_risk": 1.25,
            },
        }

    def test_buy_signal_can_be_selected(self):
        signal, selected, reason = _select_trade_signal(
            0.61, 0.55, {"BUY": self.candidate("BUY")},
        )
        self.assertEqual(signal, "BUY")
        self.assertIsNotNone(selected)
        self.assertEqual(reason, "trade_signal_enabled_experimental")

    def test_sell_signal_can_be_selected(self):
        signal, selected, reason = _select_trade_signal(
            0.39, 0.44, {"SELL": self.candidate("SELL")},
        )
        self.assertEqual(signal, "SELL")
        self.assertIsNotNone(selected)
        self.assertEqual(reason, "trade_signal_enabled_experimental")

    def test_hold_when_barrier_candidate_fails(self):
        rejected = self.candidate("BUY")
        rejected["status"] = "no_trade"
        signal, selected, reason = _select_trade_signal(
            0.61, 0.55, {"BUY": rejected},
        )
        self.assertEqual(signal, "HOLD")
        self.assertIsNone(selected)
        self.assertIn("below_trade_threshold", reason)

    def test_hold_when_persistence_is_unavailable(self):
        signal, selected, reason = _select_trade_signal(
            0.61, None, {"BUY": self.candidate("BUY")},
        )
        self.assertEqual(signal, "HOLD")
        self.assertIsNone(selected)
        self.assertEqual(reason, "path_persistence_unavailable")


if __name__ == "__main__":
    unittest.main()
