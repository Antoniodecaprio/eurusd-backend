import os
import unittest
from fastapi import HTTPException
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import pandas as pd

from v6.forecast_path_api import (
    future_bar_close_times, timestamped_forecast_path,
    _select_trade_signal, _trade_barrier_distances,
)
from v6.probabilistic_forecast import fit_ou_candidate
from v6.seasonal_garch import simulate_seasonal_garch, _hour_buckets
from v6.technical_context import build_chart_analysis, get_chart_analysis
from v6.forecast_products import fit_split_conformal_interval_adjustment, apply_split_conformal_interval_adjustment, score_ohlc_barrier_outcome
from v6.walk_forward import _metrics, _ewma_variance, _har_rv_forecast_24h, _qlike, _sequential_probability_shrinkage


def candles(n=3000, seed=5, busy_hours=(13, 14, 15)):
    index = pd.date_range("2026-01-05", periods=n * 2, freq="h", tz="UTC")
    index = index[index.weekday < 5][:n]
    local_hours = index.tz_convert("America/New_York").hour
    sigma = np.where(local_hours.isin(busy_hours), 16e-4, 4e-4)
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
        self.assertEqual(diagnostics["seasonal_time_basis"], "America/New_York_local_hour_dst_aware")
        self.assertAlmostEqual(diagnostics["seasonal_factors_normalized_mean_square"], 1.0, places=8)
        self.assertEqual(diagnostics["event_effects_status"], "not_modeled")

    def test_busy_hours_get_wider_steps(self):
        paths = simulate_seasonal_garch(self.frame, self.times, simulations=4000, seed=2)
        steps = np.std(np.diff(np.log(paths), axis=1), axis=0)
        starts = pd.DatetimeIndex([t - pd.Timedelta(hours=1) for t in self.times[1:]])
        hours = starts.tz_convert("America/New_York").hour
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
    def run_endpoint(
        self, env, timeframe="H1", include_simulation_sample=False,
        quality=None, frame=None,
    ):
        metadata = {
            "source": "test",
            "quality": quality or {"ready": True, "stale": False},
        }
        history = frame if frame is not None else candles()
        with patch.dict(os.environ, env), patch(
            "v6.forecast_path_api.fetch_timeframe", return_value=(history, metadata)
        ), patch(
            "v6.forecast_path_api.fit_adaptive",
            return_value={"model": "random_walk", "innovation_variance": 1e-7, "drift_per_bar": 0.0},
        ), patch(
            "v6.forecast_path_api.HEAVY.reserve", return_value=nullcontext(),
        ):
            return timestamped_forecast_path(
                timeframe=timeframe, horizon_bars=12, simulations=500, seed=4,
                round_trip_cost_pips=1.2,
                include_simulation_sample=include_simulation_sample,
                simulation_sample_count=7,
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

    def test_optional_simulation_path_sample_is_bounded_and_timestamped(self):
        response=self.run_endpoint({"V6_VOL_MODEL":""},include_simulation_sample=True)
        sample=response["simulation_path_sample"]
        self.assertEqual(len(sample),7)
        self.assertEqual(len(sample[0]["path"]),12)
        self.assertTrue(response["simulation_path_sample_metadata"]["included"])


    def test_closed_fx_session_returns_research_path_but_blocks_trade_plan(self):
        quality = {
            "ready": False,
            "stale": True,
            "age_seconds": 86888.402934,
            "last_candle_close_utc": "2026-12-31T22:00:00+00:00",
            "reasons": [
                "candles_outside_fx_session_removed",
                "latest_completed_candle_is_stale",
                "fx_market_closed",
            ],
            "market_session_status": "closed_holiday",
            "candle_count": 3000,
            "duplicate_count": 0,
            "invalid_count": 0,
            "source_cache_fallback": False,
            "history_window_complete": True,
        }
        frame = candles()
        frame.index = pd.date_range(
            end="2026-12-31T21:00:00Z", periods=len(frame), freq="h"
        )

        response = self.run_endpoint({"V6_VOL_MODEL": ""}, quality=quality, frame=frame)

        self.assertEqual(response["status"], "success")
        self.assertEqual(len(response["forecast_path"]), 12)
        self.assertEqual(response["market_status"]["session_status"], "closed_holiday")
        self.assertTrue(response["market_status"]["research_forecast_only"])
        self.assertFalse(response["trading_enabled"])
        self.assertFalse(response["market_status"]["trading_enabled"])
        self.assertEqual(response["trade_plan"]["signal"], "HOLD")
        self.assertEqual(response["trade_plan"]["status"], "blocked_market_closed")
        self.assertEqual(response["decision_diagnostics"]["signal_block_reason"], "fx_market_closed")
        self.assertIn("trade_plan", response["blocked_sections"])

    def test_scenario_disagreement_is_reported_as_unvalidated_range(self):
        response=self.run_endpoint({"V6_VOL_MODEL":""})
        disagreement=response["factor_scenarios"].get("scenario_disagreement")
        self.assertIsNotNone(disagreement)
        self.assertIn(disagreement["status"],{"available","insufficient_scenario_paths"})
        self.assertIn("not a calibrated confidence interval",disagreement["interpretation"])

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


class ChartAnalysisTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2026-01-05", periods=360, freq="h", tz="UTC")
        rng = np.random.default_rng(77)
        returns = rng.normal(0, 0.0007, len(index))
        close = 1.08*np.exp(np.cumsum(returns))
        opening = np.r_[close[0], close[:-1]]
        wick_up = rng.uniform(0.00005, 0.00035, len(index))
        wick_dn = rng.uniform(0.00005, 0.00035, len(index))
        self.frame = pd.DataFrame({
            "open":opening,"high":np.maximum(opening,close)+wick_up,
            "low":np.minimum(opening,close)-wick_dn,"close":close,
        },index=index)

    def test_chart_contract_contains_indicator_families_and_causal_structure(self):
        result=build_chart_analysis(self.frame,include_indicator_series=True)
        latest=result["indicators_latest"]
        for name in ("ema_20","ema_50","ema_200","rsi_14","macd","adx_14",
                     "stochastic_k_14","cci_20","atr_14","bollinger_upper_20_2",
                     "keltner_upper_20_2atr","donchian_upper_20","ichimoku_tenkan_9",
                     "parabolic_sar"):
            self.assertIn(name,latest)
        self.assertEqual(len(result["candles"]),len(self.frame))
        for swing in result["structure"]["confirmed_swings"]:
            self.assertGreaterEqual(pd.Timestamp(swing["confirmed_at"]),pd.Timestamp(swing["pivot_time"]))
            self.assertEqual(swing["bars_to_confirmation"],3)
        self.assertIn("fibonacci",result["structure"])
        self.assertIn("support_resistance_levels",result["structure"])
        self.assertIn("previous_bar_pivots",result["structure"])
        self.assertIn(result["structure"]["market_structure_event"],{"none","bullish_break_of_structure","bearish_break_of_structure","bullish_change_of_character","bearish_change_of_character"})
        self.assertEqual(result["structure"]["previous_bar_pivots"]["method"],"classic_floor_pivots_from_previous_completed_candle")
        self.assertIn("not calibrated", " ".join(result["limitations"]))

    def test_volume_features_are_not_fabricated(self):
        result=build_chart_analysis(self.frame)
        self.assertIsNone(result["indicators_latest"]["volume_profile_24_bins"])
        self.assertIn("unavailable",result["indicators_latest"]["volume_semantics"])

    def test_invalid_ohlc_row_is_excluded_before_indicator_calculation(self):
        broken=self.frame.copy()
        broken.iloc[-1,broken.columns.get_loc("high")]=broken.iloc[-1]["low"]-0.01
        result=build_chart_analysis(broken)
        self.assertEqual(result["candle_count"],len(self.frame)-1)
    def test_provider_volume_is_preserved_but_labelled_source_dependent(self):
        frame=self.frame.copy()
        frame["volume"]=np.arange(1,len(frame)+1,dtype=float)
        result=build_chart_analysis(frame)
        self.assertEqual(result["candles"][-1]["volume"],float(len(frame)))
        self.assertIsNotNone(result["indicators_latest"]["rolling_vwap_24"])
        self.assertIsNotNone(result["indicators_latest"]["volume_profile_24_bins"])
        self.assertIn("source-dependent",result["indicators_latest"]["volume_semantics"])



class CalibrationDiagnosticsTests(unittest.TestCase):
    def test_origin_specific_training_baseline_and_skill_are_reported(self):
        records=[
            {"actual":1.0,"median":0.1,"median_price":1.1,"actual_price":1.2,
             "mean_price":1.1,"event":1.0,"probability_above":0.65,
             "covered_50":1.0,"covered_90":1.0,"width_50":0.01,"width_90":0.03,
             "width_50_pips":10.0,"width_90_pips":30.0,"baseline_probability_above_origin":0.5},
            {"actual":0.0,"median":0.0,"median_price":1.0,"actual_price":0.9,
             "mean_price":1.0,"event":0.0,"probability_above":0.35,
             "covered_50":1.0,"covered_90":1.0,"width_50":0.01,"width_90":0.03,
             "width_50_pips":10.0,"width_90_pips":30.0,"baseline_probability_above_origin":0.5},
        ]
        result=_metrics(records)
        self.assertIn("brier_skill_score_vs_training_prevalence",result)
        self.assertGreater(result["brier_skill_score_vs_training_prevalence"],0)
        self.assertEqual(result["baseline"]["method"],"origin_specific_training_prevalence_same_horizon")
        self.assertIn("expected_calibration_error_10_bins",result["calibration_diagnostics"])

    def test_missing_baseline_is_not_filled_from_test_prevalence(self):
        records=[
            {"actual":1.0,"median":0.1,"median_price":1.1,"actual_price":1.2,
             "mean_price":1.1,"event":1.0,"probability_above":0.6,
             "covered_50":1.0,"covered_90":1.0,"width_50":0.01,"width_90":0.03,
             "width_50_pips":10.0,"width_90_pips":30.0},
        ]
        result=_metrics(records)
        self.assertIsNone(result["brier_skill_score_vs_training_prevalence"])
        self.assertEqual(result["baseline"]["status"],"unavailable")


class VolatilityValidationTests(unittest.TestCase):
    def test_ewma_and_har_variance_forecasts_are_positive_and_training_only(self):
        rng=np.random.default_rng(404)
        returns=rng.normal(0,0.0007,1400)
        returns[700:900]*=2.0
        ewma=_ewma_variance(returns)
        har=_har_rv_forecast_24h(returns)
        self.assertGreater(ewma,0.0)
        self.assertGreater(har["forecast_realised_variance_24h"],0.0)
        self.assertGreaterEqual(har["training_targets"],10)
        self.assertEqual(len(har["coefficients"]),4)

    def test_qlike_rewards_correct_variance_scale(self):
        realised=0.0001
        correct=_qlike(realised,realised)
        overestimated=_qlike(2*realised,realised)
        self.assertLess(correct,overestimated)

    def test_qlike_rejects_zero_variance(self):
        with self.assertRaises(ValueError):
            _qlike(0.0,0.0001)


class SequentialShrinkageTests(unittest.TestCase):
    def test_shrinkage_uses_prior_origins_and_can_reject_bad_directional_information(self):
        records=[]
        for i in range(60):
            event=float(i%2)
            records.append({
                "event":event,"probability_above":0.9,
                "baseline_probability_above_origin":0.5,
            })
        result=_sequential_probability_shrinkage(records,min_history=20)
        self.assertEqual(result["status"],"sequential_out_of_sample_diagnostic")
        self.assertEqual(result["evaluation_count"],40)
        self.assertEqual(result["mean_selected_lambda"],0.0)
        self.assertGreater(result["brier_skill_vs_raw_model"],0.0)
        self.assertIn("prior chronological",result["method"])

    def test_shrinkage_refuses_to_claim_results_without_prior_history(self):
        result=_sequential_probability_shrinkage([],min_history=20)
        self.assertEqual(result["status"],"insufficient_prior_oos_history")
        self.assertEqual(result["evaluation_count"],0)


class SplitConformalTests(unittest.TestCase):
    def test_conformal_adjustment_uses_finite_sample_quantile(self):
        records=[{"actual":float(i%3)/10+1.0,"lower":0.95,"upper":1.05} for i in range(40)]
        fit=fit_split_conformal_interval_adjustment(records,nominal_coverage=0.9,minimum_samples=30)
        self.assertEqual(fit["status"],"fitted_on_supplied_calibration_partition")
        self.assertEqual(fit["finite_sample_rank_1_based"],37)
        lower,upper=apply_split_conformal_interval_adjustment(1.0,1.1,fit["adjustment"])
        self.assertLess(lower,upper)

    def test_conformal_refuses_to_fit_small_sample(self):
        fit=fit_split_conformal_interval_adjustment([{"actual":1.0,"lower":0.9,"upper":1.1}])
        self.assertEqual(fit["status"],"insufficient_calibration_sample")
        self.assertIsNone(fit["adjustment"])

    def test_conformal_rejects_reversed_interval(self):
        with self.assertRaises(ValueError):
            fit_split_conformal_interval_adjustment([{"actual":1.0,"lower":1.1,"upper":0.9}]*30)


class HistoricalBarrierGapTests(unittest.TestCase):
    def test_buy_stop_gap_uses_open_and_reports_adverse_slippage(self):
        index=pd.date_range("2026-12-01",periods=2,freq="h",tz="UTC")
        frame=pd.DataFrame({
            "open":[1.1000,1.0980],"high":[1.1010,1.0990],
            "low":[1.0990,1.0970],"close":[1.1005,1.0985],
        },index=index)
        result=score_ohlc_barrier_outcome(
            frame,entry_timestamp=index[0],direction="BUY",entry_price=1.1000,
            stop_pips=10,target_pips=20,
        )
        self.assertEqual(result["outcome"],"sl_gap")
        self.assertTrue(result["gap_through_barrier"])
        self.assertAlmostEqual(result["realised_exit_price"],1.0980)
        self.assertAlmostEqual(result["gap_slippage_pips"],10.0)
        self.assertEqual(result["gap_price_improvement_pips"],0.0)

    def test_sell_target_gap_is_not_misreported_as_adverse_slippage(self):
        index=pd.date_range("2026-12-01",periods=2,freq="h",tz="UTC")
        frame=pd.DataFrame({
            "open":[1.1000,1.0970],"high":[1.1010,1.0980],
            "low":[1.0990,1.0960],"close":[1.1005,1.0975],
        },index=index)
        result=score_ohlc_barrier_outcome(
            frame,entry_timestamp=index[0],direction="SELL",entry_price=1.1000,
            stop_pips=10,target_pips=20,
        )
        self.assertEqual(result["outcome"],"tp_gap")
        self.assertEqual(result["gap_slippage_pips"],0.0)
        self.assertAlmostEqual(result["gap_price_improvement_pips"],10.0)

    def test_same_candle_double_touch_remains_conservatively_ambiguous(self):
        index=pd.date_range("2026-12-01",periods=2,freq="h",tz="UTC")
        frame=pd.DataFrame({
            "open":[1.1000,1.1000],"high":[1.1010,1.1030],
            "low":[1.0990,1.0970],"close":[1.1005,1.1010],
        },index=index)
        result=score_ohlc_barrier_outcome(
            frame,entry_timestamp=index[0],direction="BUY",entry_price=1.1000,
            stop_pips=10,target_pips=20,
        )
        self.assertEqual(result["outcome"],"sl_first_conservative_ambiguous")
        self.assertEqual(result["ambiguous_candles"],1)


class ChartAnalysisEndpointTests(unittest.TestCase):
    def setUp(self):
        index=pd.date_range("2026-01-05",periods=180,freq="h",tz="UTC")
        rng=np.random.default_rng(120)
        close=1.08*np.exp(np.cumsum(rng.normal(0,0.0005,len(index))))
        opening=np.r_[close[0],close[:-1]]
        self.frame=pd.DataFrame({
            "open":opening,"high":np.maximum(opening,close)+0.0002,
            "low":np.minimum(opening,close)-0.0002,"close":close,
        },index=index)

    def test_chart_endpoint_returns_versioned_candles_and_provenance(self):
        metadata={"source":"test_feed","quality":{"ready":True,"stale":False},
                  "retrieved_at_utc":"2026-12-29T15:00:00+00:00"}
        with patch("v6.market_cache.fetch_timeframe",return_value=(self.frame,metadata)):
            result=get_chart_analysis("H1",100,None,None,False)
        self.assertEqual(result["schema_version"],"1.0")
        self.assertEqual(result["status"],"ready")
        self.assertEqual(result["candle_count"],100)
        self.assertNotIn("indicator_series",result)
        self.assertEqual(result["data"]["source"],"test_feed")

    def test_chart_endpoint_labels_market_closed_history(self):
        metadata={"source":"test_feed","quality":{
            "ready":False,"stale":False,"market_session_status":"MARKET_CLOSED",
        }}
        with patch("v6.market_cache.fetch_timeframe",return_value=(self.frame,metadata)):
            result=get_chart_analysis("H1",100,None,None,False)
        self.assertEqual(result["status"],"market_closed")
        self.assertEqual(result["data"]["freshness_status"],"market_closed")

    def test_chart_endpoint_labels_stale_history_instead_of_calling_it_live(self):
        metadata={"source":"test_feed","quality":{"ready":False,"stale":True},
                  "stale_cache_fallback":True}
        with patch("v6.market_cache.fetch_timeframe",return_value=(self.frame,metadata)):
            result=get_chart_analysis("H1",100,None,None,False)
        self.assertEqual(result["status"],"stale")
        self.assertEqual(result["data"]["freshness_status"],"stale")

    def test_chart_endpoint_rejects_unsupported_timeframe(self):
        with self.assertRaises(HTTPException):
            get_chart_analysis("M1",100,None,None,False)


class SeasonalGarchDstTests(unittest.TestCase):
    def test_new_york_hour_buckets_follow_spring_forward_and_fall_back(self):
        spring = pd.DatetimeIndex([
            "2026-03-08T06:00:00Z",
            "2026-03-08T07:00:00Z",
            "2026-03-08T08:00:00Z",
        ])
        fall = pd.DatetimeIndex([
            "2026-11-01T05:00:00Z",
            "2026-11-01T06:00:00Z",
            "2026-11-01T07:00:00Z",
        ])
        np.testing.assert_array_equal(_hour_buckets(spring), np.asarray([3, 4]))
        np.testing.assert_array_equal(_hour_buckets(fall), np.asarray([1, 2]))

    def test_seasonal_shrinkage_keeps_bucket_variance_factors_bounded_and_normalized(self):
        frame = candles(n=3000, seed=29)
        _, diagnostics = simulate_seasonal_garch(
            frame, future_bar_close_times(frame.index[-1], "H1", 8),
            simulations=300, seed=7, return_diagnostics=True,
        )
        factors = np.asarray(diagnostics["seasonal_factors"], dtype=float)
        self.assertTrue(np.isfinite(factors).all())
        self.assertTrue((factors > 0).all())
        self.assertLess(float(np.max(factors)), 5.0)
        self.assertAlmostEqual(diagnostics["seasonal_factors_normalized_mean_square"], 1.0, places=8)
