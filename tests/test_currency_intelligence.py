import os
import unittest
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd

from v6.currency_intelligence import (
    build_currency_features, _robust_cross_section, _parse_biquote,
    CurrencyIntelligenceError, _model_factories, CURRENCY_VALIDATION_ORIGIN_BUDGET,
    CURRENCY_MODEL_FIT_PROFILE, fit_currency_derived_forecast,
    _latest_aligned_pair_source_observations,
    _fractional_difference_weights, _fractional_difference_fixed_width,
    fetch_pair_history, _fetch_twelve_data_pair, _strict_one_bar_log_returns,
    _select_archive_backfill_pairs,
    _build_predictive_distribution, _exact_horizon_log_return_targets,
)


class CurrencyIntelligenceTests(unittest.TestCase):
    def setUp(self):
        from v6 import currency_intelligence as currency_module
        with currency_module._PAIR_HISTORY_CACHE_LOCK:
            currency_module._PAIR_HISTORY_CACHE.clear()
        self.index = pd.date_range("2025-01-01", periods=900, freq="h", tz="UTC")
        rng = np.random.default_rng(17)
        self.candles = pd.DataFrame(
            {"close": 1.08 * np.exp(np.cumsum(rng.normal(0, 0.0005, len(self.index))))},
            index=self.index,
        )
        self.histories = {}
        for pair in ("EURGBP", "EURJPY", "EURCHF", "EURAUD",
                     "USDJPY", "USDCHF", "USDCAD", "GBPUSD", "AUDUSD"):
            returns = rng.normal(0, 0.0004, len(self.index))
            self.histories[pair] = pd.Series(
                1.2 * np.exp(np.cumsum(returns)), index=self.index, name=pair
            )

    def test_exact_horizon_targets_follow_exact_completed_bar_count_across_weekend_gap(self):
        index = pd.date_range("2026-01-01T00:00:00Z", periods=12, freq="h").delete(5)
        close = pd.Series(np.exp(np.arange(len(index)) * 0.001), index=index)
        targets, endpoints = _exact_horizon_log_return_targets(close, 3, "H1")
        origin = pd.Timestamp("2026-01-01T02:00:00Z")
        expected_endpoint = index[index.get_loc(origin) + 3]
        self.assertEqual(endpoints.loc[origin], expected_endpoint)
        self.assertEqual(expected_endpoint, pd.Timestamp("2026-01-01T06:00:00Z"))
        self.assertAlmostEqual(
            targets.loc[origin],
            np.log(close.loc[expected_endpoint] / close.loc[origin]),
        )

    def test_exact_horizon_target_does_not_skip_an_invalid_candle_to_find_a_later_price(self):
        index = pd.date_range("2026-01-01T00:00:00Z", periods=12, freq="h")
        values = np.exp(np.arange(len(index)) * 0.001)
        values[5] = np.nan
        close = pd.Series(values, index=index)
        targets, endpoints = _exact_horizon_log_return_targets(close, 3, "H1")
        origin = pd.Timestamp("2026-01-01T02:00:00Z")
        self.assertEqual(endpoints.loc[origin], pd.Timestamp("2026-01-01T05:00:00Z"))
        self.assertTrue(pd.isna(targets.loc[origin]))

    def test_exact_horizon_targets_require_exact_bar_endpoint_not_dropped_row_offset(self):
        index = pd.DatetimeIndex([
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            "2026-01-01T03:00:00Z",
            "2026-01-01T04:00:00Z",
            "2026-01-01T06:00:00Z",
        ])
        close = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4], index=index)
        targets, endpoints = _exact_horizon_log_return_targets(close, 2, "H1")
        self.assertEqual(endpoints.loc[index[0]], index[2])
        self.assertAlmostEqual(targets.loc[index[0]], np.log(1.2 / 1.0))
        self.assertEqual(endpoints.loc[index[1]], index[3])
        self.assertAlmostEqual(targets.loc[index[1]], np.log(1.3 / 1.1))


    def test_currency_ensemble_uses_bounded_cpu_profile(self):
        factories = _model_factories()
        extra_trees = factories["extra_trees"]()
        gradient_boosting = factories["hist_gradient_boosting"]()
        self.assertEqual(extra_trees.n_estimators, 60)
        self.assertEqual(extra_trees.n_jobs, 1)
        self.assertEqual(gradient_boosting.max_iter, 50)
        self.assertEqual(CURRENCY_VALIDATION_ORIGIN_BUDGET, 4)
        self.assertEqual(CURRENCY_MODEL_FIT_PROFILE, "bounded_cpu_four_origin_v2")

    def test_currency_model_honours_pre_set_cancellation(self):
        from threading import Event
        cancel = Event()
        cancel.set()
        result = fit_currency_derived_forecast(self.candles, 72, "H1", cancel_event=cancel)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "currency_model_cancelled_after_timeout")

    def test_builds_synchronized_currency_strength_features(self):
        features, metadata = build_currency_features(self.candles, self.histories)
        self.assertEqual(features.index[-1], self.index[-1])
        self.assertIn("relative_strength_return", features)
        self.assertEqual(metadata["pair_count"], 9)
        self.assertNotIn("EURUSD", metadata["eur_pairs_used"] + metadata["usd_pairs_used"])
        self.assertTrue(np.isfinite(features.to_numpy()).all())

    def test_missing_cross_pair_timestamp_is_not_forward_filled(self):
        for pair in ("EURGBP", "EURJPY", "EURCHF"):
            self.histories[pair] = self.histories[pair].drop(self.index[-1])
        with self.assertRaisesRegex(
            CurrencyIntelligenceError, "latest_required_missing"
        ):
            build_currency_features(self.candles, self.histories)

    def test_slow_official_daily_return_cannot_fill_missing_intraday_usd_basket(self):
        reduced = {
            pair: self.histories[pair]
            for pair in ("EURGBP", "EURJPY", "EURCHF")
        }
        slow_reference = pd.DataFrame(
            {"ecb_usd_strength_return": np.full(len(self.index), 0.0001)},
            index=self.index,
        )
        with self.assertRaisesRegex(
            CurrencyIntelligenceError,
            "insufficient_aligned_currency_strength_history",
        ):
            build_currency_features(
                self.candles,
                reduced,
                reference_context=slow_reference,
                timeframe="H1",
            )

    def test_requires_minimum_currency_basket_coverage(self):
        reduced = {"EURGBP": self.histories["EURGBP"], "USDJPY": self.histories["USDJPY"]}
        with self.assertRaises(CurrencyIntelligenceError):
            build_currency_features(self.candles, reduced)

    def test_currency_coverage_failure_reports_timestamp_overlap_diagnostics(self):
        reduced = {
            "EURGBP": self.histories["EURGBP"],
            "USDJPY": self.histories["USDJPY"],
        }
        with self.assertRaisesRegex(
            CurrencyIntelligenceError,
            "aligned_relative_observations.*pair_overlap_observations",
        ):
            build_currency_features(self.candles, reduced)

    def test_robust_cross_section_reports_missing_coverage(self):
        matrix = pd.DataFrame({"a": [0.1, np.nan], "b": [0.2, np.nan]})
        strength, dispersion, breadth = _robust_cross_section(matrix, 2)
        self.assertAlmostEqual(strength.iloc[0], 0.15)
        self.assertTrue(np.isnan(strength.iloc[1]))
        self.assertTrue(np.isnan(breadth.iloc[1]))

    def test_robust_cross_section_avoids_all_nan_runtime_warnings(self):
        import warnings

        matrix = pd.DataFrame({
            "a": [0.1, np.nan, 0.2],
            "b": [0.2, np.nan, np.nan],
            "c": [-0.1, np.nan, np.nan],
        })
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            strength, dispersion, breadth = _robust_cross_section(matrix, 2)

        self.assertEqual(len(caught), 0)
        self.assertAlmostEqual(strength.iloc[0], (0.1 + 0.2 - 0.1) / 3.0)
        self.assertAlmostEqual(dispersion.iloc[0], np.std([0.1, 0.2, -0.1]))
        self.assertAlmostEqual(breadth.iloc[0], 2.0 / 3.0)
        self.assertTrue(np.isnan(strength.iloc[1]))
        self.assertTrue(np.isnan(dispersion.iloc[1]))
        self.assertTrue(np.isnan(breadth.iloc[1]))
        self.assertTrue(np.isnan(strength.iloc[2]))

    def test_short_biquote_history_falls_back_to_longer_twelve_data_history(self):
        short_index = pd.date_range("2026-01-01", periods=167, freq="h", tz="UTC")
        long_index = pd.date_range("2025-01-01", periods=900, freq="h", tz="UTC")
        short = pd.Series(np.linspace(1.0, 1.1, len(short_index)), index=short_index)
        long = pd.Series(np.linspace(1.0, 1.2, len(long_index)), index=long_index)
        with patch(
            "v6.currency_intelligence._fetch_biquote_pair",
            return_value=(short, {"provider": "BiQuote", "observations": len(short)}),
        ), patch(
            "v6.currency_intelligence._fetch_twelve_data_pair",
            return_value=(long, {"provider": "Twelve Data", "observations": len(long)}),
        ):
            selected, metadata = fetch_pair_history("USDCHF", "H1")

        self.assertEqual(len(selected), 900)
        self.assertEqual(metadata["provider"], "Twelve Data")
        self.assertIn("biquote:short_history:167", metadata["fallback_reason"])

    def test_archive_backfill_reads_only_pairs_missing_aligned_live_coverage(self):
        index = pd.date_range("2026-12-01T00:00:00Z", periods=401, freq="h")
        histories = {
            "EURGBP": pd.Series(np.linspace(0.85, 0.86, len(index)), index=index),
            "EURJPY": pd.Series(np.linspace(160.0, 161.0, len(index) - 1), index=index[:-1]),
            "USDJPY": pd.Series(
                np.linspace(147.0, 148.0, len(index) - 1),
                index=index.delete(100),
            ),
        }
        selected, diagnostics = _select_archive_backfill_pairs(
            histories,
            ("EURGBP", "EURJPY", "USDJPY"),
            "H1",
            index,
            minimum_aligned_returns=400,
        )
        self.assertEqual(selected, ["EURJPY", "USDJPY"])
        self.assertEqual(diagnostics["EURGBP"]["aligned_one_bar_returns"], 400)
        self.assertTrue(diagnostics["EURGBP"]["latest_primary_origin_present"])
        self.assertIn("latest_primary_origin_missing", diagnostics["EURJPY"]["reason"])
        self.assertIn("insufficient_aligned_one_bar_returns", diagnostics["USDJPY"]["reason"])

    def test_archive_backfill_reads_all_pairs_when_live_history_is_missing(self):
        selected, diagnostics = _select_archive_backfill_pairs(
            {},
            ("EURGBP", "USDJPY"),
            "H1",
            pd.date_range("2026-12-01T00:00:00Z", periods=401, freq="h"),
        )
        self.assertEqual(selected, ["EURGBP", "USDJPY"])
        self.assertEqual(diagnostics["EURGBP"]["reason"], "live_history_unavailable")

    def test_predictive_distribution_uses_volatility_fallback_with_tiny_oos_sample(self):
        residuals = [-0.0002, 0.0001, 0.00015, -0.00005]
        targets = np.array([
            -0.0010, -0.0006, -0.0003, -0.0001, 0.0001,
            0.0002, 0.0004, 0.0007, 0.0010,
        ])
        result = _build_predictive_distribution(0.00005, residuals, targets)
        self.assertEqual(
            result["method"],
            "conservative_historical_target_volatility_fallback",
        )
        self.assertEqual(result["residual_count"], 4)
        self.assertEqual(result["minimum_empirical_residuals"], 200)
        self.assertFalse(result["empirical_residual_distribution_used"])
        self.assertFalse(result["calibrated"])
        sigma = np.std(targets, ddof=1)
        self.assertAlmostEqual(result["variance"], sigma ** 2)
        self.assertGreater(result["q95"], result["q75"])

    def test_predictive_distribution_requires_two_hundred_oos_residuals_for_empirical_tails(self):
        residuals = np.linspace(-0.002, 0.002, 200)
        targets = np.linspace(-0.001, 0.001, 500)
        result = _build_predictive_distribution(0.0, residuals, targets)
        self.assertEqual(
            result["method"],
            "chronological_out_of_sample_empirical_residual_quantiles",
        )
        self.assertEqual(result["residual_count"], 200)
        self.assertTrue(result["empirical_residual_distribution_used"])
        self.assertAlmostEqual(result["probability_up"], 0.5)
        self.assertFalse(result["calibrated"])

    def test_one_bar_return_builder_rejects_multi_bar_gaps(self):
        start = pd.Timestamp("2026-12-29T00:00:00Z")
        series = pd.Series(
            [1.0000, 1.0010, 1.0040, 1.0050],
            index=[
                start,
                start + pd.Timedelta(hours=1),
                start + pd.Timedelta(hours=3),
                start + pd.Timedelta(hours=4),
            ],
            name="EURGBP",
        )
        returns = _strict_one_bar_log_returns(series, "H1")
        self.assertTrue(np.isnan(returns.iloc[0]))
        self.assertAlmostEqual(returns.iloc[1], np.log(1.0010 / 1.0000))
        self.assertTrue(np.isnan(returns.iloc[2]))
        self.assertAlmostEqual(returns.iloc[3], np.log(1.0050 / 1.0040))

    def test_biquote_parser_excludes_timeframe_still_forming_even_without_open_flag(self):
        now = pd.Timestamp("2026-12-29T06:30:00Z")
        index = pd.date_range("2026-12-24T00:00:00Z", periods=127, freq="h")
        payload = {"bars": [
            {"openTime": int(stamp.timestamp() * 1000), "close": "1.0800"}
            for stamp in index
        ]}
        parsed = _parse_biquote("EURGBP", payload, "H1", now=now)
        self.assertEqual(parsed.index[-1], pd.Timestamp("2026-12-29T05:00:00Z"))
        self.assertNotIn(pd.Timestamp("2026-12-29T06:00:00Z"), parsed.index)

    def test_biquote_parser_recognises_nanosecond_epoch_timestamps(self):
        now = pd.Timestamp("2026-12-29T06:30:00Z")
        index = pd.date_range("2026-12-24T00:00:00Z", periods=127, freq="h")
        payload = {"bars": [
            {"openTime": int(stamp.value), "close": "1.0800"}
            for stamp in index
        ]}
        parsed = _parse_biquote("EURGBP", payload, "H1", now=now)
        self.assertEqual(parsed.index[0], index[0])
        self.assertEqual(parsed.index[-1], pd.Timestamp("2026-12-29T05:00:00Z"))

    def test_biquote_parser_treats_string_false_as_closed_and_true_as_open(self):
        now = pd.Timestamp("2026-12-29T06:30:00Z")
        index = pd.date_range("2026-12-24T00:00:00Z", periods=127, freq="h")
        payload = {"bars": [
            {
                "openTime": int(stamp.timestamp() * 1000),
                "close": "1.0800",
                "isOpen": "true" if i == len(index) - 1 else "false",
            }
            for i, stamp in enumerate(index)
        ]}
        parsed = _parse_biquote("EURGBP", payload, "H1", now=now)
        self.assertEqual(len(parsed), 126)
        self.assertEqual(parsed.index[-1], pd.Timestamp("2026-12-29T05:00:00Z"))

    def test_biquote_parser_rejects_unrecognised_numeric_timestamp_scale(self):
        now = pd.Timestamp("2026-12-29T06:30:00Z")
        index = pd.date_range("2026-12-24T00:00:00Z", periods=127, freq="h")
        payload = {"bars": [
            {"openTime": 123456789, "close": "1.0800"}
            for _ in index
        ]}
        with self.assertRaisesRegex(
            CurrencyIntelligenceError,
            "biquote_numeric_timestamp_unit_unrecognised",
        ):
            _parse_biquote("EURGBP", payload, "H1", now=now)

    @patch("v6.currency_intelligence.requests.get")
    def test_twelve_data_pair_parser_excludes_current_unfinished_bar(self, get):
        now = pd.Timestamp("2026-12-29T06:30:00Z")
        index = pd.date_range("2026-12-24T00:00:00Z", periods=127, freq="h")
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "meta": {"symbol": "EUR/GBP"},
            "values": [
                {"datetime": stamp.strftime("%Y-%m-%d %H:%M:%S"), "close": "0.8550"}
                for stamp in reversed(index)
            ],
        }
        get.return_value = response
        with patch.dict(os.environ, {"TWELVE_DATA_KEY": "test-key"}), patch(
            "v6.currency_intelligence._reserve_twelve_data_pair_request_slot"
        ) as reserve:
            parsed, metadata = _fetch_twelve_data_pair("EURGBP", "H1", now=now)
        reserve.assert_called_once_with()
        self.assertEqual(parsed.index[-1], pd.Timestamp("2026-12-29T05:00:00Z"))
        self.assertNotIn(pd.Timestamp("2026-12-29T06:00:00Z"), parsed.index)
        self.assertEqual(metadata["excluded_observations"], 1)
        self.assertTrue(metadata["open_bars_excluded"])

    @patch("v6.currency_intelligence.requests.get")
    @patch("v6.currency_intelligence._reserve_twelve_data_pair_request_slot")
    def test_twelve_data_pair_cache_reuses_only_when_exact_primary_origin_is_present(self, reserve, get):
        from v6 import currency_intelligence as currency_module
        with currency_module._PAIR_HISTORY_CACHE_LOCK:
            currency_module._PAIR_HISTORY_CACHE.clear()
        now = pd.Timestamp("2026-12-29T06:30:00Z")
        index = pd.date_range("2026-12-24T00:00:00Z", periods=127, freq="h")
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "meta": {"symbol": "EUR/GBP"},
            "values": [
                {"datetime": stamp.strftime("%Y-%m-%d %H:%M:%S"), "close": "0.8550"}
                for stamp in reversed(index)
            ],
        }
        get.return_value = response
        expected = pd.Timestamp("2026-12-29T05:00:00Z")
        missing_expected = pd.Timestamp("2026-12-29T06:00:00Z")
        with patch.dict(os.environ, {"TWELVE_DATA_KEY": "test-key"}):
            first, first_meta = _fetch_twelve_data_pair(
                "EURGBP", "H1", now=now, expected_latest_timestamp=expected,
            )
            second, second_meta = _fetch_twelve_data_pair(
                "EURGBP", "H1", now=now, expected_latest_timestamp=expected,
            )
            third, third_meta = _fetch_twelve_data_pair(
                "EURGBP", "H1", now=now, expected_latest_timestamp=missing_expected,
            )
        self.assertEqual(len(first), len(second))
        self.assertEqual(first_meta["cache"]["status"], "miss")
        self.assertEqual(second_meta["cache"]["status"], "hit")
        self.assertEqual(third_meta["cache"]["status"], "miss")
        self.assertEqual(third_meta["cache"]["primary_origin_alignment"], "missing_exact_primary_origin")
        self.assertEqual(get.call_count, 2)
        self.assertEqual(reserve.call_count, 2)
        with currency_module._PAIR_HISTORY_CACHE_LOCK:
            currency_module._PAIR_HISTORY_CACHE.clear()

    @patch("v6.currency_intelligence.requests.get")
    @patch("v6.currency_intelligence._reserve_twelve_data_pair_request_slot")
    @patch("v6.twelvedata._start_cooldown")
    def test_currency_pair_429_enters_shared_provider_cooldown(self, cooldown, reserve, get):
        from v6.twelvedata import TwelveDataRateLimitError
        response = Mock()
        response.status_code = 429
        response.headers = {"Retry-After": "120"}
        response.text = "rate limit exceeded"
        response.json.return_value = {"message": "rate limit exceeded"}
        get.return_value = response
        with patch.dict(os.environ, {"TWELVE_DATA_KEY": "test-key"}):
            with self.assertRaises(TwelveDataRateLimitError):
                _fetch_twelve_data_pair("EURGBP", "H1")
        reserve.assert_called_once_with()
        cooldown.assert_called_once()
        get.assert_called_once()

    def test_fetch_pair_uses_twelve_data_when_long_biquote_history_misses_exact_origin(self):
        index = pd.date_range("2026-12-01T00:00:00Z", periods=500, freq="h")
        biquote = pd.Series(np.linspace(0.85, 0.86, 500), index=index)
        td_index = pd.date_range("2026-12-22T00:00:00Z", periods=170, freq="h")
        td = pd.Series(np.linspace(0.85, 0.855, 170), index=td_index)
        expected = td_index[-1]
        with patch(
            "v6.currency_intelligence._fetch_biquote_pair",
            return_value=(biquote, {"provider": "BiQuote", "provider_family": "biquote", "observations": 500}),
        ), patch(
            "v6.currency_intelligence._fetch_twelve_data_pair",
            return_value=(td, {"provider": "Twelve Data", "provider_family": "twelve_data", "observations": 170}),
        ):
            selected, metadata = fetch_pair_history(
                "EURGBP", "H1", expected_latest_timestamp=expected,
            )
        self.assertEqual(metadata["provider"], "Twelve Data")
        self.assertEqual(selected.index[-1], expected)
        self.assertEqual(metadata["primary_origin_alignment"], "exact")
        self.assertNotIn("BiQuote", metadata.get("history_sources", []))

    def test_biquote_epoch_milliseconds_are_parsed(self):
        start = 1735689600000
        payload = {"bars": [
            {"openTime": start + i * 3600000, "close": str(1.08 + i * 0.00001), "isOpen": False}
            for i in range(120)
        ]}
        parsed = _parse_biquote("EURGBP", payload)
        self.assertEqual(parsed.index[0], pd.Timestamp("2025-01-01T00:00:00Z"))
        self.assertEqual(len(parsed), 120)


    def test_latest_pair_source_snapshot_requires_exact_primary_candle_timestamp(self):
        origin = self.index[-1]
        histories = {
            "EURGBP": pd.Series([0.85, 0.851], index=[self.index[-2], origin]),
            "USDJPY": pd.Series([149.1], index=[origin + pd.Timedelta(hours=1)]),
            "EURJPY": pd.Series([162.2], index=[origin.tz_localize(None)]),
        }
        observations, providers = _latest_aligned_pair_source_observations(
            histories,
            origin,
            {
                "EURGBP": {
                    "provider": "BiQuote",
                    "provider_family": "biquote",
                    "independence_status": "unverified",
                },
                "USDJPY": {"provider": "Twelve Data"},
                "EURJPY": {"provider": "Twelve Data"},
            },
        )

        self.assertEqual(
            set(observations),
            {
                "FX:EURGBP:latest_aligned_completed_bar",
                "FX:EURJPY:latest_aligned_completed_bar",
            },
        )
        self.assertEqual(
            observations["FX:EURGBP:latest_aligned_completed_bar"][0]["value"],
            0.851,
        )
        self.assertEqual(
            observations["FX:EURJPY:latest_aligned_completed_bar"][0]["observed_at"],
            origin.isoformat(),
        )
        self.assertIn(
            "per_observation_upstream_lineage_unverified",
            providers["FX:EURGBP:latest_aligned_completed_bar"],
        )

    def test_latest_pair_source_snapshot_does_not_claim_independent_provider_for_archive_only_pair(self):
        origin = self.index[-1]
        histories = {
            "EURGBP": pd.Series([0.85], index=[origin]),
        }
        observations, providers = _latest_aligned_pair_source_observations(
            histories, origin, {}
        )
        self.assertIn("FX:EURGBP:latest_aligned_completed_bar", observations)
        self.assertIn("unknown", providers["FX:EURGBP:latest_aligned_completed_bar"])
        self.assertIn(
            "per_observation_upstream_lineage_unverified",
            providers["FX:EURGBP:latest_aligned_completed_bar"],
        )


    def test_fractional_difference_weights_match_binomial_recursion(self):
        weights = _fractional_difference_weights(
            1.0, threshold=1e-6, max_window=20
        )
        np.testing.assert_allclose(weights, np.array([1.0, -1.0]), atol=1e-12)

        weights_half = _fractional_difference_weights(
            0.5, threshold=1e-4, max_window=300
        )
        self.assertAlmostEqual(weights_half[0], 1.0)
        self.assertLess(weights_half[1], 0.0)
        self.assertTrue(np.all(np.isfinite(weights_half)))
        self.assertLess(len(weights_half), 300)

    def test_fractional_difference_is_causal_under_future_price_perturbations(self):
        rng = np.random.default_rng(404)
        returns = rng.normal(0.0, 0.0005, len(self.index))
        log_price = pd.Series(
            np.log(1.08) + np.cumsum(returns), index=self.index
        )
        altered = log_price.copy()
        cutoff = 550
        altered.iloc[cutoff:] += np.linspace(
            0.0, 0.12, len(altered) - cutoff
        )

        original, metadata = _fractional_difference_fixed_width(
            log_price, 0.4, threshold=1e-4, max_window=300
        )
        changed, _ = _fractional_difference_fixed_width(
            altered, 0.4, threshold=1e-4, max_window=300
        )
        np.testing.assert_allclose(
            original.iloc[:cutoff].to_numpy(),
            changed.iloc[:cutoff].to_numpy(),
            equal_nan=True,
            atol=1e-12,
        )
        self.assertTrue(metadata["causal"])
        self.assertFalse(metadata["uses_future_observations"])
        self.assertEqual(metadata["weight_count"], len(_fractional_difference_weights(
            0.4, threshold=1e-4, max_window=300
        )))

    def test_fractional_currency_features_are_opt_in_and_preserve_timestamps(self):
        default_features, default_meta = build_currency_features(
            self.candles, self.histories
        )
        candidate_features, candidate_meta = build_currency_features(
            self.candles, self.histories, include_fractional_features=True
        )
        fractional_columns = {
            "eurusd_log_price_fracdiff_d04",
            "eurusd_log_price_fracdiff_d06",
        }
        self.assertTrue(fractional_columns.issubset(candidate_features.columns))
        self.assertTrue(fractional_columns.isdisjoint(default_features.columns))
        self.assertEqual(candidate_features.index[-1], self.index[-1])
        self.assertEqual(
            candidate_meta["fractional_differentiation"]["status"], "available"
        )
        self.assertFalse(
            candidate_meta["fractional_differentiation"]["affects_default_arena_forecast"]
        )
        self.assertEqual(
            default_meta["fractional_differentiation"]["status"], "not_enabled"
        )
        self.assertTrue(all(
            item["causal"]
            for item in candidate_meta["fractional_differentiation"]["features"]
        ))


    def test_fractional_feature_challenger_reports_paired_same_origin_ablation(self):
        class MeanRegressor:
            def fit(self, x, y):
                self.mean_ = float(np.mean(y))
                return self

            def predict(self, x):
                return np.full(len(x), self.mean_, dtype=float)

        mocked_source_meta = {
            "pair_metadata": {},
            "successful_pairs": sorted(self.histories),
            "source_independence_status": "not_assumed",
        }
        with patch(
            "v6.currency_intelligence.fetch_currency_inputs",
            return_value=(
                self.histories, mocked_source_meta, pd.DataFrame(), {"status": "empty"}
            ),
        ), patch(
            "v6.currency_intelligence._model_factories",
            return_value={"mean_model": lambda: MeanRegressor()},
        ):
            result = fit_currency_derived_forecast(
                self.candles,
                horizon_bars=24,
                timeframe="H1",
                include_fractional_features=True,
            )

        self.assertEqual(result["status"], "available")
        ablation = result["diagnostics"]["fractional_feature_ablation"]
        self.assertEqual(ablation["status"], "evaluated")
        self.assertTrue(ablation["same_training_cutoffs_and_validation_origins"])
        self.assertGreaterEqual(ablation["paired_validation_origins"], 3)
        self.assertIn("mean_model", ablation["models"])
        model_result = ablation["models"]["mean_model"]
        self.assertEqual(model_result["status"], "paired")
        self.assertEqual(
            model_result["n"], ablation["paired_validation_origins"]
        )
        self.assertIn("rmse_improvement_log_return", model_result)
        self.assertFalse(ablation["promotion_authorized"])


    def test_reference_context_reuses_cached_fred_yield_spreads(self):
        from v6.currency_intelligence import fetch_reference_context

        fred_payload = {
            "status": "available",
            "retrieved_at_utc": "2026-12-13T00:00:00+00:00",
            "cache_ttl_seconds": 900,
            "series": {
                "broad_usd_trade_weighted_index": {
                    "status": "available",
                    "observations": [
                        {"observation_date": "2026-12-11T00:00:00+00:00", "value": 120.0},
                        {"observation_date": "2026-12-12T00:00:00+00:00", "value": 121.0},
                    ],
                },
            },
            "derived_factors": {
                "us_minus_euro_10y_yield_spread": {
                    "status": "available_context_only",
                    "observations": [{
                        "observation_month": "2026-10",
                        "available_at": "2026-11-15T00:00:00+00:00",
                        "spread_percentage_points": 1.25,
                    }],
                },
                "us_minus_euro_3m_rate_spread": {
                    "status": "available_context_only",
                    "observations": [{
                        "observation_month": "2026-10",
                        "available_at": "2026-11-15T00:00:00+00:00",
                        "spread_percentage_points": 0.75,
                    }],
                },
            },
            "persistence": {
                "series_ids": {
                    "us_10y_treasury_yield": "FRED:DGS10",
                    "euro_area_10y_government_yield": "FRED:IRLTLT01EZM156N",
                    "us_3m_treasury_bill": "FRED:TB3MS",
                    "euro_area_3m_interbank_rate": "FRED:IR3TIB01EZM156N",
                },
                "snapshot_ids": {
                    "us_10y_treasury_yield": "snap-dgs10",
                    "euro_area_10y_government_yield": "snap-eu10y",
                    "us_3m_treasury_bill": "snap-tb3ms",
                    "euro_area_3m_interbank_rate": "snap-eu3m",
                },
            },
        }
        from v6 import currency_intelligence as currency_module
        with currency_module._REFERENCE_CONTEXT_CACHE_LOCK:
            currency_module._REFERENCE_CONTEXT_CACHE = None
        with patch(
            "v6.currency_intelligence.requests.get",
            side_effect=TimeoutError("ECB temporary outage"),
        ), patch(
            "v6.macro_live._fetch_fred_context",
            return_value=fred_payload,
        ) as shared_fred:
            reference, metadata = fetch_reference_context()

        self.assertIn("fred_usd_broad_return", reference.columns)
        self.assertIn("fred_us_minus_euro_10y_yield_spread", reference.columns)
        self.assertIn("fred_us_minus_euro_3m_rate_spread", reference.columns)
        self.assertEqual(
            reference["fred_us_minus_euro_10y_yield_spread"].dropna().iloc[0],
            1.25,
        )
        self.assertEqual(
            metadata["sources"]["fred_macro_differentials"]["source_series_ids"][
                "us_minus_euro_10y_yield_spread"
            ],
            ["FRED:DGS10", "FRED:IRLTLT01EZM156N"],
        )
        self.assertEqual(
            metadata["sources"]["fred_macro_differentials"]["availability_rules"]["monthly_rate_spreads"],
            "matched monthly averages available after month plus one calendar month plus 15 days",
        )
        self.assertIn(
            "not independent confirmations",
            metadata["sources"]["fred_macro_differentials"]["lineage"],
        )
        self.assertEqual(
            metadata["sources"]["fred_macro_differentials"]["factor_status"][
                "us_minus_euro_2y_yield_spread"
            ],
            "unavailable",
        )
        self.assertEqual(
            metadata["sources"]["fred_context"]["cache_ttl_seconds"], 900
        )
        shared_fred.assert_called_once()
        with currency_module._REFERENCE_CONTEXT_CACHE_LOCK:
            currency_module._REFERENCE_CONTEXT_CACHE = None

    def test_slow_context_uses_longer_age_limit_for_monthly_rate_spreads(self):
        from v6.currency_intelligence import _merge_slow_context

        index = pd.date_range(
            "2026-01-01", periods=90 * 24, freq="h", tz="UTC"
        )
        reference_index = pd.DatetimeIndex([index[0]])
        reference = pd.DataFrame(
            {
                "fred_us_minus_euro_10y_yield_spread": [1.25],
                "fred_usd_broad_return": [0.01],
            },
            index=reference_index,
        )
        merged = _merge_slow_context(
            pd.DataFrame(index=index), reference, index
        )

        at_20_days = index[20 * 24]
        at_20d = merged.loc[at_20_days]
        self.assertAlmostEqual(
            at_20d["fred_us_minus_euro_10y_yield_spread"], 1.25
        )
        self.assertTrue(np.isnan(at_20d["fred_usd_broad_return"]))
        self.assertGreater(
            at_20d["fred_us_minus_euro_10y_yield_spread_age_days"], 10.0
        )
        self.assertLessEqual(
            at_20d["fred_us_minus_euro_10y_yield_spread_age_days"], 75.0
        )

        at_80_days = merged.loc[index[80 * 24]]
        self.assertTrue(
            np.isnan(at_80_days["fred_us_minus_euro_10y_yield_spread"])
        )

    def test_shared_fred_context_cache_avoids_duplicate_series_fetch(self):
        from v6 import macro_live

        with macro_live._CACHE_LOCK:
            macro_live._CACHE.pop("fred:macro_context", None)
        payload = {"status": "available", "series": {}, "derived_factors": {}}
        with patch(
            "v6.macro_live._fetch_fred_context_uncached",
            return_value=payload,
        ) as uncached:
            first = macro_live._fetch_fred_context()
            second = macro_live._fetch_fred_context()
        self.assertIs(first, payload)
        self.assertIs(second, payload)
        uncached.assert_called_once()
        with macro_live._CACHE_LOCK:
            macro_live._CACHE.pop("fred:macro_context", None)


    def test_default_currency_fit_excludes_current_vintage_macro_predictors(self):
        class MeanRegressor:
            def fit(self, x, y):
                self.mean_ = float(np.mean(y))
                return self
            def predict(self, x):
                return np.full(len(x), self.mean_, dtype=float)

        reference = pd.DataFrame({
            "fred_us_minus_euro_10y_yield_spread": np.linspace(1.0, 1.5, len(self.index)),
            "fred_usd_broad_return": np.linspace(0.0, 0.1, len(self.index)),
        }, index=self.index)
        mocked_source_meta = {
            "pair_metadata": {},
            "successful_pairs": sorted(self.histories),
            "source_independence_status": "not_assumed",
        }
        with patch(
            "v6.currency_intelligence.fetch_currency_inputs",
            return_value=(
                self.histories,
                mocked_source_meta,
                reference,
                {"status": "available_current_vintage_only"},
            ),
        ), patch(
            "v6.currency_intelligence._model_factories",
            return_value={"mean_model": lambda: MeanRegressor()},
        ):
            result = fit_currency_derived_forecast(
                self.candles,
                horizon_bars=24,
                timeframe="H1",
            )
        self.assertEqual(result["status"], "available")
        diagnostics = result["diagnostics"]
        self.assertFalse(diagnostics["currency_strength"]["slow_reference_context_available"])
        self.assertEqual(
            diagnostics["slow_reference_feature_policy"]["status"],
            "excluded_until_point_in_time_vintages_verified",
        )
        self.assertFalse(diagnostics["slow_reference_feature_policy"]["included_in_default_model"])
        self.assertFalse(any(
            name.startswith("fred_") or name.startswith("ecb_")
            for name in diagnostics["currency_strength"]["features"]
        ))

    def test_rate_spread_ablation_uses_identical_origins_and_training_cutoffs(self):
        class MeanRegressor:
            def fit(self, x, y):
                self.mean_ = float(np.mean(y))
                self.n_features_ = x.shape[1]
                return self

            def predict(self, x):
                return np.full(len(x), self.mean_, dtype=float)

        reference = pd.DataFrame(
            {
                "fred_us_minus_euro_10y_yield_spread": np.linspace(
                    1.0, 1.5, len(self.index)
                ),
                "fred_us_minus_euro_3m_rate_spread": np.linspace(
                    0.5, 0.8, len(self.index)
                ),
            },
            index=self.index,
        )
        mocked_source_meta = {
            "pair_metadata": {},
            "successful_pairs": sorted(self.histories),
            "source_independence_status": "not_assumed",
        }
        with patch(
            "v6.currency_intelligence.fetch_currency_inputs",
            return_value=(
                self.histories, mocked_source_meta, reference,
                {"sources": {"fred_rate_differentials": {"status": "available"}}},
            ),
        ), patch(
            "v6.currency_intelligence._model_factories",
            return_value={"mean_model": lambda: MeanRegressor()},
        ):
            result = fit_currency_derived_forecast(
                self.candles,
                horizon_bars=24,
                timeframe="H1",
                include_rate_spread_ablation=True,
                include_unverified_slow_context_for_research=True,
            )

        self.assertEqual(result["status"], "available")
        ablation = result["diagnostics"]["rate_spread_feature_ablation"]
        self.assertEqual(ablation["status"], "evaluated")
        self.assertTrue(ablation["same_training_cutoffs_and_validation_origins"])
        self.assertGreaterEqual(ablation["paired_validation_origins"], 3)
        self.assertEqual(
            set(ablation["rate_spread_features_removed"]),
            {
                "fred_us_minus_euro_10y_yield_spread",
                "fred_us_minus_euro_3m_rate_spread",
            },
        )
        model_result = ablation["models"]["mean_model"]
        self.assertEqual(model_result["status"], "paired")
        self.assertEqual(
            model_result["n"], ablation["paired_validation_origins"]
        )
        self.assertIn("rmse_improvement_log_return", model_result)
        self.assertFalse(ablation["promotion_authorized"])


    def test_expired_rate_spread_is_missing_flagged_not_silently_neutralized(self):
        index = pd.date_range(
            "2026-01-01", periods=100 * 24, freq="h", tz="UTC"
        )
        rng = np.random.default_rng(515)
        close = 1.08 * np.exp(np.cumsum(
            rng.normal(0.0, 0.00045, len(index))
        ))
        candles = pd.DataFrame({"close": close}, index=index)
        histories = {}
        for pair in (
            "EURGBP", "EURJPY", "EURCHF", "EURAUD",
            "USDJPY", "USDCHF", "USDCAD", "GBPUSD", "AUDUSD",
        ):
            returns = rng.normal(0.0, 0.0004, len(index))
            histories[pair] = pd.Series(
                1.2 * np.exp(np.cumsum(returns)), index=index, name=pair
            )
        reference = pd.DataFrame(
            {
                "fred_us_minus_euro_10y_yield_spread": [1.25],
                "fred_us_minus_euro_3m_rate_spread": [0.75],
            },
            index=pd.DatetimeIndex([index[0]]),
        )

        features, _metadata = build_currency_features(
            candles, histories, reference, timeframe="H1"
        )
        value_column = "fred_us_minus_euro_10y_yield_spread"
        missing_column = value_column + "_missing"

        self.assertIn(value_column, features.columns)
        self.assertIn(missing_column, features.columns)
        self.assertEqual(features.iloc[60 * 24][missing_column], 0.0)
        self.assertEqual(features.iloc[60 * 24][value_column], 1.25)
        self.assertEqual(features.iloc[-1][missing_column], 1.0)
        self.assertEqual(features.iloc[-1][value_column], 0.0)


if __name__ == "__main__":
    unittest.main()