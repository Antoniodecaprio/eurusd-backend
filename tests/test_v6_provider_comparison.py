import time
import unittest
from unittest.mock import patch

import pandas as pd

from v6.provider_comparison import compare_provider_frames, fetch_provider_evidence


class ProviderComparisonTests(unittest.TestCase):
    def setUp(self):
        # Provider retrieval tests must remain offline and deterministic.
        patcher = patch("v6.provider_comparison.dukascopy_data.fetch_candles",
                        side_effect=RuntimeError("Dukascopy disabled in unit test"))
        patcher.start()
        self.addCleanup(patcher.stop)
        biquote_patcher = patch("v6.provider_comparison.biquote_data.fetch_candles",
                                side_effect=RuntimeError("BiQuote disabled in unit test"))
        biquote_patcher.start()
        self.addCleanup(biquote_patcher.stop)

    def frame(self, starts, closes=None):
        closes = closes or [1.10] * len(starts)
        return pd.DataFrame(
            {
                "Open": closes,
                "High": [value + 0.0002 for value in closes],
                "Low": [value - 0.0002 for value in closes],
                "Close": closes,
            },
            index=pd.DatetimeIndex(starts),
        )

    def test_both_providers_are_preserved_and_compared(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        result = compare_provider_frames(
            self.frame(starts, [1.10] * 4),
            self.frame(starts, [1.10006] * 4),
            "M15",
            now=pd.Timestamp("2026-11-27T09:05:00Z"),
        )
        self.assertEqual(set(result["providers"]), {"Twelve Data", "Yahoo Finance"})
        self.assertEqual(result["comparison"]["matched_candles"], 4)
        self.assertAlmostEqual(result["comparison"]["latest_close_difference_pips"], 0.6)
        self.assertEqual(result["comparison"]["status"], "compared")
        self.assertIsNotNone(result["comparison"]["close_difference_metrics"])
        self.assertIsNotNone(result["comparison"]["ohlc_difference_metrics"])
        self.assertIn("largest_ohlc_divergences", result["comparison"])
        pair = result["comparison"]["pairwise_comparisons"][0]
        self.assertEqual(pair["matched_candles"], 4)
        self.assertAlmostEqual(
            pair["close_difference_metrics"]["mean_absolute_difference_pips"], 0.6
        )
        self.assertEqual(
            pair["close_difference_metrics"]["above_tolerance_count"], 4
        )
        self.assertEqual(
            pair["close_difference_metrics"]["above_tolerance_pct"], 100.0
        )
        self.assertAlmostEqual(
            pair["ohlc_difference_metrics"]["high"]["max_absolute_difference_pips"],
            0.6,
        )
        self.assertEqual(len(pair["largest_ohlc_divergences"]["close"]), 3)

    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.provider_comparison._fetch_twelve")
    def test_twelve_data_failure_does_not_hide_yahoo(self, twelve, yahoo):
        twelve.side_effect = RuntimeError("Twelve Data unavailable")
        yahoo.return_value = self.frame(
            pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        )
        result = fetch_provider_evidence("M15", now=pd.Timestamp("2026-11-27T09:05:00Z"))
        self.assertEqual(result["providers"]["Yahoo Finance"]["status"], "available")
        self.assertEqual(result["providers"]["Twelve Data"]["status"], "unavailable")
        self.assertEqual(result["comparison"]["status"], "insufficient_provider_data")


    def test_biquote_is_included_as_a_distinct_direct_provider_pair(self):
        starts = pd.date_range("2026-12-21T08:00:00Z", periods=4, freq="15min")
        twelve = self.frame(starts, [1.1000] * 4)
        biquote = self.frame(starts, [1.10004] * 4)
        result = compare_provider_frames(
            twelve, None, "M15",
            now=pd.Timestamp("2026-12-21T09:05:00Z"),
            additional_frames={"BiQuote": biquote},
        )
        self.assertEqual(result["providers"]["BiQuote"]["status"], "available")
        self.assertEqual(result["comparison"]["status"], "compared")
        pair = next(
            item for item in result["comparison"]["pairwise_comparisons"]
            if set(item["providers"]) == {"Twelve Data", "BiQuote"}
        )
        self.assertEqual(pair["matched_candles"], 4)
        self.assertAlmostEqual(pair["latest_close_difference_pips"], 0.4)

    def test_provider_retrieval_reports_biquote_and_dukascopy_independently(self):
        starts = pd.date_range("2026-12-21T08:00:00Z", periods=4, freq="15min")
        with (
            patch("v6.provider_comparison._fetch_twelve", return_value=self.frame(starts, [1.1000] * 4)),
            patch("v6.provider_comparison._fetch_yahoo", side_effect=RuntimeError("Yahoo rate limited")),
            patch("v6.provider_comparison.dukascopy_data.fetch_candles", side_effect=RuntimeError("Dukascopy feed returned 403")),
            patch("v6.provider_comparison.biquote_data.fetch_candles", return_value=self.frame(starts, [1.10004] * 4)),
        ):
            result = fetch_provider_evidence(
                "M15", now=pd.Timestamp("2026-12-21T09:05:00Z")
            )
        self.assertEqual(result["providers"]["Twelve Data"]["status"], "available")
        self.assertEqual(result["providers"]["BiQuote"]["status"], "available")
        self.assertEqual(result["providers"]["Dukascopy"]["status"], "unavailable")
        for name in ("Twelve Data", "Yahoo Finance", "Dukascopy", "BiQuote"):
            timing = result["providers"][name]["request_timing"]
            self.assertIn(timing["status"], {"succeeded", "failed", "empty"})
            self.assertGreaterEqual(timing["request_duration_ms"], 0)
        self.assertEqual(
            result["comparison"]["sample_sufficiency"],
            "insufficient_for_series_diagnostics",
        )
        self.assertEqual(result["providers"]["Yahoo Finance"]["status"], "unavailable")
        self.assertEqual(result["comparison"]["status"], "compared")
        self.assertIn("BiQuote", result["configured_providers"])
        self.assertEqual(result["retrieval_state"], "partial")


    def test_daily_provider_comparison_includes_alpha_vantage_and_daily_intervals(self):
        dates = pd.date_range("2026-12-14T00:00:00Z", periods=5, freq="1D")
        twelve = self.frame(dates, [1.10, 1.101, 1.102, 1.103, 1.104])
        alpha = self.frame(dates, [1.1001, 1.1011, 1.1021, 1.1031, 1.1041])
        alpha.attrs["timestamp_convention"] = (
            "provider_calendar_date_label_utc_midnight_not_verified_session_open"
        )
        result = compare_provider_frames(
            twelve, None, "D1",
            now=pd.Timestamp("2026-12-20T12:00:00Z"),
            additional_frames={"Alpha Vantage": alpha},
        )
        self.assertEqual(result["providers"]["Alpha Vantage"]["status"], "available")
        alpha_provider = result["providers"]["Alpha Vantage"]
        self.assertEqual(
            alpha_provider["freshness_status"],
            "daily_session_boundary_unverified",
        )
        self.assertFalse(alpha_provider["quality"]["comparison_sample_ready"])
        self.assertFalse(alpha_provider["quality"]["evaluation_sample_ready"])
        self.assertIsNone(alpha_provider["quality"]["age_seconds"])
        self.assertIsNone(alpha_provider["quality"]["stale"])
        self.assertFalse(alpha_provider["quality"]["ready"])
        self.assertFalse(alpha_provider["quality"]["daily_session_boundary_verified"])
        pair = next(
            item for item in result["comparison"]["pairwise_comparisons"]
            if set(item["providers"]) == {"Twelve Data", "Alpha Vantage"}
        )
        self.assertEqual(pair["matched_candles"], 5)
        self.assertAlmostEqual(pair["latest_close_difference_pips"], 1.0)
        self.assertEqual(
            result["comparison"]["status"],
            "diagnostic_only_unaligned_daily_reference",
        )
        self.assertEqual(result["comparison"]["reference_pair"], [])
        self.assertEqual(result["comparison"]["matched_candles"], 0)
        row = result["providers"]["Alpha Vantage"]["observations"][-1]
        self.assertIsNone(row["candle_close_utc"])
        self.assertEqual(
            row["timestamp_semantics"],
            "provider_calendar_date_label_not_verified_session_open",
        )
        self.assertEqual(row["timeframe"], "D1")
        self.assertEqual(
            result["comparison"]["timestamp_match_basis"],
            "exact_provider_calendar_date_labels; daily session boundaries are not verified",
        )

    def test_daily_provider_retrieval_includes_alpha_and_does_not_call_dukascopy(self):
        dates = pd.date_range("2026-12-14T00:00:00Z", periods=5, freq="1D")
        twelve = self.frame(dates, [1.10] * 5)
        alpha = self.frame(dates, [1.1001] * 5)
        biquote = self.frame(dates, [1.1002] * 5)
        yahoo = self.frame(dates, [1.1003] * 5)
        with (
            patch("v6.provider_comparison._fetch_twelve", return_value=twelve),
            patch("v6.provider_comparison._fetch_yahoo", return_value=yahoo),
            patch("v6.provider_comparison.alpha_vantage.is_configured", return_value=True),
            patch("v6.provider_comparison.alpha_vantage.fetch_daily_candles", return_value=alpha),
            patch("v6.provider_comparison.biquote_data.fetch_candles", return_value=biquote),
            patch("v6.provider_comparison.dukascopy_data.fetch_candles") as dukascopy,
        ):
            result = fetch_provider_evidence(
                "D1", now=pd.Timestamp("2026-12-20T12:00:00Z")
            )
        self.assertIn("Alpha Vantage", result["configured_providers"])
        self.assertIn("BiQuote", result["configured_providers"])
        self.assertNotIn("Dukascopy", result["configured_providers"])
        self.assertEqual(result["providers"]["Alpha Vantage"]["status"], "available")
        self.assertEqual(result["retrieval_state"], "complete")
        for name in ("Twelve Data", "Yahoo Finance", "BiQuote", "Alpha Vantage"):
            timing = result["providers"][name]["request_timing"]
            self.assertEqual(timing["status"], "succeeded")
            self.assertGreaterEqual(timing["request_duration_ms"], 0)
        self.assertEqual(
            result["comparison"]["sample_sufficiency"],
            "insufficient_for_series_diagnostics",
        )
        dukascopy.assert_not_called()


    def test_partial_provider_lookback_is_not_reported_as_complete(self):
        dates = pd.date_range("2026-12-14T00:00:00Z", periods=5, freq="1D")
        twelve = self.frame(dates, [1.10, 1.101, 1.102, 1.103, 1.104])
        dukascopy = self.frame(dates, [1.1001, 1.1011, 1.1021, 1.1031, 1.1041])
        dukascopy.attrs["history_completeness"] = "partial"
        result = compare_provider_frames(
            twelve, None, "D1",
            now=pd.Timestamp("2026-12-20T12:00:00Z"),
            additional_frames={"Dukascopy": dukascopy},
        )
        self.assertEqual(result["providers"]["Dukascopy"]["status"], "available")
        self.assertEqual(
            result["providers"]["Dukascopy"]["data_completeness_status"],
            "partial",
        )
        self.assertFalse(result["providers"]["Dukascopy"]["quality"]["ready"])
        self.assertFalse(result["providers"]["Dukascopy"]["quality"]["history_window_complete"])
        self.assertFalse(result["providers"]["Dukascopy"]["quality"]["comparison_sample_ready"])
        self.assertFalse(result["providers"]["Dukascopy"]["quality"]["evaluation_sample_ready"])

    def test_pairwise_metrics_use_all_exact_timestamp_matches(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        left = self.frame(starts, [1.10, 1.10, 1.10, 1.10])
        right = self.frame(starts, [1.10, 1.10006, 1.10008, 1.10])
        result = compare_provider_frames(
            left, right, "M15", now=pd.Timestamp("2026-11-27T09:05:00Z")
        )
        pair = result["comparison"]["pairwise_comparisons"][0]
        metrics = pair["close_difference_metrics"]
        self.assertEqual(pair["matched_candles"], 4)
        self.assertAlmostEqual(metrics["mean_signed_difference_pips"], -0.35)
        self.assertAlmostEqual(metrics["mean_absolute_difference_pips"], 0.35)
        self.assertAlmostEqual(metrics["max_absolute_difference_pips"], 0.8)
        self.assertEqual(metrics["above_tolerance_count"], 2)
        self.assertEqual(metrics["above_tolerance_pct"], 50.0)
        self.assertEqual(
            pair["largest_ohlc_divergences"]["close"][0]["candle_open_utc"],
            starts[2].isoformat(),
        )

    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.provider_comparison._fetch_twelve")
    def test_yahoo_failure_does_not_hide_twelve_data(self, twelve, yahoo):
        twelve.return_value = self.frame(
            pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        )
        yahoo.side_effect = RuntimeError("Yahoo unavailable")
        result = fetch_provider_evidence("M15", now=pd.Timestamp("2026-11-27T09:05:00Z"))
        self.assertEqual(result["providers"]["Twelve Data"]["status"], "available")
        self.assertEqual(result["providers"]["Yahoo Finance"]["status"], "unavailable")

    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.provider_comparison._fetch_twelve")
    def test_both_provider_failures_are_reported_without_prices(self, twelve, yahoo):
        twelve.side_effect = RuntimeError("Twelve Data unavailable")
        yahoo.side_effect = RuntimeError("Yahoo unavailable")
        result = fetch_provider_evidence("M15", now=pd.Timestamp("2026-11-27T09:05:00Z"))
        self.assertEqual(result["comparison"]["status"], "unavailable")
        self.assertIsNone(result["comparison"]["latest_close_difference_pips"])
        self.assertEqual(result["providers"]["Twelve Data"]["observations"], [])
        self.assertEqual(result["providers"]["Yahoo Finance"]["observations"], [])

    def test_different_candle_timestamps_are_not_matched(self):
        a = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        b = pd.date_range("2026-11-27T08:15:00Z", periods=4, freq="15min")
        result = compare_provider_frames(self.frame(a), self.frame(b), "M15",
                                         now=pd.Timestamp("2026-11-27T09:30:00Z"))
        self.assertEqual(result["comparison"]["matched_candles"], 3)
        self.assertNotEqual(
            result["providers"]["Twelve Data"]["observations"][-1]["candle_open_utc"],
            result["providers"]["Yahoo Finance"]["observations"][-1]["candle_open_utc"],
        )

    def test_incomplete_candles_are_excluded(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=5, freq="15min")
        result = compare_provider_frames(self.frame(starts), self.frame(starts), "M15",
                                         now=pd.Timestamp("2026-11-27T09:00:00Z"))
        self.assertEqual(len(result["providers"]["Twelve Data"]["observations"]), 4)

    def test_invalid_ohlc_rows_are_rejected(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        invalid = self.frame(starts)
        invalid.loc[starts[1], "High"] = 1.0
        result = compare_provider_frames(invalid, self.frame(starts), "M15",
                                         now=pd.Timestamp("2026-11-27T09:05:00Z"))
        self.assertEqual(result["providers"]["Twelve Data"]["quality"]["invalid_count"], 1)
        self.assertEqual(result["comparison"]["matched_candles"], 3)

    def test_one_provider_never_produces_consensus(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        result = compare_provider_frames(self.frame(starts), None, "M15",
                                         now=pd.Timestamp("2026-11-27T09:05:00Z"))
        self.assertEqual(result["comparison"]["status"], "insufficient_provider_data")
        self.assertIsNone(result["comparison"]["consensus_close"])
        
    def test_disagreement_is_reported_not_resolved_by_averaging(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        result = compare_provider_frames(self.frame(starts), self.frame(starts, [1.101] * 4),
                                         "M15", now=pd.Timestamp("2026-11-27T09:05:00Z"))
        self.assertGreater(result["comparison"]["latest_close_difference_pips"], 1.0)
        self.assertIsNone(result["comparison"]["consensus_close"])


    def test_m15_deviation_within_tolerance_is_classified_without_hiding_value(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        result = compare_provider_frames(
            self.frame(starts), self.frame(starts, [1.10005] * 4), "M15",
            now=pd.Timestamp("2026-11-27T09:05:00Z"),
        )
        comparison = result["comparison"]
        self.assertEqual(comparison["deviation_status"], "within_tolerance")
        self.assertAlmostEqual(comparison["latest_close_difference_pips"], 0.5)
        self.assertEqual(comparison["deviation_tolerance_pips"], 0.5)

    def test_m15_deviation_above_tolerance_is_flagged_not_rejected(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        result = compare_provider_frames(
            self.frame(starts), self.frame(starts, [1.10006] * 4), "M15",
            now=pd.Timestamp("2026-11-27T09:05:00Z"),
        )
        comparison = result["comparison"]
        self.assertEqual(comparison["deviation_status"], "above_tolerance")
        self.assertAlmostEqual(comparison["latest_close_difference_pips"], 0.6)
        self.assertEqual(comparison["matched_candles"], 4)
        self.assertIsNone(comparison["consensus_close"])

    def test_h1_uses_its_own_deviation_tolerance(self):
        starts = pd.date_range("2026-11-27T04:00:00Z", periods=4, freq="1h")
        result = compare_provider_frames(
            self.frame(starts), self.frame(starts, [1.10009] * 4), "H1",
            now=pd.Timestamp("2026-11-27T09:00:00Z"),
        )
        comparison = result["comparison"]
        self.assertEqual(comparison["deviation_status"], "within_tolerance")
        self.assertEqual(comparison["deviation_tolerance_pips"], 1.0)

    def test_no_deviation_classification_without_matching_candles(self):
        a = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        b = pd.date_range("2026-11-27T10:00:00Z", periods=4, freq="15min")
        result = compare_provider_frames(
            self.frame(a), self.frame(b), "M15",
            now=pd.Timestamp("2026-11-27T11:00:00Z"),
        )
        self.assertEqual(result["comparison"]["deviation_status"], "not_comparable")
        self.assertIsNone(result["comparison"]["deviation_tolerance_pips"])
        self.assertIsNone(result["comparison"]["close_difference_metrics"])
        self.assertIsNone(result["comparison"]["ohlc_difference_metrics"])
        self.assertEqual(result["comparison"]["largest_ohlc_divergences"], {})



    def test_response_caps_each_provider_at_200_but_compares_full_series(self):
        starts = pd.date_range("2026-11-23T00:00:00Z", periods=250, freq="15min")
        left = self.frame(starts, [1.10] * 250)
        right = self.frame(starts, [1.10006] * 250)
        result = compare_provider_frames(
            left, right, "M15",
            now=pd.Timestamp("2026-11-25T20:00:00Z"),
        )
        for provider in ("Twelve Data", "Yahoo Finance"):
            payload = result["providers"][provider]
            self.assertEqual(payload["total_observations"], 250)
            self.assertEqual(payload["observations_returned"], 200)
            self.assertTrue(payload["observations_truncated"])
            self.assertEqual(len(payload["observations"]), 200)
        self.assertEqual(result["comparison"]["matched_candles"], 250)
        self.assertAlmostEqual(result["comparison"]["latest_close_difference_pips"], 0.6)
        self.assertTrue(result["comparison"]["comparison_uses_full_series"])
        self.assertEqual(result["comparison"]["provider_observation_response_limit"], 200)

    def test_environment_tolerance_override_is_used(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        with patch.dict("os.environ", {"EURUSD_PROVIDER_TOLERANCE_M15_PIPS": "0.7"}):
            result = compare_provider_frames(
                self.frame(starts), self.frame(starts, [1.10006] * 4), "M15",
                now=pd.Timestamp("2026-11-27T09:05:00Z"),
            )
        self.assertEqual(result["comparison"]["deviation_tolerance_pips"], 0.7)
        self.assertEqual(result["comparison"]["deviation_status"], "within_tolerance")

    def test_invalid_environment_tolerance_uses_default(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        with patch.dict("os.environ", {"EURUSD_PROVIDER_TOLERANCE_M15_PIPS": "not-a-number"}):
            result = compare_provider_frames(
                self.frame(starts), self.frame(starts, [1.10006] * 4), "M15",
                now=pd.Timestamp("2026-11-27T09:05:00Z"),
            )
        self.assertEqual(result["comparison"]["deviation_tolerance_pips"], 0.5)
        self.assertEqual(result["comparison"]["deviation_status"], "above_tolerance")

    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.provider_comparison._fetch_twelve")
    def test_yahoo_timeout_is_bounded_and_twelve_data_is_preserved(self, twelve, yahoo):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="1h")
        twelve.return_value = self.frame(starts)
        def delayed_timeout(*args):
            time.sleep(0.20)  # controlled stand-in for the provider's 12s timeout
            raise TimeoutError("Yahoo request timed out")
        yahoo.side_effect = delayed_timeout
        started = time.perf_counter()
        result = fetch_provider_evidence("H1", now=pd.Timestamp("2026-11-27T13:00:00Z"))
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 0.75)
        self.assertEqual(result["providers"]["Twelve Data"]["status"], "available")
        self.assertEqual(result["providers"]["Yahoo Finance"]["status"], "timeout")
        self.assertEqual(len(result["providers"]["Twelve Data"]["observations"]), 4)
        self.assertEqual(result["retrieval_state"], "partial")

    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.provider_comparison._fetch_twelve")
    def test_provider_evidence_global_deadline_preserves_completed_sources(self, twelve, yahoo):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="1h")
        twelve.return_value = self.frame(starts)
        def slow_yahoo(*args):
            time.sleep(0.20)
            return self.frame(starts, [1.1001] * 4)
        yahoo.side_effect = slow_yahoo

        with patch("v6.provider_comparison.PROVIDER_FETCH_TIMEOUT_SECONDS", 0.05):
            started = time.perf_counter()
            result = fetch_provider_evidence(
                "H1", now=pd.Timestamp("2026-11-27T13:00:00Z")
            )
            elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 0.75)
        self.assertEqual(result["providers"]["Twelve Data"]["status"], "available")
        self.assertEqual(result["providers"]["Yahoo Finance"]["status"], "timeout")
        self.assertEqual(result["retrieval_state"], "partial")
        self.assertIn("deadline", result["providers"]["Yahoo Finance"]["error"])
        self.assertGreaterEqual(result["comparison_duration_ms"], 0.0)
        # Let the deliberately slow stand-in finish so the test leaves no
        # long-running worker behind.
        time.sleep(0.20)

    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.provider_comparison._fetch_twelve")
    def test_yahoo_http_error_preserves_twelve_data_as_partial(self, twelve, yahoo):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="1h")
        twelve.return_value = self.frame(starts)
        yahoo.side_effect = __import__("requests").HTTPError("Yahoo HTTP 503")
        result = fetch_provider_evidence("H1", now=pd.Timestamp("2026-11-27T13:00:00Z"))
        self.assertEqual(result["providers"]["Twelve Data"]["status"], "available")
        self.assertEqual(result["providers"]["Yahoo Finance"]["status"], "unavailable")
        self.assertIn("HTTPError", result["providers"]["Yahoo Finance"]["error"])
        self.assertEqual(len(result["providers"]["Twelve Data"]["observations"]), 4)
        self.assertEqual(result["retrieval_state"], "partial")




    @patch("v6.provider_comparison._fetch_synthetic_route")
    @patch("v6.provider_comparison._fetch_h4_dukascopy")
    @patch("v6.provider_comparison._fetch_h4_yahoo")
    @patch("v6.provider_comparison._fetch_h4_twelve")
    def test_h4_provider_evidence_includes_synthetic_routes_as_data_sources(
        self, twelve, yahoo, duka, synthetic
    ):
        starts = pd.date_range("2026-12-14T00:00:00Z", periods=160, freq="4h")
        for mock in (twelve, yahoo, duka):
            mock.return_value = self.frame(starts)
        synthetic_frame = self.frame(starts, [1.10004] * len(starts))
        synthetic_frame.attrs.update({
            "source": "BiQuote synthetic EUR/USD GBP cross",
            "provider_family": "biquote_synthetic_cross",
            "synthetic_route": "GBP",
            "source_independence_status": "not_verified_by_route_diversity",
        })
        def synthetic_route_loader(timeframe, route):
            selected = synthetic_frame.copy()
            selected.attrs = dict(synthetic_frame.attrs)
            selected.attrs["synthetic_route"] = route
            selected.attrs["source"] = f"BiQuote synthetic EUR/USD {route} cross"
            return selected

        synthetic.side_effect = synthetic_route_loader
        result = fetch_provider_evidence(
            "H4", now=pd.Timestamp("2026-12-16T13:00:00Z")
        )
        name = "BiQuote synthetic GBP route"
        self.assertEqual(result["providers"][name]["status"], "available")
        self.assertEqual(
            result["providers"][name]["data_semantics"]["synthetic_route"], "GBP"
        )
        synthetic.assert_any_call("H4", "GBP")


    def test_d1_synthetic_sources_are_diagnostic_not_session_aligned_reference(self):
        starts = pd.date_range("2026-12-14T00:00:00Z", periods=3, freq="1D")
        direct = self.frame(starts, [1.1000, 1.1010, 1.1020])
        biquote = self.frame(starts, [1.1001, 1.1011, 1.1021])
        synthetic = self.frame(starts, [1.1002, 1.1012, 1.1022])
        synthetic.attrs.update({
            "source": "BiQuote synthetic EUR/USD CHF cross",
            "provider_family": "biquote_synthetic_cross",
            "synthetic_route": "CHF",
            "source_independence_status": "not_verified_by_route_diversity",
            "timestamp_convention": "utc_calendar_day_open_not_verified_broker_session",
            "daily_session_alignment": "UTC_calendar_day_not_verified_broker_New_York_close",
        })

        def synthetic_route_loader(timeframe, route):
            selected = synthetic.copy()
            selected.attrs = dict(synthetic.attrs)
            selected.attrs["synthetic_route"] = route
            return selected

        with patch("v6.provider_comparison._fetch_twelve", return_value=direct), \
             patch("v6.provider_comparison._fetch_yahoo", return_value=direct), \
             patch("v6.provider_comparison.biquote_data.fetch_candles", return_value=biquote), \
             patch("v6.provider_comparison.alpha_vantage.is_configured", return_value=False), \
             patch("v6.provider_comparison._fetch_synthetic_route", side_effect=synthetic_route_loader):
            result = fetch_provider_evidence(
                "D1", now=pd.Timestamp("2026-12-16T12:00:00Z")
            )
        provider = result["providers"]["BiQuote synthetic CHF route"]
        self.assertEqual(provider["status"], "available")
        self.assertEqual(provider["freshness_status"], "daily_session_boundary_unverified")
        self.assertFalse(provider["quality"]["comparison_sample_ready"])
        self.assertEqual(result["comparison"]["reference_pair"], ["Twelve Data", "BiQuote"])
        self.assertTrue(any(
            "BiQuote synthetic CHF route" in pair["providers"]
            for pair in result["comparison"]["pairwise_comparisons"]
        ))


if __name__ == "__main__":
    unittest.main()
