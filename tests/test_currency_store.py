import os
import unittest
from unittest.mock import patch, Mock

import pandas as pd

from v6.currency_store import (
    load_currency_histories, merge_currency_histories,
    persist_currency_histories,
)


class CurrencyStoreTests(unittest.TestCase):
    def test_merge_prefers_live_observation_on_timestamp_collision(self):
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        archived = {"EURGBP": pd.Series([0.85, 0.86], index=[
            stamp, stamp + pd.Timedelta(hours=1)], name="EURGBP")}
        live = {"EURGBP": pd.Series([0.851], index=[stamp], name="EURGBP")}
        merged = merge_currency_histories(live, archived)["EURGBP"]
        self.assertEqual(float(merged.loc[stamp]), 0.851)
        self.assertEqual(len(merged), 2)

    def test_archive_disabled_is_non_blocking(self):
        with patch.dict(os.environ, {"SUPABASE_URL": "", "SUPABASE_SERVICE_ROLE_KEY": ""}):
            result = persist_currency_histories({}, {}, "H1")
            loaded, metadata = load_currency_histories(["EURGBP"], "H1")
        self.assertEqual(result["status"], "not_configured")
        self.assertEqual(loaded, {})
        self.assertEqual(metadata["status"], "not_configured")

    @patch("v6.currency_store.requests.get")
    def test_archive_loads_paginated_rows(self, get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [
            {"observed_at": "2026-01-01T00:00:00Z", "close": 0.85, "captured_at": "2026-01-01T01:00:00Z", "provider_family": "biquote"},
            {"observed_at": "2026-01-01T01:00:00Z", "close": 0.851, "captured_at": "2026-01-01T02:00:00Z", "provider_family": "biquote"},
        ]
        get.return_value = response
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            histories, meta = load_currency_histories(["EURGBP"], "H1")
        self.assertEqual(meta["pair_read_errors"], {})
        self.assertEqual(len(histories["EURGBP"]), 2)
        self.assertEqual(meta["loaded_rows"], 2)

    @patch("v6.currency_store.requests.get")
    def test_archive_query_is_limited_to_primary_candle_window(self, get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [
            {"observed_at": "2026-01-01T00:00:00Z", "close": 0.85,
             "captured_at": "2026-01-01T01:00:00Z", "provider_family": "biquote"},
        ]
        get.return_value = response
        lower = pd.Timestamp("2026-01-01T00:00:00Z")
        upper = pd.Timestamp("2026-02-11T00:00:00Z")
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            histories, meta = load_currency_histories(
                ["EURGBP"], "H1", start_at=lower, end_at=upper,
                max_rows_per_pair=1100,
            )
        params = get.call_args.kwargs["params"]
        self.assertIn("observed_at.gte.2026-01-01", params["and"])
        self.assertIn("observed_at.lte.2026-02-11", params["and"])
        self.assertEqual(params["limit"], "1000")
        self.assertEqual(meta["max_rows_per_pair"], 1100)
        self.assertEqual(meta["pages_read"], 1)
        self.assertEqual(len(histories["EURGBP"]), 1)

    @patch("v6.currency_store.requests.get")
    def test_archive_selects_one_provider_family_containing_exact_primary_origin(self, get):
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        rows = [
            {"observed_at": (stamp + pd.Timedelta(hours=0)).isoformat(), "close": 0.8500,
             "captured_at": "2026-01-01T02:00:00Z", "provider_family": "biquote"},
            {"observed_at": (stamp + pd.Timedelta(hours=1)).isoformat(), "close": 0.8501,
             "captured_at": "2026-01-01T03:00:00Z", "provider_family": "biquote"},
            {"observed_at": (stamp + pd.Timedelta(hours=1)).isoformat(), "close": 0.8511,
             "captured_at": "2026-01-01T03:30:00Z", "provider_family": "twelve_data"},
            {"observed_at": (stamp + pd.Timedelta(hours=2)).isoformat(), "close": 0.8512,
             "captured_at": "2026-01-01T04:00:00Z", "provider_family": "twelve_data"},
        ]
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = rows
        get.return_value = response
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            histories, metadata = load_currency_histories(
                ["EURGBP"], "H1", start_at=stamp,
                end_at=stamp + pd.Timedelta(hours=2),
            )
        series = histories["EURGBP"]
        self.assertEqual(len(series), 2)
        self.assertEqual(float(series.iloc[-1]), 0.8512)
        self.assertEqual(metadata["selected_provider_family_by_pair"]["EURGBP"], "twelve_data")
        self.assertIn("one provider family per pair", metadata["lineage_policy"])

    @patch("v6.currency_store.requests.get")
    def test_archive_read_can_be_pinned_to_live_provider_family(self, get):
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [
            {"observed_at": stamp.isoformat(), "close": 0.8500,
             "captured_at": "2026-01-01T01:00:00Z", "provider_family": "biquote"},
        ]
        get.return_value = response
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            histories, metadata = load_currency_histories(
                ["EURGBP"], "H1",
                preferred_provider_families={"EURGBP": "biquote"},
            )
        self.assertIn("EURGBP", histories)
        self.assertEqual(
            get.call_args.kwargs["params"]["provider_family"],
            "eq.biquote",
        )
        self.assertEqual(metadata["selected_provider_family_by_pair"]["EURGBP"], "biquote")

    @patch("v6.currency_store.requests.get")
    def test_archive_reads_report_bounded_concurrency(self, get):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = []
        get.return_value = response
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            histories, meta = load_currency_histories(
                ["EURGBP", "EURJPY", "EURCHF", "EURUSD", "USDJPY"],
                "H1", start_at="2026-01-01T00:00:00Z",
                end_at="2026-01-02T00:00:00Z", max_workers=20,
            )
        self.assertEqual(histories, {})
        self.assertEqual(meta["read_concurrency"], 4)
        self.assertEqual(meta["pages_read"], 5)
        self.assertEqual(get.call_count, 5)

    @patch("v6.currency_store.requests.get")
    @patch("v6.currency_store.requests.post")
    def test_persisted_forecast_cache_preserves_distribution_quantiles(self, post, get):
        from v6.currency_store import save_currency_forecast, load_currency_forecast
        saved_response = Mock()
        saved_response.raise_for_status.return_value = None
        saved_response.json.return_value = [{"timeframe": "H1"}]
        saved_response.content = b"[{}]"
        post.return_value = saved_response
        forecast = {
            "status": "available",
            "median": 1.075,
            "interval_50": {"lower": 1.069, "upper": 1.081},
            "interval_90": {"lower": 1.061, "upper": 1.089},
            "probability_up": 0.57,
            "probability_down": 0.43,
            "diagnostics": {
                "promotion_state": "validation_pending_or_no_skill_vs_random_walk",
                "candidate_validation": {"regularized_linear": {"n": 4, "skill_vs_random_walk": 0.0}},
            },
        }
        cached_row = {
            "forecast": forecast,
            "issued_at": "2026-12-15T02:00:00+00:00",
            "candle_close_at": "2026-12-15T01:00:00+00:00",
            "validation_summary": forecast["diagnostics"]["candidate_validation"],
        }
        loaded_response = Mock()
        loaded_response.raise_for_status.return_value = None
        loaded_response.json.return_value = [cached_row]
        get.return_value = loaded_response
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            persisted = save_currency_forecast(
                forecast, timeframe="H1", horizon_bars=72,
                candle_close_at=cached_row["candle_close_at"],
            )
            loaded = load_currency_forecast(timeframe="H1", horizon_bars=72)
        self.assertEqual(persisted["status"], "persisted")
        self.assertEqual(loaded["forecast"]["interval_50"], forecast["interval_50"])
        self.assertEqual(loaded["forecast"]["interval_90"], forecast["interval_90"])
        self.assertEqual(loaded["forecast"]["probability_up"], forecast["probability_up"])
        self.assertEqual(
            loaded["forecast"]["diagnostics"]["promotion_state"],
            "validation_pending_or_no_skill_vs_random_walk",
        )

    @patch("v6.currency_store.requests.get")
    @patch("v6.currency_store.requests.post")
    def test_incremental_archive_writes_only_two_bar_revision_overlap_and_new_rows(self, post, get):
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        series = pd.Series(
            [0.85, 0.851, 0.852, 0.853, 0.854, 0.855],
            index=[stamp + pd.Timedelta(hours=i) for i in range(6)],
        )
        get_response = Mock()
        get_response.raise_for_status.return_value = None
        get_response.json.return_value = [{"observed_at": (stamp + pd.Timedelta(hours=4)).isoformat()}]
        get.return_value = get_response
        post_response = Mock()
        post_response.raise_for_status.return_value = None
        post.return_value = post_response
        metadata = {
            "EURGBP": {
                "provider": "Twelve Data", "provider_source": "time_series",
                "provider_family": "twelve_data",
            }
        }
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            result = persist_currency_histories({"EURGBP": series}, metadata, "H1")
        self.assertEqual(result["attempted_rows"], 3)
        self.assertEqual(result["persisted_rows"], 3)
        self.assertEqual(result["skipped_pre_watermark_rows"], 3)
        written = post.call_args.kwargs["json"]
        self.assertEqual(
            [row["observed_at"] for row in written],
            [
                (stamp + pd.Timedelta(hours=3)).isoformat(),
                (stamp + pd.Timedelta(hours=4)).isoformat(),
                (stamp + pd.Timedelta(hours=5)).isoformat(),
            ],
        )
        self.assertEqual(get.call_args.kwargs["params"]["provider_family"], "eq.twelve_data")

    @patch("v6.currency_store.requests.get", side_effect=RuntimeError("archive_read_down"))
    @patch("v6.currency_store.requests.post")
    def test_watermark_failure_skips_bulk_rewrite(self, post, get):
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        histories = {"EURGBP": pd.Series([0.85, 0.851], index=[
            stamp, stamp + pd.Timedelta(hours=1),
        ])}
        metadata = {"EURGBP": {"provider": "BiQuote", "provider_family": "biquote"}}
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            result = persist_currency_histories(histories, metadata, "H1")
        self.assertEqual(post.call_count, 0)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["pair_write_errors"]["EURGBP"], "watermark:RuntimeError")

    def test_archive_rejects_inverted_time_window(self):
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            with self.assertRaisesRegex(ValueError, "archive_window_start_after_end"):
                load_currency_histories(
                    ["EURGBP"], "H1",
                    start_at="2026-01-02T00:00:00Z",
                    end_at="2026-01-01T00:00:00Z",
                )

    @patch("v6.currency_store.requests.get")
    @patch("v6.currency_store.requests.post")
    def test_archive_writes_are_bounded_and_concurrent(self, post, get):
        import threading
        import time
        active = 0
        peak = 0
        lock = threading.Lock()

        def delayed_post(*args, **kwargs):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.03)
            with lock:
                active -= 1
            response = Mock()
            response.raise_for_status.return_value = None
            return response

        post.side_effect = delayed_post
        watermark_response = Mock()
        watermark_response.raise_for_status.return_value = None
        watermark_response.json.return_value = []
        get.return_value = watermark_response
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        histories = {
            pair: pd.Series([0.85], index=[stamp])
            for pair in ("EURGBP", "EURJPY", "EURCHF", "EURAUD", "USDJPY")
        }
        metadata = {pair: {"provider": "test", "provider_source": "test",
                           "provider_family": "test"} for pair in histories}
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            result = persist_currency_histories(histories, metadata, "H1", max_workers=20)
        self.assertEqual(post.call_count, 5)
        self.assertEqual(result["write_concurrency"], 4)
        self.assertGreater(peak, 1)
        self.assertLessEqual(peak, 4)
        self.assertEqual(result["persisted_rows"], 5)

    @patch("v6.currency_store.requests.get")
    @patch("v6.currency_store.requests.post")
    def test_archive_upserts_observations_with_provenance(self, post, get):
        response = Mock()
        response.raise_for_status.return_value = None
        post.return_value = response
        watermark_response = Mock()
        watermark_response.raise_for_status.return_value = None
        watermark_response.json.return_value = []
        get.return_value = watermark_response
        stamp = pd.Timestamp("2026-01-01T00:00:00Z")
        series = pd.Series([0.85, 0.851], index=[stamp, stamp + pd.Timedelta(hours=1)])
        metadata = {"EURGBP": {"provider": "BiQuote", "provider_source": "OHLC", "provider_family": "biquote"}}
        with patch.dict(os.environ, {
            "SUPABASE_URL": "https://example.supabase.co",
            "SUPABASE_SERVICE_ROLE_KEY": "test-key",
        }):
            result = persist_currency_histories({"EURGBP": series}, metadata, "H1")
        self.assertEqual(result["persisted_rows"], 2)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(post.call_args.kwargs["json"][0]["provider_family"], "biquote")


if __name__ == "__main__":
    unittest.main()