import unittest

import pandas as pd

from v6.data_quality import _candle_in_fx_session, normalise_candles, resample_completed


class CandleQualityTests(unittest.TestCase):
    def make_frame(self, starts, prices=None):
        prices = prices or [1.10] * len(starts)
        return pd.DataFrame(
            {
                "Open": prices,
                "High": [p + 0.001 for p in prices],
                "Low": [p - 0.001 for p in prices],
                "Close": prices,
            },
            index=pd.DatetimeIndex(starts),
        )

    def test_incomplete_m15_candle_is_removed(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=8, freq="15min")
        frame = self.make_frame(starts)
        cleaned, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-27T09:52:00Z"),
            minimum_candles=1,
        )
        self.assertEqual(cleaned.index[-1], pd.Timestamp("2026-11-27T09:30:00Z"))
        self.assertFalse(quality.stale)

    def test_duplicate_and_invalid_ohlc_rows_are_removed(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        frame = self.make_frame(starts)
        frame = pd.concat([frame, frame.iloc[[-1]]])
        frame.loc[starts[1], "High"] = 1.0  # Below open/close: invalid envelope.
        cleaned, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-27T09:00:00Z"),
            minimum_candles=1,
        )
        self.assertEqual(quality.duplicate_count, 1)
        self.assertEqual(quality.invalid_count, 1)
        self.assertEqual(len(cleaned), 3)

    def test_resampling_rejects_partial_h1_bars(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=7, freq="15min")
        frame = self.make_frame(starts)
        hourly = resample_completed(
            frame, "M15", "H1", now=pd.Timestamp("2026-11-27T09:52:00Z")
        )
        self.assertEqual(len(hourly), 1)
        self.assertEqual(hourly.index[0], pd.Timestamp("2026-11-27T08:00:00Z"))


    def test_resampling_accepts_provider_title_case_columns(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        frame = self.make_frame(starts)
        hourly = resample_completed(
            frame, "M15", "H1", now=pd.Timestamp("2026-11-27T09:05:00Z")
        )
        self.assertEqual(len(hourly), 1)
        self.assertEqual(float(hourly.iloc[0]["close"]), 1.10)

    def test_stale_data_is_not_ready(self):
        starts = pd.date_range("2026-11-27T01:00:00Z", periods=4, freq="15min")
        frame = self.make_frame(starts)
        _, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-27T04:00:00Z"),
            minimum_candles=1,
        )
        self.assertTrue(quality.stale)
        self.assertFalse(quality.ready)

    def test_invalid_and_duplicate_rows_prevent_ready_status(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        frame = self.make_frame(starts)
        frame.loc[starts[1], "High"] = 1.0
        frame = pd.concat([frame, frame.iloc[[-1]]])
        _, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-27T09:00:00Z"),
            minimum_candles=1,
        )
        self.assertFalse(quality.ready)
        self.assertEqual(quality.duplicate_count, 1)
        self.assertEqual(quality.invalid_count, 1)

    def test_weekend_gaps_are_diagnostic_not_automatic_failure(self):
        starts = list(pd.date_range("2026-11-27T18:00:00Z", periods=4, freq="15min"))
        starts += list(pd.date_range("2026-11-30T00:00:00Z", periods=4, freq="15min"))
        frame = self.make_frame(starts)
        _, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-30T01:20:00Z"),
            minimum_candles=1,
        )
        self.assertGreater(quality.missing_interval_count, 0)
        self.assertIn("Weekend and major full-day FX closures are excluded", quality.as_dict()["missing_interval_interpretation"])
        self.assertTrue(quality.ready)

    def test_fallback_candles_are_never_marked_ready_for_trading(self):
        starts = pd.date_range("2026-11-25T10:00:00Z", periods=4, freq="15min")
        frame = self.make_frame(starts)
        frame.attrs.update({
            "cache_status": "stale_persisted",
            "stale_cache_fallback": True,
            "source_fetched_at_utc": "2026-11-25T11:00:00+00:00",
        })
        _, quality = normalise_candles(
            frame, "M15", "Twelve Data",
            now=pd.Timestamp("2026-11-25T11:05:00Z"),
            minimum_candles=1,
        )
        self.assertFalse(quality.stale)
        self.assertTrue(quality.source_cache_fallback)
        self.assertFalse(quality.ready)
        self.assertIn("source_cache_fallback", quality.reasons)

    def test_m15_freshness_limit_is_thirty_minutes(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=4, freq="15min")
        frame = self.make_frame(starts)
        _, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-27T09:45:00Z"),
            minimum_candles=1,
        )
        self.assertTrue(quality.stale)
        self.assertFalse(quality.ready)

    def test_saturday_provider_candles_are_removed_and_market_is_closed(self):
        starts = pd.date_range("2026-11-28T08:00:00Z", periods=8, freq="15min")
        frame = self.make_frame(starts)
        cleaned, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-28T11:00:00Z"),
            minimum_candles=1,
        )
        self.assertTrue(cleaned.empty)
        self.assertEqual(quality.session_closed_candle_count, 8)
        self.assertEqual(quality.market_session_status, "closed_weekend")
        self.assertFalse(quality.ready)
        self.assertIn("candles_outside_fx_session_removed", quality.reasons)

    def test_sunday_before_new_york_open_is_removed_but_opening_bar_is_kept(self):
        starts = pd.DatetimeIndex([
            "2026-11-29T21:30:00Z",  # 16:30 New York: market closed
            "2026-11-29T21:45:00Z",  # 16:45 New York: market closed
            "2026-11-29T22:00:00Z",  # 17:00 New York: market opens
            "2026-11-29T22:15:00Z",
        ])
        frame = self.make_frame(starts)
        cleaned, quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-29T22:35:00Z"),
            minimum_candles=1,
        )
        self.assertEqual(list(cleaned.index), list(starts[2:]))
        self.assertEqual(quality.session_closed_candle_count, 2)
        self.assertEqual(quality.market_session_status, "open")

    def test_christmas_eve_and_new_year_eve_early_closes_are_respected(self):
        cases = [
            ("2026-12-24T21:45:00Z", "2026-12-24T23:00:00Z"),
            ("2026-12-31T21:45:00Z", "2026-12-31T23:00:00Z"),
        ]
        for candle_open, now in cases:
            starts = pd.DatetimeIndex([
                candle_open,
                (pd.Timestamp(candle_open) + pd.Timedelta(minutes=15)).isoformat(),
            ])
            frame = self.make_frame(starts)
            cleaned, quality = normalise_candles(
                frame, "M15", "unit-test",
                now=pd.Timestamp(now),
                minimum_candles=1,
            )
            # The candle before 17:00 New York may complete; the 17:00 bar is excluded.
            self.assertEqual(len(cleaned), 1)
            self.assertEqual(quality.market_session_status, "closed_holiday")
            self.assertEqual(quality.session_closed_candle_count, 1)

    def test_christmas_and_good_friday_intraday_bars_are_removed(self):
        for day in ("2026-12-25", "2026-04-03"):
            starts = pd.date_range(f"{day}T12:00:00Z", periods=3, freq="15min")
            frame = self.make_frame(starts)
            cleaned, quality = normalise_candles(
                frame, "M15", "unit-test",
                now=pd.Timestamp(starts[-1] + pd.Timedelta(minutes=15)),
                minimum_candles=1,
            )
            self.assertTrue(cleaned.empty, day)
            self.assertEqual(quality.session_closed_candle_count, 3, day)

    def test_stale_after_intervals_override_is_applied(self):
        starts = pd.date_range("2026-11-27T10:00:00Z", periods=4, freq="15min")
        frame = self.make_frame(starts)
        _, default_quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-27T12:00:00Z"),
            minimum_candles=1,
        )
        _, extended_quality = normalise_candles(
            frame, "M15", "unit-test",
            now=pd.Timestamp("2026-11-27T12:00:00Z"),
            stale_after_intervals=12,
            minimum_candles=1,
        )
        self.assertTrue(default_quality.stale)
        self.assertFalse(extended_quality.stale)

    def test_partial_provider_history_is_not_forecast_ready(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=8, freq="1h")
        frame = self.make_frame(starts)
        frame.attrs["history_completeness"] = "partial"
        cleaned, quality = normalise_candles(
            frame, "H1", "Dukascopy historical bid/ask ticks",
            now=pd.Timestamp("2026-11-27T17:00:00Z"),
            minimum_candles=1,
        )
        self.assertEqual(len(cleaned), 8)
        self.assertFalse(quality.ready)
        self.assertFalse(quality.history_window_complete)
        self.assertIn(
            "provider_history_window_partially_retrieved",
            quality.reasons,
        )

    def test_complete_provider_history_is_reported_without_changing_readiness(self):
        starts = pd.date_range("2026-11-27T08:00:00Z", periods=8, freq="1h")
        frame = self.make_frame(starts)
        frame.attrs["history_completeness"] = "complete_for_requested_lookback"
        _, quality = normalise_candles(
            frame, "H1", "Dukascopy historical bid/ask ticks",
            now=pd.Timestamp("2026-11-27T17:00:00Z"),
            minimum_candles=1,
        )
        self.assertTrue(quality.ready)
        self.assertTrue(quality.history_window_complete)
        self.assertNotIn(
            "provider_history_window_partially_retrieved",
            quality.reasons,
        )


    def test_vectorized_fx_session_mask_matches_reference_across_dst_and_holidays(self):
        spans = [
            pd.date_range("2026-03-06T00:00:00Z", "2026-03-12T00:00:00Z", freq="1h"),
            pd.date_range("2026-10-30T00:00:00Z", "2026-11-05T00:00:00Z", freq="1h"),
            pd.date_range("2026-12-23T00:00:00Z", "2027-01-03T00:00:00Z", freq="1h"),
        ]
        starts = pd.DatetimeIndex(sorted(set().union(*(set(span) for span in spans))))
        frame = self.make_frame(starts)
        now = pd.Timestamp("2027-01-05T12:00:00Z")
        cleaned, quality = normalise_candles(
            frame, "H1", "unit-test", now=now, minimum_candles=1
        )
        expected = [
            stamp for stamp in starts
            if _candle_in_fx_session(stamp, "H1")
            and stamp + pd.Timedelta(hours=1) <= now
        ]
        self.assertEqual(list(cleaned.index), expected)
        self.assertEqual(
            quality.session_closed_candle_count,
            len(starts) - len(expected),
        )


if __name__ == "__main__":
    unittest.main()
