import unittest
from unittest.mock import Mock, patch
from datetime import datetime, timedelta, timezone

from v6.chart_range import (
    _independent,
    _monthly_review,
    calculate_likely_range,
    future_times,
    journal_and_score,
    saved_range_summary,
    _interval_score,
    _summary,
    ChartRangeStore,
    _market_open,
)


def sample_candles(count=700):
    start = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rows = []
    previous = 1.0700
    time = start
    for index in range(count):
        while not _market_open(time):
            time += timedelta(hours=1)
        close = 1.0700 + index * 0.000001 + 0.00012 * __import__("math").sin(index / 7.0)
        rows.append({
            "time": time.isoformat(),
            "open": previous,
            "high": max(previous, close) + 0.00006,
            "low": min(previous, close) - 0.00006,
            "close": close,
            "is_complete": True,
        })
        previous = close
        time += timedelta(hours=1)
    return rows


class FakeRangeStore:
    def __init__(self, records=None):
        self.records = list(records or [])
        self.insert_calls = 0
        self.score_calls = []
        self.outcomes = {}

    def get(self, key):
        row = next((row for row in self.records if all(row.get(k) == v for k, v in key.items())), None)
        if row is None:
            return None
        return {**row, "outcome": self.outcomes.get(row.get("id"))}

    def insert_if_absent(self, record):
        self.insert_calls += 1
        existing = self.get({
            "provider": record["provider"], "route": record["route"],
            "history_mode": record["history_mode"], "timeframe": record["timeframe"],
            "origin_candle_open_utc": record["origin_candle_open_utc"],
        })
        if existing:
            return existing
        saved = {"id": f"range-{self.insert_calls}", **record}
        self.records.append(saved)
        return saved

    def pending(self, key, latest_time):
        return [
            row for row in self.records
            if all(row.get(k) == v for k, v in key.items())
            and row.get("id") not in self.outcomes
            and row.get("origin_candle_open_utc", "") <= latest_time
        ]

    def score(self, record_id, outcome):
        self.score_calls.append((record_id, outcome))
        self.outcomes[record_id] = outcome

    def history(self, key, limit=5000):
        return [
            {**row, "outcome": self.outcomes.get(row.get("id"))}
            for row in self.records if all(row.get(k) == v for k, v in key.items())
        ][:limit]


class ChartRangeTests(unittest.TestCase):
    def test_range_calculation_requires_closed_history_and_returns_nested_quantiles(self):
        too_short = calculate_likely_range(sample_candles(120), "H1")
        self.assertEqual(too_short["status"], "insufficient_history")

        with patch("v6.chart_range._news_context", return_value={"status": "unknown"}):
            result = calculate_likely_range(sample_candles(), "H1")
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["horizon_bars"], 24)
        self.assertEqual(len(result["points"]), 24)
        for point in result["points"]:
            self.assertLessEqual(point["lower90"], point["lower50"])
            self.assertLessEqual(point["lower50"], point["median"])
            self.assertLessEqual(point["median"], point["upper50"])
            self.assertLessEqual(point["upper50"], point["upper90"])
        self.assertFalse(result["uses_future_candles"])
        self.assertFalse(result["trading_enabled"])
        self.assertEqual(result["range_type"], "no_drift")
        self.assertEqual(result["centre_method"], "current_completed_candle_close")

    def test_future_times_use_dst_aware_new_york_fx_weekend_close(self):
        before_us_dst = future_times("2026-03-06T21:00:00+00:00", "H1", 1)
        after_us_dst = future_times("2026-03-13T20:00:00+00:00", "H1", 1)
        self.assertEqual(before_us_dst[0], "2026-03-08T21:00:00+00:00")
        self.assertEqual(after_us_dst[0], "2026-03-15T21:00:00+00:00")

    def test_no_drift_interval_score_rewards_coverage_and_penalises_misses(self):
        inside = _interval_score(1.09, 1.11, 1.10, 0.10)
        outside = _interval_score(1.09, 1.11, 1.12, 0.10)
        wider = _interval_score(1.08, 1.12, 1.10, 0.10)
        self.assertGreater(outside, inside)
        self.assertGreater(wider, inside)

    def test_range_history_reads_outcomes_in_one_embedded_query(self):
        store = object.__new__(ChartRangeStore)
        store._request = Mock(return_value=[{
            "id": "range-1",
            "chart_range_outcomes": [{
                "forecast_id": "range-1",
                "outcome": {"status": "scored"},
                "interval_score_90_pips": 9.0,
            }],
        }])
        rows = store.history({
            "provider": "twelve_data",
            "route": "DIRECT",
            "history_mode": "native",
            "timeframe": "H1",
        })
        self.assertEqual(rows[0]["outcome"]["status"], "scored")
        self.assertEqual(rows[0]["interval_score_90_pips"], 9.0)
        self.assertEqual(store._request.call_count, 1)
        self.assertEqual(
            store._request.call_args.kwargs["params"]["select"],
            "*,chart_range_outcomes(*)",
        )

    def test_range_outcome_is_appended_without_patching_forecast(self):
        from unittest.mock import Mock
        store = object.__new__(ChartRangeStore)
        store.remote = ("https://example.supabase.co", "placeholder")
        response = Mock()
        response.content = b"[]"
        response.json.return_value = []
        saved = {
            "forecast_id": "range-immutable",
            "outcome": {"status": "scored"},
        }
        with patch("requests.post", return_value=response) as post, \
             patch.object(store, "_request", return_value=[saved]) as get:
            result = store.score("range-immutable", {
                "status": "scored",
                "interval_score_50_pips": 4.0,
                "interval_score_90_pips": 8.0,
            })
        self.assertEqual(result["forecast_id"], "range-immutable")
        self.assertEqual(post.call_args.args[0], "https://example.supabase.co/rest/v1/chart_range_outcomes")
        self.assertEqual(post.call_args.kwargs["json"]["interval_score_90_pips"], 8.0)
        get.assert_called_once()
        self.assertEqual(get.call_args.args[:2], ("GET", "chart_range_outcomes"))

    def test_saved_range_summary_is_read_only(self):
        provider_key = {
            "provider": "currency_derived",
            "route": "GBP",
            "history_mode": "biquote",
            "timeframe": "H1",
        }
        store = FakeRangeStore([{
            "id": "range-saved",
            **provider_key,
            "origin_candle_open_utc": "2026-12-30T10:00:00+00:00",
            "issued_at": "2026-12-30T10:01:00+00:00",
            "target_candle_open_utc": "2026-12-31T10:00:00+00:00",
            "horizon_bars": 24,
            "range_points": [{"time": "2026-12-31T10:00:00+00:00", "median": 1.1}],
        }])
        result = saved_range_summary(**provider_key, store=store)
        self.assertEqual(result["range_record_id"], "range-saved")
        self.assertEqual(result["forecasting_trigger"], "scheduled_closed_candle_job_only")
        self.assertEqual(store.insert_calls, 0)
        self.assertEqual(store.score_calls, [])

    def test_future_times_skip_weekend_closure(self):
        friday = datetime(2026, 12, 4, 21, tzinfo=timezone.utc).isoformat()
        future = future_times(friday, "H1", 3)
        self.assertEqual(future[0], "2026-12-06T22:00:00+00:00")
        self.assertEqual(future[1], "2026-12-06T23:00:00+00:00")
        self.assertEqual(future[2], "2026-12-07T00:00:00+00:00")

    def test_range_journal_is_immutable_and_scores_only_exact_target_close(self):
        candles = sample_candles()
        provider_key = {
            "provider": "currency_derived",
            "route": "GBP",
            "history_mode": "biquote",
            "timeframe": "H1",
        }
        previous_origin = candles[-25]["time"]
        target = candles[-1]["time"]
        prior = {
            "id": "range-prior",
            **provider_key,
            "origin_candle_open_utc": previous_origin,
            "issued_at": previous_origin,
            "target_candle_open_utc": target,
            "origin_price": candles[-25]["close"],
            "median": candles[-25]["close"],
            "lower50": candles[-25]["close"] - 0.0002,
            "upper50": candles[-25]["close"] + 0.0002,
            "lower90": candles[-25]["close"] - 0.0005,
            "upper90": candles[-25]["close"] + 0.0005,
            "horizon_bars": 24,
        }
        store = FakeRangeStore([prior])
        fresh_now = datetime.fromisoformat(candles[-1]["time"]) + timedelta(hours=1, minutes=10)
        with patch("v6.chart_range._news_context", return_value={"status": "unknown"}):
            first = journal_and_score(candles, **provider_key, store=store, now_utc=fresh_now)
        self.assertEqual(first["status"], "available")
        self.assertTrue(first["record_immutable"])
        self.assertEqual(first["scored_now"], 1)
        self.assertEqual(len(store.score_calls), 1)
        scored = store.score_calls[0][1]
        self.assertEqual(scored["target_candle_open_utc"], target)
        self.assertEqual(scored["actual_price"], candles[-1]["close"])
        self.assertIn("covered_50", scored)
        self.assertIn("covered_90", scored)
        self.assertIn("interval_score_50_pips", scored)
        self.assertIn("interval_score_90_pips", scored)
        self.assertNotIn("no_change_miss_pips", scored)
        self.assertNotIn("outcome", store.records[0])

        with patch("v6.chart_range._news_context", return_value={"status": "unknown"}):
            second = journal_and_score(candles, **provider_key, store=store, now_utc=fresh_now)
        self.assertEqual(second["range_record_id"], first["range_record_id"])
        self.assertEqual(store.insert_calls, 1)
        self.assertEqual(len(store.score_calls), 1)

    def test_stale_source_settles_matured_ranges_but_does_not_issue(self):
        candles = sample_candles()
        provider_key = {
            "provider": "currency_derived",
            "route": "GBP",
            "history_mode": "biquote",
            "timeframe": "H1",
        }
        origin = candles[-26]["time"]
        expected_target = future_times(origin, "H1", 24)[-1]
        self.assertEqual(expected_target, candles[-2]["time"])
        prior = {
            "id": "stale-prior",
            **provider_key,
            "origin_candle_open_utc": origin,
            "issued_at": origin,
            "target_candle_open_utc": expected_target,
            "horizon_bars": 24,
            "origin_price": candles[-26]["close"],
            "median": candles[-26]["close"],
            "lower50": candles[-26]["close"] - 0.0002,
            "upper50": candles[-26]["close"] + 0.0002,
            "lower90": candles[-26]["close"] - 0.0005,
            "upper90": candles[-26]["close"] + 0.0005,
        }
        store = FakeRangeStore([prior])
        latest_close = datetime.fromisoformat(candles[-1]["time"]) + timedelta(hours=1)
        now = latest_close + timedelta(hours=2, seconds=1)
        result = journal_and_score(candles, **provider_key, store=store, now_utc=now)

        self.assertEqual(result["status"], "warming")
        self.assertEqual(result["reason"], "stale_source_candles")
        self.assertEqual(result["scored_now"], 1)
        self.assertEqual(result["skipped_for_gaps"], 0)
        self.assertEqual(len(store.score_calls), 1)
        self.assertEqual(store.insert_calls, 0)

    def test_weekend_stale_source_returns_warming_without_raising(self):
        candles = sample_candles(80)
        candles[-1]["time"] = "2026-12-04T20:00:00+00:00"  # Friday 15:00 New York.
        provider_key = {
            "provider": "twelve_data",
            "route": "DIRECT",
            "history_mode": "native",
            "timeframe": "H1",
        }
        store = FakeRangeStore()
        result = journal_and_score(
            candles,
            **provider_key,
            store=store,
            now_utc=datetime.fromisoformat("2026-12-05T01:01:00+00:00"),
        )
        self.assertEqual(result["status"], "warming")
        self.assertEqual(result["reason"], "stale_source_candles")
        self.assertEqual(result["skipped_for_gaps"], 0)
        self.assertEqual(store.insert_calls, 0)

    def test_gap_inside_matured_window_is_not_scored_against_shifted_candle(self):
        candles = sample_candles()
        provider_key = {
            "provider": "currency_derived",
            "route": "GBP",
            "history_mode": "biquote",
            "timeframe": "H1",
        }
        origin = candles[-26]["time"]
        expected_times = future_times(origin, "H1", 24)
        expected_target = expected_times[-1]
        missing_time = expected_times[10]
        candles = [row for row in candles if row["time"] != missing_time]
        self.assertIn(expected_target, [row["time"] for row in candles])
        latest_time = candles[-1]["time"]

        prior = {
            "id": "gap-prior",
            **provider_key,
            "origin_candle_open_utc": origin,
            "issued_at": origin,
            "target_candle_open_utc": expected_target,
            "horizon_bars": 24,
            "origin_price": 1.10,
            "median": 1.10,
            "lower50": 1.0998,
            "upper50": 1.1002,
            "lower90": 1.0995,
            "upper90": 1.1005,
        }
        # Existing current-origin row prevents a new issuance in this regression test.
        latest_saved = {
            "id": "latest-already-saved",
            **provider_key,
            "origin_candle_open_utc": latest_time,
            "issued_at": latest_time,
            "target_candle_open_utc": future_times(latest_time, "H1", 24)[-1],
            "horizon_bars": 24,
            "range_points": [],
        }
        store = FakeRangeStore([prior, latest_saved])
        result = journal_and_score(
            candles,
            **provider_key,
            store=store,
            now_utc=datetime.fromisoformat(latest_time) + timedelta(hours=1, minutes=5),
        )

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["scored_now"], 0)
        self.assertEqual(result["skipped_for_gaps"], 1)
        self.assertEqual(store.score_calls, [])
        self.assertEqual(store.insert_calls, 0)

    def test_overlapping_forecasts_are_reported_separately_from_independent(self):
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        records = []
        for index, offset in enumerate((0, 6, 24, 30)):
            origin = start + timedelta(hours=offset)
            target = origin + timedelta(hours=24)
            records.append({
                "origin_candle_open_utc": origin.isoformat(),
                "target_candle_open_utc": target.isoformat(),
                "outcome": {"status": "scored", "covered_50": True, "covered_90": True,
                            "interval_score_50_pips": 3.0, "interval_score_90_pips": 8.0},
            })
        selected = _independent(records)
        self.assertEqual(len(selected), 2)
        self.assertEqual(len(records) - len(selected), 2)

    def test_track_record_uses_independent_coverage_and_interval_scores(self):
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        records = []
        for index, offset in enumerate((0, 6, 24, 30)):
            origin = start + timedelta(hours=offset)
            target = origin + timedelta(hours=24)
            records.append({
                "issued_at": origin.isoformat(),
                "origin_candle_open_utc": origin.isoformat(),
                "target_candle_open_utc": target.isoformat(),
                "outcome": {
                    "status": "scored",
                    "covered_50": index in (0, 2),
                    "covered_90": True,
                    "interval_score_50_pips": float(index + 2),
                    "interval_score_90_pips": float(index + 6),
                },
            })
        result = _summary(records)
        self.assertEqual(result["forecasts_scored"], 4)
        self.assertEqual(result["forecasts_independent"], 2)
        self.assertEqual(result["overlapping_forecasts"], 2)
        self.assertEqual(result["coverage_50"], 1.0)
        self.assertEqual(result["coverage_90"], 1.0)
        self.assertEqual(result["mean_interval_score_50_pips"], 3.0)
        self.assertEqual(result["mean_interval_score_90_pips"], 7.0)
        self.assertNotIn("average_miss_vs_no_change_pips", result)

    def test_monthly_review_is_provisional_until_thirty_independent_outcomes(self):
        now = datetime.now(timezone.utc)
        records = []
        for index in range(5):
            origin = now - timedelta(days=index + 1)
            records.append({
                "issued_at": origin.isoformat(),
                "origin_candle_open_utc": origin.isoformat(),
                "target_candle_open_utc": (origin + timedelta(hours=24)).isoformat(),
                "volatility_bucket": "low",
                "session_bucket": "London",
                "news_day_status": "unknown",
                "outcome": {"status": "scored", "covered_50": True, "covered_90": True,
                            "interval_score_50_pips": 2.0, "interval_score_90_pips": 5.0},
            })
        review = _monthly_review(records)
        self.assertEqual(review["status"], "provisional")
        self.assertFalse(review["automatic_changes_applied"])
        self.assertTrue(all(segment["proposal"] is None or isinstance(segment["proposal"], str) for segment in review["segments"]))
        names = {item["segment"] for item in review["segments"]}
        self.assertIn("volatility:low", names)
        self.assertIn("session:London", names)
        self.assertIn("news:unknown", names)


if __name__ == "__main__":
    unittest.main()
