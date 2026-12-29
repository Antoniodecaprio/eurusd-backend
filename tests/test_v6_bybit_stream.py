import unittest
from datetime import datetime, timedelta, timezone

from v6.bybit_stream import BybitKlineStreamService, parse_kline_message


class BybitKlineStreamTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 29, 6, 3, 30, tzinfo=timezone.utc)
        self.start_ms = int(datetime(2026, 12, 29, 6, 3, tzinfo=timezone.utc).timestamp() * 1000)

    def message(self, *, confirm=False, timestamp_offset=20_000, close="1.0672"):
        return {
            "topic": "kline.1.EURUSDUSDT",
            "ts": self.start_ms + timestamp_offset,
            "data": [{
                "start": self.start_ms,
                "end": self.start_ms + 59_999,
                "interval": "1",
                "open": "1.0670",
                "high": "1.0675",
                "low": "1.0668",
                "close": close,
                "volume": "10.0",
                "turnover": "10.67",
                "confirm": confirm,
                "timestamp": self.start_ms + timestamp_offset,
            }],
        }

    def test_parse_preserves_explicit_forming_and_confirmed_state(self):
        forming = parse_kline_message(self.message(confirm=False), received_at=self.now)
        complete = parse_kline_message(self.message(confirm=True), received_at=self.now)
        self.assertEqual(len(forming), 1)
        self.assertTrue(forming[0][1]["is_forming"])
        self.assertFalse(forming[0][1]["is_complete"])
        self.assertTrue(complete[0][1]["is_complete"])
        self.assertFalse(complete[0][1]["is_forming"])

    def test_rejects_old_kline_event_even_when_received_now(self):
        delayed = self.message(confirm=True)
        received_late = self.now + timedelta(minutes=5)
        self.assertEqual(
            parse_kline_message(delayed, received_at=received_late),
            [],
        )

    def test_rejects_future_source_event(self):
        future = self.message(confirm=False, timestamp_offset=50_000)
        self.assertEqual(parse_kline_message(future, received_at=self.now), [])

    def test_snapshot_requires_both_fresh_receipt_and_fresh_source_event(self):
        service = BybitKlineStreamService(enabled=False)
        self.assertEqual(
            service.ingest(self.message(confirm=False), received_at=self.now),
            1,
        )
        fresh = service.snapshot("M1", now=self.now)
        self.assertTrue(fresh["stream_fresh"])
        self.assertLessEqual(fresh["latest_source_event_age_seconds"], 90.0)
        stale = service.snapshot(
            "M1",
            now=self.now + __import__("datetime").timedelta(seconds=100),
        )
        self.assertFalse(stale["stream_fresh"])
        self.assertGreater(stale["latest_source_event_age_seconds"], 90.0)

    def test_rejects_invalid_ohlc_and_wrong_topic(self):
        invalid = self.message()
        invalid["data"][0]["high"] = "1.0600"
        self.assertEqual(parse_kline_message(invalid, received_at=self.now), [])
        wrong = self.message()
        wrong["topic"] = "kline.1.BTCUSDT"
        self.assertEqual(parse_kline_message(wrong, received_at=self.now), [])

    def test_confirmed_candle_cannot_be_downgraded_by_late_open_update(self):
        service = BybitKlineStreamService(enabled=False)
        self.assertEqual(service.ingest(self.message(confirm=True, timestamp_offset=30_000), received_at=self.now), 1)
        self.assertEqual(service.ingest(self.message(confirm=False, timestamp_offset=25_000), received_at=self.now), 0)
        snapshot = service.snapshot("M1")
        self.assertEqual(len(snapshot["candles"]), 1)
        self.assertTrue(snapshot["latest_candle"]["is_complete"])

    def test_out_of_order_updates_are_rejected(self):
        service = BybitKlineStreamService(enabled=False)
        self.assertEqual(service.ingest(self.message(timestamp_offset=30_000), received_at=self.now), 1)
        self.assertEqual(service.ingest(self.message(timestamp_offset=10_000, close="1.0671"), received_at=self.now), 0)
        snapshot = service.snapshot("M1")
        self.assertEqual(snapshot["latest_candle"]["close"], 1.0672)

    def test_first_kline_event_is_recorded_once_per_timeframe(self):
        service = BybitKlineStreamService(enabled=False)
        event = self.message(confirm=False)
        self.assertEqual(service.ingest(event, received_at=self.now), 1)
        first = service.status()["first_kline_event_at_utc_by_timeframe"]["M1"]
        second_event = self.message(confirm=False, timestamp_offset=25_000, close="1.0673")
        self.assertEqual(service.ingest(second_event, received_at=self.now), 1)
        status = service.status()
        self.assertEqual(status["first_kline_event_at_utc_by_timeframe"]["M1"], first)
        self.assertEqual(status["last_kline_event_at_utc_by_timeframe"]["M1"], self.now.isoformat())

    def test_retained_history_is_bounded_per_timeframe(self):
        service = BybitKlineStreamService(enabled=False)
        for index in range(5):
            start = self.start_ms + index * 60_000
            event = {
                "topic": "kline.1.EURUSDUSDT",
                "ts": start + 30_000,
                "data": [{
                    "start": start, "end": start + 59_999, "interval": "1",
                    "open": "1.0670", "high": "1.0675", "low": "1.0668",
                    "close": "1.0672", "volume": "10", "turnover": "10",
                    "confirm": True, "timestamp": start + 30_000,
                }],
            }
            received_at = datetime.fromtimestamp((start + 30_000) / 1000.0, tz=timezone.utc)
            service.ingest(event, received_at=received_at)
        self.assertEqual(len(service.snapshot("M1")["candles"]), 3)
        self.assertEqual(service.status()["retained_candle_count"], 3)


if __name__ == "__main__":
    unittest.main()