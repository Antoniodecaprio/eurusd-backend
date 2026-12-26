import unittest
from datetime import datetime, timezone
from unittest.mock import Mock

import pandas as pd

from v6.biquote_data import BiQuoteDataError, _parse_bars, fetch_candles, reset_cache_for_tests
from v6.biquote_ticks import DEFAULT_SYMBOLS, DIRECT_SYMBOLS


class Response:
    status_code = 200
    def __init__(self, payload):
        self.payload = payload
    def raise_for_status(self):
        return None
    def json(self):
        return self.payload


class BiQuoteDataTests(unittest.TestCase):
    def test_direct_eurusd_is_subscribed_separately_from_synthetic_crosses(self):
        self.assertIn("EURUSD", DIRECT_SYMBOLS)
        self.assertIn("EURUSD", DEFAULT_SYMBOLS)
        self.assertEqual(len(DEFAULT_SYMBOLS), 7)

    def test_parse_closed_midpoint_bars_excludes_open_and_backfilled_bars(self):
        payload = {
            "symbol": "EURUSD",
            "interval": "15m",
            "bars": [
                {"openTime": "2026-12-26T10:00:00Z", "open": 1.1, "high": 1.101,
                 "low": 1.099, "close": 1.1005, "tickVolume": 100,
                 "isOpen": False, "backfilled": False},
                {"openTime": "2026-12-26T10:15:00Z", "open": 1.1005, "high": 1.102,
                 "low": 1.100, "close": 1.101, "tickVolume": 80,
                 "isOpen": True, "backfilled": False},
                {"openTime": "2026-12-26T09:45:00Z", "open": 1.099, "high": 1.1,
                 "low": 1.098, "close": 1.0995, "tickVolume": 90,
                 "isOpen": False, "backfilled": True},
            ],
        }
        frame = _parse_bars(payload, "M15")
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.index[0], pd.Timestamp("2026-12-26T10:00:00Z"))
        self.assertEqual(frame.iloc[0]["Close"], 1.1005)
        self.assertEqual(frame.iloc[0]["QuoteUpdates"], 100)
        self.assertEqual(frame.attrs["price_component"], "provider_midpoint_ohlc")
        self.assertEqual(frame.attrs["open_bar_excluded_count"], 1)
        self.assertEqual(frame.attrs["backfilled_bar_excluded_count"], 1)
        self.assertFalse(frame.attrs["traded_volume_available"])


    def test_parse_excludes_a_bar_whose_elapsed_interval_is_not_complete(self):
        now = datetime(2026, 12, 26, 10, 10, tzinfo=timezone.utc)
        payload = {
            "symbol": "EURUSD", "interval": "15m",
            "bars": [{
                "openTime": "2026-12-26T10:00:00Z", "open": 1.1,
                "high": 1.101, "low": 1.099, "close": 1.1005,
                "tickVolume": 100, "isOpen": False, "backfilled": False,
            }],
        }
        with self.assertRaises(BiQuoteDataError):
            _parse_bars(payload, "M15", now=now)

    def test_parse_rejects_only_open_or_backfilled_bars(self):
        payload = {
            "symbol": "EURUSD",
            "interval": "1h",
            "bars": [
                {"openTime": "2026-12-26T10:00:00Z", "open": 1.1, "high": 1.101,
                 "low": 1.099, "close": 1.1005, "tickVolume": 100, "isOpen": True},
                {"openTime": "2026-12-26T09:00:00Z", "open": 1.1, "high": 1.101,
                 "low": 1.099, "close": 1.1005, "tickVolume": 100, "backfilled": True},
            ],
        }
        with self.assertRaises(BiQuoteDataError):
            _parse_bars(payload, "H1")


    def test_parse_closed_daily_midpoint_bars(self):
        now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
        payload = {
            "symbol": "EURUSD", "interval": "1d",
            "bars": [
                {"openTime": "2026-12-24T00:00:00Z", "open": 1.17, "high": 1.18,
                 "low": 1.16, "close": 1.175, "tickVolume": 1000,
                 "isOpen": False, "backfilled": False},
                {"openTime": "2026-12-25T00:00:00Z", "open": 1.175, "high": 1.18,
                 "low": 1.17, "close": 1.176, "tickVolume": 800,
                 "isOpen": False, "backfilled": False},
            ],
        }
        frame = _parse_bars(payload, "D1", now=now)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.attrs["provider_timeframe"], "D1")
        self.assertEqual(frame.attrs["provider_returned_bar_count"], 2)
        self.assertTrue(frame.attrs["historical_only"])
        self.assertFalse(frame.attrs["realtime_stream"])
        self.assertTrue(frame.attrs["rolling_window"])
        self.assertEqual(frame.attrs["activity_measure_semantics"], "quote_update_count")

    def test_fetch_candles_uses_documented_ohlc_endpoint_and_cache(self):
        reset_cache_for_tests()
        payload = {
            "symbol": "EURUSD", "interval": "15m",
            "bars": [{
                "openTime": "2026-12-26T10:00:00Z", "open": 1.1,
                "high": 1.101, "low": 1.099, "close": 1.1005,
                "tickVolume": 100, "isOpen": False, "backfilled": False,
            }],
        }
        session = Mock()
        session.get.return_value = Response(payload)
        first = fetch_candles("M15", session=session)
        second = fetch_candles("M15", session=session)
        self.assertEqual(session.get.call_count, 1)
        self.assertEqual(first.attrs["source"], "BiQuote")
        self.assertEqual(second.attrs["cache_status"], "hit")
        reset_cache_for_tests()


if __name__ == "__main__":
    unittest.main()
