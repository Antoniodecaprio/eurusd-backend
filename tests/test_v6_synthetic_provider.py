import unittest
from unittest.mock import patch

import pandas as pd

from v6.synthetic_provider import (
    fetch_candles,
    fetch_route_candles,
)


class SyntheticProviderTests(unittest.TestCase):
    def rows(self, starts, close, *, incomplete=False):
        rows = []
        for stamp in starts:
            rows.append({
                "time": stamp.isoformat().replace("+00:00", "Z"),
                "open": close,
                "high": close + 0.0002,
                "low": close - 0.0002,
                "close": close,
                "complete": not incomplete,
                "model_eligible": not incomplete,
                "forecast_feature_eligible": not incomplete,
                "available_at": (stamp + pd.Timedelta(hours=4)).isoformat().replace("+00:00", "Z"),
            })
        return rows

    def test_route_loader_excludes_ineligible_and_future_bars(self):
        starts = pd.date_range("2026-12-14T00:00:00Z", periods=3, freq="4h")
        rows = self.rows(starts, 1.0800)
        rows.extend(self.rows([starts[-1] + pd.Timedelta(hours=4)], 1.0900, incomplete=True))
        rows.extend(self.rows([pd.Timestamp("2026-12-16T12:00:00Z")], 1.1000))
        with patch("v6.synthetic_provider.load_synthetic_candles", return_value=rows):
            frame = fetch_route_candles(
                "H4", "GBP", limit=20, now=pd.Timestamp("2026-12-15T12:00:00Z")
            )
        self.assertEqual(len(frame), 3)
        self.assertAlmostEqual(float(frame["close"].iloc[-1]), 1.0800)
        self.assertEqual(frame.attrs["synthetic_route"], "GBP")
        self.assertEqual(frame.attrs["source_independence_status"], "not_verified_by_route_diversity")

    def test_route_selector_chooses_one_freshest_route_without_averaging(self):
        now = pd.Timestamp("2026-12-16T12:00:00Z")
        older = pd.date_range("2026-12-14T00:00:00Z", periods=3, freq="4h")
        newer = pd.date_range("2026-12-15T00:00:00Z", periods=3, freq="4h")
        original_fetch_route = fetch_route_candles

        def route_loader(timeframe, route, **kwargs):
            if route == "GBP":
                rows = self.rows(older, 1.0800)
            elif route == "JPY":
                rows = self.rows(newer, 1.0900)
            else:
                raise RuntimeError("No certified CHF series")
            with patch("v6.synthetic_provider.load_synthetic_candles", return_value=rows):
                return original_fetch_route(timeframe, route, **kwargs)

        with patch("v6.synthetic_provider.fetch_route_candles", side_effect=route_loader):
            frame = fetch_candles("H4", limit=20, now=now)
        self.assertEqual(frame.attrs["synthetic_route"], "JPY")
        self.assertAlmostEqual(float(frame["close"].iloc[-1]), 1.0900)
        self.assertNotAlmostEqual(float(frame["close"].iloc[-1]), 1.0850)
        self.assertEqual(frame.attrs["available_routes"], ["GBP", "JPY"])

    def test_d1_route_marks_utc_session_convention(self):
        starts = pd.date_range("2026-12-14T00:00:00Z", periods=2, freq="1D")
        rows = self.rows(starts, 1.0800)
        with patch("v6.synthetic_provider.load_synthetic_candles", return_value=rows):
            frame = fetch_route_candles(
                "D1", "CHF", limit=20, now=pd.Timestamp("2026-12-16T12:00:00Z")
            )
        self.assertEqual(frame.attrs["timestamp_convention"], "utc_calendar_day_open_not_verified_broker_session")
        self.assertIn("UTC_calendar_day", frame.attrs["daily_session_alignment"])


if __name__ == "__main__":
    unittest.main()
