import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from v6.technical_context import TechnicalFeatureError, _bybit_completed_frame, build_chart_analysis, get_chart_analysis


class ProviderAlignedChartAnalysisTests(unittest.TestCase):
    def _rows(self, count=80):
        close = 1.08 + np.arange(count) * 0.00001
        rows = []
        for i, value in enumerate(close):
            rows.append({
                "time": (pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(hours=i)).isoformat(),
                "open": float(value - 0.00002), "high": float(value + 0.00008),
                "low": float(value - 0.00008), "close": float(value),
                "volume": 120.0 + i, "is_forming": False, "is_complete": True,
            })
        rows.append({
            "time": (pd.Timestamp("2026-01-01T00:00:00Z") + pd.Timedelta(hours=count)).isoformat(),
            "open": 1.081, "high": 1.082, "low": 1.080, "close": 1.0815,
            "volume": 10.0, "is_forming": True, "is_complete": False,
        })
        return rows

    def test_bybit_frame_excludes_forming_candle_and_preserves_source_volume(self):
        frame = _bybit_completed_frame({"candles": self._rows()})
        self.assertEqual(len(frame), 80)
        self.assertFalse(frame.index.has_duplicates)
        self.assertIn("volume", frame.columns)
        self.assertAlmostEqual(float(frame.iloc[-1]["close"]), 1.08079)

    def test_indicator_series_are_aligned_to_selected_provider_candles(self):
        frame = _bybit_completed_frame({"candles": self._rows()})
        result = build_chart_analysis(frame, include_indicator_series=True)
        self.assertEqual(result["candle_count"], 80)
        self.assertEqual(len(result["candles"]), 80)
        self.assertEqual(len(result["indicator_series"]["ema_20"]), 80)
        self.assertEqual(result["candles"][-1]["time"], frame.index[-1].isoformat())


    def test_api_route_uses_selected_bybit_provider_and_labels_derivative_semantics(self):
        payload = {
            "candles": self._rows(),
            "provider_instrument": "EURUSDUSDT",
            "retrieved_at_utc": "2026-01-05T00:00:00Z",
            "source_response_age_seconds": 0.4,
            "source_semantics": {"price": "Bybit linear EURUSDUSDT last traded contract price"},
        }
        with patch("v6.technical_context.fetch_bybit_candles", return_value=payload):
            result = get_chart_analysis(
                provider="bybit", timeframe="H1", limit=100,
                start_time=None, end_time=None, include_indicator_series=True,
            )
        self.assertEqual(result["provider_family"], "bybit_linear")
        self.assertEqual(result["provider_instrument"], "EURUSDUSDT")
        self.assertEqual(result["price_basis"], "bybit_eurusdusdt_completed_candle_last_trade_not_otc_spot")
        self.assertEqual(result["candle_count"], 80)
        self.assertEqual(len(result["indicator_series"]["ema_20"]), 80)
        self.assertFalse(result["trading_enabled"])

    def test_bybit_frame_rejects_empty_completed_history(self):
        with self.assertRaises(TechnicalFeatureError):
            _bybit_completed_frame({"candles": self._rows(0)})


if __name__ == "__main__":
    unittest.main()
