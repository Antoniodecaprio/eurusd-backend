import unittest

import numpy as np
import pandas as pd

from v6.technical_context import TechnicalFeatureError, _bybit_completed_frame, build_chart_analysis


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

    def test_bybit_frame_rejects_empty_completed_history(self):
        with self.assertRaises(TechnicalFeatureError):
            _bybit_completed_frame({"candles": self._rows(0)})


if __name__ == "__main__":
    unittest.main()
