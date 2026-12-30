import unittest
from unittest.mock import patch

from v6.chart_analysis import _rsi, analyse_chart_candles
from v6.forecast_api import chart_analysis
import pandas as pd


class ChartAnalysisTests(unittest.TestCase):
    def _payload(self, count=240):
        candles = []
        price = 1.10
        timestamps = pd.date_range("2026-12-01T00:00:00Z", periods=count, freq="5min")
        for index, timestamp in enumerate(timestamps):
            # A deterministic, gently declining series with valid chronological UTC timestamps.
            close = price - index * 0.00003
            candles.append({
                "time": timestamp.isoformat(),
                "open": close + 0.00002,
                "high": close + 0.00008,
                "low": close - 0.00008,
                "close": close,
                "is_complete": True,
                "is_forming": False,
            })
        candles.append({
            "time": (timestamps[-1] + pd.Timedelta(minutes=5)).isoformat(),
            "open": 1.09, "high": 1.091, "low": 1.089, "close": 1.0905,
            "is_complete": False, "is_forming": True,
        })
        return {
            "provider": "Bybit",
            "provider_family": "bybit_linear",
            "timeframe": "M5",
            "candles": candles,
            "forming_candle": candles[-1],
        }

    def test_forming_candle_is_excluded_from_indicators_and_levels(self):
        payload = self._payload()
        result = analyse_chart_candles(payload)
        self.assertEqual(result["status"], "available")
        self.assertTrue(result["forming_candle_excluded"])
        self.assertEqual(result["completed_candle_count"], 240)
        self.assertNotEqual(result["as_of_candle"], payload["candles"][-1]["time"])
        self.assertFalse(result["trading_enabled"])

    def test_atr_levels_are_research_only_and_not_executable(self):
        result = analyse_chart_candles(self._payload())
        levels = result["atr_levels"]
        if levels is not None:
            self.assertEqual(levels["status"], "research_only_not_executable")
            self.assertEqual(levels["reward_risk_before_costs"], 1.5)
            self.assertTrue(any("broker bid/ask" in item for item in levels["limitations"]))

    def test_adx_and_directional_indicators_are_reported(self):
        result = analyse_chart_candles(self._payload())
        strength = result["trend_strength"]
        self.assertIsNotNone(strength["adx14"])
        self.assertGreaterEqual(strength["adx14"], 0.0)
        self.assertGreaterEqual(strength["plus_di14"], 0.0)
        self.assertGreaterEqual(strength["minus_di14"], 0.0)
        self.assertIn(strength["classification"], {"strong_trend", "weak_or_range_bound", "warming"})

    def test_conflicting_forming_flag_overrides_complete_flag(self):
        payload = self._payload()
        payload["candles"][-1]["is_complete"] = True
        result = analyse_chart_candles(payload)
        self.assertEqual(result["completed_candle_count"], 240)
        self.assertEqual(result["data_quality"]["valid_completed_rows"], 240)

    def test_rsi_handles_zero_loss_and_flat_market_edges(self):
        rising = pd.Series([1.0 + i * 0.001 for i in range(30)])
        flat = pd.Series([1.0 for _ in range(30)])
        self.assertEqual(float(_rsi(rising).iloc[-1]), 100.0)
        self.assertEqual(float(_rsi(flat).iloc[-1]), 50.0)

    def test_invalid_ohlc_rows_are_excluded(self):
        payload = self._payload()
        payload["candles"][100]["high"] = payload["candles"][100]["low"] - 0.01
        result = analyse_chart_candles(payload)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["completed_candle_count"], 239)

    def test_warming_when_completed_history_is_too_short(self):
        payload = self._payload(count=12)
        result = analyse_chart_candles(payload)
        self.assertEqual(result["status"], "warming")
        self.assertEqual(result["reason"], "at_least_30_completed_candles_required")


if __name__ == "__main__":
    unittest.main()

class UnifiedChartContractTests(unittest.TestCase):
    def setUp(self):
        self.payload = ChartAnalysisTests()._payload(count=260)
        self.payload.update({
            "candle_count": 260,
            "latest_candle": self.payload["candles"][-1],
            "latest_completed_candle": self.payload["candles"][-2],
            "latest_candle_is_forming": True,
        })

    def test_series_are_timestamp_aligned_and_include_full_indicator_families(self):
        result = analyse_chart_candles(self.payload)
        rows = result["indicator_series"]
        self.assertEqual(result["indicator_schema_version"], "2.0")
        self.assertEqual(len(rows), result["completed_candle_count"])
        self.assertEqual(rows[0]["time"], result["candles"][0]["time"])
        for key in (
            "ema20", "ema50", "ema200", "sma20", "sma50", "wma20",
            "bollinger_upper", "bollinger_middle", "bollinger_lower",
            "keltner_upper", "keltner_middle", "keltner_lower",
            "donchian_upper", "donchian_lower", "parabolic_sar",
            "ichimoku_tenkan", "ichimoku_kijun", "ichimoku_span_a_unshifted",
            "ichimoku_span_b_unshifted", "rsi14", "macd", "macd_signal",
            "macd_histogram", "adx14", "plus_di14", "minus_di14",
            "stochastic_k14", "stochastic_d3", "cci20", "atr14",
        ):
            self.assertIn(key, rows[-1])
        self.assertEqual(rows[-1]["time"], result["as_of_candle"])
        self.assertEqual(result["data_quality"]["canonical_chart_candle_count"], len(rows))

    def test_headline_metrics_match_the_last_plotted_canonical_indicator_values(self):
        result = analyse_chart_candles(ChartAnalysisTests()._payload(count=500))
        latest = result["indicators_latest"]
        last_row = result["indicator_series"][-1]
        self.assertAlmostEqual(result["trend"]["ema20"], last_row["ema20"], places=12)
        self.assertAlmostEqual(result["trend"]["ema50"], last_row["ema50"], places=12)
        self.assertAlmostEqual(result["momentum"]["rsi14"], last_row["rsi14"], places=10)
        self.assertAlmostEqual(result["momentum"]["macd_histogram"], last_row["macd_histogram"], places=12)
        self.assertAlmostEqual(result["trend_strength"]["adx14"], last_row["adx14"], places=10)
        self.assertAlmostEqual(result["volatility"]["atr14"], last_row["atr14"], places=12)
        self.assertAlmostEqual(result["trend"]["ema20"], latest["ema_20"], places=12)
        self.assertAlmostEqual(result["momentum"]["rsi14"], latest["rsi_14"], places=10)
    def test_five_thousand_completed_candles_keep_full_indicator_series(self):
        payload = ChartAnalysisTests()._payload(count=5000)
        payload["candles"] = payload["candles"][:-1]
        payload["forming_candle"] = None
        payload["latest_candle_is_forming"] = False
        result = analyse_chart_candles(payload)
        self.assertEqual(result["completed_candle_count"], 5000)
        self.assertEqual(len(result["indicator_series"]), 5000)
        self.assertEqual(result["indicator_series_cap"], 5000)
        self.assertIsNotNone(result["indicator_series"][-1]["rsi14"])
        self.assertIsNotNone(result["indicator_series"][-1]["macd_histogram"])

    def test_forming_candle_is_returned_for_display_but_not_in_indicator_series(self):
        result = analyse_chart_candles(self.payload)
        self.assertTrue(result["latest_candle_is_forming"])
        self.assertEqual(result["candles"][-1]["time"], result["forming_candle_time"])
        self.assertNotEqual(result["indicator_series"][-1]["time"], result["forming_candle_time"])
        self.assertTrue(result["forming_candle_excluded"])

    def test_previous_bar_pivots_and_fibonacci_contract_are_present(self):
        result = analyse_chart_candles(self.payload)
        pivots = result["structure"]["previous_bar_pivots"]
        self.assertEqual(pivots["method"], "classic_floor_pivots_from_previous_completed_candle")
        self.assertIn("pivot", pivots)
        self.assertIn("r1", pivots)
        self.assertIn("s1", pivots)
        self.assertIn("fibonacci", result["structure"])

    def test_endpoint_uses_the_selected_provider_candle_payload(self):
        payload = self.payload
        payload.update({
            "provider": "Bybit",
            "provider_family": "bybit_linear",
            "provider_instrument": "EURUSDUSDT",
            "instrument_type": "USDT-settled FX perpetual derivative",
            "price_basis": "bybit_eurusdusdt_last_trade_derivative_not_otc_spot",
            "source_semantics": {"price": "Bybit linear EURUSDUSDT last traded contract price"},
        })
        with patch("v6.forecast_api.chart_candles", return_value=payload):
            result = chart_analysis(provider="bybit", timeframe="H1", limit=300)
        self.assertEqual(result["provider_family"], "bybit_linear")
        self.assertEqual(result["provider_instrument"], "EURUSDUSDT")
        self.assertEqual(result["price_basis"], "bybit_eurusdusdt_last_trade_derivative_not_otc_spot")
        self.assertEqual(result["candles"], payload["candles"])
        self.assertFalse(result["trading_enabled"])

    def test_provider_volume_is_kept_source_labelled(self):
        payload = self.payload
        for index, candle in enumerate(payload["candles"]):
            if candle.get("is_complete"):
                candle["volume"] = float(index + 1)
        result = analyse_chart_candles(payload)
        self.assertIn("source-dependent", result["volume_semantics"])
        self.assertIsNotNone(result["volume_profile_24_bins"])
        self.assertTrue(any(row["rolling_vwap24"] is not None for row in result["indicator_series"]))


if __name__ == "__main__":
    unittest.main()
