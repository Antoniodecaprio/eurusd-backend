import unittest
from unittest.mock import Mock, patch
import pandas as pd
import v6.alpha_vantage as alpha

class AlphaVantageDailyTests(unittest.TestCase):
    def setUp(self):
        alpha.reset_cache_for_tests()
    def tearDown(self):
        alpha.reset_cache_for_tests()
    def test_requires_explicit_api_key(self):
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(alpha.AlphaVantageError, 'not configured'):
                alpha.fetch_daily_candles()
    @patch('v6.alpha_vantage.requests.get')
    def test_parses_daily_ohlc_and_labels_no_volume_semantics(self, get):
        response = Mock()
        response.json.return_value = {'Meta Data': {'2. From Symbol': 'EUR', '3. To Symbol': 'USD'}, 'Time Series FX (Daily)': {'2026-12-24': {'1. open': '1.1750', '2. high': '1.1800', '3. low': '1.1700', '4. close': '1.1780'}, '2026-12-23': {'1. open': '1.1740', '2. high': '1.1790', '3. low': '1.1690', '4. close': '1.1750'}}}
        get.return_value = response
        with patch.dict('os.environ', {'ALPHA_VANTAGE_API_KEY': 'test-key'}):
            frame = alpha.fetch_daily_candles()
        self.assertEqual(len(frame), 2)
        self.assertIsNotNone(frame.index.tz)
        self.assertAlmostEqual(frame.iloc[-1]['Close'], 1.1780)
        self.assertEqual(frame.attrs['source'], 'Alpha Vantage FX_DAILY')
        self.assertEqual(frame.attrs['provider_timeframe'], 'D1')
        self.assertFalse(frame.attrs['traded_volume_available'])
        self.assertNotIn('Volume', frame.columns)
        self.assertEqual(get.call_args.kwargs['params']['function'], 'FX_DAILY')
        self.assertEqual(get.call_args.kwargs['params']['outputsize'], 'compact')
        self.assertGreaterEqual(frame.attrs['request_duration_ms'], 0)
        self.assertNotIn('apikey', frame.attrs)
        self.assertEqual(frame.attrs['api_daily_request_budget'], 20)
    @patch('v6.alpha_vantage.requests.get')
    def test_local_daily_budget_stops_before_provider_free_limit(self, get):
        response = Mock()
        response.json.return_value = {'Time Series FX (Daily)': {
            '2026-12-24': {'1. open': '1.17', '2. high': '1.18', '3. low': '1.16', '4. close': '1.175'}
        }}
        get.return_value = response
        with patch.dict('os.environ', {'ALPHA_VANTAGE_API_KEY': 'test-key'}):
            for _ in range(20):
                alpha.fetch_daily_candles(force_refresh=True)
            with self.assertRaisesRegex(alpha.AlphaVantageError, 'daily request budget'):
                alpha.fetch_daily_candles(force_refresh=True)
        self.assertEqual(get.call_count, 20)
        usage = alpha.usage_status()
        self.assertEqual(usage['daily_requests_today'], 20)
        self.assertEqual(usage['local_daily_request_budget'], 20)

    @patch('v6.alpha_vantage.requests.get')
    def test_api_limit_note_is_not_mistaken_for_empty_valid_data(self, get):
        response = Mock()
        response.json.return_value = {'Note': 'API call frequency limit reached'}
        get.return_value = response
        with patch.dict('os.environ', {'ALPHA_VANTAGE_API_KEY': 'test-key'}):
            with self.assertRaisesRegex(alpha.AlphaVantageError, 'frequency limit'):
                alpha.fetch_daily_candles()

if __name__ == '__main__':
    unittest.main()
