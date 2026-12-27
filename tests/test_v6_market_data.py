import unittest
from unittest.mock import patch

import pandas as pd

import v6.market_data as market_data
from v6.market_data import MarketDataError, fetch_timeframe
from v6.twelvedata import TwelveDataError


class MarketDataAdapterTests(unittest.TestCase):
    def make_provider_frame(self, periods=160, freq="15min"):
        index = pd.date_range(
            "2026-11-25T00:00:00Z", periods=periods, freq=freq
        )
        close = [1.10 + i * 0.00001 for i in range(periods)]
        return pd.DataFrame(
            {
                "Open": close,
                "High": [p + 0.0002 for p in close],
                "Low": [p - 0.0002 for p in close],
                "Close": close,
                "Volume": [0] * periods,
            },
            index=index,
        )

    @patch("v6.market_data._download")
    def test_m15_adapter_returns_completed_candles_and_source_metadata(self, download):
        download.return_value = self.make_provider_frame()
        download.return_value.attrs["source"] = "test-provider"
        download.return_value.attrs["symbol"] = "EUR/USD"
        now = pd.Timestamp("2026-11-26T16:05:00Z")
        candles, metadata = fetch_timeframe(
            "M15", now=now, minimum_candles=100
        )
        self.assertGreaterEqual(len(candles), 100)
        self.assertLessEqual(candles.index[-1] + pd.Timedelta(minutes=15), now)
        self.assertEqual(metadata["source"], "test-provider")
        self.assertEqual(metadata["symbol"], "EURUSD=X")
        self.assertEqual(metadata["normalized_symbol"], "EUR/USD")
        self.assertEqual(metadata["provider_symbol"], "EUR/USD")
        self.assertTrue(metadata["quality"]["ready"])

    @patch("v6.market_data._download")
    def test_empty_provider_response_raises_market_data_error(self, download):
        download.side_effect = MarketDataError("provider unavailable")
        with self.assertRaises(MarketDataError):
            fetch_timeframe("M15", minimum_candles=10)

    def test_unsupported_timeframe_is_rejected(self):
        with self.assertRaises(ValueError):
            fetch_timeframe("M5")

    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.market_data.oanda.fetch_candles")
    @patch("v6.market_data.oanda.is_configured", return_value=True)
    @patch("v6.market_data.fetch_twelve_data_candles", side_effect=TwelveDataError("provider unavailable"))
    def test_oanda_is_used_before_yahoo_when_twelve_data_fails(
        self, twelve, oanda_configured, oanda_fetch, yahoo
    ):
        frame = self.make_provider_frame(periods=160, freq="1h")
        frame.attrs["source"] = "OANDA v20 (practice)"
        with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.object(
            market_data, "_cache", {}
        ):
            oanda_fetch.return_value = frame
            downloaded = market_data._download("60m", "60d")
        self.assertEqual(downloaded.attrs["source"], "OANDA v20 (practice)")
        oanda_fetch.assert_called_once_with("H1")
        yahoo.assert_not_called()


    @patch("v6.market_data.oanda.fetch_candles")
    @patch("v6.market_data.oanda.is_configured", return_value=True)
    @patch("v6.market_data.fetch_twelve_data_candles")
    def test_fresh_oanda_replaces_stale_twelve_data_fallback(
        self, twelve, oanda_configured, oanda_fetch
    ):
        twelve_frame = self.make_provider_frame(periods=160, freq="1h")
        twelve_frame.attrs.update({
            "source": "Twelve Data",
            "cache_status": "stale_if_error",
            "stale_cache_fallback": True,
        })
        oanda_frame = self.make_provider_frame(periods=160, freq="1h")
        oanda_frame.attrs.update({
            "source": "OANDA v20 (practice)",
            "cache_status": "miss",
            "stale_cache_fallback": False,
        })
        twelve.return_value = twelve_frame
        oanda_fetch.return_value = oanda_frame
        with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.object(
            market_data, "_cache", {}
        ):
            downloaded = market_data._download("60m", "60d")
        self.assertEqual(downloaded.attrs["source"], "OANDA v20 (practice)")
        self.assertFalse(downloaded.attrs["stale_cache_fallback"])
        oanda_fetch.assert_called_once_with("H1")

    @patch("v6.market_data.dukascopy_data.fetch_candles", side_effect=RuntimeError("Dukascopy unavailable"))
    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.market_data.oanda.is_configured", return_value=False)
    @patch("v6.market_data.fetch_twelve_data_candles", side_effect=TwelveDataError("provider unavailable"))
    def test_main_market_path_reuses_the_shared_yahoo_adapter_after_dukascopy_fails(
        self, twelve, oanda_configured, yahoo, dukascopy
    ):
        frame = self.make_provider_frame(periods=160, freq="1h")
        frame.attrs["source"] = "Yahoo Finance (chart API)"
        with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.object(
            market_data, "_cache", {}
        ):
            yahoo.return_value = frame
            downloaded = market_data._download("60m", "60d")
        self.assertEqual(downloaded.attrs["source"], "Yahoo Finance (chart API)")
        dukascopy.assert_called_once_with("H1")
        yahoo.assert_called_once_with("H1", "60m", "60d")


    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.market_data.oanda.is_configured", return_value=False)
    @patch("v6.market_data.fetch_twelve_data_candles", side_effect=TwelveDataError("provider unavailable"))
    def test_daily_market_path_uses_the_shared_yahoo_adapter(
        self, twelve, oanda_configured, yahoo
    ):
        frame = self.make_provider_frame(periods=160, freq="1D")
        frame.attrs["source"] = "Yahoo Finance (chart API)"
        with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.object(
            market_data, "_cache", {}
        ):
            yahoo.return_value = frame
            downloaded = market_data._download("1d", "max")
        self.assertEqual(downloaded.attrs["source"], "Yahoo Finance (chart API)")
        yahoo.assert_called_once_with("D1", "1d", "5y")

    @patch("v6.intelligence.store.IntelligenceStore")
    def test_persisted_snapshot_loader_keeps_real_source_timestamp(self, store_class):
        store_class.return_value.latest_market_snapshot.return_value = {
            "snapshot_id": "snap-123",
            "symbol": "EUR/USD",
            "timeframe": "H1",
            "provider": "Twelve Data",
            "provider_family": "twelve_data",
            "retrieved_at": "2026-11-25T20:00:00+00:00",
            "observations": [{
                "time": "2026-11-25T19:00:00+00:00",
                "open": 1.10, "high": 1.11, "low": 1.09, "close": 1.105,
            }],
        }
        frame = market_data._load_persisted_candles("H1")
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.attrs["source_fetched_at_utc"], "2026-11-25T20:00:00+00:00")
        self.assertEqual(frame.attrs["cache_status"], "stale_persisted")
        self.assertTrue(frame.attrs["stale_cache_fallback"])
        self.assertEqual(frame.attrs["persistent_snapshot_id"], "snap-123")


    @patch("v6.market_data._load_persisted_candles")
    @patch("v6.market_data.dukascopy_data.fetch_candles", side_effect=RuntimeError("Dukascopy HTTP 403"))
    @patch("v6.provider_comparison._fetch_yahoo", side_effect=RuntimeError("Yahoo HTTP 429"))
    @patch("v6.market_data.oanda.is_configured", return_value=False)
    @patch("v6.market_data.fetch_twelve_data_candles", side_effect=TwelveDataError("Twelve Data HTTP 429"))
    def test_persisted_candles_are_used_when_all_live_providers_fail(
        self, twelve, oanda_configured, yahoo, dukascopy, persisted
    ):
        frame = self.make_provider_frame(periods=160, freq="1h")
        frame.attrs.update({
            "source": "Twelve Data",
            "symbol": "EUR/USD",
            "source_fetched_at_utc": "2026-11-25T20:00:00+00:00",
            "cache_status": "stale_persisted",
            "stale_cache_fallback": True,
            "persistent_snapshot_id": "snapshot-abc",
        })
        persisted.return_value = frame
        with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.object(
            market_data, "_cache", {}
        ):
            result = market_data._download("60m", "60d")
        self.assertEqual(result.attrs["cache_status"], "stale_persisted")
        self.assertTrue(result.attrs["stale_cache_fallback"])
        self.assertEqual(result.attrs["persistent_snapshot_id"], "snapshot-abc")
        self.assertIn("Twelve Data HTTP 429", result.attrs["last_fetch_error"])
        dukascopy.assert_called_once_with("H1")
        persisted.assert_called_once_with("H1")


    def test_stale_oanda_fallback_continues_to_fresh_dukascopy(self):
        stale_oanda = self.make_provider_frame(periods=160, freq="1h")
        stale_oanda.attrs.update({
            "source": "OANDA v20 (practice)",
            "cache_status": "stale_if_error",
            "stale_cache_fallback": True,
        })
        duka = self.make_provider_frame(periods=160, freq="1h")
        duka.attrs.update({
            "source": "Dukascopy historical bid/ask ticks",
            "cache_status": "miss",
            "stale_cache_fallback": False,
        })

        with patch.dict("os.environ", {"TWELVE_DATA_KEY": ""}), patch.object(
            market_data, "_cache", {}
        ), patch(
            "v6.market_data.oanda.is_configured", return_value=True
        ), patch(
            "v6.market_data.oanda.fetch_candles", return_value=stale_oanda
        ), patch(
            "v6.market_data.dukascopy_data.fetch_candles", return_value=duka
        ) as dukascopy_fetch, patch(
            "v6.provider_comparison._fetch_yahoo"
        ) as yahoo_fetch:
            result = market_data._download("60m", "60d")

        self.assertEqual(result.attrs["source"], "Dukascopy historical bid/ask ticks")
        self.assertFalse(result.attrs["stale_cache_fallback"])
        dukascopy_fetch.assert_called_once_with("H1")
        yahoo_fetch.assert_not_called()

    def test_stale_oanda_fallback_continues_to_yahoo_when_dukascopy_fails(self):
        stale_oanda = self.make_provider_frame(periods=160, freq="1h")
        stale_oanda.attrs.update({
            "source": "OANDA v20 (practice)",
            "cache_status": "stale_if_error",
            "stale_cache_fallback": True,
        })
        yahoo_frame = self.make_provider_frame(periods=160, freq="1h")
        yahoo_frame.attrs.update({
            "source": "Yahoo Finance (chart API)",
            "cache_status": "miss",
            "stale_cache_fallback": False,
        })

        with patch.dict("os.environ", {"TWELVE_DATA_KEY": ""}), patch.object(
            market_data, "_cache", {}
        ), patch(
            "v6.market_data.oanda.is_configured", return_value=True
        ), patch(
            "v6.market_data.oanda.fetch_candles", return_value=stale_oanda
        ), patch(
            "v6.market_data.dukascopy_data.fetch_candles",
            side_effect=RuntimeError("Dukascopy unavailable"),
        ) as dukascopy_fetch, patch(
            "v6.provider_comparison._fetch_yahoo", return_value=yahoo_frame
        ) as yahoo_fetch:
            result = market_data._download("60m", "60d")

        self.assertEqual(result.attrs["source"], "Yahoo Finance (chart API)")
        self.assertFalse(result.attrs["stale_cache_fallback"])
        dukascopy_fetch.assert_called_once_with("H1")
        yahoo_fetch.assert_called_once_with("H1", "60m", "60d")

    def test_stale_twelve_data_fallback_continues_to_yahoo_when_dukascopy_fails(self):
        stale_twelve = self.make_provider_frame(periods=160, freq="1h")
        stale_twelve.attrs.update({
            "source": "Twelve Data",
            "cache_status": "stale_if_error",
            "stale_cache_fallback": True,
        })
        yahoo_frame = self.make_provider_frame(periods=160, freq="1h")
        yahoo_frame.attrs.update({
            "source": "Yahoo Finance (chart API)",
            "cache_status": "miss",
            "stale_cache_fallback": False,
        })

        with patch.dict("os.environ", {"TWELVE_DATA_KEY": "test-key"}), patch.object(
            market_data, "_cache", {}
        ), patch(
            "v6.market_data.fetch_twelve_data_candles", return_value=stale_twelve
        ), patch(
            "v6.market_data.oanda.is_configured", return_value=False
        ), patch(
            "v6.market_data.dukascopy_data.fetch_candles",
            side_effect=RuntimeError("Dukascopy unavailable"),
        ) as dukascopy_fetch, patch(
            "v6.provider_comparison._fetch_yahoo", return_value=yahoo_frame
        ) as yahoo_fetch:
            result = market_data._download("60m", "60d")

        self.assertEqual(result.attrs["source"], "Yahoo Finance (chart API)")
        self.assertFalse(result.attrs["stale_cache_fallback"])
        dukascopy_fetch.assert_called_once_with("H1")
        yahoo_fetch.assert_called_once_with("H1", "60m", "60d")


if __name__ == "__main__":
    unittest.main()
