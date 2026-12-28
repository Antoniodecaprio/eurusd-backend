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

    @patch("v6.market_data.dukascopy_data.fetch_candles", side_effect=RuntimeError("Dukascopy unavailable"))
    @patch("v6.provider_comparison._fetch_yahoo")
    @patch("v6.market_data.fetch_twelve_data_candles", side_effect=TwelveDataError("provider unavailable"))
    def test_main_market_path_reuses_the_shared_yahoo_adapter_after_dukascopy_fails(
        self, twelve, yahoo, dukascopy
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
    @patch("v6.market_data.fetch_twelve_data_candles", side_effect=TwelveDataError("provider unavailable"))
    def test_daily_market_path_uses_the_shared_yahoo_adapter(
        self, twelve, yahoo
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
    @patch("v6.market_data.fetch_twelve_data_candles", side_effect=TwelveDataError("Twelve Data HTTP 429"))
    def test_persisted_candles_are_used_when_all_live_providers_fail(
        self, twelve, yahoo, dukascopy, persisted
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


    def test_d1_synthetic_utc_reference_is_not_selected_into_forecast_input(self):
        with patch("v6.market_data._download", side_effect=MarketDataError("direct feeds unavailable")), \
             patch("v6.synthetic_provider.fetch_candles") as synthetic:
            with self.assertRaises(MarketDataError):
                fetch_timeframe(
                    "D1", now=pd.Timestamp("2026-12-16T12:00:00Z"),
                    minimum_candles=2,
                )
        synthetic.assert_not_called()


    def test_h4_keeps_primary_derived_candles_when_primary_is_ready(self):
        index = pd.date_range("2026-12-16T04:00:00Z", periods=8, freq="1h")
        close = [1.08 + i * 0.0001 for i in range(8)]
        h1 = pd.DataFrame({
            "open": close,
            "high": [v + 0.0002 for v in close],
            "low": [v - 0.0002 for v in close],
            "close": close,
        }, index=index)
        h1.attrs["source"] = "Twelve Data"
        from v6.data_quality import DataQuality
        base_quality = DataQuality(
            timeframe="H1", source="Twelve Data", candle_count=8,
            last_candle_close_utc="2026-12-16T12:00:00+00:00",
            age_seconds=3600.0, stale=False, duplicate_count=0,
            invalid_count=0, missing_interval_count=0, ready=True,
            reasons=(), market_session_status="open",
        )
        with patch("v6.synthetic_provider.fetch_candles") as synthetic, \
             patch("v6.market_data.dukascopy_data.fetch_candles", side_effect=RuntimeError("offline")), \
             patch("v6.provider_comparison._fetch_yahoo", side_effect=RuntimeError("offline")):
            candles, metadata = fetch_timeframe(
                "H4", now=pd.Timestamp("2026-12-16T13:00:00Z"),
                minimum_candles=2, base_h1=(h1, base_quality),
            )
        self.assertIn("Twelve Data", metadata["source"])
        self.assertTrue(metadata["quality"]["ready"])
        self.assertEqual(len(candles), 2)
        synthetic.assert_called_once()


    def test_market_snapshot_still_resolves_h4_when_h1_provider_is_unavailable(self):
        from v6.data_quality import DataQuality
        # fetch_timeframe returns normalized lowercase OHLC columns; keep the
        # mocked resolver result aligned with that production contract.
        h4 = self.make_provider_frame(periods=3, freq="4h").rename(columns=str.lower)
        quality = DataQuality(
            timeframe="H4", source="BiQuote synthetic EUR/USD JPY cross",
            candle_count=3, last_candle_close_utc="2026-12-16T12:00:00+00:00",
            age_seconds=3600.0, stale=False, duplicate_count=0,
            invalid_count=0, missing_interval_count=0, ready=True,
            reasons=(), market_session_status="open",
        ).as_dict()
        metadata = {"source":"BiQuote synthetic EUR/USD JPY cross","quality":quality}
        with patch("v6.market_data._download", side_effect=MarketDataError("H1 provider unavailable")), \
             patch("v6.market_data.fetch_timeframe", return_value=(h4, metadata)) as resolver:
            result = market_data.fetch_market_snapshot(
                ("H1", "H4"), minimum_candles=2, include_candles=True
            )
        resolver.assert_called_once()
        self.assertIsNone(resolver.call_args.kwargs["base_h1"])
        self.assertEqual(result["timeframes"]["H4"]["status"], "ready")
        self.assertEqual(len(result["timeframes"]["H4"]["candles"]), 3)
        self.assertEqual(result["timeframes"]["H1"]["status"], "unavailable")

    def test_h4_resolves_synthetic_when_h1_base_is_absent(self):
        synthetic_index = pd.date_range("2026-12-16T00:00:00Z", periods=3, freq="4h")
        synthetic = pd.DataFrame({
            "open": [1.08, 1.081, 1.082],
            "high": [1.081, 1.082, 1.083],
            "low": [1.079, 1.080, 1.081],
            "close": [1.0805, 1.0815, 1.0825],
        }, index=synthetic_index)
        synthetic.attrs.update({
            "source": "BiQuote synthetic EUR/USD JPY cross",
            "synthetic_route": "JPY",
            "provider_family": "biquote_currency_cross",
        })
        synthetic_quality = {
            "ready": True,
            "source": "BiQuote synthetic EUR/USD JPY cross",
            "synthetic_route": "JPY",
            "provider_family": "biquote_currency_cross",
            "reasons": [],
        }
        with patch.dict("os.environ", {"TWELVE_DATA_KEY": ""}), \\
             patch("v6.market_data.dukascopy_data.fetch_candles", side_effect=RuntimeError("offline")), \\
             patch("v6.provider_comparison._fetch_yahoo", side_effect=RuntimeError("offline")), \\
             patch("v6.market_data._fetch_synthetic_timeframe", return_value=(synthetic, synthetic_quality)):
            candles, metadata = fetch_timeframe(
                "H4", now=pd.Timestamp("2026-12-16T13:00:00Z"),
                minimum_candles=2, base_h1=None,
            )
        self.assertEqual(metadata["source"], "BiQuote synthetic EUR/USD JPY cross")
        self.assertEqual(metadata["synthetic_route"], "JPY")
        self.assertEqual(len(candles), 3)
        self.assertTrue(metadata["quality"]["ready"])

    def test_h4_uses_certified_synthetic_source_only_after_primary_not_ready(self):
        index = pd.date_range("2026-12-16T04:00:00Z", periods=8, freq="1h")
        close = [1.08 + i * 0.0001 for i in range(8)]
        h1 = pd.DataFrame({
            "open": close,
            "high": [v + 0.0002 for v in close],
            "low": [v - 0.0002 for v in close],
            "close": close,
        }, index=index)
        from v6.data_quality import DataQuality
        base_quality = DataQuality(
            timeframe="H1", source="test-primary", candle_count=8,
            last_candle_close_utc="2026-12-16T12:00:00+00:00",
            age_seconds=3600.0, stale=False, duplicate_count=0,
            invalid_count=0, missing_interval_count=0, ready=False,
            reasons=("insufficient_completed_candles",),
            market_session_status="open",
        )
        synthetic_index = pd.date_range("2026-12-16T00:00:00Z", periods=3, freq="4h")
        synthetic = pd.DataFrame({
            "open": [1.08, 1.081, 1.082],
            "high": [1.081, 1.082, 1.083],
            "low": [1.079, 1.080, 1.081],
            "close": [1.0805, 1.0815, 1.0825],
        }, index=synthetic_index)
        synthetic.attrs.update({
            "source": "BiQuote synthetic EUR/USD JPY cross",
            "synthetic_route": "JPY",
        })
        now = pd.Timestamp("2026-12-16T13:00:00Z")
        with patch("v6.synthetic_provider.fetch_candles", return_value=synthetic), \
             patch("v6.market_data.dukascopy_data.fetch_candles", side_effect=RuntimeError("offline")), \
             patch("v6.provider_comparison._fetch_yahoo", side_effect=RuntimeError("offline")):
            candles, metadata = fetch_timeframe(
                "H4", now=now, minimum_candles=2,
                base_h1=(h1, base_quality),
            )
        self.assertEqual(metadata["source"], "BiQuote synthetic EUR/USD JPY cross")
        self.assertTrue(metadata["quality"]["ready"])
        self.assertEqual(metadata["quality"]["synthetic_route"], "JPY")
        self.assertEqual(len(candles), 3)


if __name__ == "__main__":
    unittest.main()
