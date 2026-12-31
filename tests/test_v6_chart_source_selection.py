from datetime import datetime, timedelta, timezone

import pandas as pd

from v6 import synthetic_api


def _ohlc_frame(count=40, *, dukascopy=False):
    index = pd.date_range(
        datetime.now(timezone.utc) - timedelta(hours=count + 2),
        periods=count,
        freq="h",
    )
    base = [1.08 + i * 0.00001 for i in range(count)]
    frame = pd.DataFrame({
        "Open": base,
        "High": [value + 0.0002 for value in base],
        "Low": [value - 0.0002 for value in base],
        "Close": [value + 0.00005 for value in base],
    }, index=index)
    if dukascopy:
        frame["MedianSpread"] = 0.00008
        frame["QuoteUpdates"] = 25
        frame.attrs.update({
            "source": "Dukascopy historical bid/ask ticks",
            "provider_family": "dukascopy",
            "price_component": "midpoint_from_same_timestamp_bid_ask_ticks",
            "bid_ask_available": True,
            "spread_measure": "median ask_minus_bid from tick observations per candle",
            "historical_only": True,
            "realtime_stream": False,
            "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
            "lookback_days": 7,
            "tick_count": count * 25,
            "history_completeness": "complete_for_requested_lookback",
            "activity_measure_definition": "tick count, not traded volume",
            "traded_volume_available": False,
        })
    else:
        frame.attrs.update({
            "source": "Twelve Data",
            "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
        })
    return frame



def _assert_source_indicators_match_chart_values(result):
    assert len(result["indicator_series"]) == result["completed_candle_count"]
    latest = result["indicator_series"][-1]
    assert latest["time"] == result["as_of_candle"]
    assert result["trend"]["ema20"] == latest["ema20"]
    assert result["trend"]["ema50"] == latest["ema50"]
    assert result["momentum"]["rsi14"] == latest["rsi14"]
    assert result["momentum"]["macd_histogram"] == latest["macd_histogram"]
    assert result["trend_strength"]["adx14"] == latest["adx14"]
    assert result["volatility"]["atr14"] == latest["atr14"]
    assert latest["ema20"] != latest["ema50"]
    assert latest["atr14"] > 0

def test_twelve_data_chart_source_is_explicit_and_does_not_use_fallback(monkeypatch):
    monkeypatch.setattr(synthetic_api, "_assert_synthetic_research_access", lambda token: None)
    frame = _ohlc_frame(120)
    monkeypatch.setattr("v6.twelvedata.fetch_candles", lambda *args, **kwargs: frame.copy(deep=True))
    result = synthetic_api.synthetic_fx_chart_analysis(
        route="GBP", timeframe="H1", limit=120, provider="twelve_data",
    )
    assert result["provider_family"] == "twelve_data"
    assert result["provider_selection"] == "twelve_data"
    assert result["completed_candle_count"] == 120
    assert result["source_provider"] == "Twelve Data"
    assert result["candles"][0]["is_complete"] is True
    assert result["source_semantics"]["price_basis"] == "provider OHLC; not executable broker bid/ask"
    _assert_source_indicators_match_chart_values(result)


def test_dukascopy_chart_source_returns_deep_bid_ohlc_history(monkeypatch):
    monkeypatch.setattr(synthetic_api, "_assert_synthetic_research_access", lambda token: None)
    frame = _ohlc_frame(120, dukascopy=True)
    frame.attrs.update({
        "source": "Dukascopy native historical BID OHLC",
        "price_basis": "dukascopy_bid_ohlc_not_midpoint_or_executable_ask",
        "history_completeness": "requested_depth_returned",
        "lookback_days": 40,
    })
    monkeypatch.setattr(
        "v6.dukascopy_data.fetch_historical_candles",
        lambda timeframe, limit=5000: frame.copy(deep=True),
    )
    result = synthetic_api.synthetic_fx_chart_analysis(
        route="GBP", timeframe="H1", limit=5000, provider="dukascopy",
    )
    assert result["provider_family"] == "dukascopy"
    assert result["provider_selection"] == "dukascopy"
    assert result["completed_candle_count"] == 120
    assert result["candles"][-1]["price_side"] == "bid"
    assert result["source_semantics"]["price_basis"] == "dukascopy_bid_ohlc_not_midpoint_or_executable_ask"
    assert result["quality"]["requested_candle_count"] == 5000
    assert result["quality"]["history_completeness"] == "requested_depth_returned"
    _assert_source_indicators_match_chart_values(result)


def test_currency_derived_uses_deep_component_history_when_biquote_archive_is_shallow(monkeypatch):
    monkeypatch.setattr(synthetic_api, "_assert_synthetic_research_access", lambda token: None)
    monkeypatch.setattr(synthetic_api, "load_synthetic_candles", lambda *args, **kwargs: [])
    frame = _ohlc_frame(120)
    frame.attrs.update({
        "source": "Dukascopy component BID OHLC cross-rate",
        "price_basis": "dukascopy_component_bid_ohlc_derived_envelope_not_tick_midpoint",
        "history_completeness": "provider_history_shorter_than_requested_depth",
        "component_candle_counts": {"EUR/GBP": 120, "GBP/USD": 120},
        "matched_component_candle_count": 120,
    })
    monkeypatch.setattr(
        "v6.dukascopy_data.fetch_currency_derived_candles",
        lambda route, timeframe, limit=5000: frame.copy(deep=True),
    )
    result = synthetic_api.synthetic_fx_chart_analysis(
        route="GBP", timeframe="H1", limit=5000, provider="currency_derived", history_mode="component_history",
    )
    assert result["provider_selection"] == "currency_derived"
    assert result["provider_family"] == "currency_derived_dukascopy_components"
    assert result["completed_candle_count"] == 120
    assert result["quality"]["model_eligible_candle_count"] == 0
    assert result["candles"][-1]["forecast_feature_eligible"] is False
    assert "conservative component-bar envelope" in result["source_semantics"]["high_low_semantics"].lower()
    _assert_source_indicators_match_chart_values(result)


def test_dukascopy_rejects_unsupported_timeframes_without_substitution(monkeypatch):
    monkeypatch.setattr(synthetic_api, "_assert_synthetic_research_access", lambda token: None)
    try:
        synthetic_api.synthetic_fx_chart_analysis(
            route="GBP", timeframe="M5", limit=100, provider="dukascopy",
        )
    except Exception as exc:
        assert getattr(exc, "status_code", None) == 400
        assert "dukascopy chart supports" in str(exc.detail)
    else:
        raise AssertionError("Dukascopy H4 must not silently substitute another source")
