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


def test_twelve_data_chart_source_is_explicit_and_does_not_use_fallback(monkeypatch):
    monkeypatch.setattr(synthetic_api, "_assert_synthetic_research_access", lambda token: None)
    frame = _ohlc_frame()
    monkeypatch.setattr("v6.twelvedata.fetch_candles", lambda *args, **kwargs: frame.copy(deep=True))
    result = synthetic_api.synthetic_fx_chart_analysis(
        route="GBP", timeframe="H1", limit=100, provider="twelve_data",
    )
    assert result["provider_family"] == "twelve_data"
    assert result["provider_selection"] == "twelve_data"
    assert result["completed_candle_count"] == 40
    assert result["source_provider"] == "Twelve Data"
    assert result["candles"][0]["is_complete"] is True
    assert result["source_semantics"]["price_basis"] == "provider OHLC; not executable broker bid/ask"


def test_dukascopy_chart_source_preserves_spread_and_quote_update_semantics(monkeypatch):
    monkeypatch.setattr(synthetic_api, "_assert_synthetic_research_access", lambda token: None)
    frame = _ohlc_frame(dukascopy=True)
    monkeypatch.setattr("v6.dukascopy_data.fetch_candles", lambda timeframe: frame.copy(deep=True))
    result = synthetic_api.synthetic_fx_chart_analysis(
        route="GBP", timeframe="H1", limit=100, provider="dukascopy",
    )
    assert result["provider_family"] == "dukascopy"
    assert result["provider_selection"] == "dukascopy"
    assert result["completed_candle_count"] == 40
    assert result["candles"][-1]["median_spread"] == 0.00008
    assert result["candles"][-1]["quote_updates"] == 25
    assert "not traded volume" in result["source_semantics"]["activity"]


def test_dukascopy_rejects_unsupported_timeframes_without_substitution(monkeypatch):
    monkeypatch.setattr(synthetic_api, "_assert_synthetic_research_access", lambda token: None)
    try:
        synthetic_api.synthetic_fx_chart_analysis(
            route="GBP", timeframe="H4", limit=100, provider="dukascopy",
        )
    except Exception as exc:
        assert getattr(exc, "status_code", None) == 400
        assert "dukascopy chart supports" in str(exc.detail)
    else:
        raise AssertionError("Dukascopy H4 must not silently substitute another source")
