"""Dukascopy historical EUR/USD candle adapter.

This adapter uses the public Dukascopy historical feed through dukascopy-python.
It is a historical research source, not a guaranteed streaming/live quote API.
Bid and ask candles are fetched separately and combined into midpoint OHLC;
their difference is retained as a spread estimate for research only.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from threading import Lock
from time import monotonic
from typing import Any

import pandas as pd

_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_CACHE_LOCK = Lock()
_CACHE_TTL = {"M15": 60.0, "H1": 180.0, "D1": 900.0}
_LOOKBACK_DAYS = {"M15": 30, "H1": 90, "D1": 730}
_INTERVALS = {
    "M15": (15, "MINUTE"),
    "H1": (1, "HOUR"),
}


class DukascopyError(RuntimeError):
    """Dukascopy historical retrieval failed or returned invalid data."""


def _field(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _side_frame(items: Any) -> pd.DataFrame:
    rows = []
    for item in items:
        timestamp = _field(item, "timestamp")
        if timestamp is None:
            continue
        rows.append({
            "time": pd.to_datetime(timestamp, utc=True),
            "Open": float(_field(item, "open")),
            "High": float(_field(item, "high")),
            "Low": float(_field(item, "low")),
            "Close": float(_field(item, "close")),
        })
    if not rows:
        raise DukascopyError("Dukascopy returned no completed candles")
    frame = pd.DataFrame(rows).set_index("time").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame


def _duka_session(duka: Any) -> Any:
    """Use the request headers documented by the Dukascopy feed maintainer."""
    session = duka.create_session(retries=7)
    original_send = session.send

    def send_with_chart_headers(request: Any, **kwargs: Any) -> Any:
        request.headers.update({
            "Origin": "https://chart.dukascopy.com",
            "Referer": "https://chart.dukascopy.com",
        })
        return original_send(request, **kwargs)

    session.send = send_with_chart_headers
    return session


def _fetch_side(duka: Any, instrument: Any, interval: int, unit: Any,
                side: Any, start: datetime, end: datetime) -> pd.DataFrame:
    items = duka.fetch_candles(
        instrument=instrument,
        interval=interval,
        time_unit=unit,
        offer_side=side,
        start=start,
        end=end,
        version=2,
        create_session=lambda: _duka_session(duka),
    )
    return _side_frame(items)


def fetch_candles(timeframe: str) -> pd.DataFrame:
    """Fetch completed Dukascopy midpoint candles for M15 or H1."""
    tf = timeframe.upper()
    if tf not in _INTERVALS:
        raise ValueError(f"Unsupported Dukascopy timeframe: {timeframe}")
    now = datetime.now(timezone.utc)
    with _CACHE_LOCK:
        cached = _CACHE.get(tf)
        if cached and monotonic() - cached[0] < _CACHE_TTL[tf]:
            result = cached[1].copy(deep=True)
            result.attrs = dict(cached[1].attrs)
            result.attrs["cache_status"] = "hit"
            result.attrs["cache_age_seconds"] = round(monotonic() - cached[0], 2)
            return result

    try:
        import dukascopy_python as duka
        from dukascopy_python.instruments import I_EUR_USD

        interval, unit_name = _INTERVALS[tf]
        unit = getattr(duka.TimeUnit, unit_name)
        start = now - timedelta(days=_LOOKBACK_DAYS[tf])
        bid = _fetch_side(duka, I_EUR_USD, interval, unit, duka.OfferSide.BID, start, now)
        ask = _fetch_side(duka, I_EUR_USD, interval, unit, duka.OfferSide.ASK, start, now)
        common = bid.index.intersection(ask.index).sort_values()
        if common.empty:
            raise DukascopyError("Dukascopy bid and ask feeds have no matching candle timestamps")
        bid, ask = bid.loc[common], ask.loc[common]
        frame = pd.DataFrame(index=common)
        for column in ("Open", "High", "Low", "Close"):
            frame[column] = (bid[column] + ask[column]) / 2.0
        frame["AskMinusBidOpen"] = ask["Open"] - bid["Open"]
        frame["AskMinusBidHigh"] = ask["High"] - bid["High"]
        frame["AskMinusBidLow"] = ask["Low"] - bid["Low"]
        frame["AskMinusBidClose"] = ask["Close"] - bid["Close"]
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        if frame.empty:
            raise DukascopyError("Dukascopy returned no matched valid bid/ask candles")
        frame.attrs.update({
            "source": "Dukascopy historical feed",
            "symbol": "EUR/USD",
            "price_component": "midpoint_from_bid_ask",
            "bid_ask_available": True,
            "spread_measure": "ask_minus_bid",
            "historical_only": True,
            "realtime_stream": False,
            "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
            "provider_timeframe": tf,
            "matched_bid_ask_candles": int(len(frame)),
        })
    except DukascopyError:
        raise
    except Exception as exc:
        raise DukascopyError(
            f"Dukascopy {tf} retrieval failed: {type(exc).__name__}: {str(exc)[:180]}"
        ) from exc

    with _CACHE_LOCK:
        _CACHE[tf] = (monotonic(), frame.copy(deep=True))
    return frame


def reset_cache_for_tests() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
