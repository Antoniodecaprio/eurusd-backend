"""BiQuote direct EUR/USD OHLC adapter.

Uses closed midpoint candles from BiQuote's documented OHLC endpoint. Open
bars are excluded. Provider-backfilled bars are excluded from price comparisons
because BiQuote documents that these can use bid or last prices rather than
the live midpoint. FX volume is not traded volume; tickVolume is retained only
as quote-update count.
"""
from __future__ import annotations

from datetime import datetime, timezone
from threading import Lock
from time import monotonic
from typing import Any

import pandas as pd
import requests

BASE_URL = "https://biquote.io"
_SYMBOL = "EURUSD"
_INTERVALS = {"M15": "15m", "H1": "1h", "D1": "1d"}
_LIMITS = {"M15": 192, "H1": 168, "D1": 500}
_CACHE_TTL = {"M15": 45.0, "H1": 120.0, "D1": 1800.0}
_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_CACHE_LOCK = Lock()


class BiQuoteDataError(RuntimeError):
    """BiQuote direct EUR/USD candles are unavailable or invalid."""


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return str(value).strip().lower() in {"true", "1", "yes"}


def _parse_bars(
    payload: Any,
    timeframe: str,
    *,
    now: datetime | None = None,
) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise BiQuoteDataError("BiQuote OHLC response is not an object")
    if str(payload.get("symbol", "")).upper() != _SYMBOL:
        raise BiQuoteDataError("BiQuote OHLC symbol mismatch")
    expected_interval = _INTERVALS[timeframe]
    if str(payload.get("interval", "")).lower() != expected_interval:
        raise BiQuoteDataError("BiQuote OHLC interval mismatch")
    bars = payload.get("bars")
    if not isinstance(bars, list):
        raise BiQuoteDataError("BiQuote OHLC bars are missing")

    current = pd.Timestamp(now or datetime.now(timezone.utc))
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
    interval = {
        "M15": pd.Timedelta(minutes=15),
        "H1": pd.Timedelta(hours=1),
        "D1": pd.Timedelta(days=1),
    }[timeframe]
    valid_rows: list[tuple[Any, float, float, float, float, int]] = []
    open_count = backfilled_count = premature_count = invalid_count = 0
    for bar in bars:
        if not isinstance(bar, dict):
            invalid_count += 1
            continue
        if _truthy(bar.get("isOpen", False)):
            open_count += 1
            continue
        if _truthy(bar.get("backfilled", False)):
            backfilled_count += 1
            continue
        try:
            timestamp = pd.to_datetime(bar.get("openTime"), utc=True, errors="raise")
            if timestamp + interval > current:
                premature_count += 1
                continue
            open_, high, low, close = (
                float(bar[name]) for name in ("open", "high", "low", "close")
            )
            if not all(pd.notna(value) and value > 0 for value in (open_, high, low, close)):
                raise ValueError("non-positive OHLC")
            if high < max(open_, close, low) or low > min(open_, close, high):
                raise ValueError("invalid OHLC envelope")
            quote_updates = int(bar.get("tickVolume") or 0)
            if quote_updates < 0:
                raise ValueError("negative quote update count")
            valid_rows.append((timestamp, open_, high, low, close, quote_updates))
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid_count += 1

    if not valid_rows:
        raise BiQuoteDataError(
            "BiQuote returned no closed, non-backfilled, valid midpoint candles"
        )
    frame = pd.DataFrame(
        [(open_, high, low, close, ticks)
         for _, open_, high, low, close, ticks in valid_rows],
        index=pd.DatetimeIndex([row[0] for row in valid_rows], name="Datetime"),
        columns=["Open", "High", "Low", "Close", "QuoteUpdates"],
    )
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame.attrs.update({
        "source": "BiQuote",
        "provider_family": "biquote",
        "symbol": "EUR/USD",
        "price_component": "provider_midpoint_ohlc",
        "bid_ask_available": False,
        "historical_only": True,
        "realtime_stream": False,
        "rolling_window": True,
        "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_status": "miss",
        "cache_age_seconds": 0.0,
        "provider_timeframe": timeframe,
        "provider_window_semantics": (
            "rolling_recent_history_not_a_complete_archive"
        ),
        "provider_returned_bar_count": len(bars),
        "closed_non_backfilled_bar_count": len(frame),
        "open_bar_excluded_count": open_count,
        "backfilled_bar_excluded_count": backfilled_count,
        "premature_bar_excluded_count": premature_count,
        "invalid_bar_count": invalid_count,
        "price_basis_note": "Midpoint OHLC from live tick aggregation; backfilled bars excluded.",
        "activity_measure_column": "QuoteUpdates",
        "activity_measure_semantics": "quote_update_count",
        "activity_measure_definition": "BiQuote tickVolume; not executed or centralised traded volume.",
        "traded_volume_available": False,
        "centralized_traded_volume_available": False,
    })
    return frame


def fetch_candles(
    timeframe: str,
    *,
    session: requests.Session | None = None,
    timeout: tuple[float, float] = (3.0, 12.0),
) -> pd.DataFrame:
    tf = str(timeframe).strip().upper()
    if tf not in _INTERVALS:
        raise ValueError(f"Unsupported BiQuote timeframe: {timeframe}")
    now = monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(tf)
        if cached and now - cached[0] < _CACHE_TTL[tf]:
            result = cached[1].copy(deep=True)
            result.attrs = dict(cached[1].attrs)
            result.attrs["cache_status"] = "hit"
            result.attrs["cache_age_seconds"] = round(now - cached[0], 2)
            return result

    client = session or requests
    try:
        response = client.get(
            f"{BASE_URL}/api/{_SYMBOL}/ohlc",
            params={"interval": _INTERVALS[tf], "limit": _LIMITS[tf]},
            timeout=timeout,
        )
        response.raise_for_status()
        frame = _parse_bars(response.json(), tf, now=datetime.now(timezone.utc))
    except BiQuoteDataError:
        raise
    except Exception as exc:
        raise BiQuoteDataError(
            f"BiQuote {tf} OHLC retrieval failed: {type(exc).__name__}: {' '.join(str(exc).split())[:180]}"
        ) from exc

    with _CACHE_LOCK:
        _CACHE[tf] = (monotonic(), frame.copy(deep=True))
    return frame


def reset_cache_for_tests() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()
