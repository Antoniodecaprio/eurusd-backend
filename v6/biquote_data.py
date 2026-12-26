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
_INTERVALS = {"M15": "15m", "H1": "1h"}
_LIMITS = {"M15": 192, "H1": 168}
_CACHE_TTL = {"M15": 45.0, "H1": 120.0}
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


def _parse_bars(payload: Any, timeframe: str) -> pd.DataFrame:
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

    rows: list[dict[str, Any]] = []
    open_count = 0
    backfilled_count = 0
    invalid_count = 0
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
            values = {
                name: float(bar[name])
                for name in ("open", "high", "low", "close")
            }
            if not all(pd.notna(value) and value > 0 for value in values.values()):
                raise ValueError("non-positive OHLC")
            if (
                values["high"] < max(values["open"], values["close"], values["low"])
                or values["low"] > min(values["open"], values["close"], values["high"])
            ):
                raise ValueError("invalid OHLC envelope")
            quote_updates = int(bar.get("tickVolume") or 0)
            if quote_updates < 0:
                raise ValueError("negative quote update count")
            rows.append({
                "Open": values["open"],
                "High": values["high"],
                "Low": values["low"],
                "Close": values["close"],
                "QuoteUpdates": quote_updates,
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            invalid_count += 1
    if not rows:
        raise BiQuoteDataError(
            "BiQuote returned no closed, non-backfilled, valid midpoint candles"
        )
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(
        [pd.to_datetime(bar["openTime"], utc=True) for bar in bars
         if isinstance(bar, dict)
         and not _truthy(bar.get("isOpen", False))
         and not _truthy(bar.get("backfilled", False))
         and bar.get("openTime") is not None
         and all(key in bar for key in ("open", "high", "low", "close"))
         and float(bar.get("open") or 0) > 0
         and float(bar.get("high") or 0) > 0
         and float(bar.get("low") or 0) > 0
         and float(bar.get("close") or 0) > 0]
    ))
    # Rebuild the index directly from accepted rows; malformed input rows were
    # excluded above, so preserve alignment by recording timestamps alongside
    # values in the second pass below.
    valid_rows = []
    for bar in bars:
        if not isinstance(bar, dict) or _truthy(bar.get("isOpen", False)) or _truthy(bar.get("backfilled", False)):
            continue
        try:
            timestamp = pd.to_datetime(bar.get("openTime"), utc=True, errors="raise")
            values = [float(bar[name]) for name in ("open", "high", "low", "close")]
            if not all(pd.notna(value) and value > 0 for value in values):
                continue
            if values[1] < max(values[0], values[3], values[2]) or values[2] > min(values[0], values[3], values[1]):
                continue
            valid_rows.append((timestamp, values[0], values[1], values[2], values[3], int(bar.get("tickVolume") or 0)))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    frame = pd.DataFrame(
        [(o, h, l, c, ticks) for _, o, h, l, c, ticks in valid_rows],
        index=pd.DatetimeIndex([row[0] for row in valid_rows], name="Datetime"),
        columns=["Open", "High", "Low", "Close", "QuoteUpdates"],
    )
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    if frame.empty:
        raise BiQuoteDataError("BiQuote OHLC data became empty after validation")
    frame.attrs.update({
        "source": "BiQuote",
        "provider_family": "biquote",
        "symbol": "EUR/USD",
        "price_component": "provider_midpoint_ohlc",
        "bid_ask_available": False,
        "historical_only": False,
        "realtime_stream": True,
        "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "cache_status": "miss",
        "cache_age_seconds": 0.0,
        "provider_timeframe": timeframe,
        "provider_returned_bar_count": len(bars),
        "closed_non_backfilled_bar_count": len(frame),
        "open_bar_excluded_count": open_count,
        "backfilled_bar_excluded_count": backfilled_count,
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
        frame = _parse_bars(response.json(), tf)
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
