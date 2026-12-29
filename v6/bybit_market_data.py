"""Bybit EUR/USD FX perpetual market-data adapter.

Bybit's EURUSDUSDT is a USDT-settled derivative referencing EUR/USD, not OTC
spot FX. Keep its candles isolated from Twelve Data and broker spot history.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from threading import Lock
from time import monotonic
from typing import Any

import requests

BASE_URL = "https://api.bybit.com"
CATEGORY = "linear"
SYMBOL = "EURUSDUSDT"
TIMEFRAMES = {
    "M1": ("1", 60),
    "M3": ("3", 180),
    "M5": ("5", 300),
    "M15": ("15", 900),
    "M30": ("30", 1800),
    "H1": ("60", 3600),
    "H2": ("120", 7200),
    "H4": ("240", 14400),
    "H6": ("360", 21600),
    "H12": ("720", 43200),
    "D1": ("D", 86400),
}
_CACHE_TTL_SECONDS = 2.0
_CACHE: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = Lock()


class BybitMarketDataError(RuntimeError):
    """Bybit did not return a valid EURUSDUSDT candle response."""


def fetch_candles(
    timeframe: str = "M5",
    *,
    limit: int = 300,
    now: datetime | None = None,
    session: Any = requests,
) -> dict[str, Any]:
    """Fetch Bybit candles, preserving the current unfinished candle explicitly."""
    tf = str(timeframe).strip().upper()
    if tf not in TIMEFRAMES:
        raise ValueError(f"Unsupported Bybit timeframe: {timeframe}")
    if not 1 <= int(limit) <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    interval, seconds = TIMEFRAMES[tf]
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    current = current.astimezone(timezone.utc)
    cache_key = (tf, int(limit))
    now_mono = monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(cache_key)
        if cached and now_mono - cached[0] <= _CACHE_TTL_SECONDS:
            result = dict(cached[1])
            result["cache"] = {
                "status": "hit",
                "age_seconds": round(now_mono - cached[0], 3),
            }
            return result

    try:
        response = session.get(
            f"{BASE_URL}/v5/market/kline",
            params={
                "category": CATEGORY,
                "symbol": SYMBOL,
                "interval": interval,
                "limit": int(limit),
            },
            timeout=(3, 8),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise BybitMarketDataError(f"bybit_transport:{type(exc).__name__}") from exc
    except ValueError as exc:
        raise BybitMarketDataError("bybit_invalid_json") from exc

    if not isinstance(payload, dict) or payload.get("retCode") != 0:
        message = payload.get("retMsg", "unknown_error") if isinstance(payload, dict) else "invalid_payload"
        raise BybitMarketDataError(f"bybit_rejected_request:{str(message)[:120]}")
    rows = (payload.get("result") or {}).get("list")
    if not isinstance(rows, list):
        raise BybitMarketDataError("bybit_missing_kline_list")

    candles = []
    for row in rows:
        if not isinstance(row, (list, tuple)) or len(row) < 7:
            continue
        try:
            start_ms = int(row[0])
            start = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
            end = start + timedelta(seconds=seconds)
            values = [float(row[i]) for i in range(1, 5)]
            volume = float(row[5])
            turnover = float(row[6])
        except (TypeError, ValueError, OverflowError, OSError):
            continue
        open_price, high, low, close = values
        if (
            start > current
            or min(values) <= 0
            or high < max(open_price, close, low)
            or low > min(open_price, close, high)
            or volume < 0
            or turnover < 0
        ):
            continue
        candles.append({
            "time": start.isoformat(),
            "start_ms": start_ms,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "turnover": turnover,
            "is_forming": end > current,
            "is_complete": end <= current,
            "close_time_utc": end.isoformat(),
            "volume_semantics": "Bybit linear perpetual contract base-asset volume; not OTC spot FX volume",
        })
    # Normalize duplicate bucket rows before exposing them to the chart.
    by_start: dict[int, dict[str, Any]] = {}
    for candle in candles:
        by_start[int(candle["start_ms"])] = candle
    candles = [by_start[key] for key in sorted(by_start)]
    if not candles:
        raise BybitMarketDataError("bybit_returned_no_valid_candles")

    forming = [item for item in candles if item["is_forming"]]
    completed = [item for item in candles if item["is_complete"]]
    latest = candles[-1]
    source_server_time_ms = payload.get("time")
    try:
        source_server_time_ms = int(source_server_time_ms) if source_server_time_ms is not None else None
    except (TypeError, ValueError, OverflowError):
        source_server_time_ms = None
    retrieved_at = datetime.now(timezone.utc)
    source_response_age_seconds = (
        max(0.0, (retrieved_at.timestamp() * 1000.0 - source_server_time_ms) / 1000.0)
        if source_server_time_ms is not None else None
    )
    result = {
        "status": "available",
        "symbol": "EUR/USD",
        "provider": "Bybit",
        "provider_family": "bybit_linear",
        "provider_instrument": SYMBOL,
        "instrument_type": "USDT-settled FX perpetual derivative",
        "underlying": "EUR/USD",
        "timeframe": tf,
        "candles": candles,
        "candle_count": len(completed),
        "completed_candle_count": len(completed),
        "returned_candle_count": len(candles),
        "latest_candle": latest,
        "forming_candle": forming[-1] if forming else None,
        "latest_candle_is_forming": bool(latest["is_forming"]),
        "retrieved_at_utc": retrieved_at.isoformat(),
        "source_server_time_ms": source_server_time_ms,
        "source_response_age_seconds": source_response_age_seconds,
        "latest_candle_age_seconds": max(0.0, (retrieved_at.timestamp() - latest["start_ms"] / 1000.0)),
        "last_completed_candle_time": completed[-1]["close_time_utc"] if completed else None,
        "source_semantics": {
            "price": "Bybit linear EURUSDUSDT last traded contract price",
            "not_spot": True,
            "not_executable_broker_quote": True,
            "volume": "Derivative contract base-asset volume; do not compare directly with OTC FX volume",
            "funding_and_basis": "Contract funding and basis may cause divergence from OTC spot EUR/USD",
            "candle_completion": "REST current candle is identified by timeframe boundary; websocket confirm flag is not available on this REST response",
        },
        "cache": {"status": "miss", "age_seconds": 0.0},
    }
    with _CACHE_LOCK:
        _CACHE[cache_key] = (monotonic(), result)
        if len(_CACHE) > 8:
            oldest = min(_CACHE, key=lambda key: _CACHE[key][0])
            _CACHE.pop(oldest, None)
    return result