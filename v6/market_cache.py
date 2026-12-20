"""Coalescing cache facade over the established V6 market-data adapters.

The underlying Twelve Data/Yahoo selection and validation remain in market_data.py.
This layer prevents a page-load burst from launching duplicate provider work.
"""
from __future__ import annotations

from copy import deepcopy
from threading import Event, RLock
from time import monotonic
from typing import Any
import logging

import pandas as pd

from . import market_data

logger = logging.getLogger("eurusd_v6.market_cache")
_LOCK = RLock()
_CACHE: dict[tuple, tuple[float, Any]] = {}
_INFLIGHT: dict[tuple, Event] = {}
_TTL = {"M15": 15.0, "H1": 30.0, "H4": 45.0, "D1": 180.0}


def _copy(value):
    if isinstance(value, pd.DataFrame):
        return value.copy(deep=True)
    return deepcopy(value)


def _invalidate_underlying(timeframes) -> None:
    mapping = {
        "M15": ("15m", "60d"),
        "H1": ("60m", "730d"),
        "D1": ("1d", "max"),
    }
    keys = set()
    for timeframe in timeframes:
        if timeframe == "H4":
            keys.add(mapping["H1"])
        elif timeframe in mapping:
            keys.add(mapping[timeframe])
    lock = getattr(market_data, "_cache_lock", None)
    cache = getattr(market_data, "_cache", None)
    if lock is not None and isinstance(cache, dict):
        with lock:
            for key in keys:
                cache.pop(key, None)


def _coalesced(key: tuple, ttl: float, producer, *, fresh: bool = False):
    if fresh:
        with _LOCK:
            _CACHE.pop(key, None)
    while True:
        with _LOCK:
            cached = _CACHE.get(key)
            now = monotonic()
            if not fresh and cached and now - cached[0] <= ttl:
                age = max(0.0, now - cached[0])
                return _copy(cached[1]), {
                    "status": "hit", "age_seconds": round(age, 2), "ttl_seconds": ttl,
                    "scope": "process_request_coalescing_cache",
                    "age_semantics": "time since this process cached the response; not source candle age",
                }
            event = _INFLIGHT.get(key)
            if event is None:
                event = Event()
                _INFLIGHT[key] = event
                owner = True
            else:
                owner = False
        if owner:
            try:
                value = producer()
                with _LOCK:
                    _CACHE[key] = (monotonic(), _copy(value))
                return _copy(value), {
                    "status": "miss", "age_seconds": 0.0, "ttl_seconds": ttl,
                    "scope": "process_request_coalescing_cache",
                    "age_semantics": "time since this process cached the response; not source candle age",
                }
            finally:
                with _LOCK:
                    _INFLIGHT.pop(key, None)
                    event.set()
        # Join an identical in-flight request rather than calling the upstream provider.
        if not event.wait(timeout=90.0):
            raise TimeoutError("coalesced_market_request_wait_timeout")
        fresh = False


def fetch_timeframe(
    timeframe: str,
    *,
    now: pd.Timestamp | None = None,
    minimum_candles: int = 100,
    base_h1: tuple[pd.DataFrame, Any] | None = None,
    fresh: bool = False,
):
    tf = timeframe.strip().upper()
    key = ("timeframe", tf, int(minimum_candles), str(now) if now is not None else None)
    if fresh:
        _invalidate_underlying((tf,))
    result, cache = _coalesced(
        key, _TTL.get(tf, 30.0),
        lambda: market_data.fetch_timeframe(
            tf, now=now, minimum_candles=minimum_candles, base_h1=base_h1,
        ),
        fresh=fresh,
    )
    candles, metadata = result
    metadata = dict(metadata)
    metadata["cache"] = cache
    return candles, metadata


def fetch_market_snapshot(
    timeframes=("M15", "H1", "H4", "D1"),
    *,
    minimum_candles: int = 100,
    include_candles: bool = True,
    fresh: bool = False,
):
    requested = tuple(dict.fromkeys(str(tf).strip().upper() for tf in timeframes))
    if fresh:
        _invalidate_underlying(requested)
    key = ("snapshot", requested, int(minimum_candles), bool(include_candles))
    ttl = 12.0 if include_candles else 20.0
    result, cache = _coalesced(
        key, ttl,
        lambda: market_data.fetch_market_snapshot(
            requested, minimum_candles=minimum_candles, include_candles=include_candles,
        ),
        fresh=fresh,
    )
    result["cache"] = cache
    return result
