"""Alpha Vantage EUR/USD daily reference candles.

FX_DAILY is a daily cross-check only. Alpha Vantage's FX_INTRADAY function is
premium, so this adapter never pretends to be a free M15/H1 source.

The adapter includes a process-wide single-flight request, a conservative
local daily request budget below the provider's published free allowance, and
a long cache because daily reference data does not need intraday polling.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from threading import Event, Lock
from time import monotonic, perf_counter
from typing import Any

import pandas as pd
import requests

_URL = "https://www.alphavantage.co/query"
_CACHE_TTL_SECONDS = 6 * 60 * 60
_MAX_DAILY_REQUESTS = 20  # leave headroom below the public 25/day limit
_REQUEST_WAIT_SECONDS = 15.0
_RATE_LIMIT_COOLDOWN_SECONDS = 6 * 60 * 60

_CACHE: tuple[float, pd.DataFrame] | None = None
_CACHE_LOCK = Lock()
_INFLIGHT: Event | None = None
_REQUEST_DATE = datetime.now(timezone.utc).date()
_DAILY_REQUEST_COUNT = 0
_COOLDOWN_UNTIL = 0.0
_COOLDOWN_REASON: str | None = None


class AlphaVantageError(RuntimeError):
    """Alpha Vantage request failed or returned a non-candle response."""


def is_configured() -> bool:
    return bool(os.getenv("ALPHA_VANTAGE_API_KEY", "").strip())


def usage_status() -> dict[str, Any]:
    """Return safe usage/caching diagnostics; never expose the API key."""
    global _REQUEST_DATE, _DAILY_REQUEST_COUNT
    now = monotonic()
    today = datetime.now(timezone.utc).date()
    with _CACHE_LOCK:
        if today != _REQUEST_DATE:
            _REQUEST_DATE = today
            _DAILY_REQUEST_COUNT = 0
        cache_age = (
            max(0.0, now - _CACHE[0]) if _CACHE is not None else None
        )
        remaining_cooldown = max(0.0, _COOLDOWN_UNTIL - now)
        return {
            "configured": is_configured(),
            "provider_timeframe": "D1",
            "daily_requests_today": _DAILY_REQUEST_COUNT,
            "local_daily_request_budget": _MAX_DAILY_REQUESTS,
            "provider_published_free_daily_limit": 25,
            "cache_age_seconds": round(cache_age, 2) if cache_age is not None else None,
            "cache_ttl_seconds": _CACHE_TTL_SECONDS,
            "cooldown_remaining_seconds": round(remaining_cooldown, 2),
            "cooldown_reason": _COOLDOWN_REASON if remaining_cooldown > 0 else None,
            "singleflight_in_progress": _INFLIGHT is not None,
            "secret_exposed": False,
        }


def _copy_cache(*, status: str, age: float) -> pd.DataFrame:
    assert _CACHE is not None
    frame = _CACHE[1].copy(deep=True)
    frame.attrs = dict(_CACHE[1].attrs)
    frame.attrs["cache_status"] = status
    frame.attrs["cache_age_seconds"] = round(max(0.0, age), 2)
    frame.attrs["api_daily_requests_used"] = _DAILY_REQUEST_COUNT
    frame.attrs["api_daily_request_budget"] = _MAX_DAILY_REQUESTS
    return frame


def fetch_daily_candles(*, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch up to 100 daily EUR/USD OHLC bars using FX_DAILY.

    Concurrent callers share one outbound request. The local 20-request/day
    budget prevents routine retries or UI refreshes exhausting the free quota.
    """
    global _CACHE, _INFLIGHT, _REQUEST_DATE, _DAILY_REQUEST_COUNT
    global _COOLDOWN_UNTIL, _COOLDOWN_REASON

    key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
    if not key:
        raise AlphaVantageError("ALPHA_VANTAGE_API_KEY is not configured")

    leader = False
    waiter: Event | None = None
    today = datetime.now(timezone.utc).date()
    with _CACHE_LOCK:
        if today != _REQUEST_DATE:
            _REQUEST_DATE = today
            _DAILY_REQUEST_COUNT = 0
        now_mono = monotonic()
        cache_age = now_mono - _CACHE[0] if _CACHE else None
        if (
            not force_refresh
            and _CACHE is not None
            and cache_age is not None
            and cache_age < _CACHE_TTL_SECONDS
        ):
            return _copy_cache(status="hit", age=cache_age)
        if now_mono < _COOLDOWN_UNTIL:
            remaining = int(_COOLDOWN_UNTIL - now_mono)
            raise AlphaVantageError(
                f"Alpha Vantage cooldown active ({remaining}s): {_COOLDOWN_REASON or 'provider_limit'}"
            )
        if _INFLIGHT is None:
            if _DAILY_REQUEST_COUNT >= _MAX_DAILY_REQUESTS:
                raise AlphaVantageError(
                    "Alpha Vantage local daily request budget reached; cached reference only"
                )
            _DAILY_REQUEST_COUNT += 1
            _INFLIGHT = Event()
            leader = True
        else:
            waiter = _INFLIGHT

    if not leader:
        assert waiter is not None
        if not waiter.wait(timeout=_REQUEST_WAIT_SECONDS):
            raise AlphaVantageError("Alpha Vantage single-flight wait timed out")
        with _CACHE_LOCK:
            if _CACHE is not None:
                return _copy_cache(
                    status="coalesced",
                    age=monotonic() - _CACHE[0],
                )
            raise AlphaVantageError("Concurrent Alpha Vantage request failed; no cached data")

    request_started_at = datetime.now(timezone.utc)
    request_started = perf_counter()
    try:
        try:
            response = requests.get(
                _URL,
                params={
                    "function": "FX_DAILY",
                    "from_symbol": "EUR",
                    "to_symbol": "USD",
                    "outputsize": "compact",
                    "apikey": key,
                },
                timeout=(4.0, 10.0),
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise AlphaVantageError(
                f"Alpha Vantage FX_DAILY request failed: {type(exc).__name__}"
            ) from exc

        if not isinstance(payload, dict):
            raise AlphaVantageError("Alpha Vantage response was not a JSON object")

        for error_key in ("Error Message", "Note", "Information"):
            if error_key in payload:
                detail = " ".join(str(payload[error_key]).split())[:180]
                if error_key in {"Note", "Information"}:
                    with _CACHE_LOCK:
                        _COOLDOWN_UNTIL = max(
                            _COOLDOWN_UNTIL,
                            monotonic() + _RATE_LIMIT_COOLDOWN_SECONDS,
                        )
                        _COOLDOWN_REASON = "provider_usage_limit_or_throttle"
                raise AlphaVantageError(f"Alpha Vantage response: {detail}")

        metadata = payload.get("Meta Data")
        if isinstance(metadata, dict):
            from_symbol = str(
                metadata.get("2. From Symbol") or metadata.get("1. From Symbol") or "EUR"
            ).upper()
            to_symbol = str(
                metadata.get("3. To Symbol") or metadata.get("2. To Symbol") or "USD"
            ).upper()
            if from_symbol != "EUR" or to_symbol != "USD":
                raise AlphaVantageError("Alpha Vantage returned a currency-pair mismatch")

        series_key = next(
            (name for name in payload if name.startswith("Time Series FX (Daily)")),
            None,
        )
        series = payload.get(series_key) if series_key else None
        if not isinstance(series, dict) or not series:
            raise AlphaVantageError("Alpha Vantage returned no FX daily time series")

        rows = []
        for date_text, values in series.items():
            try:
                timestamp = pd.to_datetime(date_text, format="%Y-%m-%d", utc=True)
                row = {
                    "Open": float(values["1. open"]),
                    "High": float(values["2. high"]),
                    "Low": float(values["3. low"]),
                    "Close": float(values["4. close"]),
                }
                if not all(pd.notna(value) and value > 0 for value in row.values()):
                    continue
                if row["High"] < max(row["Open"], row["Close"], row["Low"]):
                    continue
                if row["Low"] > min(row["Open"], row["Close"], row["High"]):
                    continue
                rows.append((timestamp, row))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue

        if not rows:
            raise AlphaVantageError("Alpha Vantage FX_DAILY contained no valid OHLC rows")

        frame = pd.DataFrame(
            [row for _, row in rows],
            index=pd.DatetimeIndex([stamp for stamp, _ in rows], name="Datetime"),
        ).sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        fetched_at = datetime.now(timezone.utc).isoformat()
        duration_ms = round((perf_counter() - request_started) * 1000.0, 2)
        frame.attrs.update({
            "source": "Alpha Vantage FX_DAILY",
            "provider_family": "alpha_vantage",
            "symbol": "EUR/USD",
            "provider_timeframe": "D1",
            "price_component": "provider_daily_ohlc",
            "timestamp_convention": "provider_calendar_date_label_utc_midnight_not_verified_session_open",
            "daily_session_alignment": "not_verified_against_Twelve_Data_or_MT5_D1_boundary",
            "source_fetched_at_utc": fetched_at,
            "retrieved_at_utc": fetched_at,
            "request_started_at_utc": request_started_at.isoformat(),
            "request_completed_at_utc": fetched_at,
            "request_duration_ms": duration_ms,
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
            "historical_only": True,
            "realtime_stream": False,
            "traded_volume_available": False,
            "centralized_traded_volume_available": False,
            "observations_returned": int(len(frame)),
            "lookback_limit": "latest 100 daily observations (compact)",
            "api_daily_requests_used": _DAILY_REQUEST_COUNT,
            "api_daily_request_budget": _MAX_DAILY_REQUESTS,
        })
        with _CACHE_LOCK:
            _CACHE = (monotonic(), frame.copy(deep=True))
        return frame
    finally:
        with _CACHE_LOCK:
            if _INFLIGHT is not None:
                pending = _INFLIGHT
                _INFLIGHT = None
                pending.set()


def reset_cache_for_tests() -> None:
    global _CACHE, _INFLIGHT, _REQUEST_DATE, _DAILY_REQUEST_COUNT
    global _COOLDOWN_UNTIL, _COOLDOWN_REASON
    with _CACHE_LOCK:
        _CACHE = None
        _REQUEST_DATE = datetime.now(timezone.utc).date()
        _DAILY_REQUEST_COUNT = 0
        _COOLDOWN_UNTIL = 0.0
        _COOLDOWN_REASON = None
        if _INFLIGHT is not None:
            _INFLIGHT.set()
        _INFLIGHT = None
