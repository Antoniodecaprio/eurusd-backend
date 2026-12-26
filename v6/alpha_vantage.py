"""Alpha Vantage EUR/USD daily reference candles.

FX_DAILY is used only as a daily reference/fallback. Alpha Vantage documents
FX_INTRADAY as premium, so this adapter deliberately does not pretend to
provide free M15/H1 candles.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from threading import Lock
from time import monotonic
from typing import Any

import pandas as pd
import requests

_URL = "https://www.alphavantage.co/query"
_CACHE_TTL_SECONDS = 3600.0
_CACHE: tuple[float, pd.DataFrame] | None = None
_CACHE_LOCK = Lock()


class AlphaVantageError(RuntimeError):
    """Alpha Vantage request failed or returned a non-candle response."""


def is_configured() -> bool:
    return bool(os.getenv("ALPHA_VANTAGE_API_KEY", "").strip())


def fetch_daily_candles(*, force_refresh: bool = False) -> pd.DataFrame:
    """Fetch up to 100 daily EUR/USD OHLC bars using the free FX_DAILY function."""
    global _CACHE
    key = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
    if not key:
        raise AlphaVantageError("ALPHA_VANTAGE_API_KEY is not configured")

    now_mono = monotonic()
    with _CACHE_LOCK:
        if not force_refresh and _CACHE and now_mono - _CACHE[0] < _CACHE_TTL_SECONDS:
            frame = _CACHE[1].copy(deep=True)
            frame.attrs = dict(_CACHE[1].attrs)
            frame.attrs["cache_status"] = "hit"
            frame.attrs["cache_age_seconds"] = round(now_mono - _CACHE[0], 2)
            return frame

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

    for error_key in ("Error Message", "Note", "Information"):
        if error_key in payload:
            detail = " ".join(str(payload[error_key]).split())[:180]
            raise AlphaVantageError(f"Alpha Vantage response: {detail}")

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
        "cache_status": "miss",
        "cache_age_seconds": 0.0,
        "historical_only": False,
        "realtime_stream": False,
        "traded_volume_available": False,
        "centralized_traded_volume_available": False,
        "observations_returned": int(len(frame)),
        "lookback_limit": "latest 100 daily observations (compact)",
    })
    with _CACHE_LOCK:
        _CACHE = (monotonic(), frame.copy(deep=True))
    return frame


def reset_cache_for_tests() -> None:
    global _CACHE
    with _CACHE_LOCK:
        _CACHE = None
