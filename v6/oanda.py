"""OANDA v20 EUR/USD candle adapter.

Uses the authenticated broker candle endpoint. Practice is the default host;
live access must be explicitly selected. Requires OANDA_API_TOKEN and
OANDA_ACCOUNT_ID. Only completed midpoint candles are returned so they can be
compared with independent research-provider midpoint candles.
"""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import os
from threading import Event, RLock
from time import monotonic
from typing import Any

import pandas as pd
import requests


INTERVALS = {"M15": "M15", "H1": "H1", "D1": "D"}
_HOSTS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}
_CACHE_TTL = {"M15": 60.0, "H1": 180.0, "D1": 900.0}
_CACHE: dict[tuple[str, int, str], tuple[float, pd.DataFrame]] = {}
_INFLIGHT: dict[tuple[str, int, str], Event] = {}
_LOCK = RLock()
_COOLDOWN_UNTIL: dict[str, float] = {}
_COOLDOWN_REASON: dict[str, str] = {}
_TRANSIENT_COOLDOWN_SECONDS = 30.0
_AUTH_COOLDOWN_SECONDS = 300.0


class OandaError(RuntimeError):
    """OANDA candle retrieval failed or is not configured."""


class OandaRateLimitError(OandaError):
    """OANDA returned HTTP 429; retry only after its specified cooldown."""


class OandaTransientError(OandaError):
    """OANDA transport or server failure is temporarily cooling down."""


class OandaConfigurationError(OandaError):
    """OANDA rejected credentials or account access; recheck configuration."""


class OandaCooldownError(OandaError):
    """OANDA is in a cooldown; repeated requests are intentionally suppressed."""


def is_configured() -> bool:
    return bool(
        os.getenv("OANDA_API_TOKEN", "").strip()
        and os.getenv("OANDA_ACCOUNT_ID", "").strip()
    )


def _environment() -> str:
    value = os.getenv("OANDA_API_ENV", "practice").strip().lower()
    if value not in _HOSTS:
        raise OandaError("OANDA_API_ENV must be 'practice' or 'live'")
    return value


def _retry_after(response: Any) -> float:
    raw = (getattr(response, "headers", None) or {}).get("Retry-After")
    if not raw:
        return 60.0
    try:
        return max(0.0, min(float(raw), 30.0 * 24.0 * 3600.0))
    except (TypeError, ValueError):
        try:
            stamp = parsedate_to_datetime(raw)
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=timezone.utc)
            return max(0.0, min(
                (stamp - datetime.now(timezone.utc)).total_seconds(),
                30.0 * 24.0 * 3600.0,
            ))
        except (TypeError, ValueError, OverflowError):
            return 60.0


def _fetch_uncached(timeframe: str, count: int, environment: str) -> pd.DataFrame:
    token = os.getenv("OANDA_API_TOKEN", "").strip()
    account = os.getenv("OANDA_ACCOUNT_ID", "").strip()
    if not token or not account:
        raise OandaError("OANDA_API_TOKEN and OANDA_ACCOUNT_ID are required")
    granularity = INTERVALS.get(timeframe)
    if granularity is None:
        raise ValueError(f"OANDA does not directly provide {timeframe}")
    if count < 1 or count > 5000:
        raise ValueError("OANDA candle count must be between 1 and 5000")

    host = _HOSTS[environment]
    url = (
        f"{host}/v3/accounts/{account}/instruments/EUR_USD/candles"
    )
    try:
        response = requests.get(
            url,
            params={"granularity": granularity, "count": count, "price": "M"},
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            },
            timeout=(4, 12),
        )
    except requests.Timeout as exc:
        raise OandaTransientError("OANDA candle request timed out") from exc
    except requests.RequestException as exc:
        raise OandaTransientError(f"OANDA transport error: {type(exc).__name__}") from exc

    if response.status_code == 429:
        retry = _retry_after(response)
        with _LOCK:
            _COOLDOWN_UNTIL[environment] = max(
                _COOLDOWN_UNTIL.get(environment, 0.0),
                monotonic() + retry,
            )
            _COOLDOWN_REASON[environment] = "rate_limit"
        raise OandaRateLimitError(
            f"OANDA HTTP 429; retry after {int(retry)}s"
        )
    if response.status_code in (401, 403):
        with _LOCK:
            _COOLDOWN_UNTIL[environment] = max(
                _COOLDOWN_UNTIL.get(environment, 0.0),
                monotonic() + _AUTH_COOLDOWN_SECONDS,
            )
            _COOLDOWN_REASON[environment] = "configuration"
        raise OandaConfigurationError(
            f"OANDA authentication or account access rejected (HTTP {response.status_code})"
        )
    if response.status_code >= 500:
        raise OandaTransientError(f"OANDA upstream server error (HTTP {response.status_code})")
    if response.status_code >= 400:
        raise OandaError(f"OANDA request rejected (HTTP {response.status_code})")

    try:
        payload = response.json()
    except ValueError as exc:
        raise OandaTransientError("OANDA returned invalid JSON") from exc

    raw_candles = payload.get("candles")
    if not isinstance(raw_candles, list) or not raw_candles:
        raise OandaTransientError("OANDA returned no candle observations")

    rows = []
    for candle in raw_candles:
        # OANDA's 'complete' flag is authoritative; never use a forming bar.
        if candle.get("complete") is not True:
            continue
        mid = candle.get("mid") or {}
        # OANDA calls this field "volume", but defines it as the number of
        # prices created during the candle. It is an activity count, not
        # traded quantity. Preserve it under an unambiguous name only.
        raw_price_count = candle.get("volume")
        try:
            numeric_price_count = float(raw_price_count)
            price_count = (
                int(numeric_price_count)
                if math.isfinite(numeric_price_count)
                and numeric_price_count >= 0
                and numeric_price_count.is_integer()
                else None
            )
        except (TypeError, ValueError, OverflowError):
            price_count = None
        try:
            rows.append({
                "time": pd.to_datetime(candle["time"], utc=True, errors="raise"),
                "Open": float(mid["o"]),
                "High": float(mid["h"]),
                "Low": float(mid["l"]),
                "Close": float(mid["c"]),
                "PriceCount": price_count,
            })
        except (KeyError, TypeError, ValueError):
            continue

    if not rows:
        raise OandaTransientError("OANDA returned no completed midpoint candles")

    frame = pd.DataFrame(rows).set_index("time").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    fetched_at = datetime.now(timezone.utc).isoformat()
    frame.attrs.update({
        "source": f"OANDA v20 ({environment})",
        "symbol": "EUR_USD",
        "source_fetched_at_utc": fetched_at,
        "retrieved_at_utc": fetched_at,
        "cache_status": "miss",
        "cache_age_seconds": 0.0,
        "stale_cache_fallback": False,
        "price_component": "mid",
        "environment": environment,
        "activity_measure_column": "PriceCount",
        "activity_measure_semantics": "price_count",
        "activity_measure_definition": "number of prices created during the candle",
        "volume_semantics": "not_traded_volume",
        "traded_volume_available": False,
        "centralized_traded_volume_available": False,
    })
    with _LOCK:
        _COOLDOWN_UNTIL.pop(environment, None)
        _COOLDOWN_REASON.pop(environment, None)
    return frame


def fetch_candles(
    timeframe: str,
    *,
    count: int = 5000,
    allow_stale: bool = True,
) -> pd.DataFrame:
    """Fetch completed OANDA midpoint candles with bounded cache and single-flight."""
    tf = timeframe.upper()
    if tf not in INTERVALS:
        raise ValueError(f"OANDA does not directly provide {tf}")
    if not is_configured():
        raise OandaError("OANDA provider not configured")
    environment = _environment()
    key = (tf, int(count), environment)

    while True:
        with _LOCK:
            now = monotonic()
            cached = _CACHE.get(key)
            age = now - cached[0] if cached else None
            ttl = _CACHE_TTL[tf]
            if cached and age is not None and age <= ttl:
                frame = cached[1].copy(deep=True)
                frame.attrs = dict(cached[1].attrs)
                frame.attrs["cache_status"] = "hit"
                frame.attrs["cache_age_seconds"] = round(age, 2)
                return frame

            cooldown = _COOLDOWN_UNTIL.get(environment, 0.0)
            if now < cooldown:
                reason = _COOLDOWN_REASON.get(environment, "transient_failure")
                message = f"OANDA cooldown active ({int(cooldown - now)}s remaining)"
                if cached and allow_stale:
                    frame = cached[1].copy(deep=True)
                    frame.attrs = dict(cached[1].attrs)
                    frame.attrs["cache_status"] = "stale_if_error"
                    frame.attrs["cache_age_seconds"] = round(age or 0.0, 2)
                    frame.attrs["stale_cache_fallback"] = True
                    frame.attrs["last_fetch_error"] = message
                    return frame
                if reason == "rate_limit":
                    raise OandaRateLimitError(message)
                if reason == "configuration":
                    raise OandaConfigurationError(message)
                raise OandaCooldownError(message)

            event = _INFLIGHT.get(key)
            if event is None:
                event = Event()
                _INFLIGHT[key] = event
                owner = True
            else:
                owner = False

        if owner:
            try:
                frame = _fetch_uncached(tf, int(count), environment)
                with _LOCK:
                    _CACHE[key] = (monotonic(), frame.copy(deep=True))
                return frame
            except (OandaRateLimitError, OandaTransientError, OandaConfigurationError) as exc:
                reason = (
                    "rate_limit" if isinstance(exc, OandaRateLimitError)
                    else "configuration" if isinstance(exc, OandaConfigurationError)
                    else "transient_failure"
                )
                duration = (
                    _AUTH_COOLDOWN_SECONDS if reason == "configuration"
                    else _TRANSIENT_COOLDOWN_SECONDS if reason == "transient_failure"
                    else None
                )
                with _LOCK:
                    if duration is not None:
                        _COOLDOWN_UNTIL[environment] = max(
                            _COOLDOWN_UNTIL.get(environment, 0.0),
                            monotonic() + duration,
                        )
                    _COOLDOWN_REASON[environment] = reason
                    cached = _CACHE.get(key)
                    age = monotonic() - cached[0] if cached else 0.0
                if allow_stale and cached:
                    frame = cached[1].copy(deep=True)
                    frame.attrs = dict(cached[1].attrs)
                    frame.attrs["cache_status"] = "stale_if_error"
                    frame.attrs["cache_age_seconds"] = round(age, 2)
                    frame.attrs["stale_cache_fallback"] = True
                    frame.attrs["last_fetch_error"] = str(exc)[:180]
                    return frame
                raise
            finally:
                with _LOCK:
                    _INFLIGHT.pop(key, None)
                    event.set()

        if not event.wait(timeout=20.0):
            raise OandaError("timed out waiting for shared OANDA candle request")


def reset_cache_for_tests() -> None:
    with _LOCK:
        _CACHE.clear()
        _INFLIGHT.clear()
        _COOLDOWN_UNTIL.clear()
        _COOLDOWN_REASON.clear()
