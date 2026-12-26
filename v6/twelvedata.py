"""Twelve Data EUR/USD candle adapter with shared caching and quota protection.

All V6 paths use this adapter so page-load bursts and provider comparison do
not issue independent requests for the same timeframe. Source timestamps are
retained separately from cache timestamps; cached candles are never relabelled
as newly fetched data.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
import os
import re
from threading import Condition, Event
from time import monotonic
from typing import Any

import pandas as pd
import requests


BASE_URL = "https://api.twelvedata.com/time_series"
SYMBOL = "EUR/USD"
INTERVALS = {"M15": "15min", "H1": "1h", "D1": "1day"}
_CACHE_TTL_SECONDS = {"M15": 180.0, "H1": 360.0, "D1": 3600.0}
_COOLDOWN_BASE_SECONDS = 60
_COOLDOWN_MAX_SECONDS = 900
_TRANSIENT_COOLDOWN_SECONDS = 20


class TwelveDataError(RuntimeError):
    """Twelve Data is not configured or did not return usable candles."""


class TwelveDataRateLimitError(TwelveDataError):
    """The account or local request budget is temporarily rate-limited."""


class TwelveDataConfigurationError(TwelveDataError):
    """The provider rejected credentials or plan permissions; suppress retries."""


class TwelveDataTransportError(TwelveDataError):
    """A retryable transport or upstream server failure."""


class TwelveDataCooldownError(TwelveDataError):
    """A transient upstream failure is in cooldown; do not issue another request."""


_CACHE: dict[tuple[str, int], tuple[float, pd.DataFrame]] = {}
_INFLIGHT: dict[tuple[str, int], Event] = {}
_CONDITION = Condition()
_COOLDOWN_UNTIL = 0.0
_COOLDOWN_REASON: str | None = None
_COOLDOWN_DETAIL: str | None = None
_429_STREAK = 0
_REQUEST_TIMES: deque[float] = deque()
_DAILY_REQUEST_DATE = datetime.now(timezone.utc).date()
_DAILY_REQUEST_COUNT = 0


def _limit_from_env(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, str(default)).strip()))
    except (TypeError, ValueError):
        return default


def _retry_after_seconds(response: Any) -> float | None:
    headers = getattr(response, "headers", None) or {}
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        return max(0.0, min(float(raw), 30.0 * 24.0 * 3600.0))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(raw)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
            return max(0.0, min(seconds, 30.0 * 24.0 * 3600.0))
        except (TypeError, ValueError, OverflowError):
            return None


def _start_cooldown(
    seconds: float | None = None,
    *,
    reason: str = "rate_limit",
    detail: str | None = None,
) -> float:
    global _COOLDOWN_UNTIL, _COOLDOWN_REASON, _COOLDOWN_DETAIL, _429_STREAK
    with _CONDITION:
        if reason == "rate_limit":
            _429_STREAK += 1
            backoff = min(
                _COOLDOWN_BASE_SECONDS * (2 ** min(_429_STREAK - 1, 4)),
                _COOLDOWN_MAX_SECONDS,
            )
        else:
            backoff = _TRANSIENT_COOLDOWN_SECONDS
        # A provider-supplied Retry-After takes precedence over local backoff.
        duration = max(0.0, seconds) if seconds is not None else backoff
        _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, monotonic() + duration)
        _COOLDOWN_REASON = reason
        if detail:
            _COOLDOWN_DETAIL = " ".join(detail.split())[:220]
        return duration


def _reserve_request_slot() -> None:
    """Enforce the documented Basic-plan budget locally before sending HTTP."""
    global _DAILY_REQUEST_DATE, _DAILY_REQUEST_COUNT, _COOLDOWN_UNTIL, _COOLDOWN_REASON, _COOLDOWN_DETAIL
    now_mono = monotonic()
    today = datetime.now(timezone.utc).date()
    with _CONDITION:
        if today != _DAILY_REQUEST_DATE:
            _DAILY_REQUEST_DATE = today
            _DAILY_REQUEST_COUNT = 0
        while _REQUEST_TIMES and now_mono - _REQUEST_TIMES[0] >= 60.0:
            _REQUEST_TIMES.popleft()

        per_minute = _limit_from_env("TWELVE_DATA_REQUESTS_PER_MINUTE", 8)
        daily_limit = _limit_from_env("TWELVE_DATA_DAILY_LIMIT", 800)
        if per_minute and len(_REQUEST_TIMES) >= per_minute:
            retry = max(1, int(60.0 - (now_mono - _REQUEST_TIMES[0])))
            duration = _start_cooldown(
                retry, reason="local_budget",
                detail="local Twelve Data per-minute request budget reached",
            )
            raise TwelveDataRateLimitError(
                f"local Twelve Data minute budget reached; retry in {int(duration)}s"
            )
        if daily_limit and _DAILY_REQUEST_COUNT >= daily_limit:
            next_day = datetime.combine(today + timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)
            duration = max(1.0, (next_day - datetime.now(timezone.utc)).total_seconds())
            with _CONDITION:
                _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, monotonic() + duration)
                _COOLDOWN_REASON = "local_daily_limit"
                _COOLDOWN_DETAIL = "local Twelve Data Basic daily request budget reached"
            raise TwelveDataRateLimitError("local Twelve Data daily Basic-plan budget reached")
        _REQUEST_TIMES.append(now_mono)
        _DAILY_REQUEST_COUNT += 1


def _response_message(response: Any) -> str:
    """Extract a bounded provider explanation without leaking request credentials."""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            message = str(payload.get("message") or payload.get("detail") or "")
        else:
            message = ""
    except (ValueError, TypeError):
        message = ""
    if not message:
        message = str(getattr(response, "text", "") or "")
    message = " ".join(message.split())[:220]
    message = re.sub(r"(?i)(apikey|api_key|token)=([^& ]+)", r"\1=[redacted]", message)
    return message


def _credit_header(response: Any, name: str) -> int | None:
    value = (getattr(response, "headers", None) or {}).get(name)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _fetch_uncached(timeframe: str, outputsize: int) -> pd.DataFrame:
    global _COOLDOWN_UNTIL, _COOLDOWN_REASON, _COOLDOWN_DETAIL, _429_STREAK
    api_key = os.getenv("TWELVE_DATA_KEY", "").strip()
    if not api_key:
        raise TwelveDataError("TWELVE_DATA_KEY is not configured")

    interval = INTERVALS.get(timeframe)
    if interval is None:
        raise ValueError(f"Twelve Data does not directly provide {timeframe}")
    if outputsize < 1 or outputsize > 5000:
        raise ValueError("outputsize must be between 1 and 5000")

    _reserve_request_slot()
    try:
        response = requests.get(
            BASE_URL,
            params={
                "symbol": SYMBOL,
                "interval": interval,
                "outputsize": outputsize,
                "timezone": "UTC",
                "format": "JSON",
                "apikey": api_key,
            },
            timeout=(4, 12),
        )
    except requests.Timeout as exc:
        raise TwelveDataTransportError("Twelve Data request timed out") from exc
    except requests.RequestException as exc:
        raise TwelveDataTransportError(
            f"Twelve Data transport error: {type(exc).__name__}"
        ) from exc

    if response.status_code == 429:
        retry_after = _retry_after_seconds(response)
        detail = _response_message(response)
        used = _credit_header(response, "api-credits-used")
        left = _credit_header(response, "api-credits-left")
        usage = (
            f"; api_credits_used={used}; api_credits_left={left}"
            if used is not None or left is not None else ""
        )
        cooldown = _start_cooldown(
            retry_after, reason="rate_limit",
            detail=f"{detail or 'provider quota reached'}{usage}",
        )
        raise TwelveDataRateLimitError(
            f"Twelve Data HTTP 429; {detail or 'provider quota reached'}"
            f"{usage}; cooldown {int(cooldown)}s"
        )
    if response.status_code >= 500:
        raise TwelveDataTransportError(
            f"Twelve Data upstream HTTP {response.status_code}"
        )
    if response.status_code >= 400:
        detail = _response_message(response)
        cooldown = 300.0 if response.status_code in (401, 403) else 60.0
        error_text = f"Twelve Data HTTP {response.status_code}" + (f": {detail}" if detail else "")
        with _CONDITION:
            _COOLDOWN_UNTIL = max(_COOLDOWN_UNTIL, monotonic() + cooldown)
            _COOLDOWN_REASON = "configuration"
            _COOLDOWN_DETAIL = error_text[:220]
        raise TwelveDataConfigurationError(error_text)

    try:
        payload: dict[str, Any] = response.json()
    except ValueError as exc:
        raise TwelveDataTransportError("Twelve Data returned invalid JSON") from exc

    if payload.get("status") == "error" or ("code" in payload and "values" not in payload):
        message = str(payload.get("message", "provider rejected the request"))
        code = str(payload.get("code", "unknown"))
        lower_message = message.lower()
        if code == "429" or any(token in lower_message for token in (
            "rate limit", "too many requests", "run out of api credits",
            "api credits per minute", "daily limit",
        )):
            cooldown = _start_cooldown(
                reason="rate_limit", detail=f"Twelve Data quota response {code}: {message[:140]}"
            )
            raise TwelveDataRateLimitError(
                f"Twelve Data quota response {code}: {message[:140]}; "
                f"cooldown {int(cooldown)}s"
            )
        raise TwelveDataError(f"Twelve Data error {code}: {message[:180]}")

    values = payload.get("values")
    if not isinstance(values, list) or not values:
        raise TwelveDataTransportError("Twelve Data returned no candle values")

    frame = pd.DataFrame(values)
    required = {"datetime", "open", "high", "low", "close"}
    if not required.issubset(frame.columns):
        raise TwelveDataTransportError("Twelve Data response is missing OHLC fields")

    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    for column in ("open", "high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["datetime", "open", "high", "low", "close"])
    frame = frame.set_index("datetime").sort_index()
    frame = frame.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close"
    })
    frame = frame[~frame.index.duplicated(keep="last")]
    if frame.empty:
        raise TwelveDataTransportError("Twelve Data returned no valid OHLC candles")

    fetched_at = datetime.now(timezone.utc).isoformat()
    frame.attrs["source"] = "Twelve Data"
    frame.attrs["symbol"] = SYMBOL
    frame.attrs["source_fetched_at_utc"] = fetched_at
    frame.attrs["retrieved_at_utc"] = fetched_at
    frame.attrs["api_credits_used"] = _credit_header(response, "api-credits-used")
    frame.attrs["api_credits_left"] = _credit_header(response, "api-credits-left")
    frame.attrs["cache_status"] = "miss"
    frame.attrs["cache_age_seconds"] = 0.0
    with _CONDITION:
        _429_STREAK = 0
        _COOLDOWN_UNTIL = 0.0
        _COOLDOWN_REASON = None
    return frame


def _copy_with_cache_metadata(
    frame: pd.DataFrame,
    *,
    cache_status: str,
    cache_age_seconds: float,
    last_error: str | None = None,
) -> pd.DataFrame:
    result = frame.copy(deep=True)
    result.attrs = dict(frame.attrs)
    result.attrs["cache_status"] = cache_status
    result.attrs["cache_age_seconds"] = round(max(0.0, cache_age_seconds), 2)
    result.attrs["source_fetched_at_utc"] = (
        frame.attrs.get("source_fetched_at_utc")
        or frame.attrs.get("retrieved_at_utc")
    )
    result.attrs["stale_cache_fallback"] = cache_status == "stale_if_error"
    if last_error:
        result.attrs["last_fetch_error"] = last_error[:180]
    return result


def fetch_candles(
    timeframe: str,
    *,
    outputsize: int = 5000,
    fresh: bool = False,
    allow_stale: bool = True,
) -> pd.DataFrame:
    """Fetch candles with cross-path cache, request coalescing and stale fallback.

    A successful source timestamp is retained on cache hits. When a later
    request fails due to throttling or transport trouble, the last good frame
    may be returned with cache_status='stale_if_error'; downstream validation
    still decides whether its candle timestamps are sufficiently fresh.
    """
    global _COOLDOWN_UNTIL, _COOLDOWN_REASON, _COOLDOWN_DETAIL
    tf = timeframe.upper()
    if tf not in INTERVALS:
        raise ValueError(f"Twelve Data does not directly provide {tf}")
    key = (tf, int(outputsize))
    ttl = _CACHE_TTL_SECONDS[tf]

    while True:
        with _CONDITION:
            now_mono = monotonic()
            cached = _CACHE.get(key)
            cached_age = now_mono - cached[0] if cached else None
            if cached and not fresh and cached_age is not None and cached_age <= ttl:
                return _copy_with_cache_metadata(
                    cached[1], cache_status="hit", cache_age_seconds=cached_age
                )
            if now_mono < _COOLDOWN_UNTIL:
                remaining = _COOLDOWN_UNTIL - now_mono
                if cached and allow_stale:
                    return _copy_with_cache_metadata(
                        cached[1], cache_status="stale_if_error",
                        cache_age_seconds=cached_age or 0.0,
                        last_error=(
                            _COOLDOWN_DETAIL
                            or f"provider cooldown active ({int(remaining)}s)"
                        ),
                    )
                message = (
                    f"Twelve Data cooldown active ({int(remaining)}s remaining)"
                    + (f"; last error: {_COOLDOWN_DETAIL}" if _COOLDOWN_DETAIL else "")
                )
                if _COOLDOWN_REASON in {"rate_limit", "local_budget", "local_daily_limit"}:
                    raise TwelveDataRateLimitError(message)
                if _COOLDOWN_REASON == "configuration":
                    raise TwelveDataConfigurationError(message)
                raise TwelveDataCooldownError(message)
            event = _INFLIGHT.get(key)
            if event is None:
                event = Event()
                _INFLIGHT[key] = event
                owner = True
            else:
                owner = False

        if owner:
            try:
                frame = _fetch_uncached(tf, int(outputsize))
                with _CONDITION:
                    _CACHE[key] = (monotonic(), frame.copy(deep=True))
                return _copy_with_cache_metadata(
                    frame, cache_status="miss", cache_age_seconds=0.0
                )
            except Exception as exc:
                if isinstance(exc, TwelveDataTransportError):
                    with _CONDITION:
                        _COOLDOWN_UNTIL = max(
                            _COOLDOWN_UNTIL,
                            monotonic() + _TRANSIENT_COOLDOWN_SECONDS,
                        )
                        _COOLDOWN_REASON = "transient_failure"
                    _COOLDOWN_DETAIL = f"{type(exc).__name__}: {exc}"[:220]
                can_use_stale = allow_stale and isinstance(
                    exc, (
                        TwelveDataRateLimitError,
                        TwelveDataTransportError,
                        TwelveDataConfigurationError,
                    )
                )
                with _CONDITION:
                    cached = _CACHE.get(key)
                    cached_age = monotonic() - cached[0] if cached else 0.0
                if can_use_stale and cached:
                    return _copy_with_cache_metadata(
                        cached[1], cache_status="stale_if_error",
                        cache_age_seconds=cached_age,
                        last_error=f"{type(exc).__name__}: {exc}",
                    )
                raise
            finally:
                with _CONDITION:
                    _INFLIGHT.pop(key, None)
                    event.set()
        if not event.wait(timeout=20.0):
            raise TwelveDataTransportError("timed out waiting for shared Twelve Data request")
        fresh = False


def reset_cache_for_tests() -> None:
    """Reset process-local adapter state for deterministic tests only."""
    global _COOLDOWN_UNTIL, _COOLDOWN_REASON, _429_STREAK, _DAILY_REQUEST_DATE, _DAILY_REQUEST_COUNT
    with _CONDITION:
        _CACHE.clear()
        _INFLIGHT.clear()
        _COOLDOWN_UNTIL = 0.0
        _COOLDOWN_REASON = None
        _COOLDOWN_DETAIL = None
        _429_STREAK = 0
        _REQUEST_TIMES.clear()
        _DAILY_REQUEST_DATE = datetime.now(timezone.utc).date()
        _DAILY_REQUEST_COUNT = 0
