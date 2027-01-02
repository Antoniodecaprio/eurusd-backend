"""Version 6 market-data validation primitives.

This module normalises provider candles, filters timestamps outside the
EUR/USD spot-FX trading week and major full-day closures, removes incomplete
bars, and reports source quality. It does not fetch prices or emit signals.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


INTERVALS = {
    "M15": pd.Timedelta(minutes=15),
    "H1": pd.Timedelta(hours=1),
    "H4": pd.Timedelta(hours=4),
    "D1": pd.Timedelta(days=1),
}

REQUIRED_OHLC = ("open", "high", "low", "close")
MAX_AGE = {
    "M15": pd.Timedelta(minutes=30),
    "H1": pd.Timedelta(minutes=90),
    "H4": pd.Timedelta(hours=6),
    "D1": pd.Timedelta(hours=36),
}
_NEW_YORK = ZoneInfo("America/New_York")
_FX_WEEK_OPEN_LOCAL = time(17, 0)


@dataclass(frozen=True)
class DataQuality:
    timeframe: str
    source: str
    candle_count: int
    last_candle_close_utc: Optional[str]
    age_seconds: Optional[float]
    stale: bool
    duplicate_count: int
    invalid_count: int
    missing_interval_count: int
    ready: bool
    reasons: tuple[str, ...]
    market_session_status: str = "unknown"
    session_closed_candle_count: int = 0
    source_cache_fallback: bool = False
    history_window_complete: Optional[bool] = None

    def as_dict(self) -> dict:
        return {
            "timeframe": self.timeframe,
            "source": self.source,
            "candle_count": self.candle_count,
            "last_candle_close_utc": self.last_candle_close_utc,
            "age_seconds": self.age_seconds,
            "stale": self.stale,
            "duplicate_count": self.duplicate_count,
            "invalid_count": self.invalid_count,
            "missing_interval_count": self.missing_interval_count,
            "missing_interval_interpretation": (
                "Weekend and major full-day FX closures are excluded; remaining elapsed-time gaps "
                "can still reflect holidays, illiquidity or provider/session gaps."
            ),
            "market_session_status": self.market_session_status,
            "session_closed_candle_count": self.session_closed_candle_count,
            "source_cache_fallback": self.source_cache_fallback,
            "history_window_complete": self.history_window_complete,
            "ready": self.ready,
            "reasons": list(self.reasons),
        }


def interval_delta(timeframe: str) -> pd.Timedelta:
    try:
        return INTERVALS[timeframe.upper()]
    except KeyError as exc:
        raise ValueError(f"Unsupported timeframe: {timeframe}") from exc


def _easter_sunday(year: int) -> date:
    """Gregorian computus; used to identify Good Friday's full FX closure."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _is_full_fx_holiday(day: date) -> bool:
    return day in {
        date(day.year, 1, 1),
        date(day.year, 12, 25),
        _easter_sunday(day.year) - timedelta(days=2),  # Good Friday
    }


def _is_early_holiday_close(day: date, local_time: time) -> bool:
    """Treat the New York 17:00 close before Christmas/New Year as closed."""
    next_day = day + timedelta(days=1)
    early_close_dates = {
        date(day.year, 12, 25),
        date(day.year + 1, 1, 1),
    }
    return next_day in early_close_dates and local_time >= _FX_WEEK_OPEN_LOCAL


def _fx_session_status(now: pd.Timestamp) -> str:
    local = now.to_pydatetime().astimezone(_NEW_YORK)
    local_time = local.time().replace(tzinfo=None)
    if _is_full_fx_holiday(local.date()) or _is_early_holiday_close(local.date(), local_time):
        return "closed_holiday"
    weekday = local.weekday()  # Monday=0, Sunday=6
    if weekday == 5 or (weekday == 6 and local.time().replace(tzinfo=None) < _FX_WEEK_OPEN_LOCAL):
        return "closed_weekend"
    if weekday == 4 and local.time().replace(tzinfo=None) >= _FX_WEEK_OPEN_LOCAL:
        return "closed_weekend"
    return "open"


def _candle_in_fx_session(timestamp: pd.Timestamp, timeframe: str) -> bool:
    """Use UTC dates for provider daily bars, New York session for intraday bars."""
    utc_ts = timestamp.to_pydatetime().astimezone(timezone.utc)
    if timeframe.upper() == "D1":
        return utc_ts.weekday() < 5 and not _is_full_fx_holiday(utc_ts.date())

    local = utc_ts.astimezone(_NEW_YORK)
    local_time = local.time().replace(tzinfo=None)
    if _is_full_fx_holiday(local.date()) or _is_early_holiday_close(local.date(), local_time):
        return False
    weekday = local.weekday()
    if weekday == 5:
        return False
    if weekday == 6 and local_time < _FX_WEEK_OPEN_LOCAL:
        return False
    if weekday == 4 and local_time >= _FX_WEEK_OPEN_LOCAL:
        return False
    return True


def normalise_candles(
    frame: pd.DataFrame,
    timeframe: str,
    source: str,
    now: Optional[pd.Timestamp] = None,
    stale_after_intervals: float | None = None,
    minimum_candles: int = 100,
) -> tuple[pd.DataFrame, DataQuality]:
    """Return validated, completed OHLC candles indexed by UTC candle-open time.

    Provider timestamps are interpreted as candle-open times. Completed bars
    must have elapsed, lie within the FX session, and pass positive-price and
    OHLC-envelope checks. Age and provider-cache age remain distinct measures.
    """
    tf = timeframe.upper()
    delta = interval_delta(tf)
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    session_status = _fx_session_status(current)
    freshness_limit = (
        delta * stale_after_intervals if stale_after_intervals is not None
        else MAX_AGE[tf]
    )

    reasons: list[str] = []
    if frame is None or frame.empty:
        empty = pd.DataFrame(columns=list(REQUIRED_OHLC))
        quality = DataQuality(
            tf, source, 0, None, None, True, 0, 0, 0, False,
            ("no_candles_received",), session_status, 0,
        )
        return empty, quality

    data = frame.copy()
    original_attrs = dict(getattr(frame, "attrs", {}))
    source_cache_fallback = bool(
        original_attrs.get("stale_cache_fallback")
        or original_attrs.get("cache_status") in {"stale_if_error", "stale_persisted"}
    )
    history_completeness = original_attrs.get("history_completeness")
    history_window_complete = (
        False if history_completeness == "partial"
        else True if history_completeness == "complete_for_requested_lookback"
        else None
    )
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [str(col[-1]).strip().lower() for col in data.columns]
    else:
        data.columns = [str(col).strip().lower() for col in data.columns]
    missing = [col for col in REQUIRED_OHLC if col not in data.columns]
    if missing:
        raise ValueError("Missing OHLC columns: " + ", ".join(missing))

    raw_index = pd.to_datetime(data.index, utc=True, errors="coerce")
    data.index = pd.DatetimeIndex(raw_index)
    data = data.loc[~data.index.isna()].copy()
    duplicate_count = int(data.index.duplicated(keep="last").sum())
    data = data.loc[~data.index.duplicated(keep="last")].sort_index()

    for col in REQUIRED_OHLC:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    numeric = data[list(REQUIRED_OHLC)].to_numpy(dtype=float)
    finite = np.isfinite(numeric).all(axis=1)
    positive = (data[list(REQUIRED_OHLC)] > 0).all(axis=1)
    envelope = (
        (data["high"] >= data[["open", "close", "low"]].max(axis=1))
        & (data["low"] <= data[["open", "close", "high"]].min(axis=1))
    )
    valid = finite & positive.to_numpy() & envelope.to_numpy()
    invalid_count = int((~valid).sum())
    data = data.loc[valid].copy()

    # Reject provider bars dated during known FX market closures. Use
    # vectorized timezone/calendar masks rather than converting every candle
    # through Python datetime/ZoneInfo. The rules deliberately mirror
    # _candle_in_fx_session: New York 17:00 Friday close, Sunday 17:00 reopen,
    # full-day holidays, and the 17:00 Christmas/New Year early closes.
    if tf == "D1":
        utc_dates = np.asarray(data.index.date, dtype=object)
        utc_weekdays = data.index.dayofweek.to_numpy()
        holiday_dates = {
            day for day in set(utc_dates) if _is_full_fx_holiday(day)
        }
        holiday_mask = pd.Index(utc_dates).isin(holiday_dates)
        session_mask = (utc_weekdays < 5) & ~holiday_mask
    else:
        local_index = data.index.tz_convert(_NEW_YORK)
        local_dates = np.asarray(local_index.date, dtype=object)
        weekdays = local_index.dayofweek.to_numpy()
        local_minutes = (
            local_index.hour.to_numpy() * 60 + local_index.minute.to_numpy()
        )
        holiday_dates = {
            day for day in set(local_dates) if _is_full_fx_holiday(day)
        }
        holiday_mask = pd.Index(local_dates).isin(holiday_dates)
        weekend_closed = (
            (weekdays == 5)
            | ((weekdays == 6) & (local_minutes < 17 * 60))
            | ((weekdays == 4) & (local_minutes >= 17 * 60))
        )
        early_close = (
            (np.fromiter(
                (day.month == 12 and day.day in {24, 31} for day in local_dates),
                dtype=bool,
                count=len(local_dates),
            ))
            & (local_minutes >= 17 * 60)
        )
        session_mask = ~(holiday_mask | weekend_closed | early_close)

    session_mask = pd.Series(session_mask, index=data.index, dtype=bool)
    session_closed_count = int((~session_mask).sum())
    data = data.loc[session_mask].copy()
    if session_closed_count:
        reasons.append("candles_outside_fx_session_removed")
    if history_window_complete is False:
        reasons.append("provider_history_window_partially_retrieved")

    # Keep only bars whose full interval has elapsed.
    data = data.loc[(data.index + delta) <= current].copy()
    if data.empty:
        reasons.append("no_completed_candles")
        last_close = None
        age_seconds = None
        stale = True
        missing_count = 0
    else:
        last_open = data.index[-1]
        last_close_ts = last_open + delta
        age_seconds = max(0.0, (current - last_close_ts).total_seconds())
        stale = age_seconds > freshness_limit.total_seconds()
        last_close = last_close_ts.isoformat()
        if stale:
            reasons.append("latest_completed_candle_is_stale")
        if duplicate_count:
            reasons.append("duplicate_timestamps_removed")
        if invalid_count:
            reasons.append("invalid_ohlc_rows_removed")
        interval_ns = int(delta.value)
        elapsed_ns = np.diff(data.index.asi8)
        gaps = elapsed_ns > interval_ns
        missing_count = int(
            np.maximum(0, np.rint(elapsed_ns[gaps] / interval_ns).astype(np.int64) - 1).sum()
        )

    if session_status != "open":
        reasons.append("fx_market_closed")
    if source_cache_fallback:
        reasons.append("source_cache_fallback")
    if len(data) < minimum_candles:
        reasons.append("insufficient_completed_candles")
    ready = bool(
        len(data) >= minimum_candles
        and not stale
        and session_status == "open"
        and not source_cache_fallback
        and history_window_complete is not False
        and duplicate_count == 0
        and invalid_count == 0
    )
    if duplicate_count:
        reasons.append("duplicate_rows_present")
    if invalid_count:
        reasons.append("invalid_rows_present")

    data.attrs = original_attrs
    quality = DataQuality(
        timeframe=tf,
        source=source,
        candle_count=int(len(data)),
        last_candle_close_utc=last_close,
        age_seconds=age_seconds,
        stale=stale,
        duplicate_count=duplicate_count,
        invalid_count=invalid_count,
        missing_interval_count=missing_count,
        ready=ready,
        reasons=tuple(dict.fromkeys(reasons)),
        market_session_status=session_status,
        session_closed_candle_count=session_closed_count,
        source_cache_fallback=source_cache_fallback,
        history_window_complete=history_window_complete,
    )
    return data, quality


def resample_completed(
    frame: pd.DataFrame,
    source_timeframe: str,
    target_timeframe: str,
    now: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Aggregate smaller candles into UTC-aligned, fully completed larger bars.

    This is appropriate for intraday M15->H1/H4 aggregation. D1 should be
    sourced from a provider's daily candles; its broker/session boundary is
    not inferred from a UTC-midnight resample.
    """
    source_delta = interval_delta(source_timeframe)
    target_delta = interval_delta(target_timeframe)
    if target_delta <= source_delta or target_timeframe.upper() == "D1":
        raise ValueError("Target must be a larger intraday timeframe (H1 or H4)")
    if frame is None or frame.empty:
        return pd.DataFrame(columns=list(REQUIRED_OHLC))

    data = frame.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [str(col[-1]).strip().lower() for col in data.columns]
    else:
        data.columns = [str(col).strip().lower() for col in data.columns]
    missing = [col for col in REQUIRED_OHLC if col not in data.columns]
    if missing:
        raise ValueError("Missing OHLC columns: " + ", ".join(missing))
    data = data.sort_index()
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    data = data.loc[(data.index + source_delta) <= current]
    if data.empty:
        return pd.DataFrame(columns=list(REQUIRED_OHLC))

    bars = data.resample(target_delta, origin="epoch", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    )
    counts = data["close"].resample(
        target_delta, origin="epoch", label="left", closed="left"
    ).count()
    expected = int(target_delta / source_delta)
    bars = bars.loc[counts == expected].dropna(subset=list(REQUIRED_OHLC))
    bars = bars.loc[(bars.index + target_delta) <= current]
    bars.attrs = dict(getattr(frame, "attrs", {}))
    return bars
