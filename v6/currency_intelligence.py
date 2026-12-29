"""Currency intelligence and currency-derived EUR/USD forecasting.

This is a standalone research participant. It never modifies ARIMA, MSM or
TAR/SETAR and must fail closed without affecting those models.

Intraday currency strength uses EUR and USD crosses (EUR/USD is deliberately
excluded). Optional ECB and Federal Reserve reference series are slow context
features, shifted one full UTC day to avoid using a publication-day value before
it was available. Historical targets are direct H-bar EUR/USD log returns.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from io import StringIO
from math import erf, sqrt
import logging
import os
import time
from typing import Any
from threading import Event, Lock

import numpy as np
import pandas as pd
import requests

CURRENCY_VALIDATION_ORIGIN_BUDGET = 4
CURRENCY_PAIR_FETCH_TIMEOUT_SECONDS = 45
CURRENCY_MIN_PAIR_HISTORY_BARS = 400
MIN_EMPIRICAL_PREDICTIVE_RESIDUALS = 200
CURRENCY_MODEL_FIT_PROFILE = "bounded_cpu_four_origin_v2"

logger = logging.getLogger("eurusd_v6.currency_intelligence")

BIQUOTE_BASE = "https://biquote.io/api"
TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"
ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD+GBP+JPY+CHF+CAD+AUD.EUR.SP00.A"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

# EUR is the base currency in EUR crosses. USD is the base currency in the
# first three USD crosses and the quote currency in GBPUSD/AUDUSD.
EUR_PAIRS = ("EURGBP", "EURJPY", "EURCHF", "EURAUD")
USD_PAIRS = ("USDJPY", "USDCHF", "USDCAD", "GBPUSD", "AUDUSD")
PAIR_SIGN = {
    "EURGBP": 1.0, "EURJPY": 1.0, "EURCHF": 1.0, "EURAUD": 1.0,
    "USDJPY": 1.0, "USDCHF": 1.0, "USDCAD": 1.0,
    "GBPUSD": -1.0, "AUDUSD": -1.0,
}
INTERVALS = {"M15": "15m", "H1": "1h", "H4": "4h", "D1": "1d"}
TWELVE_INTERVALS = {"M15": "15min", "H1": "1h", "H4": "4h", "D1": "1day"}
INTERVAL_SECONDS = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
MAX_BARS = 1000
REFERENCE_CONTEXT_CACHE_TTL_SECONDS = 3600
_REFERENCE_CONTEXT_CACHE_LOCK = Lock()
_REFERENCE_CONTEXT_CACHE: tuple[float, pd.DataFrame, dict[str, Any]] | None = None

# A small shared cross-pair cache prevents duplicate 5,000-bar history requests
# during repeated/manual refreshes. It is keyed by exact provider pair/timeframe
# and only reused when it contains the exact current primary-candle origin.
PAIR_HISTORY_CACHE_TTL_SECONDS = {"M15": 60.0, "H1": 180.0, "H4": 300.0, "D1": 900.0}
_PAIR_HISTORY_CACHE_LOCK = Lock()
_PAIR_HISTORY_CACHE: dict[
    tuple[str, str], tuple[float, pd.Series, dict[str, Any]]
] = {}


class CurrencyIntelligenceError(RuntimeError):
    """Raised when the currency feature set cannot be constructed safely."""


def _utc_index(values: Any) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors="coerce"))


def _strict_one_bar_log_returns(
    series: pd.Series,
    timeframe: str,
) -> pd.Series:
    """Compute returns only between adjacent, exactly one-bar-spaced observations.

    A two-hour price change must not be mislabeled as a one-hour return merely
    because one hourly observation is missing. Such gaps stay NaN and are
    preserved by the caller's exact timestamp alignment.
    """
    tf = str(timeframe).strip().upper()
    if tf not in INTERVAL_SECONDS:
        raise ValueError("currency_timeframe_unsupported")
    if not isinstance(series, pd.Series) or series.empty:
        return pd.Series(dtype=float, name=getattr(series, "name", None))
    clean = pd.to_numeric(series, errors="coerce").copy()
    clean.index = pd.DatetimeIndex(pd.to_datetime(clean.index, utc=True, errors="coerce"))
    clean = clean[~clean.index.isna()]
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()
    clean = clean.where(np.isfinite(clean) & (clean > 0)).dropna()
    log_returns = np.log(clean).diff()
    gaps = clean.index.to_series().diff()
    expected = pd.Timedelta(seconds=INTERVAL_SECONDS[tf])
    log_returns = log_returns.where(gaps == expected)
    log_returns.name = series.name
    return log_returns




def _select_archive_backfill_pairs(
    histories: dict[str, pd.Series],
    pairs: tuple[str, ...] | list[str],
    timeframe: str,
    primary_index: pd.DatetimeIndex | None,
    *,
    minimum_aligned_returns: int = CURRENCY_MIN_PAIR_HISTORY_BARS,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Select only currency crosses whose live data cannot support the model origin.

    A pair needs archive backfill when it is absent, lacks the exact latest
    primary candle bucket, or has too few exact one-bar returns aligned to the
    primary EUR/USD candle index. This avoids rereading every full archive on
    every refresh when the live provider already supplies sufficient history.
    """
    required = max(1, int(minimum_aligned_returns))
    aligned_index = (
        pd.DatetimeIndex(pd.to_datetime(primary_index, utc=True, errors="coerce"))
        if primary_index is not None else pd.DatetimeIndex([])
    )
    expected_latest = aligned_index[-1] if len(aligned_index) else None
    selected: list[str] = []
    diagnostics: dict[str, dict[str, Any]] = {}
    for pair in pairs:
        series = histories.get(pair)
        if not isinstance(series, pd.Series) or series.empty:
            selected.append(pair)
            diagnostics[pair] = {
                "reason": "live_history_unavailable",
                "aligned_one_bar_returns": 0,
                "latest_primary_origin_present": False,
            }
            continue
        returns = _strict_one_bar_log_returns(series, timeframe)
        if len(aligned_index):
            aligned_returns = returns.reindex(aligned_index)
            aligned_count = int(aligned_returns.notna().sum())
            latest_present = bool(expected_latest in series.index)
        else:
            aligned_count = int(returns.notna().sum())
            latest_present = False
        reasons = []
        if aligned_count < required:
            reasons.append("insufficient_aligned_one_bar_returns")
        if expected_latest is not None and not latest_present:
            reasons.append("latest_primary_origin_missing")
        if reasons:
            selected.append(pair)
        diagnostics[pair] = {
            "reason": reasons or ["live_history_sufficient"],
            "aligned_one_bar_returns": aligned_count,
            "required_aligned_one_bar_returns": required,
            "latest_primary_origin_present": latest_present,
        }
    return selected, diagnostics

def _parse_biquote(pair: str, payload: dict[str, Any], timeframe: str = "H1", *, now: pd.Timestamp | datetime | None = None) -> pd.Series:
    bars = payload.get("bars")
    if not isinstance(bars, list) or not bars:
        raise CurrencyIntelligenceError("biquote_empty_ohlc")
    tf = str(timeframe).strip().upper()
    if tf not in INTERVAL_SECONDS:
        raise CurrencyIntelligenceError("biquote_timeframe_unsupported")
    frame = pd.DataFrame(bars)
    if not {"openTime", "close"}.issubset(frame.columns):
        raise CurrencyIntelligenceError("biquote_missing_ohlc_fields")
    raw_time = frame["openTime"]
    if pd.api.types.is_numeric_dtype(raw_time):
        numeric_time = pd.to_numeric(raw_time, errors="coerce")
        median_time = float(numeric_time.dropna().median()) if numeric_time.notna().any() else 0.0
        if median_time >= 1e17:
            unit = "ns"
        elif median_time >= 1e12:
            unit = "ms"
        elif median_time >= 1e9:
            unit = "s"
        else:
            raise CurrencyIntelligenceError("biquote_numeric_timestamp_unit_unrecognised")
        frame["timestamp"] = pd.to_datetime(numeric_time, unit=unit, utc=True, errors="coerce")
    else:
        frame["timestamp"] = pd.to_datetime(raw_time, utc=True, errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if "isOpen" in frame.columns:
        def parse_open_flag(value: Any) -> bool | None:
            if isinstance(value, (bool, np.bool_)):
                return bool(value)
            if isinstance(value, (int, float, np.integer, np.floating)):
                numeric = float(value)
                return bool(numeric != 0.0) if np.isfinite(numeric) else None
            if isinstance(value, str):
                token = value.strip().casefold()
                if token in {"true", "1", "yes", "open", "active"}:
                    return True
                if token in {"false", "0", "no", "closed", "complete", "completed"}:
                    return False
            return None

        parsed_open = frame["isOpen"].map(parse_open_flag)
        # Only an explicitly open provider bar is removed here. Missing or
        # unfamiliar flags are decided independently by timestamp + interval.
        frame = frame.loc[parsed_open.ne(True)]
    frame = frame.dropna(subset=["timestamp", "close"])
    frame = frame[frame["close"] > 0].sort_values("timestamp")
    frame = frame.drop_duplicates("timestamp", keep="last")
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        raise CurrencyIntelligenceError("currency_validation_clock_must_be_timezone_aware")
    current = current.tz_convert("UTC")
    interval = pd.Timedelta(seconds=INTERVAL_SECONDS[tf])
    frame = frame.loc[(frame["timestamp"] + interval) <= current].copy()
    series = pd.Series(frame["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(frame["timestamp"]), name=pair, dtype=float)
    if len(series) < 120:
        raise CurrencyIntelligenceError("biquote_insufficient_closed_bars")
    return series


def _fetch_biquote_pair(pair: str, timeframe: str, *, now: pd.Timestamp | datetime | None = None) -> tuple[pd.Series, dict[str, Any]]:
    response = requests.get(
        f"{BIQUOTE_BASE}/{pair}/ohlc",
        params={"interval": INTERVALS[timeframe], "limit": MAX_BARS},
        timeout=(3, 9),
    )
    response.raise_for_status()
    payload = response.json()
    raw_bars = payload.get("bars") if isinstance(payload, dict) else None
    raw_count = len(raw_bars) if isinstance(raw_bars, list) else 0
    series = _parse_biquote(pair, payload, timeframe, now=now)
    source = payload.get("source") or payload.get("provider") or "BiQuote"
    return series, {
        "provider": "BiQuote",
        "provider_source": str(source),
        "provider_family": "biquote",
        "independence_status": "unverified_may_include_yahoo_bootstrap_or_shared_mt5_upstream",
        "observations": int(len(series)),
        "raw_observations": int(raw_count),
        "excluded_observations": max(0, raw_count - len(series)),
        "first_timestamp": series.index[0].isoformat(),
        "last_timestamp": series.index[-1].isoformat(),
        "open_bars_excluded": True,
        "completion_policy": "openTime plus timeframe duration must be no later than validation clock",
    }


def _reserve_twelve_data_pair_request_slot() -> None:
    """Share the main Twelve Data rolling-minute and daily request budget."""
    from .twelvedata import _reserve_request_slot
    _reserve_request_slot()


def _fetch_twelve_data_pair(
    pair: str,
    timeframe: str,
    *,
    now: pd.Timestamp | datetime | None = None,
    expected_latest_timestamp: Any | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    api_key = os.getenv("TWELVE_DATA_KEY", "").strip()
    if not api_key:
        raise CurrencyIntelligenceError("twelve_data_key_not_configured")
    tf = str(timeframe).strip().upper()
    if tf not in INTERVAL_SECONDS:
        raise CurrencyIntelligenceError("twelve_data_timeframe_unsupported")
    expected = None
    if expected_latest_timestamp is not None:
        expected = pd.Timestamp(expected_latest_timestamp)
        expected = expected.tz_localize("UTC") if expected.tzinfo is None else expected.tz_convert("UTC")
    cache_key = (str(pair).upper(), tf)
    now_mono = time.monotonic()
    ttl = PAIR_HISTORY_CACHE_TTL_SECONDS[tf]
    with _PAIR_HISTORY_CACHE_LOCK:
        cached = _PAIR_HISTORY_CACHE.get(cache_key)
        if cached is not None:
            cached_at, cached_series, cached_metadata = cached
            cache_age = max(0.0, now_mono - cached_at)
            origin_aligned = expected is None or expected in cached_series.index
            if cache_age <= ttl and origin_aligned:
                metadata = dict(cached_metadata)
                metadata["cache"] = {
                    "status": "hit",
                    "age_seconds": round(cache_age, 3),
                    "ttl_seconds": ttl,
                    "primary_origin_alignment": "exact" if expected is not None else "not_requested",
                }
                return cached_series.copy(deep=True), metadata
    # All EURUSD and currency-cross Twelve Data calls share one process
    # request budget. Pair-level requests must not bypass the primary market
    # adapter's Basic-plan protection.
    _reserve_twelve_data_pair_request_slot()
    try:
        response = requests.get(
            TWELVE_DATA_URL,
            params={
                "symbol": f"{pair[:3]}/{pair[3:]}",
                "interval": TWELVE_INTERVALS[tf],
                "outputsize": 5000,
                "timezone": "UTC",
                "format": "JSON",
                "apikey": api_key,
            },
            timeout=(4, 12),
        )
    except requests.RequestException as exc:
        from .twelvedata import _start_cooldown
        _start_cooldown(
            reason="transient_failure",
            detail=f"currency_pair_transport:{type(exc).__name__}",
        )
        raise CurrencyIntelligenceError(
            f"twelve_data_pair_transport:{type(exc).__name__}"
        ) from exc

    status_code = getattr(response, "status_code", 200)
    if isinstance(status_code, int) and status_code == 429:
        from .twelvedata import (
            TwelveDataRateLimitError,
            _response_message,
            _retry_after_seconds,
            _start_cooldown,
        )
        detail = _response_message(response) or "currency pair request rate-limited"
        cooldown = _start_cooldown(
            _retry_after_seconds(response),
            reason="rate_limit",
            detail=detail,
        )
        raise TwelveDataRateLimitError(
            f"currency_pair_rate_limited; cooldown_seconds={int(cooldown)}"
        )
    if isinstance(status_code, int) and status_code >= 500:
        from .twelvedata import _start_cooldown
        _start_cooldown(
            reason="transient_failure",
            detail=f"currency_pair_http_{status_code}",
        )
        raise CurrencyIntelligenceError(
            f"twelve_data_pair_upstream_http_{status_code}"
        )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") == "error" or not isinstance(payload.get("values"), list):
        message = str(payload.get("message", "no_values"))[:160]
        lower_message = message.lower()
        if str(payload.get("code", "")) == "429" or any(
            token in lower_message for token in (
                "rate limit", "too many requests", "api credits",
                "run out of api credits", "daily limit",
            )
        ):
            from .twelvedata import _start_cooldown
            _start_cooldown(
                reason="rate_limit",
                detail=f"currency pair provider quota: {message}",
            )
            raise CurrencyIntelligenceError("twelve_data_pair_quota_exhausted")
        raise CurrencyIntelligenceError(
            f"twelve_data_rejected_pair:{message}"
        )
    frame = pd.DataFrame(payload["values"])
    if not {"datetime", "close"}.issubset(frame.columns):
        raise CurrencyIntelligenceError("twelve_data_missing_close_fields")
    raw_count = len(frame)
    frame["timestamp"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "close"])
    frame = frame[frame["close"] > 0].sort_values("timestamp")
    frame = frame.drop_duplicates("timestamp", keep="last")
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        raise CurrencyIntelligenceError("currency_validation_clock_must_be_timezone_aware")
    current = current.tz_convert("UTC")
    interval = pd.Timedelta(seconds=INTERVAL_SECONDS[tf])
    frame = frame.loc[(frame["timestamp"] + interval) <= current].copy()
    series = pd.Series(frame["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(frame["timestamp"]), name=pair, dtype=float)
    if len(series) < 120:
        raise CurrencyIntelligenceError("twelve_data_insufficient_closed_bars")
    metadata = {
        "provider": "Twelve Data",
        "provider_source": "Twelve Data time_series",
        "provider_family": "twelve_data",
        "observations": int(len(series)),
        "raw_observations": int(raw_count),
        "excluded_observations": int(raw_count - len(series)),
        "first_timestamp": series.index[0].isoformat(),
        "last_timestamp": series.index[-1].isoformat(),
        "open_bars_excluded": True,
        "completion_policy": "datetime plus timeframe duration must be no later than validation clock",
        "cache": {
            "status": "miss",
            "age_seconds": 0.0,
            "ttl_seconds": PAIR_HISTORY_CACHE_TTL_SECONDS[tf],
            "primary_origin_alignment": "exact" if expected is not None and expected in series.index else "not_requested" if expected is None else "missing_exact_primary_origin",
        },
    }
    if expected is not None and expected not in series.index:
        # Do not cache a successful provider history that cannot supply the
        # exact current origin requested by the forecasting model.
        return series, metadata
    with _PAIR_HISTORY_CACHE_LOCK:
        _PAIR_HISTORY_CACHE[cache_key] = (
            time.monotonic(),
            series.copy(deep=True),
            dict(metadata),
        )
        while len(_PAIR_HISTORY_CACHE) > 18:
            oldest_key = min(_PAIR_HISTORY_CACHE, key=lambda key: _PAIR_HISTORY_CACHE[key][0])
            _PAIR_HISTORY_CACHE.pop(oldest_key, None)
    return series, metadata


def fetch_pair_history(pair: str, timeframe: str, *, expected_latest_timestamp: Any | None = None) -> tuple[pd.Series, dict[str, Any]]:
    """Prefer BiQuote only when history and exact completed-bar origin are suitable."""
    expected = None
    if expected_latest_timestamp is not None:
        expected = pd.Timestamp(expected_latest_timestamp)
        expected = expected.tz_localize("UTC") if expected.tzinfo is None else expected.tz_convert("UTC")
    errors: list[str] = []
    biquote_series = None
    biquote_metadata = None
    try:
        biquote_series, biquote_metadata = _fetch_biquote_pair(pair, timeframe)
        aligned = expected is None or expected in biquote_series.index
        biquote_metadata["primary_origin_alignment"] = (
            "exact" if expected is not None and aligned else
            "not_requested" if expected is None else "missing_exact_primary_origin"
        )
        if len(biquote_series) >= CURRENCY_MIN_PAIR_HISTORY_BARS and aligned:
            return biquote_series, biquote_metadata
        if len(biquote_series) < CURRENCY_MIN_PAIR_HISTORY_BARS:
            errors.append(f"biquote:short_history:{len(biquote_series)}")
        if not aligned:
            errors.append("biquote:missing_exact_primary_origin")
    except Exception as exc:
        errors.append(f"biquote:{type(exc).__name__}")
    try:
        series, metadata = _fetch_twelve_data_pair(
            pair,
            timeframe,
            expected_latest_timestamp=expected,
        )
        aligned = expected is None or expected in series.index
        metadata["primary_origin_alignment"] = (
            "exact" if expected is not None and aligned else
            "not_requested" if expected is None else "missing_exact_primary_origin"
        )
        metadata["fallback_reason"] = list(errors)
        if aligned:
            return series, metadata
        errors.append("twelve_data:missing_exact_primary_origin")
    except Exception as exc:
        errors.append(f"twelve_data:{type(exc).__name__}")
    if biquote_series is not None:
        biquote_metadata["fallback_reason"] = list(errors)
        return biquote_series, biquote_metadata
    raise CurrencyIntelligenceError(f"pair_unavailable:{pair}:{','.join(errors)}")


def _fetch_reference_context_uncached() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch slow official context; absence never blocks the cross-pair model."""
    pieces: dict[str, pd.Series] = {}
    sources: dict[str, Any] = {}
    try:
        response = requests.get(
            ECB_URL,
            params={"format": "csvdata", "startPeriod": "2010-01-01"},
            timeout=(3, 8),
            headers={"Accept": "text/csv"},
        )
        response.raise_for_status()
        raw = pd.read_csv(StringIO(response.text))
        required = {"CURRENCY", "TIME_PERIOD", "OBS_VALUE"}
        if required.issubset(raw.columns):
            raw["TIME_PERIOD"] = pd.to_datetime(raw["TIME_PERIOD"], errors="coerce")
            raw["OBS_VALUE"] = pd.to_numeric(raw["OBS_VALUE"], errors="coerce")
            raw = raw.dropna(subset=["TIME_PERIOD", "OBS_VALUE"])
            wide = raw.pivot_table(
                index="TIME_PERIOD", columns="CURRENCY", values="OBS_VALUE",
                aggfunc="last",
            ).sort_index()
            eur_components = [name for name in ("GBP", "JPY", "CHF", "CAD", "AUD") if name in wide]
            usd_components = [name for name in ("JPY", "CHF", "CAD", "GBP", "AUD") if name in wide]
            if "USD" in wide and len(eur_components) >= 3 and len(usd_components) >= 3:
                log_levels = np.log(wide)
                changes = log_levels.diff()
                eur_strength = changes[eur_components].median(axis=1)
                usd_cross_changes = pd.DataFrame({
                    name: changes[name] - changes["USD"]
                    for name in usd_components
                }, index=changes.index)
                usd_strength = usd_cross_changes.median(axis=1)
                eur_breadth = (changes[eur_components] > 0).mean(axis=1)
                usd_breadth = (usd_cross_changes > 0).mean(axis=1)
                daily = pd.DataFrame({
                    "ecb_eur_strength_return": eur_strength,
                    "ecb_usd_strength_return": usd_strength,
                    "ecb_relative_strength_return": eur_strength - usd_strength,
                    "ecb_eur_strength_index": eur_strength.fillna(0.0).cumsum(),
                    "ecb_usd_strength_index": usd_strength.fillna(0.0).cumsum(),
                    "ecb_relative_strength_index": (eur_strength - usd_strength).fillna(0.0).cumsum(),
                    "ecb_eur_breadth": eur_breadth,
                    "ecb_usd_breadth": usd_breadth,
                })
                for days in range(1, 21):
                    daily[f"ecb_eur_momentum_{days}d"] = eur_strength.rolling(days, min_periods=days).sum()
                    daily[f"ecb_usd_momentum_{days}d"] = usd_strength.rolling(days, min_periods=days).sum()
                    daily[f"ecb_relative_momentum_{days}d"] = (eur_strength - usd_strength).rolling(days, min_periods=days).sum()
                daily.index = pd.DatetimeIndex(
                    pd.to_datetime(daily.index, utc=True) + pd.Timedelta(days=1)
                )
                for column in daily:
                    pieces[column] = daily[column]
                sources["ecb"] = {
                    "status": "available",
                    "eur_crosses": eur_components,
                    "usd_crosses": usd_components,
                    "observations": int(len(daily)),
                    "availability_rule": "published_date_plus_one_utc_day",
                    "source_type": "ECB_daily_reference_rates",
                }
    except Exception as exc:
        sources["ecb"] = {"status": "unavailable", "reason": type(exc).__name__}

    try:
        # Reuse the same cached, source-stamped FRED context exposed by V6
        # Macro Context. This avoids a second independent fetch of the same
        # rate/yield and broad-dollar series during a single forecast cycle.
        from .macro_live import ECB_TWO_YEAR_YIELD, FRED_CONTEXT_SERIES, _fetch_fred_context
        fred_context = _fetch_fred_context()
        fred_status = str(fred_context.get("status", "unavailable"))
        fred_series = fred_context.get("series") or {}
        derived_factors = fred_context.get("derived_factors") or {}
        persistence = fred_context.get("persistence") or {}
        persisted_series_ids = persistence.get("series_ids") or {}
        persisted_snapshot_ids = persistence.get("snapshot_ids") or {}

        dxy = fred_series.get("broad_usd_trade_weighted_index") or {}
        dxy_rows = dxy.get("observations") or []
        dxy_dates, dxy_values = [], []
        for row in dxy_rows:
            try:
                stamp = pd.Timestamp(row["observation_date"])
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize("UTC")
                else:
                    stamp = stamp.tz_convert("UTC")
                value = float(row["value"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if np.isfinite(value) and value > 0:
                dxy_dates.append(stamp + pd.Timedelta(days=1))
                dxy_values.append(value)
        if dxy_dates:
            dxy_log = pd.Series(
                np.log(np.asarray(dxy_values, dtype=float)),
                index=pd.DatetimeIndex(dxy_dates),
                name="fred_usd_broad_log_level",
            ).sort_index()
            pieces["fred_usd_broad_return"] = dxy_log.diff()
            sources["fred_dtwexbgs"] = {
                "status": "available",
                "observations": int(len(dxy_log)),
                "interpretation": "broad_trade_weighted_usd_context_not_pair_specific",
                "availability_rule": "observation_date_plus_one_utc_day",
                "source_series_id": persisted_series_ids.get(
                    "broad_usd_trade_weighted_index",
                    "FRED:" + FRED_CONTEXT_SERIES["broad_usd_trade_weighted_index"]["series_id"],
                ),
                "snapshot_id": persisted_snapshot_ids.get("broad_usd_trade_weighted_index"),
            }
        else:
            sources["fred_dtwexbgs"] = {
                "status": "unavailable",
                "reason": "no_valid_broad_usd_observations_in_cached_fred_context",
            }

        rate_source_ids = {}
        rate_snapshot_ids = {}
        rate_context_status = {}
        rate_feature_map = {
            "us_minus_euro_10y_yield_spread": "fred_us_minus_euro_10y_yield_spread",
            "us_minus_euro_3m_rate_spread": "fred_us_minus_euro_3m_rate_spread",
            "us_minus_euro_overnight_rate_proxy_spread": "fred_us_minus_euro_overnight_rate_proxy_spread",
            "us_minus_euro_2y_yield_spread": "fred_us_minus_euro_2y_yield_spread",
            "us_minus_euro_inflation_yoy_spread": "fred_us_minus_euro_inflation_yoy_spread",
            "us_minus_euro_real_gdp_qoq_annualised_spread": "fred_us_minus_euro_real_gdp_qoq_annualised_spread",
        }
        for factor_name, feature_name in rate_feature_map.items():
            factor = derived_factors.get(factor_name) or {}
            rows = factor.get("observations") or []
            dates, values = [], []
            for row in rows:
                try:
                    stamp = pd.Timestamp(row["available_at"])
                    if stamp.tzinfo is None:
                        stamp = stamp.tz_localize("UTC")
                    else:
                        stamp = stamp.tz_convert("UTC")
                    value = float(row["spread_percentage_points"])
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if np.isfinite(value):
                    dates.append(stamp)
                    values.append(value)
            if dates:
                pieces[feature_name] = pd.Series(
                    np.asarray(values, dtype=float),
                    index=pd.DatetimeIndex(dates),
                    name=feature_name,
                ).sort_index()
                rate_context_status[factor_name] = "available"
            else:
                rate_context_status[factor_name] = factor.get(
                    "status", "unavailable"
                )
            component_map = {
                "us_minus_euro_10y_yield_spread": ("us_10y_treasury_yield", "euro_area_10y_government_yield"),
                "us_minus_euro_3m_rate_spread": ("us_3m_treasury_bill", "euro_area_3m_interbank_rate"),
                "us_minus_euro_overnight_rate_proxy_spread": ("us_effective_federal_funds_rate", "ecb_deposit_facility_rate"),
                "us_minus_euro_2y_yield_spread": ("us_2y_treasury_yield", "euro_area_2y_government_yield"),
                "us_minus_euro_inflation_yoy_spread": ("us_headline_cpi", "euro_area_hicp"),
                "us_minus_euro_real_gdp_qoq_annualised_spread": ("us_real_gdp", "euro_area_real_gdp"),
            }
            components = component_map[factor_name]
            def source_id(item: str) -> str:
                if item in persisted_series_ids:
                    return persisted_series_ids[item]
                if item == "euro_area_2y_government_yield":
                    return "ECB:" + ECB_TWO_YEAR_YIELD["series_key"]
                return "FRED:" + FRED_CONTEXT_SERIES[item]["series_id"]
            rate_source_ids[factor_name] = [source_id(item) for item in components]
            rate_snapshot_ids[factor_name] = {
                item: persisted_snapshot_ids.get(item) for item in components
            }

        sources["fred_macro_differentials"] = {
            "status": (
                "available" if any(item == "available" for item in rate_context_status.values())
                else "degraded" if fred_status == "degraded" else "unavailable"
            ),
            "factor_status": rate_context_status,
            "source_series_ids": rate_source_ids,
            "source_snapshot_ids": rate_snapshot_ids,
            "availability_rules": {
                "monthly_rate_spreads": "matched monthly averages available after month plus one calendar month plus 15 days",
                "daily_two_year_yield": "exact common UTC business date plus one day",
                "inflation_yoy": "common CPI/HICP month plus one calendar month plus 15 days",
                "quarterly_real_gdp": "common quarter end plus 45 days",
            },
            "lineage": "FRED and ECB official source series; related macro inputs are not independent confirmations",
            "forecast_weight": 0.0,
        }
        sources["fred_context"] = {
            "status": fred_status,
            "retrieved_at_utc": fred_context.get("retrieved_at_utc"),
            "cache_ttl_seconds": fred_context.get("cache_ttl_seconds", 21600),
            "source_series_ids": persisted_series_ids,
            "source_snapshot_ids": persisted_snapshot_ids,
        }
    except Exception as exc:
        sources["fred_context"] = {
            "status": "unavailable",
            "reason": type(exc).__name__,
        }
        sources["fred_dtwexbgs"] = {
            "status": "unavailable", "reason": type(exc).__name__
        }
        sources["fred_macro_differentials"] = {
            "status": "unavailable",
            "reason": type(exc).__name__,
            "factor_status": {},
            "source_series_ids": {},
            "source_snapshot_ids": {},
            "availability_rules": {},
            "lineage": "FRED and ECB source lineage unavailable because context construction failed",
            "forecast_weight": 0.0,
        }

    if not pieces:
        return pd.DataFrame(), {"status": "unavailable", "sources": sources}
    return pd.concat(pieces, axis=1).sort_index(), {
        "status": "available", "sources": sources,
    }


def fetch_reference_context() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reuse successfully retrieved slow reference series between hourly model refreshes."""
    global _REFERENCE_CONTEXT_CACHE
    with _REFERENCE_CONTEXT_CACHE_LOCK:
        now = time.monotonic()
        cached = _REFERENCE_CONTEXT_CACHE
        if cached is not None:
            fetched_at, reference, metadata = cached
            age = max(0.0, now - fetched_at)
            if age < REFERENCE_CONTEXT_CACHE_TTL_SECONDS:
                return reference.copy(deep=True), {
                    **metadata,
                    "cache": {
                        "status": "hit",
                        "age_seconds": round(age, 2),
                        "ttl_seconds": REFERENCE_CONTEXT_CACHE_TTL_SECONDS,
                    },
                }
        reference, metadata = _fetch_reference_context_uncached()
        if not reference.empty:
            _REFERENCE_CONTEXT_CACHE = (
                time.monotonic(), reference.copy(deep=True), dict(metadata)
            )
        return reference.copy(deep=True), {
            **metadata,
            "cache": {
                "status": "refreshed" if not reference.empty else "not_cached",
                "age_seconds": 0.0,
                "ttl_seconds": REFERENCE_CONTEXT_CACHE_TTL_SECONDS,
            },
        }


def fetch_currency_inputs(
    timeframe: str, *, cancel_event: Event | None = None,
    candles: pd.DataFrame | None = None,
    include_slow_reference_context_for_research: bool = False,
) -> tuple[dict[str, pd.Series], dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Fetch cross-pairs with a bounded wait and retain archived observations on provider delays."""
    tf = timeframe.strip().upper()
    if tf not in INTERVALS:
        raise ValueError("currency_timeframe_unsupported")
    if cancel_event is not None and cancel_event.is_set():
        raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")
    pipeline_started = time.perf_counter()
    stage_timings_ms: dict[str, float] = {}
    histories: dict[str, pd.Series] = {}
    pair_metadata: dict[str, Any] = {}
    errors: dict[str, str] = {}
    pairs = (*EUR_PAIRS, *USD_PAIRS)
    pair_fetch_started = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=min(5, len(pairs)), thread_name_prefix="currency-pair")
    expected_latest_timestamp = (
        pd.Timestamp(candles.index[-1])
        if candles is not None and len(getattr(candles, "index", [])) else None
    )
    futures = {
        pool.submit(
            fetch_pair_history,
            pair,
            tf,
            expected_latest_timestamp=expected_latest_timestamp,
        ): pair
        for pair in pairs
    }
    done, pending = wait(futures, timeout=CURRENCY_PAIR_FETCH_TIMEOUT_SECONDS)
    for future in done:
        pair = futures[future]
        try:
            histories[pair], pair_metadata[pair] = future.result()
        except Exception as exc:
            errors[pair] = f"{type(exc).__name__}:{str(exc)[:120]}"
    for future in pending:
        pair = futures[future]
        errors[pair] = f"pair_fetch_timeout_after_{CURRENCY_PAIR_FETCH_TIMEOUT_SECONDS}_seconds"
        future.cancel()
    pool.shutdown(wait=False, cancel_futures=True)
    stage_timings_ms["pair_fetch_wait"] = round((time.perf_counter() - pair_fetch_started) * 1000, 2)
    if cancel_event is not None and cancel_event.is_set():
        raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")

    from .currency_store import load_currency_histories, merge_currency_histories, persist_currency_histories
    archive_write_started = time.perf_counter()
    try:
        archive_write = persist_currency_histories(histories, pair_metadata, tf)
    except Exception as exc:
        archive_write = {"status": "degraded", "error": type(exc).__name__}
    stage_timings_ms["archive_write"] = round((time.perf_counter() - archive_write_started) * 1000, 2)
    archive_read_started = time.perf_counter()
    archive_pairs, archive_need = _select_archive_backfill_pairs(
        histories,
        pairs,
        tf,
        pd.DatetimeIndex(candles.index) if candles is not None else None,
        minimum_aligned_returns=CURRENCY_MIN_PAIR_HISTORY_BARS,
    )
    if archive_pairs:
        try:
            archived, archive_read = load_currency_histories(
                archive_pairs, tf,
                start_at=getattr(candles, "index", pd.DatetimeIndex([])).min()
                if len(getattr(candles, "index", [])) else None,
                end_at=getattr(candles, "index", pd.DatetimeIndex([])).max()
                if len(getattr(candles, "index", [])) else None,
                max_rows_per_pair=max(1000, len(candles) + 100) if candles is not None else 3000,
                preferred_provider_families={
                    pair: str(meta["provider_family"])
                    for pair, meta in pair_metadata.items()
                    if meta.get("provider_family")
                },
            )
        except Exception as exc:
            archived, archive_read = {}, {"status": "degraded", "error": type(exc).__name__}
    else:
        archived = {}
        archive_read = {
            "status": "not_required",
            "reason": "live_provider_histories_cover_exact_primary_origin",
            "requested_pairs": [],
            "selected_provider_family_by_pair": {},
        }
    archive_read["requested_pairs"] = list(archive_pairs)
    archive_read["backfill_selection"] = archive_need
    archive_read["potential_pairs"] = list(pairs)
    stage_timings_ms["archive_read"] = round((time.perf_counter() - archive_read_started) * 1000, 2)
    merge_started = time.perf_counter()
    histories = merge_currency_histories(histories, archived)
    stage_timings_ms["archive_merge"] = round((time.perf_counter() - merge_started) * 1000, 2)
    synthetic_close_metadata: dict[str, Any] = {
        "status": "unavailable",
        "model_eligible": False,
    }
    synthetic_close_started = time.perf_counter()
    try:
        # This is a close-only diagnostic product. It never fabricates OHLC
        # or bid/ask and is not injected into the existing currency-strength
        # feature matrix or the main V6 forecast.
        from .synthetic_close import (
            build_synthetic_close_routes,
            persist_new_synthetic_close_rows,
        )
        close_routes, synthetic_close_metadata = build_synthetic_close_routes(
            histories,
            pair_metadata,
            timeframe=tf,
            direct_candles=candles,
        )
        if close_routes:
            synthetic_close_metadata["archive_write"] = persist_new_synthetic_close_rows(
                close_routes, tf
            )
        else:
            synthetic_close_metadata["archive_write"] = {"status": "no_routes"}
        synthetic_close_metadata["status"] = (
            "available" if close_routes else "warming"
        )
        synthetic_close_metadata["forecast_input_enabled"] = False
    except Exception as exc:
        synthetic_close_metadata = {
            "status": "degraded",
            "error": f"{type(exc).__name__}:{str(exc)[:160]}",
            "model_eligible": False,
            "forecast_input_enabled": False,
        }
    stage_timings_ms["synthetic_close_reconstruction"] = round(
        (time.perf_counter() - synthetic_close_started) * 1000, 2
    )
    if cancel_event is not None and cancel_event.is_set():
        raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")
    reference_started = time.perf_counter()
    if include_slow_reference_context_for_research:
        reference, reference_metadata = fetch_reference_context()
    else:
        # Current-retrieved FRED/ECB series are not historical point-in-time
        # vintages. They remain visible in Macro Context, but cannot be used as
        # historical currency-model predictors until ALFRED/ECB release-vintage
        # snapshots are reconstructed as-of each training origin.
        reference = pd.DataFrame()
        reference_metadata = {
            "status": "excluded_from_default_currency_model",
            "model_features_enabled": False,
            "reason": "current_vintage_slow_macro_values_are_not_point_in_time_reconstructed",
            "required_for_promotion": "historical_release_vintages_with_available_at_for_each_training_origin",
            "separate_macro_context_remains_available": True,
        }
    stage_timings_ms["reference_context"] = round((time.perf_counter() - reference_started) * 1000, 2)
    stage_timings_ms["total_collection_and_processing"] = round((time.perf_counter() - pipeline_started) * 1000, 2)
    return histories, {
        "requested_pairs": list(pairs),
        "pair_metadata": pair_metadata,
        "pair_errors": errors,
        "successful_pairs": sorted(histories),
        "live_pairs": sorted(pair_metadata),
        "source_independence_status": "not_assumed",
        "source_independence_note": "Cross-pair prices are correlated market observations, not independent confirmations.",
        "slow_reference_context_policy": reference_metadata,
        "synthetic_close_reconstruction": synthetic_close_metadata,
        "pair_fetch_timeout_seconds": CURRENCY_PAIR_FETCH_TIMEOUT_SECONDS,
        "pair_fetch_concurrency": min(5, len(pairs)),
        "stage_timings_ms": stage_timings_ms,
        "persistent_history": {
            "write": archive_write, "read": archive_read,
            "archive_augmented_pairs": sorted(set(archived) - set(pair_metadata)),
        },
    }, reference, reference_metadata


def _robust_cross_section(matrix: pd.DataFrame, minimum: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    values = matrix.to_numpy(dtype=float)
    finite = np.isfinite(values)
    counts = finite.sum(axis=1)
    valid = counts >= int(minimum)

    # Work only on rows that meet the basket-coverage requirement. Besides
    # avoiding NumPy's all-NaN RuntimeWarnings, this preserves the intended
    # missing-data contract: insufficient rows remain NaN and never enter
    # cross-sectional statistics.
    means = np.full(len(matrix), np.nan, dtype=float)
    dispersion = np.full(len(matrix), np.nan, dtype=float)
    breadth = np.full(len(matrix), np.nan, dtype=float)
    for row_index in np.flatnonzero(valid):
        row = values[row_index, finite[row_index]]
        median = float(np.median(row))
        mad = float(np.median(np.abs(row - median)))
        clipped = np.clip(row, median - 3.0 * max(mad, 1e-12),
                          median + 3.0 * max(mad, 1e-12))
        means[row_index] = float(np.mean(clipped))
        dispersion[row_index] = float(np.std(row))
        breadth[row_index] = float(np.mean(row > 0.0))

    return (
        pd.Series(means, index=matrix.index),
        pd.Series(dispersion, index=matrix.index),
        pd.Series(breadth, index=matrix.index),
    )


def _slope(values: pd.Series, window: int) -> pd.Series:
    weights = np.arange(window, dtype=float)
    weights -= weights.mean()
    denominator = float(weights @ weights)
    return values.rolling(window, min_periods=window).apply(
        lambda row: float(np.dot(row, weights) / denominator), raw=True
    )


def _merge_slow_context(
    features: pd.DataFrame, reference: pd.DataFrame, index: pd.DatetimeIndex
) -> pd.DataFrame:
    if reference is None or reference.empty:
        return features
    # Build the slow-context block off-frame and concatenate once. Repeated
    # column insertion fragmented the feature frame and caused avoidable
    # copies during the subsequent rolling-feature and model-matrix stages.
    additions: dict[str, np.ndarray] = {}
    for column in reference.columns:
        series = pd.to_numeric(reference[column], errors="coerce").dropna().sort_index()
        if series.empty:
            continue
        # Values become visible only after their conservative publication lag.
        joined = series.reindex(index, method="ffill")
        stamps = pd.Series(series.index, index=series.index).reindex(index, method="ffill")
        age_days = (pd.Series(index, index=index) - stamps).dt.total_seconds() / 86400.0
        if "real_gdp" in column:
            maximum_age_days = 150.0
        elif "2y_yield" in column:
            maximum_age_days = 10.0
        else:
            maximum_age_days = (
                75.0 if column.startswith("fred_us_minus_euro_") else 10.0
            )
        joined = joined.where(age_days <= maximum_age_days)
        if joined.notna().sum() >= 80:
            additions[column] = joined.to_numpy(dtype=float)
            additions[f"{column}_age_days"] = age_days.where(
                age_days <= maximum_age_days
            ).to_numpy(dtype=float)
    if not additions:
        return features
    return pd.concat(
        [features, pd.DataFrame(additions, index=index)],
        axis=1,
        copy=False,
    )



def _fractional_difference_weights(
    order: float,
    *,
    threshold: float = 1e-4,
    max_window: int = 500,
) -> np.ndarray:
    """Generate fixed-width binomial weights for fractional differencing.

    The differencing order and truncation rule must be fixed before a
    historical validation fold is evaluated. This helper does not estimate
    the order from the full sample.
    """
    d = float(order)
    if not np.isfinite(d) or not 0.0 < d <= 1.0:
        raise ValueError("fractional_difference_order_must_be_in_(0,1]")
    if not np.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError("fractional_difference_threshold_must_be_in_(0,1)")
    if int(max_window) < 2:
        raise ValueError("fractional_difference_max_window_too_short")
    weights = [1.0]
    for k in range(1, int(max_window)):
        next_weight = -weights[-1] * (d - k + 1.0) / k
        if abs(next_weight) < threshold:
            break
        weights.append(float(next_weight))
    return np.asarray(weights, dtype=float)


def _fractional_difference_fixed_width(
    series: pd.Series,
    order: float,
    *,
    threshold: float = 1e-4,
    max_window: int = 500,
) -> tuple[pd.Series, dict[str, Any]]:
    """Causal fixed-width fractional differentiation of a chronological series.

    Each output uses only the current and preceding observations. The first
    complete value appears after the full truncated weight window is present.
    Missing inputs invalidate only windows that contain them.
    """
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    weights = _fractional_difference_weights(
        order, threshold=threshold, max_window=max_window
    )
    width = len(weights)
    output = np.full(len(values), np.nan, dtype=float)
    reversed_weights = weights[::-1]
    for end in range(width - 1, len(values)):
        window = values[end - width + 1:end + 1]
        if np.isfinite(window).all():
            output[end] = float(np.dot(window, reversed_weights))
    result = pd.Series(output, index=series.index, name=series.name)
    first_valid = result.first_valid_index()
    return result, {
        "order": float(order),
        "weight_threshold": float(threshold),
        "weight_count": int(width),
        "max_window": int(max_window),
        "truncated": bool(width < int(max_window)),
        "first_valid_timestamp": (
            pd.Timestamp(first_valid).isoformat() if first_valid is not None else None
        ),
        "causal": True,
        "uses_future_observations": False,
    }

def build_currency_features(
    candles: pd.DataFrame,
    histories: dict[str, pd.Series],
    reference_context: pd.DataFrame | None = None,
    timeframe: str = "H1",
    *,
    include_fractional_features: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create timestamp-exact currency strength features; never forward-fill crosses.

    AFML fixed-width fractional price features are an opt-in research challenger
    and remain excluded from the default Forecast Arena feature set.
    """
    if not isinstance(candles.index, pd.DatetimeIndex) or candles.index.has_duplicates:
        raise CurrencyIntelligenceError("eurusd_timestamps_must_be_unique_datetime_index")
    if "close" not in candles:
        raise CurrencyIntelligenceError("eurusd_close_missing")
    frame = candles.sort_index().copy()
    index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True))
    close = pd.to_numeric(frame["close"], errors="coerce")
    close.index = index
    close = close.where(np.isfinite(close) & (close > 0))
    if close.notna().sum() < 400:
        raise CurrencyIntelligenceError("eurusd_history_below_400")

    pair_returns = pd.DataFrame(index=index)
    for pair, series in histories.items():
        if pair not in PAIR_SIGN:
            continue
        # Preserve missing intervals: only exact one-bar pair returns may
        # enter a one-bar-aligned currency-strength observation.
        clean_returns = _strict_one_bar_log_returns(series, timeframe)
        # Exact timestamp reindex: no synthetic values and no cross-pair future fill.
        pair_returns[pair] = clean_returns.reindex(index) * PAIR_SIGN[pair]

    eur_available = [pair for pair in EUR_PAIRS if pair in pair_returns]
    usd_available = [pair for pair in USD_PAIRS if pair in pair_returns]
    features = pd.DataFrame(index=index)
    features = _merge_slow_context(features, reference_context, index)
    eur_intraday = usd_intraday = pd.Series(np.nan, index=index)
    eur_dispersion = usd_dispersion = pd.Series(np.nan, index=index)
    eur_intraday_breadth = usd_intraday_breadth = pd.Series(np.nan, index=index)
    # Retain slow official-series counts for diagnostics only. These are not
    # substituted into intraday currency-strength returns or breadth.
    eur_official = features.get("ecb_eur_strength_return", pd.Series(np.nan, index=index))
    usd_official = features.get("ecb_usd_strength_return", pd.Series(np.nan, index=index))
    if len(eur_available) >= 2:
        eur_intraday, eur_dispersion, eur_intraday_breadth = _robust_cross_section(
            pair_returns[eur_available], 2
        )
    if len(usd_available) >= 3:
        usd_intraday, usd_dispersion, usd_intraday_breadth = _robust_cross_section(
            pair_returns[usd_available], 3
        )
    # Intraday currency strength must remain frequency-consistent. Do not
    # substitute slow official daily returns into a missing intraday leg: that
    # can manufacture a mixed-frequency relative return and make missing pair
    # coverage look like a valid short-horizon signal. Official series remain
    # separate, explicitly named slow-context features in the feature frame.
    eur_return = eur_intraday
    usd_return = usd_intraday
    relative_return = eur_intraday - usd_intraday
    aligned_count = int(relative_return.notna().sum())
    if aligned_count < 400:
        pair_overlap = {
            pair: int(pair_returns[pair].notna().sum())
            for pair in pair_returns.columns
        }
        diagnostics = {
            "required_aligned_observations": 400,
            "aligned_relative_observations": aligned_count,
            "eur_intraday_observations": int(eur_intraday.notna().sum()),
            "usd_intraday_observations": int(usd_intraday.notna().sum()),
            "eur_official_observations": int(eur_official.notna().sum()),
            "usd_official_observations": int(usd_official.notna().sum()),
            "eur_pairs_available": eur_available,
            "usd_pairs_available": usd_available,
            "pair_overlap_observations": pair_overlap,
            "candle_observations": int(close.notna().sum()),
            "timeframe": timeframe.upper(),
            "candle_start": index.min().isoformat() if len(index) else None,
            "candle_end": index.max().isoformat() if len(index) else None,
        }
        logger.warning(
            "Currency feature coverage insufficient: %s",
            diagnostics,
        )
        raise CurrencyIntelligenceError(
            "insufficient_aligned_currency_strength_history:"
            + str(diagnostics)
        )
    # Breadth and dispersion are intraday basket statistics. Missing basket
    # coverage remains NaN here so the downstream missingness flags can preserve
    # the distinction between "no data" and "zero dispersion".
    eur_breadth = eur_intraday_breadth
    usd_breadth = usd_intraday_breadth
    features["eur_pair_coverage"] = pair_returns[eur_available].notna().sum(axis=1) if eur_available else 0
    features["usd_pair_coverage"] = pair_returns[usd_available].notna().sum(axis=1) if usd_available else 0
    features["eur_strength_return"] = eur_return
    features["usd_strength_return"] = usd_return
    features["relative_strength_return"] = relative_return
    features["eur_strength_index"] = features.get(
        "ecb_eur_strength_index", eur_return.fillna(0.0).cumsum()
    )
    features["usd_strength_index"] = features.get(
        "ecb_usd_strength_index", usd_return.fillna(0.0).cumsum()
    )
    features["relative_strength_index"] = features.get(
        "ecb_relative_strength_index", relative_return.fillna(0.0).cumsum()
    )
    features["eur_breadth"] = eur_breadth
    features["usd_breadth"] = usd_breadth
    features["eur_dispersion"] = eur_dispersion
    features["usd_dispersion"] = usd_dispersion

    bars_per_day = {"M15": 96, "H1": 24, "H4": 6, "D1": 1}.get(timeframe.upper(), 24)
    intraday_valid = (
        (features["eur_pair_coverage"] >= 2)
        & (features["usd_pair_coverage"] >= 3)
    )
    for window in (1, 3, 6, 12, 24, 48, 72):
        valid_window = (
            intraday_valid.rolling(window, min_periods=window).sum() >= window
        )
        for currency, series in (
            ("eur", eur_return), ("usd", usd_return), ("relative", relative_return)
        ):
            intraday_momentum = series.rolling(window, min_periods=window).sum().where(valid_window)
            days = min(20, max(1, int(np.ceil(window / bars_per_day))))
            official_column = f"ecb_{currency}_momentum_{days}d"
            official_momentum = features.get(official_column, pd.Series(np.nan, index=index))
            features[f"{currency}_momentum_{window}"] = intraday_momentum.combine_first(official_momentum)
    for window in (24, 72):
        valid_window = (
            intraday_valid.rolling(window, min_periods=window).sum() >= window
        )
        rolling_std = relative_return.rolling(window, min_periods=window).std(ddof=1)
        features[f"relative_zscore_{window}"] = (
            relative_return.rolling(window, min_periods=window).sum()
            / (rolling_std * sqrt(window)).replace(0, np.nan)
        ).where(valid_window)
        features[f"relative_slope_{window}"] = _slope(
            features["relative_strength_index"], window
        )
        features[f"relative_volatility_{window}"] = (rolling_std * sqrt(window)).where(valid_window)

    log_price = np.log(close)
    price_return = log_price.diff()
    features["eurusd_log_return_1"] = price_return
    for window in (3, 6, 12, 24, 48, 72):
        features[f"eurusd_momentum_{window}"] = price_return.rolling(
            window, min_periods=window
        ).sum()
    for window in (12, 24, 72):
        features[f"eurusd_volatility_{window}"] = price_return.rolling(
            window, min_periods=window
        ).std(ddof=1) * sqrt(window)

    fractional_diagnostics: dict[str, Any] = {
        "status": "not_enabled",
        "method": "afml_fixed_width_fractional_differentiation",
        "orders": [],
        "affects_default_arena_forecast": False,
    }
    if include_fractional_features:
        fractional_orders = (0.4, 0.6)
        fractional_metadata = []
        for order in fractional_orders:
            transformed, details = _fractional_difference_fixed_width(
                log_price,
                order,
                threshold=1e-4,
                max_window=500,
            )
            column = f"eurusd_log_price_fracdiff_d{int(order * 10):02d}"
            features[column] = transformed
            fractional_metadata.append(details)
            details["feature"] = column
        fractional_diagnostics = {
            "status": "available",
            "method": "afml_fixed_width_fractional_differentiation",
            "orders": list(fractional_orders),
            "features": fractional_metadata,
            "weight_threshold": 1e-4,
            "max_window": 500,
            "order_selection": "pre_specified_research_grid_not_selected_using_full_sample",
            "causal": True,
            "uses_future_observations": False,
            "affects_default_arena_forecast": False,
        }

    # Preserve official slow context and its age; it is never treated as intraday data.
    # Expired monthly rate spreads must remain missing until the common
    # optional-feature handling below adds an explicit missingness flag.
    official_columns = [
        column for column in features.columns
        if (column.startswith("ecb_") or column.startswith("fred_"))
        and not column.startswith("fred_us_minus_euro_")
    ]
    if official_columns:
        features.loc[:, official_columns] = features[official_columns].fillna(0.0)
    features = features.replace([np.inf, -np.inf], np.nan)
    required = [
        "eur_strength_return", "usd_strength_return", "relative_strength_return",
        "eur_pair_coverage", "usd_pair_coverage", "eur_breadth", "usd_breadth",
        "relative_momentum_72", "eurusd_momentum_72", "eurusd_volatility_72",
    ]
    latest_required_missing = [
        column for column in required
        if column not in features or pd.isna(features[column].iloc[-1])
    ] if len(features) else list(required)
    latest_required_values = {
        column: (
            None if column not in features or pd.isna(features[column].iloc[-1])
            else float(features[column].iloc[-1])
        )
        for column in required
    } if len(features) else {}
    latest_pair_coverage = {
        "eur": int(features["eur_pair_coverage"].iloc[-1]) if len(features) and "eur_pair_coverage" in features else 0,
        "usd": int(features["usd_pair_coverage"].iloc[-1]) if len(features) and "usd_pair_coverage" in features else 0,
    }
    features = features.dropna(subset=required)
    # Optional diagnostic features can be undefined in quiet markets. Preserve
    # a missingness flag and use a neutral value rather than discarding the latest bar.
    optional_columns = [column for column in features.columns if column not in required]
    missing_flags = {
        f"{column}_missing": features[column].isna().to_numpy(dtype=float)
        for column in optional_columns if features[column].isna().any()
    }
    if missing_flags:
        features = pd.concat(
            [features, pd.DataFrame(missing_flags, index=features.index)],
            axis=1,
            copy=False,
        )
    if optional_columns:
        features = features.fillna(value={column: 0.0 for column in optional_columns})
    features = features.replace([np.inf, -np.inf], 0.0).copy()
    if features.empty or features.index[-1] != index[-1]:
        diagnostic = {
            "candle_latest_timestamp": index[-1].isoformat() if len(index) else None,
            "last_valid_feature_timestamp": features.index[-1].isoformat() if len(features) else None,
            "latest_required_missing": latest_required_missing,
            "latest_required_values": latest_required_values,
            "latest_pair_coverage": latest_pair_coverage,
            "required_feature_count": len(required),
            "retained_feature_rows": int(len(features)),
        }
        logger.warning(
            "Latest currency feature row is not synchronized: %s",
            diagnostic,
        )
        raise CurrencyIntelligenceError(
            "latest_currency_features_not_synchronized:" + str(diagnostic)
        )
    latest = features.iloc[-1]
    latest_summary = {
        "eur_strength_momentum_24": float(latest["eur_momentum_24"]),
        "usd_strength_momentum_24": float(latest["usd_momentum_24"]),
        "relative_strength_momentum_24": float(latest["relative_momentum_24"]),
        "relative_strength_momentum_72": float(latest["relative_momentum_72"]),
        "eur_breadth": float(latest["eur_breadth"]),
        "usd_breadth": float(latest["usd_breadth"]),
        "eur_pair_coverage": int(latest["eur_pair_coverage"]),
        "usd_pair_coverage": int(latest["usd_pair_coverage"]),
        "observed_at": features.index[-1].isoformat(),
    }
    metadata = {
        "eur_pairs_used": eur_available,
        "usd_pairs_used": usd_available,
        "official_daily_context_fallback": False,
        "slow_reference_context_available": bool(reference_context is not None and not reference_context.empty),
        "slow_reference_used_as_intraday_strength_fallback": False,
        "pair_count": len(eur_available) + len(usd_available),
        "latest": latest_summary,
        "features": list(features.columns),
        "feature_timestamp_policy": "exact_completed_bar_alignment_no_forward_fill_for_crosses",
        "fractional_differentiation": fractional_diagnostics,
    }
    return features, metadata


def _model_factories(seed: int = 2026) -> dict[str, Any]:
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge

    return {
        "regularized_linear": lambda: make_pipeline(
            StandardScaler(), Ridge(alpha=12.0)
        ),
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=60, max_depth=6, min_samples_leaf=10,
            max_features=0.85, random_state=seed, n_jobs=1,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            learning_rate=0.04, max_iter=50, max_leaf_nodes=7,
            min_samples_leaf=20, l2_regularization=3.0,
            random_state=seed,
        ),
    }


def _fit_predict(model: Any, x_train: np.ndarray, y_train: np.ndarray,
                 x_test: np.ndarray) -> np.ndarray:
    model.fit(x_train, y_train)
    prediction = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
    if not np.all(np.isfinite(prediction)):
        raise CurrencyIntelligenceError("currency_model_nonfinite_prediction")
    return prediction



def _latest_aligned_pair_source_observations(
    histories: dict[str, pd.Series],
    origin_timestamp: Any,
    pair_metadata: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Capture compact, exact-origin cross-rate observations for the Arena.

    Only pair observations whose timestamp exactly matches the primary
    completed-candle origin are retained. The histories may merge live and
    archived observations, so the provider label explicitly avoids claiming
    per-observation upstream independence.
    """
    target = pd.Timestamp(origin_timestamp)
    if target.tzinfo is None:
        target = target.tz_localize("UTC")
    else:
        target = target.tz_convert("UTC")
    meta_by_pair = pair_metadata or {}
    observations: dict[str, list[dict[str, Any]]] = {}
    providers: dict[str, str] = {}
    for pair, original in histories.items():
        if not isinstance(original, pd.Series) or original.empty:
            continue
        series = pd.to_numeric(original, errors="coerce").copy()
        series.index = pd.DatetimeIndex(pd.to_datetime(series.index, utc=True, errors="coerce"))
        series = series[~series.index.duplicated(keep="last")].sort_index()
        if target not in series.index:
            continue
        value = float(series.loc[target])
        if not np.isfinite(value) or value <= 0:
            continue
        series_id = f"FX:{str(pair).upper()}:latest_aligned_completed_bar"
        observations[series_id] = [{
            "observed_at": target.isoformat(),
            "value": value,
        }]
        metadata = meta_by_pair.get(pair) or {}
        live_provider = str(metadata.get("provider") or "unknown")
        providers[series_id] = (
            f"{live_provider}; merged_live_and_archived_history; "
            "per_observation_upstream_lineage_unverified"
        )
    return observations, providers

def _exact_horizon_log_return_targets(
    close: pd.Series,
    horizon_bars: int,
    timeframe: str,
) -> tuple[pd.Series, pd.Series]:
    """Create H-candle labels with the exact Hth subsequent candle as endpoint.

    The model horizon is defined in observed completed bars, not wall-clock
    hours. This is essential for FX, where weekends and market holidays create
    legitimate timestamp gaps. Invalid/missing prices are never compressed
    into adjacent observations: the original candle index is retained, and a
    label is available only when both the origin and its exact Hth subsequent
    candle have valid closes.
    """
    tf = str(timeframe).strip().upper()
    horizon = int(horizon_bars)
    if tf not in INTERVAL_SECONDS or horizon < 1:
        raise ValueError("bar_horizon_target_configuration_invalid")
    clean = pd.to_numeric(close, errors="coerce").copy()
    clean.index = pd.DatetimeIndex(pd.to_datetime(clean.index, utc=True, errors="coerce"))
    clean = clean[~clean.index.isna()]
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()
    clean = clean.where(np.isfinite(clean) & (clean > 0))
    endpoints = pd.Series(pd.NaT, index=clean.index, dtype="datetime64[ns, UTC]", name="target_endpoint")
    targets = pd.Series(np.nan, index=clean.index, dtype=float)
    if len(clean) > horizon:
        origins = clean.index[:-horizon]
        target_times = clean.index[horizon:]
        endpoints.loc[origins] = target_times
        origin_prices = clean.iloc[:-horizon].to_numpy(dtype=float)
        future_prices = clean.iloc[horizon:].to_numpy(dtype=float)
        valid = (
            np.isfinite(origin_prices) & (origin_prices > 0)
            & np.isfinite(future_prices) & (future_prices > 0)
        )
        values = np.full(len(origins), np.nan, dtype=float)
        values[valid] = np.log(future_prices[valid]) - np.log(origin_prices[valid])
        targets.loc[origins] = values
    targets.name = f"log_return_{horizon}_{tf}_exact_completed_bars"
    return targets, endpoints



def _build_predictive_distribution(
    expected_log_return: float,
    residuals: list[float] | np.ndarray,
    historical_targets: np.ndarray | pd.Series,
    *,
    minimum_empirical_residuals: int = MIN_EMPIRICAL_PREDICTIVE_RESIDUALS,
) -> dict[str, Any]:
    """Build forecast uncertainty without overfitting tiny OOS residual samples.

    Empirical 5/25/50/75/95% residual quantiles require a substantial number
    of chronological out-of-sample residuals. With fewer observations, use
    horizon-matched historical target volatility and disclose that this is a
    parametric fallback, not calibrated coverage.
    """
    residual_array = np.asarray(residuals, dtype=float).reshape(-1)
    residual_array = residual_array[np.isfinite(residual_array)]
    targets = np.asarray(historical_targets, dtype=float).reshape(-1)
    targets = targets[np.isfinite(targets)]
    minimum = max(30, int(minimum_empirical_residuals))

    if len(residual_array) >= minimum:
        q05, q25, q50, q75, q95 = np.quantile(
            residual_array, [0.05, 0.25, 0.50, 0.75, 0.95]
        )
        probability_up = float(np.mean(float(expected_log_return) + residual_array > 0.0))
        variance = float(max(np.var(residual_array, ddof=1), 1e-10))
        method = "chronological_out_of_sample_empirical_residual_quantiles"
    else:
        sigma = max(float(np.std(targets, ddof=1)) if len(targets) > 1 else 0.0, 1e-5)
        q05, q25, q50, q75, q95 = (
            -1.6448536 * sigma,
            -0.6744898 * sigma,
            0.0,
            0.6744898 * sigma,
            1.6448536 * sigma,
        )
        probability_up = float(
            0.5 * (1.0 + erf(float(expected_log_return) / (sigma * sqrt(2.0))))
        )
        variance = float(max(sigma ** 2, 1e-10))
        method = "conservative_historical_target_volatility_fallback"

    return {
        "q05": float(q05),
        "q25": float(q25),
        "q50": float(q50),
        "q75": float(q75),
        "q95": float(q95),
        "probability_up": float(np.clip(probability_up, 0.001, 0.999)),
        "variance": variance,
        "method": method,
        "residual_count": int(len(residual_array)),
        "minimum_empirical_residuals": minimum,
        "empirical_residual_distribution_used": method == "chronological_out_of_sample_empirical_residual_quantiles",
        "calibrated": False,
    }


def fit_currency_derived_forecast(
    candles: pd.DataFrame,
    horizon_bars: int = 72,
    timeframe: str = "H1",
    cancel_event: Event | None = None,
    include_fractional_features: bool = False,
    include_rate_spread_ablation: bool = False,
    include_unverified_slow_context_for_research: bool = False,
) -> dict[str, Any]:
    """Fit a bounded, leakage-safe ensemble and validate it against a zero-return baseline."""
    tf = timeframe.strip().upper()
    if tf not in INTERVALS or int(horizon_bars) < 1 or int(horizon_bars) > 240:
        return {"status": "unavailable", "reason": "unsupported_currency_model_horizon",
                "diagnostics": {}}
    stage_timings_ms: dict[str, float] = {}
    model_started = time.perf_counter()
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")
        collection_started = time.perf_counter()
        histories, source_meta, reference, reference_meta = fetch_currency_inputs(
            tf,
            cancel_event=cancel_event,
            candles=candles,
            include_slow_reference_context_for_research=include_unverified_slow_context_for_research,
        )
        stage_timings_ms["collection_and_archive"] = round((time.perf_counter() - collection_started) * 1000, 2)
        if cancel_event is not None and cancel_event.is_set():
            raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")
        model_reference = (
            reference
            if include_unverified_slow_context_for_research
            else pd.DataFrame()
        )
        feature_started = time.perf_counter()
        features, feature_meta = build_currency_features(
            candles, histories, model_reference, timeframe=tf,
            include_fractional_features=include_fractional_features,
        )
        baseline_features = None
        if include_fractional_features:
            baseline_features, _baseline_feature_meta = build_currency_features(
                candles, histories, model_reference, timeframe=tf,
                include_fractional_features=False,
            )
            if not features.index.equals(baseline_features.index):
                raise CurrencyIntelligenceError(
                    "fractional_ablation_feature_origins_not_aligned"
                )

        rate_baseline_features = None
        rate_feature_columns = [
            "fred_us_minus_euro_10y_yield_spread",
            "fred_us_minus_euro_3m_rate_spread",
            "fred_us_minus_euro_2y_yield_spread",
            "fred_us_minus_euro_overnight_rate_proxy_spread",
        ]
        available_rate_columns = [
            column for column in rate_feature_columns
            if column in features.columns
        ]
        if include_rate_spread_ablation and available_rate_columns:
            reference_without_rates = (
                model_reference.drop(
                    columns=available_rate_columns, errors="ignore"
                )
                if model_reference is not None else model_reference
            )
            rate_baseline_features, _rate_baseline_meta = build_currency_features(
                candles, histories, reference_without_rates, timeframe=tf,
                include_fractional_features=include_fractional_features,
            )
            if not features.index.equals(rate_baseline_features.index):
                raise CurrencyIntelligenceError(
                    "rate_spread_ablation_feature_origins_not_aligned"
                )
        stage_timings_ms["feature_engineering"] = round((time.perf_counter() - feature_started) * 1000, 2)
        close = pd.to_numeric(candles.sort_index()["close"], errors="coerce")
        close.index = pd.DatetimeIndex(pd.to_datetime(close.index, utc=True))
        close = close.where(np.isfinite(close) & (close > 0))
        horizon = int(horizon_bars)
        target, target_endpoints = _exact_horizon_log_return_targets(close, horizon, tf)
        if not features.index.isin(target.index).all():
            raise CurrencyIntelligenceError("currency_feature_price_index_mismatch")
        target = target.reindex(features.index)
        target_endpoints = target_endpoints.reindex(features.index)
        x_all = features.to_numpy(dtype=float)
        x_baseline_all = (
            baseline_features.to_numpy(dtype=float)
            if baseline_features is not None else None
        )
        x_rate_baseline_all = (
            rate_baseline_features.to_numpy(dtype=float)
            if rate_baseline_features is not None else None
        )
        y_all = target.to_numpy(dtype=float)
        origin_times = pd.DatetimeIndex(features.index)
        endpoint_times = pd.DatetimeIndex(target_endpoints)
        matured = np.isfinite(y_all) & ~endpoint_times.isna() & (endpoint_times <= close.index[-1])
        x_train_all = x_all[matured]
        y_train_all = y_all[matured]
        if len(y_train_all) < 220:
            raise CurrencyIntelligenceError(
                f"currency_model_insufficient_matured_samples:{len(y_train_all)}_need_220"
            )

        factories = _model_factories()
        model_names = list(factories)
        # Chronological, non-overlapping origins. Each validation row is
        # predicted using only training labels whose target endpoint is before
        # that origin. The origin's own target is used only for scoring.
        validation_predictions: dict[str, list[float]] = {name: [] for name in model_names}
        baseline_validation_predictions: dict[str, list[float]] = {
            name: [] for name in model_names
        }
        rate_baseline_validation_predictions: dict[str, list[float]] = {
            name: [] for name in model_names
        }
        validation_actual: list[float] = []
        validation_origins: list[str] = []
        n_rows = len(features)
        # Select validation origins only from rows with fully matured H-bar
        # outcomes. Sampling through n_rows included the final, necessarily
        # unlabelled rows, silently wasting one of the four origin slots.
        first_validation_row = max(220, int(n_rows * 0.50))
        eligible_validation_rows = np.flatnonzero(
            matured & (np.arange(n_rows, dtype=int) >= first_validation_row)
        )
        candidate_rows = eligible_validation_rows
        if len(candidate_rows) > CURRENCY_VALIDATION_ORIGIN_BUDGET:
            offsets = np.linspace(
                0, len(candidate_rows) - 1,
                CURRENCY_VALIDATION_ORIGIN_BUDGET,
            ).round().astype(int)
            candidate_rows = candidate_rows[np.unique(offsets)]
        last_validation_endpoint = None
        validation_started = time.perf_counter()
        for row_index in candidate_rows:
            if cancel_event is not None and cancel_event.is_set():
                raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")
            origin_timestamp = origin_times[row_index]
            if (
                last_validation_endpoint is not None
                and origin_timestamp <= last_validation_endpoint
            ):
                continue
            train_mask = matured & (endpoint_times < origin_timestamp)
            x_fit = x_all[train_mask]
            y_fit = y_all[train_mask]
            if len(y_fit) < 180 or not np.isfinite(y_all[row_index]):
                continue
            x_test = x_all[row_index].reshape(1, -1)
            if x_baseline_all is not None:
                x_baseline_fit = x_baseline_all[train_mask]
                x_baseline_test = x_baseline_all[row_index].reshape(1, -1)
            if x_rate_baseline_all is not None:
                x_rate_baseline_fit = x_rate_baseline_all[train_mask]
                x_rate_baseline_test = x_rate_baseline_all[row_index].reshape(1, -1)
            row_predictions = {}
            baseline_row_predictions = {}
            rate_baseline_row_predictions = {}
            for name, factory in factories.items():
                if cancel_event is not None and cancel_event.is_set():
                    raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")
                try:
                    row_predictions[name] = float(
                        _fit_predict(factory(), x_fit, y_fit, x_test)[0]
                    )
                except Exception as exc:
                    logger.debug("currency validation model %s failed: %s", name, type(exc).__name__)
                    row_predictions[name] = float("nan")
                if x_baseline_all is not None:
                    try:
                        baseline_row_predictions[name] = float(
                            _fit_predict(
                                factory(), x_baseline_fit, y_fit, x_baseline_test
                            )[0]
                        )
                    except Exception as exc:
                        logger.debug(
                            "currency baseline-feature validation model %s failed: %s",
                            name, type(exc).__name__,
                        )
                        baseline_row_predictions[name] = float("nan")
                if x_rate_baseline_all is not None:
                    try:
                        rate_baseline_row_predictions[name] = float(
                            _fit_predict(
                                factory(), x_rate_baseline_fit, y_fit,
                                x_rate_baseline_test,
                            )[0]
                        )
                    except Exception as exc:
                        logger.debug(
                            "currency rate-spread ablation model %s failed: %s",
                            name, type(exc).__name__,
                        )
                        rate_baseline_row_predictions[name] = float("nan")
            for name in model_names:
                validation_predictions[name].append(row_predictions[name])
                if x_baseline_all is not None:
                    baseline_validation_predictions[name].append(
                        baseline_row_predictions[name]
                    )
                if x_rate_baseline_all is not None:
                    rate_baseline_validation_predictions[name].append(
                        rate_baseline_row_predictions[name]
                    )
            validation_actual.append(float(y_all[row_index]))
            validation_origins.append(features.index[row_index].isoformat())
            last_validation_endpoint = endpoint_times[row_index]

        stage_timings_ms["walk_forward_validation"] = round((time.perf_counter() - validation_started) * 1000, 2)
        # Validation lists can contain NaN for a failed candidate. Preserve a
        # common origin set for fair model-vs-baseline comparison.
        actual = np.asarray(validation_actual, dtype=float)
        baseline_rmse = float(np.sqrt(np.mean(actual ** 2))) if len(actual) else None
        metrics: dict[str, Any] = {}
        raw_skill: dict[str, float] = {}
        # All candidate models are compared on the same complete validation
        # origins. A model cannot gain weight by being evaluated on easier rows.
        if len(actual) >= 3:
            common = np.ones(len(actual), dtype=bool)
            for name in model_names:
                common &= np.isfinite(np.asarray(validation_predictions[name], dtype=float))
                if x_baseline_all is not None:
                    common &= np.isfinite(
                        np.asarray(baseline_validation_predictions[name], dtype=float)
                    )
                if x_rate_baseline_all is not None:
                    common &= np.isfinite(
                        np.asarray(rate_baseline_validation_predictions[name], dtype=float)
                    )
        else:
            common = np.zeros(len(actual), dtype=bool)
        common_actual = actual[common]
        baseline_rmse = (
            float(np.sqrt(np.mean(common_actual ** 2)))
            if len(common_actual) else None
        )
        for name, values in validation_predictions.items():
            pred = np.asarray(values, dtype=float)[common]
            evaluated_actual = common_actual
            if len(evaluated_actual) < 3:
                metrics[name] = {"status": "insufficient_common_validation", "n": int(len(evaluated_actual))}
                raw_skill[name] = 0.0
                continue
            errors = pred - evaluated_actual
            rmse = float(np.sqrt(np.mean(errors ** 2)))
            mae = float(np.mean(np.abs(errors)))
            skill = (
                max(0.0, 1.0 - rmse / baseline_rmse)
                if baseline_rmse is not None and baseline_rmse > 1e-12 else 0.0
            )
            raw_skill[name] = skill
            metrics[name] = {
                "status": "evaluated", "n": int(len(evaluated_actual)),
                "rmse_log_return": rmse, "mae_log_return": mae,
                "directional_accuracy": float(np.mean((pred >= 0) == (evaluated_actual >= 0))),
                "skill_vs_random_walk": float(skill),
            }

        fractional_ablation: dict[str, Any] = {
            "status": "not_enabled",
            "paired_validation_origins": 0,
            "models": {},
            "promotion_authorized": False,
        }
        if x_baseline_all is not None:
            fractional_ablation["status"] = (
                "evaluated" if len(common_actual) >= 3
                else "insufficient_paired_validation_origins"
            )
            fractional_ablation["paired_validation_origins"] = int(len(common_actual))
            fractional_ablation["same_training_cutoffs_and_validation_origins"] = True
            fractional_ablation["baseline_feature_count"] = int(x_baseline_all.shape[1])
            fractional_ablation["fractional_feature_count"] = int(x_all.shape[1])
            fractional_ablation["models"] = {}
            for name in model_names:
                candidate_predictions = np.asarray(
                    validation_predictions[name], dtype=float
                )[common]
                baseline_predictions = np.asarray(
                    baseline_validation_predictions[name], dtype=float
                )[common]
                if len(common_actual) < 3:
                    fractional_ablation["models"][name] = {
                        "status": "insufficient_paired_validation_origins",
                        "n": int(len(common_actual)),
                    }
                    continue
                candidate_error = candidate_predictions - common_actual
                baseline_error = baseline_predictions - common_actual
                candidate_rmse = float(np.sqrt(np.mean(candidate_error ** 2)))
                baseline_rmse_model = float(np.sqrt(np.mean(baseline_error ** 2)))
                fractional_ablation["models"][name] = {
                    "status": "paired",
                    "n": int(len(common_actual)),
                    "baseline_rmse_log_return": baseline_rmse_model,
                    "fractional_rmse_log_return": candidate_rmse,
                    "rmse_improvement_log_return": baseline_rmse_model - candidate_rmse,
                    "rmse_improvement_fraction": (
                        (baseline_rmse_model - candidate_rmse) / baseline_rmse_model
                        if baseline_rmse_model > 1e-12 else 0.0
                    ),
                    "baseline_mae_log_return": float(np.mean(np.abs(baseline_error))),
                    "fractional_mae_log_return": float(np.mean(np.abs(candidate_error))),
                    "baseline_directional_accuracy": float(np.mean(
                        (baseline_predictions >= 0) == (common_actual >= 0)
                    )),
                    "fractional_directional_accuracy": float(np.mean(
                        (candidate_predictions >= 0) == (common_actual >= 0)
                    )),
                }
            fractional_ablation["interpretation"] = (
                "Descriptive paired feature-set challenger only. The small "
                "non-overlapping validation-origin count is not sufficient for "
                "statistical promotion; compare again as matured Arena evidence grows."
            )

        rate_spread_ablation: dict[str, Any] = {
            "status": "not_enabled",
            "paired_validation_origins": 0,
            "rate_spread_features_removed": [],
            "models": {},
            "promotion_authorized": False,
        }
        if include_rate_spread_ablation:
            rate_spread_ablation["status"] = (
                "not_available"
                if x_rate_baseline_all is None
                else "evaluated" if len(common_actual) >= 3
                else "insufficient_paired_validation_origins"
            )
            rate_spread_ablation["paired_validation_origins"] = (
                int(len(common_actual)) if x_rate_baseline_all is not None else 0
            )
            rate_spread_ablation["rate_spread_features_removed"] = (
                available_rate_columns
            )
            rate_spread_ablation["same_training_cutoffs_and_validation_origins"] = (
                x_rate_baseline_all is not None
            )
            rate_spread_ablation["models"] = {}
            if x_rate_baseline_all is not None:
                for name in model_names:
                    candidate_predictions = np.asarray(
                        validation_predictions[name], dtype=float
                    )[common]
                    baseline_predictions = np.asarray(
                        rate_baseline_validation_predictions[name], dtype=float
                    )[common]
                    if len(common_actual) < 3:
                        rate_spread_ablation["models"][name] = {
                            "status": "insufficient_paired_validation_origins",
                            "n": int(len(common_actual)),
                        }
                        continue
                    candidate_error = candidate_predictions - common_actual
                    baseline_error = baseline_predictions - common_actual
                    candidate_rmse = float(np.sqrt(np.mean(candidate_error ** 2)))
                    baseline_rmse_model = float(np.sqrt(np.mean(baseline_error ** 2)))
                    rate_spread_ablation["models"][name] = {
                        "status": "paired",
                        "n": int(len(common_actual)),
                        "baseline_without_rate_spreads_rmse_log_return": baseline_rmse_model,
                        "candidate_with_rate_spreads_rmse_log_return": candidate_rmse,
                        "rmse_improvement_log_return": baseline_rmse_model - candidate_rmse,
                        "rmse_improvement_fraction": (
                            (baseline_rmse_model - candidate_rmse) / baseline_rmse_model
                            if baseline_rmse_model > 1e-12 else 0.0
                        ),
                        "baseline_without_rate_spreads_mae_log_return": float(
                            np.mean(np.abs(baseline_error))
                        ),
                        "candidate_with_rate_spreads_mae_log_return": float(
                            np.mean(np.abs(candidate_error))
                        ),
                        "baseline_without_rate_spreads_directional_accuracy": float(
                            np.mean((baseline_predictions >= 0) == (common_actual >= 0))
                        ),
                        "candidate_with_rate_spreads_directional_accuracy": float(
                            np.mean((candidate_predictions >= 0) == (common_actual >= 0))
                        ),
                    }
            rate_spread_ablation["interpretation"] = (
                "Paired same-origin rate-spread feature challenger. Positive "
                "RMSE improvement is descriptive only and does not itself "
                "authorize feature promotion or model-weight changes."
            )

        skill_total = sum(raw_skill.values())
        equal_weights = {name: 1.0 / len(model_names) for name in model_names}
        if skill_total > 0 and len(common_actual) >= 3:
            skill_weights = {name: raw_skill[name] / skill_total for name in model_names}
            # Eight or fewer origins are weak evidence. Shrink learned weights
            # toward equal priors and shrink the forecast toward zero return.
            evidence_fraction = len(common_actual) / (len(common_actual) + 12.0)
            weights = {
                name: (1.0 - evidence_fraction) * equal_weights[name]
                + evidence_fraction * skill_weights[name]
                for name in model_names
            }
            shrinkage = min(0.75, len(common_actual) / (len(common_actual) + 8.0))
            promotion_state = "provisional_positive_walk_forward_skill_shrunk_for_small_sample"
        else:
            weights = equal_weights
            shrinkage = 0.20
            promotion_state = "validation_pending_or_no_skill_vs_random_walk"

        final_fit_started = time.perf_counter()
        final_predictions: dict[str, float] = {}
        final_models: dict[str, Any] = {}
        x_current = features.iloc[-1].to_numpy(dtype=float).reshape(1, -1)
        for name, factory in factories.items():
            if cancel_event is not None and cancel_event.is_set():
                raise CurrencyIntelligenceError("currency_model_cancelled_after_timeout")
            model = factory()
            final_predictions[name] = float(
                _fit_predict(model, x_train_all, y_train_all, x_current)[0]
            )
            final_models[name] = model
        stage_timings_ms["final_model_fits"] = round((time.perf_counter() - final_fit_started) * 1000, 2)
        blended = float(sum(weights[name] * final_predictions[name] for name in model_names))
        expected_log_return = blended * shrinkage

        # Use only chronological out-of-sample residuals for the predictive
        # distribution. If the validation sample is tiny, widen around a
        # conservative historical target-volatility estimate.
        residuals = []
        for i, actual_value in enumerate(actual):
            if not common[i]:
                continue
            point = []
            for name in model_names:
                values = validation_predictions[name]
                if i < len(values) and np.isfinite(values[i]):
                    point.append(weights[name] * values[i])
            point_total = sum(weights[name] for name in model_names if
                              i < len(validation_predictions[name]) and
                              np.isfinite(validation_predictions[name][i]))
            if point and point_total > 0:
                predicted_value = sum(point) / point_total * shrinkage
                residuals.append(float(actual_value - predicted_value))
        distribution = _build_predictive_distribution(
            expected_log_return,
            residuals,
            y_train_all,
        )
        q05 = distribution["q05"]
        q25 = distribution["q25"]
        q50 = distribution["q50"]
        q75 = distribution["q75"]
        q95 = distribution["q95"]
        p_up = distribution["probability_up"]
        interval_method = distribution["method"]
        predictive_variance = distribution["variance"]

        spot = float(close.dropna().iloc[-1])
        median = float(spot * np.exp(expected_log_return + q50))
        latest_pair_observations, latest_pair_providers = (
            _latest_aligned_pair_source_observations(
                histories, features.index[-1],
                source_meta.get("pair_metadata") or {},
            )
        )
        result = {
            "status": "available",
            "median": median,
            "mean_log_price": float(np.log(spot) + expected_log_return),
            "variance_log_price": predictive_variance,
            "interval_50": {
                "lower": float(spot * np.exp(expected_log_return + q25)),
                "upper": float(spot * np.exp(expected_log_return + q75)),
            },
            "interval_90": {
                "lower": float(spot * np.exp(expected_log_return + q05)),
                "upper": float(spot * np.exp(expected_log_return + q95)),
            },
            "probability_up": float(np.clip(p_up, 0.001, 0.999)),
            "probability_down": float(1.0 - np.clip(p_up, 0.001, 0.999)),
            "reference_price": spot,
            "diagnostics": {
                "model_family": "currency_strength_supervised_walk_forward_ensemble",
                "target": f"EURUSD_log_return_{horizon}_bars",
                "timeframe": tf,
                "training_observations": int(len(y_train_all)),
                "feature_count": int(features.shape[1]),
                "validation_origins": validation_origins,
            "validation_origin_budget": CURRENCY_VALIDATION_ORIGIN_BUDGET,
            "model_fit_profile": CURRENCY_MODEL_FIT_PROFILE,
            "pair_fetch_timeout_seconds": CURRENCY_PAIR_FETCH_TIMEOUT_SECONDS,
                "stage_timings_ms": {
                    **(source_meta.get("stage_timings_ms") or {}),
                    **stage_timings_ms,
                    "total_model_execution": round((time.perf_counter() - model_started) * 1000, 2),
                },
                "validation_origin_count": int(len(validation_origins)),
                "random_walk_baseline_rmse": baseline_rmse,
                "candidate_validation": metrics,
                "ensemble_weights": weights,
                "ensemble_shrinkage": shrinkage,
                "promotion_state": promotion_state,
                "distribution_method": interval_method,
                "validation_residual_count": int(len(residuals)),
                "minimum_residuals_for_empirical_distribution": distribution["minimum_empirical_residuals"],
                "empirical_residual_distribution_used": distribution["empirical_residual_distribution_used"],
                "probability_calibrated": False,
                "predictive_residual_samples_log_return": (
                    [float(value) for value in residuals]
                    if interval_method == "chronological_out_of_sample_empirical_residual_quantiles"
                    else []
                ),
                "predictive_residual_distribution": (
                    "empirical_chronological_oos_residuals"
                    if interval_method == "chronological_out_of_sample_empirical_residual_quantiles"
                    else "gaussian_historical_target_volatility_fallback"
                ),
                "final_component_predictions_log_return": final_predictions,
                "feature_importance": _feature_importance(final_models, features.columns),
                "currency_strength": feature_meta,
                "fractional_feature_ablation": fractional_ablation,
                "rate_spread_feature_ablation": rate_spread_ablation,
                "pair_sources": source_meta,
                "latest_aligned_pair_source_series": sorted(latest_pair_observations),
                "latest_pair_source_lineage_policy": (
                    "exact_timestamp_match_to_latest_completed_primary_candle;"
                    "merged_live_archive_upstream_lineage_not_assumed"
                ),
                "slow_reference_context": reference_meta,
                "slow_reference_feature_policy": {
                    "status": (
                        "experimental_unverified_vintage_enabled"
                        if include_unverified_slow_context_for_research
                        else "excluded_until_point_in_time_vintages_verified"
                    ),
                    "included_in_default_model": False,
                    "research_override_enabled": bool(include_unverified_slow_context_for_research),
                    "reason": (
                        "Current FRED/ECB retrieved series may contain later historical revisions; "
                        "historical macro predictors require vintage-specific as-of reconstruction."
                    ),
                },
                "limitations": [
                    "Cross-pair returns are correlated exposures, not independent votes.",
                    "BiQuote and Twelve Data are research feeds; provider lineage is not guaranteed.",
                    "ECB and broad USD reference series are lagged slow context, not intraday prices.",
                    "Walk-forward validation is provisional until more non-overlapping matured Arena outcomes accumulate.",
                    "This model is research-only and never controls broker execution.",
                ],
            },
            # Private payload consumed by the Forecast Arena after the immutable
            # forecast record is committed. It stores only the exact latest
            # cross-rate values used at the primary candle origin.
            "_source_observations": latest_pair_observations,
            "_source_observation_providers": latest_pair_providers,
        }
        return result
    except Exception as exc:
        logger.exception("Currency-derived forecast unavailable")
        return {
            "status": "unavailable",
            "reason": (
                str(exc) if isinstance(exc, CurrencyIntelligenceError)
                else f"{type(exc).__name__}:{str(exc)[:200]}"
            ),
            "diagnostics": {
                "model_family": "currency_strength_supervised_walk_forward_ensemble",
                "trading_enabled": False,
                "stage_timings_ms": {
                    **stage_timings_ms,
                    "total_until_failure": round((time.perf_counter() - model_started) * 1000, 2),
                },
                "pair_sources": locals().get("source_meta", {}),
            },
        }


def _feature_importance(models: dict[str, Any], columns: Any) -> list[dict[str, Any]]:
    model = models.get("extra_trees")
    importance = getattr(model, "feature_importances_", None)
    if importance is None:
        return []
    rows = [
        {"feature": str(name), "importance": float(value)}
        for name, value in zip(columns, importance)
        if np.isfinite(value)
    ]
    return sorted(rows, key=lambda item: item["importance"], reverse=True)[:12]