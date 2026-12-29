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


class CurrencyIntelligenceError(RuntimeError):
    """Raised when the currency feature set cannot be constructed safely."""


def _utc_index(values: Any) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors="coerce"))


def _parse_biquote(
    pair: str,
    payload: dict[str, Any],
    timeframe: str = "H1",
    *,
    now: pd.Timestamp | datetime | None = None,
) -> pd.Series:
    bars = payload.get("bars")
    if not isinstance(bars, list) or not bars:
        raise CurrencyIntelligenceError("biquote_empty_ohlc")
    tf = str(timeframe).strip().upper()
    if tf not in INTERVAL_SECONDS:
        raise CurrencyIntelligenceError("biquote_timeframe_unsupported")
    frame = pd.DataFrame(bars)
    required = {"openTime", "close"}
    if not required.issubset(frame.columns):
        raise CurrencyIntelligenceError("biquote_missing_ohlc_fields")
    raw_time = frame["openTime"]
    if pd.api.types.is_numeric_dtype(raw_time):
        numeric_time = pd.to_numeric(raw_time, errors="coerce")
        median_time = float(numeric_time.dropna().median()) if numeric_time.notna().any() else 0.0
        unit = "ms" if median_time > 1e12 else "s" if median_time > 1e9 else "ns"
        frame["timestamp"] = pd.to_datetime(numeric_time, unit=unit, utc=True, errors="coerce")
    else:
        frame["timestamp"] = pd.to_datetime(raw_time, utc=True, errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    if "isOpen" in frame.columns:
        frame = frame[~frame["isOpen"].fillna(False).astype(bool)]
    frame = frame.dropna(subset=["timestamp", "close"])
    frame = frame[frame["close"] > 0].sort_values("timestamp")
    frame = frame.drop_duplicates("timestamp", keep="last")

    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        raise CurrencyIntelligenceError("currency_validation_clock_must_be_timezone_aware")
    current = current.tz_convert("UTC")
    interval = pd.Timedelta(seconds=INTERVAL_SECONDS[tf])
    # openTime is the candle-open timestamp. Do not rely solely on a provider
    # isOpen flag: some response variants omit it or mislabel the final bar.
    completed_mask = (frame["timestamp"] + interval) <= current
    frame = frame.loc[completed_mask].copy()

    series = pd.Series(
        frame["close"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(frame["timestamp"]),
        name=pair,
        dtype=float,
    )
    if len(series) < 120:
        raise CurrencyIntelligenceError("biquote_insufficient_closed_bars")
    return series


def _fetch_biquote_pair(
    pair: str,
    timeframe: str,
    *,
    now: pd.Timestamp | datetime | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    interval = INTERVALS[timeframe]
    response = requests.get(
        f"{BIQUOTE_BASE}/{pair}/ohlc",
        params={"interval": interval, "limit": MAX_BARS},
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
        "incomplete_bars_excluded": max(0, raw_count - len(series)),
        "first_timestamp": series.index[0].isoformat(),
        "last_timestamp": series.index[-1].isoformat(),
        "open_bars_excluded": True,
        "completion_policy": "openTime plus timeframe duration must be no later than validation clock",
    }


def _fetch_twelve_data_pair(
    pair: str,
    timeframe: str,
    *,
    now: pd.Timestamp | datetime | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    api_key = os.getenv("TWELVE_DATA_KEY", "").strip()
    if not api_key:
        raise CurrencyIntelligenceError("twelve_data_key_not_configured")
    tf = str(timeframe).strip().upper()
    if tf not in INTERVAL_SECONDS:
        raise CurrencyIntelligenceError("twelve_data_timeframe_unsupported")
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
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") == "error" or not isinstance(payload.get("values"), list):
        raise CurrencyIntelligenceError(
            f"twelve_data_rejected_pair:{str(payload.get('message', 'no_values'))[:100]}"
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
    # Twelve Data time_series may include the current unfinished interval.
    # Exclude it using the candle-open timestamp, independent of response order.
    frame = frame.loc[(frame["timestamp"] + interval) <= current].copy()

    series = pd.Series(
        frame["close"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(frame["timestamp"]),
        name=pair,
        dtype=float,
    )
    if len(series) < 120:
        raise CurrencyIntelligenceError("twelve_data_insufficient_closed_bars")
    return series, {
        "provider": "Twelve Data",
        "provider_source": "Twelve Data time_series",
        "provider_family": "twelve_data",
        "observations": int(len(series)),
        "raw_observations": int(raw_count),
        "incomplete_bars_excluded": int(raw_count - len(series)),
        "first_timestamp": series.index[0].isoformat(),
        "last_timestamp": series.index[-1].isoformat(),
        "open_bars_excluded": True,
        "completion_policy": "datetime plus timeframe duration must be no later than validation clock",
    }


def fetch_pair_history(
    pair: str,
    timeframe: str,
    *,
    expected_latest_timestamp: Any | None = None,
) -> tuple[pd.Series, dict[str, Any]]:
    """Prefer BiQuote when its history is sufficient and aligned to the primary origin.

    Twelve Data is requested only when BiQuote lacks adequate history or the
    exact completed-bar origin needed by the currency feature matrix.
    """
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
        series, metadata = _fetch_twelve_data_pair(pair, timeframe)
        aligned = expected is None or expected in series.index
        metadata["primary_origin_alignment"] = (
            "exact" if expected is not None and aligned else
            "not_requested" if expected is None else "missing_exact_primary_origin"
        )
        metadata["fallback_reason"] = list(errors)
        if aligned:
            if biquote_series is not None and len(biquote_series) > len(series):
                # A longer BiQuote history may still be retained, but its exact
                # primary origin is mandatory for the latest feature row.
                union = pd.concat([biquote_series, series]).sort_index()
                union = union[~union.index.duplicated(keep="last")].rename(pair)
                metadata["history_sources"] = ["BiQuote", "Twelve Data"]
                metadata["history_source_merge"] = "Twelve Data wins exact timestamp ties"
                return union, metadata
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
    try:
        archived, archive_read = load_currency_histories(
            list(pairs), tf,
            start_at=getattr(candles, "index", pd.DatetimeIndex([])).min()
            if len(getattr(candles, "index", [])) else None,
            end_at=getattr(candles, "index", pd.DatetimeIndex([])).max()
            if len(getattr(candles, "index", [])) else None,
            max_rows_per_pair=max(1000, len(candles) + 100) if candles is not None else 3000,
        )
    except Exception as exc:
        archived, archive_read = {}, {"status": "degraded", "error": type(exc).__name__}
    stage_timings_ms["archive_read"] = round((time.perf_counter() - archive_read_started) * 1000, 2)
    merge_started = time.perf_counter()
    histories = merge_currency_histories(histories, archived)
    stage_timings_ms["archive_merge"] = round((time.perf_counter() - merge_started) * 1000, 2)