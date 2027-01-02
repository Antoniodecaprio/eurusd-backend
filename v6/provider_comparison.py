"""Independent EUR/USD candle evidence from Twelve Data, Yahoo and Dukascopy.

This module compares provider observations only. It does not select a preferred
price, create a trading signal, or average prices into a synthetic quote.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import os
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from .data_quality import normalise_candles, interval_delta, resample_completed
from .twelvedata import fetch_candles as fetch_twelve_data_candles

from . import dukascopy_data, biquote_data, alpha_vantage, synthetic_provider


YAHOO_SYMBOL = "EURUSD=X"
YAHOO_INTERVALS = {
    "M15": ("15m", "60d"),
    "H1": ("60m", "60d"),
    "H4": ("60m", "60d"),
    "D1": ("1d", "5y"),
}
TIMEFRAME_PIPS = 0.0001
# Keep API responses manageable on mobile while retaining full-series comparison.
MAX_RETURNED_OBSERVATIONS = 200
PROVIDER_FETCH_TIMEOUT_SECONDS = 10.0
# Provisional research thresholds, not universal market-quality standards.
# Keep the observed deviation visible even when it exceeds this tolerance.
PROVIDER_DEVIATION_TOLERANCE_PIPS = {"M15": 0.5, "H1": 1.0, "H4": 1.5, "D1": 2.0}

# Yahoo's chart endpoint is an unofficial/public web interface, not a feed with
# a published availability SLA. Protect it from repeated app polling.
_YAHOO_CACHE_TTL_SECONDS = {"M15": 60, "H1": 300, "D1": 3600}
_YAHOO_COOLDOWN_BASE_SECONDS = 60
_YAHOO_COOLDOWN_MAX_SECONDS = 900
_YAHOO_TRANSIENT_COOLDOWN_SECONDS = 30
_YAHOO_CACHE: dict[tuple[str, str, str], tuple[float, pd.DataFrame]] = {}
_YAHOO_CACHE_LOCK = threading.Lock()  # single-flight: only one Yahoo fetch at a time
_YAHOO_COOLDOWN_UNTIL = 0.0
_YAHOO_COOLDOWN_REASON: str | None = None
_YAHOO_429_STREAK = 0


class YahooRateLimitError(RuntimeError):
    """Yahoo explicitly rate-limited this process; do not fail over immediately."""


class YahooProviderCooldownError(RuntimeError):
    """A transient Yahoo failure is cooling down; suppress repeated retrievals."""


def _retry_after_seconds(response: Any) -> float | None:
    raw = response.headers.get("Retry-After") if getattr(response, "headers", None) else None
    if not raw:
        return None
    try:
        return max(0.0, min(float(raw), 30.0 * 24.0 * 3600.0))
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(raw)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, min(
                (retry_at - datetime.now(timezone.utc)).total_seconds(),
                30.0 * 24.0 * 3600.0,
            ))
        except (TypeError, ValueError, OverflowError):
            return None


def _deviation_tolerance(timeframe: str) -> float:
    """Read a non-negative per-timeframe override, falling back to safe defaults."""
    default = PROVIDER_DEVIATION_TOLERANCE_PIPS[timeframe]
    raw = os.getenv(f"EURUSD_PROVIDER_TOLERANCE_{timeframe}_PIPS", "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if pd.notna(value) and value >= 0 and value != float("inf") else default


def _observations(frame: pd.DataFrame, timeframe: str, provider: str,
                  now: pd.Timestamp) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    clean, quality = normalise_candles(
        frame, timeframe, provider, now=now, minimum_candles=1
    )
    delta = interval_delta(timeframe)
    timestamp_convention = frame.attrs.get("timestamp_convention")
    date_label_only = bool(
        timeframe == "D1"
        and timestamp_convention in {
            "provider_calendar_date_label_utc_midnight_not_verified_session_open",
            "utc_calendar_day_open_not_verified_broker_session",
        }
    )
    rows = []
    # Preserve the original provider fetch timestamp. A cache hit must not
    # make old candles appear newly retrieved.
    retrieved = (
        frame.attrs.get("source_fetched_at_utc")
        or frame.attrs.get("retrieved_at_utc")
        or datetime.now(timezone.utc).isoformat()
    )
    for timestamp, candle in clean.iterrows():
        rows.append({
            "provider": provider,
            "symbol": "EUR/USD",
            "timeframe": timeframe,
            "candle_open_utc": timestamp.isoformat(),
            "candle_close_utc": (
                None if date_label_only else (timestamp + delta).isoformat()
            ),
            "timestamp_semantics": (
                "provider_calendar_date_label_not_verified_session_open"
                if date_label_only else "provider_candle_open_utc"
            ),
            "open": float(candle["open"]),
            "high": float(candle["high"]),
            "low": float(candle["low"]),
            "close": float(candle["close"]),
            "retrieved_at_utc": retrieved,
            "quality": "valid_completed",
            "error": None,
        })
    quality_report = quality.as_dict()
    window_completeness = frame.attrs.get("history_completeness")
    if window_completeness == "partial":
        quality_report["ready"] = False
        quality_report["history_window_complete"] = False
        reasons = list(quality_report.get("reasons") or [])
        if "provider_history_window_partially_retrieved" not in reasons:
            reasons.append("provider_history_window_partially_retrieved")
        quality_report["reasons"] = reasons
    elif window_completeness == "complete_for_requested_lookback":
        quality_report["history_window_complete"] = True
    if date_label_only:
        # Alpha Vantage supplies a calendar-date label, not a proven D1
        # session-open timestamp. The generic normaliser's date+24h test is
        # only a conservative row filter; it must not be reported as observed
        # candle close time or source freshness.
        quality_report["age_seconds"] = None
        quality_report["stale"] = None
        quality_report["ready"] = False
        quality_report["daily_session_boundary_verified"] = False
        quality_report["freshness_assessment"] = "not_verifiable_from_provider_date_label"
        reasons = list(quality_report.get("reasons") or [])
        reasons.append("daily_session_boundary_unverified")
        quality_report["reasons"] = reasons
    return rows, quality_report


def _pairwise_series_metrics(
    left_rows: dict[str, dict[str, Any]],
    right_rows: dict[str, dict[str, Any]],
    common: list[str],
    tolerance_pips: float,
) -> dict[str, Any]:
    """Summarise exact aligned OHLC differences without merging provider prices.

    Vectorised arrays preserve the original nearest-rank p90 and even-sample
    median definitions while avoiding repeated Python dictionaries for every
    candle. This matters when the audit compares several thousand observations
    across multiple provider pairs on a memory-constrained staging instance.
    """
    if not common:
        return {
            "close_difference_metrics": None,
            "ohlc_difference_metrics": None,
            "largest_ohlc_divergences": {},
        }

    timestamps = list(common)
    n = len(timestamps)
    ohlc_metrics: dict[str, dict[str, float]] = {}
    largest: dict[str, list[dict[str, Any]]] = {}
    close_absolute: np.ndarray | None = None

    for field in ("open", "high", "low", "close"):
        left_values = np.fromiter(
            (left_rows[timestamp][field] for timestamp in timestamps),
            dtype=np.float64,
            count=n,
        )
        right_values = np.fromiter(
            (right_rows[timestamp][field] for timestamp in timestamps),
            dtype=np.float64,
            count=n,
        )
        signed = (left_values - right_values) / TIMEFRAME_PIPS
        absolute = np.abs(signed)
        ordered_absolute = np.sort(absolute)

        median = float(
            (ordered_absolute[n // 2 - 1] + ordered_absolute[n // 2]) / 2.0
            if n % 2 == 0
            else ordered_absolute[n // 2]
        )
        p90_index = max(0, min(n - 1, int(np.ceil(0.90 * n)) - 1))
        ohlc_metrics[field] = {
            "mean_signed_difference_pips": float(np.mean(signed)),
            "mean_absolute_difference_pips": float(np.mean(absolute)),
            "median_absolute_difference_pips": median,
            "p90_absolute_difference_pips": float(ordered_absolute[p90_index]),
            "max_absolute_difference_pips": float(ordered_absolute[-1]),
        }

        # Stable ordering preserves the previous behavior for tied divergences:
        # the earliest matching candle remains first.
        top_indices = np.argsort(-absolute, kind="stable")[:3]
        largest[field] = [
            {
                "candle_open_utc": timestamps[int(index)],
                "signed_difference_pips": float(signed[index]),
                "absolute_difference_pips": float(absolute[index]),
            }
            for index in top_indices
        ]
        if field == "close":
            close_absolute = absolute

    assert close_absolute is not None
    above = int(np.count_nonzero(close_absolute > tolerance_pips))
    close_metrics = dict(ohlc_metrics["close"])
    close_metrics.update({
        "deviation_tolerance_pips": float(tolerance_pips),
        "above_tolerance_count": above,
        "above_tolerance_pct": float(100.0 * above / n),
        "difference_convention": "left provider minus right provider",
    })
    return {
        "close_difference_metrics": close_metrics,
        "ohlc_difference_metrics": ohlc_metrics,
        "largest_ohlc_divergences": largest,
    }

def compare_provider_frames(twelve_frame: pd.DataFrame | None,
                            yahoo_frame: pd.DataFrame | None,
                            timeframe: str, *,
                            now: pd.Timestamp | None = None,
                            additional_frames: dict[str, pd.DataFrame | None] | None = None) -> dict[str, Any]:
    """Preserve each feed and compare only exact matching completed candle opens."""
    tf = timeframe.upper()
    if tf not in YAHOO_INTERVALS:
        raise ValueError(f"Unsupported comparison timeframe: {timeframe}")
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")

    providers: dict[str, dict[str, Any]] = {}
    full_rows: dict[str, list[dict[str, Any]]] = {}
    source_frames = [("Twelve Data", twelve_frame), ("Yahoo Finance", yahoo_frame)]
    source_frames.extend((str(name), frame) for name, frame in (additional_frames or {}).items())
    for name, frame in source_frames:
        if frame is None or frame.empty:
            full_rows[name] = []
            providers[name] = {
                "status": "unavailable", "observations": [],
                "total_observations": 0, "observations_returned": 0,
                "observations_truncated": False,
                "quality": None, "error": "No data returned",
                "freshness_status": "unavailable",
                "source_fetched_at_utc": None,
                "cache_status": "unavailable",
                "cache_age_seconds": None,
                "stale_cache_fallback": False,
            }
            continue
        try:
            rows, quality = _observations(frame, tf, name, current)
            full_rows[name] = rows
            total_observations = len(rows)
            partial_history = frame.attrs.get("history_completeness") == "partial"
            daily_session_unverified = (
                tf == "D1"
                and frame.attrs.get("timestamp_convention")
                in {
                    "provider_calendar_date_label_utc_midnight_not_verified_session_open",
                    "utc_calendar_day_open_not_verified_broker_session",
                }
            )
            quality["provider_data_quality_ready"] = bool(quality.get("ready"))
            quality["comparison_sample_ready"] = (
                total_observations >= 100
                and not partial_history
                and not daily_session_unverified
            )
            quality["evaluation_sample_ready"] = (
                total_observations >= 500
                and not partial_history
                and not daily_session_unverified
            )
            quality["sample_sufficiency"] = (
                "insufficient_for_series_diagnostics" if total_observations < 10 else
                "short_window_diagnostic_only" if total_observations < 100 else
                "moderate_agreement_sample_not_accuracy_validation" if total_observations < 500 else
                "larger_agreement_sample_still_not_forecast_validation"
            )
            returned_rows = rows[-MAX_RETURNED_OBSERVATIONS:]
            session_status = quality.get("market_session_status", "unknown")
            source_cache_status = frame.attrs.get("cache_status", "unknown")
            date_label_only = (
                tf == "D1"
                and frame.attrs.get("timestamp_convention") in {
                    "provider_calendar_date_label_utc_midnight_not_verified_session_open",
                    "utc_calendar_day_open_not_verified_broker_session",
                }
            )
            window_completeness = frame.attrs.get("history_completeness")
            freshness_status = (
                "unavailable" if not rows else
                "daily_session_boundary_unverified" if date_label_only else
                "market_closed" if session_status != "open" else
                "stale" if quality.get("stale") else
                "stale_cache" if source_cache_status == "stale_if_error" else
                "fresh"
            )
            data_completeness_status = (
                "partial" if window_completeness == "partial" else
                "complete_for_requested_lookback" if window_completeness == "complete_for_requested_lookback" else
                "rolling_window" if frame.attrs.get("rolling_window") else
                "observed_window"
            )
            providers[name] = {
                "status": "available" if rows else "unavailable",
                "observations": returned_rows,
                "total_observations": total_observations,
                "observations_returned": len(returned_rows),
                "observations_truncated": total_observations > len(returned_rows),
                "quality": quality,
                "freshness_status": freshness_status,
                "data_completeness_status": data_completeness_status,
                "source_fetched_at_utc": (
                    frame.attrs.get("source_fetched_at_utc")
                    or frame.attrs.get("retrieved_at_utc")
                ),
                "cache_status": source_cache_status,
                "cache_age_seconds": frame.attrs.get("cache_age_seconds"),
                "api_credits_used": frame.attrs.get("api_credits_used"),
                "api_credits_left": frame.attrs.get("api_credits_left"),
                "stale_cache_fallback": bool(frame.attrs.get("stale_cache_fallback")),
                "data_semantics": {
                    "provider_family": frame.attrs.get("provider_family"),
                    "synthetic_route": frame.attrs.get("synthetic_route"),
                    "source_independence_status": frame.attrs.get("source_independence_status"),
                    "price_component": frame.attrs.get("price_component"),
                    "bid_ask_available": frame.attrs.get("bid_ask_available"),
                    "price_basis_note": frame.attrs.get("price_basis_note"),
                    "spread_measure": frame.attrs.get("spread_measure"),
                    "provider_timeframe": frame.attrs.get("provider_timeframe"),
                    "timestamp_convention": frame.attrs.get("timestamp_convention"),
                    "daily_session_alignment": frame.attrs.get("daily_session_alignment"),
                    "provider_window_semantics": frame.attrs.get("provider_window_semantics"),
                    "rolling_window": frame.attrs.get("rolling_window"),
                    "provider_returned_bar_count": frame.attrs.get("provider_returned_bar_count"),
                    "closed_non_backfilled_bar_count": frame.attrs.get("closed_non_backfilled_bar_count"),
                    "open_bar_excluded_count": frame.attrs.get("open_bar_excluded_count"),
                    "backfilled_bar_excluded_count": frame.attrs.get("backfilled_bar_excluded_count"),
                    "premature_bar_excluded_count": frame.attrs.get("premature_bar_excluded_count"),
                    "invalid_bar_count": frame.attrs.get("invalid_bar_count"),
                    "history_completeness": frame.attrs.get("history_completeness"),
                    "lookback_days": frame.attrs.get("lookback_days"),
                    "tick_count": frame.attrs.get("tick_count"),
                    "data_feed_versions_used": frame.attrs.get("data_feed_versions_used"),
                    "spread_measure": frame.attrs.get("spread_measure"),
                    "historical_only": frame.attrs.get("historical_only"),
                    "realtime_stream": frame.attrs.get("realtime_stream"),
                    "activity_measure_column": frame.attrs.get("activity_measure_column"),
                    "activity_measure_semantics": frame.attrs.get("activity_measure_semantics"),
                    "activity_measure_definition": frame.attrs.get("activity_measure_definition"),
                    "volume_semantics": frame.attrs.get("volume_semantics"),
                    "traded_volume_available": frame.attrs.get("traded_volume_available"),
                    "centralized_traded_volume_available": frame.attrs.get("centralized_traded_volume_available"),
                },
                "error": None if rows else "No completed valid candles",
            }
        except Exception as exc:
            full_rows[name] = []
            providers[name] = {
                "status": "unavailable", "observations": [],
                "total_observations": 0, "observations_returned": 0,
                "observations_truncated": False,
                "quality": None, "error": f"Invalid provider data: {type(exc).__name__}",
                "freshness_status": "invalid",
                "source_fetched_at_utc": None,
                "cache_status": "unknown",
                "cache_age_seconds": None,
                "stale_cache_fallback": False,
            }

    # Compare all available sources pairwise on exact completed candle-open
    # timestamps. The legacy 'comparison' selects the preferred usable pair and
    # explicitly identifies it; no data is averaged into a synthetic quote.
    source_names = [name for name, rows in full_rows.items() if rows]
    pairwise: list[dict[str, Any]] = []
    tolerance = _deviation_tolerance(tf)
    for left_index, left_name in enumerate(source_names):
        left_rows = {row["candle_open_utc"]: row for row in full_rows[left_name]}
        for right_name in source_names[left_index + 1:]:
            right_rows = {row["candle_open_utc"]: row for row in full_rows[right_name]}
            common = sorted(set(left_rows).intersection(right_rows))
            latest_diff = None
            latest_signed_diff = None
            series_metrics = _pairwise_series_metrics(
                left_rows, right_rows, common, tolerance
            )
            if common:
                latest = common[-1]
                latest_signed_diff = (
                    left_rows[latest]["close"] - right_rows[latest]["close"]
                ) / TIMEFRAME_PIPS
                latest_diff = abs(latest_signed_diff)
            pairwise.append({
                "providers": [left_name, right_name],
                "status": "compared" if common else "no_matching_candles",
                "matched_candles": len(common),
                "latest_matched_candle_open_utc": common[-1] if common else None,
                "latest_close_difference_pips": latest_diff,
                "latest_signed_close_difference_pips": latest_signed_diff,
                "deviation_tolerance_pips": tolerance if latest_diff is not None else None,
                "deviation_status": (
                    "not_comparable" if latest_diff is None else
                    "within_tolerance" if latest_diff <= tolerance else
                    "above_tolerance"
                ),
                **series_metrics,
            })

    if tf == "D1":
        # UTC-day synthetic candles remain diagnostic-only for D1 comparison:
        # they are not aligned to every provider's broker/New York-close session.
        preference = [
            ("Twelve Data", "BiQuote"),
            ("Twelve Data", "Yahoo Finance"),
            ("BiQuote", "Yahoo Finance"),
        ]
    elif tf == "H4":
        preference = [
            ("Twelve Data", "Dukascopy"),
            ("Twelve Data", "Yahoo Finance"),
            ("Twelve Data", "BiQuote synthetic GBP route"),
            ("Twelve Data", "BiQuote synthetic JPY route"),
            ("Twelve Data", "BiQuote synthetic CHF route"),
            ("Dukascopy", "Yahoo Finance"),
        ]
    else:
        preference = [
            ("Twelve Data", "Dukascopy"),
            ("Twelve Data", "BiQuote"),
            ("Twelve Data", "Yahoo Finance"),
            ("BiQuote", "Dukascopy"),
            ("BiQuote", "Yahoo Finance"),
            ("Yahoo Finance", "Dukascopy"),
        ]
    selected_pair = None
    for preferred in preference:
        selected_pair = next(
            (pair for pair in pairwise if tuple(pair["providers"]) == preferred
             or tuple(pair["providers"]) == preferred[::-1]),
            None,
        )
        if selected_pair and selected_pair["matched_candles"] > 0:
            break
    if selected_pair is None and pairwise:
        candidates = pairwise
        if tf == "D1":
            candidates = [
                pair for pair in pairwise
                if "Alpha Vantage" not in pair["providers"]
                and not any(
                    name.startswith("BiQuote synthetic ")
                    for name in pair["providers"]
                )
            ]
        selected_pair = next(
            (pair for pair in candidates if pair["matched_candles"] > 0),
            candidates[0] if candidates else None,
        )

    available_count = len(source_names)
    if available_count < 2:
        comparison_status = "insufficient_provider_data"
    elif selected_pair is not None and selected_pair["matched_candles"] > 0:
        comparison_status = "compared"
    elif tf == "D1" and any(
        pair["matched_candles"] > 0 for pair in pairwise
    ):
        comparison_status = "diagnostic_only_unaligned_daily_reference"
    else:
        comparison_status = "no_matching_candles"

    selected_pair = selected_pair or {
        "providers": [],
        "matched_candles": 0,
        "latest_matched_candle_open_utc": None,
        "latest_close_difference_pips": None,
        "latest_signed_close_difference_pips": None,
        "deviation_tolerance_pips": None,
        "deviation_status": "not_comparable",
        "close_difference_metrics": None,
        "ohlc_difference_metrics": None,
        "largest_ohlc_divergences": {},
    }
    comparison = {
        "status": comparison_status,
        "reference_pair": selected_pair["providers"],
        "matched_candles": selected_pair["matched_candles"],
        "latest_matched_candle_open_utc": selected_pair["latest_matched_candle_open_utc"],
        "latest_close_difference_pips": selected_pair["latest_close_difference_pips"],
        "latest_signed_close_difference_pips": selected_pair.get("latest_signed_close_difference_pips"),
        "close_difference_metrics": selected_pair.get("close_difference_metrics"),
        "ohlc_difference_metrics": selected_pair.get("ohlc_difference_metrics"),
        "largest_ohlc_divergences": selected_pair.get("largest_ohlc_divergences", {}),
        "difference_unit": "pips (0.0001 EUR/USD price units)",
        "deviation_tolerance_pips": selected_pair["deviation_tolerance_pips"],
        "deviation_status": selected_pair["deviation_status"],
        "deviation_tolerance_note": (
            "Provisional environment-configurable research threshold; exceeding it flags "
            "provider disagreement but does not reject either feed."
        ),
        "pairwise_comparisons": pairwise,
        "consensus_close": None,
        "consensus_note": "No consensus quote is produced; independent provider observations remain separate.",
        "comparison_uses_full_series": True,
        "timestamp_match_basis": (
            "exact_provider_calendar_date_labels; daily session boundaries are not verified"
            if tf == "D1" else "exact_UTC_candle_open_timestamps"
        ),
        "provider_observation_response_limit": MAX_RETURNED_OBSERVATIONS,
    }
    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "providers": providers,
        # Internal-only complete cleaned observations for the V6 data fabric.
        # The API removes this field before returning the response to clients.
        "_source_snapshots": full_rows,
        "comparison": comparison,
        "limitations": [
            "Provider families are not assumed to be statistically independent. BiQuote direct and synthetic routes share its upstream MT5/MATRIKS feeds; synthetic route diversity is not provider diversity.",
            "Dukascopy provides historical bid/ask tick data aggregated here into same-timestamp midpoint candles; it is not a current streaming quote.",
            "Alpha Vantage FX_DAILY is a daily reference only. Its FX_INTRADAY endpoint is premium and is not used for free M15/H1 comparisons.",
            "Exact matching for D1 uses provider date labels; it does not prove identical daily session boundaries.",
            "For M15/H1/H4, exact candle-open timestamp matching does not prove identical venue or liquidity.",
            "BiQuote synthetic GBP/JPY/CHF routes share one upstream feed and do not provide three independent confirmations.",
            "BiQuote synthetic D1 candles use UTC calendar days, not a verified broker New York-close session.",
            "No provider is assumed to be correct when prices disagree.",
            "Only completed, valid OHLC candles are included.",
        ],
    }


def _fetch_twelve(tf: str) -> pd.DataFrame:
    return fetch_twelve_data_candles(tf)


def _aggregate_h1_to_h4(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    clean, _quality = normalise_candles(frame, "H1", source, minimum_candles=4)
    h4 = resample_completed(clean, "H1", "H4")
    if h4.empty:
        raise ValueError(f"{source} did not provide complete H4 buckets")
    h4.attrs = dict(getattr(frame, "attrs", {}))
    h4.attrs.update({
        "source": f"{source} H1 aggregated to H4",
        "provider_family": frame.attrs.get(
            "provider_family", source.lower().replace(" ", "_")
        ),
        "provider_timeframe": "H1",
        "timestamp_convention": "UTC_aligned_4h_bucket_open",
    })
    return h4


def _fetch_h4_twelve() -> pd.DataFrame:
    return _aggregate_h1_to_h4(_fetch_twelve("H1"), "Twelve Data")


def _fetch_h4_yahoo() -> pd.DataFrame:
    return _aggregate_h1_to_h4(
        _fetch_yahoo("H1", "60m", "60d"), "Yahoo Finance"
    )


def _fetch_h4_dukascopy() -> pd.DataFrame:
    return _aggregate_h1_to_h4(
        dukascopy_data.fetch_candles("H1"), "Dukascopy historical"
    )


def _fetch_synthetic_route(tf: str, route: str) -> pd.DataFrame:
    return synthetic_provider.fetch_route_candles(tf, route, limit=500)


def _fetch_yahoo_uncached(tf: str, interval: str, period: str) -> pd.DataFrame:
    """Fetch one Yahoo chart response; do not multiply requests after HTTP 429."""
    global _YAHOO_COOLDOWN_UNTIL, _YAHOO_COOLDOWN_REASON, _YAHOO_429_STREAK
    params = {"interval": interval, "range": period, "events": "history"}
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
    }
    last_error: Exception | None = None
    for host_index, host in enumerate(("query1.finance.yahoo.com", "query2.finance.yahoo.com")):
        url = f"https://{host}/v8/finance/chart/{YAHOO_SYMBOL}"
        try:
            response = requests.get(url, params=params, headers=headers, timeout=(4, 8))
            if response.status_code == 429:
                retry_after = _retry_after_seconds(response)
                _YAHOO_429_STREAK += 1
                backoff = min(
                    _YAHOO_COOLDOWN_BASE_SECONDS * (2 ** min(_YAHOO_429_STREAK - 1, 4)),
                    _YAHOO_COOLDOWN_MAX_SECONDS,
                )
                cooldown = retry_after if retry_after is not None else backoff
                _YAHOO_COOLDOWN_UNTIL = max(_YAHOO_COOLDOWN_UNTIL,
                                            time.monotonic() + cooldown)
                _YAHOO_COOLDOWN_REASON = "rate_limit"
                raise YahooRateLimitError(
                    f"Yahoo HTTP 429; cooldown {int(cooldown)}s; "
                    "no immediate alternate-host retry"
                )
            response.raise_for_status()
            payload = response.json()
            chart = payload.get("chart") or {}
            if chart.get("error"):
                detail = chart["error"]
                raise RuntimeError(
                    f"Yahoo chart error {detail.get('code', 'unknown')}: "
                    f"{str(detail.get('description', 'provider error'))[:140]}"
                )
            results = chart.get("result") or []
            if not results:
                raise ValueError("Yahoo chart response contained no result")
            result = results[0]
            timestamps = result.get("timestamp") or []
            quote_list = (result.get("indicators") or {}).get("quote") or []
            quote = quote_list[0] if quote_list else {}
            if not timestamps or not quote:
                raise ValueError("Yahoo chart response contained no timestamped OHLC data")
            frame = pd.DataFrame({
                "Open": quote.get("open", []),
                "High": quote.get("high", []),
                "Low": quote.get("low", []),
                "Close": quote.get("close", []),
                "Volume": quote.get("volume", []),
            }, index=pd.to_datetime(timestamps, unit="s", utc=True))
            frame.index.name = "Datetime"
            frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
            frame = frame[~frame.index.duplicated(keep="last")].sort_index()
            if frame.empty:
                raise ValueError("Yahoo chart response contained no complete OHLC candles")
            frame.attrs["source"] = "Yahoo Finance (chart API)"
            frame.attrs["symbol"] = YAHOO_SYMBOL
            frame.attrs["source_fetched_at_utc"] = datetime.now(timezone.utc).isoformat()
            frame.attrs["retrieved_at_utc"] = frame.attrs["source_fetched_at_utc"]
            _YAHOO_429_STREAK = 0
            _YAHOO_COOLDOWN_UNTIL = 0.0
            _YAHOO_COOLDOWN_REASON = None
            return frame
        except YahooRateLimitError:
            raise
        except Exception as exc:
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if host_index == 0 and status is not None and status < 500:
                break
    raise RuntimeError(
        f"Yahoo Finance chart API failed: "
        f"{type(last_error).__name__}: {str(last_error)[:180]}"
    ) from last_error


def _fetch_yahoo(tf: str, interval: str, period: str) -> pd.DataFrame:
    """Cached, single-flight Yahoo fetch with a process-wide 429 circuit breaker."""
    global _YAHOO_COOLDOWN_UNTIL, _YAHOO_COOLDOWN_REASON
    key = (tf.upper(), interval, period)
    with _YAHOO_CACHE_LOCK:
        now = time.monotonic()
        cached = _YAHOO_CACHE.get(key)
        ttl = _YAHOO_CACHE_TTL_SECONDS.get(tf.upper(), 60)
        cached_age = now - cached[0] if cached else None
        if cached and cached_age is not None and cached_age < ttl:
            frame = cached[1].copy(deep=True)
            frame.attrs = dict(cached[1].attrs)
            frame.attrs["cache_status"] = "hit"
            frame.attrs["cache_age_seconds"] = round(cached_age, 2)
            return frame
        if now < _YAHOO_COOLDOWN_UNTIL:
            remaining = int(_YAHOO_COOLDOWN_UNTIL - now)
            if cached:
                frame = cached[1].copy(deep=True)
                frame.attrs = dict(cached[1].attrs)
                frame.attrs["cache_status"] = "stale_if_error"
                frame.attrs["cache_age_seconds"] = round(cached_age or 0.0, 2)
                frame.attrs["stale_cache_fallback"] = True
                frame.attrs["last_fetch_error"] = f"Yahoo provider cooldown active ({remaining}s)"
                return frame
            message = f"Yahoo provider cooldown active ({remaining}s remaining); no cached candles are available"
            if _YAHOO_COOLDOWN_REASON == "rate_limit":
                raise YahooRateLimitError(message)
            raise YahooProviderCooldownError(message)
        try:
            frame = _fetch_yahoo_uncached(tf, interval, period)
        except YahooRateLimitError as exc:
            if cached:
                frame = cached[1].copy(deep=True)
                frame.attrs = dict(cached[1].attrs)
                frame.attrs["cache_status"] = "stale_if_error"
                frame.attrs["cache_age_seconds"] = round(cached_age or 0.0, 2)
                frame.attrs["stale_cache_fallback"] = True
                frame.attrs["last_fetch_error"] = str(exc)[:180]
                return frame
            raise
        except Exception as exc:
            _YAHOO_COOLDOWN_UNTIL = max(
                _YAHOO_COOLDOWN_UNTIL,
                time.monotonic() + _YAHOO_TRANSIENT_COOLDOWN_SECONDS,
            )
            _YAHOO_COOLDOWN_REASON = "transient_failure"
            if cached:
                frame = cached[1].copy(deep=True)
                frame.attrs = dict(cached[1].attrs)
                frame.attrs["cache_status"] = "stale_if_error"
                frame.attrs["cache_age_seconds"] = round(cached_age or 0.0, 2)
                frame.attrs["stale_cache_fallback"] = True
                frame.attrs["last_fetch_error"] = f"{type(exc).__name__}: {exc}"[:180]
                return frame
            raise
        frame.attrs["cache_status"] = "miss"
        frame.attrs["cache_age_seconds"] = 0.0
        frame.attrs["stale_cache_fallback"] = False
        _YAHOO_CACHE[key] = (time.monotonic(), frame.copy(deep=True))
        return frame



def redact_biquote_raw_observations(result: dict[str, Any]) -> dict[str, Any]:
    """Retain BiQuote quality metadata while preventing public raw OHLC redistribution.

    Call only after the complete source snapshots have been persisted internally.
    """
    provider = (result.get("providers") or {}).get("BiQuote")
    if isinstance(provider, dict):
        provider["observations"] = []
        provider["observations_redacted"] = True
        provider["redaction_reason"] = (
            "Raw BiQuote bars are retained internally; only provider quality "
            "and pairwise comparison metrics are exposed."
        )
        provider["observations_returned"] = 0
    return result


def _timed_provider_call(fetcher, *args) -> tuple[pd.DataFrame | None, dict[str, Any], str | None]:
    """Measure one provider call; request latency is not source-data freshness."""
    started_at = datetime.now(timezone.utc)
    started_mono = time.perf_counter()
    try:
        frame = fetcher(*args)
        completed_at = datetime.now(timezone.utc)
        timing = {
            "status": "succeeded" if frame is not None and not frame.empty else "empty",
            "started_at_utc": started_at.isoformat(),
            "completed_at_utc": completed_at.isoformat(),
            "request_duration_ms": round((time.perf_counter() - started_mono) * 1000.0, 2),
        }
        if frame is None or frame.empty:
            return None, timing, "provider_returned_no_candles"
        return frame, timing, None
    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        timing = {
            "status": "failed",
            "started_at_utc": started_at.isoformat(),
            "completed_at_utc": completed_at.isoformat(),
            "request_duration_ms": round((time.perf_counter() - started_mono) * 1000.0, 2),
            "error_type": type(exc).__name__,
        }
        detail = " ".join(str(exc).split())[:220]
        return None, timing, f"{type(exc).__name__}: {detail}"


def _comparison_sample_sufficiency(matched: int) -> str:
    """Describe the size of an agreement sample, not statistical proof of accuracy."""
    if matched < 10:
        return "insufficient_for_series_diagnostics"
    if matched < 100:
        return "short_window_diagnostic_only"
    if matched < 500:
        return "moderate_agreement_sample_not_accuracy_validation"
    return "larger_agreement_sample_still_not_forecast_validation"


def fetch_provider_evidence(timeframe: str, *,
                            now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Fetch timeframe-appropriate EUR/USD feeds with per-provider timings.

    Provider fetch wall time, cache age and candle age are kept distinct:
    - request_duration_ms: time spent calling the adapter (including a cache hit);
    - cache_age_seconds: age of the provider adapter's cached response;
    - quality.age_seconds: age of the latest completed candle at comparison time.
    """
    tf = timeframe.upper()
    if tf not in YAHOO_INTERVALS:
        raise ValueError(f"Unsupported comparison timeframe: {timeframe}")
    interval, period = YAHOO_INTERVALS[tf]
    if tf == "H4":
        fetchers = {
            "Twelve Data": (_fetch_h4_twelve, ()),
            "Yahoo Finance": (_fetch_h4_yahoo, ()),
            "Dukascopy": (_fetch_h4_dukascopy, ()),
        }
        for route in ("GBP", "JPY", "CHF"):
            fetchers[f"BiQuote synthetic {route} route"] = (
                _fetch_synthetic_route, (tf, route)
            )
    else:
        fetchers = {
            "Twelve Data": (_fetch_twelve, (tf,)),
            "Yahoo Finance": (_fetch_yahoo, (tf, interval, period)),
            "BiQuote": (biquote_data.fetch_candles, (tf,)),
        }
        if tf in {"M15", "H1"}:
            fetchers["Dukascopy"] = (dukascopy_data.fetch_candles, (tf,))
        if tf == "D1" and alpha_vantage.is_configured():
            fetchers["Alpha Vantage"] = (alpha_vantage.fetch_daily_candles, ())
        if tf == "D1":
            for route in ("GBP", "JPY", "CHF"):
                fetchers[f"BiQuote synthetic {route} route"] = (
                    _fetch_synthetic_route, (tf, route)
                )

    pool = ThreadPoolExecutor(
        max_workers=len(fetchers),
        thread_name_prefix="provider-audit",
    )
    submitted_at = datetime.now(timezone.utc)
    submitted_mono = time.perf_counter()
    futures = {
        name: pool.submit(_timed_provider_call, fetcher, *args)
        for name, (fetcher, args) in fetchers.items()
    }
    frames: dict[str, pd.DataFrame | None] = {
        name: None for name in fetchers
    }
    errors: dict[str, str | None] = {name: None for name in fetchers}
    timings: dict[str, dict[str, Any]] = {}
    done, pending = wait(
        list(futures.values()),
        timeout=PROVIDER_FETCH_TIMEOUT_SECONDS,
    )
    reverse_names = {future: name for name, future in futures.items()}
    for future in done:
        name = reverse_names[future]
        try:
            frame, timing, error = future.result()
            timings[name] = timing
            frames[name] = frame
            if error:
                errors[name] = f"{name} request failed: {error}"
        except Exception as exc:
            detail = " ".join(str(exc).split())[:220]
            errors[name] = f"{name} request failed: {type(exc).__name__}: {detail}"
            timings[name] = {
                "status": "failed",
                "started_at_utc": None,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "request_duration_ms": None,
                "error_type": type(exc).__name__,
            }
    for future in pending:
        name = reverse_names[future]
        future.cancel()
        elapsed_ms = round((time.perf_counter() - submitted_mono) * 1000.0, 2)
        timings[name] = {
            "status": "timeout",
            "submitted_at_utc": submitted_at.isoformat(),
            "completed_at_utc": None,
            "request_duration_ms": elapsed_ms,
            "deadline_seconds": PROVIDER_FETCH_TIMEOUT_SECONDS,
            "note": "Timed out at evidence deadline; Python worker may continue until adapter-level timeout/deadline.",
        }
        errors[name] = (
            f"{name} request exceeded {PROVIDER_FETCH_TIMEOUT_SECONDS:.0f}s provider-evidence deadline"
        )
    # Running Python threads cannot be force-killed. Every adapter therefore
    # has a separate short network timeout or its own maximum fetch deadline.
    pool.shutdown(wait=False, cancel_futures=True)

    additional = {
        name: frame for name, frame in frames.items()
        if name not in {"Twelve Data", "Yahoo Finance"}
    }
    comparison_started = time.perf_counter()
    result = compare_provider_frames(
        frames["Twelve Data"],
        frames["Yahoo Finance"],
        tf,
        now=now,
        additional_frames=additional,
    )
    result["comparison_duration_ms"] = round(
        (time.perf_counter() - comparison_started) * 1000.0, 1
    )
    for name, timing in timings.items():
        provider = result["providers"][name]
        provider["request_timing"] = timing
        provider["source_data_age_seconds"] = (
            (provider.get("quality") or {}).get("age_seconds")
        )
        provider["source_cache_age_seconds"] = provider.get("cache_age_seconds")
    for name, error in errors.items():
        if error:
            result["providers"][name]["error"] = error
            if "exceeded" in error or "Timeout" in error:
                result["providers"][name]["status"] = "timeout"

    configured_names = list(fetchers)
    optional_names = [
        name for name in configured_names
        if name.startswith("BiQuote synthetic ")
    ]
    required_names = [
        name for name in configured_names
        if name not in optional_names
    ]
    available_names = [
        name for name in configured_names
        if result["providers"][name]["status"] == "available"
    ]
    available_required_names = [
        name for name in required_names
        if result["providers"][name]["status"] == "available"
    ]
    result["configured_providers"] = configured_names
    result["required_providers"] = required_names
    result["optional_providers"] = optional_names
    result["provider_fetch_timeout_seconds"] = PROVIDER_FETCH_TIMEOUT_SECONDS
    result["provider_fetch_timings"] = timings
    result["retrieval_state"] = (
        "complete" if len(available_required_names) == len(required_names)
        else "partial" if available_required_names
        else "unavailable"
    )
    result["source_role_policy"] = {
        "M15": ["Twelve Data", "BiQuote", "Dukascopy historical", "Yahoo Finance"],
        "H1": ["Twelve Data", "BiQuote", "Dukascopy historical", "Yahoo Finance"],
        "H4": ["Twelve Data H1->H4", "Dukascopy H1->H4", "Yahoo Finance H1->H4", "BiQuote synthetic GBP/JPY/CHF routes"],
        "D1": ["Twelve Data", "Alpha Vantage FX_DAILY", "BiQuote", "Yahoo Finance", "BiQuote synthetic GBP/JPY/CHF UTC-day routes"],
    }
    if tf == "D1":
        result["source_usage"] = {
            "Alpha Vantage": alpha_vantage.usage_status()
        }
        if not alpha_vantage.is_configured():
            result["optional_source_status"] = {
                "Alpha Vantage": "not_configured"
            }
    matched = int(result["comparison"].get("matched_candles") or 0)
    result["comparison"]["sample_sufficiency"] = _comparison_sample_sufficiency(matched)
    result["comparison"]["accuracy_interpretation"] = (
        "Pairwise candle differences measure agreement only. They do not identify true market price or forecast accuracy. "
        "Forecast accuracy requires later realised targets and chronological out-of-sample evaluation."
    )
    if not available_required_names:
        result["comparison"]["status"] = "unavailable"
    return result
