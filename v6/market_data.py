"""V6 EUR/USD candle retrieval with documented and labelled provider fallbacks.

Twelve Data is the primary research feed. Dukascopy and Yahoo Finance provide
independent historical fallbacks. None of these midpoint research feeds is an
executable broker bid/ask quote or fill price.
"""
from __future__ import annotations

from datetime import datetime, timezone
import os
from threading import Lock
from time import monotonic
from typing import Any

import pandas as pd

from .data_quality import DataQuality, normalise_candles, resample_completed
from .twelvedata import TwelveDataError, fetch_candles as fetch_twelve_data_candles
from . import dukascopy_data


SYMBOL = "EURUSD=X"
SOURCE = "Twelve Data primary; Dukascopy historical M15/H1 fallback; Yahoo Finance fallback; certified BiQuote synthetic-cross H4/D1 fallback; persisted snapshot last resort; Alpha Vantage D1 comparison-only"
# Short-lived process cache reduces duplicate provider calls and softens rate limits.
_CACHE_TTL_SECONDS = {"15m": 60, "60m": 300, "1d": 3600}
_cache: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}
_cache_lock = Lock()
INTERVALS = {
    "M15": ("15m", "60d"),
    "H1": ("60m", "60d"),
    "D1": ("1d", "max"),
}


class MarketDataError(RuntimeError):
    """Raised when the upstream provider cannot supply usable candle data."""


def _is_stale_cache_fallback(frame: pd.DataFrame | None) -> bool:
    """Identify cached fallback data that must not block fresher providers."""
    if frame is None or frame.empty:
        return False
    attrs = getattr(frame, "attrs", {}) or {}
    return bool(
        attrs.get("stale_cache_fallback")
        or attrs.get("cache_status") in {"stale_if_error", "stale_persisted"}
        or attrs.get("market_data_cache_status") == "stale_if_error"
    )


def _latest_candle_open(frame: pd.DataFrame | None) -> pd.Timestamp | None:
    """Return the latest candle-open timestamp without changing its value."""
    if frame is None or frame.empty:
        return None
    try:
        stamp = pd.Timestamp(frame.index[-1])
        return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    except (TypeError, ValueError, OverflowError):
        return None


def _prefer_fresher_frame(
    current: pd.DataFrame | None,
    candidate: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Keep the source with the newest completed-candle timestamp.

    On equal timestamps, prefer a freshly retrieved provider response over a
    stale-if-error cache. If the candidate is unusable, retain the current
    frame so an explicitly flagged stale fallback remains available for
    diagnostics when every live source fails.
    """
    if candidate is None or candidate.empty:
        return current
    if current is None or current.empty:
        return candidate

    current_stamp = _latest_candle_open(current)
    candidate_stamp = _latest_candle_open(candidate)
    if current_stamp is not None and candidate_stamp is not None:
        if candidate_stamp > current_stamp:
            return candidate
        if candidate_stamp < current_stamp:
            return current
    elif candidate_stamp is not None:
        return candidate
    elif current_stamp is not None:
        return current

    if _is_stale_cache_fallback(current) and not _is_stale_cache_fallback(candidate):
        return candidate
    return current


def _load_persisted_candles(timeframe: str) -> pd.DataFrame | None:
    """Return last-known provider candles from Supabase, explicitly as stale fallback."""
    try:
        from .intelligence.store import IntelligenceStore

        store = IntelligenceStore(request_timeout=2.0)
        snapshot = store.latest_market_snapshot(
            symbol="EUR/USD",
            timeframe=timeframe,
        )
        if not snapshot:
            return None
        rows = snapshot.get("observations") or []
        frame = pd.DataFrame(rows)
        required = {"time", "open", "high", "low", "close"}
        if frame.empty or not required.issubset(frame.columns):
            return None
        frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
        for column in ("open", "high", "low", "close"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["time", "open", "high", "low", "close"])
        frame = frame.set_index("time").sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        if frame.empty:
            return None
        frame = frame.rename(columns={
            "open": "Open", "high": "High", "low": "Low", "close": "Close"
        })
        fetched_at = str(snapshot.get("retrieved_at") or "")
        try:
            age = max(
                0.0,
                (datetime.now(timezone.utc) - pd.Timestamp(fetched_at).to_pydatetime()).total_seconds(),
            ) if fetched_at else None
        except (TypeError, ValueError):
            age = None
        frame.attrs.update({
            "source": snapshot.get("provider") or "persisted_provider_snapshot",
            "symbol": "EUR/USD",
            "source_fetched_at_utc": fetched_at or None,
            "retrieved_at_utc": fetched_at or None,
            "cache_status": "stale_persisted",
            "cache_age_seconds": age,
            "stale_cache_fallback": True,
            "persistent_snapshot_id": snapshot.get("snapshot_id"),
            "persistent_snapshot_provider_family": snapshot.get("provider_family"),
            "persistent_snapshot_observation_count": len(frame),
        })
        return frame
    except Exception:
        # Persistence is an outage fallback, never a dependency of live feed use.
        return None


def _download(interval: str, period: str) -> pd.DataFrame:
    """Download through shared provider caches with labelled independent fallbacks."""
    key = (interval, period)
    now_mono = monotonic()
    with _cache_lock:
        cached = _cache.get(key)
        if cached and now_mono - cached[0] <= _CACHE_TTL_SECONDS.get(interval, 60):
            frame = cached[1].copy(deep=True)
            frame.attrs = dict(cached[1].attrs)
            frame.attrs["market_data_cache_status"] = "hit"
            frame.attrs["market_data_cache_age_seconds"] = round(now_mono - cached[0], 2)
            return frame
    frame = None
    provider_error = None
    # Prefer Twelve Data when configured. If unavailable or rate-limited,
    # try Dukascopy historical data, then Yahoo as a best-effort fallback.
    if os.getenv("TWELVE_DATA_KEY", "").strip():
        tf = {"15m": "M15", "60m": "H1", "1d": "D1"}.get(interval)
        try:
            frame = fetch_twelve_data_candles(tf)
            frame.attrs["source"] = "Twelve Data"
        except (TwelveDataError, ValueError) as exc:
            provider_error = str(exc)
            # Provider adapters own their cooldowns. Do not place a market-wide
            # cooldown here: it would block independent fallbacks even while
            # Twelve Data alone is rate-limited.


    # Dukascopy is an independent historical research feed. It is not
    # represented as a streaming/live quote source. Prefer it to Yahoo when
    # the primary feed is unavailable or only has stale-if-error data.
    if interval in {"15m", "60m"} and (
        frame is None or _is_stale_cache_fallback(frame)
    ):
        try:
            duka_frame = dukascopy_data.fetch_candles({"15m": "M15", "60m": "H1"}[interval])
            frame = _prefer_fresher_frame(frame, duka_frame)
        except Exception as exc:
            provider_error = provider_error or (
                f"Dukascopy request failed: {type(exc).__name__}"
            )

    if frame is None or _is_stale_cache_fallback(frame):
        try:
            # Reuse the exact same Yahoo adapter/cache/circuit-breaker as
            # provider comparison. Separate yfinance and chart-API callers used
            # to bypass each other's cooldowns and duplicate rate-limited calls.
            from .provider_comparison import _fetch_yahoo

            tf = {"15m": "M15", "60m": "H1", "1d": "D1"}.get(interval)
            if tf in {"M15", "H1"}:
                yahoo_frame = _fetch_yahoo(tf, interval, period)
            elif tf == "D1":
                yahoo_frame = _fetch_yahoo(tf, interval, "5y")
            else:
                raise MarketDataError(f"Yahoo fallback does not support {tf}")
            frame = _prefer_fresher_frame(frame, yahoo_frame)
        except Exception as exc:
            provider_error = provider_error or (
                f"Yahoo request failed: {type(exc).__name__}: {' '.join(str(exc).split())[:160]}"
            )

    if frame is None or frame.empty or _is_stale_cache_fallback(frame):
        tf = {"15m": "M15", "60m": "H1", "1d": "D1"}.get(interval)
        if tf:
            persisted_frame = _load_persisted_candles(tf)
            frame = _prefer_fresher_frame(frame, persisted_frame)
            if frame is not None and _is_stale_cache_fallback(frame) and provider_error:
                frame.attrs.setdefault("last_fetch_error", provider_error)

    if frame is None or frame.empty:
        raise MarketDataError(provider_error or f"{SOURCE} returned no {interval} candles")
    frame.attrs["market_data_cache_status"] = "miss"
    frame.attrs["market_data_cache_age_seconds"] = 0.0
    with _cache_lock:
        _cache[key] = (monotonic(), frame.copy(deep=True))
    return frame


def _fetch_synthetic_timeframe(
    timeframe: str,
    *,
    now: pd.Timestamp,
    minimum_candles: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one archived, coverage-certified synthetic route for an OHLC fallback."""
    from .synthetic_provider import fetch_candles as fetch_synthetic_candles

    raw = fetch_synthetic_candles(
        timeframe,
        limit=min(5000, max(600, minimum_candles * 2)),
        now=now,
    )
    source = str(raw.attrs.get("source") or "BiQuote synthetic EUR/USD cross")
    candles, quality = normalise_candles(
        raw, timeframe, source, now=now, minimum_candles=minimum_candles
    )
    report = quality.as_dict()
    report["source_role"] = "certified_derived_market_data_fallback"
    report["source_independence_status"] = raw.attrs.get(
        "source_independence_status", "not_verified_by_route_diversity"
    )
    report["synthetic_route"] = raw.attrs.get("synthetic_route")
    report["route_selection"] = raw.attrs.get("route_selection")
    if timeframe.upper() == "D1":
        report["session_boundary"] = (
            "UTC calendar day; not verified against every broker's New York-close D1 candle"
        )
        report["broker_alignment_verified"] = False
    else:
        report["session_boundary"] = "UTC-aligned 4-hour bucket"
        report["broker_alignment_verified"] = False
    return candles, report



def _resolve_h4_candidates(
    *, now: pd.Timestamp, minimum_candles: int,
    base_h1: tuple[pd.DataFrame, DataQuality] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate bounded H1-derived and certified synthetic H4 peer candidates.

    Selection is lexicographic: eligible first, newest completed close next,
    then history depth. No provider priority score, averaging or row mixing.
    """
    candidates: list[tuple[pd.DataFrame, dict[str, Any]]] = []

    def add_h1(label: str, raw: pd.DataFrame | None, known_quality: DataQuality | None = None) -> None:
        if raw is None or raw.empty:
            return
        try:
            source = str(raw.attrs.get("source") or label)
            clean, calculated_q = normalise_candles(
                raw, "H1", source, now=now,
                minimum_candles=minimum_candles * 4,
            )
            base_q = known_quality or calculated_q
            h4 = resample_completed(clean, "H1", "H4", now=now)
            last_close = h4.index[-1] + pd.Timedelta(hours=4) if not h4.empty else None
            age = max(0.0, (now - last_close).total_seconds()) if last_close is not None else None
            stale = age is None or age > pd.Timedelta(hours=6).total_seconds()
            stale_cache = _is_stale_cache_fallback(raw)
            eligible = bool(
                len(h4) >= minimum_candles and base_q.ready and not stale
                and not stale_cache and last_close is not None and last_close <= now
            )
            reasons = list(base_q.reasons)
            if len(h4) < minimum_candles: reasons.append("insufficient_h4_history")
            if stale: reasons.append("stale_or_missing_completed_h4")
            if stale_cache: reasons.append("stale_cache_fallback")
            if last_close is not None and last_close > now: reasons.append("future_completed_close")
            h4.attrs = dict(raw.attrs)
            h4.attrs.update({"source": source, "provider_family": raw.attrs.get("provider_family", label.lower().replace(" ", "_"))})
            report = {
                "source": source, "provider_family": h4.attrs.get("provider_family"),
                "source_role": "peer_selected_market_data_source",
                "candle_count": int(len(h4)),
                "last_candle_close_utc": last_close.isoformat() if last_close is not None else None,
                "age_seconds": age, "stale": stale, "ready": eligible,
                "eligible": eligible, "reasons": list(dict.fromkeys(reasons)),
                "base_quality": base_q.as_dict(),
                "source_fetched_at_utc": raw.attrs.get("source_fetched_at_utc"),
                "retrieved_at_utc": raw.attrs.get("retrieved_at_utc"),
                "cache_status": raw.attrs.get("cache_status"),
                "cache_age_seconds": raw.attrs.get("cache_age_seconds"),
                "missing_interval_count": base_q.missing_interval_count,
                "history_depth": int(len(h4)),
            }
            candidates.append((h4, report))
        except Exception as exc:
            candidates.append((pd.DataFrame(), {
                "source": label, "eligible": False, "ready": False,
                "reasons": [f"candidate_validation_failed:{type(exc).__name__}"],
            }))

    provided_source = None
    if base_h1 is not None:
        provided_source = str(base_h1[0].attrs.get("source") or "")
        add_h1(provided_source or "provided H1 source", base_h1[0], base_h1[1])
    # The fallback cascade may have returned Yahoo or Dukascopy. Fetch Twelve
    # Data independently when configured so it still enters the peer set.
    if (provided_source or "").strip().lower() != "twelve data":
        try:
            if os.getenv("TWELVE_DATA_KEY", "").strip():
                raw = fetch_twelve_data_candles("H1")
                raw.attrs["source"] = "Twelve Data"
                raw.attrs.setdefault("provider_family", "twelve_data")
                add_h1("Twelve Data", raw)
        except Exception:
            pass

    # Independent optional candidates are isolated: one provider failure does
    # not prevent the others from being considered.
    try:
        raw = dukascopy_data.fetch_candles("H1")
        raw.attrs.setdefault("source", "Dukascopy")
        raw.attrs.setdefault("provider_family", "dukascopy")
        add_h1("Dukascopy", raw)
    except Exception:
        pass
    try:
        from .provider_comparison import _fetch_yahoo
        raw = _fetch_yahoo("H1", "60m", "60d")
        raw.attrs.setdefault("source", "Yahoo Finance")
        raw.attrs.setdefault("provider_family", "yahoo")
        add_h1("Yahoo Finance", raw)
    except Exception:
        pass
    try:
        synthetic, synthetic_quality = _fetch_synthetic_timeframe(
            "H4", now=now, minimum_candles=minimum_candles
        )
        raw_attrs = dict(synthetic.attrs)
        last_close = synthetic.index[-1] + pd.Timedelta(hours=4) if not synthetic.empty else None
        age = max(0.0, (now - last_close).total_seconds()) if last_close is not None else None
        stale = age is None or age > pd.Timedelta(hours=6).total_seconds()
        eligible = bool(
            synthetic_quality.get("ready") and not stale
            and not _is_stale_cache_fallback(synthetic)
            and last_close is not None and last_close <= now
        )
        synthetic.attrs.update({
            "source": synthetic_quality.get("source", "BiQuote synthetic EUR/USD cross"),
            "provider_family": "biquote_currency_cross",
        })
        synthetic_quality.update({
            "provider_family": "biquote_currency_cross",
            "source_role": "peer_selected_market_data_source",
            "eligible": eligible, "ready": eligible, "stale": stale,
            "age_seconds": age,
            "last_candle_close_utc": last_close.isoformat() if last_close is not None else None,
            "history_depth": int(len(synthetic)),
            "reasons": list(synthetic_quality.get("reasons", [])) + (["stale_or_missing_completed_h4"] if stale else []),
            "source_fetched_at_utc": raw_attrs.get("source_fetched_at_utc"),
            "retrieved_at_utc": raw_attrs.get("retrieved_at_utc"),
            "cache_status": raw_attrs.get("cache_status"),
            "cache_age_seconds": raw_attrs.get("cache_age_seconds"),
        })
        candidates.append((synthetic, synthetic_quality))
    except Exception as exc:
        candidates.append((pd.DataFrame(), {
            "source": "BiQuote synthetic EUR/USD cross",
            "provider_family": "biquote_currency_cross",
            "eligible": False, "ready": False,
            "reasons": [f"synthetic_unavailable:{type(exc).__name__}"],
        }))

    eligible = [(frame, report) for frame, report in candidates if report.get("eligible") and not frame.empty]
    # No fabricated score: freshness then coverage/depth then stable source name.
    eligible.sort(key=lambda item: (
        item[1].get("last_candle_close_utc") or "",
        int(item[1].get("history_depth") or 0),
        str(item[1].get("source") or ""),
    ), reverse=True)
    if eligible:
        selected, report = eligible[0]
    else:
        usable = [(frame, report) for frame, report in candidates if not frame.empty]
        if not usable:
            raise MarketDataError("No H4 candidate returned usable completed candles")
        usable.sort(key=lambda item: (
            item[1].get("last_candle_close_utc") or "",
            int(item[1].get("history_depth") or 0),
        ), reverse=True)
        selected, report = usable[0]
    alternatives = [dict(item[1]) for item in candidates]
    report = dict(report)
    report.update({
        "timeframe": "H4",
        "source": report.get("source", selected.attrs.get("source", "unknown")),
        "source_role": "peer_selected_market_data_source",
        "provider_family": selected.attrs.get("provider_family", report.get("provider_family")),
        "synthetic_route": selected.attrs.get("synthetic_route"),
        "alternatives_considered": alternatives,
        "selection_rule": "eligible > newest completed H4 close > history depth > stable source name",
        "source_independence_status": (
            "single_biquote_upstream_family_not_independent_routes"
            if report.get("provider_family") == "biquote_currency_cross"
            else "provider_family_distinct"
        ),
    })
    # Exact completed-candle timestamp joins only; no interpolation or OHLC
    # blending. Disagreement is reported, not used as an automatic rejection.
    discrepancies = []
    for other_frame, other_report in candidates:
        if other_frame.empty or other_report.get("source") == report.get("source"):
            continue
        common = selected.index.intersection(other_frame.index)
        if common.empty:
            continue
        left = pd.to_numeric(selected.loc[common, "close"], errors="coerce")
        right = pd.to_numeric(other_frame.loc[common, "close"], errors="coerce")
        gaps = (left - right).abs().dropna() / 0.0001
        if gaps.empty:
            continue
        latest_stamp = common[-1]
        latest_gap = float(gaps.loc[latest_stamp]) if latest_stamp in gaps.index else None
        discrepancies.append({
            "source": other_report.get("source"),
            "provider_family": other_report.get("provider_family"),
            "matched_completed_candles": int(len(gaps)),
            "latest_matched_candle_open_utc": latest_stamp.isoformat(),
            "latest_close_difference_pips": latest_gap,
            "max_close_difference_pips": float(gaps.max()),
            "above_provisional_tolerance": bool(latest_gap is not None and latest_gap > 1.5),
            "tolerance_pips": 1.5,
            "join_policy": "exact_completed_candle_open_timestamp",
        })
    report["pairwise_discrepancies"] = discrepancies
    return selected, report

def fetch_timeframe(
    timeframe: str,
    *,
    now: pd.Timestamp | None = None,
    minimum_candles: int = 100,
    base_h1: tuple[pd.DataFrame, DataQuality] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch and validate one timeframe; H4 is aggregated from H1 candles.

    D1 is kept in the provider's daily-session convention. Its session
    boundary is not claimed to match every MT5 broker's daily candle.
    """
    tf = timeframe.upper()
    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")

    if tf == "H4":
        candles, quality = _resolve_h4_candidates(
            now=current, minimum_candles=minimum_candles, base_h1=base_h1,
        )
    else:
        if tf not in INTERVALS:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        interval, period = INTERVALS[tf]
        primary_error = None
        candles = pd.DataFrame(columns=["open", "high", "low", "close"])
        quality = None
        if tf == "D1":
            try:
                raw = _download(interval, period)
                source_used = raw.attrs.get("source", "unknown")
                candles, q = normalise_candles(
                    raw, tf, source_used, now=current,
                    minimum_candles=minimum_candles,
                )
                quality = q.as_dict()
            except Exception as exc:
                primary_error = f"{type(exc).__name__}:{str(exc)[:160]}"
            # UTC-calendar BiQuote D1 bars are retained in provider evidence only.
            # They are not interchangeable with provider/broker daily sessions.
            if quality is None:
                raise MarketDataError(
                    "D1 direct provider unavailable; UTC-calendar synthetic D1 is diagnostic-only"
                )
            quality["synthetic_daily_policy"] = "diagnostic_only_unaligned_daily_reference"
            quality["broker_alignment_verified"] = False
            quality.setdefault(
                "session_boundary",
                "provider-defined daily session; broker alignment not verified",
            )
        else:
            raw = _download(interval, period)
            source_used = raw.attrs.get("source", "unknown")
            candles, q = normalise_candles(
                raw, tf, source_used, now=current, minimum_candles=minimum_candles
            )
            quality = q.as_dict()

    if candles.empty:
        raise MarketDataError(f"No completed {tf} candles available")
    return candles, {
        "symbol": SYMBOL,  # legacy identifier retained for client compatibility
        "normalized_symbol": "EUR/USD",
        "provider_symbol": candles.attrs.get("symbol", SYMBOL),
        "timeframe": tf,
        "source": quality.get("source", "unknown"),
        "selected_source": quality.get("source", "unknown"),
        "provider_family": quality.get("provider_family", candles.attrs.get("provider_family")),
        "synthetic_route": quality.get("synthetic_route", candles.attrs.get("synthetic_route")),
        "source_role": quality.get("source_role", "provider_selected_market_data"),
        "alternatives_considered": quality.get("alternatives_considered", []),
        "pairwise_discrepancies": quality.get("pairwise_discrepancies", []),
        "last_completed_candle_close_utc": quality.get("last_candle_close_utc"),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_fetched_at_utc": quality.get("source_fetched_at_utc", candles.attrs.get("source_fetched_at_utc")),
        "provider_cache_status": candles.attrs.get("cache_status", "unknown"),
        "provider_cache_age_seconds": candles.attrs.get("cache_age_seconds"),
        "provider_api_credits_used": candles.attrs.get("api_credits_used"),
        "provider_api_credits_left": candles.attrs.get("api_credits_left"),
        "persistent_snapshot_id": candles.attrs.get("persistent_snapshot_id"),
        "persistent_snapshot_provider_family": candles.attrs.get("persistent_snapshot_provider_family"),
        "market_data_cache_status": candles.attrs.get("market_data_cache_status", "unknown"),
        "market_data_cache_age_seconds": candles.attrs.get("market_data_cache_age_seconds"),
        "stale_cache_fallback": bool(
            candles.attrs.get("stale_cache_fallback")
            or candles.attrs.get("market_data_cache_status") == "stale_if_error"
        ),
        "quality": quality,
        "limitations": [
            "Free third-party research feed; availability and history limits may change.",
            "Not a broker quote; spread, slippage and executable prices are unavailable.",
            "Provider data may be delayed, revised, rate-limited or temporarily unavailable.",
        ],
    }


def fetch_market_snapshot(
    timeframes: tuple[str, ...] = ("M15", "H1", "H4", "D1"),
    *,
    minimum_candles: int = 100,
    include_candles: bool = True,
) -> dict[str, Any]:
    """Fetch provider intervals concurrently, derive H4 from H1, and report failures."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    result: dict[str, Any] = {
        "symbol": SYMBOL,
        "source": SOURCE,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeframes": {},
    }
    requested = tuple(dict.fromkeys(tf.upper() for tf in timeframes))
    provider_jobs = {
        tf: INTERVALS[tf]
        for tf in requested
        if tf in ("M15", "H1", "D1")
    }
    raw_frames: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}

    # Parallelize independent provider calls; H4 is derived locally from H1.
    with ThreadPoolExecutor(max_workers=max(1, len(provider_jobs))) as pool:
        futures = {
            pool.submit(_download, *interval): tf
            for tf, interval in provider_jobs.items()
        }
        for future in as_completed(futures):
            tf = futures[future]
            try:
                raw_frames[tf] = future.result()
            except (MarketDataError, ValueError) as exc:
                errors[tf] = str(exc)
            except Exception as exc:
                errors[tf] = f"Provider request failed: {type(exc).__name__}"

    h1_base: tuple[pd.DataFrame, DataQuality] | None = None
    if "H1" in raw_frames:
        h1_source = raw_frames["H1"].attrs.get("source", "unknown")
        h1_clean, h1_quality = normalise_candles(
            raw_frames["H1"], "H1", h1_source, minimum_candles=minimum_candles
        )
        h1_base = (h1_clean, h1_quality)

    for tf in requested:
        try:
            if tf == "H4":
                # H4 resolution owns peer-source arbitration. An unavailable
                # H1 request must not prevent certified H4 candidates.
                candles, metadata = fetch_timeframe(
                    "H4", minimum_candles=minimum_candles, base_h1=h1_base
                )
            elif tf in errors:
                raise MarketDataError(errors[tf])
            elif tf in raw_frames:
                source_used = raw_frames[tf].attrs.get("source", "unknown")
                candles, q = normalise_candles(
                    raw_frames[tf], tf, source_used, minimum_candles=minimum_candles
                )
                quality = q.as_dict()
                if tf == "D1":
                    quality["session_boundary"] = f"{source_used} provider-defined daily session"
                    quality["broker_alignment_verified"] = False
                metadata = {
                    "symbol": SYMBOL,
                    "timeframe": tf,
                    "source": source_used,
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source_fetched_at_utc": raw_frames[tf].attrs.get("source_fetched_at_utc"),
                    "provider_cache_status": raw_frames[tf].attrs.get("cache_status", "unknown"),
                    "persistent_snapshot_id": raw_frames[tf].attrs.get("persistent_snapshot_id"),
                    "persistent_snapshot_provider_family": raw_frames[tf].attrs.get("persistent_snapshot_provider_family"),
                    "provider_cache_age_seconds": raw_frames[tf].attrs.get("cache_age_seconds"),
                    "market_data_cache_status": raw_frames[tf].attrs.get("market_data_cache_status", "unknown"),
                    "market_data_cache_age_seconds": raw_frames[tf].attrs.get("market_data_cache_age_seconds"),
                    "stale_cache_fallback": bool(
                        raw_frames[tf].attrs.get("stale_cache_fallback")
                        or raw_frames[tf].attrs.get("market_data_cache_status") == "stale_if_error"
                    ),
                    "quality": quality,
                    "limitations": [
                        "Free third-party research feed; availability and history limits may change.",
                        "Not a broker quote; spread, slippage and executable prices are unavailable.",
                        "Provider data may be delayed, revised, rate-limited or temporarily unavailable.",
                    ],
                }
            else:
                raise ValueError(f"Unsupported timeframe: {tf}")

            item = {
                "status": (
                    "ready" if metadata["quality"]["ready"]
                    else "market_closed" if metadata["quality"].get("market_session_status") != "open"
                    else "not_ready"
                ),
                "metadata": metadata,
            }
            if include_candles:
                item["candles"] = [
                    {
                        "time": timestamp.isoformat(),
                        "open": float(row.open),
                        "high": float(row.high),
                        "low": float(row.low),
                        "close": float(row.close),
                    }
                    for timestamp, row in candles.iterrows()
                ]
            result["timeframes"][tf] = item
        except (MarketDataError, ValueError) as exc:
            result["timeframes"][tf] = {
                "status": "unavailable",
                "error": str(exc),
                **({"candles": []} if include_candles else {}),
            }
    return result
