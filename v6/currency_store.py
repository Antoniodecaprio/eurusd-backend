"""Supabase-backed append-only archive for observed currency cross rates.

This is deliberately best-effort: archive outages never prevent the standalone
currency model or any existing Forecast Arena model from running.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import logging
import os
from typing import Any

import pandas as pd
import requests

logger = logging.getLogger("eurusd_v6.currency_store")
TABLE = "currency_observations"
PAGE_SIZE = 1000
MAX_ARCHIVE_ROWS_PER_PAIR = 50000
UPSERT_CHUNK = 500


def _config() -> tuple[str, str] | None:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    return (url, key) if url and key else None


def _headers(key: str, write: bool = False) -> dict[str, str]:
    result = {"apikey": key, "Authorization": f"Bearer {key}"}
    if write:
        result.update({
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates,return=minimal",
        })
    return result


def _timeframe_interval(timeframe: str) -> pd.Timedelta:
    intervals = {
        "M15": pd.Timedelta(minutes=15),
        "H1": pd.Timedelta(hours=1),
        "H4": pd.Timedelta(hours=4),
        "D1": pd.Timedelta(days=1),
    }
    try:
        return intervals[str(timeframe).upper()]
    except KeyError as exc:
        raise ValueError("currency_archive_timeframe_unsupported") from exc


def _latest_pair_watermark(
    url: str,
    key: str,
    pair: str,
    timeframe: str,
    provider_family: str,
) -> pd.Timestamp | None:
    """Read the newest archived bar for one pair and provider lineage."""
    response = requests.get(
        f"{url}/rest/v1/{TABLE}",
        params={
            "select": "observed_at",
            "pair": f"eq.{pair}",
            "timeframe": f"eq.{timeframe.upper()}",
            "provider_family": f"eq.{provider_family}",
            "order": "observed_at.desc",
            "limit": "1",
        },
        headers=_headers(key),
        timeout=(3, 8),
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise ValueError("currency_archive_watermark_response_not_list")
    if not rows:
        return None
    stamp = pd.to_datetime(rows[0].get("observed_at"), utc=True, errors="coerce")
    if pd.isna(stamp):
        raise ValueError("currency_archive_watermark_timestamp_invalid")
    return pd.Timestamp(stamp)


def persist_currency_histories(
    histories: dict[str, pd.Series],
    metadata: dict[str, dict[str, Any]],
    timeframe: str,
    *,
    max_workers: int = 4,
    revision_overlap_bars: int = 2,
) -> dict[str, Any]:
    """Append new completed observations; upsert only a small recent revision overlap.

    A first-time provider lineage receives its available history once. Later
    runs read one per-pair watermark and persist only the latest small overlap
    plus genuinely new bars, preventing repeated 5,000-row Supabase upserts.
    """
    config = _config()
    if not config:
        return {"status": "not_configured", "persisted_rows": 0}
    tf = str(timeframe).upper()
    interval = _timeframe_interval(tf)
    overlap = max(1, min(10, int(revision_overlap_bars)))
    url, key = config
    captured_at = datetime.now(timezone.utc).isoformat()

    def write_pair(item: tuple[str, pd.Series]) -> tuple[str, int, int, int, str | None]:
        pair, series = item
        meta = metadata.get(pair, {})
        provider = str(meta.get("provider", "unknown"))[:80]
        provider_source = str(meta.get("provider_source", "unknown"))[:160]
        family = str(meta.get("provider_family", "unknown"))[:40]
        try:
            watermark = _latest_pair_watermark(url, key, pair, tf, family)
        except Exception as exc:
            logger.warning(
                "Currency archive watermark lookup failed for %s/%s: %s",
                pair, family, type(exc).__name__,
            )
            return pair, 0, 0, 0, f"watermark:{type(exc).__name__}"

        clean = pd.to_numeric(series, errors="coerce").dropna().sort_index()
        rows = []
        skipped = 0
        if watermark is not None:
            threshold = watermark - interval * (overlap - 1)
        else:
            threshold = None

        for stamp, value in clean.items():
            if not pd.notna(value) or not float(value) > 0:
                continue
            ts = pd.Timestamp(stamp)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            if threshold is not None and ts < threshold:
                skipped += 1
                continue
            rows.append({
                "pair": pair, "timeframe": tf,
                "observed_at": ts.isoformat(), "close": float(value),
                "provider": provider, "provider_source": provider_source,
                "provider_family": family, "captured_at": captured_at,
            })
        if not rows:
            return pair, 0, 0, skipped, None
        persisted = 0
        try:
            for offset in range(0, len(rows), UPSERT_CHUNK):
                chunk = rows[offset:offset + UPSERT_CHUNK]
                response = requests.post(
                    f"{url}/rest/v1/{TABLE}",
                    params={"on_conflict": "pair,timeframe,observed_at,provider_family"},
                    headers=_headers(key, write=True), json=chunk, timeout=(3, 12),
                )
                response.raise_for_status()
                persisted += len(chunk)
            return pair, persisted, len(rows), skipped, None
        except Exception as exc:
            logger.warning("Currency archive write failed for %s: %s", pair, type(exc).__name__)
            return pair, persisted, len(rows), skipped, type(exc).__name__

    workers = max(1, min(int(max_workers), 4, len(histories) or 1))
    total = attempted = skipped_existing = 0
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="currency-archive-write") as pool:
        futures = [pool.submit(write_pair, item) for item in histories.items()]
        for future in as_completed(futures):
            pair, persisted, pair_attempted, skipped, error = future.result()
            total += persisted
            attempted += pair_attempted
            skipped_existing += skipped
            if error:
                errors[pair] = error
    return {
        "status": "partial" if errors else "available",
        "persisted_rows": total,
        "attempted_rows": attempted,
        "skipped_pre_watermark_rows": skipped_existing,
        "revision_overlap_bars": overlap,
        "pair_write_errors": errors,
        "write_concurrency": workers,
        "table": TABLE,
    }


def load_currency_histories(
    pairs: list[str], timeframe: str, *,
    start_at: Any | None = None, end_at: Any | None = None,
    max_rows_per_pair: int = 3000, max_workers: int = 4,
    preferred_provider_families: dict[str, str] | None = None,
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Load a bounded time window concurrently without weakening timestamp rules."""
    config = _config()
    if not config:
        return {}, {"status": "not_configured", "loaded_rows": 0}
    url, key = config
    lower = pd.Timestamp(start_at) if start_at is not None else None
    upper = pd.Timestamp(end_at) if end_at is not None else None
    if lower is not None:
        lower = lower.tz_localize("UTC") if lower.tzinfo is None else lower.tz_convert("UTC")
    if upper is not None:
        upper = upper.tz_localize("UTC") if upper.tzinfo is None else upper.tz_convert("UTC")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("archive_window_start_after_end")
    row_cap = max(1, min(int(max_rows_per_pair), MAX_ARCHIVE_ROWS_PER_PAIR))

    def read_pair(pair: str) -> tuple[str, pd.Series | None, int, str | None, str | None]:
        rows: list[dict[str, Any]] = []
        pages = 0
        try:
            for offset in range(0, row_cap, PAGE_SIZE):
                end = offset + PAGE_SIZE - 1
                params = {
                    "select": "observed_at,close,captured_at,provider_family",
                    "pair": f"eq.{pair}",
                    "timeframe": f"eq.{timeframe.upper()}",
                    **(
                        {"provider_family": f"eq.{preferred_provider_families[pair]}"}
                        if preferred_provider_families and preferred_provider_families.get(pair)
                        else {}
                    ),
                    **({"and": f"(observed_at.gte.{lower.isoformat()},observed_at.lte.{upper.isoformat()})"} if lower is not None and upper is not None else {}),
                    **({"observed_at": f"gte.{lower.isoformat()}"} if lower is not None and upper is None else {}),
                    **({"observed_at": f"lte.{upper.isoformat()}"} if upper is not None and lower is None else {}),
                    "order": "observed_at.asc",
                    "limit": str(PAGE_SIZE),
                }
                response = requests.get(
                    f"{url}/rest/v1/{TABLE}", params=params,
                    headers={**_headers(key), "Range-Unit": "items", "Range": f"{offset}-{end}"},
                    timeout=(3, 12),
                )
                response.raise_for_status()
                page = response.json()
                if not isinstance(page, list):
                    raise ValueError("archive_response_not_list")
                pages += 1
                rows.extend(page)
                if len(page) < PAGE_SIZE:
                    break
            if not rows:
                return pair, None, pages, None, None
            frame = pd.DataFrame(rows)
            if "provider_family" not in frame.columns:
                frame["provider_family"] = "unknown"
            frame["provider_family"] = frame["provider_family"].fillna("unknown").astype(str)
            frame["captured_at"] = pd.to_datetime(frame["captured_at"], utc=True, errors="coerce")
            frame["observed_at_parsed"] = pd.to_datetime(
                frame["observed_at"], utc=True, errors="coerce"
            )
            frame["close_parsed"] = pd.to_numeric(frame["close"], errors="coerce")
            valid = (
                frame["observed_at_parsed"].notna()
                & frame["close_parsed"].notna()
                & (frame["close_parsed"] > 0)
            )
            frame = frame.loc[valid].copy()
            if frame.empty:
                return pair, None, pages, None, None

            preferred_family = (
                str(preferred_provider_families[pair])
                if preferred_provider_families and preferred_provider_families.get(pair)
                else None
            )
            if preferred_family:
                selected_family = preferred_family
                frame = frame.loc[frame["provider_family"] == selected_family].copy()
            else:
                # A pair's archived series must remain within one provider
                # lineage. Prefer a family containing the exact primary EURUSD
                # forecast origin; otherwise choose the most recent coherent
                # family and let downstream exact-origin validation fail closed.
                family_scores = []
                for family, group in frame.groupby("provider_family", sort=False):
                    latest_stamp = group["observed_at_parsed"].max()
                    latest_capture = group["captured_at"].max()
                    has_exact_origin = bool(
                        upper is not None and (group["observed_at_parsed"] == upper).any()
                    )
                    family_scores.append((
                        has_exact_origin,
                        int(len(group)),
                        latest_stamp.value if pd.notna(latest_stamp) else -1,
                        latest_capture.value if pd.notna(latest_capture) else -1,
                        str(family),
                    ))
                selected_family = max(family_scores)[-1] if family_scores else "unknown"
                frame = frame.loc[frame["provider_family"] == selected_family].copy()

            if frame.empty:
                return pair, None, pages, selected_family, None
            frame = frame.sort_values(["observed_at_parsed", "captured_at"])
            frame = frame.drop_duplicates("observed_at_parsed", keep="last")
            stamps = frame["observed_at_parsed"]
            closes = frame["close_parsed"]
            series = pd.Series(
                closes.to_numpy(dtype=float),
                index=pd.DatetimeIndex(stamps), name=pair,
            ).sort_index()
            return pair, series[~series.index.duplicated(keep="last")], pages, selected_family, None
        except Exception as exc:
            return pair, None, pages, None, f"{type(exc).__name__}:{str(exc)[:120]}"

    histories: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    total = 0
    page_count = 0
    selected_provider_families: dict[str, str] = {}
    workers = max(1, min(int(max_workers), 4, len(pairs) or 1))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="currency-archive") as pool:
        futures = [pool.submit(read_pair, pair) for pair in pairs]
        for future in as_completed(futures):
            pair, series, pages, selected_family, error = future.result()
            page_count += pages
            if error:
                errors[pair] = error
            elif series is not None:
                histories[pair] = series
                total += len(series)
                if selected_family:
                    selected_provider_families[pair] = selected_family
    return histories, {
        "status": "partial" if errors else "available",
        "loaded_rows": total,
        "pair_read_errors": errors,
        "max_rows_per_pair": row_cap,
        "pages_read": page_count,
        "read_concurrency": workers,
        "requested_start_at": lower.isoformat() if lower is not None else None,
        "requested_end_at": upper.isoformat() if upper is not None else None,
        "table": TABLE,
        "selected_provider_family_by_pair": selected_provider_families,
        "preferred_provider_families": dict(preferred_provider_families or {}),
        "lineage_policy": "one provider family per pair per model run; prefer exact primary origin",
    }


def merge_currency_histories(
    live: dict[str, pd.Series], archived: dict[str, pd.Series],
) -> dict[str, pd.Series]:
    """Combine observations; current provider observations win exact timestamp ties."""
    merged: dict[str, pd.Series] = {}
    for pair in set(live) | set(archived):
        parts = []
        if pair in archived:
            parts.append(archived[pair])
        if pair in live:
            parts.append(live[pair])
        if not parts:
            continue
        series = pd.concat(parts).sort_index()
        merged[pair] = series[~series.index.duplicated(keep="last")].rename(pair)
    return merged


FORECAST_CACHE_TABLE = "v6_currency_forecast_cache"


def save_currency_forecast(
    forecast: dict[str, Any], *, timeframe: str, horizon_bars: int,
    fractional_features: bool = False, rate_spread_ablation: bool = False,
    candle_close_at: str | None = None,
) -> dict[str, Any]:
    """Persist the latest completed research forecast for instant read-path serving."""
    config = _config()
    if not config:
        return {"status": "not_configured"}
    url, key = config
    payload = {
        "timeframe": timeframe.upper(),
        "horizon_bars": int(horizon_bars),
        "fractional_features": bool(fractional_features),
        "rate_spread_ablation": bool(rate_spread_ablation),
        "forecast": forecast,
        "validation_summary": (forecast.get("diagnostics") or {}).get("candidate_validation"),
        "candle_close_at": candle_close_at,
        "issued_at": datetime.now(timezone.utc).isoformat(),
    }
    response = requests.post(
        f"{url}/rest/v1/{FORECAST_CACHE_TABLE}",
        params={"on_conflict": "timeframe,horizon_bars,fractional_features,rate_spread_ablation"},
        headers={
            **_headers(key, write=True),
            "Prefer": "resolution=merge-duplicates,return=representation",
        },
        json=payload,
        timeout=(3, 12),
    )
    response.raise_for_status()
    return {"status": "persisted", "rows": len(response.json()) if response.content else 1}


def load_currency_forecast(
    *, timeframe: str, horizon_bars: int,
    fractional_features: bool = False, rate_spread_ablation: bool = False,
) -> dict[str, Any] | None:
    """Read the last good forecast; never run training on the API request path."""
    config = _config()
    if not config:
        return None
    url, key = config
    response = requests.get(
        f"{url}/rest/v1/{FORECAST_CACHE_TABLE}",
        params={
            "select": "forecast,issued_at,candle_close_at,validation_summary",
            "timeframe": f"eq.{timeframe.upper()}",
            "horizon_bars": f"eq.{int(horizon_bars)}",
            "fractional_features": f"eq.{str(bool(fractional_features)).lower()}",
            "rate_spread_ablation": f"eq.{str(bool(rate_spread_ablation)).lower()}",
            "order": "issued_at.desc",
            "limit": "1",
        },
        headers=_headers(key),
        timeout=(2, 5),
    )
    response.raise_for_status()
    rows = response.json()
    return rows[0] if isinstance(rows, list) and rows else None