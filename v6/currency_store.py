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


def persist_currency_histories(
    histories: dict[str, pd.Series],
    metadata: dict[str, dict[str, Any]],
    timeframe: str,
    *,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Idempotently upsert histories with bounded concurrency; archive remains best-effort."""
    config = _config()
    if not config:
        return {"status": "not_configured", "persisted_rows": 0}
    url, key = config
    captured_at = datetime.now(timezone.utc).isoformat()

    def write_pair(item: tuple[str, pd.Series]) -> tuple[str, int, str | None]:
        pair, series = item
        meta = metadata.get(pair, {})
        provider = str(meta.get("provider", "unknown"))[:80]
        provider_source = str(meta.get("provider_source", "unknown"))[:160]
        family = str(meta.get("provider_family", "unknown"))[:40]
        rows = []
        clean = pd.to_numeric(series, errors="coerce").dropna().sort_index()
        for stamp, value in clean.items():
            if not pd.notna(value) or float(value) <= 0:
                continue
            ts = pd.Timestamp(stamp)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            rows.append({
                "pair": pair, "timeframe": timeframe.upper(),
                "observed_at": ts.isoformat(), "close": float(value),
                "provider": provider, "provider_source": provider_source,
                "provider_family": family, "captured_at": captured_at,
            })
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
            return pair, persisted, None
        except Exception as exc:
            logger.warning("Currency archive write failed for %s: %s", pair, type(exc).__name__)
            return pair, persisted, type(exc).__name__

    workers = max(1, min(int(max_workers), 4, len(histories) or 1))
    total = 0
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="currency-archive-write") as pool:
        futures = [pool.submit(write_pair, item) for item in histories.items()]
        for future in as_completed(futures):
            pair, persisted, error = future.result()
            total += persisted
            if error:
                errors[pair] = error
    return {
        "status": "partial" if errors else "available",
        "persisted_rows": total,
        "pair_write_errors": errors,
        "write_concurrency": workers,
        "table": TABLE,
    }

def load_currency_histories(
    pairs: list[str], timeframe: str, *,
    start_at: Any | None = None, end_at: Any | None = None,
    max_rows_per_pair: int = 3000, max_workers: int = 4,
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

    def read_pair(pair: str) -> tuple[str, pd.Series | None, int, str | None]:
        rows: list[dict[str, Any]] = []
        pages = 0
        try:
            for offset in range(0, row_cap, PAGE_SIZE):
                end = offset + PAGE_SIZE - 1
                params = {
                    "select": "observed_at,close,captured_at,provider_family",
                    "pair": f"eq.{pair}",
                    "timeframe": f"eq.{timeframe.upper()}",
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
                return pair, None, pages, None
            frame = pd.DataFrame(rows)
            frame["captured_at"] = pd.to_datetime(frame["captured_at"], utc=True, errors="coerce")
            frame = frame.sort_values(["observed_at", "captured_at"])
            frame = frame.drop_duplicates("observed_at", keep="last")
            stamps = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
            closes = pd.to_numeric(frame["close"], errors="coerce")
            valid = stamps.notna() & closes.notna() & (closes > 0)
            series = pd.Series(
                closes[valid].to_numpy(dtype=float),
                index=pd.DatetimeIndex(stamps[valid]), name=pair,
            ).sort_index()
            return pair, series[~series.index.duplicated(keep="last")], pages, None
        except Exception as exc:
            return pair, None, pages, f"{type(exc).__name__}:{str(exc)[:120]}"

    histories: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    total = 0
    page_count = 0
    workers = max(1, min(int(max_workers), 4, len(pairs) or 1))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="currency-archive") as pool:
        futures = [pool.submit(read_pair, pair) for pair in pairs]
        for future in as_completed(futures):
            pair, series, pages, error = future.result()
            page_count += pages
            if error:
                errors[pair] = error
            elif series is not None:
                histories[pair] = series
                total += len(series)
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
