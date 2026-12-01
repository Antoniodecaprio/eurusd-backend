"""Supabase-backed append-only archive for observed currency cross rates.

This is deliberately best-effort: archive outages never prevent the standalone
currency model or any existing Forecast Arena model from running.
"""
from __future__ import annotations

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
) -> dict[str, Any]:
    """Idempotently upsert observed closes; never fabricate missing timestamps."""
    config = _config()
    if not config:
        return {"status": "not_configured", "persisted_rows": 0}
    url, key = config
    total = 0
    errors: dict[str, str] = {}
    captured_at = datetime.now(timezone.utc).isoformat()
    for pair, series in histories.items():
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
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            rows.append({
                "pair": pair,
                "timeframe": timeframe.upper(),
                "observed_at": ts.isoformat(),
                "close": float(value),
                "provider": provider,
                "provider_source": provider_source,
                "provider_family": family,
                "captured_at": captured_at,
            })
        try:
            for offset in range(0, len(rows), UPSERT_CHUNK):
                response = requests.post(
                    f"{url}/rest/v1/{TABLE}",
                    params={"on_conflict": "pair,timeframe,observed_at,provider_family"},
                    headers=_headers(key, write=True),
                    json=rows[offset:offset + UPSERT_CHUNK],
                    timeout=(3, 12),
                )
                response.raise_for_status()
                total += len(rows[offset:offset + UPSERT_CHUNK])
        except Exception as exc:
            errors[pair] = type(exc).__name__
            logger.warning("Currency archive write failed for %s: %s", pair, type(exc).__name__)
    return {
        "status": "partial" if errors else "available",
        "persisted_rows": total,
        "pair_write_errors": errors,
        "table": TABLE,
    }


def load_currency_histories(
    pairs: list[str], timeframe: str,
) -> tuple[dict[str, pd.Series], dict[str, Any]]:
    """Load bounded archived observations in timestamp order, paginating safely."""
    config = _config()
    if not config:
        return {}, {"status": "not_configured", "loaded_rows": 0}
    url, key = config
    histories: dict[str, pd.Series] = {}
    errors: dict[str, str] = {}
    total = 0
    for pair in pairs:
        rows: list[dict[str, Any]] = []
        try:
            for start in range(0, MAX_ARCHIVE_ROWS_PER_PAIR, PAGE_SIZE):
                end = start + PAGE_SIZE - 1
                response = requests.get(
                    f"{url}/rest/v1/{TABLE}",
                    params={
                        "select": "observed_at,close,captured_at,provider_family",
                        "pair": f"eq.{pair}",
                        "timeframe": f"eq.{timeframe.upper()}",
                        "order": "observed_at.asc",
                        "limit": str(PAGE_SIZE),
                    },
                    headers={**_headers(key), "Range-Unit": "items", "Range": f"{start}-{end}"},
                    timeout=(3, 12),
                )
                response.raise_for_status()
                page = response.json()
                if not isinstance(page, list):
                    raise ValueError("archive_response_not_list")
                rows.extend(page)
                if len(page) < PAGE_SIZE:
                    break
            if rows:
                frame = pd.DataFrame(rows)
                frame["captured_at"] = pd.to_datetime(frame["captured_at"], utc=True, errors="coerce")
                frame = frame.sort_values(["observed_at", "captured_at"])
                frame = frame.drop_duplicates("observed_at", keep="last")
                stamps = pd.to_datetime(frame["observed_at"], utc=True, errors="coerce")
                closes = pd.to_numeric(frame["close"], errors="coerce")
                valid = stamps.notna() & closes.notna() & (closes > 0)
                series = pd.Series(
                    closes[valid].to_numpy(dtype=float),
                    index=pd.DatetimeIndex(stamps[valid]),
                    name=pair,
                ).sort_index()
                histories[pair] = series[~series.index.duplicated(keep="last")]
                total += len(histories[pair])
        except Exception as exc:
            errors[pair] = f"{type(exc).__name__}:{str(exc)[:120]}"
            logger.warning("Currency archive read failed for %s: %s", pair, type(exc).__name__)
    return histories, {
        "status": "partial" if errors else "available",
        "loaded_rows": total,
        "pair_read_errors": errors,
        "max_rows_per_pair": MAX_ARCHIVE_ROWS_PER_PAIR,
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
