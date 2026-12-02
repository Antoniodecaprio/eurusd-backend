"""Durable, idempotent OHLC candle storage backed by Supabase PostgREST.

This is deliberately separate from forecast_journal: candles are market
observations; forecast_journal rows are model predictions.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)
SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
TABLE = "market_candles"


def configured() -> bool:
    return bool(SUPABASE_URL and SUPABASE_KEY)


def _headers(prefer: Optional[str] = None) -> dict:
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def _records(frame: pd.DataFrame, symbol: str, provider: str,
             interval: str = "1h") -> list[dict]:
    if frame is None or frame.empty:
        return []
    data = frame.copy()
    data.index = pd.to_datetime(data.index, utc=True, errors="coerce")
    data = data[~data.index.isna()].sort_index()
    data = data[~data.index.duplicated(keep="last")]
    records = []
    for stamp, row in data.iterrows():
        values = {}
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in data.columns and pd.notna(row[col]):
                values[col.lower()] = float(row[col])
        if not all(k in values for k in ("open", "high", "low", "close")):
            continue
        records.append({
            "symbol": symbol,
            "interval": interval,
            "provider": provider,
            "candle_timestamp": stamp.isoformat(),
            **values,
        })
    return records


def upsert_candles(frame: pd.DataFrame, symbol: str, provider: str,
                   interval: str = "1h", batch_size: int = 500) -> dict:
    """Idempotently persist validated candles. Returns status; never raises."""
    if frame is None or frame.empty:
        return {"stored": False, "rows": 0, "reason": "empty_frame"}
    if not configured():
        return {"stored": False, "rows": 0, "reason": "supabase_not_configured"}
    try:
        records = _records(frame, symbol, provider, interval)
        url = f"{SUPABASE_URL}/rest/v1/{TABLE}"
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            response = requests.post(
                url,
                params={"on_conflict": "symbol,interval,provider,candle_timestamp"},
                headers=_headers("resolution=merge-duplicates,return=minimal"),
                json=batch,
                timeout=15,
            )
            response.raise_for_status()
        return {"stored": True, "rows": len(records), "provider": provider}
    except Exception as exc:
        logger.warning("Market candle upsert failed for %s/%s: %s", symbol, provider, exc)
        return {"stored": False, "rows": 0, "reason": str(exc)[:200]}


def load_candles(symbol: str, interval: str = "1h",
                 limit: int = 3000) -> pd.DataFrame:
    """Read the newest durable candles across providers, preferring provider priority.

    The caller still validates freshness and OHLC consistency. Provider identity
    remains in the returned frame's attrs for observability.
    """
    if not configured():
        return pd.DataFrame()
    try:
        url = f"{SUPABASE_URL}/rest/v1/{TABLE}"
        response = requests.get(
            url,
            params={
                "select": "candle_timestamp,provider,open,high,low,close,volume",
                "symbol": f"eq.{symbol}",
                "interval": f"eq.{interval}",
                "order": "candle_timestamp.desc",
                "limit": str(min(max(int(limit), 1), 10000)),
            },
            headers=_headers(),
            timeout=15,
        )
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list) or not rows:
            return pd.DataFrame()
        data = pd.DataFrame(rows)
        data["candle_timestamp"] = pd.to_datetime(
            data["candle_timestamp"], utc=True, errors="coerce"
        )
        data = data.dropna(subset=["candle_timestamp"])
        # Provider preference: Twelve Data first for EUR/USD, Yahoo for DXY.
        priority = {"Twelve Data": 0, "Yahoo Finance EURUSD=X": 1,
                    "Yahoo Finance DX-Y.NYB": 0}
        data["_priority"] = data["provider"].map(priority).fillna(9)
        data = data.sort_values(["candle_timestamp", "_priority"])
        data = data.drop_duplicates("candle_timestamp", keep="first")
        data = data.set_index("candle_timestamp").sort_index()
        rename = {k: v for k, v in {
            "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume"
        }.items() if k in data.columns}
        result = data.rename(columns=rename)
        result.attrs["providers"] = sorted(set(data["provider"].astype(str)))
        return result
    except Exception as exc:
        logger.warning("Market candle read failed for %s: %s", symbol, exc)
        return pd.DataFrame()
