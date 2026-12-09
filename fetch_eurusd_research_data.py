"""Download EUR/USD H1 OHLC history from Twelve Data in bounded chunks.

Set TWELVE_DATA_KEY (or TWELVE_DATA_API_KEY) in the environment. Credentials
are never printed or written to disk. Date-range requests are split into
non-overlapping chunks capped at 200 calendar days per provider request.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.twelvedata.com/time_series"
MAX_OUTPUTSIZE = 5000
MAX_CHUNK_DAYS = 200
REQUIRED_COLUMNS = ["datetime", "open", "high", "low", "close"]


def _parse_utc(value: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _request_chunk(key: str, params: dict) -> pd.DataFrame:
    try:
        response = requests.get(API_URL, params={**params, "apikey": key}, timeout=60)
    except requests.RequestException as exc:
        raise RuntimeError(f"Twelve Data request failed ({type(exc).__name__}).") from None
    if response.status_code >= 400:
        raise RuntimeError(f"Twelve Data returned HTTP {response.status_code}.")
    try:
        payload = response.json()
    except ValueError:
        raise RuntimeError("Twelve Data returned an unreadable response.") from None
    if payload.get("status") == "error" or "values" not in payload:
        raise RuntimeError(
            "Twelve Data did not return candle data; check credential, plan limits, "
            "historical availability, and symbol."
        )
    frame = pd.DataFrame(payload["values"])
    if any(column not in frame.columns for column in REQUIRED_COLUMNS):
        raise RuntimeError("Provider response is missing required timestamp/OHLC fields.")
    if len(frame) > MAX_OUTPUTSIZE:
        raise RuntimeError("Provider returned more than 5,000 candles in one request.")
    return frame


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    for column in ["open", "high", "low", "close"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "open", "high", "low", "close"])
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    frame = frame[(frame[["open", "high", "low", "close"]] > 0).all(axis=1)]
    valid = (
        (frame["high"] >= frame[["open", "low", "close"]].max(axis=1))
        & (frame["low"] <= frame[["open", "high", "close"]].min(axis=1))
    )
    return frame.loc[valid, ["timestamp", "open", "high", "low", "close"]]


def fetch_eurusd_h1(
    output: Path,
    outputsize: int = 5000,
    start_date: str | None = None,
    end_date: str | None = None,
    chunk_days: int = 200,
) -> dict:
    key = os.getenv("TWELVE_DATA_KEY") or os.getenv("TWELVE_DATA_API_KEY")
    if not key:
        raise RuntimeError("Set TWELVE_DATA_KEY or TWELVE_DATA_API_KEY in your environment.")
    if not 100 <= outputsize <= MAX_OUTPUTSIZE:
        raise ValueError("outputsize must be between 100 and 5000.")
    if not 1 <= chunk_days <= MAX_CHUNK_DAYS:
        raise ValueError(f"chunk_days must be between 1 and {MAX_CHUNK_DAYS}.")
    if bool(start_date) != bool(end_date):
        raise ValueError("start_date and end_date must be supplied together.")

    frames = []
    requests_made = 0
    if start_date:
        start = _parse_utc(start_date)
        end = _parse_utc(end_date)
        if start >= end:
            raise ValueError("start_date must be earlier than end_date.")
        cursor = start
        step = pd.Timedelta(days=chunk_days)
        while cursor <= end:
            chunk_end = min(cursor + step - pd.Timedelta(seconds=1), end)
            params = {
                "symbol": "EUR/USD",
                "interval": "1h",
                "timezone": "UTC",
                "format": "JSON",
                "start_date": cursor.strftime("%Y-%m-%d %H:%M:%S"),
                "end_date": chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
            }
            frames.append(_request_chunk(key, params))
            requests_made += 1
            cursor = chunk_end + pd.Timedelta(seconds=1)
    else:
        params = {
            "symbol": "EUR/USD", "interval": "1h", "outputsize": outputsize,
            "timezone": "UTC", "format": "JSON",
        }
        frames.append(_request_chunk(key, params))
        requests_made = 1

    frame = _clean(pd.concat(frames, ignore_index=True))
    if len(frame) < 500:
        raise RuntimeError(f"Only {len(frame)} valid candles returned; need at least 500.")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    gaps = frame["timestamp"].diff().dt.total_seconds().div(3600)
    metadata = {
        "provider": "Twelve Data",
        "symbol": "EUR/USD",
        "interval": "1h",
        "timezone": "UTC",
        "requested_candles_per_call": outputsize if not start_date else None,
        "requested_start_utc": _parse_utc(start_date).isoformat() if start_date else None,
        "requested_end_utc": _parse_utc(end_date).isoformat() if end_date else None,
        "chunk_days": chunk_days if start_date else None,
        "requests_made": requests_made,
        "valid_candles": int(len(frame)),
        "start_utc": frame["timestamp"].iloc[0].isoformat(),
        "end_utc": frame["timestamp"].iloc[-1].isoformat(),
        "gaps_over_1h": int((gaps > 1.01).sum()),
        "max_gap_hours": float(gaps.max()) if gaps.notna().any() else None,
        "csv_file": str(output),
        "credential_saved": False,
        "warning": "Provider OHLC candles are not a consolidated OTC FX order book or centralized traded volume.",
    }
    output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/eurusd_h1.csv"))
    parser.add_argument("--outputsize", type=int, default=5000)
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--years", type=float, default=0.0,
                        help="Historical years to fetch ending now using bounded chunks.")
    parser.add_argument("--chunk-days", type=int, default=200)
    args = parser.parse_args()

    start_date, end_date = args.start_date, args.end_date
    if args.years:
        if args.years <= 0 or start_date or end_date:
            raise SystemExit("--years must be positive and cannot be combined with explicit dates.")
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=365.25 * args.years)
        start_date, end_date = start.isoformat(), end.isoformat()
    print(json.dumps(fetch_eurusd_h1(
        args.output, args.outputsize, start_date, end_date, args.chunk_days
    ), indent=2))


if __name__ == "__main__":
    main()
