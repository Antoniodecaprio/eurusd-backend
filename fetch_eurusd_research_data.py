"""Download a reproducible EUR/USD H1 research sample from Twelve Data.

Requires TWELVE_DATA_KEY or TWELVE_DATA_API_KEY in the environment.
The key is never printed or written to disk. Output includes UTC timestamps.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.twelvedata.com/time_series"

def fetch_eurusd_h1(output: Path, outputsize: int = 5000) -> dict:
    key = os.getenv("TWELVE_DATA_KEY") or os.getenv("TWELVE_DATA_API_KEY")
    if not key:
        raise RuntimeError("Set TWELVE_DATA_KEY or TWELVE_DATA_API_KEY in your environment.")
    if not 100 <= outputsize <= 5000:
        raise ValueError("outputsize must be between 100 and 5000 candles.")
    try:
        response = requests.get(API_URL, params={
            "symbol": "EUR/USD", "interval": "1h", "outputsize": outputsize,
            "timezone": "UTC", "format": "JSON", "apikey": key,
        }, timeout=45)
    except requests.RequestException as exc:
        # Do not expose the prepared URL: it contains the API key.
        raise RuntimeError(f"Twelve Data request failed ({type(exc).__name__}).") from None
    if response.status_code >= 400:
        raise RuntimeError(f"Twelve Data returned HTTP {response.status_code}.")
    payload = response.json()
    if payload.get("status") == "error" or "values" not in payload:
        # Do not include the request URL: it contains the API credential.
        raise RuntimeError("Twelve Data did not return candle data; check the API credential, plan limits, and symbol availability.")
    frame = pd.DataFrame(payload["values"])
    required = ["datetime", "open", "high", "low", "close"]
    if any(column not in frame.columns for column in required):
        raise RuntimeError("Provider response is missing required timestamp/OHLC fields.")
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
    frame = frame.loc[valid, ["timestamp", "open", "high", "low", "close"]]
    if len(frame) < 500:
        raise RuntimeError(f"Only {len(frame)} valid candles returned; need at least 500 for a useful first pass.")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    gaps = frame["timestamp"].diff().dt.total_seconds().div(3600)
    metadata = {
        "provider": "Twelve Data", "symbol": "EUR/USD", "interval": "1h",
        "timezone": "UTC", "requested_candles": outputsize,
        "valid_candles": int(len(frame)),
        "start_utc": frame["timestamp"].iloc[0].isoformat(),
        "end_utc": frame["timestamp"].iloc[-1].isoformat(),
        "gaps_over_1h": int((gaps > 1.01).sum()),
        "max_gap_hours": float(gaps.max()) if gaps.notna().any() else None,
        "csv_file": str(output),
        "credential_saved": False,
        "warning": "Provider OHLC candles are not a consolidated OTC FX order book or centralized traded volume.",
    }
    metadata_path = output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/eurusd_h1.csv"))
    parser.add_argument("--outputsize", type=int, default=5000)
    args = parser.parse_args()
    print(json.dumps(fetch_eurusd_h1(args.output, args.outputsize), indent=2))

if __name__ == "__main__":
    main()
