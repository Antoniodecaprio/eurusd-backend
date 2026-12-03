"""Download auditable completed EUR/USD H1 history from Twelve Data.

Requires TWELVE_DATA_KEY. This script deliberately does not use BiQuote as a
historical source: its upstream historical lineage is not independently verified.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

API_URL = "https://api.twelvedata.com/time_series"
REQUIRED = ("Open", "High", "Low", "Close")


def _parse_utc(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _normalize_values(values):
    frame = pd.DataFrame(values)
    required = {"datetime", "open", "high", "low", "close"}
    if not required.issubset(frame.columns):
        raise ValueError("Twelve Data response is missing one or more OHLC fields.")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    if frame["datetime"].isna().any():
        raise ValueError("Twelve Data returned invalid candle timestamps.")
    frame = frame.set_index("datetime")
    frame = frame.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close"
    })
    for column in REQUIRED:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[list(REQUIRED)].isna().any().any():
        raise ValueError("Twelve Data returned missing or non-numeric OHLC values.")
    values_array = frame[list(REQUIRED)].to_numpy(dtype=float)
    if not np.isfinite(values_array).all():
        raise ValueError("Twelve Data returned non-finite OHLC values.")
    if (values_array <= 0).any():
        raise ValueError("Twelve Data returned non-positive OHLC values.")
    if (frame["High"] < frame[["Open", "Close", "Low"]].max(axis=1)).any():
        raise ValueError("Twelve Data returned invalid High values.")
    if (frame["Low"] > frame[["Open", "Close", "High"]].min(axis=1)).any():
        raise ValueError("Twelve Data returned invalid Low values.")
    # Preserve duplicate timestamps so the independent history audit can fail
    # closed instead of hiding provider anomalies during acquisition.
    return frame[list(REQUIRED)].sort_index()



def _provider_error_message(response):
    """Return a safe provider diagnostic without echoing request URLs/API keys."""
    try:
        payload = response.json()
    except (ValueError, requests.RequestException, AttributeError):
        payload = None
    if isinstance(payload, dict):
        message = payload.get("message") or payload.get("code") or payload.get("status")
        if message:
            return str(message)[:300]
    return "provider returned no diagnostic message"


def _rate_limit_wait_seconds(headers):
    """Wait for the provider's stated reset, or conservatively clear one minute."""
    headers = headers or {}
    retry_after = headers.get("Retry-After")
    if retry_after is not None:
        try:
            return max(float(retry_after), 1.0)
        except (TypeError, ValueError):
            pass
    reset = headers.get("X-RateLimit-Reset") or headers.get("x-ratelimit-reset")
    if reset is not None:
        try:
            return max(float(reset) - time.time() + 2.0, 1.0)
        except (TypeError, ValueError):
            pass
    # Twelve Data commonly enforces per-minute credits. A one-second delay
    # between calls is not sufficient for historical chunk downloads.
    return 65.0


def _get_with_retries(params, timeout=30, max_retries=2):
    """Retry transient failures, respecting provider rate-limit reset guidance."""
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=timeout)
        except requests.RequestException:
            if attempt >= max_retries:
                raise
            time.sleep(min(2.0 ** attempt, 30.0))
            continue
        status = int(getattr(response, "status_code", 200))
        if status == 429:
            message = _provider_error_message(response)
            if attempt >= max_retries:
                raise RuntimeError(
                    "Twelve Data rate limit remained active after "
                    f"{max_retries + 1} attempts: {message}. "
                    "The account may have exhausted its per-minute or daily credits; "
                    "wait for the provider quota reset before retrying."
                )
            delay = _rate_limit_wait_seconds(getattr(response, "headers", {}))
            time.sleep(delay)
            continue
        if status >= 500:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Twelve Data server error HTTP {status}: "
                    f"{_provider_error_message(response)}"
                )
            time.sleep(min(2.0 ** attempt, 30.0))
            continue
        response.raise_for_status()
        return response
    raise RuntimeError("Twelve Data request exhausted retry attempts.")



def download_history(api_key, start, end, chunk_days=90, sleep_seconds=9.5):
    start, end = _parse_utc(start), _parse_utc(end)
    if end <= start:
        raise ValueError("end must be later than start.")
    if chunk_days < 1 or chunk_days > 120:
        raise ValueError("chunk_days must be between 1 and 120.")
    if sleep_seconds < 0:
        raise ValueError("sleep_seconds cannot be negative.")

    now = pd.Timestamp.now(tz="UTC")
    completed_cutoff = now.floor("h")
    cursor = start
    chunks = []
    request_count = 0
    while cursor < end:
        chunk_end = min(cursor + pd.Timedelta(days=chunk_days), end)
        params = {
            "symbol": "EUR/USD",
            "interval": "1h",
            "timezone": "UTC",
            "start_date": cursor.strftime("%Y-%m-%d %H:%M:%S"),
            "end_date": chunk_end.strftime("%Y-%m-%d %H:%M:%S"),
            "order": "asc",
            "apikey": api_key,
        }
        response = _get_with_retries(params, timeout=30, max_retries=5)
        payload = response.json()
        if not isinstance(payload, dict) or "values" not in payload:
            message = payload.get("message", "Twelve Data returned no values") if isinstance(payload, dict) else "Invalid API response"
            raise RuntimeError(f"Twelve Data request failed: {str(message)[:250]}")
        chunk = _normalize_values(payload["values"])
        if chunk_end < end:
            # Avoid double-counting an inclusive API boundary: the next chunk
            # owns candles stamped exactly at this boundary.
            chunk = chunk.loc[(chunk.index >= cursor) & (chunk.index < chunk_end)]
        else:
            chunk = chunk.loc[(chunk.index >= cursor) & (chunk.index <= chunk_end)]
        if not chunk.empty:
            chunks.append(chunk)
        request_count += 1
        cursor = chunk_end
        if cursor < end and sleep_seconds:
            time.sleep(sleep_seconds)

    if not chunks:
        raise RuntimeError("No historical EUR/USD H1 candles were returned.")
    history = pd.concat(chunks).sort_index()
    # Provider timestamps are candle-open times; exclude the currently forming H1 bar.
    history = history.loc[history.index < completed_cutoff]
    if history.empty:
        raise RuntimeError("No completed H1 candles remain after filtering.")
    history.index.name = "datetime"
    return history, request_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-date", required=True, help="UTC start, e.g. 2022-01-01")
    parser.add_argument("--end-date", default=None, help="UTC end; defaults to current UTC time")
    parser.add_argument("--output", default="completed_eurusd_h1.csv")
    parser.add_argument("--chunk-days", type=int, default=90,
                        help="Date window per API request (1-120 days; keeps below 5,000 H1 points)")
    parser.add_argument("--sleep-seconds", type=float, default=9.5,
                        help="Minimum pause between historical requests (default: 9.5s)")
    args = parser.parse_args()

    api_key = os.getenv("TWELVE_DATA_KEY")
    if not api_key:
        raise SystemExit("TWELVE_DATA_KEY environment variable is required.")
    end = args.end_date or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    history, request_count = download_history(
        api_key, args.start_date, end,
        chunk_days=args.chunk_days, sleep_seconds=args.sleep_seconds,
    )
    output_directory = os.path.dirname(args.output)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    history.to_csv(args.output, index_label="datetime")
    with open(args.output, "rb") as csv_handle:
        csv_sha256 = hashlib.sha256(csv_handle.read()).hexdigest()
    manifest = {
        "source_label": "Twelve Data",
        "source_endpoint": API_URL,
        "symbol": "EUR/USD",
        "timeframe": "H1",
        "rows": int(len(history)),
        "start_utc": history.index[0].isoformat(),
        "end_utc": history.index[-1].isoformat(),
        "request_count": int(request_count),
        "csv_sha256": csv_sha256,
        "completed_candles_only": True,
        "independence_verified": False,
        "note": "Direct Twelve Data API retrieval. This does not establish independence from any other provider.",
    }
    with open(args.output + ".manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
