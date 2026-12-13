"""Bounded concurrent retrieval of current FRED series observations."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Mapping

import numpy as np
import pandas as pd
import requests


logger = logging.getLogger(__name__)
FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_REQUEST_TIMEOUT = (3.05, 10.0)


def fetch_fred_series(
    series_id: str,
    api_key: str,
    observation_start: str = "1999-01-01",
) -> pd.Series:
    """Fetch one current FRED series with a bounded network timeout."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("A FRED API key is required.")
    if not isinstance(series_id, str) or not series_id.strip():
        raise ValueError("A non-empty FRED series ID is required.")

    # Never allow requests' exception string to expose the API key embedded
    # in the query URL. Only the series ID and HTTP status/type are logged.
    try:
        response = requests.get(
            FRED_OBSERVATIONS_URL,
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": observation_start,
                "sort_order": "asc",
                "limit": 100000,
            },
            timeout=FRED_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        reason = f"HTTP {status_code}" if status_code is not None else type(exc).__name__
        raise RuntimeError(f"FRED request failed for {series_id} ({reason}).") from None
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError(f"FRED returned an invalid response for {series_id}.")
    if payload.get("error_message") or payload.get("error_code"):
        raise ValueError(
            f"FRED rejected {series_id}: "
            f"{payload.get('error_message') or payload.get('error_code')}"
        )

    observations = payload.get("observations")
    if not isinstance(observations, list):
        raise ValueError(f"FRED response for {series_id} omitted observations.")

    dates: list[pd.Timestamp] = []
    values: list[float] = []
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        raw_value = observation.get("value")
        try:
            value = float(raw_value)
            date = pd.Timestamp(observation.get("date"))
        except (TypeError, ValueError, OverflowError):
            # FRED uses "." for missing observations.
            continue
        if pd.isna(date) or not np.isfinite(value):
            continue
        dates.append(date)
        values.append(value)

    if not values:
        return pd.Series(dtype=float, name=series_id)
    return pd.Series(
        values,
        index=pd.DatetimeIndex(dates),
        name=series_id,
        dtype=float,
    ).sort_index()


def fetch_fred_series_map(
    series_map: Mapping[str, str],
    api_key: str,
    observation_start: str = "1999-01-01",
    max_workers: int = 8,
) -> dict[str, pd.Series]:
    """Fetch independent current series concurrently; preserve available sources.

    Individual failures are logged and omitted. Callers decide whether a missing
    series is optional context or a required production input. Requests have
    bounded connect/read timeouts, so a single upstream delay cannot hang a
    forecast indefinitely.
    """
    if not isinstance(series_map, Mapping):
        raise TypeError("series_map must be a mapping of names to FRED series IDs.")
    items = list(series_map.items())
    if not items:
        return {}
    if max_workers < 1:
        raise ValueError("max_workers must be positive.")

    workers = min(int(max_workers), len(items))
    fetched: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="fred-series",
    ) as executor:
        futures = {
            executor.submit(
                fetch_fred_series,
                series_id,
                api_key,
                observation_start,
            ): key
            for key, series_id in items
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                series = future.result()
            except Exception as exc:
                logger.warning("FRED series %s unavailable: %s", key, exc)
                continue
            if series is None or series.empty:
                logger.warning("FRED series %s returned no observations", key)
                continue
            fetched[key] = series

    return fetched
