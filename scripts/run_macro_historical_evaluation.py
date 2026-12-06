"""Run the production macro forecast through a real ALFRED vintage replay.

Requires FRED_API_KEY. Writes a reproducible JSON report and source-data hashes.
No synthetic observations are generated.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# When invoked as a script, Python starts with scripts/ on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import requests

from macro_data import SERIES_IDS
from macro_validation import evaluate_macro_forecasts

API_URL = "https://api.stlouisfed.org/fred/series/observations"
OUTPUT = Path(os.getenv("MACRO_EVAL_OUTPUT", "macro_historical_evaluation.json"))
START = os.getenv("MACRO_EVAL_START", "1990-01-01")
END = os.getenv("MACRO_EVAL_END", datetime.now(timezone.utc).date().isoformat())


def fetch_all_vintages(series_id: str, api_key: str, output_type: int = 1) -> pd.DataFrame:
    """Fetch observations with their historical real-time validity periods.

    output_type=1 returns observations by real-time period and preserves the
    dates on which values became valid. output_type=4 is initial-release-only.
    """
    rows = []
    offset = 0
    total = None
    page_counts = []
    while total is None or offset < total:
        response = requests.get(
            API_URL,
            params={
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": START,
                "observation_end": END,
                "realtime_start": "1776-07-04",
                "realtime_end": "9999-12-31",
                # FRED: 1 = observations by real-time period, including historical
                # value validity windows; 4 = initial release only.
                "output_type": output_type,
                "limit": 100000,
                "offset": offset,
                "sort_order": "asc",
            },
            timeout=90,
        )
        response.raise_for_status()
        payload = response.json()
        batch = payload.get("observations")
        if not isinstance(batch, list):
            raise RuntimeError(
                f"FRED returned no observations array for {series_id}: {payload}"
            )
        if "count" not in payload:
            raise RuntimeError(f"FRED omitted total count for {series_id}: {payload}")
        reported_total = int(payload["count"])
        if total is None:
            total = reported_total
        elif reported_total != total:
            raise RuntimeError(
                f"FRED total count changed during pagination for {series_id}: "
                f"{total} -> {reported_total}"
            )
        if not batch and offset < total:
            raise RuntimeError(
                f"FRED returned an empty page before completion for {series_id}: "
                f"received={offset}, expected={total}"
            )
        if len(batch) > 100000:
            raise RuntimeError(f"FRED exceeded requested page limit for {series_id}.")
        page_counts.append(len(batch))
        rows.extend(batch)
        offset += len(batch)
        if offset > total:
            raise RuntimeError(
                f"FRED returned more observations than reported for {series_id}: "
                f"received={offset}, expected={total}"
            )

    if offset != total:
        raise RuntimeError(
            f"Incomplete FRED retrieval for {series_id}: received={offset}, expected={total}"
        )

    frame = pd.DataFrame(rows)
    required = {"date", "realtime_start", "realtime_end", "value"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError(
            f"No usable observations for {series_id} (output_type={output_type}). "
            f"FRED count={payload.get('count')}, "
            f"offset={payload.get('offset')}, "
            f"observation window={START}..{END}, "
            f"realtime window=1776-07-04..9999-12-31, "
            f"response keys={sorted(payload.keys())}"
        )
    frame = frame[["date", "realtime_start", "realtime_end", "value"]].copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["realtime_start"] = pd.to_datetime(frame["realtime_start"], errors="coerce")
    end_text = frame["realtime_end"].astype(str).str.strip()
    end_text = end_text.mask(end_text.eq("9999-12-31"), "2262-04-11")
    frame["realtime_end"] = pd.to_datetime(end_text, errors="coerce")
    frame = frame.dropna(subset=["date", "realtime_start", "realtime_end", "value"])
    if (frame["realtime_end"] < frame["realtime_start"]).any():
        raise RuntimeError(f"FRED returned reversed vintage windows for {series_id}.")
    if frame.duplicated(["date", "realtime_start"]).any():
        raise RuntimeError(
            f"FRED returned duplicate observation/vintage keys for {series_id}."
        )
    frame = frame.sort_values(["date", "realtime_start"], kind="stable")
    if len(frame) != total:
        raise RuntimeError(
            f"FRED rows became invalid during parsing for {series_id}: "
            f"parsed={len(frame)}, reported={total}"
        )
    return frame


def validate_spot_monthly_coverage(frame: pd.DataFrame, start: str, end: str) -> dict:
    """Reject truncated or suspiciously sparse completed-month DEXUSEU history.

    FRED's DEXUSEU is a daily business-day series beginning 1999-01-04.
    We require at least 10 valid daily observations in each completed calendar
    month. The first partial month and the current/incomplete final month are
    excluded from the monthly threshold.
    """
    required = {"date", "value"}
    if not required.issubset(frame.columns) or frame.empty:
        raise RuntimeError("DEXUSEU coverage check received no usable daily data.")
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["date", "value"])
    data = data[np.isfinite(data["value"].to_numpy(dtype=float))]
    data = data[data["value"] > 0]
    if data.empty:
        raise RuntimeError("DEXUSEU contains no finite positive observations.")

    requested_start = pd.Timestamp(start)
    requested_end = pd.Timestamp(end)
    first = data["date"].min()
    last = data["date"].max()
    expected_start = pd.Timestamp("1999-01-04")
    if first > expected_start:
        raise RuntimeError(
            "DEXUSEU history is truncated: expected coverage from 1999-01-04, "
            f"but first usable observation is {first.date()}."
        )
    if last < requested_end - pd.Timedelta(days=10):
        raise RuntimeError(
            "DEXUSEU history ends unexpectedly early: "
            f"last usable observation is {last.date()}, requested end is {requested_end.date()}."
        )

    counts = data.drop_duplicates("date").groupby(
        data.drop_duplicates("date")["date"].dt.to_period("M")
    )["date"].count()
    first_complete_month = (requested_start + pd.offsets.MonthBegin(1)).to_period("M")
    last_complete_month = (requested_end - pd.offsets.MonthEnd(1)).to_period("M")
    expected_months = pd.period_range(first_complete_month, last_complete_month, freq="M")
    monthly = counts.reindex(expected_months, fill_value=0)
    deficient = monthly[monthly < 10]
    if not deficient.empty:
        examples = {str(period): int(count) for period, count in deficient.head(12).items()}
        raise RuntimeError(
            "DEXUSEU has missing or suspiciously sparse completed months "
            f"(minimum 10 valid daily observations): {examples}"
        )
    return {
        "first_observation": first.date().isoformat(),
        "last_observation": last.date().isoformat(),
        "completed_months_checked": int(len(monthly)),
        "minimum_daily_observations_in_month": int(monthly.min()) if len(monthly) else None,
        "maximum_daily_observations_in_month": int(monthly.max()) if len(monthly) else None,
        "minimum_required_daily_observations": 10,
    }


def frame_sha256(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise SystemExit("FRED_API_KEY is required; no synthetic fallback is permitted.")

    releases = {}
    source_manifest = {}
    for series_key, series_id in SERIES_IDS.items():
        # output_type=1 returns observations by real-time period, including
        # historical validity windows needed for point-in-time replay.
        # output_type=4 is initial-release-only and is not used here.
        frame = fetch_all_vintages(series_id, api_key, output_type=1)
        coverage = None
        if series_key == "spot":
            coverage = validate_spot_monthly_coverage(frame, START, END)
        releases[series_id] = frame
        source_manifest[series_id] = {
            "rows": int(len(frame)),
            "first_observation": str(frame["date"].min()),
            "last_observation": str(frame["date"].max()),
            "first_vintage": str(frame["realtime_start"].min()),
            "last_vintage": str(frame["realtime_start"].max()),
            "sha256": frame_sha256(frame),
            **({"coverage": coverage} if coverage is not None else {}),
        }

    result = evaluate_macro_forecasts(
        releases,
        horizons_years=(1, 3, 5),
        min_train_months=120,
        step_months=1,
        pi_us=0.02,
        pi_ez=0.02,
        as_of_date=END,
    )
    report = {
        "run_metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "evaluation_start": START,
            "evaluation_end": END,
            "git_commit": os.getenv("GITHUB_SHA"),
            "engine": "main.py v4.4 macro_math.py + macro_validation.py",
            "data_provider": "Federal Reserve Bank of St. Louis FRED/ALFRED",
            "data_vintage_policy": (
                "All series retrieved with FRED output_type=1 (observations by "
                "real-time period); realtime_start identifies the start of each "
                "value validity interval; origin replay selects the latest value "
                "valid by the first day after each completed spot month. "
                "DEXUSEU spot history is checked for coverage back to 2000."
            ),
            "no_synthetic_data": True,
        },
        "source_data": source_manifest,
        "evaluation": result,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "report": str(OUTPUT),
        "source_data": source_manifest,
        "horizons": result["horizons"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
