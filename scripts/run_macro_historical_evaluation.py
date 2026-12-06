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
        if total is None:
            total = int(payload.get("count", len(batch)))
        rows.extend(batch)
        offset += len(batch)
        if not batch:
            break

    frame = pd.DataFrame(rows)
    required = {"date", "realtime_start", "value"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError(
            f"No usable observations for {series_id} (output_type={output_type}). "
            f"FRED count={payload.get('count')}, "
            f"offset={payload.get('offset')}, "
            f"observation window={START}..{END}, "
            f"realtime window=1776-07-04..9999-12-31, "
            f"response keys={sorted(payload.keys())}"
        )
    frame = frame[["date", "realtime_start", "value"]].copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["date", "realtime_start", "value"])
    frame = frame.sort_values(["date", "realtime_start"], kind="stable")
    return frame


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
        # Use real-time-period output for every series. This preserves the
        # observation validity windows needed for point-in-time replay and
        # avoids the initial-release-only coverage restriction of output_type=4.
        output_type = 1
        frame = fetch_all_vintages(series_id, api_key, output_type=output_type)
        if series_key == "spot":
            first_spot = pd.to_datetime(frame["date"], errors="coerce").min()
            expected_start = pd.Timestamp("2000-01-01")
            if pd.isna(first_spot) or first_spot > expected_start:
                raise RuntimeError(
                    "DEXUSEU history is incomplete: expected observations to begin "
                    "by 2000-01-01, but FRED returned "
                    f"{first_spot}. Check output_type=1 retrieval and pagination."
                )
        releases[series_id] = frame
        source_manifest[series_id] = {
            "rows": int(len(frame)),
            "first_observation": str(frame["date"].min()),
            "last_observation": str(frame["date"].max()),
            "first_vintage": str(frame["realtime_start"].min()),
            "last_vintage": str(frame["realtime_start"].max()),
            "sha256": frame_sha256(frame),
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
                "real-time period); each observation retains realtime_start and "
                "realtime_end validity windows; origin replay selects the latest "
                "value valid by the first day after each completed spot month"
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
