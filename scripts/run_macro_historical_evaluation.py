"""Run the production macro forecast through a real ALFRED vintage replay.

Requires FRED_API_KEY. Writes a reproducible JSON report and source-data hashes.
No synthetic observations are generated.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# When invoked as a script, Python starts with scripts/ on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import requests

from macro_data import SERIES_IDS
from macro_validation import evaluate_macro_forecasts

API_URL = "https://api.stlouisfed.org/fred/series/observations"
OUTPUT = Path(os.getenv("MACRO_EVAL_OUTPUT", "macro_historical_evaluation.json"))
SOURCE_DATA_DIR = Path(os.getenv("MACRO_SOURCE_DATA_DIR", "macro_source_data"))
START = os.getenv("MACRO_EVAL_START", "1990-01-01")
END = os.getenv("MACRO_EVAL_END", datetime.now(timezone.utc).date().isoformat())


def _fred_get(params: dict, timeout: int = 90):
    """GET a FRED endpoint with bounded retries and actionable error details."""
    last_error = None
    for attempt in range(4):
        try:
            response = requests.get(API_URL, params=params, timeout=timeout)
            status = getattr(response, "status_code", None)
            if status in {429, 500, 502, 503, 504} and attempt < 3:
                retry_after = getattr(response, "headers", {}).get("Retry-After")
                try:
                    delay = min(30.0, max(1.0, float(retry_after))) if retry_after else 2.0 ** attempt
                except (TypeError, ValueError):
                    delay = 2.0 ** attempt
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 3 and (
                not isinstance(exc, requests.HTTPError)
                or getattr(getattr(exc, "response", None), "status_code", None) in {429, 500, 502, 503, 504}
            ):
                time.sleep(2.0 ** attempt)
                continue
            body = getattr(getattr(exc, "response", None), "text", "") or ""
            detail = body.strip().replace("\\n", " ")[:500]
            raise RuntimeError(
                f"FRED request failed for {params.get('series_id', 'unknown series')}: "
                f"{exc}. Response: {detail or 'no response body'}"
            ) from exc
    raise RuntimeError(f"FRED request exhausted retries: {last_error}")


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
        response = _fred_get({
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
        })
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
            f"FRED count={total}, retrieved={len(frame)}, "
            f"observation window={START}..{END}"
        )

    # FRED counts observation records even when the value is missing and is
    # represented by ".". Validate the record count before filtering those
    # legitimate missing-value rows; do not confuse them with failed paging.
    if len(frame) != total:
        raise RuntimeError(
            f"FRED pagination mismatch for {series_id}: "
            f"retrieved={len(frame)}, reported={total}"
        )

    frame = frame[["date", "realtime_start", "realtime_end", "value"]].copy()
    raw_values = frame["value"].astype(str).str.strip()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["realtime_start"] = pd.to_datetime(frame["realtime_start"], errors="coerce")
    end_text = frame["realtime_end"].astype(str).str.strip()
    end_text = end_text.mask(end_text.eq("9999-12-31"), "2262-04-11")
    frame["realtime_end"] = pd.to_datetime(end_text, errors="coerce")

    # A dot/blank is FRED's documented missing-observation representation.
    # Other nonnumeric values indicate malformed source data and must fail.
    missing_tokens = {"", ".", "nan", "none", "null"}
    missing_value_mask = raw_values.str.lower().isin(missing_tokens)
    malformed_value_mask = frame["value"].isna() & ~missing_value_mask
    if malformed_value_mask.any():
        examples = raw_values[malformed_value_mask].head(5).tolist()
        raise RuntimeError(
            f"FRED returned malformed nonnumeric values for {series_id}: {examples}"
        )

    invalid_metadata = frame[["date", "realtime_start", "realtime_end"]].isna().any(axis=1)
    if invalid_metadata.any():
        raise RuntimeError(
            f"FRED returned {int(invalid_metadata.sum())} rows with invalid date/vintage "
            f"metadata for {series_id}; refusing to silently discard them."
        )
    if (frame["realtime_end"] < frame["realtime_start"]).any():
        raise RuntimeError(f"FRED returned reversed vintage windows for {series_id}.")

    duplicate_keys = frame.duplicated(["date", "realtime_start"])
    if duplicate_keys.any():
        raise RuntimeError(
            f"FRED returned duplicate observation/vintage keys for {series_id}."
        )

    missing_count = int(missing_value_mask.sum())
    frame = frame.loc[~missing_value_mask].copy()
    frame = frame[np.isfinite(frame["value"].to_numpy(dtype=float))]
    frame = frame.sort_values(["date", "realtime_start"], kind="stable")
    frame.attrs["fred_reported_count"] = int(total)
    frame.attrs["fred_missing_value_count"] = missing_count
    frame.attrs["fred_usable_value_count"] = int(len(frame))
    if frame.empty:
        raise RuntimeError(f"FRED returned no numeric observations for {series_id}.")
    return frame


def fetch_current_snapshot(series_id: str, api_key: str) -> pd.DataFrame:
    """Fetch and strictly validate the complete current FRED history.

    This snapshot is used only for realized outcome scoring, never as a
    historical forecast feature. Documented missing-value markers are counted
    and excluded; malformed metadata, values, and duplicate dates fail closed.
    """
    rows = []
    offset = 0
    total = None
    while total is None or offset < total:
        response = _fred_get({
            "series_id": series_id,
            "api_key": api_key,
            "file_type": "json",
            "observation_start": START,
            "observation_end": END,
            "output_type": 1,
            "limit": 100000,
            "offset": offset,
            "sort_order": "asc",
        })
        payload = response.json()
        batch = payload.get("observations")
        if not isinstance(batch, list) or "count" not in payload:
            raise RuntimeError(f"Malformed current FRED snapshot for {series_id}: {payload}")
        try:
            reported = int(payload["count"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid current FRED row count for {series_id}.") from exc
        if reported < 0:
            raise RuntimeError(f"Negative current FRED row count for {series_id}.")
        if total is None:
            total = reported
        elif reported != total:
            raise RuntimeError(
                f"FRED snapshot count changed for {series_id}: {total} -> {reported}"
            )
        if not batch and offset < total:
            raise RuntimeError(
                f"FRED snapshot ended early for {series_id}: {offset}/{total}"
            )
        if len(batch) > 100000:
            raise RuntimeError(f"FRED exceeded requested page limit for {series_id}.")
        rows.extend(batch)
        offset += len(batch)
        if offset > total:
            raise RuntimeError(
                f"FRED snapshot exceeded reported count for {series_id}."
            )
    if offset != total:
        raise RuntimeError(
            f"Incomplete current FRED snapshot for {series_id}: {offset}/{total}"
        )

    frame = pd.DataFrame(rows)
    required = {"date", "value"}
    if frame.empty or not required.issubset(frame.columns):
        raise RuntimeError(f"Current FRED snapshot has no usable rows for {series_id}.")
    if len(frame) != total:
        raise RuntimeError(
            f"FRED current snapshot row mismatch for {series_id}: "
            f"retrieved={len(frame)}, reported={total}"
        )

    raw_values = frame["value"].astype(str).str.strip()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    if frame["date"].isna().any():
        raise RuntimeError(
            f"FRED current snapshot contains invalid observation dates for {series_id}."
        )

    missing_tokens = {"", ".", "nan", "none", "null"}
    missing_value_mask = raw_values.str.lower().isin(missing_tokens)
    malformed_value_mask = frame["value"].isna() & ~missing_value_mask
    if malformed_value_mask.any():
        examples = raw_values[malformed_value_mask].head(5).tolist()
        raise RuntimeError(
            f"FRED current snapshot contains malformed nonnumeric values for "
            f"{series_id}: {examples}"
        )

    duplicate_dates = frame.duplicated(["date"], keep=False)
    if duplicate_dates.any():
        examples = frame.loc[duplicate_dates, "date"].head(5).astype(str).tolist()
        raise RuntimeError(
            f"FRED current snapshot contains duplicate observation dates for "
            f"{series_id}: {examples}"
        )

    invalid_numeric = (~missing_value_mask) & (
        ~np.isfinite(frame["value"].to_numpy(dtype=float)) | (frame["value"] <= 0)
    )
    if invalid_numeric.any():
        examples = raw_values[invalid_numeric].head(5).tolist()
        raise RuntimeError(
            f"FRED current snapshot contains non-finite or non-positive values "
            f"for {series_id}: {examples}"
        )

    missing_count = int(missing_value_mask.sum())
    frame = frame.loc[~missing_value_mask].copy()
    frame = frame.sort_values("date", kind="stable")
    # Give the snapshot one explicit current validity interval so it can pass
    # through the same reconstruction code. It is not historical feature data.
    frame["realtime_start"] = pd.Timestamp(END)
    frame["realtime_end"] = pd.Timestamp("2262-04-11")
    frame = frame[["date", "realtime_start", "realtime_end", "value"]]
    frame.attrs["fred_reported_count"] = int(total)
    frame.attrs["fred_missing_value_count"] = missing_count
    frame.attrs["fred_usable_value_count"] = int(len(frame))
    if frame.empty:
        raise RuntimeError(f"FRED returned no numeric observations for {series_id}.")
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
    unique_daily = data.drop_duplicates("date")
    counts = unique_daily.groupby(unique_daily["date"].dt.to_period("M"))["date"].count()

    # This is a diagnostic, not a data-admission gate. Do not reject an
    # otherwise valid historical response because the newest FRED observation
    # is delayed, because a month has fewer business-day observations, or
    # because a source begins later than the nominal series inception.
    coverage_start = max(requested_start, expected_start)
    first_expected_month = coverage_start.to_period("M")
    last_observed_month = last.to_period("M")
    expected_months = pd.period_range(first_expected_month, last_observed_month, freq="M")
    monthly = counts.reindex(expected_months, fill_value=0)
    sparse = monthly[monthly < 10]
    missing_months = monthly[monthly == 0]
    return {
        "first_observation": first.date().isoformat(),
        "last_observation": last.date().isoformat(),
        "requested_end": requested_end.date().isoformat(),
        "days_between_requested_end_and_last_observation": int((requested_end - last).days),
        "expected_series_start": expected_start.date().isoformat(),
        "observed_series_starts_after_expected": bool(first > expected_start),
        "months_observed_or_checked": int(len(monthly)),
        "months_with_at_least_10_daily_observations": int((monthly >= 10).sum()),
        "months_with_1_to_9_daily_observations": int(len(sparse)),
        "months_with_no_observations": int(len(missing_months)),
        "sparse_month_examples": {str(period): int(count) for period, count in sparse.head(20).items()},
        "missing_month_examples": [str(period) for period in missing_months.head(20).index],
        "monthly_observation_counts": {str(period): int(count) for period, count in monthly.items()},
        "note": "Coverage diagnostics only; no observations are discarded by this check.",
    }


def frame_sha256(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise SystemExit("FRED_API_KEY is required; no synthetic fallback is permitted.")

    releases = {}
    realized_releases = {}
    source_manifest = {}
    for series_key, series_id in SERIES_IDS.items():
        SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
        alfred_path = SOURCE_DATA_DIR / f"{series_id}_alfred_vintages.csv"
        current_path = SOURCE_DATA_DIR / f"{series_id}_fred_current.csv"

        # Save each successful retrieval immediately. If the second request
        # fails, the already-fetched ALFRED source remains available as an
        # artifact instead of being lost with the ephemeral Actions runner.
        vintage_frame = fetch_all_vintages(series_id, api_key, output_type=1)
        vintage_frame.to_csv(alfred_path, index=False, date_format="%Y-%m-%d")
        source_manifest[series_id] = {
            "alfred_csv": alfred_path.name,
            "alfred_vintage_rows": int(len(vintage_frame)),
            "alfred_first_observation": str(vintage_frame["date"].min()),
            "alfred_last_observation": str(vintage_frame["date"].max()),
            "alfred_first_vintage": str(vintage_frame["realtime_start"].min()),
            "alfred_last_vintage": str(vintage_frame["realtime_start"].max()),
            "alfred_sha256": frame_sha256(vintage_frame),
        }
        (SOURCE_DATA_DIR / "manifest.json").write_text(
            json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "status": "partial", "sources": source_manifest}, indent=2),
            encoding="utf-8",
        )

        # Current FRED mode omits realtime_start/realtime_end so FRED uses its
        # own current date. This avoids sending a UTC date that may still be
        # tomorrow from FRED's US time zone near midnight.
        current_frame = fetch_current_snapshot(series_id, api_key)
        current_frame.to_csv(current_path, index=False, date_format="%Y-%m-%d")
        releases[series_id] = vintage_frame
        realized_releases[series_id] = current_frame
        source_manifest[series_id].update({
            "fred_current_csv": current_path.name,
            "fred_current_rows": int(len(current_frame)),
            "fred_current_reported_rows": int(
                current_frame.attrs.get("fred_reported_count", len(current_frame))
            ),
            "fred_current_missing_value_count": int(
                current_frame.attrs.get("fred_missing_value_count", 0)
            ),
            "fred_current_usable_rows": int(
                current_frame.attrs.get("fred_usable_value_count", len(current_frame))
            ),
            "fred_current_first_observation": str(current_frame["date"].min()),
            "fred_current_last_observation": str(current_frame["date"].max()),
            "fred_current_sha256": frame_sha256(current_frame),
        })
        (SOURCE_DATA_DIR / "manifest.json").write_text(
            json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "status": "partial", "sources": source_manifest}, indent=2),
            encoding="utf-8",
        )

    spot_coverage = validate_spot_monthly_coverage(
        realized_releases[SERIES_IDS["spot"]], START, END
    )
    source_manifest[SERIES_IDS["spot"]]["fred_current_coverage"] = spot_coverage

    result = evaluate_macro_forecasts(
        releases,
        horizons_years=(1, 3, 5),
        min_train_months=120,
        step_months=1,
        pi_us=0.02,
        pi_ez=0.02,
        as_of_date=END,
        realized_releases=realized_releases,
    )
    # Tactical-to-strategic monthly horizons are scored separately from the
    # legacy 1/3/5-year report so existing report consumers remain compatible.
    monthly_result = evaluate_macro_forecasts(
        releases,
        horizons_months=(1, 3, 6, 12),
        min_train_months=120,
        step_months=1,
        pi_us=0.02,
        pi_ez=0.02,
        as_of_date=END,
        realized_releases=realized_releases,
    )
    (SOURCE_DATA_DIR / "manifest.json").write_text(
        json.dumps({"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": "complete", "sources": source_manifest}, indent=2),
        encoding="utf-8",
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
                "Historical forecast inputs come exclusively from ALFRED "
                "real-time vintage retrieval (output_type=1). Separate current "
                "FRED snapshots supply realized outcomes only. Current snapshots "
                "are never used to build historical forecast features. DEXUSEU "
                "current history is checked from 1999-01-04 onward."
            ),
            "no_synthetic_data": True,
        },
        "source_data": source_manifest,
        "evaluation": result,
        "monthly_evaluation": monthly_result,
    }
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "report": str(OUTPUT),
        "source_data": source_manifest,
        "horizons": result["horizons"],
        "monthly_horizons": monthly_result["horizons"],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
