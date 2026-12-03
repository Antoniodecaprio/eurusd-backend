"""Audit EUR/USD H1 history before any model training or validation.

The audit distinguishes ordinary weekend/long market closures from short
intraday holes. It does not fill, interpolate, or silently repair candles.
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

REQUIRED = ("Open", "High", "Low", "Close")


def audit_frame(frame: pd.DataFrame, original_index=None) -> dict:
    if not set(REQUIRED).issubset(frame.columns):
        missing = sorted(set(REQUIRED) - set(frame.columns))
        raise ValueError(f"OHLC input is missing columns: {missing}")
    raw_index = pd.DatetimeIndex(
        pd.to_datetime(original_index if original_index is not None else frame.index,
                       utc=True, errors="coerce")
    )
    invalid_timestamps = int(raw_index.isna().sum())
    valid = frame.copy()
    valid.index = raw_index
    valid = valid.loc[~valid.index.isna()]
    duplicate_count = int(valid.index.duplicated(keep=False).sum())
    unsorted = not valid.index.is_monotonic_increasing
    # Validate every received row before de-duplication so a bad duplicate
    # cannot be hidden by whichever provider row happens to be retained.
    raw_valid = valid.copy()
    for column in REQUIRED:
        raw_valid[column] = pd.to_numeric(raw_valid[column], errors="coerce")
    raw_numeric = raw_valid[list(REQUIRED)]
    valid = valid.sort_index()
    valid = valid.loc[~valid.index.duplicated(keep="last")]

    for column in REQUIRED:
        valid[column] = pd.to_numeric(valid[column], errors="coerce")
    numeric = raw_numeric
    missing_ohlc_rows = int(numeric.isna().any(axis=1).sum())
    nonfinite_ohlc_rows = int(
        (~np.isfinite(numeric.to_numpy(dtype=float))).any(axis=1).sum()
    )
    nonpositive_rows = int((numeric <= 0).any(axis=1).sum())
    high_invalid = raw_valid["High"] < raw_valid[["Open", "Close", "Low"]].max(axis=1)
    low_invalid = raw_valid["Low"] > raw_valid[["Open", "Close", "High"]].min(axis=1)
    geometry_invalid_rows = int((high_invalid | low_invalid).sum())

    index = valid.index
    deltas = index.to_series().diff().dropna().dt.total_seconds() / 3600.0
    short_gaps = deltas[(deltas > 1.05) & (deltas <= 24.0)]
    long_closures = deltas[deltas > 24.0]
    missing_hour_estimate = int(np.maximum(np.rint(short_gaps).astype(int) - 1, 0).sum())
    returns = np.log(valid["Close"].where(valid["Close"] > 0)).diff()
    return_outliers = int((returns.abs() > 0.02).sum())

    errors = []
    warnings = []
    if invalid_timestamps:
        errors.append("Invalid timestamps are present.")
    if duplicate_count:
        errors.append("Duplicate timestamps are present.")
    if missing_ohlc_rows:
        errors.append("Rows contain missing or non-numeric OHLC values.")
    if nonfinite_ohlc_rows:
        errors.append("Rows contain non-finite OHLC values.")
    if nonpositive_rows:
        errors.append("Rows contain non-positive OHLC prices.")
    if geometry_invalid_rows:
        errors.append("Rows violate OHLC high/low geometry.")
    if unsorted:
        warnings.append("Input timestamps were not sorted; audit sorted them for analysis.")
    if missing_hour_estimate:
        warnings.append("Short intraday gaps were found; inspect before training.")
    if return_outliers:
        warnings.append("Large absolute hourly returns (>2%) found; verify against source data.")
    if len(long_closures):
        warnings.append("Long closures (>24h), commonly weekends/holidays, are reported separately and not counted as missing candles.")

    return {
        "status": "failed" if errors else "warning" if warnings else "passed",
        "rows_input": int(len(frame)),
        "rows_unique_sorted": int(len(valid)),
        "start_utc": index.min().isoformat() if len(index) else None,
        "end_utc": index.max().isoformat() if len(index) else None,
        "invalid_timestamps": invalid_timestamps,
        "duplicate_timestamp_rows": duplicate_count,
        "input_was_sorted": not unsorted,
        "missing_ohlc_rows": missing_ohlc_rows,
        "nonfinite_ohlc_rows": nonfinite_ohlc_rows,
        "nonpositive_ohlc_rows": nonpositive_rows,
        "invalid_ohlc_geometry_rows": geometry_invalid_rows,
        "short_gap_count": int(len(short_gaps)),
        "estimated_missing_intraday_hours": missing_hour_estimate,
        "long_closure_count": int(len(long_closures)),
        "max_short_gap_hours": float(short_gaps.max()) if len(short_gaps) else 0.0,
        "max_long_closure_hours": float(long_closures.max()) if len(long_closures) else 0.0,
        "hourly_return_outliers_over_2pct": return_outliers,
        "errors": errors,
        "warnings": warnings,
        "policy": "No interpolation or synthetic candles are created; long closures are not automatically classified as missing market data.",
    }


def audit_csv(path: str) -> dict:
    raw = pd.read_csv(path)
    if "datetime" not in raw.columns:
        raise ValueError("CSV must contain a datetime column.")
    timestamps = pd.to_datetime(raw["datetime"], utc=True, errors="coerce")
    frame = raw.drop(columns=["datetime"]).copy()
    result = audit_frame(frame, original_index=timestamps)
    with open(path, "rb") as handle:
        result["csv_sha256"] = hashlib.sha256(handle.read()).hexdigest()
    manifest_path = path + ".manifest.json"
    result["manifest"] = {"status": "not_found", "path": manifest_path}
    if not os.path.isfile(manifest_path):
        result["errors"].append(
            "Acquisition manifest is missing; source lineage and file integrity cannot be checked."
        )
        result["status"] = "failed"
        result["training_ready"] = False
        return result

    try:
        with open(manifest_path, "rb") as handle:
            manifest_bytes = handle.read()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        result["errors"].append(f"Acquisition manifest cannot be read: {type(exc).__name__}.")
        result["status"] = "failed"
        result["training_ready"] = False
        return result
    if not isinstance(manifest, dict):
        result["errors"].append("Acquisition manifest must be a JSON object.")
        result["status"] = "failed"
        result["training_ready"] = False
        return result

    checks = {
        "csv_sha256": manifest.get("csv_sha256") == result["csv_sha256"],
        "timeframe": manifest.get("timeframe") == "H1",
        "symbol": manifest.get("symbol") == "EUR/USD",
        "completed_candles_only": manifest.get("completed_candles_only") is True,
        "rows": manifest.get("rows") == result["rows_input"],
        "start_utc": manifest.get("start_utc") == result["start_utc"],
        "end_utc": manifest.get("end_utc") == result["end_utc"],
        "source_label": isinstance(manifest.get("source_label"), str)
                        and bool(manifest.get("source_label").strip()),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    result["manifest"] = {
        "status": "verified" if not failed_checks else "invalid",
        "path": manifest_path,
        "source_label": manifest.get("source_label"),
        "source_endpoint": manifest.get("source_endpoint"),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "symbol": manifest.get("symbol"),
        "timeframe": manifest.get("timeframe"),
        "independence_verified": manifest.get("independence_verified") is True,
        "checks": checks,
        "failed_checks": failed_checks,
        "integrity_note": (
            "SHA-256 verifies that this manifest matches the CSV bytes; it does not "
            "independently authenticate the provider or prove source independence."
        ),
    }
    if failed_checks:
        result["errors"].append(
            "Acquisition manifest failed checks: " + ", ".join(failed_checks) + "."
        )
        result["status"] = "failed"
    result["training_ready"] = (
        not failed_checks
        and not result["errors"]
        and result["short_gap_count"] == 0
        and result["hourly_return_outliers_over_2pct"] == 0
    )
    if not result["training_ready"] and not failed_checks and not result["errors"]:
        result["training_blockers"] = []
        if result["short_gap_count"]:
            result["training_blockers"].append("unresolved_intraday_gaps")
        if result["hourly_return_outliers_over_2pct"]:
            result["training_blockers"].append("unverified_large_hourly_returns")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="H1 CSV with datetime and OHLC columns")
    parser.add_argument("--output", default="eurusd_h1_audit.json")
    args = parser.parse_args()
    report = audit_csv(args.input)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["status"] == "failed":
        raise SystemExit("Historical data audit failed; do not train on this file.")
    if not report.get("training_ready", False):
        raise SystemExit(
            "Audit completed, but H1 history is not training/evaluation-ready; "
            "resolve intraday gaps or unverified large returns."
        )


if __name__ == "__main__":
    main()
