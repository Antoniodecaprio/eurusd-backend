"""Audit EUR/USD H1 history and report recoverable quality issues.

The audit sorts observations for analysis and reports quality warnings. It
does not fill, interpolate, or silently rewrite source candles.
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

    # Convert and validate every received candle before any de-duplication.
    # A malformed row is quarantined from the analytical series, not allowed
    # to contaminate returns/gap calculations and not allowed to erase good
    # observations elsewhere in the file.
    raw_valid = valid.copy()
    for column in REQUIRED:
        raw_valid[column] = pd.to_numeric(raw_valid[column], errors="coerce")
    numeric = raw_valid[list(REQUIRED)]
    values = numeric.to_numpy(dtype=float)
    finite_rows = np.isfinite(values).all(axis=1)
    missing_ohlc_mask = numeric.isna().any(axis=1)
    nonfinite_ohlc_mask = pd.Series(~finite_rows, index=numeric.index) & ~missing_ohlc_mask
    nonpositive_mask = (numeric <= 0).any(axis=1)
    high_invalid = raw_valid["High"] < raw_valid[["Open", "Close", "Low"]].max(axis=1)
    low_invalid = raw_valid["Low"] > raw_valid[["Open", "Close", "High"]].min(axis=1)
    geometry_invalid_mask = (high_invalid | low_invalid).fillna(False)

    missing_ohlc_rows = int(missing_ohlc_mask.sum())
    nonfinite_ohlc_rows = int(nonfinite_ohlc_mask.sum())
    nonpositive_rows = int(nonpositive_mask.sum())
    geometry_invalid_rows = int(geometry_invalid_mask.sum())
    usable_mask = (
        ~missing_ohlc_mask
        & ~nonfinite_ohlc_mask
        & ~nonpositive_mask
        & ~geometry_invalid_mask
    )
    usable_source = raw_valid.loc[usable_mask].copy()

    # Identical duplicate candles can be safely collapsed. Conflicting
    # duplicate timestamps cannot be resolved without source/provider evidence.
    duplicate_groups = raw_valid.loc[raw_valid.index.duplicated(keep=False)]
    identical_duplicate_groups = 0
    conflicting_duplicate_groups = 0
    if len(duplicate_groups):
        for _, group in duplicate_groups.groupby(level=0, sort=False):
            if len(group[list(REQUIRED)].drop_duplicates()) == 1:
                identical_duplicate_groups += 1
            else:
                conflicting_duplicate_groups += 1

    valid = valid.sort_index()
    valid = valid.loc[~valid.index.duplicated(keep="last")]
    analysis = usable_source.sort_index()
    analysis = analysis.loc[~analysis.index.duplicated(keep="last")]

    # Timestamp diagnostics use all valid timestamp labels; price-return and
    # candle-gap calculations use only quarantined-clean OHLC observations.
    index = analysis.index
    timestamp_index = valid.index
    # Measure timestamp convention on the received timestamps, before sorting
    # or de-duplication, so the diagnostic describes the source faithfully.
    source_times = raw_index[~raw_index.isna()]
    non_hour_aligned_timestamps = sum(
        stamp.minute != 0 or stamp.second != 0 or stamp.microsecond != 0
        for stamp in source_times
    )
    deltas = timestamp_index.to_series().diff().dropna().dt.total_seconds() / 3600.0
    non_hour_aligned_gaps = int((np.abs(deltas - np.round(deltas)) > 1e-6).sum())
    # Twelve Data's observed H1 series does not have a stable Sunday
    # first-candle timestamp across the sample (it varies around the reopen),
    # and holiday/weekly closures can span >24h. Do not infer missing bars
    # inside those closures. Audit only short intraday gaps during the
    # provider's consistently populated weekday session. Friday's final
    # observed candle is at 16:00 New York; the 17:00 slot is outside session.
    def is_provider_session_open(stamp):
        local = stamp.tz_convert("America/New_York")
        weekday, hour = local.weekday(), local.hour
        return weekday in (0, 1, 2, 3) or (weekday == 4 and hour < 16)

    missing_session_hours = 0
    unresolved_gap_count = 0
    for previous, current in zip(index[:-1], index[1:]):
        elapsed_hours = (current - previous).total_seconds() / 3600.0
        # Long intervals include ordinary weekends and holiday closures.
        # Their interior cannot be audited reliably from timestamps alone.
        if elapsed_hours <= 1.05 or elapsed_hours > 24.0:
            continue
        slots = pd.date_range(
            start=previous + pd.Timedelta(hours=1),
            end=current - pd.Timedelta(hours=1),
            freq="h",
        )
        missing_here = sum(1 for slot in slots if is_provider_session_open(slot))
        if missing_here:
            unresolved_gap_count += 1
            missing_session_hours += int(missing_here)

    short_gaps = deltas[(deltas > 1.05) & (deltas <= 24.0)]
    long_closures = deltas[deltas > 24.0]
    returns = np.log(analysis["Close"]).diff()
    return_outliers = int((returns.abs() > 0.02).sum())

    errors = []
    warnings = []
    if invalid_timestamps:
        errors.append("Invalid timestamps are present.")
    if conflicting_duplicate_groups:
        errors.append("Conflicting OHLC values share duplicate timestamps.")
    elif identical_duplicate_groups:
        warnings.append("Identical duplicate candles were collapsed for analysis.")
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
    if non_hour_aligned_timestamps or non_hour_aligned_gaps:
        warnings.append("Non-hour-aligned timestamps or intervals were found; verify candle boundaries before training.")
    if unresolved_gap_count:
        warnings.append("Missing H1 candle opens inside the expected FX trading session were found.")
    if return_outliers:
        warnings.append("Large absolute hourly returns (>2%) found; verify against source data.")
    if len(long_closures):
        warnings.append("Long closures (>24h), commonly weekends/holidays, are reported separately and not counted as missing candles.")

    return {
        "status": "failed" if errors else "warning" if warnings else "passed",
        "rows_input": int(len(frame)),
        "rows_unique_sorted": int(len(valid)),
        "usable_ohlc_rows": int(len(analysis)),
        "excluded_ohlc_rows": int(len(raw_valid) - int(usable_mask.sum())),
        "identical_duplicate_groups": int(identical_duplicate_groups),
        "conflicting_duplicate_groups": int(conflicting_duplicate_groups),
        "start_utc": timestamp_index.min().isoformat() if len(timestamp_index) else None,
        "end_utc": timestamp_index.max().isoformat() if len(timestamp_index) else None,
        "invalid_timestamps": invalid_timestamps,
        "duplicate_timestamp_rows": duplicate_count,
        "input_was_sorted": not unsorted,
        "non_hour_aligned_timestamps": non_hour_aligned_timestamps,
        "non_hour_aligned_gaps": non_hour_aligned_gaps,
        "missing_ohlc_rows": missing_ohlc_rows,
        "nonfinite_ohlc_rows": nonfinite_ohlc_rows,
        "nonpositive_ohlc_rows": nonpositive_rows,
        "invalid_ohlc_geometry_rows": geometry_invalid_rows,
        "short_gap_count": int(len(short_gaps)),
        "estimated_missing_intraday_hours": int(np.maximum(np.ceil(short_gaps - 1.0), 0).sum()) if len(short_gaps) else 0,
        "unresolved_session_gap_count": int(unresolved_gap_count),
        "missing_expected_session_hours": int(missing_session_hours),
        "session_calendar": "Mon-Thu 00:00-24:00; Fri before 16:00 America/New_York; Sunday reopen/long closures excluded",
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
    # Parse each source value independently. Pandas may infer one format
    # from the first CSV row and coerce later ISO variants (space vs "T")
    # to NaT when a column contains mixed but valid timestamp strings.
    timestamps = pd.DatetimeIndex([
        pd.to_datetime(value, utc=True, errors="coerce")
        for value in raw["datetime"]
    ])
    # Count alignment on the original source labels, before sorting or
    # de-duplication. NaT values are handled separately as invalid timestamps.
    non_hour_aligned_source_rows = sum(
        not pd.isna(stamp)
        and (stamp.minute != 0 or stamp.second != 0 or stamp.microsecond != 0)
        for stamp in timestamps
    )
    frame = raw.drop(columns=["datetime"]).copy()
    result = audit_frame(frame, original_index=timestamps)
    result["non_hour_aligned_timestamps"] = non_hour_aligned_source_rows
    if non_hour_aligned_source_rows and not any(
        "Non-hour-aligned" in warning for warning in result["warnings"]
    ):
        result["warnings"].append(
            "Non-hour-aligned source candle labels found; retain provider convention metadata."
        )
        result["status"] = "warning"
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
    blockers = []
    if failed_checks:
        blockers.append("invalid_acquisition_manifest")
    # Keep row-level defects visible in errors and counters, but don't discard
    # every valid observation because a subset of rows needs quarantine.
    # Invalid timestamps are excluded by audit_frame; duplicate timestamps
    # are only a blocker when the OHLC values conflict; identical repeats can
    # be collapsed without changing the observed price history.
    if result["conflicting_duplicate_groups"] > 0:
        blockers.append("conflicting_duplicate_timestamps")
    if result["usable_ohlc_rows"] <= 0:
        blockers.append("no_usable_ohlc_rows")
    result["training_blockers"] = blockers
    result["training_ready"] = not blockers
    result["usable_for_research"] = result["usable_ohlc_rows"] > 0 and not failed_checks
    result["data_quality_mode"] = "recoverable_warnings"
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
            "Audit completed, but acquisition/integrity checks failed or no usable rows remain."
        )


if __name__ == "__main__":
    main()
