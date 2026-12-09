"""Offline training entry point for the accuracy-first EUR/USD engine.

Input CSV must contain datetime, Open, High, Low, Close. Only completed H1 bars
should be supplied. The resulting artifact is written to ACCURACY_MODEL_PATH.
"""
import argparse
import json
import logging
import pandas as pd
from accuracy_engine import train_artifact, train_multi_horizon_artifacts
from audit_eurusd_h1 import audit_csv

logging.basicConfig(level=logging.INFO)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV with datetime,Open,High,Low,Close")
    parser.add_argument("--output", default="artifacts/eurusd_72h_accuracy.joblib")
    parser.add_argument("--horizon-hours", type=int, default=72,
                        help="Used in single-horizon mode when --horizons is empty")
    parser.add_argument("--horizons", default="6,12,24,48,72",
                        help="Comma-separated direct forecast horizons in completed H1 bars")
    parser.add_argument("--provenance-note", default="",
                        help="Explain provider lineage, backfills, transformations and known limitations")
    args = parser.parse_args()
    audit = audit_csv(args.input)
    print("Historical data audit:")
    print(json.dumps(audit, indent=2, allow_nan=False))
    if not audit.get("training_ready", False):
        raise SystemExit(
            "Historical data is not training-ready; resolve manifest, intraday-gap, "
            "and large-return blockers before fitting."
        )
    frame = pd.read_csv(args.input)
    if "datetime" not in frame:
        raise SystemExit("CSV must include a datetime column.")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    if frame["datetime"].isna().any():
        raise SystemExit("CSV contains invalid timestamps; refusing to drop rows silently.")
    frame = frame.set_index("datetime").sort_index()
    if frame.index.has_duplicates:
        raise SystemExit("CSV contains duplicate timestamps; refusing to deduplicate silently.")
    manifest = audit["manifest"]
    source_metadata = {
        "source_label": manifest["source_label"],
        "source_endpoint": manifest.get("source_endpoint"),
        "symbol": manifest["symbol"],
        "timeframe": manifest["timeframe"],
        "provenance_note": args.provenance_note,
        "independence_verified": manifest["independence_verified"],
        "csv_sha256": audit["csv_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
    }
    metrics = train_artifact(
        frame, args.output, horizon=args.horizon_hours,
        source_metadata=source_metadata,
    )
    print(pd.Series(metrics).to_json(indent=2, default_handler=str))
    if not metrics.get("promotion_passed", False):
        raise SystemExit("Artifact trained for research, but promotion gates failed. Do not enable it in production.")

if __name__ == "__main__":
    main()
