"""Offline training entry point for the accuracy-first EUR/USD engine.

Input CSV must contain datetime, Open, High, Low, Close. Only completed H1 bars
should be supplied. The resulting artifact is written to ACCURACY_MODEL_PATH.
"""
import argparse
import logging
import pandas as pd
from accuracy_engine import train_artifact

logging.basicConfig(level=logging.INFO)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV with datetime,Open,High,Low,Close")
    parser.add_argument("--output", default="artifacts/eurusd_72h_accuracy.joblib")
    parser.add_argument("--horizon-hours", type=int, default=72)
    parser.add_argument("--source-label", default="unspecified",
                        help="Historical feed label, e.g. Twelve Data, Dukascopy, or broker export")
    parser.add_argument("--provenance-note", default="",
                        help="Explain provider lineage, backfills, transformations and known limitations")
    parser.add_argument("--independence-verified", action="store_true",
                        help="Only set after independently verifying upstream historical data lineage")
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    if "datetime" not in frame:
        raise SystemExit("CSV must include a datetime column.")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["datetime"]).set_index("datetime").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    source_metadata = {
        "source_label": args.source_label,
        "provenance_note": args.provenance_note,
        "independence_verified": args.independence_verified,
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
