"""Offline chronological regime challenger benchmark.

Input CSV columns: datetime,Open,High,Low,Close. Use completed H1 bars only.
The output evaluates next-H1 volatility-event probabilities, not 72h direction.
"""
import argparse
import json
import logging
import pandas as pd

from accuracy_engine import evaluate_regime_challengers
from audit_eurusd_h1 import audit_csv

logging.basicConfig(level=logging.INFO)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV containing datetime and OHLC columns")
    parser.add_argument("--output", default="regime_challenger_results.json")
    parser.add_argument("--step-hours", type=int, default=168,
                        help="Spacing between forecast origins; default one week")
    parser.add_argument("--max-origins", type=int, default=12)
    parser.add_argument("--history-hours", type=int, default=24 * 365,
                        help="Rolling estimation window; default one year")
    parser.add_argument("--event-quantile", type=float, default=0.80)
    args = parser.parse_args()

    audit = audit_csv(args.input)
    print("Historical data audit:")
    print(json.dumps(audit, indent=2, allow_nan=False))
    if not audit.get("training_ready", False):
        raise SystemExit(
            "Historical data is not evaluation-ready; resolve manifest, intraday-gap, "
            "and large-return blockers before evaluation."
        )
    frame = pd.read_csv(args.input)
    if "datetime" not in frame.columns:
        raise SystemExit("CSV must contain a datetime column.")
    frame["datetime"] = pd.to_datetime(frame["datetime"], utc=True, errors="coerce")
    if frame["datetime"].isna().any():
        raise SystemExit("CSV contains invalid timestamps; refusing to drop rows silently.")
    frame = frame.set_index("datetime").sort_index()
    if frame.index.has_duplicates:
        raise SystemExit("CSV contains duplicate timestamps; refusing to deduplicate silently.")
    result = evaluate_regime_challengers(
        frame,
        step_hours=args.step_hours,
        max_origins=args.max_origins,
        min_history=24 * 30,
        history_hours=args.history_hours,
        event_quantile=args.event_quantile,
    )
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("models", {}).get("markov", {}).get("status") != "scored":
        raise SystemExit("Markov challenger did not produce enough valid forecasts.")
    if result.get("models", {}).get("hmm", {}).get("status") != "scored":
        raise SystemExit("HMM challenger did not produce enough valid forecasts.")


if __name__ == "__main__":
    main()
