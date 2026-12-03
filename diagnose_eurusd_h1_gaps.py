"""Print exact EUR/USD H1 timestamp gaps for manual provider verification.

This diagnostic never fills candles or changes the source CSV. It deliberately
reports candidate gaps rather than deciding that every gap is a provider defect.
"""
import argparse
import json

import pandas as pd


def inspect(path):
    raw = pd.read_csv(path)
    if "datetime" not in raw:
        raise ValueError("CSV must contain a datetime column.")
    stamps = pd.to_datetime(raw["datetime"], utc=True, errors="coerce")
    if stamps.isna().any():
        raise ValueError("CSV contains invalid timestamps.")
    index = pd.DatetimeIndex(stamps).sort_values().drop_duplicates()
    gaps = []
    for previous, current in zip(index[:-1], index[1:]):
        elapsed = (current - previous).total_seconds() / 3600.0
        # Match the conservative production audit: do not infer the interior
        # of long weekend/holiday closures from timestamps alone.
        if elapsed <= 1.05 or elapsed > 24.0:
            continue
        previous_ny = previous.tz_convert("America/New_York")
        current_ny = current.tz_convert("America/New_York")
        slots = pd.date_range(
            previous + pd.Timedelta(hours=1),
            current - pd.Timedelta(hours=1),
            freq="h",
        )
        expected_weekday_slots = []
        for slot in slots:
            local = slot.tz_convert("America/New_York")
            # Conservative weekday screen, not an exchange holiday calendar.
            # Friday after 16:00 and all Sunday hours are excluded.
            if local.weekday() in (0, 1, 2, 3) or (
                local.weekday() == 4 and local.hour < 16
            ):
                expected_weekday_slots.append(slot)
        if expected_weekday_slots:
            gaps.append({
                "previous_utc": previous.isoformat(),
                "next_utc": current.isoformat(),
                "elapsed_hours": elapsed,
                "previous_new_york": previous_ny.isoformat(),
                "next_new_york": current_ny.isoformat(),
                "candidate_missing_h1_opens_utc": [
                    stamp.isoformat() for stamp in expected_weekday_slots
                ],
                "candidate_count": len(expected_weekday_slots),
                "verification_status": "unverified_provider_gap",
            })
    return {
        "rows": len(raw),
        "unique_timestamps": len(index),
        "start_utc": index.min().isoformat() if len(index) else None,
        "end_utc": index.max().isoformat() if len(index) else None,
        "candidate_gap_count": len(gaps),
        "candidate_missing_h1_count": sum(x["candidate_count"] for x in gaps),
        "policy_note": (
            "Weekday candidates are not automatically confirmed defects. "
            "Check provider history and the relevant holiday/session calendar. "
            "Intervals longer than 24h are excluded rather than guessed."
        ),
        "gaps": gaps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="eurusd_h1_gap_diagnostics.json")
    args = parser.parse_args()
    result = inspect(args.input)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
