"""Read-only access to the versioned EUR/USD H1 historical gap register.

The register is diagnostic metadata. It is never used to edit, fill, filter,
or otherwise mutate market-price candles.
"""
import csv
from collections import Counter
from functools import lru_cache
from pathlib import Path

REGISTER_PATH = (
    Path(__file__).resolve().parent
    / "data_quality"
    / "eurusd_h1_short_gap_register_2022_2024.csv"
)
REQUIRED_COLUMNS = {
    "gap_id",
    "previous_candle_open_utc",
    "next_candle_open_utc",
    "elapsed_hours",
    "classification",
    "confidence",
    "evidence_status",
    "analysis",
    "verification_note",
}


@lru_cache(maxsize=1)
def _load_records():
    """Load and validate the committed CSV once per process."""
    with REGISTER_PATH.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Gap register is missing required columns: "
                + ", ".join(sorted(missing))
            )
        records = []
        seen_ids = set()
        for row in reader:
            gap_id = (row.get("gap_id") or "").strip()
            if not gap_id or gap_id in seen_ids:
                raise ValueError("Gap register contains a blank or duplicate gap_id")
            seen_ids.add(gap_id)
            try:
                elapsed = float(row["elapsed_hours"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid elapsed_hours for {gap_id}") from exc
            if elapsed <= 1.05 or elapsed > 24.0:
                raise ValueError(f"Out-of-scope interval in short-gap register: {gap_id}")
            records.append({key: (value or "").strip() for key, value in row.items()})
        return tuple(records)


def get_gap_register_payload():
    """Return stable metadata and records suitable for a FastAPI JSON response."""
    records = [dict(record) for record in _load_records()]
    counts = Counter(row["classification"] for row in records)
    return {
        "register_id": "eurusd_h1_short_gap_register_2022_2024",
        "version": 1,
        "source": "Twelve Data EUR/USD H1 historical re-fetch",
        "period": {"start": "2022-01-01", "end": "2024-12-31"},
        "record_count": len(records),
        "classification_counts": dict(sorted(counts.items())),
        "is_price_data": False,
        "mutates_market_history": False,
        "records": records,
        "limitations": [
            "Classifications are evidence notes, not definitive proof of market closure or provider fault.",
            "Re-fetch reproducibility does not prove source completeness or independence.",
            "The register is not a complete FX trading-session calendar.",
            "No candles are inserted, deleted, interpolated, or altered.",
        ],
    }
