"""AIRE reflection and operations over settled Forecast Arena evidence."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from uuid import uuid4, uuid5, NAMESPACE_URL
from typing import Any
from .contracts import serialise_contract
from .reflection import build_reflection_report
from .store import AIREStore

def run_daily_reflection(arena_records: list[dict[str, Any]], *, now: datetime | None = None) -> dict[str, Any]:
    current = now or datetime.now(timezone.utc)
    start = current - timedelta(days=28)
    store = AIREStore()
    owner = str(uuid4())
    if not store.acquire_lease("daily-reflection", owner, lease_seconds=3600):
        return {"status": "skipped", "reason": "reflection_lease_already_held"}
    try:
        settled = []
        for record in arena_records:
            outcome, issued = record.get("outcome"), record.get("issued_at")
            if not isinstance(outcome, dict) or outcome.get("status") != "scored" or not isinstance(issued, str):
                continue
            try:
                stamp = datetime.fromisoformat(issued.replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if start <= stamp <= current:
                settled.append(record)
        report = build_reflection_report(settled, window_start=start, window_end=current)
        payload = serialise_contract(report)
        payload["report_id"] = str(uuid5(NAMESPACE_URL, f"aire-daily-reflection:{current.date().isoformat()}"))
        payload.update({"findings": list(report.findings), "proposals": list(report.proposals),
                        "limitations": list(report.limitations)})
        store.save_reflection(payload)
        return {"status": "recorded", "report": payload}
    finally:
        store.release_lease("daily-reflection", owner)
