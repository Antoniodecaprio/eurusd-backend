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
        payload["findings"] = list(report.findings)
        payload["proposals"] = list(report.proposals)
        payload["limitations"] = list(report.limitations)
        # Meta-reflection: AIRE also reviews whether the data-memory and focus
        # layers are functioning. This is observational and cannot change models.
        try:
            from ..intelligence.store import IntelligenceStore
            intelligence = IntelligenceStore()
            snapshots = intelligence.recent_snapshots(100)
            source_series = intelligence.recent_source_series(100)
            focus_rows = intelligence.recent_focus(100)
            provider_families = sorted({str(row.get("provider_family", "unknown")) for row in snapshots})
            unknown_lineage = sum(row.get("independence_status") == "unknown" for row in snapshots)
            focus_counts = {}
            focus_areas = {}
            for row in focus_rows:
                priority = str(row.get("priority", "unknown"))
                focus_counts[priority] = focus_counts.get(priority, 0) + 1
                for area in row.get("attention_areas") or []:
                    name = str(area.get("area", "unknown"))
                    focus_areas[name] = focus_areas.get(name, 0) + 1
            payload.setdefault("findings", []).append({
                "kind": "intelligence_stack_health",
                "market_snapshot_count": len(snapshots),
                "macro_source_series_snapshot_count": len(source_series),
                "provider_families_observed": provider_families,
                "unknown_lineage_snapshot_count": unknown_lineage,
                "focus_priority_distribution": focus_counts,
                "focus_area_frequency": focus_areas,
                "status": "observed" if snapshots or source_series or focus_rows else "no_intelligence_history",
            })
            if not snapshots:
                payload.setdefault("limitations", []).append("No persistent market snapshots were available to meta-reflect on.")
            if unknown_lineage:
                payload.setdefault("limitations", []).append("Some provider snapshots have unknown upstream lineage and must not be counted as independent evidence.")
        except Exception as intelligence_exc:
            payload.setdefault("findings", []).append({
                "kind": "intelligence_stack_health",
                "status": "unavailable",
                "error_type": type(intelligence_exc).__name__,
            })
            payload.setdefault("limitations", []).append("AIRE could not inspect persistent data-memory/focus history during this reflection.")

        payload["report_id"] = str(uuid5(NAMESPACE_URL, f"aire-daily-reflection:{current.date().isoformat()}"))
        store.save_reflection(payload)
        return {"status": "recorded", "report": payload}
    finally:
        store.release_lease("daily-reflection", owner)
