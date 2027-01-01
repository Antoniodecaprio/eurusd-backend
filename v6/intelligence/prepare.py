"""Shared pre-forecast intelligence step for every Forecast Arena runner."""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("eurusd_v6.intelligence")


def attach_intelligence(candles: Any, metadata: dict[str, Any]) -> dict[str, Any]:
    """Build and persist the data snapshot and focus decision before a forecast.

    Adds ``metadata["intelligence"]`` in place and returns a status summary.
    Failures are reported in the status and never block the forecast.
    """
    status: dict[str, Any] = {"snapshot": "unavailable", "focus": "unavailable"}
    try:
        from .data_fabric import build_data_snapshot, snapshot_payload
        from .focus import build_focus_decision, focus_payload

        snapshot = build_data_snapshot(candles, metadata, symbol="EUR/USD", timeframe="H1")
        focus = build_focus_decision(candles, snapshot.snapshot_id, metadata.get("quality") or {})
        metadata["intelligence"] = {
            "snapshot_id": snapshot.snapshot_id,
            "focus_decision_id": focus.decision_id,
            "focus_priority": focus.priority,
            "focus_profile": focus.compute_profile,
            "focus_areas": [area.get("area") for area in focus.attention_areas],
            "provider_family": snapshot.provider_family,
            "source_independence_status": snapshot.independence_status,
            "provider_comparison": {"status": "deferred_until_forecast_persisted", "snapshot_ids": []},
        }
        status.update({
            "snapshot_id": snapshot.snapshot_id, "focus_decision_id": focus.decision_id,
            "focus_priority": focus.priority, "focus_profile": focus.compute_profile,
            "focus_score": focus.focus_score,
        })
        try:
            from .store import IntelligenceStore

            memory = IntelligenceStore()
            snapshot_saved = memory.save_snapshot(snapshot_payload(snapshot))
            focus_saved = memory.save_focus_decision(focus_payload(focus))
            status["snapshot"] = "persisted" if snapshot_saved else "already_present_or_not_confirmed"
            status["focus"] = "persisted" if focus_saved else "already_present_or_not_confirmed"
        except Exception as memory_exc:
            logger.exception("V6 intelligence memory persistence unavailable")
            status.update({
                "snapshot": "unavailable", "focus": "unavailable",
                "persistence_error": type(memory_exc).__name__,
            })
    except Exception as exc:
        logger.exception("V6 intelligence focus computation unavailable")
        status["error"] = type(exc).__name__
    return status
