"""Read-only API for V6 stacked intelligence memory and focus."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from .store import IntelligenceStore

router = APIRouter()


@router.get("/v6/intelligence/memory")
def intelligence_memory(limit: int = Query(20, ge=1, le=100)):
    try:
        store = IntelligenceStore()
        return {"status": "available", "snapshots": store.recent_snapshots(limit),
                "auxiliary_source_series": store.recent_source_series(limit)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"intelligence_memory_unavailable:{type(exc).__name__}") from exc


@router.get("/v6/intelligence/memory/{snapshot_id}")
def intelligence_snapshot(snapshot_id: str):
    try:
        snapshot = IntelligenceStore().get_snapshot(snapshot_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="intelligence_snapshot_not_found")
        return {"status": "available", "snapshot": snapshot}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"intelligence_snapshot_unavailable:{type(exc).__name__}") from exc


@router.get("/v6/intelligence/sources/{snapshot_id}")
def intelligence_source_series(snapshot_id: str):
    try:
        snapshot = IntelligenceStore().get_source_series_snapshot(snapshot_id)
        if snapshot is None:
            raise HTTPException(status_code=404, detail="intelligence_source_snapshot_not_found")
        return {"status": "available", "snapshot": snapshot}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"intelligence_source_snapshot_unavailable:{type(exc).__name__}") from exc


@router.get("/v6/intelligence/focus")
def intelligence_focus(limit: int = Query(20, ge=1, le=100)):
    try:
        store = IntelligenceStore()
        return {"status": "available", "decisions": store.recent_focus(limit),
                "governance": {"forecast_weights_mutable": False,
                               "standalone_models_can_be_blocked": False,
                               "trading_enabled": False}}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"intelligence_focus_unavailable:{type(exc).__name__}") from exc
