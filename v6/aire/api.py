"""Read-only API for AIRE operational health and reflection history."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from .store import AIREStore

router = APIRouter()


@router.get("/v6/aire/health")
def aire_health():
    try:
        store = AIREStore()
        return {"status": "available", "model_health": store.model_health(),
                "latest_reflection": store.latest_reflection()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"aire_health_unavailable:{type(exc).__name__}") from exc


@router.get("/v6/aire/reflections")
def aire_reflections(limit: int = Query(20, ge=1, le=100)):
    try:
        return {"status": "available", "reports": AIREStore().recent_reflections(limit)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"aire_reflections_unavailable:{type(exc).__name__}") from exc
