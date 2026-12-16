"""AIRE operational health, reflection history, and guarded reflection trigger."""
from __future__ import annotations

import os
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Header, HTTPException, Query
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

@router.post("/v6/aire/reflect")
def trigger_daily_reflection(
    cron_secret: str | None = Header(default=None, alias="X-Arena-Cron-Secret"),
):
    """Run a guarded, append-only AIRE reflection over matured Arena outcomes.

    The V6 Render process scheduler invokes this function internally with the
    existing server-side secret. Authenticated manual invocations remain
    possible; the reflection cannot promote models, change forecasts, or enable
    broker execution.
    """
    expected_secret = os.getenv("V6_ARENA_CRON_SECRET", "").strip()
    if not expected_secret:
        raise HTTPException(
            status_code=503,
            detail="aire_reflection_secret_not_configured",
        )
    if not cron_secret or not secrets.compare_digest(cron_secret, expected_secret):
        raise HTTPException(status_code=401, detail="invalid_aire_reflection_secret")

    now = datetime.now(timezone.utc)
    try:
        from ..forecast_arena import ArenaStore
        from .service import run_daily_reflection

        records = ArenaStore().history(since=now - timedelta(days=28), limit=500)
        return run_daily_reflection(records, now=now)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"aire_reflection_failed:{type(exc).__name__}",
        ) from exc
