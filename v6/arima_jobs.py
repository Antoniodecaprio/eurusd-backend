"""Asynchronous job API for expensive, read-only ARIMA research backtests.

The synchronous research endpoint remains available for scripts. The job API
lets mobile clients poll without holding an HTTP request open for the full fit.
Results are computed by the same market-data and scoring functions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import RLock
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query

from .market_data import fetch_timeframe
from .research_models import backtest_arima_multiple_horizons

router = APIRouter()
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v6-arima-research")
_LOCK = RLock()
_JOBS: dict[str, dict[str, Any]] = {}
_INFLIGHT: dict[tuple[tuple[int, ...], int], str] = {}
_JOB_TTL = timedelta(hours=1)
_MAX_RETAINED_JOBS = 32


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_horizons(raw: str) -> tuple[int, ...]:
    try:
        horizons = tuple(dict.fromkeys(
            int(part.strip()) for part in raw.split(",") if part.strip()
        ))
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Horizons must be comma-separated integers",
        ) from exc
    if not horizons or len(horizons) > 3 or any(
        horizon < 1 or horizon > 720 for horizon in horizons
    ):
        raise HTTPException(
            status_code=400,
            detail="Provide one to three H1 horizons between 1 and 720 bars",
        )
    return horizons


def _prune_jobs() -> None:
    cutoff = datetime.now(timezone.utc) - _JOB_TTL
    for job_id, job in list(_JOBS.items()):
        if job.get("status") not in {"completed", "failed"}:
            continue
        completed = job.get("completed_at")
        try:
            stamp = datetime.fromisoformat(str(completed).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            stamp = cutoff - timedelta(seconds=1)
        if stamp < cutoff:
            _JOBS.pop(job_id, None)
    if len(_JOBS) > _MAX_RETAINED_JOBS:
        terminal = sorted(
            (
                (job.get("completed_at") or job.get("created_at") or "", job_id)
                for job_id, job in _JOBS.items()
                if job.get("status") in {"completed", "failed"}
            )
        )
        for _, job_id in terminal[:max(0, len(_JOBS) - _MAX_RETAINED_JOBS)]:
            _JOBS.pop(job_id, None)


def _run_job(
    job_id: str,
    key: tuple[tuple[int, ...], int],
    horizons: tuple[int, ...],
    max_origins: int,
) -> None:
    started = perf_counter()
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            _INFLIGHT.pop(key, None)
            return
        job.update(status="running", stage="fetching_h1_market_data", started_at=_utc_now())

    try:
        candles, metadata = fetch_timeframe("H1", minimum_candles=600)
        prices = candles["close"].to_numpy(dtype=float)
        with _LOCK:
            if job_id in _JOBS:
                _JOBS[job_id]["stage"] = "fitting_arima_horizons"
        result = backtest_arima_multiple_horizons(
            prices,
            horizons_bars=horizons,
            max_origins=max_origins,
            min_train=600,
        )
        payload = {
            "service": "eurusd-v6",
            "research_only": True,
            "trading_enabled": False,
            "symbol": "EURUSD=X",
            "timeframe": "H1",
            "source": metadata.get("source"),
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "data_quality": metadata.get("quality"),
            "available_candles": int(len(prices)),
            "result": result,
        }
        with _LOCK:
            if job_id in _JOBS:
                _JOBS[job_id].update(
                    status="completed",
                    stage="completed",
                    result=payload,
                    completed_at=_utc_now(),
                    runtime_ms=round((perf_counter() - started) * 1000.0, 3),
                )
    except Exception as exc:
        with _LOCK:
            if job_id in _JOBS:
                _JOBS[job_id].update(
                    status="failed",
                    stage="failed",
                    error=f"ARIMA research failed: {type(exc).__name__}",
                    completed_at=_utc_now(),
                    runtime_ms=round((perf_counter() - started) * 1000.0, 3),
                )
    finally:
        with _LOCK:
            _INFLIGHT.pop(key, None)


@router.post("/v6/research/arima-backtest/jobs")
def start_arima_backtest_job(
    horizons: str = Query("24,72", description="Comma-separated H1 horizons in bars"),
    max_origins: int = Query(3, ge=2, le=6, description="Non-overlapping origins per horizon"),
):
    """Queue a full ARIMA study and return immediately with a pollable job ID."""
    requested_horizons = _parse_horizons(horizons)
    key = (requested_horizons, int(max_origins))
    with _LOCK:
        _prune_jobs()
        existing_id = _INFLIGHT.get(key)
        if existing_id and existing_id in _JOBS:
            existing = _JOBS[existing_id]
            return {
                "job_id": existing_id,
                "status": existing["status"],
                "stage": existing.get("stage"),
                "deduplicated": True,
                "poll_after_ms": 2000,
                "storage_scope": "current_render_process",
            }

        job_id = uuid4().hex
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "horizons_bars": list(requested_horizons),
            "max_origins": int(max_origins),
            "created_at": _utc_now(),
            "research_only": True,
            "trading_enabled": False,
        }
        _INFLIGHT[key] = job_id
        _EXECUTOR.submit(_run_job, job_id, key, requested_horizons, int(max_origins))

    return {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "deduplicated": False,
        "poll_after_ms": 2000,
        "storage_scope": "current_render_process",
    }


@router.get("/v6/research/arima-backtest/jobs/{job_id}")
def get_arima_backtest_job(job_id: str):
    """Return queued/running state or the completed, unmodified research result."""
    with _LOCK:
        _prune_jobs()
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(
                status_code=404,
                detail="ARIMA research job not found; the Render process may have restarted or the job expired.",
            )
        snapshot = dict(job)
        if job.get("status") in {"queued", "running"}:
            start_value = job.get("started_at") or job.get("created_at")
            try:
                started = datetime.fromisoformat(str(start_value).replace("Z", "+00:00"))
                snapshot["elapsed_ms"] = max(
                    0.0, round((datetime.now(timezone.utc) - started).total_seconds() * 1000.0, 3)
                )
            except (TypeError, ValueError):
                snapshot["elapsed_ms"] = None
        return snapshot
