"""Stable data contracts shared by the Forecast Arena and AIRE."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

AIRE_VERSION = "0.1.0-architecture"

def utc_now() -> datetime:
    return datetime.now(timezone.utc)

@dataclass(frozen=True)
class ForecastContext:
    cycle_id: str
    issued_at: datetime
    symbol: str
    timeframe: str
    horizon_hours: int
    reference_price: float
    data_snapshot_id: str
    data_quality: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    role: Literal["standalone", "supplementary"]
    description: str
    consumes_matured_evidence: bool = False
    enabled: bool = False

@dataclass(frozen=True)
class ModelForecast:
    model_id: str
    status: Literal["available", "unavailable", "rejected"]
    issued_at: datetime
    horizon_hours: int
    reference_price: float
    median: float | None = None
    probability_up: float | None = None
    interval_50: dict[str, float] | None = None
    interval_90: dict[str, float] | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None

@dataclass(frozen=True)
class ModelRun:
    model_id: str
    status: Literal["succeeded", "failed", "skipped", "not_implemented"]
    started_at: datetime
    completed_at: datetime
    duration_ms: float
    forecast: ModelForecast | None = None
    error_type: str | None = None
    error_message: str | None = None

@dataclass(frozen=True)
class ModelHealth:
    model_id: str
    status: Literal["healthy", "degraded", "failed", "not_implemented", "unknown"]
    last_run_at: datetime | None = None
    consecutive_failures: int = 0
    detail: str | None = None

@dataclass(frozen=True)
class ReflectionReport:
    report_id: str
    generated_at: datetime
    window_start: datetime
    window_end: datetime
    evidence_count: int
    findings: tuple[dict[str, Any], ...] = ()
    proposals: tuple[dict[str, Any], ...] = ()
    limitations: tuple[str, ...] = ()
    promotion_authorized: bool = False

def serialise_contract(value: Any) -> dict[str, Any]:
    raw = asdict(value)
    for key, item in tuple(raw.items()):
        if isinstance(item, datetime):
            raw[key] = item.astimezone(timezone.utc).isoformat()
    return raw
