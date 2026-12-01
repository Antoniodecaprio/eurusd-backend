"""Evidence-led, non-mutating reflection and improvement proposals."""
from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Iterable
from uuid import uuid4
from .contracts import ReflectionReport

def build_reflection_report(settled_evidence: Iterable[dict[str, Any]], *, window_start: datetime, window_end: datetime) -> ReflectionReport:
    """Summarise matured evidence without changing model behaviour."""
    rows = list(settled_evidence)
    findings: list[dict[str, Any]] = []
    proposals: list[dict[str, Any]] = []
    limitations: list[str] = []
    if not rows:
        findings.append({"kind":"insufficient_evidence","severity":"info","message":"No matured forecast outcomes exist in the selected reflection window."})
        limitations.append("No model-performance conclusion can be drawn without matured outcomes.")
    else:
        findings.append({"kind":"evidence_inventory","severity":"info","matured_forecast_count":len(rows),"message":"Matured evidence was received for reflection."})
        proposals.append({"kind":"expand_diagnostics","status":"research_backlog","message":"Add per-model calibration, interval coverage, horizon and market-condition diagnostics.","requires_backtest":True,"automatic_promotion":False})
    return ReflectionReport(str(uuid4()), datetime.now(timezone.utc), window_start, window_end, len(rows), tuple(findings), tuple(proposals), tuple(limitations), False)
