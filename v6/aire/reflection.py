"""Evidence-led, non-mutating reflection and improvement proposals."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable
from uuid import uuid4
import math
from .contracts import ReflectionReport

REFLECTED_MODEL_IDS = {"ARIMA", "MSM", "TAR_SETAR", "MACRO_FAIR_VALUE", "CURRENCY_DERIVED", "BMA", "AFC"}

def build_reflection_report(settled_evidence: Iterable[dict[str, Any]], *, window_start: datetime, window_end: datetime) -> ReflectionReport:
    """Calculate descriptive per-model evidence summaries without changing models."""
    rows = list(settled_evidence)
    findings, proposals, limitations = [], [], []
    model_rows: dict[str, list[tuple[datetime, dict[str, Any]]]] = {}
    for record in rows:
        outcome = record.get("outcome") or {}
        if outcome.get("status") != "scored":
            continue
        try:
            issued = datetime.fromisoformat(str(record["issued_at"]).replace("Z", "+00:00"))
            if issued.tzinfo is None:
                issued = issued.replace(tzinfo=timezone.utc)
        except (KeyError, TypeError, ValueError):
            continue
        for model_id, score in (outcome.get("models") or {}).items():
            if model_id in REFLECTED_MODEL_IDS and isinstance(score, dict) and score.get("status") == "scored":
                model_rows.setdefault(model_id, []).append((issued, score))

    summaries = {}
    for model_id, observations in sorted(model_rows.items()):
        observations.sort(key=lambda pair: pair[0])
        independent, last = [], None
        for issued, score in observations:
            if last is None or issued - last >= timedelta(hours=72):
                independent.append(score)
                last = issued
        if not independent:
            continue
        def values(key):
            found = []
            for item in independent:
                try:
                    value = float(item[key])
                    if math.isfinite(value):
                        found.append(value)
                except (KeyError, TypeError, ValueError):
                    pass
            return found
        brier = values("brier_score")
        if not brier:
            probs, outcomes = values("probability_up"), values("actual_up")
            brier = [(p-y)**2 for p, y in zip(probs, outcomes)]
        absolute = values("absolute_error_pips") or [abs(x) for x in values("signed_error_pips")]
        signed, direction = values("signed_error_pips"), values("direction_correct")
        rmse = math.sqrt(sum(x*x for x in signed)/len(signed)) if signed else None
        n = len(independent)
        summaries[model_id] = {
            "effective_matured_n": n, "raw_matured_n": len(observations),
            "evidence_status": "provisional" if n < 30 else "evaluated",
            "mean_brier_score": sum(brier)/len(brier) if brier else None,
            "directional_accuracy": sum(direction)/len(direction) if direction else None,
            "mae_pips": sum(absolute)/len(absolute) if absolute else None,
            "rmse_pips": rmse,
            "mean_signed_error_pips": sum(signed)/len(signed) if signed else None,
            "sample_rule": "one forecast per non-overlapping 72-hour issuance window",
        }
    if not rows:
        findings.append({"kind":"insufficient_evidence","severity":"info","message":"No matured forecast outcomes exist in the selected reflection window."})
        limitations.append("No model-performance conclusion can be drawn without matured outcomes.")
    else:
        findings.append({"kind":"model_evidence_summary","severity":"info","models":summaries,"matured_forecast_record_count":len(rows)})
        if not summaries:
            limitations.append("Settled records were present but contained no usable per-model scored outcomes.")
        if any(v["effective_matured_n"] < 30 for v in summaries.values()):
            limitations.append("At least one model has fewer than 30 effectively independent matured outcomes; its performance remains provisional.")
        proposals.append({"kind":"research_validation","status":"proposal_only","message":"Use rolling-origin validation and calibration/interval-coverage diagnostics before proposing model or weight changes.","requires_backtest":True,"automatic_promotion":False})
    return ReflectionReport(str(uuid4()), datetime.now(timezone.utc), window_start, window_end,
                            len(rows), tuple(findings), tuple(proposals), tuple(limitations), False)
