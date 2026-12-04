"""Transparent attention allocation; no model weighting or forecast gating."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FocusDecision:
    decision_id: str
    snapshot_id: str
    generated_at: str
    focus_score: float
    priority: str
    compute_profile: str
    attention_areas: tuple[dict[str, Any], ...]
    metrics: dict[str, Any]
    governance: dict[str, bool]


def build_focus_decision(frame: pd.DataFrame, snapshot_id: str, quality: dict[str, Any],
                         *, generated_at: str | None = None) -> FocusDecision:
    """Rank research attention from explicit data-quality and volatility diagnostics."""
    returns = np.diff(np.log(pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)))
    returns = returns[np.isfinite(returns)]
    recent = returns[-24:]
    baseline = returns[-168:] if len(returns) >= 168 else returns
    recent_vol = float(np.std(recent, ddof=1)) if len(recent) > 1 else 0.0
    baseline_vol = float(np.std(baseline, ddof=1)) if len(baseline) > 1 else 0.0
    vol_ratio = recent_vol / max(baseline_vol, 1e-12)
    ready = bool(quality.get("ready", False))
    stale = bool(quality.get("stale", True))
    missing = int(quality.get("missing_interval_count") or 0)
    duplicate = int(quality.get("duplicate_count") or 0)
    invalid = int(quality.get("invalid_count") or 0)

    areas = []
    score = 0.0
    if not ready or stale or missing or duplicate or invalid:
        severity = min(1.0, 0.45 + 0.1 * (missing > 0) + 0.1 * (duplicate > 0) + 0.1 * (invalid > 0))
        areas.append({"area": "data_integrity", "priority": "critical" if not ready or stale else "high",
                      "reason": "Quality or freshness checks require attention", "score": severity})
        score += 0.55 * severity
    if vol_ratio >= 1.75:
        areas.append({"area": "volatility_regime", "priority": "high",
                      "reason": "Recent realised volatility is elevated versus its trailing baseline",
                      "score": min(1.0, vol_ratio / 3.0)})
        score += 0.3 * min(1.0, vol_ratio / 3.0)
    elif vol_ratio <= 0.55 and baseline_vol > 0:
        areas.append({"area": "low_volatility_compression", "priority": "medium",
                      "reason": "Recent realised volatility is compressed versus its trailing baseline",
                      "score": 0.25})
        score += 0.1
    if not areas:
        areas.append({"area": "baseline_monitoring", "priority": "normal",
                      "reason": "No exceptional data-quality or volatility trigger detected", "score": 0.1})
    score = min(1.0, score)
    priority = ("critical" if (not ready or stale) else
                "high" if score >= 0.4 else "normal")
    compute_profile = "expanded_diagnostics" if ready and not stale and vol_ratio >= 1.75 else "standard"
    metrics = {"recent_24_bar_realised_volatility": recent_vol,
               "baseline_168_bar_realised_volatility": baseline_vol,
               "volatility_ratio": vol_ratio, "data_ready": ready,
               "data_stale": stale, "missing_intervals": missing,
               "duplicates": duplicate, "invalid_observations": invalid}
    stamp = generated_at or pd.Timestamp.now(tz="UTC").isoformat()
    identity = {"snapshot_id": snapshot_id, "generated_at": stamp, "metrics": metrics, "areas": areas}
    decision_id = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return FocusDecision(decision_id, snapshot_id, stamp, score, priority, compute_profile, tuple(areas), metrics,
                         {"can_change_forecast_weights": False, "can_block_standalone_models": False,
                          "can_execute_trades": False})


def focus_payload(decision: FocusDecision) -> dict[str, Any]:
    result = asdict(decision)
    result["attention_areas"] = list(decision.attention_areas)
    return result
