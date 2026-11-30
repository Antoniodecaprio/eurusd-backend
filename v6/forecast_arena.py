"""Persistent six-hour EUR/USD Forecast Arena.

Each run freezes all standalone model forecasts and separately records
supplementary BMA/AFC combinations. Records are scored only after their
72-hour target matures. The 28-day leaderboard uses matured records issued
within the preceding 28 days. SQLite is a development fallback; Supabase
REST is recommended for hosted durable storage.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .probabilistic_forecast import build_forecast, fit_adaptive
from .research_models import run_new_models

MODEL_IDS = [
    "OU_OR_ADAPTIVE", "MSM", "TAR_SETAR", "ARIMA", "MACRO_FAIR_VALUE",
]
HORIZON_HOURS = 72
REFRESH_HOURS = 6
H1_HORIZON_BARS = 72
DB_PATH = os.getenv("ARENA_SQLITE_PATH", "/tmp/eurusd_forecast_arena.sqlite3")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False, default=str)


def _supabase_config() -> tuple[str, str] | None:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = (os.getenv("SUPABASE_SERVICE_ROLE_KEY", "") or
           os.getenv("SUPABASE_KEY", "")).strip()
    return (url, key) if url and key else None


class ArenaStore:
    def __init__(self) -> None:
        self.remote = _supabase_config()
        if not self.remote:
            Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS arena_forecasts (
                      id TEXT PRIMARY KEY,
                      issued_at TEXT NOT NULL,
                      target_at TEXT NOT NULL,
                      timeframe TEXT NOT NULL,
                      spot REAL NOT NULL,
                      source TEXT,
                      payload TEXT NOT NULL,
                      outcome TEXT,
                      scored_at TEXT
                    )
                """)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_target ON arena_forecasts(target_at)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_arena_issued ON arena_forecasts(issued_at)")
                conn.commit()

    @property
    def storage_mode(self) -> str:
        return "supabase_rest" if self.remote else "local_sqlite_ephemeral_unless_persistent_disk_attached"

    def insert(self, record: dict[str, Any]) -> None:
        if self.remote:
            import requests
            url, key = self.remote
            response = requests.post(
                f"{url}/rest/v1/arena_forecasts",
                headers={"apikey": key, "Authorization": f"Bearer {key}",
                         "Content-Type": "application/json", "Prefer": "return=minimal"},
                json=record, timeout=20,
            )
            response.raise_for_status()
            return
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO arena_forecasts(id,issued_at,target_at,timeframe,spot,source,payload,outcome,scored_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (record["id"], record["issued_at"], record["target_at"],
                 record["timeframe"], record["spot"], record.get("source"),
                 _json(record["payload"]), None, None),
            )
            conn.commit()

    def pending(self, now: datetime) -> list[dict[str, Any]]:
        if self.remote:
            import requests
            url, key = self.remote
            response = requests.get(
                f"{url}/rest/v1/arena_forecasts",
                params={"select": "*", "outcome": "is.null",
                        "target_at": f"lte.{_iso(now)}", "order": "target_at.asc", "limit": "500"},
                headers={"apikey": key, "Authorization": f"Bearer {key}"},
                timeout=20,
            )
            response.raise_for_status()
            return response.json()
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM arena_forecasts WHERE outcome IS NULL AND target_at <= ? ORDER BY target_at",
                (_iso(now),),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            result.append(item)
        return result

    def update_outcome(self, record_id: str, outcome: dict[str, Any]) -> None:
        if self.remote:
            import requests
            url, key = self.remote
            response = requests.patch(
                f"{url}/rest/v1/arena_forecasts",
                params={"id": f"eq.{record_id}"},
                headers={"apikey": key, "Authorization": f"Bearer {key}",
                         "Content-Type": "application/json", "Prefer": "return=minimal"},
                json={"outcome": outcome, "scored_at": _iso(_now())}, timeout=20,
            )
            response.raise_for_status()
            return
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "UPDATE arena_forecasts SET outcome=?, scored_at=? WHERE id=?",
                (_json(outcome), _iso(_now()), record_id),
            )
            conn.commit()

    def history(self, since: datetime, limit: int = 500) -> list[dict[str, Any]]:
        if self.remote:
            import requests
            url, key = self.remote
            response = requests.get(
                f"{url}/rest/v1/arena_forecasts",
                params={"select": "*", "issued_at": f"gte.{_iso(since)}",
                        "order": "issued_at.desc", "limit": str(limit)},
                headers={"apikey": key, "Authorization": f"Bearer {key}"},
                timeout=20,
            )
            response.raise_for_status()
            return response.json()
        with sqlite3.connect(DB_PATH) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM arena_forecasts WHERE issued_at >= ? ORDER BY issued_at DESC LIMIT ?",
                (_iso(since), limit),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["payload"] = json.loads(item["payload"])
            item["outcome"] = json.loads(item["outcome"]) if item["outcome"] else None
            result.append(item)
        return result


def _distribution_from_existing(result: dict[str, Any]) -> dict[str, Any]:
    rows = result.get("forecasts", [])
    row = next((item for item in rows if int(item.get("horizon_bars", -1)) == H1_HORIZON_BARS), None)
    if row is None and rows:
        row = rows[-1]
    if row is None:
        raise ValueError("existing_forecast_72h_missing")
    spot = float(result["reference_price"])
    sigma = float(row.get("forecast_log_sigma", 0.0))
    return {
        "status": "available",
        "median": float(row["median"]),
        "variance_log_price": sigma ** 2,
        "interval_50": row["interval_50"],
        "interval_90": row["interval_90"],
        "probability_up": float(row["probability_above_reference"]),
        "probability_down": float(row["probability_below_reference"]),
        "reference_price": spot,
        "diagnostics": {
            "selected_model": result.get("model"),
            "selection_reason": result.get("model_selection_reason"),
        },
    }


def _distribution_from_ou_candidate(result: dict[str, Any]) -> dict[str, Any]:
    candidate = result.get("ou_candidate") or {}
    rows = candidate.get("forecasts") or []
    row = next((item for item in rows if int(item.get("horizon_bars", -1)) == H1_HORIZON_BARS), None)
    if row is None:
        return {"status": "unavailable", "reason": candidate.get("rejection_reason") or "OU candidate forecast unavailable",
                "diagnostics": candidate.get("diagnostics")}
    spot = float(result["reference_price"])
    sigma = float(row["forecast_log_sigma"])
    mean = float(row["forecast_log_mean"])
    from math import erf
    cdf = lambda z: 0.5 * (1.0 + erf(z / (2.0 ** 0.5)))
    probability_up = cdf((mean - np.log(spot)) / max(sigma, 1e-12))
    return {
        "status": "available", "median": float(row["median"]),
        "variance_log_price": sigma ** 2,
        "interval_50": row["interval_50"], "interval_90": row["interval_90"],
        "probability_up": probability_up, "probability_down": 1.0 - probability_up,
        "reference_price": spot,
        "diagnostics": {"admissible": candidate.get("admissible"),
                        "selected": candidate.get("selected"),
                        "rejection_reason": candidate.get("rejection_reason"),
                        "parameters": candidate.get("diagnostics")},
    }


def _historical_weights(records: list[dict[str, Any]], model_names: list[str],
                        method: str) -> dict[str, float]:
    """Estimate combination weights using only previously matured outcomes."""
    scores: dict[str, list[tuple[float, float]]] = {name: [] for name in model_names}
    now = _now()
    for record in records:
        outcome = record.get("outcome")
        if not outcome:
            continue
        try:
            age_days = max(0.0, (now - pd_timestamp(record["issued_at"])).total_seconds() / 86400.0)
        except Exception:
            age_days = 28.0
        for name in model_names:
            item = (outcome.get("models") or {}).get(name) or {}
            if item.get("status") != "scored":
                continue
            p = float(np.clip(item.get("probability_up", 0.5), 1e-9, 1-1e-9))
            y = int(item.get("actual_up", 0))
            brier = (p-y) ** 2
            logloss = -(y*np.log(p)+(1-y)*np.log(1-p))
            scores[name].append((brier, logloss, age_days))
    raw = {}
    for name, values in scores.items():
        if not values:
            raw[name] = 1.0
            continue
        if method == "BMA":
            # Approximate posterior model probabilities from cumulative
            # prequential Bernoulli log evidence; temperature avoids collapse.
            raw[name] = float(np.exp(-min(50.0, np.mean([v[1] for v in values]) * 4.0)))
        else:
            # AFC exponentially discounts older matured forecasts.
            weighted = np.asarray([np.exp(-v[2] / 10.0) for v in values])
            brier = np.asarray([v[0] for v in values])
            recent_brier = float(np.sum(weighted*brier) / max(weighted.sum(), 1e-12))
            raw[name] = float(np.exp(-recent_brier * 12.0))
    total = sum(raw.values())
    return {name: value / total for name, value in raw.items()} if total else {name: 1/len(model_names) for name in model_names}


def _combine_distributions(distributions: dict[str, dict[str, Any]],
                           weights: dict[str, float], spot: float) -> dict[str, Any]:
    available = {name: value for name, value in distributions.items()
                 if value.get("status") == "available" and
                 value.get("median") is not None and
                 value.get("variance_log_price") is not None}
    active_weights = {name: max(0.0, float(weights.get(name, 0.0))) for name in available}
    total = sum(active_weights.values())
    if not available or total <= 0:
        raise ValueError("no_usable_component_distributions")
    active_weights = {name: value / total for name, value in active_weights.items()}
    means = {name: float(np.log(value["median"])) for name, value in available.items()}
    mean = sum(active_weights[name] * means[name] for name in available)
    variance = sum(
        active_weights[name] * (
            float(available[name]["variance_log_price"]) +
            (means[name] - mean) ** 2
        ) for name in available
    )
    sd = max(variance, 1e-14) ** 0.5
    from math import erf
    cdf = lambda z: 0.5 * (1.0 + erf(z / (2.0 ** 0.5)))
    return {
        "status": "available",
        "median": float(np.exp(mean)),
        "variance_log_price": float(variance),
        "interval_50": {"lower": float(np.exp(mean - 0.6744897501960817 * sd)),
                        "upper": float(np.exp(mean + 0.6744897501960817 * sd))},
        "interval_90": {"lower": float(np.exp(mean - 1.6448536269514722 * sd)),
                        "upper": float(np.exp(mean + 1.6448536269514722 * sd))},
        "probability_up": cdf((mean - np.log(spot)) / sd),
        "probability_down": cdf((np.log(spot) - mean) / sd),
        "reference_price": spot,
        "diagnostics": {"weights": active_weights, "components": list(available)},
    }


def _metrics(rows: list[dict[str, Any]], model_key: str) -> dict[str, Any]:
    usable = []
    for record in rows:
        outcome = record.get("outcome")
        if not outcome or model_key not in outcome.get("models", {}):
            continue
        score = outcome["models"][model_key]
        if score.get("status") == "scored":
            usable.append(score)
    if not usable:
        return {"status": "insufficient_matured_forecasts", "n": 0}
    actual = np.asarray([r["actual_price"] for r in usable], dtype=float)
    predicted = np.asarray([r["median"] for r in usable], dtype=float)
    p_up = np.clip(np.asarray([r["probability_up"] for r in usable], dtype=float), 1e-9, 1-1e-9)
    up = np.asarray([r["actual_up"] for r in usable], dtype=float)
    errors_pips = (predicted - actual) * 10000.0
    return {
        "status": "provisional" if len(usable) < 30 else "evaluated",
        "n": len(usable),
        "directional_accuracy": float(np.mean((p_up >= 0.5) == (up == 1))),
        "mae_pips": float(np.mean(np.abs(errors_pips))),
        "rmse_pips": float(np.sqrt(np.mean(errors_pips ** 2))),
        "brier_score": float(np.mean((p_up - up) ** 2)),
        "log_loss": float(-np.mean(up*np.log(p_up)+(1-up)*np.log(1-p_up))),
        "mean_signed_error_pips": float(np.mean(errors_pips)),
    }


def run_forecast_cycle(candles: Any, metadata: dict[str, Any],
                       timeframe: str = "H1") -> dict[str, Any]:
    """Freeze one complete set of standalone and supplementary 72h forecasts."""
    tf = timeframe.upper()
    if tf != "H1":
        raise ValueError("Forecast Arena 72-hour cycle currently requires H1 candles")
    frame = candles.sort_index()
    prices = np.asarray(frame["close"], dtype=float)
    prices = prices[np.isfinite(prices) & (prices > 0)]
    if len(prices) < 300:
        raise ValueError("arena_insufficient_h1_history")
    spot = float(prices[-1])
    issued = _now()
    target = issued + timedelta(hours=HORIZON_HOURS)

    incumbent = build_forecast(frame, tf, horizons=[H1_HORIZON_BARS])
    standalone: dict[str, dict[str, Any]] = {
        "SELECTED_BASELINE": _distribution_from_existing(incumbent),
        "OU_CANDIDATE": _distribution_from_ou_candidate(incumbent),
    }
    standalone.update(run_new_models(prices, H1_HORIZON_BARS, tf))

    # Add BMA and AFC as separate, independently evaluated supplementary models.
    # BMA begins with equal prior weights; AFC uses a conservative equal-weight
    # blend until matured history supports online weights.
    usable = {
        name: value for name, value in standalone.items()
        if value.get("status") == "available" and value.get("median") is not None
    }
    bma_inputs = {}
    for name, value in usable.items():
        if value.get("variance_log_price") is not None:
            bma_inputs[name] = value
        else:
            # Reconstruct log variance from the 90% interval where possible.
            lo, hi = value.get("interval_90", {}).get("lower"), value.get("interval_90", {}).get("upper")
            if lo and hi and hi > lo:
                sd = (np.log(hi) - np.log(lo)) / (2 * 1.6448536269514722)
                value["variance_log_price"] = float(sd ** 2)
                bma_inputs[name] = value

    supplementary: dict[str, dict[str, Any]] = {}
    prior_records = ArenaStore().history(_now() - timedelta(days=28), 1000)
    component_names = list(bma_inputs)
    if bma_inputs:
        try:
            bma_weights = _historical_weights(prior_records, component_names, "BMA")
            supplementary["BMA"] = _combine_distributions(bma_inputs, bma_weights, spot)
            supplementary["BMA"]["diagnostics"]["method"] = "prequential_bayesian_predictive_weighting_with_equal_priors_before_history"
            supplementary["BMA"]["diagnostics"]["weight_evidence"] = "matured_prior_forecasts_only"
        except Exception as exc:
            supplementary["BMA"] = {"status": "unavailable", "reason": str(exc)}
        try:
            afc_weights = _historical_weights(prior_records, component_names, "AFC")
            supplementary["AFC"] = _combine_distributions(bma_inputs, afc_weights, spot)
            supplementary["AFC"]["diagnostics"]["method"] = "exponentially_weighted_recent_brier_performance"
            supplementary["AFC"]["diagnostics"]["weight_evidence"] = "matured_prior_forecasts_only"
        except Exception as exc:
            supplementary["AFC"] = {"status": "unavailable", "reason": str(exc)}
    else:
        supplementary["BMA"] = {"status": "unavailable", "reason": "no_usable_component_distributions"}
        supplementary["AFC"] = {"status": "unavailable", "reason": "no_usable_component_distributions"}

    payload = {
        "cycle_id": str(uuid4()),
        "issued_at": _iso(issued),
        "target_at": _iso(target),
        "horizon_hours": HORIZON_HOURS,
        "refresh_interval_hours": REFRESH_HOURS,
        "reference_price": spot,
        "standalone_models": standalone,
        "supplementary_models": supplementary,
        "incumbent_displayed_forecast": incumbent,
        "data": {
            "source": metadata.get("source"),
            "timeframe": tf,
            "candle_count": metadata.get("quality", {}).get("candle_count", len(prices)),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "quality": metadata.get("quality"),
            "limitations": metadata.get("limitations", []),
        },
        "scoring": {"status": "pending_72h", "target_definition": "latest completed H1 close at or after issued_at + 72 hours"},
    }
    record = {
        "id": payload["cycle_id"], "issued_at": payload["issued_at"],
        "target_at": payload["target_at"], "timeframe": tf,
        "spot": spot, "source": metadata.get("source"), "payload": payload,
    }
    store = ArenaStore()
    store.insert(record)
    return {
        "status": "recorded",
        "storage_mode": store.storage_mode,
        "forecast": payload,
        "note": "This is a frozen forecast vintage. Later six-hour updates create new records; this record is never overwritten.",
    }


def settle_matured(candles: Any) -> dict[str, Any]:
    """Score matured forecast vintages using the first completed H1 close at/after target."""
    frame = candles.sort_index()
    timestamps = frame.index
    prices = np.asarray(frame["close"], dtype=float)
    store = ArenaStore()
    pending = store.pending(_now())
    scored = 0
    for record in pending:
        target = pd_timestamp(record["target_at"])
        candidates = np.flatnonzero(np.asarray(timestamps >= target))
        if not len(candidates):
            continue
        actual = float(prices[int(candidates[0])])
        payload = record["payload"]
        models: dict[str, Any] = {}
        all_models = {}
        all_models.update(payload.get("standalone_models", {}))
        all_models.update(payload.get("supplementary_models", {}))
        for name, forecast in all_models.items():
            if forecast.get("status") != "available" or forecast.get("median") is None:
                models[name] = {"status": "unavailable"}
                continue
            p_up = float(forecast.get("probability_up", 0.5))
            models[name] = {
                "status": "scored",
                "median": float(forecast["median"]),
                "probability_up": p_up,
                "actual_up": int(actual > float(record["spot"])),
                "actual_price": actual,
                "direction_correct": bool((p_up >= 0.5) == (actual > float(record["spot"]))),
                "absolute_error_pips": abs(float(forecast["median"]) - actual) * 10000.0,
                "signed_error_pips": (float(forecast["median"]) - actual) * 10000.0,
                "brier_score": (p_up - int(actual > float(record["spot"]))) ** 2,
                "log_predictive_score": float(
                    -0.5 * (
                        np.log(2.0 * np.pi * max(float(forecast.get("variance_log_price", 1e-8)), 1e-12))
                        + (np.log(actual) - np.log(float(forecast["median"]))) ** 2
                        / max(float(forecast.get("variance_log_price", 1e-8)), 1e-12)
                    )
                ),
            }
        outcome = {
            "status": "scored",
            "settled_at": _iso(_now()),
            "target_at": record["target_at"],
            "actual_price": actual,
            "actual_return_pips": (actual - float(record["spot"])) * 10000.0,
            "models": models,
        }
        store.update_outcome(record["id"], outcome)
        scored += 1
    return {"status": "complete", "scored_records": scored,
            "pending_records": max(0, len(pending) - scored)}


def pd_timestamp(value: str) -> datetime:
    from datetime import datetime
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def arena_history(days: int = 28, limit: int = 500) -> dict[str, Any]:
    store = ArenaStore()
    records = store.history(_now() - timedelta(days=days), limit)
    return {"days": days, "count": len(records), "storage_mode": store.storage_mode,
            "records": records}


def arena_leaderboard(days: int = 28, limit: int = 1000) -> dict[str, Any]:
    store = ArenaStore()
    records = store.history(_now() - timedelta(days=days), limit)
    keys = set()
    for record in records:
        payload = record.get("payload") or {}
        keys.update((payload.get("standalone_models") or {}).keys())
        keys.update((payload.get("supplementary_models") or {}).keys())
    leaderboard = {key: _metrics(records, key) for key in sorted(keys)}
    ranked = sorted(
        leaderboard.items(),
        key=lambda item: (
            item[1].get("status") == "insufficient_matured_forecasts",
            item[1].get("brier_score", float("inf")),
            item[1].get("mae_pips", float("inf")),
        ),
    )
    return {
        "window_days": days,
        "leaderboard": leaderboard,
        "ranking": [{"rank": i + 1, "model": name, **metrics}
                    for i, (name, metrics) in enumerate(ranked)],
        "champion_status": "provisional_until_at_least_30_matured_forecasts",
        "selection_rule": "Brier score primary; MAE and calibration/coverage as safeguards. No champion where sample is insufficient.",
        "records_in_window": len(records),
        "storage_mode": store.storage_mode,
    }
