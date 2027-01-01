"""Persistent six-hour EUR/USD Forecast Arena.

Each run freezes standalone model forecasts and separately records
supplementary BMA/AFC combinations. New records target the exact 72nd
subsequent completed H1 candle; calendar-time settlement eligibility is only
a lower-bound scan time. Legacy records retain their original calendar-time
target. The 28-day leaderboard uses matured records issued within the
preceding 28 days. Supabase is the sole storage backend; missing configuration
or database failures stop the operation.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from typing import Any
from uuid import uuid4

import numpy as np

from .probabilistic_forecast import build_forecast
from .research_models import run_new_models

MODEL_IDS = [
    "ARIMA", "MSM", "TAR_SETAR", "MACRO_FAIR_VALUE", "CURRENCY_DERIVED", "BMA", "AFC",
]
HORIZON_HOURS = 72  # legacy default clock-time eligibility
REFRESH_HOURS = 6
H1_HORIZON_BARS = 72
SUPPORTED_H1_HORIZONS = (24, 72)
MIN_WEIGHT_OBSERVATIONS = 8
AFC_HALF_LIFE_DAYS = 10.0
AFC_BRIER_TEMPERATURE = 0.02


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _record_horizon(record: dict[str, Any]) -> int:
    """Read the persisted horizon from either the row or its payload."""
    payload = record.get("payload") or {}
    raw = payload.get("target_horizon_bars")
    if raw is None:
        raw = record.get("horizon_bars", H1_HORIZON_BARS)
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError):
        return H1_HORIZON_BARS


def _independent_ewma_horizon_variance(prices: Any, horizon_bars: int = H1_HORIZON_BARS, decay: float | None = None) -> dict[str, Any]:
    """Independent zero-mean RiskMetrics EWMA variance benchmark."""
    from .mathematical_benchmarks import EWMA_LAMBDA, _ewma_horizon_variance
    decay = EWMA_LAMBDA if decay is None else float(decay)
    values = np.asarray(prices, dtype=float).reshape(-1)
    if len(values) < 31 or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("random_walk_ewma_benchmark_insufficient_prices")
    returns = np.diff(np.log(values))
    forecast = _ewma_horizon_variance(
        returns, horizon_bars=int(horizon_bars), decay=decay
    )
    return {
        **forecast,
        "training_return_count": int(len(returns)),
        "method": "independent_RiskMetrics_zero_mean_EWMA_expected_integrated_variance",
    }


def _resolve_bar_horizon_target(candles: Any, origin_candle_open_utc: str | datetime, horizon_bars: int = H1_HORIZON_BARS) -> dict[str, Any] | None:
    """Resolve exact Hth subsequent candle; do not use elapsed-clock substitutes."""
    import pandas as pd
    frame = candles.sort_index()
    index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True, errors="coerce"))
    if index.has_duplicates or index.isna().any():
        return None
    origin = pd.Timestamp(origin_candle_open_utc)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    position = int(index.get_indexer([origin])[0])
    horizon = int(horizon_bars)
    target_position = position + horizon
    if position < 0 or target_position >= len(frame):
        return None
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    segment = prices[position:target_position + 1]
    if len(segment) != horizon + 1 or not np.isfinite(segment).all() or np.any(segment <= 0):
        return None
    log_prices = np.log(segment)
    returns = np.diff(log_prices)
    rv = float(np.sum(returns ** 2))
    # A flat target window is a valid observed outcome. Its realised
    # variance is exactly zero; do not leave the forecast pending forever.
    if not np.isfinite(rv) or rv < 0:
        return None
    return {
        "origin_position": position,
        "target_position": target_position,
        "origin_candle_open_utc": index[position].isoformat(),
        "target_candle_open_utc": index[target_position].isoformat(),
        "horizon_bars": horizon,
        "actual_price": float(segment[-1]),
        "actual_log_return": float(log_prices[-1] - log_prices[0]),
        "realized_variance": rv,
        "realized_variance_return_count": int(len(returns)),
    }


def _non_overlapping_forecast_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """De-overlap matured vintages by exact bar endpoints; legacy uses clock-time targets."""
    ordered = []
    for record in records:
        try:
            issued = pd_timestamp(record["issued_at"])
        except Exception:
            continue
        outcome = record.get("outcome") or {}
        models = outcome.get("models") or {}
        # Older persisted/test vintages may not have a top-level outcome status;
        # accept them only when at least one model has an explicit scored result.
        has_scored_model = any(
            isinstance(item, dict) and item.get("status") == "scored"
            for item in models.values()
        )
        if outcome.get("status") == "scored" or (outcome.get("status") is None and has_scored_model):
            ordered.append((issued, record))
    ordered.sort(key=lambda pair: pair[0])
    selected = []
    last_target = None
    last_legacy_issue = None
    for issued, record in ordered:
        outcome = record.get("outcome") or {}
        origin_value, target_value = outcome.get("origin_candle_open_utc"), outcome.get("target_candle_open_utc")
        if origin_value and target_value:
            try:
                origin, target = pd_timestamp(str(origin_value)), pd_timestamp(str(target_value))
            except Exception:
                continue
            if last_target is not None and origin < last_target:
                continue
            selected.append(record)
            last_target, last_legacy_issue = target, issued
        else:
            # Legacy issue-time forecasts have no exact origin bar. Use their
            # recorded settlement eligibility as a conservative endpoint.
            try:
                legacy_target = pd_timestamp(record["target_at"])
            except Exception:
                legacy_target = issued + timedelta(hours=HORIZON_HOURS)
            if last_target is None or issued >= last_target:
                selected.append(record)
                last_target = legacy_target
                last_legacy_issue = issued
    return selected



def _supabase_config() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("arena_supabase_configuration_required")
    return url, key


class ArenaStore:
    """Supabase-only store; there is deliberately no local fallback."""
    def __init__(self) -> None:
        self.remote = _supabase_config()

    @property
    def storage_mode(self) -> str:
        return "supabase"

    def get_by_origin(
        self, timeframe: str, horizon_bars: int, origin_candle_open_utc: str,
        source: str,
    ) -> dict[str, Any] | None:
        import requests
        url, key = self.remote
        response = requests.get(
            f"{url}/rest/v1/arena_forecasts",
            params={
                "select": "*",
                "timeframe": f"eq.{timeframe}",
                "horizon_bars": f"eq.{int(horizon_bars)}",
                "origin_candle_open_utc": f"eq.{origin_candle_open_utc}",
                "source": f"eq.{source}",
                "limit": "1",
            },
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            timeout=20,
        )
        response.raise_for_status()
        rows = response.json()
        return rows[0] if rows else None

    def insert(self, record: dict[str, Any]) -> dict[str, Any]:
        import requests
        url, key = self.remote
        response = requests.post(
            f"{url}/rest/v1/arena_forecasts",
            params={"on_conflict": "timeframe,horizon_bars,origin_candle_open_utc,source"},
            headers={
                "apikey": key, "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=ignore-duplicates,return=representation",
            },
            json=record, timeout=20,
        )
        response.raise_for_status()
        inserted = response.json()
        if isinstance(inserted, list) and len(inserted) == 1:
            return inserted[0]
        # A concurrent runner may have inserted the unique origin after our
        # pre-insert check. Re-read and reuse that frozen vintage.
        existing = self.get_by_origin(
            str(record["timeframe"]), int(record["horizon_bars"]),
            str(record["origin_candle_open_utc"]), str(record["source"]),
        )
        if existing:
            return existing
        raise RuntimeError("arena_forecast_insert_not_confirmed")

    def pending(self, now: datetime) -> list[dict[str, Any]]:
        import requests
        url, key = self.remote
        response = requests.get(f"{url}/rest/v1/arena_forecasts",
            params={"select":"*", "outcome":"is.null", "target_at":f"lte.{_iso(now)}",
                    "order":"target_at.asc", "limit":"500"},
            headers={"apikey":key, }, timeout=20)
        response.raise_for_status()
        return response.json()

    def update_outcome(self, record_id: str, outcome: dict[str, Any]) -> None:
        import requests
        url, key = self.remote
        response = requests.patch(f"{url}/rest/v1/arena_forecasts",
            params={"id":f"eq.{record_id}", "outcome":"is.null"},
            headers={"apikey":key, "Content-Type":"application/json", "Prefer":"return=representation"},
            json={"outcome":outcome, "scored_at":_iso(_now())}, timeout=20)
        response.raise_for_status()
        updated = response.json()
        if not isinstance(updated, list) or len(updated) != 1:
            raise RuntimeError("arena_supabase_settlement_not_confirmed_or_already_settled")

    def history(self, since: datetime, limit: int = 500) -> list[dict[str, Any]]:
        import requests
        url, key = self.remote
        response = requests.get(f"{url}/rest/v1/arena_forecasts",
            params={"select":"*", "issued_at":f"gte.{_iso(since)}",
                    "order":"issued_at.desc", "limit":str(limit)},
            headers={"apikey":key, }, timeout=20)
        response.raise_for_status()
        return response.json()


def _distribution_from_existing(result: dict[str, Any], horizon_bars: int = H1_HORIZON_BARS) -> dict[str, Any]:
    rows = result.get("forecasts", [])
    row = next((item for item in rows if int(item.get("horizon_bars", -1)) == int(horizon_bars)), None)
    if row is None:
        raise ValueError(f"existing_forecast_{int(horizon_bars)}h1_bars_missing")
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


def _distribution_from_ou_candidate(result: dict[str, Any], horizon_bars: int = H1_HORIZON_BARS) -> dict[str, Any]:
    candidate = result.get("ou_candidate") or {}
    rows = candidate.get("forecasts") or []
    row = next((item for item in rows if int(item.get("horizon_bars", -1)) == int(horizon_bars)), None)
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
                        method: str, as_of: datetime | None = None) -> dict[str, float]:
    """Use matured prequential outcomes only; shrink estimates until evidence grows."""
    if not model_names:
        return {}
    cutoff = as_of or _now()
    evidence = {name: [] for name in model_names}
    # Six-hour forecast vintages may share the same 72-bar target window.
    # Keep only records with non-overlapping target endpoints to avoid pseudo-replication.
    matured_records = []
    for record in records:
        try:
            issued = pd_timestamp(record["issued_at"])
        except Exception:
            continue
        if issued < cutoff and (record.get("outcome") or {}).get("status") == "scored":
            matured_records.append(record)
    independent = [
        (pd_timestamp(record["issued_at"]), record)
        for record in _non_overlapping_forecast_records(matured_records)
    ]
    for issued, record in independent:
        outcome = record.get("outcome")
        if not isinstance(outcome, dict) or outcome.get("status") != "scored":
            continue
        age = max(0.0, (cutoff-issued).total_seconds()/86400.0)
        # Compare models on identical forecast origins. Otherwise a model with
        # fewer scored vintages could be rewarded simply for having less evidence.
        common = {}
        for name in model_names:
            item = (outcome.get("models") or {}).get(name) or {}
            if item.get("status") != "scored":
                common = {}
                break
            try:
                p, y = float(item["probability_up"]), int(item["actual_up"])
            except (KeyError, TypeError, ValueError):
                common = {}
                break
            if not np.isfinite(p) or not 0 <= p <= 1 or y not in (0,1):
                common = {}
                break
            p = float(np.clip(p, 1e-6, 1-1e-6))
            brier = (p-y)**2
            logloss = -(y*np.log(p)+(1-y)*np.log(1-p))
            try:
                log_predictive = float(item["log_predictive_score"])
            except (KeyError, TypeError, ValueError):
                common = {}
                break
            if not np.isfinite(log_predictive):
                common = {}
                break
            common[name] = (brier, logloss, log_predictive, age)
        if len(common) == len(model_names):
            for name, score in common.items():
                evidence[name].append(score)
    uniform = {n:1.0/len(model_names) for n in model_names}
    eligible = [n for n in model_names if len(evidence[n]) >= MIN_WEIGHT_OBSERVATIONS]
    if not eligible:
        return uniform
    if method.upper() == "BMA":
        # Equal model priors; posterior proportional to cumulative continuous
        # log predictive density from matured forecast distributions.
        logp = {n:sum(r[2] for r in evidence[n]) for n in eligible}
        peak = max(logp.values())
        raw = {n:float(np.exp(max(-700.0,v-peak))) for n,v in logp.items()}
    elif method.upper() == "AFC":
        raw = {}
        for n in eligible:
            rows = evidence[n]
            decay = np.asarray([np.exp(-np.log(2.0)*r[3]/AFC_HALF_LIFE_DAYS) for r in rows])
            scores = np.asarray([r[0] for r in rows])
            mean_brier = float(np.sum(decay*scores)/max(float(decay.sum()),1e-12))
            raw[n] = float(np.exp(-mean_brier/AFC_BRIER_TEMPERATURE))
    else:
        raise ValueError("unknown_combination_method")
    total = sum(raw.values())
    learned = {n:raw[n]/total for n in eligible}
    shrink = min(1.0,min(len(evidence[n]) for n in eligible)/(2.0*MIN_WEIGHT_OBSERVATIONS))
    result = {n:(1-shrink)*uniform[n]+shrink*learned.get(n,0.0) for n in model_names}
    result = {n:max(0.02/len(model_names),v) for n,v in result.items()}
    total = sum(result.values())
    return {n:v/total for n,v in result.items()}



def _high_volatility_state_probability(
    model_forecast: dict[str, Any] | None,
) -> float | None:
    """Return filtered probability of the higher-volatility MSM state."""
    if not isinstance(model_forecast, dict) or model_forecast.get("status") != "available":
        return None
    diagnostics = model_forecast.get("diagnostics") or {}
    states = diagnostics.get("states") or []
    valid = []
    for state in states:
        try:
            volatility = float(state["volatility_log_per_bar"])
            probability = float(state["filtered_probability"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (
            np.isfinite(volatility) and volatility >= 0
            and np.isfinite(probability) and 0.0 <= probability <= 1.0
        ):
            valid.append((volatility, probability))
    if len(valid) < 2:
        return None
    total_probability = sum(item[1] for item in valid)
    if total_probability <= 0:
        return None
    high_state = max(valid, key=lambda item: item[0])
    return float(np.clip(high_state[1] / total_probability, 0.0, 1.0))


def _record_high_volatility_probability(
    record: dict[str, Any],
) -> float | None:
    payload = record.get("payload") or record.get("forecast") or {}
    standalone = payload.get("standalone_models") or {}
    return _high_volatility_state_probability(standalone.get("MSM"))


def _regime_aware_weights(
    records: list[dict[str, Any]],
    model_names: list[str],
    method: str,
    *,
    current_high_volatility_probability: float | None,
    as_of: datetime | None = None,
    pooling_strength: float = 20.0,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Partially pooled soft-regime BMA/AFC weights using matured evidence only.

    Each historical forecast contributes fractionally to high- and low-
    volatility evidence according to the MSM filtered probability stored in
    that forecast vintage. Regime estimates are shrunk toward the global
    matured-evidence weights. The current MSM probability softly combines the
    two weight sets; it never gates or suppresses a standalone forecast.
    """
    global_weights = _historical_weights(records, model_names, method, as_of=as_of)
    try:
        current_q = float(current_high_volatility_probability)
    except (TypeError, ValueError, OverflowError):
        current_q = float("nan")
    if not np.isfinite(current_q) or not 0.0 <= current_q <= 1.0:
        return global_weights, {
            "status": "global_fallback",
            "reason": "current_msm_high_volatility_probability_unavailable",
            "current_high_volatility_probability": None,
            "global_weights": global_weights,
        }

    cutoff = as_of or _now()
    matured_records = []
    for record in records:
        try:
            issued = pd_timestamp(record["issued_at"])
        except Exception:
            continue
        if issued < cutoff and (record.get("outcome") or {}).get("status") == "scored":
            matured_records.append(record)
    independent = [
        (pd_timestamp(record["issued_at"]), record)
        for record in _non_overlapping_forecast_records(matured_records)
    ]

    rows = []
    for issued, record in independent:
        outcome = record.get("outcome") or {}
        if outcome.get("status") != "scored":
            continue
        high_probability = _record_high_volatility_probability(record)
        if high_probability is None:
            continue
        common = {}
        for name in model_names:
            item = (outcome.get("models") or {}).get(name) or {}
            if item.get("status") != "scored":
                common = {}
                break
            try:
                probability = float(item["probability_up"])
                actual = int(item["actual_up"])
                log_score = float(item["log_predictive_score"])
            except (KeyError, TypeError, ValueError, OverflowError):
                common = {}
                break
            if (
                not np.isfinite(probability) or not 0.0 <= probability <= 1.0
                or actual not in (0, 1) or not np.isfinite(log_score)
            ):
                common = {}
                break
            brier = (probability - actual) ** 2
            common[name] = (brier, log_score)
        if len(common) == len(model_names):
            age_days = max(0.0, (cutoff - issued).total_seconds() / 86400.0)
            rows.append((high_probability, common, age_days))

    def regime_sample_size(regime: str) -> tuple[float, float]:
        sample_weights = []
        for high_probability, _scores, age_days in rows:
            regime_probability = (
                high_probability if regime == "high"
                else 1.0 - high_probability
            )
            time_decay = (
                np.exp(-np.log(2.0) * age_days / AFC_HALF_LIFE_DAYS)
                if method.upper() == "AFC" else 1.0
            )
            sample_weights.append(regime_probability * time_decay)
        values = np.asarray(sample_weights, dtype=float)
        values = values[np.isfinite(values) & (values > 0.0)]
        mass = float(values.sum())
        squared_mass = float(np.sum(values ** 2))
        effective_n = mass ** 2 / squared_mass if squared_mass > 0 else 0.0
        return float(effective_n), mass

    effective_high, mass_high = regime_sample_size("high")
    effective_low, mass_low = regime_sample_size("low")

    def conditional_weights(
        regime: str, effective_n: float, regime_mass: float
    ) -> tuple[dict[str, float], dict[str, Any]]:
        if effective_n < MIN_WEIGHT_OBSERVATIONS:
            return global_weights, {
                "status": "global_fallback_insufficient_regime_evidence",
                "effective_sample_size": effective_n,
                "effective_observations": effective_n,
                "regime_weight_mass": regime_mass,
                "global_weights_used": True,
            }
        raw = {}
        for name in model_names:
            weighted_rows = []
            for high_probability, scores, age_days in rows:
                regime_probability = (
                    high_probability if regime == "high"
                    else 1.0 - high_probability
                )
                time_decay = (
                    np.exp(-np.log(2.0) * age_days / AFC_HALF_LIFE_DAYS)
                    if method.upper() == "AFC" else 1.0
                )
                weighted_rows.append((scores[name], regime_probability * time_decay))
            total_mass = sum(weight for _, weight in weighted_rows)
            if total_mass <= 0:
                return global_weights, {
                    "status": "global_fallback_zero_regime_weight",
                    "effective_sample_size": effective_n,
                    "effective_observations": effective_n,
                    "regime_weight_mass": regime_mass,
                    "global_weights_used": True,
                }
            if method.upper() == "BMA":
                raw[name] = float(np.exp(max(
                    -700.0,
                    sum(weight * score[1] for score, weight in weighted_rows)
                )))
            elif method.upper() == "AFC":
                mean_brier = sum(
                    weight * score[0] for score, weight in weighted_rows
                ) / total_mass
                raw[name] = float(np.exp(-mean_brier / AFC_BRIER_TEMPERATURE))
            else:
                raise ValueError("unknown_combination_method")

        raw_total = sum(raw.values())
        if not np.isfinite(raw_total) or raw_total <= 0:
            return global_weights, {
                "status": "global_fallback_invalid_regime_posterior",
                "effective_sample_size": effective_n,
                "effective_observations": effective_n,
                "regime_weight_mass": regime_mass,
                "global_weights_used": True,
            }
        local = {name: value / raw_total for name, value in raw.items()}
        shrinkage = float(effective_n / (effective_n + max(1.0, pooling_strength)))
        pooled = {
            name: (
                (1.0 - shrinkage) * global_weights.get(name, 0.0)
                + shrinkage * local[name]
            )
            for name in model_names
        }
        total = sum(pooled.values())
        pooled = {name: value / total for name, value in pooled.items()}
        return pooled, {
            "status": "partially_pooled",
            "effective_sample_size": effective_n,
            "effective_observations": effective_n,
            "regime_weight_mass": regime_mass,
            "shrinkage_toward_regime_estimate": shrinkage,
            "local_weights_before_pooling": local,
            "pooled_weights": pooled,
            "global_weights_used": False,
        }

    high_weights, high_diag = conditional_weights("high", effective_high, mass_high)
    low_weights, low_diag = conditional_weights("low", effective_low, mass_low)
    final = {
        name: (
            current_q * high_weights.get(name, 0.0)
            + (1.0 - current_q) * low_weights.get(name, 0.0)
        )
        for name in model_names
    }
    total_final = sum(final.values())
    if total_final <= 0 or not np.isfinite(total_final):
        final = global_weights
        final_status = "global_fallback_invalid_mixture"
    else:
        final = {name: value / total_final for name, value in final.items()}
        high_fallback = bool(high_diag.get("global_weights_used", False))
        low_fallback = bool(low_diag.get("global_weights_used", False))
        if high_fallback and low_fallback:
            final_status = "global_fallback_insufficient_regime_evidence"
        elif high_fallback or low_fallback:
            final_status = "applied_with_single_regime_global_fallback"
        else:
            final_status = "applied"

    return final, {
        "status": final_status,
        "method": "soft_msm_regime_conditioned_partially_pooled_" + method.lower(),
        "current_high_volatility_probability": current_q,
        "global_weights": global_weights,
        "effective_high_regime_sample_size": effective_high,
        "effective_low_regime_sample_size": effective_low,
        "effective_high_regime_observations": effective_high,
        "effective_low_regime_observations": effective_low,
        "high_regime_weight_mass": mass_high,
        "low_regime_weight_mass": mass_low,
        "effective_sample_size_method": "kish_weighted_effective_sample_size_using_regime_responsibility_and_afc_time_decay",
        "high_regime": high_diag,
        "low_regime": low_diag,
        "mixture_rule": (
            "P(high_volatility|current_data)*high_regime_weights + "
            "P(low_volatility|current_data)*low_regime_weights"
        ),
        "automatic_model_promotion": False,
    }

def _normal_cdf(value: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1.0 + erf(float(value) / sqrt(2.0)))


def _component_cdf(value: float, component: dict[str, Any]) -> float:
    """CDF for Gaussian, Student-t, or empirical-residual forecast components."""
    mean = float(component["mean_log_price"])
    variance = float(component["variance_log_price"])
    family = component.get("distribution_family", "gaussian")
    if family == "student_t":
        from scipy.stats import t as student_t
        degrees = float(component["degrees_of_freedom"])
        scale = np.sqrt(variance * (degrees - 2.0) / degrees)
        return float(student_t.cdf((value - mean) / scale, df=degrees))
    if family == "empirical_residual":
        samples = np.asarray(component.get("residual_samples_log_return") or [], dtype=float)
        samples = samples[np.isfinite(samples)]
        if len(samples) < 3:
            raise ValueError("empirical_residual_distribution_insufficient_samples")
        return float(np.mean(samples <= (float(value) - mean)))
    return _normal_cdf((value - mean) / np.sqrt(variance))



def _component_mid_cdf(value: float, component: dict[str, Any]) -> float:
    """Use mid-rank PIT for discrete empirical residual distributions."""
    if component.get("distribution_family") != "empirical_residual":
        return _component_cdf(value, component)
    mean = float(component["mean_log_price"])
    samples = np.asarray(
        component.get("residual_samples_log_return") or [], dtype=float
    )
    samples = samples[np.isfinite(samples)]
    if len(samples) < 3:
        raise ValueError("empirical_residual_distribution_insufficient_samples")
    threshold = float(value) - mean
    below = int(np.sum(samples < threshold))
    tied = int(np.sum(samples == threshold))
    return float((below + 0.5 * tied) / len(samples))

def _component_survival(value: float, component: dict[str, Any]) -> float:
    """Upper-tail probability for a component at a log-price threshold."""
    mean = float(component["mean_log_price"])
    variance = float(component["variance_log_price"])
    family = component.get("distribution_family", "gaussian")
    if family == "student_t":
        from scipy.stats import t as student_t
        degrees = float(component["degrees_of_freedom"])
        scale = np.sqrt(variance * (degrees - 2.0) / degrees)
        return float(student_t.sf((value - mean) / scale, df=degrees))
    if family == "empirical_residual":
        samples = np.asarray(component.get("residual_samples_log_return") or [], dtype=float)
        samples = samples[np.isfinite(samples)]
        if len(samples) < 3:
            raise ValueError("empirical_residual_distribution_insufficient_samples")
        return float(np.mean(samples > (float(value) - mean)))
    return float(1.0 - _normal_cdf((value - mean) / np.sqrt(variance)))


def _weighted_mixture_quantile(
    probability: float,
    components: list[dict[str, float]],
) -> float:
    """Invert a weighted Gaussian/Student-t/empirical-residual mixture CDF."""
    if not 0.0 < probability < 1.0:
        raise ValueError("mixture_quantile_probability_out_of_range")
    bounds = []
    for item in components:
        if item.get("distribution_family") == "empirical_residual":
            samples = np.asarray(
                item.get("residual_samples_log_return") or [], dtype=float
            )
            samples = samples[np.isfinite(samples)]
            if len(samples) < 3:
                raise ValueError("empirical_residual_distribution_insufficient_samples")
            lower = item["mean_log_price"] + float(np.min(samples)) - item["sd_log_price"]
            upper = item["mean_log_price"] + float(np.max(samples)) + item["sd_log_price"]
        else:
            lower = item["mean_log_price"] - 12.0 * item["sd_log_price"]
            upper = item["mean_log_price"] + 12.0 * item["sd_log_price"]
        bounds.append((lower, upper))
    lower = min(item[0] for item in bounds)
    upper = max(item[1] for item in bounds)
    for _ in range(120):
        midpoint = 0.5 * (lower + upper)
        cdf = sum(
            item["weight"] * _component_cdf(midpoint, item)
            for item in components
        )
        if cdf < probability:
            lower = midpoint
        else:
            upper = midpoint
    return 0.5 * (lower + upper)


def _combine_distributions(
    distributions: dict[str, dict[str, Any]],
    weights: dict[str, float],
    spot: float,
) -> dict[str, Any]:
    """Combine component predictive distributions as a true weighted mixture.

    Component distributions are represented as Gaussian approximations in
    log-price space. Point probabilities are averaged from the component
    forecasts themselves, preserving probability-only calibration applied to
    an individual model. Quantiles are obtained from the mixture CDF rather
    than from a moment-matched single Gaussian.
    """
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("invalid_ensemble_reference_price")

    components = []
    for name, value in distributions.items():
        if (
            value.get("status") != "available"
            or value.get("median") is None
            or value.get("variance_log_price") is None
        ):
            continue
        try:
            median = float(value["median"])
            variance = float(value["variance_log_price"])
            weight = float(weights.get(name, 0.0))
        except (TypeError, ValueError, OverflowError):
            continue
        if (
            not np.isfinite(median) or median <= 0
            or not np.isfinite(variance) or variance < 0
            or not np.isfinite(weight) or weight < 0
        ):
            continue
        mean_log = value.get("mean_log_price")
        try:
            mean_log = float(mean_log) if mean_log is not None else float(np.log(median))
        except (TypeError, ValueError, OverflowError):
            mean_log = float(np.log(median))
        if not np.isfinite(mean_log):
            continue
        sd = max(float(np.sqrt(variance)), 1e-8)
        component_diagnostics = value.get("diagnostics") or {}
        distribution_method = str(
            component_diagnostics.get("forecast_distribution_method") or ""
        ).lower()
        raw_degrees = component_diagnostics.get("effective_student_t_degrees_of_freedom")
        try:
            degrees = float(raw_degrees)
        except (TypeError, ValueError, OverflowError):
            degrees = float("nan")
        residual_samples = component_diagnostics.get(
            "predictive_residual_samples_log_return"
        ) or []
        try:
            residual_samples = [
                float(value) for value in residual_samples
                if np.isfinite(float(value))
            ]
        except (TypeError, ValueError, OverflowError):
            residual_samples = []
        distribution_family = (
            "student_t" if "student_t" in distribution_method
            and np.isfinite(degrees) and degrees > 2.0
            else "empirical_residual"
            if len(residual_samples) >= 3
            else "gaussian"
        )

        component = {
            "name": name,
            "weight": weight,
            "mean_log_price": mean_log,
            "variance_log_price": variance,
            "sd_log_price": sd,
            "distribution_family": distribution_family,
        }
        if distribution_family == "student_t":
            component["degrees_of_freedom"] = degrees
        elif distribution_family == "empirical_residual":
            component["residual_samples_log_return"] = residual_samples

        component_probability = value.get("probability_up")
        try:
            component_probability = float(component_probability)
        except (TypeError, ValueError, OverflowError):
            component_probability = _component_survival(float(np.log(spot)), component)
        if not np.isfinite(component_probability) or not 0.0 <= component_probability <= 1.0:
            component_probability = _component_survival(float(np.log(spot)), component)
        component["probability_up"] = component_probability
        components.append(component)

    total = sum(item["weight"] for item in components)
    if not components or total <= 0:
        raise ValueError("no_usable_component_distributions")

    for item in components:
        item["weight"] /= total

    mean_log = sum(
        item["weight"] * item["mean_log_price"] for item in components
    )
    variance_log = sum(
        item["weight"] * (
            item["variance_log_price"]
            + (item["mean_log_price"] - mean_log) ** 2
        )
        for item in components
    )

    q05 = _weighted_mixture_quantile(0.05, components)
    q25 = _weighted_mixture_quantile(0.25, components)
    q50 = _weighted_mixture_quantile(0.50, components)
    q75 = _weighted_mixture_quantile(0.75, components)
    q95 = _weighted_mixture_quantile(0.95, components)

    # Model-averaged event probability. This deliberately respects a
    # component's probability-only calibration, when one has been applied.
    probability_up = float(sum(
        item["weight"] * item["probability_up"] for item in components
    ))
    probability_up = float(np.clip(probability_up, 0.0, 1.0))

    serialised_components = [
        {
            "name": item["name"],
            "weight": float(item["weight"]),
            "mean_log_price": float(item["mean_log_price"]),
            "variance_log_price": float(item["variance_log_price"]),
            "distribution_family": item["distribution_family"],
            **(
                {"degrees_of_freedom": float(item["degrees_of_freedom"])}
                if item["distribution_family"] == "student_t" else {}
            ),
            **(
                {"residual_samples_log_return": item["residual_samples_log_return"]}
                if item["distribution_family"] == "empirical_residual" else {}
            ),
        }
        for item in components
    ]

    return {
        "status": "available",
        "median": float(np.exp(q50)),
        "mean_log_price": float(mean_log),
        "variance_log_price": float(variance_log),
        "interval_50": {"lower": float(np.exp(q25)), "upper": float(np.exp(q75))},
        "interval_90": {"lower": float(np.exp(q05)), "upper": float(np.exp(q95))},
        "probability_up": probability_up,
        "probability_down": float(1.0 - probability_up),
        "reference_price": float(spot),
        "diagnostics": {
            "weights": {item["name"]: float(item["weight"]) for item in components},
            "components": [item["name"] for item in components],
            "distribution_aggregation": "weighted_mixture_of_component_gaussian_student_t_and_empirical_log_price_distributions",
            "quantile_method": "numerical_inversion_of_weighted_mixture_cdf",
            "probability_aggregation": "weighted_average_of_component_event_probabilities",
            "component_probability_calibration_preserved": True,
            "predictive_components": serialised_components,
        },
    }


def _mixture_log_predictive_density(
    observed_log_price: float,
    components: list[dict[str, Any]],
) -> float | None:
    """Evaluate log predictive density for a persisted Gaussian/Student-t mixture."""
    from math import log, pi

    terms = []
    for component in components or []:
        try:
            weight = float(component["weight"])
            mean = float(component["mean_log_price"])
            variance = float(component["variance_log_price"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if (
            not np.isfinite(weight) or weight <= 0
            or not np.isfinite(mean)
            or not np.isfinite(variance) or variance <= 0
        ):
            return None
        family = component.get("distribution_family", "gaussian")
        delta = float(observed_log_price) - mean
        if family == "student_t":
            from math import lgamma, log1p
            degrees = float(component.get("degrees_of_freedom", 0.0))
            if not np.isfinite(degrees) or degrees <= 2.0:
                return None
            scale = float(np.sqrt(variance * (degrees - 2.0) / degrees))
            if not np.isfinite(scale) or scale <= 0:
                return None
            z = delta / scale
            component_log_density = (
                lgamma((degrees + 1.0) / 2.0)
                - lgamma(degrees / 2.0)
                - 0.5 * log(degrees * pi)
                - log(scale)
                - ((degrees + 1.0) / 2.0) * log1p((z * z) / degrees)
            )
        elif family == "empirical_residual":
            from math import log
            samples = np.asarray(
                component.get("residual_samples_log_return") or [], dtype=float
            )
            samples = samples[np.isfinite(samples)]
            if len(samples) < 3:
                return None
            sample_sigma = float(np.std(samples, ddof=1))
            bandwidth = max(
                1.06 * sample_sigma * (len(samples) ** -0.2),
                float(np.sqrt(variance)) * 0.05,
                1e-8,
            )
            z = (delta - samples) / bandwidth
            log_kernel = -0.5 * z ** 2 - log(bandwidth * np.sqrt(2.0 * pi))
            peak = float(np.max(log_kernel))
            component_log_density = (
                peak + log(float(np.exp(log_kernel - peak).sum()))
                - log(float(len(samples)))
            )
        else:
            component_log_density = -0.5 * (
                log(2.0 * pi * variance) + (delta ** 2) / variance
            )
        terms.append(log(weight) + component_log_density)
    if not terms:
        return None
    peak = max(terms)
    return float(peak + log(sum(np.exp(value - peak) for value in terms)))

def _build_reference_challengers(
    component_distributions: dict[str, dict[str, Any]],
    incumbent_forecast: dict[str, Any],
    spot: float,
    *,
    ewma_horizon_variance: float | None = None,
    ewma_diagnostics: dict[str, Any] | None = None,
    horizon_bars: int = H1_HORIZON_BARS,
) -> dict[str, dict[str, Any]]:
    """Build zero-return EWMA and equal-weight mixture challengers."""
    challengers: dict[str, Any] = {}
    try:
        variance = float(ewma_horizon_variance)
        if not np.isfinite(variance) or variance <= 1e-12:
            raise ValueError("independent_ewma_variance_unavailable")
        from math import log, sqrt
        from statistics import NormalDist
        centre, sigma = log(float(spot)), sqrt(variance)
        z50, z90 = NormalDist().inv_cdf(0.75), NormalDist().inv_cdf(0.95)
        challengers["RANDOM_WALK"] = {
            "status": "available",
            "median": float(spot),
            "mean_log_price": centre,
            "variance_log_price": variance,
            "interval_50": {"lower": float(np.exp(centre-z50*sigma)), "upper": float(np.exp(centre+z50*sigma))},
            "interval_90": {"lower": float(np.exp(centre-z90*sigma)), "upper": float(np.exp(centre+z90*sigma))},
            "probability_up": 0.5,
            "probability_down": 0.5,
            "reference_price": float(spot),
            "diagnostics": {
                "method": "zero_drift_random_walk_benchmark",
                "role": "benchmark_not_directional_consensus_member",
                "weight_evidence": "none_required",
                "drift_log_price": 0.0,
                "volatility_source": "independent_historical_RiskMetrics_EWMA",
                "volatility_diagnostics": dict(ewma_diagnostics or {}),
                "incumbent_uncertainty_used": False,
                "predictive_components": [{
                    "weight": 1.0, "mean_log_price": centre,
                    "variance_log_price": variance, "distribution_family": "gaussian",
                }],
            },
        }
    except Exception as exc:
        challengers["RANDOM_WALK"] = {"status": "unavailable", "reason": f"random_walk_benchmark_unavailable:{type(exc).__name__}"}

    usable = {
        name: value for name, value in (component_distributions or {}).items()
        if isinstance(value, dict) and value.get("status") == "available"
        and value.get("median") is not None and value.get("variance_log_price") is not None
    }
    if not usable:
        challengers["EQUAL_WEIGHT"] = {"status": "unavailable", "reason": "no_usable_standalone_component_distributions"}
        return challengers
    weights = {name: 1.0 / len(usable) for name in usable}
    pooled = _combine_distributions(usable, weights, spot)
    pooled["diagnostics"].update({
        "method": "equal_weight_linear_pool",
        "weight_evidence": "fixed_equal_weights_no_fitted_parameters",
        "weights": weights,
        "component_count": len(usable),
        "consensus_gate": False,
        "disagreement_policy": "all_available_component_distributions_are_retained_in_the_mixture",
        "role": "transparent_distribution_combination_benchmark",
    })
    challengers["EQUAL_WEIGHT"] = pooled
    return challengers


def _metrics(
    rows: list[dict[str, Any]],
    model_key: str,
    horizon_bars: int = H1_HORIZON_BARS,
) -> dict[str, Any]:
    # Never pool 24-bar and 72-bar evidence or weights. Within one horizon,
    # de-overlap exact stored bar-endpoint windows before calculating skill.
    rows = [
        record for record in rows
        if _record_horizon(record) == int(horizon_bars)
    ]
    raw_matured = sum(
        1 for record in rows
        if (((record.get("outcome") or {}).get("models") or {}).get(model_key) or {}).get("status") == "scored"
    )
    independent = [
        (((record.get("outcome") or {}).get("models") or {}).get(model_key) or {})
        for record in _non_overlapping_forecast_records(rows)
        if (((record.get("outcome") or {}).get("models") or {}).get(model_key) or {}).get("status") == "scored"
    ]
    if not independent:
        return {
            "status": "insufficient_matured_forecasts",
            "n": 0,
            "raw_matured_n": raw_matured,
            "horizon_bars": int(horizon_bars),
            "effective_sample_rule": f"one forecast per non-overlapping exact {int(horizon_bars)}-observed-H1-bar target window; legacy records use their stored clock-time target",
        }

    actual = np.asarray([r["actual_price"] for r in independent], dtype=float)
    predicted = np.asarray([r["median"] for r in independent], dtype=float)
    p_up = np.clip(
        np.asarray([r["probability_up"] for r in independent], dtype=float),
        1e-9, 1 - 1e-9,
    )
    up = np.asarray([r["actual_up"] for r in independent], dtype=float)
    errors_pips = (predicted - actual) * 10000.0
    n = len(independent)
    metrics = {
        "status": "provisional" if n < 30 else "evaluated",
        "n": n,
        "raw_matured_n": raw_matured,
        "horizon_bars": int(horizon_bars),
        "effective_sample_rule": f"one forecast per non-overlapping exact {int(horizon_bars)}-bar target window",
        "directional_accuracy": float(np.mean((p_up >= 0.5) == (up == 1))),
        "mae_pips": float(np.mean(np.abs(errors_pips))),
        "rmse_pips": float(np.sqrt(np.mean(errors_pips ** 2))),
        "brier_score": float(np.mean((p_up - up) ** 2)),
        "log_loss": float(-np.mean(up*np.log(p_up)+(1-up)*np.log(1-p_up))),
        "mean_signed_error_pips": float(np.mean(errors_pips)),
    }

    def optional_mean(field: str) -> float | None:
        values = [
            float(row[field]) for row in independent
            if row.get(field) is not None and np.isfinite(float(row[field]))
        ]
        return float(np.mean(values)) if values else None

    qlike = optional_mean("qlike_score")
    if qlike is not None:
        metrics["qlike"] = qlike
        metrics["qlike_evaluable_n"] = sum(
            row.get("qlike_score") is not None and np.isfinite(float(row["qlike_score"]))
            for row in independent
        )

    covered_50 = [bool(row["covered_50"]) for row in independent if row.get("covered_50") is not None]
    covered_90 = [bool(row["covered_90"]) for row in independent if row.get("covered_90") is not None]
    widths_50 = [
        float(row["interval_width_50_pips"]) for row in independent
        if row.get("interval_width_50_pips") is not None
        and np.isfinite(float(row["interval_width_50_pips"]))
    ]
    widths_90 = [
        float(row["interval_width_90_pips"]) for row in independent
        if row.get("interval_width_90_pips") is not None
        and np.isfinite(float(row["interval_width_90_pips"]))
    ]
    if covered_50:
        metrics["interval_50_coverage"] = float(np.mean(covered_50))
        metrics["interval_50_evaluable_n"] = len(covered_50)
    if covered_90:
        metrics["interval_90_coverage"] = float(np.mean(covered_90))
        metrics["interval_90_evaluable_n"] = len(covered_90)
    if widths_50:
        metrics["mean_interval_50_width_pips"] = float(np.mean(widths_50))
    if widths_90:
        metrics["mean_interval_90_width_pips"] = float(np.mean(widths_90))

    pit_values = np.asarray([
        float(row["pit_value"]) for row in independent
        if row.get("pit_value") is not None and np.isfinite(float(row["pit_value"]))
        and 0.0 <= float(row["pit_value"]) <= 1.0
    ], dtype=float)
    if len(pit_values):
        ordered_pit = np.sort(pit_values)
        pit_n = len(ordered_pit)
        ranks = np.arange(1, pit_n + 1, dtype=float) / pit_n
        previous_ranks = np.arange(0, pit_n, dtype=float) / pit_n
        d_plus = float(np.max(ranks - ordered_pit))
        d_minus = float(np.max(ordered_pit - previous_ranks))
        counts, edges = np.histogram(
            pit_values, bins=np.linspace(0.0, 1.0, 11), range=(0.0, 1.0)
        )
        metrics["pit_diagnostics"] = {
            "status": "descriptive_only",
            "evaluable_n": int(pit_n),
            "mean_pit": float(np.mean(pit_values)),
            "uniform_reference_mean": 0.5,
            "kolmogorov_distance_from_uniform": max(d_plus, d_minus),
            "histogram": [
                {
                    "lower": float(edges[i]),
                    "upper": float(edges[i + 1]),
                    "count": int(counts[i]),
                    "expected_count_under_uniform": float(pit_n / 10.0),
                }
                for i in range(10)
            ],
            "interpretation": (
                "For a calibrated continuous predictive distribution, PIT values "
                "should be approximately uniform. PIT evaluates the stored full "
                "predictive distribution; a separately calibrated probability_up "
                "is evaluated by Brier score and log loss and does not alter PIT or "
                "the predictive quantiles. This descriptive diagnostic has no iid "
                "p-value because financial forecast origins remain dependent."
            ),
        }
    else:
        metrics["pit_diagnostics"] = {
            "status": "not_evaluable",
            "evaluable_n": 0,
            "reason": "No matured record contains a valid predictive CDF value.",
        }
    quantile_labels = {
        "q05": 0.05, "q25": 0.25, "q50": 0.50,
        "q75": 0.75, "q95": 0.95,
    }
    quantile_metrics = {}
    for quantile_name, quantile_probability in quantile_labels.items():
        values = []
        for row in independent:
            loss = (row.get("pinball_loss_pips") or {}).get(quantile_name)
            try:
                numeric = float(loss)
            except (TypeError, ValueError, OverflowError):
                continue
            if np.isfinite(numeric) and numeric >= 0:
                values.append(numeric)
        if values:
            quantile_metrics[quantile_name] = {
                "probability": quantile_probability,
                "mean_pinball_loss_pips": float(np.mean(values)),
                "evaluable_n": len(values),
            }
    metrics["quantile_pinball_loss"] = {
        "status": "evaluated" if quantile_metrics else "not_evaluable",
        "lower_is_better": True,
        "quantiles": quantile_metrics,
        "interpretation": (
            "Pinball loss evaluates quantile accuracy and penalizes both "
            "miscalibration and excessively wide forecast quantiles."
        ),
    }
    metrics["posterior_predictive_checks"] = {
        "interval_50_coverage_available": bool(covered_50),
        "interval_90_coverage_available": bool(covered_90),
        "pit_available": bool(len(pit_values)),
        "note": (
            "Coverage and PIT assess the predictive distribution, not directional "
            "accuracy. Compare coverage with nominal levels over sufficient "
            "non-overlapping matured outcomes."
        ),
    }
    return metrics


def _calibrate_model_probability(
    forecast: dict[str, Any],
    records: list[dict[str, Any]],
    model_id: str,
    as_of: datetime | None = None,
    *,
    minimum_effective_observations: int = 20,
    horizon_bars: int = H1_HORIZON_BARS,
) -> dict[str, Any]:
    """Calibrate one model from its own prior, matured, horizon-spaced outcomes.

    This is probability-only local reliability calibration with a Beta(2,2)
    prior and shrinkage toward the raw probability. It does not change the
    model's predictive median, variance, or intervals. Evidence from another
    model is never borrowed.
    """
    name = str(model_id).strip().upper()
    if not name:
        return {"status": "not_applied", "reason": "model_id_missing", "n": 0}
    if forecast.get("status") != "available":
        return {
            "status": "not_applied",
            "reason": f"{name.lower()}_forecast_unavailable",
            "model_id": name,
            "effective_observations": 0,
        }
    try:
        raw_probability = float(forecast.get("probability_up"))
    except (TypeError, ValueError, OverflowError):
        raw_probability = float("nan")
    if not np.isfinite(raw_probability) or not 0.0 <= raw_probability <= 1.0:
        return {
            "status": "not_applied",
            "reason": f"{name.lower()}_probability_invalid",
            "model_id": name,
            "effective_observations": 0,
        }

    cutoff = as_of or _now()
    rows = []
    for record in records:
        payload = record.get("payload") or {}
        try:
            record_horizon = _record_horizon(record)
            issued = pd_timestamp(record["issued_at"])
        except Exception:
            continue
        if record_horizon != int(horizon_bars) or issued >= cutoff:
            continue
        outcome = record.get("outcome") or {}
        item = (outcome.get("models") or {}).get(name) or {}
        if outcome.get("status") != "scored" or item.get("status") != "scored":
            continue
        try:
            probability = float(item["probability_up"])
            actual = int(item["actual_up"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (
            np.isfinite(probability)
            and 0.0 <= probability <= 1.0
            and actual in (0, 1)
        ):
            rows.append((issued, probability, actual))

    rows.sort(key=lambda row: row[0])
    # Use persisted exact origin/target candle endpoints, not wall-clock
    # spacing. FX weekend closures make calendar-hour de-overlap inaccurate.
    candidate_records = []
    for record in records:
        payload = record.get("payload") or {}
        if _record_horizon(record) != int(horizon_bars):
            continue
        outcome = record.get("outcome") or {}
        item = (outcome.get("models") or {}).get(name) or {}
        if outcome.get("status") == "scored" and item.get("status") == "scored":
            candidate_records.append(record)
    independent_issues = {
        pd_timestamp(record["issued_at"])
        for record in _non_overlapping_forecast_records(candidate_records)
    }
    independent = [row for row in rows if row[0] in independent_issues]

    raw = float(np.clip(raw_probability, 0.001, 0.999))
    minimum_n = max(20, int(minimum_effective_observations))
    if len(independent) < minimum_n:
        return {
            "status": "not_applied",
            "reason": "insufficient_effectively_independent_matured_outcomes",
            "model_id": name,
            "effective_observations": len(independent),
            "minimum_effective_observations": minimum_n,
            "raw_probability_up": raw,
            "calibrated_probability_up": raw,
            "reflection": {
                "status": "collecting_evidence",
                "effective_matured_outcomes": len(independent),
                "minimum_for_probability_calibration": minimum_n,
            },
        }

    neighbourhood = [
        row for row in independent if abs(row[1] - raw) <= 0.20
    ]
    if len(neighbourhood) < 8:
        neighbourhood = sorted(
            independent, key=lambda row: abs(row[1] - raw)
        )[:min(20, len(independent))]

    wins = sum(row[2] for row in neighbourhood)
    local_n = len(neighbourhood)
    # Beta(2,2) supplies two prior successes and failures. Shrinkage prevents
    # small local probability neighbourhoods from producing extreme outputs.
    empirical_frequency = (wins + 2.0) / (local_n + 4.0)
    evidence_fraction = local_n / (local_n + 20.0)
    calibrated = float(np.clip(
        (1.0 - evidence_fraction) * raw
        + evidence_fraction * empirical_frequency,
        0.001, 0.999,
    ))

    historical_brier = float(np.mean([
        (row[1] - row[2]) ** 2 for row in independent
    ]))
    directional_accuracy = float(np.mean([
        (row[1] >= 0.5) == bool(row[2]) for row in independent
    ]))

    forecast["probability_up"] = calibrated
    forecast["probability_down"] = 1.0 - calibrated
    diagnostics = forecast.setdefault("diagnostics", {})
    diagnostics["probability_calibration"] = {
        "method": "model_specific_shrunk_local_reliability_calibration_beta_2_2",
        "status": "applied",
        "model_id": name,
        "effective_matured_outcomes": len(independent),
        "effective_observations": len(independent),
        "local_neighbourhood_n": local_n,
        "local_empirical_frequency": empirical_frequency,
        "raw_probability_up": raw,
        "calibrated_probability_up": calibrated,
        "evidence_fraction": evidence_fraction,
        "calibration_scope": "directional_event_probability_only",
        "distribution_and_quantiles_changed": False,
        "median_and_intervals_changed": False,
        "evidence_source": f"matured_outcomes.models.{name}",
        "reflection": {
            "status": "evaluated",
            "effective_matured_outcomes": len(independent),
            "historical_brier_score": historical_brier,
            "historical_directional_accuracy": directional_accuracy,
            "local_neighbourhood_n": local_n,
            "learning_rule": "probability_only_shrunk_reliability_calibration",
            "automatic_model_promotion": False,
        },
    }
    return diagnostics["probability_calibration"]


def _calibrate_currency_probability(
    forecast: dict[str, Any],
    records: list[dict[str, Any]],
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """Backward-compatible currency-model wrapper around generic calibration."""
    return _calibrate_model_probability(
        forecast, records, "CURRENCY_DERIVED", as_of=as_of
    )



def _build_input_synchronization_report(
    frame: Any,
    metadata: dict[str, Any],
    standalone: dict[str, dict[str, Any]],
    issued_at: datetime,
    macro_series_ids: list[str] | None = None,
    currency_series_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Describe the as-of alignment and provenance of the inputs used in a cycle."""
    primary_open = frame.index[-1]
    try:
        if primary_open.tzinfo is None:
            primary_open = primary_open.replace(tzinfo=timezone.utc)
        else:
            primary_open = primary_open.astimezone(timezone.utc)
        primary_open_iso = _iso(primary_open)
    except (AttributeError, TypeError, ValueError, OverflowError):
        primary_open_iso = str(primary_open)

    intelligence = metadata.get("intelligence") or {}
    currency = standalone.get("CURRENCY_DERIVED") or {}
    currency_diag = currency.get("diagnostics") or {}
    currency_strength = currency_diag.get("currency_strength") or {}
    currency_latest = currency_strength.get("latest") or {}
    currency_timestamp = currency_latest.get("observed_at")
    currency_aligned = currency_timestamp is not None and str(currency_timestamp) == primary_open_iso

    pair_sources = currency_diag.get("pair_sources") or {}
    pair_metadata = pair_sources.get("pair_metadata") or {}
    pair_summary = {
        str(pair): {
            "provider": details.get("provider"),
            "provider_family": details.get("provider_family"),
            "independence_status": details.get("independence_status", "unknown"),
            "last_timestamp": details.get("last_timestamp"),
            "observations": details.get("observations"),
            "open_bars_excluded": details.get("open_bars_excluded"),
        }
        for pair, details in pair_metadata.items()
    }

    macro = standalone.get("MACRO_FAIR_VALUE") or {}
    macro_diag = macro.get("diagnostics") or {}
    macro_series = sorted(str(item) for item in (macro_series_ids or []))

    quality = metadata.get("quality") or {}
    return {
        "schema_version": "1.0",
        "forecast_issued_at_utc": _iso(issued_at),
        "primary_market_origin": {
            "provider": metadata.get("source"),
            "snapshot_id": intelligence.get("snapshot_id"),
            "last_candle_open_utc": primary_open_iso,
            "last_completed_candle_close_utc": quality.get("last_candle_close_utc"),
            "quality_ready": quality.get("ready"),
            "quality_stale": quality.get("stale"),
        },
        "technical_indicators": {
            "status": "same_primary_candle_frame_where_computed",
            "source_snapshot_id": intelligence.get("snapshot_id"),
            "timestamp_basis": "latest_completed_primary_h1_candle",
            "note": "Technical diagnostics computed from the primary frame share its candle timestamp; they are not counted as independent data providers.",
        },
        "currency_cross_market": {
            "status": currency.get("status", "unavailable"),
            "feature_timestamp": currency_timestamp,
            "aligned_to_primary_candle": bool(currency_aligned),
            "feature_timestamp_policy": currency_diag.get("currency_strength", {}).get(
                "feature_timestamp_policy",
                "exact_completed_bar_alignment_no_forward_fill_for_crosses",
            ),
            "eur_pair_coverage": currency_latest.get("eur_pair_coverage"),
            "usd_pair_coverage": currency_latest.get("usd_pair_coverage"),
            "source_independence_status": pair_sources.get("source_independence_status", "not_assumed"),
            "source_series_ids": sorted(str(item) for item in (currency_series_ids or [])),
            "source_series_lineage_policy": currency_diag.get(
                "latest_pair_source_lineage_policy",
                "merged_live_archive_upstream_lineage_not_assumed",
            ),
            "pair_sources": pair_summary,
            "slow_reference_context": currency_diag.get("slow_reference_context", {}),
        },
        "macro_context": {
            "status": macro.get("status", "unavailable"),
            "cpi_availability_alignment": macro_diag.get("cpi_availability_alignment"),
            "historical_revision_vintage_status": macro_diag.get("historical_revision_vintage_status"),
            "source_series_ids": macro_series,
            "forecast_integration": macro_diag.get("forecast_integration", "model-specific"),
            "interpretation": "Slow macro observations are retained as their own dated evidence; an observation month is not treated as its publication timestamp.",
        },
        "as_of_policy": {
            "all_model_outputs_frozen_before_issued_at": True,
            "primary_market_reference_is_last_completed_candle": True,
            "cross_pair_features_require_primary_candle_timestamp_match": True,
            "cross_pair_forward_fill_allowed": False,
            "slow_macro_series_require_release_or_observation_lag_metadata": True,
            "missing_or_unavailable_sources_are_not_imputed_as_independent_votes": True,
        },
        "synchronization_checks": {
            "primary_snapshot_available": bool(intelligence.get("snapshot_id")),
            "currency_feature_matches_primary_candle": bool(currency_aligned) if currency.get("status") == "available" else None,
            "macro_first_release_vintages_verified": bool(
                macro_diag.get("historical_revision_vintage_status") == "first_release_vintages_verified"
            ),
            "interpretation": "A failed or unavailable family remains visible and is not silently assigned a directional contribution.",
        },
    }


def _persist_source_series_snapshots(
    macro_observations: dict[str, list[dict[str, Any]]],
    currency_observations: dict[str, list[dict[str, Any]]],
    currency_providers: dict[str, str] | None = None,
    *,
    intelligence_store: Any | None = None,
) -> dict[str, Any]:
    """Persist compact source snapshots without misrepresenting merged lineage."""
    macro_status = "not_available"
    currency_status = "not_available"
    macro_ids: list[str] = []
    currency_ids: list[str] = []
    errors: dict[str, str] = {}
    if not macro_observations and not currency_observations:
        return {
            "source_series_memory_status": "not_available",
            "source_series_snapshot_ids": [],
            "source_series_errors": {},
            "macro_source_series_memory_status": macro_status,
            "macro_source_series_snapshot_ids": macro_ids,
            "currency_source_series_memory_status": currency_status,
            "currency_source_series_snapshot_ids": currency_ids,
        }
    try:
        if intelligence_store is None:
            from .intelligence.store import IntelligenceStore
            intelligence_store = IntelligenceStore()
        from .intelligence.data_fabric import build_source_series_snapshot
    except Exception as exc:
        errors["store"] = type(exc).__name__
        macro_status = "unavailable" if macro_observations else "not_available"
        currency_status = "unavailable" if currency_observations else "not_available"
    else:
        def persist_family(
            family: str,
            observations_by_id: dict[str, list[dict[str, Any]]],
            providers: dict[str, str],
        ) -> tuple[str, list[str]]:
            if not observations_by_id:
                return "not_available", []
            saved: list[str] = []
            failed = []
            for series_id, observations in observations_by_id.items():
                try:
                    provider = providers.get(series_id, family)
                    snapshot = build_source_series_snapshot(
                        series_id, observations, provider=provider
                    )
                    if intelligence_store.save_source_series_snapshot(snapshot):
                        saved.append(snapshot["snapshot_id"])
                    else:
                        failed.append(series_id)
                        errors[series_id] = "snapshot_save_not_confirmed"
                except Exception as exc:
                    failed.append(series_id)
                    errors[series_id] = type(exc).__name__
            if failed and saved:
                return "partial", saved
            if failed:
                return "unavailable", saved
            return "persisted", saved

        macro_status, macro_ids = persist_family(
            "FRED", macro_observations, {}
        )
        currency_status, currency_ids = persist_family(
            "merged_currency_history_lineage_unverified",
            currency_observations,
            currency_providers or {},
        )

    all_ids = macro_ids + currency_ids
    active_statuses = [
        status for status in (macro_status, currency_status)
        if status != "not_available"
    ]
    overall = (
        "not_available" if not active_statuses
        else "persisted" if all(status == "persisted" for status in active_statuses)
        else "partial" if any(status in {"persisted", "partial"} for status in active_statuses)
        else "unavailable"
    )
    return {
        "source_series_memory_status": overall,
        "source_series_snapshot_ids": all_ids,
        "source_series_errors": errors,
        "macro_source_series_memory_status": macro_status,
        "macro_source_series_snapshot_ids": macro_ids,
        "currency_source_series_memory_status": currency_status,
        "currency_source_series_snapshot_ids": currency_ids,
    }



def _eligible_ensemble_inputs(
    standalone: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Validate component distributions before admitting models to BMA/AFC.

    Missing variances may still be reconstructed from a valid 90% interval.
    Non-finite medians or explicit variances make the model unavailable rather
    than allowing it into the ensemble weighting universe.
    """
    eligible: dict[str, dict[str, Any]] = {}
    for model_id, forecast in standalone.items():
        if not isinstance(forecast, dict) or forecast.get("status") != "available":
            continue

        reason = None
        try:
            median = float(forecast.get("median"))
        except (TypeError, ValueError, OverflowError):
            median = float("nan")
        if not np.isfinite(median):
            reason = "non_finite_median"
        elif median <= 0:
            reason = "invalid_median"

        raw_variance = forecast.get("variance_log_price")
        if reason is None and raw_variance is not None:
            try:
                variance = float(raw_variance)
            except (TypeError, ValueError, OverflowError):
                variance = float("nan")
            if not np.isfinite(variance):
                reason = "non_finite_variance_log_price"
            elif variance < 0:
                reason = "invalid_variance_log_price"

        diagnostics = forecast.get("diagnostics")
        if not isinstance(diagnostics, dict):
            diagnostics = {}
            forecast["diagnostics"] = diagnostics

        if reason is not None:
            forecast["status"] = "unavailable"
            forecast["reason"] = reason
            diagnostics["distribution_validation"] = {
                "status": "unavailable",
                "reason": reason,
            }
            continue

        if raw_variance is None:
            interval = forecast.get("interval_90") or {}
            try:
                lower = float(interval.get("lower"))
                upper = float(interval.get("upper"))
            except (TypeError, ValueError, OverflowError):
                lower, upper = float("nan"), float("nan")
            if (
                np.isfinite(lower) and np.isfinite(upper)
                and 0.0 < lower < upper
            ):
                standard_deviation = (
                    np.log(upper) - np.log(lower)
                ) / (2.0 * 1.6448536269514722)
                reconstructed = float(standard_deviation ** 2)
                if np.isfinite(reconstructed) and reconstructed >= 0.0:
                    forecast["variance_log_price"] = reconstructed

        variance = forecast.get("variance_log_price")
        if variance is None:
            diagnostics["distribution_validation"] = {
                "status": "excluded",
                "reason": "variance_unavailable_and_interval_reconstruction_failed",
            }
            continue

        diagnostics["distribution_validation"] = {"status": "valid"}
        eligible[model_id] = forecast

    return eligible


def _sanitize_non_finite_json(value: Any, path: str = "record") -> tuple[Any, list[str]]:
    """Convert numpy values and non-finite floats to strict JSON-safe values."""
    if isinstance(value, np.ndarray):
        return _sanitize_non_finite_json(value.tolist(), path)
    if isinstance(value, np.floating):
        numeric = float(value)
        return (numeric, []) if np.isfinite(numeric) else (None, [path])
    if isinstance(value, np.generic):
        return _sanitize_non_finite_json(value.item(), path)
    if isinstance(value, dict):
        cleaned: dict[Any, Any] = {}
        fields: list[str] = []
        for key, item in value.items():
            child_path = f"{path}.{key}"
            cleaned[key], child_fields = _sanitize_non_finite_json(item, child_path)
            fields.extend(child_fields)
        return cleaned, fields
    if isinstance(value, (list, tuple)):
        cleaned_items = []
        fields: list[str] = []
        for index, item in enumerate(value):
            cleaned, child_fields = _sanitize_non_finite_json(item, f"{path}[{index}]")
            cleaned_items.append(cleaned)
            fields.extend(child_fields)
        return cleaned_items, fields
    if isinstance(value, float) and not np.isfinite(value):
        return None, [path]
    return value, []


def run_forecast_cycle(
    candles: Any,
    metadata: dict[str, Any],
    timeframe: str = "H1",
    *,
    horizon_bars: int = H1_HORIZON_BARS,
) -> dict[str, Any]:
    """Freeze one H1 forecast vintage for an exact 24- or 72-bar horizon."""
    tf = timeframe.upper()
    horizon_bars = int(horizon_bars)
    if tf != "H1" or horizon_bars not in SUPPORTED_H1_HORIZONS:
        raise ValueError("Forecast Arena supports separate 24- and 72-completed-H1-bar horizons")
    import pandas as pd
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("arena_h1_candle_index_invalid")
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    if len(prices) < 300 or not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("arena_insufficient_or_invalid_h1_history")
    from .mathematical_benchmarks import _validate_h1_timestamps
    timestamp_quality = _validate_h1_timestamps(pd.DatetimeIndex(frame.index))
    origin_timestamp = pd.Timestamp(frame.index[-1]).tz_convert("UTC").isoformat()
    store = ArenaStore()
    source_id = str(metadata.get("source") or "unknown")
    existing = store.get_by_origin(tf, horizon_bars, origin_timestamp, source_id)
    if existing:
        return {
            "status": "already_recorded",
            "storage_mode": store.storage_mode,
            "forecast": existing.get("payload") or {},
            "record_id": existing.get("id"),
            "note": "An immutable forecast already exists for this horizon and closed candle; the stored vintage was reused.",
        }
    ewma_diagnostics = _independent_ewma_horizon_variance(prices, horizon_bars)
    spot = float(prices[-1])
    calculation_started = _now()

    # Keep the legacy adaptive forecast available for UI comparison only.
    # It is not a seventh Arena participant and cannot influence BMA/AFC.
    incumbent = build_forecast(frame, tf, horizons=[horizon_bars])
    standalone: dict[str, dict[str, Any]] = run_new_models(
        prices, horizon_bars, tf,
        focus_profile=(metadata.get("intelligence") or {}).get("focus_profile", "standard"),
        currency_candles=frame,
    )
    # Reject invalid distribution parameters before calibration and ensemble weighting.
    bma_inputs = _eligible_ensemble_inputs(standalone)

    # Establish an evidence cutoff after standalone forecasts have returned.
    # The final forecast issue time is set later, after BMA/AFC are also frozen.
    weight_evidence_as_of = _now()
    prior_records = ArenaStore().history(
        weight_evidence_as_of - timedelta(days=180), 5000
    )
    # The 24- and 72-bar vintages have independent evidence, calibration and
    # ensemble weights. Legacy records without a horizon remain 72-bar records.
    prior_records = [
        record for record in prior_records
        if _record_horizon(record) == horizon_bars
    ]

    # Apply model-specific probability calibration from each model's own
    # matured, horizon-spaced outcomes. Insufficient evidence leaves raw
    # probabilities unchanged. No median, variance or interval is modified.
    probability_calibrations: dict[str, dict[str, Any]] = {}
    for model_id, model_forecast in standalone.items():
        probability_calibrations[model_id] = _calibrate_model_probability(
            model_forecast, prior_records, model_id,
            as_of=weight_evidence_as_of,
            horizon_bars=horizon_bars,
        )
    currency_learning = probability_calibrations.get(
        "CURRENCY_DERIVED",
        {"status": "not_applied", "reason": "currency_model_output_missing"},
    )

    # Persist the exact source inputs before committing the forecast vintage.
    # The manifest below links each series to its immutable snapshot ID. If a
    # source snapshot cannot be saved, the failure remains explicit in the
    # forecast record; it is never silently treated as complete provenance.
    macro_raw = (standalone.get("MACRO_FAIR_VALUE") or {}).pop("_source_observations", {})
    currency_model = standalone.get("CURRENCY_DERIVED") or {}
    currency_raw = currency_model.pop("_source_observations", {})
    currency_source_providers = currency_model.pop("_source_observation_providers", {})
    source_series_persistence = _persist_source_series_snapshots(
        macro_raw, currency_raw, currency_source_providers
    )
    # Add BMA and AFC as separate, independently evaluated supplementary models.
    # BMA begins with equal prior weights; AFC uses a conservative equal-weight
    # blend until matured history supports online weights.
    # Inputs were validated immediately after model execution; only finite
    # distributions with usable variances can contribute to BMA/AFC weights.
    supplementary: dict[str, dict[str, Any]] = _build_reference_challengers(
        bma_inputs, incumbent, spot,
        ewma_horizon_variance=ewma_diagnostics["horizon_variance"],
        ewma_diagnostics=ewma_diagnostics,
        horizon_bars=horizon_bars,
    )
    component_names = list(bma_inputs)
    current_high_volatility_probability = _high_volatility_state_probability(
        standalone.get("MSM")
    )
    regime_weighting: dict[str, dict[str, Any]] = {}
    if bma_inputs:
        try:
            bma_weights, bma_regime = _regime_aware_weights(
                prior_records, component_names, "BMA",
                current_high_volatility_probability=current_high_volatility_probability,
                as_of=weight_evidence_as_of,
            )
            regime_weighting["BMA"] = bma_regime
            supplementary["BMA"] = _combine_distributions(bma_inputs, bma_weights, spot)
            supplementary["BMA"]["diagnostics"]["method"] = "bayesian_posterior_model_probability_from_prequential_log_score"
            supplementary["BMA"]["diagnostics"].update({
                "weight_evidence": "matured_prior_forecasts_only",
                "minimum_independent_observations_per_model": MIN_WEIGHT_OBSERVATIONS,
                "regime_weighting": bma_regime,
            })
            probability_calibrations["BMA"] = _calibrate_model_probability(
                supplementary["BMA"], prior_records, "BMA",
                as_of=weight_evidence_as_of,
                horizon_bars=horizon_bars,
            )
        except Exception as exc:
            supplementary["BMA"] = {"status": "unavailable", "reason": str(exc)}
        try:
            afc_weights, afc_regime = _regime_aware_weights(
                prior_records, component_names, "AFC",
                current_high_volatility_probability=current_high_volatility_probability,
                as_of=weight_evidence_as_of,
            )
            regime_weighting["AFC"] = afc_regime
            supplementary["AFC"] = _combine_distributions(bma_inputs, afc_weights, spot)
            supplementary["AFC"]["diagnostics"]["method"] = "exponentially_time_weighted_brier_skill"
            supplementary["AFC"]["diagnostics"].update({
                "weight_evidence": "matured_prior_forecasts_only",
                "minimum_observations_per_model": MIN_WEIGHT_OBSERVATIONS,
                "half_life_days": AFC_HALF_LIFE_DAYS,
                "regime_weighting": afc_regime,
            })
            probability_calibrations["AFC"] = _calibrate_model_probability(
                supplementary["AFC"], prior_records, "AFC",
                as_of=weight_evidence_as_of,
                horizon_bars=horizon_bars,
            )
        except Exception as exc:
            supplementary["AFC"] = {"status": "unavailable", "reason": str(exc)}
    else:
        supplementary["BMA"] = {"status": "unavailable", "reason": "no_usable_component_distributions"}
        supplementary["AFC"] = {"status": "unavailable", "reason": "no_usable_component_distributions"}
        probability_calibrations["BMA"] = _calibrate_model_probability(
            supplementary["BMA"], prior_records, "BMA",
            as_of=weight_evidence_as_of,
            horizon_bars=horizon_bars,
        )
        probability_calibrations["AFC"] = _calibrate_model_probability(
            supplementary["AFC"], prior_records, "AFC",
            as_of=weight_evidence_as_of,
            horizon_bars=horizon_bars,
        )
        regime_weighting["BMA"] = {
            "status": "not_applied",
            "reason": "no_usable_component_distributions",
            "global_weights_used": True,
        }
        regime_weighting["AFC"] = dict(regime_weighting["BMA"])

    # Freeze the cycle only after standalone and supplementary forecasts are complete.
    issued = _now()
    # target_at is the earliest eligibility scan time; settlement resolves
    # the actual target from the exact horizon_bars-th subsequent completed H1 candle.
    target = issued + timedelta(hours=horizon_bars)

    payload = {
        "cycle_id": str(uuid4()),
        "issued_at": _iso(issued),
        "target_at": _iso(target),
        "target_horizon_bars": horizon_bars,
        "origin_candle_open_utc": origin_timestamp,
        "target_definition": "exact_Hth_subsequent_completed_H1_candle",
        "settlement_eligibility_at": _iso(target),
        "forecast_generation": {
            "calculation_started_at": _iso(calculation_started),
            "component_models_completed_at": _iso(weight_evidence_as_of),
            "weight_evidence_as_of": _iso(weight_evidence_as_of),
            "model_outputs_frozen_at": _iso(issued),
            "compute_duration_seconds": max(0.0, (issued - calculation_started).total_seconds()),
            "issue_time_policy": "issued_at_is_set_after_standalone_and_supplementary_model_outputs_are_fixed",
        },
        "input_synchronization": _build_input_synchronization_report(
            frame, metadata, standalone, issued,
            list(macro_raw), list(currency_raw)
        ),
        "source_snapshot_manifest": {
            "status": source_series_persistence["source_series_memory_status"],
            "macro_status": source_series_persistence["macro_source_series_memory_status"],
            "macro_snapshot_ids": source_series_persistence["macro_source_series_snapshot_ids"],
            "currency_status": source_series_persistence["currency_source_series_memory_status"],
            "currency_snapshot_ids": source_series_persistence["currency_source_series_snapshot_ids"],
            "all_snapshot_ids": source_series_persistence["source_series_snapshot_ids"],
            "errors": source_series_persistence["source_series_errors"],
            "persisted_before_forecast_record": True,
            "vintage_policy": "immutable_content_addressed_source_snapshots",
        },
        "horizon_hours": horizon_bars,
        "horizon_hours_semantics": "early settlement eligibility scan only; the target is the exact subsequent completed H1 candle",
        "horizon_bars": horizon_bars,
        "horizon_label": f"{horizon_bars} completed H1 candles",
        "refresh_interval_hours": REFRESH_HOURS,
        "timestamp_quality": timestamp_quality,
        "zero_return_volatility_benchmark": ewma_diagnostics,
        "reference_price": spot,
        "standalone_models": standalone,
        "supplementary_models": supplementary,
        "currency_learning": currency_learning,
        "probability_calibrations": probability_calibrations,
        "regime_weighting": {
            "current_high_volatility_probability": current_high_volatility_probability,
            "models": regime_weighting,
            "standalone_models_gated": False,
            "global_fallback_when_regime_evidence_is_insufficient": True,
        },
        "incumbent_displayed_forecast": incumbent,
        "model_registry": MODEL_IDS,
        "intelligence": metadata.get("intelligence", {"status": "not_attached"}),
        "data": {
            "source": metadata.get("source"),
            "timeframe": tf,
            "candle_count": metadata.get("quality", {}).get("candle_count", len(prices)),
            "last_completed_candle": metadata.get("quality", {}).get("last_candle_close_utc"),
            "quality": metadata.get("quality"),
            "limitations": metadata.get("limitations", []),
        },
        "scoring": {
            "status": f"pending_{horizon_bars}_bars",
            "target_definition": f"exact {horizon_bars}th subsequent completed H1 candle after origin_candle_open_utc",
            "horizon_label": f"{horizon_bars} completed H1 candles",
            "settlement_eligibility_definition": f"first settlement scan no earlier than issued_at plus {horizon_bars} clock hours; actual target remains the exact {horizon_bars}th completed H1 candle",
            "settlement_eligibility_at": _iso(target),
            "target_at_is_exact_target": False,
        },
    }
    record = {
        "id": payload["cycle_id"], "issued_at": payload["issued_at"],
        "target_at": payload["target_at"], "timeframe": tf,
        "horizon_bars": horizon_bars,
        "origin_candle_open_utc": origin_timestamp,
        "spot": spot, "source": source_id, "payload": payload,
    }
    # Check again after model fitting to close the race between concurrent
    # runners that started before either committed its immutable vintage.
    existing = store.get_by_origin(tf, horizon_bars, origin_timestamp, source_id)
    if existing:
        return {
            "status": "already_recorded",
            "storage_mode": store.storage_mode,
            "forecast": existing.get("payload") or {},
            "record_id": existing.get("id"),
            "note": "A concurrent runner committed this origin first; its immutable forecast was reused.",
        }
    record, non_finite_fields = _sanitize_non_finite_json(record)
    record_payload = record["payload"]
    record_payload["serialization_diagnostics"] = {
        "status": "sanitized" if non_finite_fields else "clean",
        "non_finite_fields": non_finite_fields,
        "non_finite_values_replaced_with_null": len(non_finite_fields),
        "json_serialization": "strict_allow_nan_false",
    }
    # Make the returned object match the exact JSON-safe vintage sent to storage.
    payload = record_payload
    json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    saved = store.insert(record)
    if saved.get("id") != payload["cycle_id"]:
        return {
            "status": "already_recorded",
            "storage_mode": store.storage_mode,
            "forecast": saved.get("payload") or {},
            "record_id": saved.get("id"),
            "note": "A concurrent runner committed this immutable origin first; its stored vintage was reused.",
        }

    return {
        "status": "recorded",
        "storage_mode": store.storage_mode,
        **source_series_persistence,
        "forecast": payload,
        "note": "This is a frozen forecast vintage. Later six-hour updates create new records; this record is never overwritten.",
    }




def _pinball_loss_pips(
    actual_price: float,
    forecast_quantile_price: float,
    quantile_probability: float,
) -> float:
    """Pinball loss for a price quantile, measured in EUR/USD pips."""
    actual = float(actual_price)
    predicted = float(forecast_quantile_price)
    probability = float(quantile_probability)
    if (
        not np.isfinite(actual) or actual <= 0
        or not np.isfinite(predicted) or predicted <= 0
        or not np.isfinite(probability) or not 0.0 < probability < 1.0
    ):
        raise ValueError("invalid_pinball_loss_input")
    error = actual - predicted
    loss = max(probability * error, (probability - 1.0) * error)
    return float(loss * 10000.0)


def _forecast_quantile_points(
    forecast: dict[str, Any],
) -> dict[str, float]:
    """Read the five standard quantiles from the issued median and intervals."""
    interval_50 = forecast.get("interval_50") or {}
    interval_90 = forecast.get("interval_90") or {}
    candidates = {
        "q05": interval_90.get("lower"),
        "q25": interval_50.get("lower"),
        "q50": forecast.get("median"),
        "q75": interval_50.get("upper"),
        "q95": interval_90.get("upper"),
    }
    quantiles = {}
    for name, value in candidates.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(numeric) and numeric > 0:
            quantiles[name] = numeric
    return quantiles

def _forecast_log_predictive_score(
    forecast: dict[str, Any],
    observed_log_price: float,
) -> float:
    """Score a forecast using its persisted mixture or declared component family."""
    diagnostics = forecast.get("diagnostics") or {}
    components = diagnostics.get("predictive_components") or []
    if not components:
        method = str(
            diagnostics.get("forecast_distribution_method")
            or diagnostics.get("distribution_method") or ""
        ).lower()
        raw_samples = diagnostics.get("predictive_residual_samples_log_return") or []
        try:
            residual_samples = [
                float(value) for value in raw_samples if np.isfinite(float(value))
            ]
        except (TypeError, ValueError, OverflowError):
            residual_samples = []
        if len(residual_samples) >= 3:
            variance = float(forecast.get("variance_log_price", 1e-8))
            mean = float(
                forecast.get("mean_log_price", np.log(float(forecast["median"])))
            )
            if np.isfinite(variance) and variance > 0 and np.isfinite(mean):
                components = [{
                    "weight": 1.0,
                    "mean_log_price": mean,
                    "variance_log_price": variance,
                    "distribution_family": "empirical_residual",
                    "residual_samples_log_return": residual_samples,
                }]
        raw_degrees = diagnostics.get("effective_student_t_degrees_of_freedom")
        try:
            degrees = float(raw_degrees)
            variance = float(forecast.get("variance_log_price", 1e-8))
            mean = float(forecast.get("mean_log_price", np.log(float(forecast["median"]))))
        except (TypeError, ValueError, OverflowError, KeyError):
            degrees, variance, mean = float("nan"), float("nan"), float("nan")
        if (
            "student_t" in method
            and np.isfinite(degrees) and degrees > 2.0
            and np.isfinite(variance) and variance > 0
            and np.isfinite(mean)
        ):
            components = [{
                "weight": 1.0,
                "mean_log_price": mean,
                "variance_log_price": variance,
                "distribution_family": "student_t",
                "degrees_of_freedom": degrees,
            }]

    score = _mixture_log_predictive_density(observed_log_price, components)
    if score is not None:
        return float(score)

    variance = max(float(forecast.get("variance_log_price", 1e-8)), 1e-12)
    median = float(forecast["median"])
    return float(
        -0.5 * (
            np.log(2.0 * np.pi * variance)
            + (float(observed_log_price) - np.log(median)) ** 2 / variance
        )
    )


def _forecast_cdf_at_log_price(
    forecast: dict[str, Any],
    observed_log_price: float,
) -> float | None:
    """Evaluate the issued predictive CDF at an observed log price.

    Supports persisted Gaussian/Student-t mixtures and the currency model's
    empirical chronological residual distribution. Returns None rather than
    silently imposing a Gaussian CDF on an empirical quantile-only forecast.
    """
    diagnostics = forecast.get("diagnostics") or {}
    components = diagnostics.get("predictive_components") or []
    if components:
        usable = []
        for component in components:
            try:
                weight = float(component["weight"])
                if np.isfinite(weight) and weight > 0:
                    usable.append((weight, component))
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        total = sum(weight for weight, _ in usable)
        if total <= 0:
            return None
        try:
            value = sum(
                (weight / total) * _component_mid_cdf(observed_log_price, component)
                for weight, component in usable
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        return float(np.clip(value, 0.0, 1.0)) if np.isfinite(value) else None

    method = str(
        diagnostics.get("forecast_distribution_method")
        or diagnostics.get("distribution_method") or ""
    ).lower()
    raw_samples = diagnostics.get("predictive_residual_samples_log_return") or []
    try:
        samples = [
            float(value) for value in raw_samples if np.isfinite(float(value))
        ]
    except (TypeError, ValueError, OverflowError):
        samples = []

    try:
        mean = float(
            forecast.get("mean_log_price", np.log(float(forecast["median"])))
        )
        variance = float(forecast.get("variance_log_price"))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 0:
        return None

    if len(samples) >= 3:
        component = {
            "mean_log_price": mean,
            "variance_log_price": variance,
            "distribution_family": "empirical_residual",
            "residual_samples_log_return": samples,
        }
        try:
            return float(np.clip(
                _component_mid_cdf(observed_log_price, component), 0.0, 1.0
            ))
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    if "chronological_out_of_sample_empirical_residual_quantiles" in method:
        return None

    if "student_t" in method:
        try:
            degrees = float(
                diagnostics["effective_student_t_degrees_of_freedom"]
            )
            return _component_cdf(observed_log_price, {
                "mean_log_price": mean,
                "variance_log_price": variance,
                "distribution_family": "student_t",
                "degrees_of_freedom": degrees,
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            return None

    return _component_cdf(observed_log_price, {
        "mean_log_price": mean,
        "variance_log_price": variance,
        "distribution_family": "gaussian",
    })

def settle_matured(candles: Any) -> dict[str, Any]:
    """Settle 24- and 72-bar vintages at their exact subsequent H1 candle.

    Legacy vintages without a stored origin retain their old calendar-time rule.
    """
    frame = candles.sort_index()
    timestamps = frame.index
    prices = np.asarray(frame["close"], dtype=float)
    store = ArenaStore()
    pending = store.pending(_now())
    scored = 0
    for record in pending:
        payload = record.get("payload") or {}
        origin_value, horizon = payload.get("origin_candle_open_utc"), payload.get("target_horizon_bars")
        target_info = None
        if origin_value and horizon is not None:
            try:
                horizon_bars = int(horizon)
            except (TypeError, ValueError, OverflowError):
                continue
            if horizon_bars not in SUPPORTED_H1_HORIZONS:
                continue
            target_info = _resolve_bar_horizon_target(frame, str(origin_value), horizon_bars)
            if target_info is None:
                continue
            actual = float(target_info["actual_price"])
        else:
            target_time = pd_timestamp(record["target_at"])
            candidates = np.flatnonzero(np.asarray(timestamps >= target_time))
            if not len(candidates):
                continue
            pos = int(candidates[0])
            if not np.isfinite(prices[pos]) or prices[pos] <= 0:
                continue
            actual = float(prices[pos])

        models: dict[str, Any] = {}
        all_models = {}
        all_models.update(payload.get("standalone_models", {}))
        all_models.update(payload.get("supplementary_models", {}))
        for name, forecast in all_models.items():
            if forecast.get("status") != "available" or forecast.get("median") is None:
                models[name] = {"status": "unavailable"}
                continue
            p_up = float(forecast.get("probability_up", 0.5))
            actual_log_price = float(np.log(actual))
            log_score = _forecast_log_predictive_score(forecast, actual_log_price)
            pit_value = _forecast_cdf_at_log_price(forecast, actual_log_price)
            i50, i90 = forecast.get("interval_50") or {}, forecast.get("interval_90") or {}
            low50, high50 = i50.get("lower"), i50.get("upper")
            low90, high90 = i90.get("lower"), i90.get("upper")
            covered50 = bool(float(low50) <= actual <= float(high50)) if low50 is not None and high50 is not None else None
            covered90 = bool(float(low90) <= actual <= float(high90)) if low90 is not None and high90 is not None else None
            quantiles = _forecast_quantile_points(forecast)
            probabilities = {"q05":0.05,"q25":0.25,"q50":0.50,"q75":0.75,"q95":0.95}
            pinball = {
                key: _pinball_loss_pips(actual, value, probabilities[key])
                for key, value in quantiles.items()
            }
            score = {
                "status": "scored",
                "median": float(forecast["median"]),
                "probability_up": p_up,
                "actual_up": int(actual > float(record["spot"])),
                "actual_price": actual,
                "direction_correct": bool((p_up >= 0.5) == (actual > float(record["spot"]))),
                "absolute_error_pips": abs(float(forecast["median"]) - actual) * 10000.0,
                "signed_error_pips": (float(forecast["median"]) - actual) * 10000.0,
                "brier_score": (p_up - int(actual > float(record["spot"]))) ** 2,
                "log_predictive_score": float(log_score),
                "pit_value": float(pit_value) if pit_value is not None else None,
                "pit_status": "scored" if pit_value is not None else "distribution_cdf_not_available",
                "covered_50": covered50,
                "covered_90": covered90,
                "forecast_quantiles": quantiles,
                "pinball_loss_pips": pinball,
                "interval_width_50_pips": (float(high50)-float(low50))*10000.0 if low50 is not None and high50 is not None else None,
                "interval_width_90_pips": (float(high90)-float(low90))*10000.0 if low90 is not None and high90 is not None else None,
                "forecast_variance_log": float(forecast["variance_log_price"]) if forecast.get("variance_log_price") is not None else None,
            }
            if target_info is not None:
                score.update({
                    "origin_candle_open_utc": target_info["origin_candle_open_utc"],
                    "target_candle_open_utc": target_info["target_candle_open_utc"],
                    "target_horizon_bars": target_info["horizon_bars"],
                    "realized_variance": target_info["realized_variance"],
                    "realized_variance_return_count": target_info["realized_variance_return_count"],
                })
                variance = score["forecast_variance_log"]
                if variance is not None and np.isfinite(variance) and variance > 1e-12:
                    score["qlike_score"] = float(np.log(variance) + target_info["realized_variance"]/variance)
                    score["qlike_status"] = "scored"
                else:
                    score["qlike_score"] = None
                    score["qlike_status"] = "forecast_variance_unavailable"
            else:
                score["qlike_score"] = None
                score["qlike_status"] = "legacy_vintage_no_realized_variance"
            models[name] = score

        outcome = {
            "status": "scored",
            "settled_at": _iso(_now()),
            "target_at": record["target_at"],
            "actual_price": actual,
            "actual_return_pips": (actual-float(record["spot"]))*10000.0,
            "models": models,
        }
        if target_info is not None:
            outcome.update({
                "origin_candle_open_utc": target_info["origin_candle_open_utc"],
                "target_candle_open_utc": target_info["target_candle_open_utc"],
                "target_horizon_bars": target_info["horizon_bars"],
                "actual_log_return": target_info["actual_log_return"],
                "realized_variance": target_info["realized_variance"],
                "realized_variance_return_count": target_info["realized_variance_return_count"],
            })
        store.update_outcome(record["id"], outcome)
        scored += 1
    return {"status":"complete","scored_records":scored,"pending_records":max(0,len(pending)-scored)}


def pd_timestamp(value: str) -> datetime:
    from datetime import datetime
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def arena_history(days: int = 28, limit: int = 500, horizon_bars: int | None = None) -> dict[str, Any]:
    store = ArenaStore()
    records = store.history(_now() - timedelta(days=days), limit)
    if horizon_bars in SUPPORTED_H1_HORIZONS:
        records = [
            record for record in records
            if _record_horizon(record) == int(horizon_bars)
        ]
    return {"days": days, "count": len(records), "storage_mode": store.storage_mode,
            "horizon_bars": horizon_bars, "records": records}


def arena_leaderboard(days: int = 28, limit: int = 1000, horizon_bars: int = H1_HORIZON_BARS) -> dict[str, Any]:
    if int(horizon_bars) not in SUPPORTED_H1_HORIZONS:
        raise ValueError("Forecast Arena leaderboard supports horizon_bars=24 or 72")
    store = ArenaStore()
    records = store.history(_now() - timedelta(days=days), limit)
    records = [
        record for record in records
        if _record_horizon(record) == int(horizon_bars)
    ]
    keys = set()
    for record in records:
        payload = record.get("payload") or {}
        keys.update((payload.get("standalone_models") or {}).keys())
        keys.update((payload.get("supplementary_models") or {}).keys())
    # Keep specialist rankings separate from neutral reference benchmarks.
    # The benchmark metrics remain visible so challengers can be compared on
    # identical matured origins without entering the specialist registry.
    benchmark_ids = {"RANDOM_WALK", "EQUAL_WEIGHT"}
    benchmark_keys = keys.intersection(benchmark_ids)
    keys.intersection_update(MODEL_IDS)
    leaderboard = {key: _metrics(records, key, int(horizon_bars)) for key in sorted(keys)}
    benchmark_leaderboard = {
        key: _metrics(records, key, int(horizon_bars)) for key in sorted(benchmark_keys)
    }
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
        "horizon_bars": int(horizon_bars),
        "leaderboard": leaderboard,
        "benchmark_leaderboard": benchmark_leaderboard,
        "benchmark_policy": "RANDOM_WALK is a zero-drift benchmark; EQUAL_WEIGHT is a transparent mixture challenger. Neither is a specialist registry member or consensus gate.",
        "ranking": [{"rank": i + 1, "model": name, **metrics}
                    for i, (name, metrics) in enumerate(ranked)],
        "champion_status": "provisional_until_at_least_30_effectively_independent_matured_forecasts",
        "selection_rule": f"Brier score primary; MAE, QLIKE and calibration/coverage as safeguards. Vintages are evaluated only against the separate {int(horizon_bars)}-completed-H1-bar horizon and require at least 30 independent matured outcomes before declaring a champion.",
        "records_in_window": len(records),
        "storage_mode": store.storage_mode,
    }
