"""Timestamped EUR/USD forecast path and experimental account-agnostic trade signals.

The endpoint produces conditional price distributions and BUY/SELL/HOLD
trade signals from path and barrier evidence. It never submits broker orders; prices
are research-feed references and signals remain subject to calibration review.
"""
from __future__ import annotations

import logging
import math
import os
from datetime import datetime, time, timedelta
from time import perf_counter
from typing import Any, Optional

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo
from fastapi import APIRouter, HTTPException, Query

from .market_cache import fetch_timeframe
from .probabilistic_forecast import BAR_MINUTES, ForecastModelError, fit_adaptive
from .forecast_products import (
    DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY,
    derive_trade_plan,
    simulate_ohlc_excursions,
    summarise_simulated_paths,
)
from .technical_context import build_technical_context
from .scenario_forecasts import build_factor_scenarios
from .runtime_guard import HEAVY, HeavyGateRejected, estimate_forecast_path_mb, rss_mb

logger = logging.getLogger("eurusd_v6.forecast_path")
router = APIRouter()
_MEM_PROFILE_ENABLED = __import__("os").getenv("V6_MEM_PROFILE", "").strip() == "1"


def _profile_stage(name: str, started_at: float, **details: Any) -> None:
    """Emit opt-in per-stage RSS and elapsed time without exposing market data."""
    if not _MEM_PROFILE_ENABLED:
        return
    record = {
        "route": "/v6/forecast-path",
        "stage": name,
        "elapsed_ms": round((perf_counter() - started_at) * 1000.0, 1),
        "rss_mb": rss_mb(),
        **details,
        "trading_enabled": False,
    }
    logger.info("v6_forecast_path_profile %s", __import__("json").dumps(record, sort_keys=True))


def completed_bar_close_time(last_bar_open: Any, timeframe: str) -> pd.Timestamp:
    """Convert a provider candle-open timestamp to its completed close time."""
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise ForecastModelError(f"unsupported_timeframe: {timeframe}")
    stamp = pd.Timestamp(last_bar_open)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp + pd.Timedelta(minutes=BAR_MINUTES[tf])


def _next_fx_bar_close(previous_close: pd.Timestamp, timeframe: str) -> pd.Timestamp:
    """Advance one EUR/USD bar close while skipping the weekly FX market closure."""
    tf = timeframe.upper()
    delta = pd.Timedelta(minutes=BAR_MINUTES[tf])
    candidate = previous_close + delta
    if tf == "D1":
        while candidate.weekday() >= 5:
            candidate += delta
        return candidate

    new_york = candidate.tz_convert(ZoneInfo("America/New_York"))
    local_clock = new_york.time().replace(tzinfo=None)
    closed = (
        (new_york.weekday() == 4 and local_clock > time(17, 0))
        or new_york.weekday() == 5
        or (new_york.weekday() == 6 and local_clock <= time(17, 0))
    )
    if closed:
        days_to_sunday = (6 - new_york.weekday()) % 7
        sunday_date = new_york.date() + timedelta(days=days_to_sunday)
        reopen = pd.Timestamp(
            datetime.combine(sunday_date, time(17, 0)),
            tz=ZoneInfo("America/New_York"),
        )
        candidate = reopen.tz_convert("UTC") + delta
    return candidate


def future_bar_close_times(last_bar_open: Any, timeframe: str, steps: int) -> list[pd.Timestamp]:
    """Return future bar-close timestamps, skipping the normal weekend FX closure."""
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise ForecastModelError(f"unsupported_timeframe: {timeframe}")
    if not isinstance(steps, int) or steps < 1:
        raise ForecastModelError("steps_must_be_positive_integer")
    origin = completed_bar_close_time(last_bar_open, tf)
    result = []
    current = origin
    for _ in range(steps):
        current = _next_fx_bar_close(current, tf)
        result.append(current)
    return result


def _usable_innovation_residuals(fit: dict) -> np.ndarray:
    """Return finite, non-degenerate empirical innovations or an empty array."""
    raw = fit.get("innovation_residuals")
    if raw is None:
        return np.asarray([], dtype=float)
    try:
        residuals = np.asarray(raw, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return np.asarray([], dtype=float)
    residuals = residuals[np.isfinite(residuals)]
    if residuals.size < 30 or float(np.var(residuals)) <= 1e-14:
        return np.asarray([], dtype=float)
    return residuals


def simulate_adaptive_paths(
    fit: dict,
    *,
    reference_price: float,
    steps: int,
    simulations: int = 5000,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Simulate price paths using the selected OU or RW/drift fit."""
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("invalid_reference_price")
    if steps < 1 or simulations < 100:
        raise ValueError("invalid_simulation_dimensions")
    rng = np.random.default_rng(seed)
    variance = float(fit["innovation_variance"])
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("invalid_innovation_variance")
    residuals = _usable_innovation_residuals(fit)
    if residuals.size:
        # Circular moving-block bootstrap preserves empirical tails and short
        # runs of dependent shocks better than independent Gaussian draws.
        # It is still not a full conditional-volatility model.
        residuals = residuals - float(np.mean(residuals))
        residuals *= np.sqrt(variance / float(np.var(residuals)))
        block_length = min(8, max(2, int(round(np.sqrt(residuals.size)))))
        shocks = np.empty((simulations, steps), dtype=float)
        blocks = int(np.ceil(steps / block_length))
        starts = rng.integers(0, residuals.size, size=(simulations, blocks))
        for block in range(blocks):
            left = block * block_length
            width = min(block_length, steps - left)
            offsets = np.arange(width)
            indices = (starts[:, block, None] + offsets[None, :]) % residuals.size
            shocks[:, left:left + width] = residuals[indices]
    else:
        shocks = rng.normal(0.0, np.sqrt(variance), size=(simulations, steps))
    # Reuse the shock matrix as the output buffer. Each shock column is read
    # before it is overwritten with the resulting price level, so RNG order and
    # the path recurrence remain unchanged while one full matrix allocation is
    # eliminated. This is safe for both bootstrap and Gaussian innovations.
    paths = shocks
    previous = np.full(simulations, np.log(reference_price), dtype=float)
    model = fit.get("model")
    if model == "discrete_ou_ar1":
        intercept, phi = float(fit["intercept"]), float(fit["phi"])
        if not np.isfinite([intercept, phi]).all() or abs(phi) >= 1.5:
            raise ValueError("invalid_ou_simulation_parameters")
        for step in range(steps):
            previous = intercept + phi * previous + shocks[:, step]
            paths[:, step] = np.exp(previous)
    elif model in {"random_walk", "drift"}:
        drift = float(fit.get("drift_per_bar", 0.0))
        if not np.isfinite(drift):
            raise ValueError("invalid_drift_simulation_parameter")
        for step in range(steps):
            previous = previous + drift + shocks[:, step]
            paths[:, step] = np.exp(previous)
    else:
        raise ValueError("unsupported_adaptive_model")
    # Each column was exponentiated as it was produced, avoiding a second
    # simulations-by-steps allocation at peak memory.
    if not np.isfinite(paths).all() or (paths <= 0).any():
        raise ValueError("simulated_path_overflow")
    return paths


def _simulate_seasonal_ranges(
    candles: pd.DataFrame, fit: dict, timeframe: str, future_times: list,
    *, simulations: int, seed: Optional[int],
) -> tuple[Optional[np.ndarray], Optional[str], Optional[dict]]:
    """Opt-in H1 range model; failures preserve the established simulator."""
    if os.getenv("V6_VOL_MODEL", "").strip().lower() != "seasonal_garch":
        return None, None, None
    if timeframe != "H1":
        return None, "seasonal_garch_supports_h1_only", None
    if fit.get("model") != "random_walk":
        return None, "seasonal_garch_applies_to_random_walk_only", None
    try:
        from .seasonal_garch import simulate_seasonal_garch
        paths, diagnostics = simulate_seasonal_garch(
            candles, future_times, simulations=simulations, seed=seed,
            return_diagnostics=True,
        )
        if not np.isfinite(paths).all() or (paths <= 0).any():
            raise ValueError("simulated_path_invalid")
        return paths, None, diagnostics
    except Exception as exc:
        reason = _section_error(exc)
        logger.warning("seasonal GARCH unavailable, using default simulator: %s", reason)
        return None, f"seasonal_garch_failed:{reason}", None


class _GateFailure(ForecastModelError):
    def __init__(self, reason: str, **extra: Any):
        super().__init__(reason)
        self.extra = extra


def _json_safe(value: Any, counter: dict) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item, counter) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, counter) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), counter)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            counter["n"] += 1
            return None
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def _section_error(exc: BaseException) -> str:
    if isinstance(exc, ValueError):
        return (str(exc) or type(exc).__name__)[:240]
    return f"unexpected_error:{type(exc).__name__}"


def _timestamp_alignment(origin: pd.Timestamp, quality: dict) -> dict:
    reported = quality.get("last_candle_close_utc")
    try:
        stamp = pd.Timestamp(reported)
        stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
        difference = float((origin - stamp).total_seconds())
        return {
            "forecast_origin": origin.isoformat(), "last_candle_close_utc": stamp.isoformat(),
            "aligned": abs(difference) < 1.0, "difference_seconds": difference,
        }
    except (TypeError, ValueError):
        return {
            "forecast_origin": origin.isoformat(), "last_candle_close_utc": reported,
            "aligned": None, "difference_seconds": None,
        }




def _trade_barrier_distances(
    atr_pips: float, round_trip_cost_pips: float,
) -> tuple[float, float, float]:
    """Choose ATR-based barriers while accounting for costs in net reward/risk."""
    if (not np.isfinite([atr_pips, round_trip_cost_pips]).all()
            or atr_pips <= 0 or round_trip_cost_pips < 0):
        raise ForecastModelError("invalid_atr_or_round_trip_cost")
    stop_pips = float(np.clip(max(5.0, 0.8 * atr_pips), 5.0, 100.0))
    minimum_net_rr = 1.25
    target_for_net_rr = minimum_net_rr * (stop_pips + round_trip_cost_pips) + round_trip_cost_pips + 1e-9
    target_pips = float(np.clip(
        max(1.5 * stop_pips, 1.2 * atr_pips, target_for_net_rr), 7.5, 180.0,
    ))
    entry_buffer_pips = float(max(1.0, 0.15 * atr_pips))
    return stop_pips, target_pips, entry_buffer_pips

def _select_trade_signal(
    terminal_probability_up: float,
    recent_probability_up: Optional[float],
    plans: dict,
) -> tuple[str, Optional[dict], str]:
    """Select an experimental account-agnostic trade signal from path and barrier evidence.

    This enables the forecast decision layer; it does not submit broker orders.
    """
    if recent_probability_up is None:
        return "HOLD", None, "path_persistence_unavailable"
    rules = {
        "BUY": terminal_probability_up >= 0.55 and recent_probability_up >= 0.52,
        "SELL": terminal_probability_up <= 0.45 and recent_probability_up <= 0.48,
    }
    for direction in ("BUY", "SELL"):
        candidate = plans.get(direction)
        if not rules[direction]:
            continue
        if not isinstance(candidate, dict) or candidate.get("status") != "candidate":
            continue
        probability = float(candidate.get("probability_tp_before_sl", 0.0))
        reward_risk = float(candidate.get("net_reward_risk", 0.0))
        decision_rule = candidate.get("decision_rule") or {}
        minimum_probability = float(decision_rule.get("minimum_tp_before_sl_probability", 0.55))
        minimum_rr = float(decision_rule.get("minimum_net_reward_risk", 1.25))
        if probability >= minimum_probability and reward_risk >= minimum_rr:
            return direction, candidate, "trade_signal_enabled_experimental"
    return "HOLD", None, "directional_or_barrier_evidence_below_trade_threshold"

def _validate_factor_path(result: Any, expected_steps: int) -> None:
    combined = result.get("combined_factors_prediction") if isinstance(result, dict) else None
    path = combined.get("path") if isinstance(combined, dict) else None
    if not isinstance(path, list) or len(path) != expected_steps:
        raise ForecastModelError("combined_factor_path_missing_or_wrong_length")
    for row in path:
        price = row.get("median_price") if isinstance(row, dict) else None
        if (not isinstance(price, (int, float)) or isinstance(price, bool)
                or not math.isfinite(float(price)) or float(price) <= 0):
            raise ForecastModelError("combined_factor_path_contains_invalid_price")



CLOSED_FX_SESSION_STATUSES = frozenset({"closed_weekend", "closed_holiday"})
# A known FX closure can leave H1 candles untouched for a long weekend or a
# Friday full-day holiday. We allow a bounded research forecast from that last
# completed candle, but never turn a stale open-session feed into a forecast.
MAX_CLOSED_SESSION_FORECAST_AGE_SECONDS = 96.0 * 60.0 * 60.0


def _forecast_quality_gate(
    quality: dict[str, Any],
    completed_candle_count: int,
    *,
    minimum_candles: int = 300,
) -> tuple[bool, str]:
    """Allow forecasts on clean recent history when FX is officially closed.

    The normal ready/stale gate remains unchanged for an open session. The
    closed-session exception requires explicit weekend/holiday status, only
    expected closure-related reasons, sufficient history, no integrity or
    persisted-fallback flags, and a bounded last-candle age.
    """
    if quality.get("ready") is True and quality.get("stale") is not True:
        return True, "fresh_market_session"

    session_status = str(quality.get("market_session_status") or "")
    if session_status not in CLOSED_FX_SESSION_STATUSES:
        return False, "market_data_quality_gate_failed"

    reasons = {
        str(reason) for reason in (quality.get("reasons") or [])
        if reason is not None
    }
    expected_closure_reasons = {
        "candles_outside_fx_session_removed",
        "latest_completed_candle_is_stale",
        "fx_market_closed",
    }
    if (
        "fx_market_closed" not in reasons
        or not reasons.issubset(expected_closure_reasons)
    ):
        return False, "market_data_quality_gate_failed"

    if (
        quality.get("source_cache_fallback") is True
        or quality.get("history_window_complete") is False
    ):
        return False, "market_data_quality_gate_failed"

    try:
        duplicate_count = int(quality.get("duplicate_count") or 0)
        invalid_count = int(quality.get("invalid_count") or 0)
        reported_count = int(quality.get("candle_count") or 0)
        age_seconds = float(quality.get("age_seconds"))
    except (TypeError, ValueError, OverflowError):
        return False, "market_data_quality_gate_failed"

    if (
        duplicate_count != 0
        or invalid_count != 0
        or reported_count < minimum_candles
        or completed_candle_count < minimum_candles
        or not quality.get("last_candle_close_utc")
        or not math.isfinite(age_seconds)
        or age_seconds < 0.0
        or age_seconds > MAX_CLOSED_SESSION_FORECAST_AGE_SECONDS
    ):
        return False, "market_data_quality_gate_failed"

    if (
        quality.get("stale") is True
        and "latest_completed_candle_is_stale" not in reasons
    ):
        return False, "market_data_quality_gate_failed"

    return True, "closed_session_research_only"


@router.get("/v6/forecast-path")
def timestamped_forecast_path(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(72, ge=2, le=240),
    simulations: int = Query(5000, ge=500, le=20000),
    seed: Optional[int] = Query(None, description="Optional reproducibility seed for research"),
    round_trip_cost_pips: float = Query(1.2, ge=0, le=20),
    include_simulation_sample: bool = Query(False),
    simulation_sample_count: int = Query(20, ge=1, le=50),
):
    """Return the baseline distribution while isolating non-essential output sections."""
    tf = timeframe.strip().upper()
    if tf not in BAR_MINUTES:
        raise HTTPException(status_code=400, detail={
            "status": "bad_request", "reason": "Use M15, H1, H4 or D1", "trading_enabled": False,
        })
    request_started = perf_counter()
    _profile_stage("request_entered", request_started, timeframe=tf, horizon_bars=horizon_bars, simulations=simulations)
    timings: dict[str, float] = {}
    section_status: dict[str, dict] = {}
    stage = "fetch_and_gate"
    try:
        stage_started = perf_counter()
        candles, metadata = fetch_timeframe(tf, minimum_candles=300)
        frame = candles.sort_index()
        quality = metadata.get("quality") or {}
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise _GateFailure("market_timestamps_must_be_unique_and_chronological")
        quality_gate_allowed, quality_gate_reason = _forecast_quality_gate(
            quality, len(frame), minimum_candles=300,
        )
        if not quality_gate_allowed:
            raise _GateFailure(
                "market_data_quality_gate_failed",
                data_quality={key: quality.get(key) for key in (
                    "ready", "stale", "age_seconds", "last_candle_close_utc",
                    "reasons", "session_boundary", "market_session_status",
                    "candle_count", "duplicate_count", "invalid_count",
                    "source_cache_fallback", "history_window_complete",
                    "missing_interval_interpretation",
                )},
                source=metadata.get("source"),
            )
        reported_session_status = str(quality.get("market_session_status") or "")
        # Older quality payloads may omit this field. A ready, non-stale result
        # already implies an open session under the original DataQuality contract.
        market_session_open = (
            reported_session_status == "open"
            or (
                not reported_session_status
                and quality_gate_reason == "fresh_market_session"
            )
        )
        market_session_status = reported_session_status or (
            "open" if market_session_open else "unknown"
        )
        market_status = {
            "session_status": market_session_status,
            "is_open": market_session_open,
            "data_stale": bool(quality.get("stale")),
            "last_completed_candle": quality.get("last_candle_close_utc"),
            "forecast_basis": (
                "latest_completed_candle_during_expected_fx_closure"
                if quality_gate_reason == "closed_session_research_only"
                else "latest_completed_candle"
            ),
            "research_forecast_only": not market_session_open,
            "trading_enabled": market_session_open,
            "message": (
                "FX market is closed. This research forecast uses the last completed candle; "
                "the candle is stale because normal FX trading is paused. Trade signals remain disabled "
                "until the market reopens and fresh data passes the quality gate."
                if not market_session_open else
                "FX market is open. Forecast inputs passed the normal freshness and quality gate."
            ),
        }
        prices = frame["close"].to_numpy(dtype=float)
        prices = prices[np.isfinite(prices) & (prices > 0)]
        if len(prices) < 120:
            raise _GateFailure("insufficient_valid_completed_closes", valid_closes=int(len(prices)))
        reference = float(prices[-1])
        timings["fetch_and_gate"] = round((perf_counter() - stage_started) * 1000.0, 1)

        stage = "fit_and_simulate"
        with HEAVY.reserve("forecast-path", estimate_forecast_path_mb(simulations, horizon_bars)):
            stage_started = perf_counter()
            fit = fit_adaptive(prices)
            _profile_stage("adaptive_fit_complete", stage_started, model=fit.get("model"))
            simulation_started = perf_counter()
            origin = completed_bar_close_time(frame.index[-1], tf)
            future_times = future_bar_close_times(frame.index[-1], tf, horizon_bars)
            paths, range_model_note, seasonal_diagnostics = _simulate_seasonal_ranges(
                frame, fit, tf, future_times, simulations=simulations, seed=seed,
            )
            seasonal_ranges = paths is not None
            if paths is None:
                paths = simulate_adaptive_paths(
                    fit, reference_price=reference, steps=horizon_bars,
                    simulations=simulations, seed=seed,
                )
            _profile_stage("close_path_simulation_complete", simulation_started, path_shape=list(paths.shape), path_bytes=int(paths.nbytes))
            summary_started = perf_counter()
            summary = summarise_simulated_paths(
                paths, timestamps=future_times, reference_price=reference,
            )
            simulation_path_sample = None
            if include_simulation_sample:
                sample_indices=np.linspace(
                    0,paths.shape[0]-1,min(simulation_sample_count,paths.shape[0]),dtype=int
                )
                simulation_path_sample=[
                    {
                        "simulation_index":int(index),
                        "path":[
                            {"timestamp":stamp.isoformat(),"price":float(price)}
                            for stamp,price in zip(future_times,paths[index])
                        ],
                    }
                    for index in sample_indices
                ]
            _profile_stage("distribution_summary_complete", summary_started, summary_rows=len(summary["path"]))
            timings["fit_simulate_and_summarise"] = round((perf_counter() - stage_started) * 1000.0, 1)

            stage = "technical_context"
            stage_started = perf_counter()
            technical = None
            try:
                technical = build_technical_context(frame)
                section_status["technical_context"] = {"status": "available"}
            except Exception as exc:
                section_status["technical_context"] = {
                    "status": "unavailable", "reason": _section_error(exc), "error_type": type(exc).__name__,
                }
                logger.warning("forecast-path technical context unavailable: %s", _section_error(exc))
            timings["technical_context"] = round((perf_counter() - stage_started) * 1000.0, 1)

            stage = "factor_scenarios"
            stage_started = perf_counter()
            factor_scenarios = None
            try:
                if technical is None:
                    raise ForecastModelError("technical_context_unavailable")
                factor_scenarios = build_factor_scenarios(
                    frame, fit, summary["path"], reference, technical=technical,
                )
                _validate_factor_path(factor_scenarios, horizon_bars)
                section_status["factor_scenarios"] = {"status": "available"}
            except Exception as exc:
                section_status["factor_scenarios"] = {
                    "status": "unavailable", "reason": _section_error(exc), "error_type": type(exc).__name__,
                }
                logger.warning("forecast-path factor scenarios unavailable: %s", _section_error(exc))
            _profile_stage("factor_scenarios_complete", stage_started, scenario_count=len((factor_scenarios or {}).get("factor_scenarios", [])))
            timings["factor_scenarios"] = round((perf_counter() - stage_started) * 1000.0, 1)

            stage = "path_dynamics"
            stage_started = perf_counter()
            try:
                rows = summary["path"]
                for step, row in enumerate(rows):
                    previous = reference if step == 0 else paths[:, step - 1]
                    changes = paths[:, step] - previous
                    row["probability_next_bar_up"] = float(np.mean(changes > 0))
                    row["probability_next_bar_down"] = float(np.mean(changes < 0))
                    row["median_step_change_pips"] = float(np.median(changes) * 10000.0)
                    row["path_dispersion_pips_90"] = float(
                        (np.quantile(paths[:, step], 0.95) - np.quantile(paths[:, step], 0.05)) * 10000.0
                    )
                terminal = rows[-1]
                recent_rows = rows[-max(2, int(np.ceil(horizon_bars * 0.25))):]
                recent_up = float(np.mean([row["probability_next_bar_up"] for row in recent_rows]))
                midpoint = max(1, horizon_bars // 2)
                first_leg = paths[:, midpoint - 1] - reference
                second_leg = paths[:, -1] - paths[:, midpoint - 1]
                non_flat = (np.abs(first_leg) > 1e-12) & (np.abs(second_leg) > 1e-12)
                reversal = float(np.mean(first_leg[non_flat] * second_leg[non_flat] < 0)) if non_flat.any() else None
                path_dynamics = {
                    "terminal_median_change_pips": float((terminal["median_price"] - reference) * 10000.0),
                    "terminal_probability_up": terminal["probability_up"],
                    "average_probability_next_bar_up": float(np.mean([row["probability_next_bar_up"] for row in rows])),
                    "recent_probability_next_bar_up": recent_up,
                    "probability_half_path_reversal": reversal,
                    "trade_direction_persistence_gate": {"buy_minimum": 0.52, "sell_maximum": 0.48},
                    "interpretation": "conditional simulation path statistics; not calibrated live-market probabilities",
                }
                section_status["path_dynamics"] = {"status": "available"}
            except Exception as exc:
                recent_up = None
                path_dynamics = None
                section_status["path_dynamics"] = {
                    "status": "unavailable", "reason": _section_error(exc), "error_type": type(exc).__name__,
                }
            timings["path_dynamics"] = round((perf_counter() - stage_started) * 1000.0, 1)

            stage = "trade_plan"
            stage_started = perf_counter()
            trade_data = None
            if not market_session_open:
                # Do not derive entry/stop/target proposals from a stale closed-session quote.
                section_status["trade_plan"] = {
                    "status": "blocked", "reason": "fx_market_closed",
                }
            else:
                try:
                    if technical is None:
                        raise ForecastModelError("technical_context_unavailable")
                    atr_pips = float(technical["volatility"]["atr_14_pips"])
                    if not math.isfinite(atr_pips) or atr_pips <= 0:
                        raise ForecastModelError("atr_not_estimable")
                    stop_pips, target_pips, entry_buffer_pips = _trade_barrier_distances(
                        atr_pips, round_trip_cost_pips,
                    )
                    entry_zone = [
                        float(reference - entry_buffer_pips / 10000.0),
                        float(reference + entry_buffer_pips / 10000.0),
                    ]
                    high_paths, low_paths = simulate_ohlc_excursions(
                        paths, frame, reference_price=reference, seed=seed,
                    )
                    plans = {}
                    for direction in ("BUY", "SELL"):
                        plans[direction] = derive_trade_plan(
                            paths, timestamps=future_times, reference_price=reference,
                            direction=direction, entry_price=reference,
                            stop_pips=stop_pips, target_pips=target_pips,
                            round_trip_cost_pips=round_trip_cost_pips,
                            minimum_tp_before_sl_probability=DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY,
                            minimum_net_reward_risk=1.25,
                            high_paths=high_paths, low_paths=low_paths,
                        )
                    for step, row in enumerate(summary["path"]):
                        row.update({
                            "median_high_price": float(np.median(high_paths[:, step])),
                            "median_low_price": float(np.median(low_paths[:, step])),
                            "high_price_90": float(np.quantile(high_paths[:, step], 0.90)),
                            "low_price_10": float(np.quantile(low_paths[:, step], 0.10)),
                        })
                    trade_data = {
                        "plans": plans, "entry_zone": entry_zone,
                        "entry_buffer_pips": entry_buffer_pips,
                        "stop_pips": stop_pips, "target_pips": target_pips,
                    }
                    section_status["trade_plan"] = {"status": "available"}
                except Exception as exc:
                    section_status["trade_plan"] = {
                        "status": "unavailable", "reason": _section_error(exc), "error_type": type(exc).__name__,
                    }
                    logger.warning("forecast-path trade plan unavailable: %s", _section_error(exc))
            _profile_stage("trade_plan_and_ohlc_complete", stage_started, close_path_bytes=int(paths.nbytes), high_path_bytes=int(high_paths.nbytes) if trade_data else 0, low_path_bytes=int(low_paths.nbytes) if trade_data else 0)
            timings["trade_plan"] = round((perf_counter() - stage_started) * 1000.0, 1)

            terminal = summary["path"][-1]
            plans = trade_data["plans"] if trade_data else {}
            if market_session_open:
                signal, selected_candidate, signal_reason = _select_trade_signal(
                    float(terminal["probability_up"]), recent_up, plans,
                )
                signal_gate_status = "trade_signal_enabled_experimental"
            else:
                signal, selected_candidate = "HOLD", None
                signal_reason = "fx_market_closed"
                signal_gate_status = "market_closed_blocked"
            candidate_diagnostics = {}
            for direction, candidate in plans.items():
                rule = candidate["decision_rule"]
                rejected = []
                if candidate["probability_tp_before_sl"] < rule["minimum_tp_before_sl_probability"]:
                    rejected.append("tp_probability_below_threshold")
                if candidate["net_reward_risk"] < rule["minimum_net_reward_risk"]:
                    rejected.append("net_reward_risk_below_threshold")
                if candidate["target_distance_pips"] - candidate["round_trip_cost_assumption_pips"] <= 0:
                    rejected.append("net_reward_non_positive")
                candidate_diagnostics[direction] = {
                    "status": candidate["status"], "rejection_reasons": rejected,
                    "directional_gate_passed": bool(
                        (direction == "BUY" and terminal["probability_up"] >= 0.55
                         and recent_up is not None and recent_up >= 0.52)
                        or (direction == "SELL" and terminal["probability_up"] <= 0.45
                            and recent_up is not None and recent_up <= 0.48)
                    ),
                }
            decision_diagnostics = {
                "terminal_probability_up": float(terminal["probability_up"]),
                "recent_probability_next_bar_up": recent_up,
                "terminal_buy_gate_passed": bool(terminal["probability_up"] >= 0.55),
                "terminal_sell_gate_passed": bool(terminal["probability_up"] <= 0.45),
                "persistence_buy_gate_passed": None if recent_up is None else bool(recent_up >= 0.52),
                "persistence_sell_gate_passed": None if recent_up is None else bool(recent_up <= 0.48),
                "candidate_diagnostics": candidate_diagnostics,
                "selected_direction": signal if signal in {"BUY", "SELL"} else None,
                "market_session_open": market_session_open,
                "market_session_gate_passed": market_session_open,
                "calibration_gate_passed": False,
                "calibration_gate_required_for_trade_signal": False,
                "signal_gate_status": signal_gate_status,
                "signal_block_reason": None if signal in {"BUY", "SELL"} else signal_reason,
                "execution_enabled": False,
                "execution_mode": "manual_only",
            }
            if not market_session_open:
                trade_plan = {
                    "signal": "HOLD", "status": "blocked_market_closed",
                    "availability": "blocked", "reason": "fx_market_closed",
                    "signal_gate_status": "market_closed_blocked",
                    "signal_block_reason": "fx_market_closed",
                    "selected": None, "candidates": {},
                    "execution_enabled": False, "execution_mode": "disabled",
                }
            elif trade_data:
                trade_plan = {
                    "signal": signal,
                    "status": "trade_signal" if signal in {"BUY", "SELL"} else (
                        "provisional_research_candidate" if any(
                            item["status"] == "candidate" for item in plans.values()
                        ) else "no_trade"
                    ),
                    "availability": "available", "signal_gate_status": signal_gate_status,
                    "signal_block_reason": None if signal in {"BUY", "SELL"} else signal_reason,
                    "selected": selected_candidate, "candidates": plans,
                    "entry_zone_reference": trade_data["entry_zone"],
                    "entry_zone_half_width_pips": trade_data["entry_buffer_pips"],
                    "entry_note": "Manual trade reference only; verify your broker bid/ask, spread and slippage before placing an order. The app does not execute orders.",
                    "barrier_basis": "completed_candle_ATR_14",
                    "stop_distance_pips": trade_data["stop_pips"],
                    "target_distance_pips": trade_data["target_pips"],
                    "first_touch_method": "empirical_atr_normalised_simulated_ohlc_ranges",
                    "intrabar_sequence": "same_candle_double_touches_are_ambiguous_and_not_counted_as_tp_first",
                    "execution_enabled": False,
                    "execution_mode": "manual_only",
                }
            else:
                trade_plan = {
                    "signal": "HOLD", "status": "unavailable", "availability": "unavailable",
                    "reason": section_status["trade_plan"]["reason"],
                    "signal_gate_status": signal_gate_status,
                    "signal_block_reason": "trade_plan_unavailable",
                    "selected": None, "candidates": {}, "execution_enabled": False,
                }

            if factor_scenarios is None:
                reason = section_status["factor_scenarios"]["reason"]
                factor_scenarios_out = {
                    "status": "unavailable", "reason": reason,
                    "combined_factors_prediction": None, "factor_scenarios": [],
                    "factor_contributions": None,
                    "validation_status": "not_yet_walk_forward_validated",
                    "notes": [
                        "Factor scenarios unavailable; baseline forecast_path is unaffected.",
                        "Do not present baseline forecast_path as factor-combined.",
                    ],
                }
                factor_status = {
                    "available": False, "status": "unavailable", "reason": reason,
                    "location": "factor_scenarios.combined_factors_prediction.path",
                    "validated": False, "calibration": None, "macro_weight": None,
                    "degraded_inputs": [], "is_fallback": False,
                    "note": "forecast_path is the baseline model only.",
                }
            else:
                factor_scenarios_out = factor_scenarios
                contributions = factor_scenarios.get("factor_contributions") or {}
                integrity = contributions.get("input_integrity") or {}
                degraded = (
                    list(integrity.get("non_finite_indicator_inputs", []))
                    + list(integrity.get("missing_indicator_inputs", []))
                )
                factor_status = {
                    "available": True,
                    "status": "available_degraded_inputs" if degraded else "available_unvalidated",
                    "reason": None,
                    "location": "factor_scenarios.combined_factors_prediction.path",
                    "validated": False,
                    "calibration": (factor_scenarios.get("combined_factors_prediction") or {}).get("calibration"),
                    "macro_weight": contributions.get("macro_weight"),
                    "degraded_inputs": degraded,
                    "is_fallback": False,
                    "note": "Research estimate; not walk-forward validated; macro weight is zero by design.",
                }

            unavailable = [
                key for key, value in section_status.items()
                if value["status"] == "unavailable"
            ]
            blocked_sections = [
                key for key, value in section_status.items()
                if value["status"] == "blocked"
            ]
            counter = {"n": 0}
            timings["total"] = round((perf_counter() - request_started) * 1000.0, 1)
            response = {
                "status": "success", "symbol": "EUR/USD", "timeframe": tf,
                "forecast_origin": origin.isoformat(), "reference_price": reference,
                "reference_basis": "latest_completed_research_feed_close_not_broker_executable_quote",
                "selected_model": fit["model"],
                "model_selection_reason": fit.get("selection_reason"),
                "fit_diagnostics": fit.get("diagnostics"),
                "forecast_path": summary["path"],
                "simulation_path_sample": simulation_path_sample,
                "simulation_path_sample_metadata": {
                    "included": bool(include_simulation_sample),
                    "sample_count": len(simulation_path_sample) if simulation_path_sample is not None else 0,
                    "total_simulations": int(paths.shape[0]),
                    "sampling_method": "evenly_spaced_simulation_indices" if include_simulation_sample else None,
                    "note": "Illustrative path sample, not a substitute for the full empirical distribution or independent forecast paths.",
                },
                "factor_scenarios": factor_scenarios_out,
                "factor_forecast_status": factor_status,
                "terminal_directional_probability": {
                    "up": terminal["probability_up"], "down": terminal["probability_down"],
                },
                "path_dynamics": path_dynamics,
                "technical_context": technical,
                "decision_diagnostics": decision_diagnostics,
                "trade_plan": trade_plan,
                "market_status": market_status,
                "section_status": section_status,
                "unavailable_sections": unavailable,
                "blocked_sections": blocked_sections,
                "completeness": "partial" if unavailable else "complete",
                "degraded": bool(unavailable), "stage_timings_ms": timings,
                "runtime_diagnostics": {
                    "stage_timings_ms": timings, "total_ms": timings["total"],
                    "heavy_work": HEAVY.snapshot(),
                },
                "simulation": {
                    "count": simulations, "seed": seed,
                    "method": (
                        "seasonal_garch11_filtered_historical_simulation_zero_drift"
                        if seasonal_ranges
                        else "conditional_adaptive_model_with_moving_block_bootstrap_innovations"
                        if _usable_innovation_residuals(fit).size
                        else "conditional_adaptive_model_with_gaussian_innovations"
                    ),
                    "range_model_note": range_model_note,
                    "range_model_diagnostics": seasonal_diagnostics,
                    "limitations": [
                        "Seasonal GARCH changes conditional range width, not directional drift; UTC hour buckets do not model DST session shifts."
                        if seasonal_ranges
                        else "Moving-block bootstrap is not a fitted GARCH or stochastic-volatility model.",
                        "Future candle ranges are empirical ATR-normalised wick excursions, not tick paths.",
                        "Indicators are descriptive research inputs, not independently calibrated probabilities.",
                    ],
                },
                "calibration_status": "unverified_until_chronological_walk_forward_path_and_first_touch_scoring",
                "future_ohlc_method": "paired_empirical_upper_lower_wick_excursions_scaled_by_latest_completed_atr",
                "data": {
                    "source": metadata.get("source"), "quality": quality,
                    "last_completed_candle": quality.get("last_candle_close_utc"),
                    "limitations": metadata.get("limitations", []), "cache": metadata.get("cache"),
                },
                "trading_enabled": market_session_open,
                "signal_mode": (
                    "experimental_account_agnostic_manual_decision"
                    if market_session_open else "disabled_market_closed"
                ),
                "execution_enabled": False,
                "execution_mode": "manual_only" if market_session_open else "disabled",
            }
            response = _json_safe(response, counter)
            response["data_integrity"] = {
                "non_finite_values_nulled": counter["n"],
                "timestamp_alignment": _timestamp_alignment(origin, quality),
            }
            _profile_stage("response_payload_built", request_started, response_top_level_keys=len(response), response_path_rows=len(response.get("forecast_path", [])), response_factor_scenarios=len((response.get("factor_scenarios") or {}).get("factor_scenarios", [])))
            return response
    except HeavyGateRejected as rejection:
        raise HTTPException(
            status_code=rejection.status_code, detail=rejection.payload,
            headers={"Retry-After": str(rejection.retry_after)},
        ) from rejection
    except HTTPException:
        raise
    except ForecastModelError as exc:
        detail = {
            "status": "forecast_unavailable", "reason": str(exc)[:240],
            "stage": stage, "forecast_available": False, "trading_enabled": False,
        }
        detail.update(getattr(exc, "extra", {}))
        raise HTTPException(status_code=422, detail=detail) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "forecast_unavailable", "reason": str(exc)[:240],
            "stage": stage, "forecast_available": False, "trading_enabled": False,
        }) from exc
    except Exception as exc:
        logger.exception("Timestamped forecast path failed at stage %s", stage)
        raise HTTPException(status_code=502, detail={
            "status": "forecast_error", "reason": f"forecast_path_failure:{type(exc).__name__}",
            "stage": stage, "forecast_available": False, "trading_enabled": False,
        }) from exc




@router.get("/v6/walk-forward-model-validation")
def get_walk_forward_model_validation(
    timeframe: str = Query("H1"),
    minimum_training_candles: int = Query(300, ge=120, le=5000),
    max_origins: int = Query(100, ge=1, le=1000),
):
    """Compare OU, zero-drift random walk and drift on identical historical origins."""
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise HTTPException(status_code=422, detail="unsupported_timeframe")
    try:
        # Request enough history for the configured minimum plus a useful
        # evaluation tail. The provider may return more than this minimum.
        candles, metadata = fetch_timeframe(
            tf,
            minimum_candles=minimum_training_candles + 100,
        )
        quality = metadata.get("quality", {})
        if quality.get("ready") is False or quality.get("stale") is True:
            raise ForecastModelError("market_data_quality_gate_failed")
        from .walk_forward import walk_forward_validation

        result = walk_forward_validation(
            candles,
            tf,
            min_train=minimum_training_candles,
            max_origins=max_origins,
        )
        result["data"] = {
            "source": metadata.get("source"),
            "quality": quality,
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "limitations": metadata.get("limitations", []),
        }
        result["comparison_policy"] = {
            "models": ["random_walk", "drift", "ou"],
            "paired_ou_comparison": "OU and random walk are compared on identical successful OU origins; OU availability is reported separately.",
            "winner_selection": "none; compare MAE, RMSE, bias, Brier/log loss, interval coverage and width together.",
        }
        result["trading_enabled"] = False
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "model_validation_unavailable",
            "reason": str(exc),
            "trading_enabled": False,
        }) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Walk-forward model comparison failed")
        raise HTTPException(
            status_code=502,
            detail=f"Walk-forward model validation failure: {type(exc).__name__}",
        ) from exc




@router.get("/v6/walk-forward-tar-validation")
def get_walk_forward_tar_validation(
    timeframe: str = Query("H1"),
    horizon_bars: int = Query(72, ge=1, le=168),
    minimum_training_candles: int = Query(600, ge=300, le=5000),
    max_origins: int = Query(20, ge=8, le=40),
    origin_step_bars: int = Query(24, ge=1, le=168),
    simulation_count: int = Query(20000, ge=1000, le=500000),
    bootstrap_replicates: int = Query(2000, ge=500, le=20000),
    seed: int = Query(2026, ge=0, le=2147483647),
):
    """Run opt-in TAR/SETAR vs RW/MSM/ARIMA chronological research validation."""
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise HTTPException(status_code=422, detail="unsupported_timeframe")
    required = minimum_training_candles + (max_origins - 1) * origin_step_bars + horizon_bars
    if required > 5000:
        raise HTTPException(
            status_code=422,
            detail={
                "reason": "requested_validation_window_exceeds_provider_history_limit",
                "required_candles": required,
                "provider_history_limit": 5000,
            },
        )
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=required)
        quality = metadata.get("quality", {})
        if quality.get("ready") is False or quality.get("stale") is True:
            raise ForecastModelError("market_data_quality_gate_failed")
        from .walk_forward import walk_forward_tar_validation

        result = walk_forward_tar_validation(
            candles,
            tf,
            horizons=[horizon_bars],
            min_train=minimum_training_candles,
            max_origins=max_origins,
            origin_step_bars=origin_step_bars,
            random_seed=seed,
            simulation_count=simulation_count,
            bootstrap_replicates=bootstrap_replicates,
        )
        result["data"] = {
            "source": metadata.get("source"),
            "quality": quality,
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "limitations": metadata.get("limitations", []),
        }
        result["comparison_policy"] = {
            "models": ["tar_setar", "random_walk", "msm", "arima"],
            "same_origin_policy": "All models receive the same training prefix and are evaluated against the same future close; failed fits remain excluded only from that model and paired comparisons use common successful origins.",
            "origin_spacing": "Configurable; overlapping target windows are handled with a moving-block bootstrap whose minimum block length covers the overlap factor.",
            "winner_selection": "None. This endpoint reports evidence and does not promote models.",
        }
        result["trading_enabled"] = False
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "model_validation_unavailable",
            "reason": str(exc),
            "trading_enabled": False,
        }) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("TAR/SETAR walk-forward validation failed")
        raise HTTPException(
            status_code=502,
            detail=f"TAR/SETAR walk-forward validation failure: {type(exc).__name__}",
        ) from exc


@router.get("/v6/walk-forward-path-backtest")
def get_walk_forward_path_backtest(
    timeframe: str = Query("H1"),
    horizon_bars: int = Query(24, ge=1, le=168),
    simulations: int = Query(500, ge=100, le=5000),
    stride_bars: Optional[int] = Query(None, ge=1, le=1000),
    minimum_training_candles: int = Query(240, ge=120, le=2000),
    max_origins: int = Query(20, ge=1, le=100),
    round_trip_cost_pips: float = Query(1.2, ge=0, le=20),
    include_archive: bool = Query(False),
):
    """Run a point-in-time historical path and OHLC trade-plan evaluation."""
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise HTTPException(status_code=422, detail="unsupported_timeframe")
    try:
        candles, metadata = fetch_timeframe(
            tf,
            minimum_candles=minimum_training_candles + horizon_bars + 1,
        )
        quality = metadata.get("quality", {})
        if quality.get("ready") is False or quality.get("stale") is True:
            raise ForecastModelError("market_data_quality_gate_failed")
        # Lazy import avoids a module cycle: the walk-forward generator reuses
        # the path simulator from this module after the router is initialised.
        from .walk_forward import generate_timestamped_path_archive

        result = generate_timestamped_path_archive(
            candles,
            tf,
            horizon_bars=horizon_bars,
            simulations=simulations,
            stride_bars=stride_bars,
            minimum_training_candles=minimum_training_candles,
            max_origins=max_origins,
            round_trip_cost_pips=round_trip_cost_pips,
        )
        if not include_archive:
            result["archive_omitted"] = True
            result.pop("archive", None)
        result["data"] = {
            "source": metadata.get("source"),
            "quality": quality,
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "limitations": metadata.get("limitations", []),
        }
        result["trading_enabled"] = False
        return result
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "backtest_unavailable",
            "reason": str(exc),
            "trading_enabled": False,
        }) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Timestamped walk-forward path backtest failed")
        raise HTTPException(
            status_code=502,
            detail=f"Walk-forward backtest failure: {type(exc).__name__}",
        ) from exc