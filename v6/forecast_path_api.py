"""Timestamped EUR/USD path endpoint for the V6 research API.

Uses the existing adaptive model fit, then simulates conditional paths. It is
research output only: no broker executable quote, calibration certification,
position sizing or order execution is implied.
"""
from __future__ import annotations

import logging
from datetime import datetime, time, timedelta
from typing import Any, Optional
from time import perf_counter

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo
from fastapi import APIRouter, HTTPException, Query

from .market_data import fetch_timeframe
from .probabilistic_forecast import BAR_MINUTES, ForecastModelError, fit_adaptive
from .forecast_products import (
    derive_trade_plan,
    simulate_ohlc_excursions,
    summarise_simulated_paths,
)
from .technical_context import build_technical_context
from .scenario_forecasts import build_factor_scenarios

logger = logging.getLogger("eurusd_v6.forecast_path")
router = APIRouter()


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
    log_paths = np.empty((simulations, steps), dtype=float)
    previous = np.full(simulations, np.log(reference_price), dtype=float)
    model = fit.get("model")
    if model == "discrete_ou_ar1":
        intercept, phi = float(fit["intercept"]), float(fit["phi"])
        if not np.isfinite([intercept, phi]).all() or abs(phi) >= 1.5:
            raise ValueError("invalid_ou_simulation_parameters")
        for step in range(steps):
            previous = intercept + phi * previous + shocks[:, step]
            log_paths[:, step] = previous
    elif model in {"random_walk", "drift"}:
        drift = float(fit.get("drift_per_bar", 0.0))
        if not np.isfinite(drift):
            raise ValueError("invalid_drift_simulation_parameter")
        for step in range(steps):
            previous = previous + drift + shocks[:, step]
            log_paths[:, step] = previous
    else:
        raise ValueError("unsupported_adaptive_model")
    with np.errstate(over="raise", invalid="raise"):
        paths = np.exp(log_paths)
    if not np.isfinite(paths).all() or (paths <= 0).any():
        raise ValueError("simulated_path_overflow")
    return paths


@router.get("/v6/forecast-path")
def timestamped_forecast_path(
    timeframe: str = Query("H1", description="M15, H1, H4 or D1"),
    horizon_bars: int = Query(72, ge=2, le=240),
    simulations: int = Query(5000, ge=500, le=20000),
    seed: Optional[int] = Query(None, description="Optional reproducibility seed for research"),
    round_trip_cost_pips: float = Query(1.2, ge=0, le=20),
):
    """Return timestamped median path, empirical bands and conditional trade plan."""
    tf = timeframe.strip().upper()
    if tf not in BAR_MINUTES:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1")
    runtime_started = perf_counter()
    runtime_stages_ms: dict[str, float] = {}
    try:
        stage_started = perf_counter()
        candles, metadata = fetch_timeframe(tf, minimum_candles=300)
        runtime_stages_ms["market_data_fetch_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        frame = candles.sort_index()
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            raise ForecastModelError("market_timestamps_must_be_unique_and_chronological")
        quality = (metadata.get("quality") or {})
        if quality.get("ready") is False or quality.get("stale") is True:
            raise ForecastModelError("market_data_quality_gate_failed")
        prices = frame["close"].to_numpy(dtype=float)
        prices = prices[np.isfinite(prices) & (prices > 0)]
        if len(prices) < 120:
            raise ForecastModelError("insufficient_valid_completed_closes")
        reference = float(prices[-1])
        stage_started = perf_counter()
        fit = fit_adaptive(prices)
        runtime_stages_ms["model_fit_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        stage_started = perf_counter()
        paths = simulate_adaptive_paths(
            fit, reference_price=reference, steps=horizon_bars,
            simulations=simulations, seed=seed,
        )
        runtime_stages_ms["path_simulation_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        origin = completed_bar_close_time(frame.index[-1], tf)
        future_times = future_bar_close_times(frame.index[-1], tf, horizon_bars)
        stage_started = perf_counter()
        summary = summarise_simulated_paths(
            paths, timestamps=future_times, reference_price=reference,
        )
        runtime_stages_ms["path_summary_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        stage_started = perf_counter()
        factor_scenarios = build_factor_scenarios(
            frame, fit, summary["path"], reference,
        )
        runtime_stages_ms["factor_scenarios_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        # Add path-local momentum separately from probability relative to the
        # origin. These are empirical model-conditional frequencies, not
        # calibrated real-world probabilities.
        stage_started = perf_counter()
        previous_prices = np.column_stack((np.full(simulations, reference), paths[:, :-1]))
        step_changes = paths - previous_prices
        step_probability_up = np.mean(step_changes > 0, axis=0)
        step_probability_down = np.mean(step_changes < 0, axis=0)
        step_medians = np.median(step_changes, axis=0)
        path_quantiles = np.quantile(paths, [0.05, 0.95], axis=0)
        path_dispersion = (path_quantiles[1] - path_quantiles[0]) * 10000.0
        for step, row in enumerate(summary["path"]):
            row["probability_next_bar_up"] = float(step_probability_up[step])
            row["probability_next_bar_down"] = float(step_probability_down[step])
            row["median_step_change_pips"] = float(step_medians[step] * 10000.0)
            row["path_dispersion_pips_90"] = float(path_dispersion[step])
        runtime_stages_ms["path_dynamics_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)

        stage_started = perf_counter()
        technical = build_technical_context(frame)
        runtime_stages_ms["technical_context_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        # Use completed-candle ATR for barriers. This is more interpretable than
        # multiplying one-bar innovation sigma by the entire forecast horizon.
        atr_pips = float(technical["volatility"]["atr_14_pips"])
        stop_pips = float(np.clip(max(5.0, 0.8 * atr_pips), 5.0, 100.0))
        target_pips = float(np.clip(max(1.5 * stop_pips, 1.2 * atr_pips), 7.5, 180.0))
        entry_buffer_pips = float(max(1.0, 0.15 * atr_pips))
        entry_zone = [
            float(reference - entry_buffer_pips / 10000.0),
            float(reference + entry_buffer_pips / 10000.0),
        ]
        stage_started = perf_counter()
        high_paths, low_paths = simulate_ohlc_excursions(
            paths, frame, reference_price=reference, seed=seed,
        )
        runtime_stages_ms["ohlc_excursion_simulation_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        for step, row in enumerate(summary["path"]):
            row["median_high_price"] = float(np.median(high_paths[:, step]))
            row["median_low_price"] = float(np.median(low_paths[:, step]))
            row["high_price_90"] = float(np.quantile(high_paths[:, step], 0.90))
            row["low_price_10"] = float(np.quantile(low_paths[:, step], 0.10))
        plans = {}
        stage_started = perf_counter()
        for direction in ("BUY", "SELL"):
            plans[direction] = derive_trade_plan(
                paths, timestamps=future_times, reference_price=reference,
                direction=direction, entry_price=reference,
                stop_pips=stop_pips, target_pips=target_pips,
                round_trip_cost_pips=round_trip_cost_pips,
                minimum_tp_before_sl_probability=0.60,
                minimum_net_reward_risk=1.25,
                high_paths=high_paths, low_paths=low_paths,
            )
        runtime_stages_ms["trade_plan_first_touch_ms"] = round((perf_counter() - stage_started) * 1000.0, 3)
        terminal = summary["path"][-1]
        recent_window = summary["path"][-max(2, int(np.ceil(horizon_bars * 0.25))):]
        recent_up_persistence = float(np.mean([row["probability_next_bar_up"] for row in recent_window]))
        midpoint = max(1, horizon_bars // 2)
        first_leg = paths[:, midpoint - 1] - reference
        second_leg = paths[:, -1] - paths[:, midpoint - 1]
        non_flat = (np.abs(first_leg) > 1e-12) & (np.abs(second_leg) > 1e-12)
        path_reversal_probability = (
            float(np.mean(first_leg[non_flat] * second_leg[non_flat] < 0))
            if non_flat.any() else None
        )
        # Hard fail-closed gate: this endpoint's probabilities and first-touch
        # estimates are explicitly uncalibrated. A candidate may be displayed for
        # research, but it must not become a directional call until chronological
        # walk-forward path and first-touch calibration has been certified.
        calibration_gate_passed = False
        selected = None
        signal = "HOLD"
        signal_gate_status = "blocked_until_out_of_sample_calibration"
        candidate_diagnostics = {}
        for candidate_direction, candidate in plans.items():
            rule = candidate["decision_rule"]
            rejection_reasons = []
            if candidate["probability_tp_before_sl"] < rule["minimum_tp_before_sl_probability"]:
                rejection_reasons.append("tp_probability_below_threshold")
            if candidate["net_reward_risk"] < rule["minimum_net_reward_risk"]:
                rejection_reasons.append("net_reward_risk_below_threshold")
            if candidate["target_distance_pips"] - candidate["round_trip_cost_assumption_pips"] <= 0:
                rejection_reasons.append("net_reward_non_positive")
            candidate_diagnostics[candidate_direction] = {
                "status": candidate["status"],
                "rejection_reasons": rejection_reasons,
            }
        decision_diagnostics = {
            "terminal_probability_up": float(terminal["probability_up"]),
            "recent_probability_next_bar_up": recent_up_persistence,
            "terminal_buy_gate_passed": bool(terminal["probability_up"] >= 0.55),
            "terminal_sell_gate_passed": bool(terminal["probability_up"] <= 0.45),
            "persistence_buy_gate_passed": bool(recent_up_persistence >= 0.52),
            "persistence_sell_gate_passed": bool(recent_up_persistence <= 0.48),
            "candidate_diagnostics": candidate_diagnostics,
            "selected_direction": selected["direction"] if selected else None,
            "calibration_gate_passed": calibration_gate_passed,
            "signal_gate_status": signal_gate_status,
            "signal_block_reason": "uncalibrated_simulation_probabilities_and_first_touch_estimates",
        }
        return {
            "status": "success",
            "runtime_diagnostics": {
                "stage_timings_ms": runtime_stages_ms,
                "total_ms": round((perf_counter() - runtime_started) * 1000.0, 3),
            },
            "symbol": "EUR/USD",
            "timeframe": tf,
            "forecast_origin": origin.isoformat(),
            "reference_price": reference,
            "reference_basis": "latest_completed_research_feed_close_not_broker_executable_quote",
            "selected_model": fit["model"],
            "model_selection_reason": fit.get("selection_reason"),
            "fit_diagnostics": fit.get("diagnostics"),
            "forecast_path": summary["path"],
            "factor_scenarios": factor_scenarios,
            "terminal_directional_probability": {
                "up": terminal["probability_up"],
                "down": terminal["probability_down"],
            },
            "path_dynamics": {
                "terminal_median_change_pips": float((terminal["median_price"] - reference) * 10000.0),
                "terminal_probability_up": terminal["probability_up"],
                "average_probability_next_bar_up": float(np.mean([r["probability_next_bar_up"] for r in summary["path"]])),
                "recent_probability_next_bar_up": recent_up_persistence,
                "probability_half_path_reversal": path_reversal_probability,
                "trade_direction_persistence_gate": {"buy_minimum": 0.52, "sell_maximum": 0.48},
                "interpretation": "conditional simulation path statistics; not calibrated live-market probabilities",
            },
            "technical_context": technical,
            "decision_diagnostics": decision_diagnostics,
            "trade_plan": {
                "signal": signal,
                "status": "provisional_research_candidate" if selected else "no_trade",
                "signal_gate_status": signal_gate_status,
                "signal_block_reason": "uncalibrated_simulation_probabilities_and_first_touch_estimates",
                "selected": selected,
                "candidates": plans,
                "entry_zone_reference": entry_zone,
                "entry_zone_half_width_pips": entry_buffer_pips,
                "entry_note": "Research-feed reference zone, not an executable order. Recheck live broker bid/ask, spread and slippage; wait if price is outside the zone.",
                "barrier_basis": "completed_candle_ATR_14",
                "stop_distance_pips": stop_pips,
                "target_distance_pips": target_pips,
                "first_touch_method": "empirical_atr_normalised_simulated_ohlc_ranges",
                "intrabar_sequence": "same_candle_double_touches_are_ambiguous_and_not_counted_as_tp_first",
            },
            "simulation": {
                "count": simulations,
                "seed": seed,
                "method": (
                    "conditional_adaptive_model_with_moving_block_bootstrap_innovations"
                    if _usable_innovation_residuals(fit).size
                    else "conditional_adaptive_model_with_gaussian_innovations"
                ),
                "limitations": [
                    "Moving-block bootstrap preserves empirical innovation tails and short blocks of dependence, but is not a fitted GARCH or stochastic-volatility model.",
                    "Future candle ranges are generated from paired historical ATR-normalised wick excursions; they are not tick paths and do not identify intrabar ordering.",
                    "Indicators are descriptive context and are not independent votes or calibrated probabilities.",
                ],
            },
            "calibration_status": "unverified_until_chronological_walk_forward_path_and_first_touch_scoring",
            "future_ohlc_method": "paired_empirical_upper_lower_wick_excursions_scaled_by_latest_completed_atr",
            "data": {
                "source": metadata.get("source"),
                "quality": quality,
                "last_completed_candle": quality.get("last_candle_close_utc"),
                "limitations": metadata.get("limitations", []),
            },
            "trading_enabled": False,
        }
    except ForecastModelError as exc:
        raise HTTPException(status_code=422, detail={
            "status": "forecast_unavailable", "reason": str(exc),
            "forecast_available": False, "trading_enabled": False,
        }) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Timestamped forecast path failed")
        raise HTTPException(status_code=502, detail=f"Forecast path failure: {type(exc).__name__}") from exc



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
