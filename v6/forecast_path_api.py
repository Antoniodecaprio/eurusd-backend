"""Timestamped EUR/USD path endpoint for the V6 research API.

Uses the existing adaptive model fit, then simulates conditional paths. It is
research output only: no broker executable quote, calibration certification,
position sizing or order execution is implied.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from .market_data import fetch_timeframe
from .probabilistic_forecast import BAR_MINUTES, ForecastModelError, fit_adaptive
from .forecast_products import derive_trade_plan, summarise_simulated_paths

logger = logging.getLogger("eurusd_v6.forecast_path")
router = APIRouter()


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
    sigma = float(np.sqrt(fit["innovation_variance"]))
    shocks = rng.normal(0.0, sigma, size=(simulations, steps))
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
    try:
        candles, metadata = fetch_timeframe(tf, minimum_candles=300)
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
        fit = fit_adaptive(prices)
        paths = simulate_adaptive_paths(
            fit, reference_price=reference, steps=horizon_bars,
            simulations=simulations, seed=seed,
        )
        origin = frame.index[-1]
        if origin.tzinfo is None:
            origin = origin.tz_localize("UTC")
        else:
            origin = origin.tz_convert("UTC")
        future_times = [
            origin + __import__("pandas").Timedelta(minutes=BAR_MINUTES[tf] * step)
            for step in range(1, horizon_bars + 1)
        ]
        summary = summarise_simulated_paths(
            paths, timestamps=future_times, reference_price=reference,
        )
        # Volatility-scaled provisional barriers. The strategy is only surfaced
        # when simulated first-touch evidence and net reward/risk both clear gates.
        per_bar_sigma = float(np.sqrt(fit["innovation_variance"]))
        stop_pips = max(5.0, reference * per_bar_sigma * np.sqrt(horizon_bars) * 10000.0)
        stop_pips = float(np.clip(stop_pips, 5.0, 100.0))
        target_pips = 1.5 * stop_pips
        plans = {}
        for direction in ("BUY", "SELL"):
            plans[direction] = derive_trade_plan(
                paths, timestamps=future_times, reference_price=reference,
                direction=direction, entry_price=reference,
                stop_pips=stop_pips, target_pips=target_pips,
                round_trip_cost_pips=round_trip_cost_pips,
                minimum_tp_before_sl_probability=0.60,
                minimum_net_reward_risk=1.25,
            )
        terminal = summary["path"][-1]
        selected = None
        if terminal["probability_up"] >= 0.55 and plans["BUY"]["status"] == "candidate":
            selected = plans["BUY"]
        elif terminal["probability_up"] <= 0.45 and plans["SELL"]["status"] == "candidate":
            selected = plans["SELL"]
        signal = selected["direction"] if selected else "HOLD"
        return {
            "status": "success",
            "symbol": "EUR/USD",
            "timeframe": tf,
            "forecast_origin": origin.isoformat(),
            "reference_price": reference,
            "reference_basis": "latest_completed_research_feed_close_not_broker_executable_quote",
            "selected_model": fit["model"],
            "model_selection_reason": fit.get("selection_reason"),
            "fit_diagnostics": fit.get("diagnostics"),
            "forecast_path": summary["path"],
            "terminal_directional_probability": {
                "up": terminal["probability_up"],
                "down": terminal["probability_down"],
            },
            "trade_plan": {
                "signal": signal,
                "selected": selected,
                "candidates": plans,
                "entry_note": "Reference close only; obtain current executable bid/ask before any trade decision.",
            },
            "simulation": {
                "count": simulations,
                "seed": seed,
                "method": "conditional_gaussian_innovation_paths_from_selected_adaptive_model",
            },
            "calibration_status": "unverified_until_chronological_walk_forward_path_and_first_touch_scoring",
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
