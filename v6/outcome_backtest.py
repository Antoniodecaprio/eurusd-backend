"""Walk-forward scoring for model-conditional BUY/SELL/HOLD barrier probabilities."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd


OUTCOME_CLASSES = ("buy", "sell", "hold")
from .probabilistic_forecast import ForecastModelError, fit_ou
from .outcome_probabilities import outcome_probabilities


def _actual_event(future: np.ndarray, origin: float, up: float, down: float) -> str:
    """Close-based first-touch classification; close-only avoids OHLC intrabar ambiguity."""
    for price in future:
        if price >= up:
            return "buy"
        if price <= down:
            return "sell"
    return "hold"


def _score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"status": "insufficient_evaluable_origins", "n": 0}
    names = ["buy", "sell", "hold"]
    actual = np.array([names.index(r["actual"]) for r in rows])
    p = np.array([[r["probabilities"][n] for n in names] for r in rows], dtype=float)
    onehot = np.eye(3)[actual]
    eps = 1e-12
    return {
        "status": "evaluated",
        "n": int(len(rows)),
        "multiclass_brier_score": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "multiclass_log_loss": float(-np.mean(np.log(np.clip(p[np.arange(len(rows)), actual], eps, 1.0)))),
        "observed_frequency": {n: float(np.mean(actual == i)) for i, n in enumerate(names)},
        "mean_predicted_probability": {n: float(p[:, i].mean()) for i, n in enumerate(names)},
        "reliability_bins": {
            n: [
                {"lower": float(lo), "upper": float(hi), "n": int(mask.sum()),
                 "mean_probability": float(p[mask, i].mean()), "observed_frequency": float(np.mean(actual[mask] == i))}
                for lo, hi in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:])
                if (mask := ((p[:, i] >= lo) & (p[:, i] < hi) | ((hi == 1) & (p[:, i] == 1)))).any()
            ] for i, n in enumerate(names)
        },
        "rows": rows,
    }



def _volatility_scaled_barriers(
    historical_prices: np.ndarray,
    reference_price: float,
    horizon_bars: int,
    *,
    profit_taking_multiplier: float = 1.0,
    stop_loss_multiplier: float = 1.0,
    volatility_lookback: int = 168,
) -> dict[str, float]:
    """Build AFML-style horizontal barriers from volatility known at the event origin.

    The target volatility is the trailing standard deviation of one-bar log
    returns, scaled by sqrt(horizon). The vertical barrier is the forecast
    horizon. Only the supplied historical prefix is used.
    """
    history = np.asarray(historical_prices, dtype=float)
    history = history[np.isfinite(history) & (history > 0)]
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ValueError("triple_barrier_reference_price_invalid")
    if int(horizon_bars) < 1:
        raise ValueError("triple_barrier_horizon_invalid")
    if int(volatility_lookback) < 24:
        raise ValueError("triple_barrier_volatility_lookback_too_short")
    if (
        not np.isfinite(profit_taking_multiplier)
        or profit_taking_multiplier <= 0
        or not np.isfinite(stop_loss_multiplier)
        or stop_loss_multiplier <= 0
    ):
        raise ValueError("triple_barrier_multipliers_must_be_positive")
    returns = np.diff(np.log(history))
    if len(returns) < min(24, int(volatility_lookback)):
        raise ValueError("triple_barrier_insufficient_historical_returns")
    trailing = returns[-int(volatility_lookback):]
    sigma_one_bar = float(np.std(trailing, ddof=1))
    if not np.isfinite(sigma_one_bar) or sigma_one_bar <= 1e-10:
        raise ValueError("triple_barrier_historical_volatility_invalid")

    target_volatility = sigma_one_bar * float(np.sqrt(int(horizon_bars)))
    upper = float(reference_price * np.exp(profit_taking_multiplier * target_volatility))
    lower = float(reference_price * np.exp(-stop_loss_multiplier * target_volatility))
    if not np.isfinite(upper) or not np.isfinite(lower) or lower <= 0 or upper <= lower:
        raise ValueError("triple_barrier_price_levels_invalid")
    pip = 0.0001
    return {
        "target_pips": float((upper - reference_price) / pip),
        "adverse_pips": float((reference_price - lower) / pip),
        "upper_barrier_price": upper,
        "lower_barrier_price": lower,
        "one_bar_log_return_sigma": sigma_one_bar,
        "target_horizon_log_volatility": target_volatility,
        "volatility_lookback_bars": float(min(len(trailing), int(volatility_lookback))),
        "profit_taking_multiplier": float(profit_taking_multiplier),
        "stop_loss_multiplier": float(stop_loss_multiplier),
    }

def walk_forward_outcome_validation(
    candles: pd.DataFrame, timeframe: str, *, horizon_bars: int = 24,
    target_pips: float = 10.0, adverse_pips: float = 10.0,
    max_origins: int = 100, min_train: int = 300, simulations: int = 3000,
    seed: int = 1729, barrier_mode: str = "fixed_pips",
    profit_taking_multiplier: float = 1.0,
    stop_loss_multiplier: float = 1.0,
    volatility_lookback: int = 168,
) -> dict[str, Any]:
    """Fit only past closes and score fixed-pip or volatility-scaled triple barriers."""
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_candles_for_outcome_validation")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ForecastModelError("timestamps_must_be_unique_datetime_index")
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(float)
    good = np.isfinite(close) & (close > 0)
    close, dates = close[good], frame.index[good]
    if len(close) < min_train + horizon_bars + 1:
        raise ForecastModelError("insufficient_history_for_outcome_validation")
    pip = 0.0001
    barrier_mode = str(barrier_mode).strip().lower()
    if barrier_mode not in {"fixed_pips", "volatility_scaled"}:
        raise ForecastModelError("unsupported_barrier_mode")
    step = max(1, horizon_bars)
    origins = list(range(min_train, len(close) - horizon_bars, step))
    if len(origins) > max_origins:
        origins = origins[::int(np.ceil(len(origins) / max_origins))]
    rows, baseline_rows, rejects = [], [], {}
    for j, origin in enumerate(origins):
        train = close[:origin]
        ref = float(close[origin - 1])
        future = close[origin:origin + horizon_bars]
        try:
            if barrier_mode == "volatility_scaled":
                barrier = _volatility_scaled_barriers(
                    train, ref, horizon_bars,
                    profit_taking_multiplier=profit_taking_multiplier,
                    stop_loss_multiplier=stop_loss_multiplier,
                    volatility_lookback=volatility_lookback,
                )
                event_target_pips = barrier["target_pips"]
                event_adverse_pips = barrier["adverse_pips"]
            else:
                barrier = {
                    "target_pips": float(target_pips),
                    "adverse_pips": float(adverse_pips),
                }
                event_target_pips = float(target_pips)
                event_adverse_pips = float(adverse_pips)
            up = ref + event_target_pips * pip
            down = ref - event_adverse_pips * pip
            actual = _actual_event(future, ref, up, down)

            # Historical baseline events are reconstructed at their own origins.
            # Each event's volatility estimate uses only the price prefix available then.
            prior_events = []
            for past_origin in range(
                max(1, min_train - horizon_bars),
                origin - horizon_bars + 1,
                horizon_bars,
            ):
                past_ref = float(close[past_origin - 1])
                past_future = close[past_origin:past_origin + horizon_bars]
                if barrier_mode == "volatility_scaled":
                    prior_barrier = _volatility_scaled_barriers(
                        close[:past_origin], past_ref, horizon_bars,
                        profit_taking_multiplier=profit_taking_multiplier,
                        stop_loss_multiplier=stop_loss_multiplier,
                        volatility_lookback=volatility_lookback,
                    )
                    past_target = prior_barrier["target_pips"]
                    past_adverse = prior_barrier["adverse_pips"]
                else:
                    past_target, past_adverse = float(target_pips), float(adverse_pips)
                prior_events.append(_actual_event(
                    past_future, past_ref,
                    past_ref + past_target * pip,
                    past_ref - past_adverse * pip,
                ))
            if len(prior_events) >= 20:
                prior_probs = {
                    name: float(prior_events.count(name) / len(prior_events))
                    for name in ("buy", "sell", "hold")
                }
            else:
                prior_probs = {"buy": 1/3, "sell": 1/3, "hold": 1/3}

            fit = fit_ou(train)
            predicted = outcome_probabilities(
                fit, reference_price=ref, origin_price=ref,
                horizon_bars=horizon_bars, timeframe=timeframe,
                target_pips=event_target_pips, adverse_pips=event_adverse_pips,
                simulations=simulations, seed=seed + j,
            )["probabilities"]
            row = {
                "origin": dates[origin - 1].isoformat(),
                "actual": actual,
                "probabilities": predicted,
                "barrier_mode": barrier_mode,
                "target_pips": float(event_target_pips),
                "adverse_pips": float(event_adverse_pips),
                "barrier_diagnostics": barrier,
            }
            rows.append(row)
            baseline_rows.append({
                "origin": row["origin"], "actual": actual,
                "probabilities": prior_probs,
            })
        except (ForecastModelError, ValueError) as exc:
            key = str(exc).split(":")[0]
            rejects[key] = rejects.get(key, 0) + 1
    scored = _score(rows)
    return {
        "symbol": "EUR/USD", "timeframe": timeframe.upper(),
        "method": (
            "expanding_window_afml_volatility_scaled_triple_barrier_walk_forward"
            if barrier_mode == "volatility_scaled"
            else "expanding_window_first_passage_walk_forward_close_only"
        ),
        "event_definition": {
            "buy": "upper profit-taking barrier first close touch",
            "sell": "lower stop-loss barrier first close touch",
            "hold": "vertical time barrier reached before either horizontal barrier",
            "barrier_method": barrier_mode,
            "target_pips": float(target_pips) if barrier_mode == "fixed_pips" else None,
            "adverse_pips": float(adverse_pips) if barrier_mode == "fixed_pips" else None,
            "profit_taking_multiplier": float(profit_taking_multiplier) if barrier_mode == "volatility_scaled" else None,
            "stop_loss_multiplier": float(stop_loss_multiplier) if barrier_mode == "volatility_scaled" else None,
            "volatility_lookback_bars": int(volatility_lookback) if barrier_mode == "volatility_scaled" else None,
            "horizon_bars": int(horizon_bars),
            "volatility_estimation": (
                "trailing_std_of_one_bar_log_returns_times_sqrt_horizon"
                if barrier_mode == "volatility_scaled" else "not_used"
            ),
        },
        "origins_attempted": len(origins), "model_rejections": rejects,
        "scoring": {k:v for k,v in scored.items() if k != "rows"},
        "historical_frequency_baseline": {k:v for k,v in _score(baseline_rows).items() if k != "rows"},
        "baseline_description": "Expanding historical first-touch event-frequency baseline, using only outcomes fully observed before each origin; uniform probabilities used until 20 prior events exist.",
        "scored_forecasts": rows,
        "limitations": [
            "Close-only first-touch labels; intrabar high/low touch order is unresolved.",
            "Volatility-scaled barriers use trailing realised volatility, not option-implied volatility.",
            "The volatility-scaled barrier target is a research event definition, not a broker stop or take-profit instruction.",
            "Model probabilities remain Gaussian OU-conditional.",
            "Origin outcomes can still be serially dependent; intervals and significance tests are not provided.",
        ],
        "trading_enabled": False,
    }
