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


def walk_forward_outcome_validation(
    candles: pd.DataFrame, timeframe: str, *, horizon_bars: int = 24,
    target_pips: float = 10.0, adverse_pips: float = 10.0,
    max_origins: int = 100, min_train: int = 300, simulations: int = 3000,
    seed: int = 1729,
) -> dict[str, Any]:
    """At each chronological origin, fit only past closes and score barrier event on future closes."""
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
    step = max(1, horizon_bars)
    origins = list(range(min_train, len(close) - horizon_bars, step))
    if len(origins) > max_origins:
        origins = origins[::int(np.ceil(len(origins) / max_origins))]
    rows, baseline_rows, rejects = [], [], {}
    for j, origin in enumerate(origins):
        train = close[:origin]
        ref = float(close[origin - 1])
        future = close[origin:origin + horizon_bars]
        up, down = ref + target_pips * pip, ref - adverse_pips * pip
        actual = _actual_event(future, ref, up, down)
        # Only fully matured prior outcome windows are allowed into baseline.
        # Baseline: empirical outcome frequencies from historical barrier events only.
        prior_events = []
        for past_origin in range(max(1, min_train - horizon_bars), origin - horizon_bars + 1, horizon_bars):
            past_ref = float(close[past_origin - 1])
            past_future = close[past_origin:past_origin + horizon_bars]
            prior_events.append(_actual_event(past_future, past_ref,
                past_ref + target_pips * pip, past_ref - adverse_pips * pip))
        if len(prior_events) >= 20:
            prior_probs = {name: float(prior_events.count(name) / len(prior_events)) for name in ("buy", "sell", "hold")}
        else:
            prior_probs = {"buy": 1/3, "sell": 1/3, "hold": 1/3}
        try:
            fit = fit_ou(train)
            predicted = outcome_probabilities(
                fit, reference_price=ref, origin_price=ref,
                horizon_bars=horizon_bars, timeframe=timeframe,
                target_pips=target_pips, adverse_pips=adverse_pips,
                simulations=simulations, seed=seed + j,
            )["probabilities"]
            row = {"origin": dates[origin - 1].isoformat(), "actual": actual, "probabilities": predicted}
            rows.append(row)
            baseline_rows.append({"origin": row["origin"], "actual": actual, "probabilities": prior_probs})
        except ForecastModelError as exc:
            key = str(exc).split(":")[0]
            rejects[key] = rejects.get(key, 0) + 1
    scored = _score(rows)
    return {
        "symbol": "EUR/USD", "timeframe": timeframe.upper(),
        "method": "expanding_window_first_passage_walk_forward_close_only",
        "event_definition": {"buy": "upper barrier first close touch", "sell": "lower barrier first close touch", "hold": "neither barrier close-touched within horizon",
            "target_pips": target_pips, "adverse_pips": adverse_pips, "horizon_bars": horizon_bars},
        "origins_attempted": len(origins), "model_rejections": rejects,
        "scoring": {k:v for k,v in scored.items() if k != "rows"},
        "historical_frequency_baseline": {k:v for k,v in _score(baseline_rows).items() if k != "rows"},
        "baseline_description": "Expanding historical first-touch event-frequency baseline, using only outcomes fully observed before each origin; uniform probabilities used until 20 prior events exist.",
        "scored_forecasts": rows,
        "limitations": ["Close-only first-touch labels; intrabar high/low touch order is unresolved.", "Fixed barriers are research definitions and ignore costs/spread.", "Model probabilities remain Gaussian OU-conditional.", "Origin outcomes can still be serially dependent; intervals and significance tests are not provided."],
        "trading_enabled": False,
    }
