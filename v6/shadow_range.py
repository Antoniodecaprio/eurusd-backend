"""Shadow-only H1 realised-variance range challenger.

The model forecasts log realised variance over the next H completed H1 returns.
Every feature is available at its origin. Training labels are admitted only when
origin + H <= forecast origin (an explicit H-bar embargo). The volatility
forecast is turned into a price band and compared, in pips and on the same
origins, with the range the chart shows today. No chart/API surface imports
this module; it is research and evaluation only.
"""
from __future__ import annotations

from datetime import datetime
from math import log, pi
from typing import Any

import numpy as np

HORIZONS = (10, 24)
PARKINSON_DENOMINATOR = 4.0 * log(2.0)
EWMA_LAMBDA = 0.94
RIDGE_ALPHA = 10.0
DEFAULT_TRAIN_WINDOW = 1200
MIN_TRAIN = 240
MIN_CALIBRATION = 200
MAX_CALIBRATION = 1000
CURRENT_RANGE_WINDOW = 1000  # the production chart-range job uses this many candles
ALGORITHM = "shadow_ridge_parkinson_price_band_v2"
EPS = 1e-12


def _timestamps(rows: list[dict[str, Any]]) -> list[datetime]:
    out = []
    for row in rows:
        value = str(row.get("time") or row.get("timestamp") or "")
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("candle timestamps must be timezone-aware")
        out.append(parsed)
    return out


def _features(candles: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return causal features, log returns and per-bar Parkinson variance."""
    n = len(candles)
    high = np.asarray([float(r["high"]) for r in candles], dtype=float)
    low = np.asarray([float(r["low"]) for r in candles], dtype=float)
    close = np.asarray([float(r["close"]) for r in candles], dtype=float)
    if not (np.isfinite(high).all() and np.isfinite(low).all() and np.isfinite(close).all()):
        raise ValueError("non-finite OHLC")
    if np.any(low <= 0) or np.any(high < low) or np.any(close <= 0):
        raise ValueError("invalid OHLC")
    times = _timestamps(candles)
    if any(times[i] >= times[i + 1] for i in range(n - 1)):
        raise ValueError("candles must have unique ascending timestamps")

    from .chart_range import _iso, future_times

    log_returns = np.full(n, np.nan, dtype=float)
    log_returns[0] = 0.0
    for i in range(1, n):
        expected = future_times(_iso(times[i - 1]), "H1", 1)[0]
        if _iso(times[i]) == expected:
            log_returns[i] = float(np.log(close[i] / close[i - 1]))
    cc_sq = log_returns * log_returns
    parkinson = np.maximum(np.log(high / low) ** 2 / PARKINSON_DENOMINATOR, EPS)

    def ewma(values: np.ndarray) -> np.ndarray:
        result = np.empty(n, dtype=float)
        result[0] = max(float(values[0]) if np.isfinite(values[0]) else EPS, EPS)
        for i in range(1, n):
            # A missing trading-hour return is not a zero return observation.
            # Carry the previous state forward until a valid one-bar return arrives.
            if np.isfinite(values[i]):
                result[i] = EWMA_LAMBDA * result[i - 1] + (1.0 - EWMA_LAMBDA) * values[i]
            else:
                result[i] = result[i - 1]
        return np.maximum(result, EPS)

    p_ewma = ewma(parkinson)
    cc_ewma = ewma(cc_sq)
    p_mean24 = np.empty(n, dtype=float)
    p_mean120 = np.empty(n, dtype=float)
    for i in range(n):
        p_mean24[i] = max(float(np.mean(parkinson[max(0, i - 23):i + 1])), EPS)
        p_mean120[i] = max(float(np.mean(parkinson[max(0, i - 119):i + 1])), EPS)

    hours = np.asarray([t.hour for t in times], dtype=float)
    weekdays = np.asarray([t.weekday() for t in times], dtype=float)
    matrix = np.column_stack((
        np.log(parkinson),
        np.log(p_ewma),
        np.log(p_mean24),
        np.log(p_mean120),
        np.log(cc_ewma),
        np.sin(2.0 * pi * hours / 24.0),
        np.cos(2.0 * pi * hours / 24.0),
        np.sin(2.0 * pi * weekdays / 7.0),
        np.cos(2.0 * pi * weekdays / 7.0),
    ))
    return matrix, log_returns, parkinson


def _valid_label_mask(rows: list[dict[str, Any]], horizon: int) -> np.ndarray:
    """A target is valid only when all H expected FX trading-hour candles exist."""
    from .chart_range import _iso, future_times

    times = _timestamps(rows)
    valid = np.zeros(len(rows), dtype=bool)
    for origin in range(len(rows) - horizon):
        expected = future_times(_iso(times[origin]), "H1", horizon)
        actual = [_iso(value) for value in times[origin + 1:origin + horizon + 1]]
        valid[origin] = actual == expected
    return valid


def _labels(
    log_returns: np.ndarray, horizon: int,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    n = len(log_returns)
    target = np.full(n, np.nan, dtype=float)
    for origin in range(n - horizon):
        if valid_mask is not None and not valid_mask[origin]:
            continue
        realised = float(np.sum(log_returns[origin + 1:origin + horizon + 1] ** 2))
        if not np.isfinite(realised):
            continue
        target[origin] = log(max(realised, EPS))
    return target


def _ridge_predict(x: np.ndarray, y: np.ndarray, query: np.ndarray, alpha: float) -> float:
    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    z = (x - mean) / scale
    q = (query - mean) / scale
    design = np.column_stack((np.ones(len(z)), z))
    penalty = np.eye(design.shape[1], dtype=float) * float(alpha)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ y)
    return float(beta[0] + q @ beta[1:])


def completed_rows(candles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [dict(r) for r in candles if r.get("is_complete", r.get("complete", True)) is True]
    return sorted(rows, key=lambda r: _timestamps([r])[0])


def model_predictions(
    rows: list[dict[str, Any]], horizon: int, *,
    train_window: int = DEFAULT_TRAIN_WINDOW, min_train: int = MIN_TRAIN,
    ridge_alpha: float = RIDGE_ALPHA,
) -> np.ndarray:
    """Out-of-sample log-variance prediction per origin (NaN where untrained)."""
    if horizon not in HORIZONS:
        raise ValueError(f"unsupported H1 horizon: {horizon}")
    n = len(rows)
    out = np.full(n, np.nan)
    if n <= min_train + horizon:
        return out
    x, log_returns, _ = _features(rows)
    valid_mask = _valid_label_mask(rows, horizon)
    y = _labels(log_returns, horizon, valid_mask)
    for origin in range(min_train + horizon, n):
        train_end = origin - horizon + 1
        index = np.arange(max(0, train_end - train_window), train_end)
        index = index[np.isfinite(y[index])]
        if len(index) >= min_train:
            prediction = _ridge_predict(x[index], y[index], x[origin], ridge_alpha)
            if np.isfinite(prediction):
                out[origin] = prediction
    return out


def model_band(
    rows: list[dict[str, Any]], predictions: np.ndarray, horizon: int, origin: int,
    *, min_calibration: int = MIN_CALIBRATION,
    valid_labels: np.ndarray | None = None,
) -> dict[str, float] | None:
    """Price band at an origin, calibrated only on matured, gap-free OOS outcomes."""
    if not np.isfinite(predictions[origin]) or predictions[origin] < log(EPS):
        return None
    if valid_labels is None:
        valid_labels = _valid_label_mask(rows, horizon)
    close = np.asarray([float(r["close"]) for r in rows[:origin + 1]], dtype=float)
    starts = np.arange(0, origin - horizon + 1)
    usable = valid_labels[starts] & np.isfinite(predictions[starts])
    starts = starts[usable][-MAX_CALIBRATION:]
    ends = starts + horizon
    if len(starts) < min_calibration:
        return None
    log_variance = predictions[starts]
    usable_variance = np.isfinite(log_variance) & (log_variance >= log(EPS))
    starts, ends, log_variance = starts[usable_variance], ends[usable_variance], log_variance[usable_variance]
    if len(starts) < min_calibration:
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        sigma = np.sqrt(np.exp(log_variance))
        z = np.abs(np.log(close[ends] / close[starts])) / sigma
        z = z[np.isfinite(z)]
    if len(z) < min_calibration:
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        spread = float(np.sqrt(np.exp(predictions[origin])))
        q50, q90 = np.quantile(z, [0.50, 0.90])
        price = float(close[origin])
        values = {
            "lower50": price * float(np.exp(-q50 * spread)),
            "upper50": price * float(np.exp(q50 * spread)),
            "lower90": price * float(np.exp(-q90 * spread)),
            "upper90": price * float(np.exp(q90 * spread)),
        }
    if not np.isfinite(spread) or spread <= 0 or not all(np.isfinite(v) and v > 0 for v in values.values()):
        return None
    return values


def current_band(rows: list[dict[str, Any]], horizon: int, origin: int) -> dict[str, float] | None:
    """The chart's own range method, unchanged, at the same origin."""
    from .chart_range import calculate_likely_range

    window = rows[max(0, origin + 1 - CURRENT_RANGE_WINDOW):origin + 1]
    result = calculate_likely_range(window, "H1", horizon_bars=horizon, terminal_only=True)
    if result.get("status") != "available":
        return None
    return {k: result["terminal"][k] for k in ("lower50", "upper50", "lower90", "upper90")}


def score_band(band: dict[str, float], actual: float) -> dict[str, Any]:
    from .chart_range import _interval_score

    return {
        "interval_score_50_pips": _interval_score(band["lower50"], band["upper50"], actual, 0.50),
        "interval_score_90_pips": _interval_score(band["lower90"], band["upper90"], actual, 0.10),
        "covered_50": bool(band["lower50"] <= actual <= band["upper50"]),
        "covered_90": bool(band["lower90"] <= actual <= band["upper90"]),
    }


def backtest(
    rows: list[dict[str, Any]], predictions: np.ndarray, horizon: int, *,
    every: int = 50, min_calibration: int = MIN_CALIBRATION,
) -> dict[str, Any]:
    """Historical comparison on identical origins. Reported only, never stored."""
    scored: dict[str, list[dict[str, Any]]] = {"model": [], "current": []}
    valid_labels = _valid_label_mask(rows, horizon)
    for origin in range(0, len(rows) - horizon, every):
        if not valid_labels[origin]:
            continue
        model = model_band(
            rows, predictions, horizon, origin,
            min_calibration=min_calibration, valid_labels=valid_labels,
        )
        if model is None:
            continue
        current = current_band(rows, horizon, origin)
        if current is None:
            continue
        actual = float(rows[origin + horizon]["close"])
        scored["model"].append(score_band(model, actual))
        scored["current"].append(score_band(current, actual))
    count = len(scored["model"])
    summary: dict[str, Any] = {
        "origins": count, "approx_independent": count * min(every, horizon) // horizon,
    }
    for name, values in scored.items():
        summary[name] = {
            key: float(np.mean([v[key] for v in values])) for key in values[0]
        } if values else None
    return summary


def live_forecast(
    rows: list[dict[str, Any]], predictions: np.ndarray, horizon: int,
) -> dict[str, Any] | None:
    """One forecast for the latest completed candle, with both bands."""
    from .chart_range import future_times

    origin = len(rows) - 1
    valid_labels = _valid_label_mask(rows, horizon)
    model = model_band(rows, predictions, horizon, origin, valid_labels=valid_labels)
    current = current_band(rows, horizon, origin) if model else None
    if model is None or current is None:
        return None
    opened = rows[origin]["time"]
    return {
        "horizon_bars": horizon,
        "origin_candle_open_utc": opened,
        "target_candle_open_utc": future_times(opened, "H1", horizon)[-1],
        "origin_price": float(rows[origin]["close"]),
        "algorithm": ALGORITHM,
        "bands": {"model": model, "current": current},
    }


def settle(record: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Score the bands exactly as stored; None while immature or if candles are missing."""
    from .chart_range import _iso, _stamp, future_times

    closes = {_iso(_stamp(r["time"])): float(r["close"]) for r in rows}
    expected = future_times(
        _iso(_stamp(record["origin_candle_open_utc"])), "H1", int(record["horizon_bars"]),
    )
    if any(stamp not in closes for stamp in expected):
        return None
    actual = closes[expected[-1]]
    return {
        "target_candle_open_utc": expected[-1],
        "actual_price": actual,
        **{name: score_band(band, actual) for name, band in record["bands"].items()},
    }
