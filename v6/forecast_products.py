"""Research utilities for timestamped forecast paths, trade plans and scoring.

All functions are deterministic transformations of supplied data. They do not
fetch prices, invent consensus, place orders, or claim calibration. Callers
must supply point-in-time inputs and genuinely out-of-sample path simulations.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY = 0.55


class ForecastProductError(ValueError):
    """Invalid forecast product input."""


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _validate_paths(paths: np.ndarray, timestamps: list[Any]) -> tuple[np.ndarray, list[str]]:
    values = np.asarray(paths, dtype=float)
    if values.ndim != 2 or values.shape[0] < 100 or values.shape[1] != len(timestamps):
        raise ForecastProductError("paths_require_at_least_100_simulations_and_matching_timestamps")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ForecastProductError("simulated_prices_must_be_positive_and_finite")
    parsed = [_utc(t) for t in timestamps]
    if not parsed or any(b <= a for a, b in zip(parsed, parsed[1:])):
        raise ForecastProductError("forecast_timestamps_must_be_strictly_increasing")
    return values, [t.isoformat() for t in parsed]


def summarise_simulated_paths(
    paths: np.ndarray,
    *,
    timestamps: list[Any],
    reference_price: float,
    confidence_levels: tuple[float, ...] = (0.50, 0.90),
) -> dict[str, Any]:
    """Summarise empirical simulated paths; avoids imposing Gaussian bands."""
    values, iso_times = _validate_paths(paths, timestamps)
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ForecastProductError("reference_price_must_be_positive_and_finite")
    levels = sorted(set(float(v) for v in confidence_levels))
    if not levels or any(v <= 0 or v >= 1 for v in levels):
        raise ForecastProductError("confidence_levels_must_be_between_zero_and_one")
    # Compute every requested empirical quantile across the simulation
    # matrix in one NumPy operation instead of repeatedly scanning each column.
    # Axis-wise quantiles preserve the same order statistics and values.
    quantile_levels = sorted({
        0.5,
        *[(1.0 - level) / 2.0 for level in levels],
        *[1.0 - (1.0 - level) / 2.0 for level in levels],
    })
    quantile_values = np.quantile(values, quantile_levels, axis=0)
    quantiles_by_level = {
        quantile: quantile_values[index]
        for index, quantile in enumerate(quantile_levels)
    }
    rows = []
    for j, timestamp in enumerate(iso_times):
        prices = values[:, j]
        # Keep these reductions column-wise to preserve the exact floating-point
        # readings from the previous implementation; only quantiles are batched.
        row = {
            "timestamp": timestamp,
            "median_price": float(quantiles_by_level[0.5][j]),
            "mean_price": float(np.mean(prices)),
            "probability_up": float(np.mean(prices > reference_price)),
            "probability_down": float(np.mean(prices < reference_price)),
            "simulation_count": int(values.shape[0]),
        }
        for level in levels:
            tail = (1.0-level)/2.0
            row[f"lower_{int(level*100)}"] = float(quantiles_by_level[tail][j])
            row[f"upper_{int(level*100)}"] = float(quantiles_by_level[1.0-tail][j])
        rows.append(row)
    return {
        "status": "research_forecast_path",
        "reference_price": float(reference_price),
        "path": rows,
        "distribution_method": "empirical_quantiles_from_simulated_paths",
        "calibration_status": "must_be_verified_on_chronological_out_of_sample_forecasts",
    }



def simulate_ohlc_excursions(
    close_paths: np.ndarray,
    candles: pd.DataFrame,
    *,
    reference_price: float,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create conditional future high/low paths from empirical ATR-normalised excursions.

    Historical upper/lower wick excursions are sampled as paired observations,
    preserving their within-candle relationship. Excursions are scaled by the
    latest completed-candle ATR. This is a practical range model, not tick data
    and not a claim that the intrabar path/order is known.
    """
    closes = np.asarray(close_paths, dtype=float)
    if closes.ndim != 2 or closes.shape[0] < 100 or closes.shape[1] < 1:
        raise ForecastProductError("close_paths_require_100_simulations_and_one_or_more_steps")
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ForecastProductError("close_paths_must_be_positive_and_finite")
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ForecastProductError("reference_price_must_be_positive_and_finite")
    if not isinstance(candles, pd.DataFrame) or not {"high", "low", "close"}.issubset(candles.columns):
        raise ForecastProductError("ohlc_history_requires_high_low_close")
    frame = candles.copy().sort_index()
    for col in ("high", "low", "close"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "open" in frame:
        frame["open"] = pd.to_numeric(frame["open"], errors="coerce")
    else:
        frame["open"] = frame["close"].shift(1)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close"])
    frame = frame.loc[
        (frame["open"] > 0) & (frame["close"] > 0)
        & (frame["high"] >= frame[["open", "close", "low"]].max(axis=1))
        & (frame["low"] <= frame[["open", "close", "high"]].min(axis=1))
    ]
    if len(frame) < 30:
        raise ForecastProductError("ohlc_excursion_model_requires_30_valid_candles")
    previous_close = frame["close"].shift(1)
    true_range = pd.concat([
        frame["high"] - frame["low"],
        (frame["high"] - previous_close).abs(),
        (frame["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    atr_now = float(atr.iloc[-1])
    if not np.isfinite(atr_now) or atr_now <= 0:
        raise ForecastProductError("ohlc_excursion_atr_not_estimable")
    upper = (frame["high"] - frame[["open", "close"]].max(axis=1)) / atr
    lower = (frame[["open", "close"]].min(axis=1) - frame["low"]) / atr
    ratios = np.column_stack([upper.to_numpy(dtype=float), lower.to_numpy(dtype=float)])
    ratios = ratios[np.isfinite(ratios).all(axis=1)]
    ratios = np.clip(ratios, 0.0, 3.0)
    if len(ratios) < 30:
        raise ForecastProductError("ohlc_excursion_history_insufficient")
    rng = np.random.default_rng(seed)
    # Resample paired wick excursions in short circular blocks so clustered
    # range behaviour is not destroyed by independent per-candle sampling.
    block_length = int(np.clip(round(np.sqrt(len(ratios))), 2, 8))
    blocks_per_path = int(np.ceil(closes.shape[1] / block_length))
    starts = rng.integers(0, len(ratios), size=(closes.shape[0], blocks_per_path))
    offsets = np.arange(block_length)
    sample_indices = ((starts[:, :, None] + offsets[None, None, :]) % len(ratios))
    sample_indices = sample_indices.reshape(closes.shape[0], -1)[:, :closes.shape[1]]
    selected = ratios[sample_indices]
    previous = np.column_stack((np.full(closes.shape[0], reference_price), closes[:, :-1]))
    candle_open = previous
    candle_body_high = np.maximum(candle_open, closes)
    candle_body_low = np.minimum(candle_open, closes)
    high_paths = candle_body_high + selected[:, :, 0] * atr_now
    low_paths = candle_body_low - selected[:, :, 1] * atr_now
    if not np.isfinite(high_paths).all() or not np.isfinite(low_paths).all():
        raise ForecastProductError("simulated_ohlc_paths_not_finite")
    return high_paths, low_paths


def derive_trade_plan(
    paths: np.ndarray,
    *,
    timestamps: list[Any],
    reference_price: float,
    direction: str,
    entry_price: float,
    stop_pips: float,
    target_pips: float,
    pip_size: float = 0.0001,
    round_trip_cost_pips: float = 1.2,
    minimum_tp_before_sl_probability: float = DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY,
    minimum_net_reward_risk: float = 1.25,
    high_paths: np.ndarray | None = None,
    low_paths: np.ndarray | None = None,
) -> dict[str, Any]:
    """Derive a research trade plan from simulated price paths and first touches.

    If high_paths and low_paths are supplied, barriers are checked against
    simulated candle ranges. A same-candle double touch is marked ambiguous.
    Without them, outcomes use sampled closes only. The round_trip_cost_pips input is deducted from gross reward/risk; users
    must calibrate spread, commission and slippage for their broker. Use
    score_ohlc_barrier_outcome for historical candle-level first-touch checks.
    """
    values, iso_times = _validate_paths(paths, timestamps)
    if direction not in {"BUY", "SELL"}:
        raise ForecastProductError("direction_must_be_BUY_or_SELL")
    numeric = (reference_price, entry_price, stop_pips, target_pips, pip_size,
               round_trip_cost_pips, minimum_tp_before_sl_probability, minimum_net_reward_risk)
    if not all(np.isfinite(v) for v in numeric):
        raise ForecastProductError("trade_plan_inputs_must_be_finite")
    if reference_price <= 0 or entry_price <= 0 or pip_size <= 0 or stop_pips <= 0 or target_pips <= 0:
        raise ForecastProductError("prices_and_barrier_distances_must_be_positive")
    if round_trip_cost_pips < 0 or not 0 < minimum_tp_before_sl_probability <= 1 or minimum_net_reward_risk <= 0:
        raise ForecastProductError("invalid_cost_or_trade_threshold")
    sign = 1.0 if direction == "BUY" else -1.0
    stop = entry_price - sign*stop_pips*pip_size
    target = entry_price + sign*target_pips*pip_size
    use_ohlc = high_paths is not None or low_paths is not None
    if use_ohlc:
        highs = np.asarray(high_paths, dtype=float)
        lows = np.asarray(low_paths, dtype=float)
        if highs.shape != values.shape or lows.shape != values.shape:
            raise ForecastProductError("simulated_high_low_paths_must_match_close_path_shape")
        if not np.isfinite(highs).all() or not np.isfinite(lows).all() or (highs < lows).any():
            raise ForecastProductError("simulated_high_low_paths_must_be_finite_and_ordered")
    else:
        highs = lows = None
    # Vectorise the first-touch scan across all paths. The first event in
    # each row is identical to the original ordered Python loop: a same-bar
    # double touch remains ambiguous, and later touches are ignored.
    if use_ohlc:
        if direction == "BUY":
            tp_hits = highs >= target
            sl_hits = lows <= stop
        else:
            tp_hits = lows <= target
            sl_hits = highs >= stop
    elif direction == "BUY":
        tp_hits = values >= target
        sl_hits = values <= stop
    else:
        tp_hits = values <= target
        sl_hits = values >= stop

    any_event = tp_hits | sl_hits
    has_event = np.any(any_event, axis=1)
    first_event_index = np.argmax(any_event, axis=1)
    rows = np.arange(values.shape[0])
    first_tp = tp_hits[rows, first_event_index] & has_event
    first_sl = sl_hits[rows, first_event_index] & has_event
    ambiguous_count = int(np.count_nonzero(first_tp & first_sl))
    tp_count = int(np.count_nonzero(first_tp & ~first_sl))
    sl_count = int(np.count_nonzero(first_sl & ~first_tp))
    count = int(values.shape[0])
    unresolved_count = count - ambiguous_count - tp_count - sl_count
    p_tp = tp_count / count
    p_sl = sl_count / count
    p_ambiguous = ambiguous_count / count
    p_unresolved = unresolved_count / count
    net_reward = target_pips-round_trip_cost_pips
    net_risk = stop_pips+round_trip_cost_pips
    rr = net_reward/net_risk if net_risk > 0 else float("-inf")
    # Unresolved and ambiguous simulations are not counted as TP-first.
    eligible = p_tp >= minimum_tp_before_sl_probability and rr >= minimum_net_reward_risk and net_reward > 0
    return {
        "status": "candidate" if eligible else "no_trade",
        "direction": direction,
        "entry": float(entry_price),
        "stop_loss": float(stop),
        "take_profit": float(target),
        "stop_distance_pips": float(stop_pips),
        "target_distance_pips": float(target_pips),
        "round_trip_cost_assumption_pips": float(round_trip_cost_pips),
        "net_reward_risk": float(rr),
        "probability_tp_before_sl": float(p_tp),
        "probability_sl_before_tp": float(p_sl),
        "probability_ambiguous": float(p_ambiguous),
        "probability_unresolved": float(p_unresolved),
        "simulation_count": int(count),
        "outcome_method": "empirical_atr_normalised_simulated_ohlc_ranges" if use_ohlc else "sampled_simulated_closes_only",
        "intrabar_order_observable": False,
        "decision_rule": {
            "minimum_tp_before_sl_probability": minimum_tp_before_sl_probability,
            "minimum_net_reward_risk": minimum_net_reward_risk,
        },
        "warning": "research_only; validate path calibration, executable bid/ask, spread, commission and slippage before use",
    }


def score_timestamped_forecast(
    forecast_path: list[dict[str, Any]],
    actual_prices: pd.Series,
    *,
    reference_price: float,
) -> dict[str, Any]:
    """Score one frozen forecast against actuals at matching timestamps."""
    if not forecast_path or not isinstance(actual_prices, pd.Series) or actual_prices.empty:
        raise ForecastProductError("forecast_and_actual_series_required")
    if not np.isfinite(reference_price) or reference_price <= 0:
        raise ForecastProductError("reference_price_must_be_positive_and_finite")
    actual = actual_prices.copy()
    actual.index = pd.to_datetime(actual.index, utc=True, errors="coerce")
    actual = pd.to_numeric(actual, errors="coerce")
    actual = actual.loc[actual.index.notna() & np.isfinite(actual)].sort_index()
    if actual.index.has_duplicates:
        actual = actual[~actual.index.duplicated(keep="last")]
    rows = []
    for item in forecast_path:
        stamp = _utc(item["timestamp"])
        if stamp not in actual.index:
            continue
        observed = float(actual.loc[stamp])
        median = float(item["median_price"])
        if not np.isfinite(median) or median <= 0 or observed <= 0:
            continue
        row = {"timestamp": stamp.isoformat(), "actual_price": observed,
               "median_price": median, "absolute_error_pips": abs(median-observed)*10000.0,
               "signed_error_pips": (median-observed)*10000.0,
               "direction_correct": bool((median > reference_price) == (observed > reference_price))}
        probability_up = item.get("probability_up")
        if probability_up is not None:
            probability_up = float(probability_up)
            if not np.isfinite(probability_up) or not 0.0 <= probability_up <= 1.0:
                raise ForecastProductError("probability_up_must_be_between_zero_and_one")
            row["probability_up"] = probability_up
            row["actual_up"] = bool(observed > reference_price)
        for level in (50, 90):
            lower, upper = item.get(f"lower_{level}"), item.get(f"upper_{level}")
            if lower is not None and upper is not None:
                row[f"covered_{level}"] = bool(float(lower) <= observed <= float(upper))
        rows.append(row)
    if not rows:
        raise ForecastProductError("no_actual_prices_at_forecast_timestamps")
    result = {
        "status": "provisional" if len(rows) < 30 else "evaluated",
        "matched_timestamps": len(rows),
        "mae_pips": float(np.mean([r["absolute_error_pips"] for r in rows])),
        "rmse_pips": float(np.sqrt(np.mean([r["signed_error_pips"]**2 for r in rows]))),
        "mean_signed_error_pips": float(np.mean([r["signed_error_pips"] for r in rows])),
        "directional_accuracy": float(np.mean([r["direction_correct"] for r in rows])),
        "timestamp_scores": rows,
    }
    for level in (50, 90):
        key = f"covered_{level}"
        available = [r[key] for r in rows if key in r]
        if available:
            result[f"interval_{level}_coverage"] = float(np.mean(available))
            result[f"interval_{level}_nominal"] = level/100.0

    probability_rows = [r for r in rows if "probability_up" in r]
    if probability_rows:
        probabilities = np.asarray([r["probability_up"] for r in probability_rows], dtype=float)
        labels = np.asarray([r["actual_up"] for r in probability_rows], dtype=float)
        clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
        result["probability_scoring"] = {
            "sample_count": int(len(probability_rows)),
            "brier_score": float(np.mean((probabilities - labels) ** 2)),
            "log_loss": float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))),
            "calibration_bins": [],
            "target": "actual_price_above_reference_at_each_forecast_timestamp",
        }
        for lower in np.linspace(0.0, 0.8, 5):
            upper = lower + 0.2
            mask = (probabilities >= lower) & ((probabilities < upper) if upper < 1.0 else (probabilities <= upper))
            if mask.any():
                result["probability_scoring"]["calibration_bins"].append({
                    "lower_probability": float(lower),
                    "upper_probability": float(upper),
                    "sample_count": int(mask.sum()),
                    "mean_forecast_probability": float(probabilities[mask].mean()),
                    "observed_up_frequency": float(labels[mask].mean()),
                })
    return result



def score_ohlc_barrier_outcome(
    candles: pd.DataFrame,
    *,
    entry_timestamp: Any,
    direction: str,
    entry_price: float,
    stop_pips: float,
    target_pips: float,
    pip_size: float = 0.0001,
    max_bars: int | None = None,
    include_entry_timestamp_candle: bool = False,
) -> dict[str, Any]:
    """Score one historical barrier setup using subsequent OHLC candles.

    By default only candles strictly after entry_timestamp are considered.
    Set include_entry_timestamp_candle=True when entry occurs at the opening
    instant of the candle indexed by that timestamp. If one candle's high/low
    range touches both barriers, intrabar ordering is unknowable from
    OHLC; this function applies a conservative stop-first classification and
    reports the ambiguous count separately. The result is a single historical
    setup outcome, not a probability estimate.
    """
    if not isinstance(candles, pd.DataFrame) or not {"high", "low"}.issubset(candles.columns):
        raise ForecastProductError("ohlc_candles_require_high_low_columns")
    if direction not in {"BUY", "SELL"}:
        raise ForecastProductError("direction_must_be_BUY_or_SELL")
    numeric = (entry_price, stop_pips, target_pips, pip_size)
    if not all(np.isfinite(v) for v in numeric) or entry_price <= 0 or min(stop_pips, target_pips, pip_size) <= 0:
        raise ForecastProductError("ohlc_barrier_inputs_must_be_positive_and_finite")
    if max_bars is not None and max_bars < 1:
        raise ForecastProductError("max_bars_must_be_positive")

    frame = candles.copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame["high"] = pd.to_numeric(frame["high"], errors="coerce")
    frame["low"] = pd.to_numeric(frame["low"], errors="coerce")
    if "open" in frame:
        frame["open"] = pd.to_numeric(frame["open"], errors="coerce")
    frame = frame.loc[frame.index.notna()].sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    time_mask = frame.index >= _utc(entry_timestamp) if include_entry_timestamp_candle else frame.index > _utc(entry_timestamp)
    frame = frame.loc[time_mask & np.isfinite(frame["high"]) & np.isfinite(frame["low"])]
    if (frame["high"] < frame["low"]).any():
        raise ForecastProductError("ohlc_high_must_be_greater_than_or_equal_to_low")
    if max_bars is not None:
        frame = frame.iloc[:max_bars]

    sign = 1.0 if direction == "BUY" else -1.0
    stop = float(entry_price - sign * stop_pips * pip_size)
    target = float(entry_price + sign * target_pips * pip_size)
    ambiguous = 0
    outcome = "unresolved"
    observed = 0
    exit_price = None
    gap_through_barrier = False
    gap_slippage_pips = 0.0
    gap_price_improvement_pips = 0.0
    for timestamp, candle in frame.iterrows():
        observed += 1
        high, low = float(candle["high"]), float(candle["low"])
        # Opening gaps occur before the candle's intrabar range. When open is
        # available, score a barrier crossed at the open before testing highs/lows.
        open_price = float(candle["open"]) if "open" in frame and pd.notna(candle["open"]) else None
        if open_price is not None:
            if direction == "BUY" and open_price <= stop:
                outcome, exit_price, gap_through_barrier = "sl_gap", open_price, True
                gap_slippage_pips = max(0.0, (stop-open_price)/pip_size)
                break
            if direction == "BUY" and open_price >= target:
                outcome, exit_price, gap_through_barrier = "tp_gap", open_price, True
                gap_price_improvement_pips = max(0.0, (open_price-target)/pip_size)
                break
            if direction == "SELL" and open_price >= stop:
                outcome, exit_price, gap_through_barrier = "sl_gap", open_price, True
                gap_slippage_pips = max(0.0, (open_price-stop)/pip_size)
                break
            if direction == "SELL" and open_price <= target:
                outcome, exit_price, gap_through_barrier = "tp_gap", open_price, True
                gap_price_improvement_pips = max(0.0, (target-open_price)/pip_size)
                break
        tp_hit = high >= target if direction == "BUY" else low <= target
        sl_hit = low <= stop if direction == "BUY" else high >= stop
        if tp_hit and sl_hit:
            ambiguous += 1
            outcome, exit_price = "sl_first_conservative_ambiguous", stop
            break
        if tp_hit:
            outcome, exit_price = "tp_first", target
            break
        if sl_hit:
            outcome, exit_price = "sl_first", stop
            break
    return {
        "status": "scored" if outcome != "unresolved" else "unresolved",
        "direction": direction,
        "entry_timestamp": _utc(entry_timestamp).isoformat(),
        "entry_price": float(entry_price),
        "stop_loss": stop,
        "take_profit": target,
        "outcome": outcome,
        "realised_exit_price": float(exit_price) if exit_price is not None else None,
        "gap_through_barrier": bool(gap_through_barrier),
        "gap_slippage_pips": float(gap_slippage_pips),
        "gap_price_improvement_pips": float(gap_price_improvement_pips),
        "ambiguous_candles": int(ambiguous),
        "candles_examined": int(observed),
        "last_examined_timestamp": frame.index[observed - 1].isoformat() if observed else None,
        "method": "historical_ohlc_barrier_touch_open_gap_first_conservative_same_candle_stop_first",
        "entry_timestamp_candle_included": bool(include_entry_timestamp_candle),
        "probability_interpretation": "single_realised_setup_outcome_not_a_probability",
    }



def evaluate_walk_forward_archive(
    forecasts: list[dict[str, Any]],
    actual_prices: pd.Series,
) -> dict[str, Any]:
    """Evaluate frozen chronological forecasts by lead step against exact actuals.

    Each archive item must contain forecast_origin, reference_price and a
    forecast_path list. No model is refit here: this scores already-frozen
    forecasts, so callers are responsible for creating them without lookahead.
    Results are grouped by forecast lead (bar number), not calendar duration.
    Overlapping origins are retained and should be treated as correlated samples.
    """
    if not forecasts or not isinstance(actual_prices, pd.Series) or actual_prices.empty:
        raise ForecastProductError("forecast_archive_and_actual_series_required")
    actual = actual_prices.copy()
    actual.index = pd.to_datetime(actual.index, utc=True, errors="coerce")
    actual = pd.to_numeric(actual, errors="coerce")
    actual = actual.loc[actual.index.notna() & np.isfinite(actual) & (actual > 0)].sort_index()
    if actual.index.has_duplicates:
        actual = actual[~actual.index.duplicated(keep="last")]

    by_horizon: dict[int, list[dict[str, Any]]] = {}
    forecasts_used = 0
    for forecast in sorted(forecasts, key=lambda item: _utc(item["forecast_origin"])):
        origin = _utc(forecast["forecast_origin"])
        reference = float(forecast["reference_price"])
        path = forecast.get("forecast_path")
        if not np.isfinite(reference) or reference <= 0 or not isinstance(path, list) or not path:
            raise ForecastProductError("archive_item_requires_positive_reference_and_nonempty_path")
        matched_any = False
        previous_stamp = origin
        for lead, point in enumerate(path, start=1):
            stamp = _utc(point["timestamp"])
            if stamp <= origin or stamp <= previous_stamp:
                raise ForecastProductError("archive_forecast_timestamps_must_follow_origin_and_increase")
            previous_stamp = stamp
            if stamp not in actual.index:
                continue
            observed = float(actual.loc[stamp])
            median = float(point["median_price"])
            if not np.isfinite(median) or median <= 0:
                raise ForecastProductError("archive_median_price_must_be_positive_and_finite")
            row = {
                "forecast_origin":origin.isoformat(),
                "timestamp":stamp.isoformat(),
                "actual": observed,
                "median": median,
                "reference": reference,
                "absolute_error_pips": abs(median - observed) * 10000.0,
                "signed_error_pips": (median - observed) * 10000.0,
                "naive_absolute_error_pips": abs(reference - observed) * 10000.0,
                "direction_correct": bool((median > reference) == (observed > reference)),
            }
            probability = point.get("probability_up")
            if probability is not None:
                probability = float(probability)
                if not np.isfinite(probability) or not 0 <= probability <= 1:
                    raise ForecastProductError("archive_probability_up_must_be_between_zero_and_one")
                row["probability_up"] = probability
                row["actual_up"] = float(observed > reference)
                row["baseline_probability_up"] = forecast.get("baseline_probability_up")
                row["baseline_probability_method"] = forecast.get("baseline_probability_method")
            for level in (50, 90):
                lower, upper = point.get(f"lower_{level}"), point.get(f"upper_{level}")
                if lower is not None and upper is not None:
                    lower, upper = float(lower), float(upper)
                    if not np.isfinite([lower, upper]).all() or lower > upper:
                        raise ForecastProductError("archive_interval_bounds_invalid")
                    row[f"lower_{level}"] = lower
                    row[f"upper_{level}"] = upper
                    row[f"covered_{level}"] = bool(lower <= observed <= upper)
            by_horizon.setdefault(lead, []).append(row)
            matched_any = True
        forecasts_used += int(matched_any)

    if not by_horizon:
        raise ForecastProductError("no_archive_forecasts_matched_actual_timestamps")

    metrics: dict[str, Any] = {}
    for lead, rows in sorted(by_horizon.items()):
        errors = np.asarray([row["signed_error_pips"] for row in rows], dtype=float)
        naive_errors = np.asarray([row["naive_absolute_error_pips"] for row in rows], dtype=float)
        mae = float(np.mean(np.abs(errors)))
        naive_mae = float(naive_errors.mean())
        item: dict[str, Any] = {
            "sample_count": len(rows),
            "status": "provisional" if len(rows) < 30 else "evaluated",
            "mae_pips": mae,
            "rmse_pips": float(np.sqrt(np.mean(errors ** 2))),
            "mean_signed_error_pips": float(errors.mean()),
            "naive_random_walk_mae_pips": naive_mae,
            "mae_skill_vs_random_walk": float(1.0 - mae / naive_mae) if naive_mae > 0 else None,
            "directional_accuracy": float(np.mean([row["direction_correct"] for row in rows])),
        }
        for level in (50, 90):
            available = [row[f"covered_{level}"] for row in rows if f"covered_{level}" in row]
            if available:
                item[f"interval_{level}_coverage"] = float(np.mean(available))
                item[f"interval_{level}_nominal"] = level / 100.0
        probability_rows = [row for row in rows if "probability_up" in row]
        if probability_rows:
            probabilities = np.asarray([row["probability_up"] for row in probability_rows], dtype=float)
            labels = np.asarray([row["actual_up"] for row in probability_rows], dtype=float)
            clipped = np.clip(probabilities, 1e-6, 1.0 - 1e-6)
            item["brier_score"] = float(np.mean((probabilities - labels) ** 2))
            item["log_loss"] = float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)))
            item["probability_sample_count"] = int(len(probability_rows))
            baseline_rows=[
                row for row in probability_rows
                if row.get("baseline_probability_up") is not None
                and np.isfinite(float(row["baseline_probability_up"]))
                and 0.0<=float(row["baseline_probability_up"])<=1.0
            ]
            if baseline_rows:
                baseline_p=np.clip(
                    np.asarray([float(row["baseline_probability_up"]) for row in baseline_rows]),
                    1e-6,1.0-1e-6,
                )
                baseline_y=np.asarray([row["actual_up"] for row in baseline_rows],dtype=float)
                model_p=np.clip(
                    np.asarray([row["probability_up"] for row in baseline_rows]),
                    1e-6,1.0-1e-6,
                )
                baseline_brier=float(np.mean((baseline_p-baseline_y)**2))
                model_brier=float(np.mean((model_p-baseline_y)**2))
                baseline_log_loss=float(-np.mean(
                    baseline_y*np.log(baseline_p)+(1.0-baseline_y)*np.log(1.0-baseline_p)
                ))
                model_log_loss=float(-np.mean(
                    baseline_y*np.log(model_p)+(1.0-baseline_y)*np.log(1.0-model_p)
                ))
                item["probability_baseline"]={
                    "method":"origin_specific_training_prevalence_same_horizon",
                    "fallback_50_50_count":int(sum(
                        row.get("baseline_probability_method")=="fixed_50_50_insufficient_training_history"
                        for row in baseline_rows
                    )),
                    "sample_count":len(baseline_rows),
                    "brier_score":baseline_brier,
                    "log_loss":baseline_log_loss,
                    "brier_skill_vs_training_prevalence":float(1.0-model_brier/baseline_brier) if baseline_brier>0 else None,
                    "log_loss_skill_vs_training_prevalence":float(1.0-model_log_loss/baseline_log_loss) if baseline_log_loss>0 else None,
                }
            else:
                item["probability_baseline"]={"status":"unavailable","reason":"archive_training_baseline_missing"}

        # Chronological split-conformal calibration: fit only on the earlier
        # half of origins, then score the later untouched half for each lead.
        conformal_results={}
        ordered_rows=sorted(rows,key=lambda row:row["forecast_origin"])
        split=len(ordered_rows)//2
        calibration_rows=ordered_rows[:split]
        evaluation_rows=ordered_rows[split:]
        for level in (50,90):
            key_lower,key_upper=f"lower_{level}",f"upper_{level}"
            calibration_partition=[
                {"actual":row["actual"],"lower":row[key_lower],"upper":row[key_upper]}
                for row in calibration_rows if key_lower in row and key_upper in row
            ]
            evaluation_partition=[
                row for row in evaluation_rows if key_lower in row and key_upper in row
            ]
            fitted=fit_split_conformal_interval_adjustment(
                calibration_partition,nominal_coverage=level/100.0,minimum_samples=30,
            )
            if fitted.get("adjustment") is None or not evaluation_partition:
                conformal_results[str(level)]={
                    "status":fitted["status"],"calibration_sample_count":len(calibration_partition),
                    "evaluation_sample_count":len(evaluation_partition),
                    "nominal_coverage":level/100.0,
                }
                continue
            adjustment=float(fitted["adjustment"])
            raw_covered=[]; adjusted_covered=[]; raw_width=[]; adjusted_width=[]
            for row in evaluation_partition:
                lower,upper=float(row[key_lower]),float(row[key_upper])
                adjusted_lower,adjusted_upper=apply_split_conformal_interval_adjustment(lower,upper,adjustment)
                actual_value=float(row["actual"])
                raw_covered.append(lower<=actual_value<=upper)
                adjusted_covered.append(adjusted_lower<=actual_value<=adjusted_upper)
                raw_width.append(upper-lower)
                adjusted_width.append(adjusted_upper-adjusted_lower)
            conformal_results[str(level)]={
                "status":"chronological_holdout_evaluated",
                "method":"split_conformal_symmetric_interval_adjustment",
                "nominal_coverage":level/100.0,
                "calibration_sample_count":len(calibration_partition),
                "evaluation_sample_count":len(evaluation_partition),
                "adjustment_price":adjustment,
                "adjustment_pips":adjustment*10000.0,
                "raw_holdout_coverage":float(np.mean(raw_covered)),
                "conformal_holdout_coverage":float(np.mean(adjusted_covered)),
                "raw_mean_interval_width_pips":float(np.mean(raw_width)*10000.0),
                "conformal_mean_interval_width_pips":float(np.mean(adjusted_width)*10000.0),
                "warning":"Calibration and evaluation are chronological partitions of this historical archive. Financial time-series dependence and overlapping origins weaken classical exchangeability guarantees; this is research evidence, not a live calibration guarantee.",
            }
        item["split_conformal_calibration"]=conformal_results
        metrics[str(lead)] = item

    return {
        "status": "provisional" if sum(len(v) for v in by_horizon.values()) < 30 else "evaluated",
        "forecasts_with_at_least_one_match": forecasts_used,
        "matched_forecast_points": int(sum(len(v) for v in by_horizon.values())),
        "horizon_unit": "forecast_bars",
        "horizons": metrics,
        "method": "frozen_forecast_archive_exact_timestamp_scoring",
        "limitations": [
            "This function scores forecasts; it does not create the walk-forward train/test splits.",
            "Forecast origins may overlap, so samples across origins are statistically dependent.",
            "Use point-in-time data and refit only on observations available before each forecast origin.",
        ],
    }

def fit_split_conformal_interval_adjustment(
    calibration_records: list[dict[str, Any]],
    *,
    nominal_coverage: float = 0.90,
    minimum_samples: int = 30,
) -> dict[str, Any]:
    """Fit a symmetric split-conformal interval adjustment on a calibration set.

    Each record requires actual, lower and upper values for the same horizon.
    The caller MUST supply a chronological calibration partition whose
    observations were not used to fit the forecast model or select features.
    This function never evaluates its own calibration set as final test data.
    """
    if not 0.0 < nominal_coverage < 1.0 or minimum_samples < 1:
        raise ForecastProductError("invalid_conformal_coverage_or_minimum_samples")
    if not isinstance(calibration_records, list):
        raise ForecastProductError("conformal_calibration_records_must_be_a_list")
    scores=[]
    for row in calibration_records:
        try:
            actual=float(row["actual"])
            lower=float(row["lower"])
            upper=float(row["upper"])
        except (KeyError,TypeError,ValueError) as exc:
            raise ForecastProductError("conformal_record_requires_actual_lower_upper") from exc
        if not np.isfinite([actual,lower,upper]).all() or lower>upper:
            raise ForecastProductError("conformal_record_values_must_be_finite_and_ordered")
        # Signed interval nonconformity permits both expansion and shrinkage.
        scores.append(max(lower-actual,actual-upper))
    n=len(scores)
    if n<minimum_samples:
        return {
            "status":"insufficient_calibration_sample",
            "sample_count":n,"minimum_samples":minimum_samples,
            "nominal_coverage":nominal_coverage,"adjustment":None,
            "warning":"No interval adjustment is fitted from an undersized calibration set.",
        }
    ordered=np.sort(np.asarray(scores,dtype=float))
    rank=min(n,max(1,int(np.ceil((n+1)*nominal_coverage))))
    adjustment=float(ordered[rank-1])
    return {
        "status":"fitted_on_supplied_calibration_partition",
        "method":"split_conformal_symmetric_interval_adjustment",
        "sample_count":n,"nominal_coverage":nominal_coverage,
        "finite_sample_rank_1_based":rank,"adjustment":adjustment,
        "calibration_score_mean":float(np.mean(ordered)),
        "warning":"Apply only to later untouched forecasts at the same horizon/timeframe; do not score on this calibration partition.",
    }


def apply_split_conformal_interval_adjustment(
    lower: float, upper: float, adjustment: float,
) -> tuple[float,float]:
    """Apply a fitted conformal margin while preserving ordered interval bounds."""
    if not np.isfinite([lower,upper,adjustment]).all() or lower>upper:
        raise ForecastProductError("conformal_application_requires_finite_ordered_bounds")
    width=float(upper-lower)
    # Prevent a negative conformal score from reversing or collapsing bounds.
    margin=max(float(adjustment),-0.499999*width)
    return float(lower-margin),float(upper+margin)
