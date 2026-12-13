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



def _actual_event_ohlc(
    future_bars: np.ndarray,
    upper: float,
    lower: float,
) -> str:
    """Determine OHLC first touch without inventing intrabar barrier order.

    Each row is [open, high, low, close]. A gap through a barrier is observed
    at the open. If neither barrier is crossed at the open and both horizontal
    barriers are crossed within the same candle, the event is ambiguous.
    """
    bars = np.asarray(future_bars, dtype=float)
    if bars.ndim != 2 or bars.shape[1] != 4:
        raise ValueError("ohlc_event_bars_must_have_four_columns")
    if not np.isfinite(bars).all():
        raise ValueError("ohlc_event_bars_must_be_finite")
    for open_price, high_price, low_price, close_price in bars:
        if min(open_price, high_price, low_price, close_price) <= 0:
            raise ValueError("ohlc_event_prices_must_be_positive")
        if high_price < max(open_price, close_price, low_price):
            raise ValueError("ohlc_event_high_inconsistent")
        if low_price > min(open_price, close_price, high_price):
            raise ValueError("ohlc_event_low_inconsistent")

        # A gap is known at the open, so it precedes all intrabar touches.
        if open_price >= upper:
            return "buy"
        if open_price <= lower:
            return "sell"

        hit_up = high_price >= upper
        hit_down = low_price <= lower
        if hit_up and hit_down:
            return "ambiguous"
        if hit_up:
            return "buy"
        if hit_down:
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


def _cusum_event_origins(
    prices: np.ndarray,
    *,
    min_train: int,
    horizon_bars: int,
    volatility_lookback: int = 168,
    threshold_multiplier: float = 1.0,
) -> tuple[list[int], dict[str, Any]]:
    """Select AFML-style CUSUM events using only volatility known at each origin.

    The latest observed return at each origin is compared with a threshold
    derived from the preceding rolling volatility window. Positive/negative
    cumulative sums reset when an event is triggered. Event origins are then
    spaced by at least the forecast horizon so scored outcomes do not overlap.
    """
    close = np.asarray(prices, dtype=float)
    if (
        not np.isfinite(close).all()
        or np.any(close <= 0)
    ):
        raise ValueError("cusum_prices_must_be_finite_and_positive")
    if min_train < 1 or horizon_bars < 1:
        raise ValueError("cusum_train_and_horizon_must_be_positive")
    if volatility_lookback < 24:
        raise ValueError("cusum_volatility_lookback_too_short")
    if not np.isfinite(threshold_multiplier) or threshold_multiplier <= 0:
        raise ValueError("cusum_threshold_multiplier_must_be_positive")

    log_returns = np.diff(np.log(close))
    first_origin = max(int(min_train), int(volatility_lookback) + 2)
    last_origin = len(close) - int(horizon_bars)
    if first_origin >= last_origin:
        return [], {
            "candidate_event_count": 0,
            "horizon_spaced_event_count": 0,
            "deoverlap_discarded_count": 0,
            "status": "insufficient_history_for_cusum_sampling",
        }

    positive_sum = 0.0
    negative_sum = 0.0
    candidate_origins = []
    for origin in range(first_origin, last_origin):
        # At origin, close[origin - 1] is the latest completed market price.
        # The return ending at that close is log_returns[origin - 2].
        current_return_index = origin - 2
        history_end = current_return_index
        history_start = max(0, history_end - int(volatility_lookback))
        prior_returns = log_returns[history_start:history_end]
        if len(prior_returns) < 24:
            continue
        sigma = float(np.std(prior_returns, ddof=1))
        if not np.isfinite(sigma) or sigma <= 1e-12:
            continue
        threshold = float(threshold_multiplier) * sigma
        observed_return = float(log_returns[current_return_index])
        positive_sum = max(0.0, positive_sum + observed_return)
        negative_sum = min(0.0, negative_sum + observed_return)
        if positive_sum >= threshold or negative_sum <= -threshold:
            candidate_origins.append(origin)
            positive_sum = 0.0
            negative_sum = 0.0

    spaced = []
    last_selected = None
    for origin in candidate_origins:
        if last_selected is None or origin - last_selected >= int(horizon_bars):
            spaced.append(origin)
            last_selected = origin

    return spaced, {
        "status": "available" if spaced else "no_cusum_events",
        "candidate_event_count": len(candidate_origins),
        "horizon_spaced_event_count": len(spaced),
        "deoverlap_discarded_count": len(candidate_origins) - len(spaced),
        "volatility_lookback_bars": int(volatility_lookback),
        "threshold_multiplier": float(threshold_multiplier),
        "threshold_method": "prior_rolling_std_of_one_bar_log_returns",
        "event_clock": "symmetric_cumulative_sum",
        "no_forward_fill_or_future_volatility": True,
        "label_concurrency_policy": "selected_origins_spaced_at_least_horizon_bars",
        "selected_event_average_uniqueness": 1.0,
        "uniqueness_sample_weights_applied": False,
        "uniqueness_note": (
            "Selected event outcome windows do not overlap after horizon spacing; "
            "AFML uniqueness weights would be constant one for this validation sample."
        ),
    }

def walk_forward_outcome_validation(
    candles: pd.DataFrame, timeframe: str, *, horizon_bars: int = 24,
    target_pips: float = 10.0, adverse_pips: float = 10.0,
    max_origins: int = 100, min_train: int = 300, simulations: int = 3000,
    seed: int = 1729, barrier_mode: str = "fixed_pips",
    profit_taking_multiplier: float = 1.0,
    stop_loss_multiplier: float = 1.0,
    volatility_lookback: int = 168,
    origin_sampling: str = "horizon_spaced",
    cusum_threshold_multiplier: float = 1.0,
    cusum_volatility_lookback: int = 168,
    event_price_mode: str = "close_only",
) -> dict[str, Any]:
    """Fit only past closes and score fixed or volatility-scaled triple barriers.

    Origins can be horizon-spaced or CUSUM sampled. Historical first touches
    can use closes or OHLC bars, with same-bar dual touches excluded as
    ambiguous rather than assigned an invented touch order.
    """
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_candles_for_outcome_validation")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ForecastModelError("timestamps_must_be_unique_datetime_index")
    event_price_mode = str(event_price_mode).strip().lower()
    if event_price_mode not in {"close_only", "ohlc_ambiguous_excluded"}:
        raise ForecastModelError("unsupported_event_price_mode")
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(float)
    good = np.isfinite(close) & (close > 0)
    event_bars = None
    if event_price_mode == "ohlc_ambiguous_excluded":
        missing_ohlc = [column for column in ("open", "high", "low") if column not in frame]
        if missing_ohlc:
            raise ForecastModelError(
                "ohlc_event_mode_requires_open_high_low:" + ",".join(missing_ohlc)
            )
        ohlc_frame = frame[["open", "high", "low", "close"]].apply(
            pd.to_numeric, errors="coerce"
        )
        raw_ohlc = ohlc_frame.to_numpy(dtype=float)
        valid_ohlc = (
            np.isfinite(raw_ohlc).all(axis=1)
            & (raw_ohlc > 0).all(axis=1)
            & (raw_ohlc[:, 1] >= np.maximum.reduce(
                [raw_ohlc[:, 0], raw_ohlc[:, 3], raw_ohlc[:, 2]]
            ))
            & (raw_ohlc[:, 2] <= np.minimum(
                raw_ohlc[:, 0], raw_ohlc[:, 3]
            ))
        )
        if np.any(good & ~valid_ohlc):
            raise ForecastModelError("ohlc_event_mode_contains_invalid_candles")
        event_bars = raw_ohlc[good]
    close, dates = close[good], frame.index[good]
    if len(close) < min_train + horizon_bars + 1:
        raise ForecastModelError("insufficient_history_for_outcome_validation")
    pip = 0.0001
    barrier_mode = str(barrier_mode).strip().lower()
    if barrier_mode not in {"fixed_pips", "volatility_scaled"}:
        raise ForecastModelError("unsupported_barrier_mode")
    origin_sampling = str(origin_sampling).strip().lower()
    if origin_sampling not in {"horizon_spaced", "cusum"}:
        raise ForecastModelError("unsupported_origin_sampling")
    sampling_diagnostics: dict[str, Any] = {
        "status": "available",
        "method": origin_sampling,
    }
    if origin_sampling == "cusum":
        candidate_origins, sampling_diagnostics = _cusum_event_origins(
            close,
            min_train=min_train,
            horizon_bars=horizon_bars,
            volatility_lookback=cusum_volatility_lookback,
            threshold_multiplier=cusum_threshold_multiplier,
        )
    else:
        candidate_origins = list(
            range(min_train, len(close) - horizon_bars, max(1, horizon_bars))
        )
        sampling_diagnostics.update({
            "candidate_event_count": len(candidate_origins),
            "horizon_spaced_event_count": len(candidate_origins),
            "deoverlap_discarded_count": 0,
            "event_clock": "fixed_horizon_spacing",
            "no_forward_fill_or_future_volatility": True,
            "label_concurrency_policy": "selected_origins_spaced_at_least_horizon_bars",
            "selected_event_average_uniqueness": 1.0,
            "uniqueness_sample_weights_applied": False,
            "uniqueness_note": (
                "Outcome windows are non-overlapping by construction, so "
                "average-uniqueness weights would be constant one."
            ),
        })

    origins = list(candidate_origins)
    if len(origins) > max_origins:
        origins = origins[::int(np.ceil(len(origins) / max_origins))]
    rows, baseline_rows, rejects = [], [], {}
    ambiguous_event_count = 0
    baseline_ambiguous_event_origins: set[int] = set()
    for j, origin in enumerate(origins):
        train = close[:origin]
        ref = float(close[origin - 1])
        future = close[origin:origin + horizon_bars]
        future_bars = (
            event_bars[origin:origin + horizon_bars]
            if event_bars is not None else None
        )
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
            actual = (
                _actual_event_ohlc(future_bars, up, down)
                if future_bars is not None
                else _actual_event(future, ref, up, down)
            )
            if actual == "ambiguous":
                ambiguous_event_count += 1
                continue

            # Historical baseline events are reconstructed at their own origins.
            # Each event's volatility estimate uses only the price prefix available then.
            prior_events = []
            if origin_sampling == "cusum":
                prior_origins = [
                    past_origin for past_origin in candidate_origins
                    if past_origin + horizon_bars <= origin
                ]
            else:
                prior_origins = range(
                    max(1, min_train - horizon_bars),
                    origin - horizon_bars + 1,
                    horizon_bars,
                )
            for past_origin in prior_origins:
                past_ref = float(close[past_origin - 1])
                past_future = close[past_origin:past_origin + horizon_bars]
                past_future_bars = (
                    event_bars[past_origin:past_origin + horizon_bars]
                    if event_bars is not None else None
                )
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
                past_up = past_ref + past_target * pip
                past_down = past_ref - past_adverse * pip
                past_actual = (
                    _actual_event_ohlc(past_future_bars, past_up, past_down)
                    if past_future_bars is not None
                    else _actual_event(
                        past_future, past_ref, past_up, past_down
                    )
                )
                if past_actual == "ambiguous":
                    baseline_ambiguous_event_origins.add(int(past_origin))
                    continue
                prior_events.append(past_actual)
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
                "event_price_mode": event_price_mode,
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
            "expanding_window_afml_cusum_volatility_scaled_triple_barrier_walk_forward"
            if origin_sampling == "cusum" and barrier_mode == "volatility_scaled"
            else "expanding_window_afml_cusum_triple_barrier_walk_forward"
            if origin_sampling == "cusum"
            else "expanding_window_afml_volatility_scaled_triple_barrier_walk_forward"
            if barrier_mode == "volatility_scaled"
            else "expanding_window_first_passage_walk_forward_close_only"
        ),
        "origin_sampling": origin_sampling,
        "event_price_mode": event_price_mode,
        "ambiguous_event_count": ambiguous_event_count,
        "baseline_ambiguous_event_count": len(baseline_ambiguous_event_origins),
        "ambiguous_event_policy": (
            "same_bar_dual_horizontal_touch_excluded_from_scoring"
            if event_price_mode == "ohlc_ambiguous_excluded"
            else "close_only_first_touch"
        ),
        "sampling_diagnostics": sampling_diagnostics,
        "candidate_origins_before_max_origin_limit": len(candidate_origins),
        "origins_evaluated": len(origins),
        "event_definition": {
            "buy": (
                "upper profit-taking barrier first open/high touch"
                if event_price_mode == "ohlc_ambiguous_excluded"
                else "upper profit-taking barrier first close touch"
            ),
            "sell": (
                "lower stop-loss barrier first open/low touch"
                if event_price_mode == "ohlc_ambiguous_excluded"
                else "lower stop-loss barrier first close touch"
            ),
            "ambiguous": (
                "both horizontal barriers crossed within the same candle; excluded"
                if event_price_mode == "ohlc_ambiguous_excluded" else None
            ),
            "hold": "vertical time barrier reached before either horizontal barrier",
            "barrier_method": barrier_mode,
            "event_price_mode": event_price_mode,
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
            (
                "OHLC first touches use open/high/low. Same-bar dual touches are "
                "excluded because intrabar order is unresolved."
                if event_price_mode == "ohlc_ambiguous_excluded"
                else "Close-only first-touch labels; intrabar high/low touch order is unresolved."
            ),
            "Volatility-scaled barriers use trailing realised volatility, not option-implied volatility.",
            "The volatility-scaled barrier target is a research event definition, not a broker stop or take-profit instruction.",
            "Model probabilities remain Gaussian OU-conditional.",
            "Origin outcomes can still be serially dependent; intervals and significance tests are not provided.",
        ],
        "trading_enabled": False,
    }
