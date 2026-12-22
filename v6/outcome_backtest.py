"""Walk-forward scoring for model-conditional BUY/SELL/HOLD barrier probabilities."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd


OUTCOME_CLASSES = ("buy", "sell", "hold")
from scipy.optimize import minimize
from scipy.special import logsumexp

from .probabilistic_forecast import ForecastModelError, fit_adaptive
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



def _fit_multiclass_calibrator(
    rows: list[dict[str, Any]],
    *,
    minimum_samples: int = 40,
    minimum_class_samples: int = 5,
) -> dict[str, Any]:
    """Fit a regularized temperature-plus-class-bias calibrator on earlier OOS rows only."""
    if len(rows) < minimum_samples:
        return {"status": "insufficient_calibration_samples", "n": int(len(rows)),
                "minimum_samples": int(minimum_samples)}
    names = list(OUTCOME_CLASSES)
    actual = np.asarray([names.index(row["actual"]) for row in rows], dtype=int)
    counts = {name: int(np.sum(actual == i)) for i, name in enumerate(names)}
    if any(count < minimum_class_samples for count in counts.values()):
        return {"status": "insufficient_class_support", "n": int(len(rows)),
                "class_counts": counts, "minimum_class_samples": int(minimum_class_samples)}
    probabilities = np.asarray(
        [[row["probabilities"][name] for name in names] for row in rows], dtype=float
    )
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0.0)
            or np.any(probabilities > 1.0)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)):
        return {"status": "invalid_calibration_probabilities", "n": int(len(rows))}
    log_probabilities = np.log(np.clip(probabilities, 1e-6, 1.0))
    row_index = np.arange(len(rows))

    def objective(parameters: np.ndarray) -> float:
        scale = float(np.exp(parameters[0]))
        biases = np.asarray([parameters[1], parameters[2],
                             -parameters[1] - parameters[2]], dtype=float)
        logits = scale * log_probabilities + biases
        nll = float(np.mean(logsumexp(logits, axis=1) - logits[row_index, actual]))
        return nll + 0.05 * float(np.sum(parameters ** 2))

    fitted = minimize(
        objective, np.zeros(3, dtype=float), method="L-BFGS-B",
        bounds=((-1.0, 1.0), (-0.75, 0.75), (-0.75, 0.75)),
    )
    if not fitted.success or not np.isfinite(fitted.fun) or not np.isfinite(fitted.x).all():
        return {"status": "calibrator_optimization_failed", "n": int(len(rows)),
                "reason": str(fitted.message)[:200], "class_counts": counts}
    scale = float(np.exp(fitted.x[0]))
    biases = [float(fitted.x[1]), float(fitted.x[2]),
              float(-fitted.x[1] - fitted.x[2])]
    return {
        "status": "fitted",
        "method": "regularized_multiclass_temperature_scaling_with_class_bias",
        "n": int(len(rows)), "class_counts": counts,
        "temperature": float(1.0 / scale),
        "class_bias": dict(zip(names, biases)), "regularization": 0.05,
    }


def _apply_multiclass_calibrator(
    rows: list[dict[str, Any]], calibrator: dict[str, Any]
) -> list[dict[str, Any]]:
    """Apply a previously fitted calibrator without refitting on evaluation rows."""
    if calibrator.get("status") != "fitted":
        return []
    names = list(OUTCOME_CLASSES)
    temperature = float(calibrator["temperature"])
    biases = np.asarray([calibrator["class_bias"][name] for name in names], dtype=float)
    result = []
    for row in rows:
        raw = np.asarray([row["probabilities"][name] for name in names], dtype=float)
        logits = np.log(np.clip(raw, 1e-6, 1.0)) / temperature + biases
        calibrated = np.exp(logits - logsumexp(logits))
        result.append({**row, "probabilities": {
            name: float(calibrated[i]) for i, name in enumerate(names)
        }})
    return result


def _score_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {key: value for key, value in _score(rows).items() if key != "rows"}


def _blend_probability_rows(
    model_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    alpha: float,
) -> list[dict[str, Any]]:
    """Blend model probabilities with the point-in-time historical baseline."""
    if len(model_rows) != len(baseline_rows):
        raise ValueError("shrinkage_sample_alignment_invalid")
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("shrinkage_alpha_must_be_between_zero_and_one")
    names = list(OUTCOME_CLASSES)
    blended_rows = []
    for model_row, baseline_row in zip(model_rows, baseline_rows):
        if (model_row.get("origin") != baseline_row.get("origin")
                or model_row.get("actual") != baseline_row.get("actual")):
            raise ValueError("shrinkage_observations_not_paired")
        probabilities = {
            name: float(
                alpha * model_row["probabilities"][name]
                + (1.0 - alpha) * baseline_row["probabilities"][name]
            )
            for name in names
        }
        blended_rows.append({**model_row, "probabilities": probabilities})
    return blended_rows


def _select_baseline_shrinkage(
    calibration_rows: list[dict[str, Any]],
    calibration_baseline_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select a conservative model weight using only the earlier calibration block."""
    if len(calibration_rows) < 40 or len(calibration_rows) != len(calibration_baseline_rows):
        return {"status": "insufficient_shrinkage_training_sample",
                "n": int(len(calibration_rows))}
    grid = (0.70, 0.80, 0.90, 1.00)
    scores = []
    for alpha in grid:
        blended = _blend_probability_rows(
            calibration_rows, calibration_baseline_rows, alpha
        )
        score = _score_summary(blended)
        if score.get("status") == "evaluated":
            scores.append({
                "alpha": float(alpha),
                "multiclass_brier_score": float(score["multiclass_brier_score"]),
            })
    if not scores:
        return {"status": "shrinkage_selection_failed", "n": int(len(calibration_rows))}
    # Ties prefer the least-shrunk model, avoiding needless baseline dilution.
    selected = min(scores, key=lambda item: (
        item["multiclass_brier_score"], -item["alpha"]
    ))
    return {
        "status": "fitted",
        "method": "chronological_brier_selected_baseline_shrinkage",
        "n": int(len(calibration_rows)),
        "selected_alpha_model_weight": float(selected["alpha"]),
        "grid": list(grid),
        "training_scores": scores,
    }


def _paired_block_bootstrap_brier(
    candidate_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    *,
    block_length: int = 3,
    replicates: int = 1000,
    seed: int = 1729,
) -> dict[str, Any]:
    """Paired moving-block bootstrap of baseline-minus-candidate Brier loss."""
    if len(candidate_rows) != len(baseline_rows):
        return {"status": "invalid_sample_alignment"}
    n = len(candidate_rows)
    if n < max(6, 2 * int(block_length)):
        return {"status": "insufficient_samples", "n": int(n)}
    names = list(OUTCOME_CLASSES)

    def losses(rows: list[dict[str, Any]]) -> np.ndarray:
        actual = np.asarray([names.index(row["actual"]) for row in rows], dtype=int)
        probabilities = np.asarray(
            [[row["probabilities"][name] for name in names] for row in rows],
            dtype=float,
        )
        one_hot = np.eye(len(names))[actual]
        return np.sum((probabilities - one_hot) ** 2, axis=1)

    for candidate, baseline in zip(candidate_rows, baseline_rows):
        if candidate.get("origin") != baseline.get("origin") or candidate.get("actual") != baseline.get("actual"):
            return {"status": "invalid_paired_observations", "n": int(n)}
    improvement = losses(baseline_rows) - losses(candidate_rows)
    block = min(int(block_length), n)
    starts = np.arange(0, n - block + 1)
    rng = np.random.default_rng(seed)
    samples_per_replicate = int(np.ceil(n / block))
    bootstrap_means = np.empty(int(replicates), dtype=float)
    for replicate in range(int(replicates)):
        selected_starts = rng.choice(starts, size=samples_per_replicate, replace=True)
        indices = np.concatenate([
            np.arange(start, start + block) for start in selected_starts
        ])[:n]
        bootstrap_means[replicate] = float(np.mean(improvement[indices]))
    return {
        "status": "evaluated",
        "n": int(n),
        "block_length_event_origins": int(block),
        "block_duration_forecast_horizons": int(block),
        "replicates": int(replicates),
        "mean_brier_improvement": float(np.mean(improvement)),
        "confidence_interval_95": [
            float(np.quantile(bootstrap_means, 0.025)),
            float(np.quantile(bootstrap_means, 0.975)),
        ],
        "probability_candidate_better": float(np.mean(bootstrap_means > 0.0)),
        "interpretation": (
            "Positive improvement means candidate Brier loss is lower than the paired baseline. "
            "Three horizon-spaced event origins span three forecast horizons."
            if block == 3 else
            "Positive improvement means candidate Brier loss is lower than the paired baseline."
        ),
    }


def _calibration_evaluation(
    rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    *,
    minimum_samples: int = 80,
    initial_calibration_samples: int = 60,
    minimum_test_samples: int = 20,
) -> dict[str, Any]:
    """Run sequential calibration folds using only matured earlier OOS forecast rows."""
    if len(rows) != len(baseline_rows):
        return {"status": "invalid_sample_alignment",
                "forecast_sample_count": int(len(rows)),
                "baseline_sample_count": int(len(baseline_rows))}
    n = len(rows)
    previous_origin = None
    for row, baseline in zip(rows, baseline_rows):
        if row.get("origin") != baseline.get("origin") or row.get("actual") != baseline.get("actual"):
            return {"status": "invalid_sample_alignment",
                    "forecast_sample_count": int(n),
                    "baseline_sample_count": int(len(baseline_rows))}
        current_origin = str(row.get("origin") or "")
        if previous_origin is not None and current_origin <= previous_origin:
            return {"status": "non_chronological_forecast_rows", "n": int(n)}
        previous_origin = current_origin
    if n < minimum_samples:
        return {"status": "insufficient_chronological_samples", "n": int(n),
                "minimum_samples": int(minimum_samples), "calibrated_metrics": None,
                "note": "No calibrator was fitted and no zero-valued score is substituted."}

    initial = min(max(40, int(initial_calibration_samples)), n - minimum_test_samples)
    remaining = n - initial
    fold_count_target = min(3, max(1, remaining // minimum_test_samples))
    test_block_size = int(np.ceil(remaining / fold_count_target))
    segments: list[tuple[int, int]] = []
    start = initial
    while start < n:
        end = min(n, start + test_block_size)
        if 0 < n - end < minimum_test_samples and segments:
            segments[-1] = (segments[-1][0], n)
            break
        if end - start < minimum_test_samples:
            break
        segments.append((start, end))
        start = end
    if not segments:
        return {"status": "insufficient_rolling_test_windows", "n": int(n),
                "minimum_test_samples": int(minimum_test_samples),
                "calibrated_metrics": None}

    folds = []
    all_raw_test: list[dict[str, Any]] = []
    all_baseline_test: list[dict[str, Any]] = []
    all_calibrated_test: list[dict[str, Any]] = []
    calibrated_baseline_test: list[dict[str, Any]] = []
    all_shrinkage_test: list[dict[str, Any]] = []
    shrinkage_baseline_test: list[dict[str, Any]] = []

    def compare(candidate, baseline, candidate_rows, baseline_rows_for_comparison):
        cb, bb = candidate.get("multiclass_brier_score"), baseline.get("multiclass_brier_score")
        cl, bl = candidate.get("multiclass_log_loss"), baseline.get("multiclass_log_loss")
        return {
            "brier_skill_vs_historical_frequency":
                float(1.0 - cb / bb) if cb is not None and bb is not None and bb > 0 else None,
            "brier_improvement_vs_historical_frequency":
                float(bb - cb) if cb is not None and bb is not None else None,
            "log_loss_difference_vs_historical_frequency":
                float(cl - bl) if cl is not None and bl is not None else None,
            "paired_moving_block_bootstrap": _paired_block_bootstrap_brier(
                candidate_rows, baseline_rows_for_comparison,
                block_length=3, replicates=1000, seed=1729,
            ),
        }

    for fold_number, (fold_start, fold_end) in enumerate(segments, start=1):
        calibration_rows = rows[:fold_start]
        evaluation_rows = rows[fold_start:fold_end]
        evaluation_baseline = baseline_rows[fold_start:fold_end]
        calibrator = _fit_multiclass_calibrator(calibration_rows)
        raw_test = _score_summary(evaluation_rows)
        baseline_test = _score_summary(evaluation_baseline)
        all_raw_test.extend(evaluation_rows)
        all_baseline_test.extend(evaluation_baseline)
        if calibrator.get("status") == "fitted":
            calibrated_rows = _apply_multiclass_calibrator(evaluation_rows, calibrator)
            calibrated_test = _score_summary(calibrated_rows)
            all_calibrated_test.extend(calibrated_rows)
            calibrated_baseline_test.extend(evaluation_baseline)
            calibrated_comparison = compare(
                calibrated_test, baseline_test, calibrated_rows, evaluation_baseline
            )
        else:
            calibrated_rows = []
            calibrated_test = {"status": "not_available",
                               "reason": calibrator.get("status"), "n": 0}
            calibrated_comparison = None

        shrinkage_fit = _select_baseline_shrinkage(
            calibration_rows, baseline_rows[:fold_start]
        )
        if shrinkage_fit.get("status") == "fitted":
            shrinkage_rows = _blend_probability_rows(
                evaluation_rows, evaluation_baseline,
                shrinkage_fit["selected_alpha_model_weight"],
            )
            shrinkage_test = _score_summary(shrinkage_rows)
            all_shrinkage_test.extend(shrinkage_rows)
            shrinkage_baseline_test.extend(evaluation_baseline)
            shrinkage_comparison = compare(
                shrinkage_test, baseline_test, shrinkage_rows, evaluation_baseline
            )
        else:
            shrinkage_rows = []
            shrinkage_test = {"status": "not_available",
                              "reason": shrinkage_fit.get("status"), "n": 0}
            shrinkage_comparison = None

        folds.append({
            "fold": int(fold_number),
            "calibration_sample_count": int(len(calibration_rows)),
            "evaluation_sample_count": int(len(evaluation_rows)),
            "calibration_period": {
                "first_origin": calibration_rows[0]["origin"],
                "last_origin": calibration_rows[-1]["origin"],
            },
            "evaluation_period": {
                "first_origin": evaluation_rows[0]["origin"],
                "last_origin": evaluation_rows[-1]["origin"],
            },
            "calibrator": calibrator,
            "raw_model_test": raw_test,
            "calibrated_model_test": calibrated_test,
            "baseline_shrinkage": shrinkage_fit,
            "baseline_shrinkage_test": shrinkage_test,
            "historical_frequency_baseline_test": baseline_test,
            "raw_model_comparison": compare(
                raw_test, baseline_test, evaluation_rows, evaluation_baseline
            ),
            "calibrated_model_comparison": calibrated_comparison,
            "baseline_shrinkage_comparison": shrinkage_comparison,
        })

    raw_pooled = _score_summary(all_raw_test)
    baseline_pooled = _score_summary(all_baseline_test)
    calibrated_pooled = (
        _score_summary(all_calibrated_test) if all_calibrated_test
        else {"status": "not_available", "reason": "no_fold_calibrator_passed_support", "n": 0}
    )
    calibrated_baseline_pooled = (
        _score_summary(calibrated_baseline_test) if calibrated_baseline_test
        else {"status": "not_available", "reason": "no_fold_calibrator_passed_support", "n": 0}
    )
    shrinkage_pooled = (
        _score_summary(all_shrinkage_test) if all_shrinkage_test
        else {"status": "not_available", "reason": "no_fold_shrinkage_fit", "n": 0}
    )
    shrinkage_baseline_pooled = (
        _score_summary(shrinkage_baseline_test) if shrinkage_baseline_test
        else {"status": "not_available", "reason": "no_fold_shrinkage_fit", "n": 0}
    )
    raw_comparison = compare(raw_pooled, baseline_pooled, all_raw_test, all_baseline_test)
    calibrated_comparison = (
        compare(calibrated_pooled, calibrated_baseline_pooled,
                all_calibrated_test, calibrated_baseline_test)
        if all_calibrated_test else None
    )
    shrinkage_comparison = (
        compare(shrinkage_pooled, shrinkage_baseline_pooled,
                all_shrinkage_test, shrinkage_baseline_test)
        if all_shrinkage_test else None
    )
    return {
        "status": "evaluated" if all_calibrated_test else "calibration_not_available",
        "method": "sequential_regularized_multiclass_temperature_scaling_with_class_bias",
        "fold_count": int(len(folds)),
        "initial_calibration_sample_count": int(initial),
        "test_block_size_target": int(test_block_size),
        "raw_evaluation_sample_count": int(len(all_raw_test)),
        "calibrated_evaluation_sample_count": int(len(all_calibrated_test)),
        "shrinkage_evaluation_sample_count": int(len(all_shrinkage_test)),
        "folds": folds,
        "pooled": {
            "raw_model_test": raw_pooled,
            "historical_frequency_baseline_test": baseline_pooled,
            "calibrated_model_test": calibrated_pooled,
            "historical_frequency_baseline_on_calibrated_samples": calibrated_baseline_pooled,
            "baseline_shrinkage_test": shrinkage_pooled,
            "historical_frequency_baseline_on_shrinkage_samples": shrinkage_baseline_pooled,
            "raw_model_comparison": raw_comparison,
            "calibrated_model_comparison": calibrated_comparison,
            "baseline_shrinkage_comparison": shrinkage_comparison,
        },
        "temporal_integrity": {
            "calibration_predictions_are_expanding_window_out_of_sample": True,
            "each_calibrator_uses_only_rows_before_its_test_block": True,
            "calibration_origins_precede_evaluation_origins": True,
            "outcome_windows_horizon_spaced": True,
            "evaluation_labels_used_to_fit_same_fold_calibrator": False,
            "evaluation_rows_used_for_hyperparameter_selection": False,
        },
        "promotion_status": "research_only_not_promoted",
        "note": (
            "Each rolling fold fits a fresh calibrator only on earlier matured out-of-sample "
            "forecast rows. Test blocks are sequential and non-overlapping. Pooled calibrated "
            "scores use only folds whose calibrator passed minimum sample and class support."
        ),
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
    selected_model_counts: dict[str, int] = {}
    adaptive_fallback_reasons: dict[str, int] = {}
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

            fit = fit_adaptive(train)
            selected_model = str(fit.get("model", "unknown"))
            selected_model_counts[selected_model] = selected_model_counts.get(selected_model, 0) + 1
            ou_rejection = fit.get("ou_rejection_reason")
            if ou_rejection and selected_model != "discrete_ou_ar1":
                fallback_key = str(ou_rejection).split(":")[0]
                adaptive_fallback_reasons[fallback_key] = adaptive_fallback_reasons.get(fallback_key, 0) + 1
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
                "selected_model": selected_model,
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
    baseline_scored = _score(baseline_rows)
    calibration_evaluation = _calibration_evaluation(rows, baseline_rows)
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
        "origins_attempted": len(origins),
        "origins_evaluated": len(origins),
        "successful_forecasts": int(len(rows)),
        "forecast_coverage_rate": float(len(rows) / len(origins)) if origins else None,
        "model_rejections": rejects,
        "selected_model_counts": selected_model_counts,
        "adaptive_fallback_reasons": adaptive_fallback_reasons,
        "scoring": {k:v for k,v in scored.items() if k != "rows"},
        "historical_frequency_baseline": {k:v for k,v in baseline_scored.items() if k != "rows"},
        "chronological_calibration_evaluation": calibration_evaluation,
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
            "Model probabilities are conditional on the adaptively selected Gaussian OU, drift or random-walk process.",
            "Chronological calibration is a research-only challenger; it is not applied to live forecasts or promoted automatically.",
            "Origin outcomes can still be serially dependent; intervals and significance tests are not provided.",
        ],
        "trading_enabled": False,
    }
