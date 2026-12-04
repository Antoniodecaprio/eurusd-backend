"""Leakage-safe walk-forward comparison of EUR/USD distribution baselines."""
from __future__ import annotations

from math import erf, exp, log, sqrt
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .probabilistic_forecast import ForecastModelError, fit_ou
from .research_models import fit_msm


def _cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Wilson interval; descriptive only because forecast outcomes may be dependent."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    radius = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return [float(max(0.0, center - radius)), float(min(1.0, center + radius))]


def _reliability_bins(records: list[dict[str, float]], bins: int = 10) -> list[dict[str, Any]]:
    """Equal-width reliability bins for P(close > origin); empty bins omitted."""
    if not records:
        return []
    probabilities = np.clip(np.array([r["probability_above"] for r in records], dtype=float), 0.0, 1.0)
    outcomes = np.array([r["event"] for r in records], dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    for i in range(bins):
        mask = (probabilities >= edges[i]) & (probabilities < edges[i + 1])
        if i == bins - 1:
            mask |= probabilities == 1.0
        count = int(mask.sum())
        if count == 0:
            continue
        observed = float(outcomes[mask].mean())
        result.append({
            "bin_lower": float(edges[i]),
            "bin_upper": float(edges[i + 1]),
            "n": count,
            "mean_predicted_probability": float(probabilities[mask].mean()),
            "observed_frequency": observed,
            "observed_frequency_wilson_95_ci": _wilson_interval(int(outcomes[mask].sum()), count),
        })
    return result


def _metrics(records: list[dict[str, float]]) -> dict[str, Any]:
    if not records:
        return {"status": "insufficient_evaluable_forecasts", "n": 0}
    actual = np.array([r["actual"] for r in records])
    median = np.array([r["median"] for r in records])
    errors = median - actual
    price_errors_pips = np.array([r["median_price"] - r["actual_price"] for r in records]) * 10000.0
    mean_price_errors_pips = np.array([
        r.get("mean_price", r["median_price"]) - r["actual_price"] for r in records
    ]) * 10000.0
    result: dict[str, Any] = {
        "status": "evaluated",
        "n": int(len(records)),
        "mae_log": float(np.mean(np.abs(errors))),
        "rmse_log": float(np.sqrt(np.mean(errors ** 2))),
        "mae_pips": float(np.mean(np.abs(price_errors_pips))),
        "rmse_pips": float(np.sqrt(np.mean(price_errors_pips ** 2))),
        "median_price_mae_pips": float(np.mean(np.abs(price_errors_pips))),
        "median_price_rmse_pips": float(np.sqrt(np.mean(price_errors_pips ** 2))),
        "median_price_bias_pips": float(np.mean(price_errors_pips)),
        "mean_price_mae_pips": float(np.mean(np.abs(mean_price_errors_pips))),
        "mean_price_rmse_pips": float(np.sqrt(np.mean(mean_price_errors_pips ** 2))),
        "mean_price_bias_pips": float(np.mean(mean_price_errors_pips)),
        "point_estimate_note": (
            "Median price is the point forecast for absolute-error (MAE) evaluation; "
            "the predictive arithmetic mean is also scored for squared-error (RMSE) use."
        ),
    }
    for level in ("50", "90"):
        covered = np.array([r[f"covered_{level}"] for r in records], dtype=float)
        widths = np.array([r[f"width_{level}"] for r in records])
        widths_pips = np.array([r[f"width_{level}_pips"] for r in records])
        result[f"coverage_{level}"] = float(covered.mean())
        result[f"mean_width_{level}_log"] = float(widths.mean())
        result[f"mean_width_{level}_pips"] = float(widths_pips.mean())
    outcomes = np.array([r["event"] for r in records], dtype=float)
    probabilities = np.clip(np.array([r["probability_above"] for r in records]), 1e-9, 1 - 1e-9)
    result["brier_score_above_origin"] = float(np.mean((probabilities - outcomes) ** 2))
    result["log_loss_above_origin"] = float(-np.mean(
        outcomes * np.log(probabilities) + (1 - outcomes) * np.log(1 - probabilities)
    ))
    result["observed_probability_above_origin"] = float(outcomes.mean())
    result["mean_forecast_probability_above_origin"] = float(probabilities.mean())
    result["probability_above_origin_reliability_bins"] = _reliability_bins(records)
    return result


def _distribution(model: str, train: np.ndarray, horizon: int) -> tuple[float, float, float]:
    """Return log median, log variance and P(future > origin) using training only."""
    returns = np.diff(train)
    if model == "ou":
        fitted = fit_ou(np.exp(train))
        phi, mu = fitted["phi"], fitted["theta_log"]
        variance = fitted["innovation_variance"] * (1 - phi ** (2 * horizon)) / (1 - phi ** 2)
        mean = mu + phi ** horizon * (train[-1] - mu)
    elif model == "random_walk":
        mean = float(train[-1])
        one_step_var = float(np.var(returns, ddof=1))
        variance = one_step_var * horizon
    elif model == "drift":
        drift = float(np.mean(returns))
        mean = float(train[-1] + horizon * drift)
        one_step_var = float(np.var(returns - drift, ddof=1))
        variance = one_step_var * horizon
    else:
        raise ValueError(f"Unknown model: {model}")
    if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 1e-14:
        raise ForecastModelError("invalid_forecast_distribution")
    sd = sqrt(variance)
    probability = _cdf((mean - train[-1]) / sd)
    return mean, variance, probability


def walk_forward_validation(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    horizons: Sequence[int] | None = None,
    min_train: int = 300,
    max_origins: int = 400,
) -> dict[str, Any]:
    """Expanding-window point-estimate and distribution validation.

    Median price is evaluated as the MAE-optimal point estimate; predictive
    arithmetic mean price is separately evaluated for squared-error use. OU
    and random walk are also compared on identical origins where OU succeeds.
    Origins are horizon-spaced to reduce target overlap. All metrics remain
    descriptive until dependence-aware confidence intervals are added.
    """
    tf = timeframe.upper()
    defaults = {"M15": [1, 4, 16], "H1": [1, 4, 24], "H4": [1, 2, 6], "D1": [1, 5, 10]}
    if tf not in defaults:
        raise ValueError("timeframe must be M15, H1, H4 or D1")
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_completed_candles")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ForecastModelError("timestamps_must_be_unique_datetime_index")
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(prices) & (prices > 0)
    prices = prices[valid]
    timestamps = frame.index[valid]
    if len(prices) <= min_train + 10:
        raise ForecastModelError("insufficient_history_for_walk_forward")
    logs = np.log(prices)
    selected = sorted(set(int(h) for h in (horizons or defaults[tf])))
    if not selected or any(h < 1 or h > 500 for h in selected):
        raise ForecastModelError("invalid_horizons")

    output = {}
    for horizon in selected:
        origins = list(range(min_train, len(logs) - horizon + 1, horizon))
        if len(origins) > max_origins:
            stride = int(np.ceil(len(origins) / max_origins))
            origins = origins[::stride]
        records = {name: [] for name in ("random_walk", "drift", "ou")}
        ou_rejections: dict[str, int] = {}
        common_ou_records: list[dict[str, float]] = []
        common_rw_records: list[dict[str, float]] = []
        for origin in origins:
            train = logs[:origin]
            origin_rows: dict[str, dict[str, float]] = {}
            actual = float(logs[origin + horizon - 1])
            for model in records:
                try:
                    mean, variance, probability = _distribution(model, train, horizon)
                    sd = sqrt(variance)
                    row = {"actual": actual, "median": mean,
                           "actual_price": exp(actual), "median_price": exp(mean),
                           "mean_price": exp(mean + 0.5 * variance),
                           "event": float(actual > train[-1]),
                           "probability_above": probability}
                    for level, z in (("50", 0.6744897501960817), ("90", 1.6448536269514722)):
                        lo, hi = mean - z * sd, mean + z * sd
                        row[f"covered_{level}"] = float(lo <= actual <= hi)
                        row[f"width_{level}"] = hi - lo
                        row[f"width_{level}_pips"] = (exp(hi) - exp(lo)) * 10000.0
                    records[model].append(row)
                    origin_rows[model] = row
                except ForecastModelError as exc:
                    if model == "ou":
                        key = str(exc).split(":")[0]
                        ou_rejections[key] = ou_rejections.get(key, 0) + 1
            # Paired comparison prevents the OU model being compared with a
            # random-walk score measured on a different/easier set of origins.
            if "ou" in origin_rows and "random_walk" in origin_rows:
                common_ou_records.append(origin_rows["ou"])
                common_rw_records.append(origin_rows["random_walk"])
        model_metrics = {name: _metrics(rows) for name, rows in records.items()}
        drift_rw_common = {
            "drift": _metrics(records["drift"]),
            "random_walk": _metrics(records["random_walk"]),
        }
        ou_rw_common = {
            "ou": _metrics(common_ou_records),
            "random_walk": _metrics(common_rw_records),
        }

        def _relative_skill(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
            pairs = (
                ("mae_pips", "mae_skill"),
                ("rmse_pips", "rmse_skill"),
                ("brier_score_above_origin", "brier_skill"),
            )
            result: dict[str, Any] = {"comparison_sample_count": int(candidate.get("n", 0))}
            for metric, label in pairs:
                value, reference = candidate.get(metric), baseline.get(metric)
                result[label] = (
                    float(1.0 - value / reference)
                    if value is not None and reference is not None and reference > 0
                    else None
                )
            return result

        drift_rw_common["drift"]["skill_vs_random_walk"] = _relative_skill(
            drift_rw_common["drift"], drift_rw_common["random_walk"]
        )
        ou_rw_common["ou"]["skill_vs_random_walk"] = _relative_skill(
            ou_rw_common["ou"], ou_rw_common["random_walk"]
        )
        output[str(horizon)] = {
            "horizon_bars": horizon,
            "origins_attempted": len(origins),
            "models": model_metrics,
            "drift_vs_random_walk_common_origins": drift_rw_common,
            "ou_rejections": ou_rejections,
            "ou_operational_availability": {
                "attempted_origins": int(len(origins)),
                "successful_forecasts": int(len(records["ou"])),
                "rejected_forecasts": int(sum(ou_rejections.values())),
                "availability_rate": (
                    float(len(records["ou"]) / len(origins)) if origins else None
                ),
                "rejection_reasons": ou_rejections,
            },
            "ou_vs_random_walk_common_origins": {
                "common_origin_count": int(len(common_ou_records)),
                "ou": ou_rw_common["ou"],
                "random_walk": ou_rw_common["random_walk"],
                "comparison_note": (
                    "Both models are scored on exactly the same origins where OU "
                    "produced a valid forecast; operational availability is reported separately."
                ),
            },
            "selection_note": (
                "Primary point-estimate objective is median-price MAE in pips; "
                "mean-price RMSE, bias, probability scores and interval performance "
                "remain visible. No winner is selected automatically."
            ),
        }

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "validation_method": "expanding_window_walk_forward",
        "training_window": "expanding; each origin uses observations strictly before its forecast target",
        "minimum_training_observations": min_train,
        "horizons": output,
        "data_points": int(len(logs)),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "limitations": [
            "Forecast origins are stepped by horizon to reduce overlapping targets.",
            "Results depend on the selected historical period and research-feed data quality.",
            "Coverage and scores are sample estimates; no confidence intervals or formal model-selection test are included.",
            "The OU acceptance gate may reject some origins; rejection counts are reported rather than imputed.",
            "A lower score alone is insufficient: interval coverage and width must be considered together.",
        ],
        "trading_enabled": False,
    }


def _msm_validation_metrics(records: list[dict[str, float]]) -> dict[str, Any]:
    """Score one model on common forecast origins; all prices are EUR/USD."""
    if not records:
        return {"status": "insufficient_evaluable_forecasts", "n": 0}
    actual = np.asarray([r["actual_log"] for r in records], dtype=float)
    predicted = np.asarray([r["median_log"] for r in records], dtype=float)
    errors = predicted - actual
    actual_price = np.exp(actual)
    predicted_price = np.exp(predicted)
    price_errors_pips = (predicted_price - actual_price) * 10000.0
    event = np.asarray([r["event_up"] for r in records], dtype=float)
    probability = np.clip(
        np.asarray([r["probability_up"] for r in records], dtype=float),
        1e-8, 1.0 - 1e-8,
    )
    directional = np.abs(probability - 0.5) >= 0.05
    result: dict[str, Any] = {
        "status": "evaluated",
        "n": int(len(records)),
        "mae_log": float(np.mean(np.abs(errors))),
        "rmse_log": float(np.sqrt(np.mean(errors ** 2))),
        "mae_pips": float(np.mean(np.abs(price_errors_pips))),
        "rmse_pips": float(np.sqrt(np.mean(price_errors_pips ** 2))),
        "bias_pips": float(np.mean(price_errors_pips)),
        "brier_score_up": float(np.mean((probability - event) ** 2)),
        "log_loss_up": float(-np.mean(
            event * np.log(probability) + (1.0 - event) * np.log(1.0 - probability)
        )),
        "observed_up_frequency": float(event.mean()),
        "mean_predicted_up_probability": float(probability.mean()),
        "directional_signal_threshold": "P(up) >= 0.55 or <= 0.45; otherwise neutral",
        "directional_signal_coverage": float(directional.mean()),
        "directional_accuracy_when_decisive": (
            float(np.mean((probability[directional] >= 0.5) == event[directional]))
            if np.any(directional) else None
        ),
    }
    for level in ("50", "90"):
        covered = np.asarray([r[f"covered_{level}"] for r in records], dtype=float)
        widths = np.asarray([r[f"width_{level}_pips"] for r in records], dtype=float)
        result[f"coverage_{level}"] = float(covered.mean())
        result[f"mean_interval_width_{level}_pips"] = float(widths.mean())

    # Reliability table: equal-width probability bins, with counts exposed.
    bins = []
    edges = np.linspace(0.0, 1.0, 6)
    for i in range(5):
        mask = (probability >= edges[i]) & (
            (probability < edges[i + 1]) if i < 4 else (probability <= edges[i + 1])
        )
        if np.any(mask):
            bins.append({
                "lower": float(edges[i]), "upper": float(edges[i + 1]),
                "n": int(mask.sum()),
                "mean_probability": float(probability[mask].mean()),
                "observed_frequency": float(event[mask].mean()),
            })
    result["calibration_bins"] = bins
    result["expected_calibration_error"] = float(sum(
        (item["n"] / len(records))
        * abs(item["mean_probability"] - item["observed_frequency"])
        for item in bins
    ))
    return result


def walk_forward_msm_validation(
    candles: pd.DataFrame,
    timeframe: str = "H1",
    *,
    horizons: Sequence[int] | None = None,
    min_train: int = 500,
    max_origins: int = 40,
    n_starts: int = 8,
    random_seed: int = 2026,
    round_trip_cost_pips: float = 1.2,
) -> dict[str, Any]:
    """Leakage-safe expanding-window MSM vs random-walk validation.

    Forecast origins are horizon-spaced, so target observations do not overlap.
    Both models are scored on exactly the same successful MSM origins. The
    random-walk forecast is a zero-drift log-price martingale with variance
    estimated solely from the training prefix. No future observation is used
    for fitting, model selection, or probability calculation.
    """
    tf = str(timeframe).upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise ValueError("timeframe must be M15, H1, H4 or D1")
    if candles is None or candles.empty or "close" not in candles:
        raise ValueError("no_completed_candles")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("timestamps_must_be_unique_datetime_index")
    prices_all = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(prices_all) & (prices_all > 0)
    prices = prices_all[valid]
    timestamps = frame.index[valid]
    if min_train < 181 or len(prices) <= min_train + 2:
        raise ValueError("insufficient_history_for_msm_walk_forward")
    if max_origins < 1 or n_starts < 2 or n_starts > 20:
        raise ValueError("invalid_validation_limits")
    selected = sorted(set(int(h) for h in (horizons or [72])))
    if not selected or any(h < 1 or h > 500 for h in selected):
        raise ValueError("invalid_horizons")

    logs = np.log(prices)
    horizon_results: dict[str, Any] = {}
    for horizon in selected:
        origins = list(range(min_train, len(logs) - horizon + 1, horizon))
        if len(origins) > max_origins:
            stride = int(np.ceil(len(origins) / max_origins))
            origins = origins[::stride]
        msm_records: list[dict[str, float]] = []
        rw_records: list[dict[str, float]] = []
        rejections: dict[str, int] = {}
        origin_rows: list[dict[str, Any]] = []

        for origin_number, origin in enumerate(origins):
            train_logs = logs[:origin]
            train_prices = prices[:origin]
            actual_log = float(logs[origin + horizon - 1])
            spot_log = float(train_logs[-1])
            event_up = float(actual_log > spot_log)
            train_returns = np.diff(train_logs)
            rw_variance = float(np.var(train_returns, ddof=1) * horizon)
            if not np.isfinite(rw_variance) or rw_variance <= 1e-14:
                rejections["random_walk_invalid_variance"] = rejections.get(
                    "random_walk_invalid_variance", 0
                ) + 1
                continue
            rw_sd = sqrt(rw_variance)
            rw_record = {
                "actual_log": actual_log,
                "median_log": spot_log,
                "probability_up": _cdf(0.0),
                "event_up": event_up,
            }
            for level, z in (("50", 0.6744897501960817), ("90", 1.6448536269514722)):
                lo, hi = spot_log - z * rw_sd, spot_log + z * rw_sd
                rw_record[f"covered_{level}"] = float(lo <= actual_log <= hi)
                rw_record[f"width_{level}_pips"] = (exp(hi) - exp(lo)) * 10000.0

            try:
                forecast = fit_msm(
                    train_prices, horizon, n_starts=n_starts,
                    random_seed=random_seed + origin_number,
                )
                diag = forecast.get("diagnostics", {})
                if forecast.get("status") != "available" or not diag.get("converged"):
                    raise ValueError("msm_fit_not_converged")
                median_log = log(float(forecast["median"]))
                interval_50 = forecast["interval_50"]
                interval_90 = forecast["interval_90"]
                msm_record = {
                    "actual_log": actual_log,
                    "median_log": median_log,
                    "probability_up": float(forecast["probability_up"]),
                    "event_up": event_up,
                }
                for level, interval in (("50", interval_50), ("90", interval_90)):
                    lo, hi = log(float(interval["lower"])), log(float(interval["upper"]))
                    msm_record[f"covered_{level}"] = float(lo <= actual_log <= hi)
                    msm_record[f"width_{level}_pips"] = (
                        float(interval["upper"]) - float(interval["lower"])
                    ) * 10000.0
                msm_records.append(msm_record)
                rw_records.append(rw_record)
                origin_rows.append({
                    "origin": timestamps[origin].isoformat(),
                    "target": timestamps[origin + horizon - 1].isoformat(),
                    "actual_direction": "up" if event_up else "down_or_flat",
                    "msm_probability_up": msm_record["probability_up"],
                    "msm_median": float(forecast["median"]),
                    "random_walk_median": float(exp(spot_log)),
                    "msm_state_occupancy": diag.get("states"),
                })
            except Exception as exc:
                reason = str(exc).split(":")[0][:100] or type(exc).__name__
                rejections[reason] = rejections.get(reason, 0) + 1

        # Assess temporal stability without allowing the later segment to
        # influence earlier fits. Segments are based on chronological origins.
        segment_metrics = {}
        if origin_rows:
            segment_size = max(1, int(np.ceil(len(origin_rows) / 3)))
            for segment_id in range(3):
                start = segment_id * segment_size
                stop = min(len(origin_rows), (segment_id + 1) * segment_size)
                if start >= stop:
                    continue
                segment_metrics[f"chronological_segment_{segment_id + 1}"] = {
                    "origins": int(stop - start),
                    "msm": _msm_validation_metrics(msm_records[start:stop]),
                    "random_walk": _msm_validation_metrics(rw_records[start:stop]),
                }

        horizon_results[str(horizon)] = {
            "horizon_bars": horizon,
            "origins_attempted": len(origins),
            "common_successful_origins": len(msm_records),
            "msm_rejections": rejections,
            "msm": _msm_validation_metrics(msm_records),
            "random_walk_same_origins": _msm_validation_metrics(rw_records),
            "chronological_stability": segment_metrics,
            "origin_audit": origin_rows,
            "interpretation": (
                "Compare errors, Brier/log loss, directional accuracy, interval "
                "coverage and width together. A lower error score alone is not "
                "proof of superiority."
            ),
        }

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "validation_method": "expanding_window_horizon_spaced_rolling_origin",
        "training_window": "expanding; each fit sees only observations strictly before its origin",
        "minimum_training_observations": min_train,
        "horizons": horizon_results,
        "data_points": int(len(logs)),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "limitations": [
            "A random-walk log-price baseline is used; it is not an oracle benchmark.",
            "Forecast origins are horizon-spaced to reduce overlapping target outcomes.",
            "Chronological segment metrics are stability diagnostics, not independent samples.",
            "The normal random-walk intervals and MSM simulated mixture intervals have different distributional assumptions.",
            "Small samples cannot establish reliable calibration or statistical superiority.",
            "Results depend on the supplied candle source, spread conventions, gaps and historical period.",
        ],
        "trading_enabled": False,
    }



def generate_timestamped_path_archive(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    horizon_bars: int = 24,
    simulations: int = 500,
    stride_bars: int | None = None,
    minimum_training_candles: int = 240,
    max_origins: int = 100,
    random_seed: int = 2026,
    round_trip_cost_pips: float = 1.2,
) -> dict[str, Any]:
    """Generate genuinely point-in-time timestamped path forecasts and score them.

    Candle indices are candle-open times. Each model fit sees only the expanding
    prefix through the origin candle. The origin is the close time of that
    completed candle. Future realised candle timestamps are used only to label
    forecast steps; their OHLC/close values are not used until scoring.
    """
    tf = str(timeframe).upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise ValueError("timeframe must be M15, H1, H4 or D1")
    if not isinstance(candles, pd.DataFrame) or not {"high", "low", "close"}.issubset(candles.columns):
        raise ForecastModelError("walk_forward_requires_high_low_close")
    if horizon_bars < 1 or simulations < 100 or minimum_training_candles < 120 or max_origins < 1:
        raise ForecastModelError("invalid_walk_forward_limits")
    stride = horizon_bars if stride_bars is None else stride_bars
    if stride < 1:
        raise ForecastModelError("stride_bars_must_be_positive")

    frame = candles.copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame = frame.loc[frame.index.notna()].sort_index()
    if frame.index.has_duplicates:
        raise ForecastModelError("walk_forward_timestamps_must_be_unique")
    for column in ("high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["high", "low", "close"])
    frame = frame.loc[
        (frame["close"] > 0) & (frame["high"] >= frame["low"])
        & (frame["high"] >= frame["close"]) & (frame["low"] <= frame["close"])
    ]
    if len(frame) < minimum_training_candles + horizon_bars:
        raise ForecastModelError("insufficient_candles_for_timestamped_walk_forward")

    # Import lazily to avoid coupling the analytical walk-forward module to the
    # FastAPI router during normal distribution-validation imports.
    from .forecast_path_api import simulate_adaptive_paths
    from .forecast_products import (
        derive_trade_plan,
        evaluate_walk_forward_archive,
        score_ohlc_barrier_outcome,
        simulate_ohlc_excursions,
        summarise_simulated_paths,
    )
    from .probabilistic_forecast import BAR_MINUTES, fit_adaptive
    from .technical_context import build_technical_context

    delta = pd.Timedelta(minutes=BAR_MINUTES[tf])
    final_origin = len(frame) - horizon_bars - 1
    positions = list(range(minimum_training_candles - 1, final_origin + 1, stride))
    if len(positions) > max_origins:
        selection_stride = int(np.ceil(len(positions) / max_origins))
        positions = positions[::selection_stride]

    archive: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for position in positions:
        training = frame.iloc[: position + 1]
        future = frame.iloc[position + 1 : position + horizon_bars + 1]
        if len(future) != horizon_bars:
            continue
        reference = float(training["close"].iloc[-1])
        origin = training.index[-1] + delta
        target_times = [stamp + delta for stamp in future.index]
        try:
            fit = fit_adaptive(training["close"].to_numpy(dtype=float))
            simulated = simulate_adaptive_paths(
                fit,
                reference_price=reference,
                steps=horizon_bars,
                simulations=simulations,
                seed=random_seed + position,
            )
            summary = summarise_simulated_paths(
                simulated,
                timestamps=target_times,
                reference_price=reference,
            )
            previous_prices = np.column_stack((np.full(simulations, reference), simulated[:, :-1]))
            for step, row in enumerate(summary["path"]):
                changes = simulated[:, step] - previous_prices[:, step]
                row["probability_next_bar_up"] = float(np.mean(changes > 0))
                row["probability_next_bar_down"] = float(np.mean(changes < 0))
                row["median_step_change_pips"] = float(np.median(changes) * 10000.0)

            technical = build_technical_context(training)
            atr_pips = float(technical["volatility"]["atr_14_pips"])
            stop_pips = float(np.clip(max(5.0, 0.8 * atr_pips), 5.0, 100.0))
            target_pips = float(np.clip(max(1.5 * stop_pips, 1.2 * atr_pips), 7.5, 180.0))
            simulated_highs, simulated_lows = simulate_ohlc_excursions(
                simulated, training, reference_price=reference,
                seed=random_seed + position,
            )
            plans = {
                direction: derive_trade_plan(
                    simulated, timestamps=target_times, reference_price=reference,
                    direction=direction, entry_price=reference,
                    stop_pips=stop_pips, target_pips=target_pips,
                    round_trip_cost_pips=round_trip_cost_pips,
                    minimum_tp_before_sl_probability=0.60,
                    minimum_net_reward_risk=1.25,
                    high_paths=simulated_highs, low_paths=simulated_lows,
                )
                for direction in ("BUY", "SELL")
            }
            terminal = summary["path"][-1]
            recent = summary["path"][-max(2, int(np.ceil(horizon_bars * 0.25))):]
            persistence = float(np.mean([row["probability_next_bar_up"] for row in recent]))
            selected_plan = None
            if terminal["probability_up"] >= 0.55 and persistence >= 0.52 and plans["BUY"]["status"] == "candidate":
                selected_plan = plans["BUY"]
            elif terminal["probability_up"] <= 0.45 and persistence <= 0.48 and plans["SELL"]["status"] == "candidate":
                selected_plan = plans["SELL"]
            # Preserve why an origin did not produce a trade. This makes
            # HOLD/no-trade outcomes auditable instead of treating them as a
            # single unexplained class.
            candidate_diagnostics = {}
            for candidate_direction, candidate in plans.items():
                rule = candidate["decision_rule"]
                reasons = []
                if candidate["probability_tp_before_sl"] < rule["minimum_tp_before_sl_probability"]:
                    reasons.append("tp_probability_below_threshold")
                if candidate["net_reward_risk"] < rule["minimum_net_reward_risk"]:
                    reasons.append("net_reward_risk_below_threshold")
                if candidate["target_distance_pips"] - candidate["round_trip_cost_assumption_pips"] <= 0:
                    reasons.append("net_reward_non_positive")
                candidate_diagnostics[candidate_direction] = {
                    "status": candidate["status"],
                    "rejection_reasons": reasons,
                }
            terminal_up_gate = terminal["probability_up"] >= 0.55
            terminal_down_gate = terminal["probability_up"] <= 0.45
            persistence_buy_gate = persistence >= 0.52
            persistence_sell_gate = persistence <= 0.48
            realised_trade_outcome = None
            if selected_plan is not None:
                realised_trade_outcome = score_ohlc_barrier_outcome(
                    future,
                    entry_timestamp=origin,
                    direction=selected_plan["direction"],
                    entry_price=reference,
                    stop_pips=stop_pips,
                    target_pips=target_pips,
                    max_bars=horizon_bars,
                    include_entry_timestamp_candle=True,
                )
                realised_label = realised_trade_outcome["outcome"]
                if realised_label != "unresolved":
                    # Historical OHLC only identifies barrier touches, not exact
                    # executable fills. Use the barrier price and deduct the
                    # configured round-trip cost; gap-through fills are not modelled.
                    gross_pips = (
                        target_pips if realised_label == "tp_first" else -stop_pips
                    )
                    realised_trade_outcome["gross_pips_at_barrier"] = float(gross_pips)
                    realised_trade_outcome["round_trip_cost_assumption_pips"] = float(round_trip_cost_pips)
                    realised_trade_outcome["net_pips_at_barrier"] = float(gross_pips - round_trip_cost_pips)
                    realised_trade_outcome["net_r_multiple"] = float(
                        (gross_pips - round_trip_cost_pips) / (stop_pips + round_trip_cost_pips)
                    )
                    realised_trade_outcome["fill_assumption"] = (
                        "barrier_price_fill; gap-through slippage not modelled"
                    )
            archive.append({
                "forecast_origin": origin.isoformat(),
                "training_last_candle_open": training.index[-1].isoformat(),
                "training_candle_count": int(len(training)),
                "reference_price": reference,
                "selected_model": fit["model"],
                "forecast_path": summary["path"],
                "simulation_method": (
                    "empirical_moving_block_bootstrap"
                    if fit.get("innovation_residuals") is not None
                    and np.asarray(fit.get("innovation_residuals"), dtype=float).size >= 30
                    else "gaussian_innovation_fallback"
                ),
                "technical_context": technical,
                "trade_plan": {
                    "signal": selected_plan["direction"] if selected_plan else "HOLD",
                    "status": "provisional_research_candidate" if selected_plan else "no_trade",
                    "selected": selected_plan,
                    "candidates": plans,
                    "stop_distance_pips": stop_pips,
                    "target_distance_pips": target_pips,
                    "round_trip_cost_assumption_pips": round_trip_cost_pips,
                    "first_touch_method": "empirical_atr_normalised_simulated_ohlc_ranges",
                },
                "decision_diagnostics": {
                    "terminal_probability_up": float(terminal["probability_up"]),
                    "recent_probability_next_bar_up": persistence,
                    "terminal_buy_gate_passed": bool(terminal_up_gate),
                    "terminal_sell_gate_passed": bool(terminal_down_gate),
                    "persistence_buy_gate_passed": bool(persistence_buy_gate),
                    "persistence_sell_gate_passed": bool(persistence_sell_gate),
                    "candidate_diagnostics": candidate_diagnostics,
                    "selected_direction": selected_plan["direction"] if selected_plan else None,
                },
                "realised_trade_outcome": realised_trade_outcome,
            })
        except Exception as exc:
            rejected.append({
                "origin": origin.isoformat(),
                "reason": f"{type(exc).__name__}: {str(exc)}",
            })

    if not archive:
        detail = "; ".join(item["reason"] for item in rejected[:3])
        raise ForecastModelError(
            "no_timestamped_walk_forward_forecasts_generated"
            + (f": {detail}" if detail else "")
        )
    actual = frame["close"].copy()
    actual.index = actual.index + delta
    evaluation = evaluate_walk_forward_archive(archive, actual)
    trade_rows = [
        item for item in archive
        if item.get("trade_plan", {}).get("selected") is not None
        and item.get("realised_trade_outcome") is not None
    ]
    outcome_counts = {
        name: sum(item["realised_trade_outcome"]["outcome"] == name for item in trade_rows)
        for name in ("tp_first", "sl_first", "sl_first_conservative_ambiguous", "unresolved")
    }
    scored_trades = sum(outcome_counts[name] for name in (
        "tp_first", "sl_first", "sl_first_conservative_ambiguous"
    ))
    conservative_wins = outcome_counts["tp_first"]
    resolved_rows = [
        item for item in trade_rows
        if item["realised_trade_outcome"]["outcome"] != "unresolved"
    ]

    def _net_performance(cost_pips: float) -> dict[str, Any]:
        pnl = []
        for item in resolved_rows:
            outcome = item["realised_trade_outcome"]["outcome"]
            gross = (
                item["trade_plan"]["target_distance_pips"]
                if outcome == "tp_first"
                else -item["trade_plan"]["stop_distance_pips"]
            )
            pnl.append(float(gross - cost_pips))
        values = np.asarray(pnl, dtype=float)
        gains = float(values[values > 0].sum()) if values.size else 0.0
        losses = float(-values[values < 0].sum()) if values.size else 0.0
        return {
            "round_trip_cost_pips": float(cost_pips),
            "resolved_trade_count": int(values.size),
            "total_net_pips_at_barrier": float(values.sum()) if values.size else None,
            "average_net_pips_per_resolved_trade": float(values.mean()) if values.size else None,
            "net_win_rate": float(np.mean(values > 0)) if values.size else None,
            "profit_factor": float(gains / losses) if losses > 0 else None,
            "profit_factor_status": (
                "computed" if losses > 0 else "no_resolved_losses" if gains > 0 else "no_resolved_gains_or_losses"
            ),
            "average_net_r_multiple": (
                float(np.mean([
                    values[i] / (
                        item["trade_plan"]["stop_distance_pips"] + cost_pips
                    )
                    for i, item in enumerate(resolved_rows)
                ])) if values.size else None
            ),
        }

    sensitivity_costs = sorted(set([0.0, float(round_trip_cost_pips), 2.0, 3.0, 5.0]))
    candidate_rejections = {
        direction: {
            reason: int(sum(
                reason in item.get("decision_diagnostics", {}).get("candidate_diagnostics", {}).get(direction, {}).get("rejection_reasons", [])
                for item in archive
            ))
            for reason in (
                "tp_probability_below_threshold",
                "net_reward_risk_below_threshold",
                "net_reward_non_positive",
            )
        }
        for direction in ("BUY", "SELL")
    }
    direction_gate_counts = {
        "terminal_buy_gate_passed": int(sum(item["decision_diagnostics"]["terminal_buy_gate_passed"] for item in archive)),
        "terminal_sell_gate_passed": int(sum(item["decision_diagnostics"]["terminal_sell_gate_passed"] for item in archive)),
        "persistence_buy_gate_passed": int(sum(item["decision_diagnostics"]["persistence_buy_gate_passed"] for item in archive)),
        "persistence_sell_gate_passed": int(sum(item["decision_diagnostics"]["persistence_sell_gate_passed"] for item in archive)),
    }
    trade_evaluation = {
        "selected_trade_count": int(len(trade_rows)),
        "candidate_rejection_counts": candidate_rejections,
        "direction_gate_pass_counts": direction_gate_counts,
        "no_trade_count": int(len(archive) - len(trade_rows)),
        "outcome_counts": outcome_counts,
        "conservative_tp_first_rate": (
            float(conservative_wins / scored_trades) if scored_trades else None
        ),
        "ambiguous_rate": (
            float(outcome_counts["sl_first_conservative_ambiguous"] / scored_trades)
            if scored_trades else None
        ),
        "configured_cost_performance": _net_performance(float(round_trip_cost_pips)),
        "cost_sensitivity": [_net_performance(cost) for cost in sensitivity_costs],
        "cost_sensitivity_note": (
            "Sensitivity re-scores the same selected trades at alternative costs; "
            "it does not re-run candidate selection at each cost. Barrier-price fills "
            "are assumed and gap-through slippage is not modelled."
        ),
        "interpretation": (
            "Ambiguous same-candle double touches are treated as stop losses; "
            "unresolved outcomes are excluded from resolved-trade P&L and reported separately."
        ),
    }
    return {
        "status": "provisional" if evaluation["matched_forecast_points"] < 30 else "evaluated",
        "timeframe": tf,
        "horizon_bars": int(horizon_bars),
        "stride_bars": int(stride),
        "simulations_per_origin": int(simulations),
        "forecast_count": int(len(archive)),
        "selected_model_counts": {
            model: int(sum(item.get("selected_model") == model for item in archive))
            for model in sorted({str(item.get("selected_model")) for item in archive})
        },
        "rejected_origins": rejected,
        "archive": archive,
        "evaluation": evaluation,
        "trade_evaluation": trade_evaluation,
        "method": "expanding_window_point_in_time_fit_frozen_timestamped_paths_then_exact_close_timestamp_scoring_and_ohlc_trade_outcomes",
        "trading_enabled": False,
        "limitations": [
            "Each fit uses only the completed-candle prefix at its forecast origin.",
            "Future OHLC values are used only for realised scoring after the forecasts are frozen.",
            "Overlapping origins are statistically dependent; horizon-spaced origins are the default.",
            "Trade outcomes are scored on historical OHLC ranges; same-candle double touches are treated conservatively as ambiguous.",
        ],
    }
