"""Vintage-aware expanding-origin evaluation for EUR/USD macro forecasts."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from macro_data import build_macro_vintage_frame
from macro_math import (
    fit_real_rate_dynamics,
    forecast_macro_from_history,
    inflation_differential_log_drift,
)


def _log_score(actual: np.ndarray, predicted: np.ndarray, origin: np.ndarray) -> dict:
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    actual_change = np.asarray(actual, dtype=float) - np.asarray(origin, dtype=float)
    predicted_change = np.asarray(predicted, dtype=float) - np.asarray(origin, dtype=float)
    valid = np.abs(actual_change) > 1e-12
    hit_rate = (
        float(np.mean(np.sign(predicted_change[valid]) == np.sign(actual_change[valid])))
        if valid.any() else None
    )
    return {
        "sample_count": int(len(error)),
        "mae_log_bps": float(np.mean(np.abs(error)) * 10000.0),
        "rmse_log_bps": float(np.sqrt(np.mean(error ** 2)) * 10000.0),
        "mean_error_log_bps": float(np.mean(error) * 10000.0),
        "directional_hit_rate": hit_rate,
    }


def _pinball(actual: np.ndarray, quantile: np.ndarray, alpha: float) -> float:
    residual = np.asarray(actual, dtype=float) - np.asarray(quantile, dtype=float)
    return float(np.mean(np.maximum(alpha * residual, (alpha - 1.0) * residual)) * 10000.0)


def _block_bootstrap_skill(
    model_abs_error: np.ndarray,
    baseline_abs_error: np.ndarray,
    block_length: int,
    replicates: int = 500,
    seed: int = 9137,
) -> dict:
    model_error = np.asarray(model_abs_error, dtype=float)
    baseline_error = np.asarray(baseline_abs_error, dtype=float)
    n = len(model_error)
    if n != len(baseline_error) or n == 0 or block_length < 1:
        return {"status": "unavailable", "lower_95": None, "upper_95": None}
    if n < 10 * block_length:
        return {
            "status": "insufficient_effective_blocks",
            "lower_95": None,
            "upper_95": None,
            "block_length_origins": int(block_length),
            "approximate_non_overlapping_blocks": float(n / block_length),
            "minimum_required_non_overlapping_blocks": 10,
        }

    rng = np.random.default_rng(seed)
    blocks_needed = int(math.ceil(n / block_length))
    skills = []
    max_start = n - block_length
    for _ in range(replicates):
        starts = rng.integers(0, max_start + 1, size=blocks_needed)
        indices = np.concatenate(
            [np.arange(start, start + block_length) for start in starts]
        )[:n]
        base_mae = float(np.mean(baseline_error[indices]))
        model_mae = float(np.mean(model_error[indices]))
        if base_mae > 0:
            skills.append(1.0 - model_mae / base_mae)
    if not skills:
        return {"status": "unavailable", "lower_95": None, "upper_95": None}
    return {
        "status": "estimated",
        "lower_95": float(np.quantile(skills, 0.025)),
        "upper_95": float(np.quantile(skills, 0.975)),
        "block_length_origins": int(block_length),
        "approximate_non_overlapping_blocks": float(n / block_length),
        "replicates": int(len(skills)),
    }


def _probability_scores(probabilities: np.ndarray, outcomes: np.ndarray) -> dict:
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-8, 1.0 - 1e-8)
    y = np.asarray(outcomes, dtype=float)
    brier = float(np.mean((p - y) ** 2))
    log_loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    neutral_brier = float(np.mean((0.5 - y) ** 2))
    bins = []
    edges = np.linspace(0.0, 1.0, 11)
    for index in range(len(edges) - 1):
        selected = (p >= edges[index]) & (
            p <= edges[index + 1] if index == len(edges) - 2 else p < edges[index + 1]
        )
        if selected.any():
            bins.append({
                "lower_probability": float(edges[index]),
                "upper_probability": float(edges[index + 1]),
                "sample_count": int(selected.sum()),
                "mean_probability": float(np.mean(p[selected])),
                "observed_up_rate": float(np.mean(y[selected])),
            })
    return {
        "brier_score": brier,
        "log_loss": log_loss,
        "brier_skill_vs_neutral_50pct": (
            float(1.0 - brier / neutral_brier) if neutral_brier > 0 else None
        ),
        "outcome_up_rate": float(np.mean(y)),
        "mean_probability_up": float(np.mean(p)),
        "reliability_bins": bins,
    }


def evaluate_macro_forecasts(
    releases: dict[str, pd.DataFrame],
    horizons_years=(1, 3, 5),
    min_train_months: int = 120,
    step_months: int = 1,
    pi_us: float = 0.02,
    pi_ez: float = 0.02,
    as_of_date=None,
) -> dict:
    """Replay the production macro rule using only ALFRED releases known at origin.

    The current-vintage monthly spot history supplies realized future outcomes.
    For each historical origin, the model's entire estimation frame is rebuilt
    from releases available by that origin. US CPI revisions use ALFRED vintages;
    euro-area HICP uses first-published Eurostat values with a conservative
    35-day publication availability proxy.
    """
    if min_train_months < 120 or step_months < 1:
        raise ValueError("min_train_months must be >=120 and step_months positive.")
    if as_of_date is None:
        as_of_date = pd.Timestamp.now(tz="UTC")
    evaluation_frame = build_macro_vintage_frame(releases, as_of_date)
    if len(evaluation_frame) <= min_train_months:
        raise ValueError("Insufficient completed monthly macro observations.")

    normalized_horizons = []
    for raw_years in horizons_years:
        years = float(raw_years)
        if not math.isfinite(years) or years < 1 or not years.is_integer():
            raise ValueError("Forecast horizons must be positive whole years.")
        normalized_horizons.append(int(years))

    reports = {}
    origin_frame_cache = {}
    origin_fit_cache = {}
    for years in normalized_horizons:
        horizon_months = years * 12
        predictions = {"macro_model": [], "random_walk": [], "relative_ppp": []}
        actuals = []
        origin_spots = []
        p_up_values = []
        lower90_values = []
        upper90_values = []
        lower50_values = []
        upper50_values = []
        origin_dates = []
        climatology_values = []
        climatology_counts = []
        skipped_origins = 0
        skipped_origin_reason_counts = {}

        for i in range(min_train_months - 1, len(evaluation_frame) - horizon_months, step_months):
            origin_date = evaluation_frame.index[i]
            if origin_date not in origin_frame_cache:
                try:
                    origin_frame_cache[origin_date] = build_macro_vintage_frame(
                        releases, origin_date
                    )
                except ValueError as exc:
                    reason = str(exc)
                    skipped_origin_reason_counts[reason] = (
                        skipped_origin_reason_counts.get(reason, 0) + 1
                    )
                    skipped_origins += 1
                    continue
            origin_frame = origin_frame_cache[origin_date]
            if len(origin_frame) < min_train_months or origin_frame.index[-1] != origin_date:
                skipped_origins += 1
                continue

            origin_row = origin_frame.iloc[-1]
            origin_spot = float(origin_row["spot"])
            try:
                if origin_date not in origin_fit_cache:
                    origin_fit_cache[origin_date] = fit_real_rate_dynamics(
                        origin_frame["q"].to_numpy(dtype=float)
                    )
                forecast = forecast_macro_from_history(
                    spot=origin_spot,
                    us_cpi=float(origin_row["us_cpi"]),
                    euro_cpi=float(origin_row["ez_cpi"]),
                    q_history=origin_frame["q"].to_numpy(dtype=float),
                    horizon_years=years,
                    pi_us=pi_us,
                    pi_euro=pi_ez,
                    fitted_dynamics=origin_fit_cache[origin_date],
                )
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                skipped_origins += 1
                continue

            matured_history_spot = origin_frame["spot"].to_numpy(dtype=float)
            matured_returns = (
                np.log(matured_history_spot[horizon_months:])
                - np.log(matured_history_spot[:-horizon_months])
            )
            matured_returns = matured_returns[np.isfinite(matured_returns)]
            if len(matured_returns) >= 36:
                climatology_values.append(float(np.mean(matured_returns > 0.0)))
            else:
                climatology_values.append(0.5)
            climatology_counts.append(int(len(matured_returns)))

            actual_spot = float(evaluation_frame["spot"].iloc[i + horizon_months])
            actual_log = math.log(actual_spot)
            origin_log = math.log(origin_spot)
            # Trailing-five-year relative inflation benchmark. Both CPI
            # observations come from the same common reference month and
            # were available at this origin; no future inflation is used.
            if len(origin_frame) < 61:
                skipped_origins += 1
                continue
            cpi_start = origin_frame.iloc[-61]
            cpi_end = origin_frame.iloc[-1]
            trailing_relative_inflation = (
                math.log(float(cpi_end["us_cpi"]) / float(cpi_start["us_cpi"]))
                - math.log(float(cpi_end["ez_cpi"]) / float(cpi_start["ez_cpi"]))
            ) / 5.0
            ppp_log_change = trailing_relative_inflation * years

            predictions["macro_model"].append(math.log(forecast["median_rate"]))
            predictions["random_walk"].append(origin_log)
            predictions["relative_ppp"].append(origin_log + ppp_log_change)
            actuals.append(actual_log)
            origin_spots.append(origin_log)
            p_up_values.append(float(forecast["p_up"]))
            lower90_values.append(math.log(forecast["ci_90_low"]))
            upper90_values.append(math.log(forecast["ci_90_high"]))
            lower50_values.append(math.log(forecast["ci_50_low"]))
            upper50_values.append(math.log(forecast["ci_50_high"]))
            origin_dates.append(origin_date.isoformat())

        n = len(actuals)
        if n < 20:
            reports[str(years)] = {
                "status": "insufficient_origins",
                "sample_count": n,
                "minimum_required": 20,
                "skipped_origins": int(skipped_origins),
                "skipped_origin_reasons": skipped_origin_reason_counts,
                "models": {},
            }
            continue

        actual_array = np.asarray(actuals, dtype=float)
        origin_array = np.asarray(origin_spots, dtype=float)
        score_arrays = {
            name: np.asarray(values, dtype=float)
            for name, values in predictions.items()
        }
        model_scores = {
            name: _log_score(actual_array, values, origin_array)
            for name, values in score_arrays.items()
        }
        model_error = np.abs(score_arrays["macro_model"] - actual_array)
        rw_error = np.abs(score_arrays["random_walk"] - actual_array)
        ppp_error = np.abs(score_arrays["relative_ppp"] - actual_array)
        model_mae = model_scores["macro_model"]["mae_log_bps"]
        rw_mae = model_scores["random_walk"]["mae_log_bps"]
        ppp_mae = model_scores["relative_ppp"]["mae_log_bps"]

        outcomes = (actual_array > origin_array).astype(float)
        probabilities = np.asarray(p_up_values, dtype=float)
        climatology_probabilities = np.asarray(climatology_values, dtype=float)
        low90 = np.asarray(lower90_values, dtype=float)
        high90 = np.asarray(upper90_values, dtype=float)
        low50 = np.asarray(lower50_values, dtype=float)
        high50 = np.asarray(upper50_values, dtype=float)

        block_length_origins = max(1, int(math.ceil(horizon_months / step_months)))
        approximate_non_overlapping = int(n * step_months // horizon_months)
        reports[str(years)] = {
            "status": "scored",
            "horizon_months": int(horizon_months),
            "sample_count": int(n),
            "step_months": int(step_months),
            "first_origin": origin_dates[0],
            "last_origin": origin_dates[-1],
            "skipped_origins": int(skipped_origins),
            "skipped_origin_reasons": skipped_origin_reason_counts,
            "model_selection": "fixed rule; no model selection on evaluation outcomes",
            "models": model_scores,
            "mae_skill_vs_random_walk": (
                float(1.0 - model_mae / rw_mae) if rw_mae > 0 else None
            ),
            "mae_skill_vs_relative_ppp": (
                float(1.0 - model_mae / ppp_mae) if ppp_mae > 0 else None
            ),
            "mae_skill_uncertainty": {
                "vs_random_walk": _block_bootstrap_skill(
                    model_error, rw_error, block_length_origins
                ),
                "vs_relative_ppp": _block_bootstrap_skill(
                    model_error, ppp_error, block_length_origins
                ),
            },
            "probability_diagnostics": {
                **_probability_scores(probabilities, outcomes),
                "brier_score_origin_climatology": float(
                    np.mean((climatology_probabilities - outcomes) ** 2)
                ),
                "brier_skill_vs_origin_climatology": (
                    float(1.0 - np.mean((probabilities - outcomes) ** 2) /
                          np.mean((climatology_probabilities - outcomes) ** 2))
                    if np.mean((climatology_probabilities - outcomes) ** 2) > 0
                    else None
                ),
                "mean_origin_climatology_probability": float(
                    np.mean(climatology_probabilities)
                ),
                "minimum_matured_historical_outcomes": 36,
                "mean_matured_historical_outcome_count": float(
                    np.mean(climatology_counts)
                ),
            },
            "interval_diagnostics": {
                "coverage_90": float(np.mean((actual_array >= low90) & (actual_array <= high90))),
                "coverage_50": float(np.mean((actual_array >= low50) & (actual_array <= high50))),
                "mean_width_90_log_bps": float(np.mean(high90 - low90) * 10000.0),
                "mean_width_50_log_bps": float(np.mean(high50 - low50) * 10000.0),
                "winkler_score_90_log_bps": float(np.mean(
                    (high90 - low90)
                    + 20.0 * np.maximum(low90 - actual_array, 0.0)
                    + 20.0 * np.maximum(actual_array - high90, 0.0)
                ) * 10000.0),
                "winkler_score_50_log_bps": float(np.mean(
                    (high50 - low50)
                    + 4.0 * np.maximum(low50 - actual_array, 0.0)
                    + 4.0 * np.maximum(actual_array - high50, 0.0)
                ) * 10000.0),
                "pinball_q05_log_bps": _pinball(actual_array, low90, 0.05),
                "pinball_q25_log_bps": _pinball(actual_array, low50, 0.25),
                "pinball_q50_log_bps": _pinball(
                    actual_array, score_arrays["macro_model"], 0.50
                ),
                "pinball_q75_log_bps": _pinball(actual_array, high50, 0.75),
                "pinball_q95_log_bps": _pinball(actual_array, high90, 0.95),
            },
            "approximate_non_overlapping_origin_count": approximate_non_overlapping,
            "bootstrap_block_length_origins": block_length_origins,
            "inference_warning": (
                "Monthly forecast origins overlap. Origin-known climatology uses only "
                "historical outcomes that matured before each forecast origin. " 
                "Block-bootstrap uncertainty uses a block equal to the forecast horizon; "
                "the effective number of independent blocks is small, especially at five years. Treat scores "
                "as descriptive until a longer independent evaluation is available."
            ),
        }

    return {
        "status": "success",
        "quote_convention": "USD per EUR",
        "real_exchange_rate_definition": (
            "log(USD_per_EUR) + log(EUR_CPI) - log(US_CPI)"
        ),
        "evaluation": "ALFRED/Eurostat first-release point-in-time expanding-origin replay",
        "data_vintage_method": (
            "DEXUSEU and US CPI use ALFRED realtime_start vintages. Euro-area "
            "HICP uses first-published Eurostat values with a conservative "
            "35-day post-month-end availability proxy. US CPI and euro HICP "
            "are paired on the same latest reference month available at each origin."
        ),
        "inflation_assumptions": {
            "us_annual": float(pi_us),
            "euro_area_annual": float(pi_ez),
            "method": "fixed assumptions supplied to the macro model; not used by the historical trailing-inflation PPP benchmark",
        },
        "relative_ppp_benchmark": "Trailing 5-year annualized log inflation differential, using only same-month US CPI and euro-area HICP available at each origin",
        "minimum_training_months": int(min_train_months),
        "step_months": int(step_months),
        "horizons": reports,
    }
