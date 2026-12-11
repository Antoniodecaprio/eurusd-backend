"""Vintage-aware expanding-origin evaluation for EUR/USD macro forecasts."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from macro_data import SERIES_IDS, build_macro_vintage_frame, spot_month_availability_dates
from macro_math import (
    fit_real_rate_dynamics,
    forecast_macro_from_history,
    inflation_differential_log_drift,
)


def _log_score(actual: np.ndarray, predicted: np.ndarray, origin: np.ndarray) -> dict:
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    actual_change = np.asarray(actual, dtype=float) - np.asarray(origin, dtype=float)
    predicted_change = np.asarray(predicted, dtype=float) - np.asarray(origin, dtype=float)
    # A zero-change forecast is neutral, not a directional miss. Measure
    # directional accuracy only when the model actually takes a side.
    called = np.abs(predicted_change) > 1e-12
    hit_rate = (
        float(np.mean(np.sign(predicted_change[called]) == np.sign(actual_change[called])))
        if called.any() else None
    )
    return {
        "sample_count": int(len(error)),
        "mae_log_bps": float(np.mean(np.abs(error)) * 10000.0),
        "rmse_log_bps": float(np.sqrt(np.mean(error ** 2)) * 10000.0),
        "mean_error_log_bps": float(np.mean(error) * 10000.0),
        "directional_hit_rate": hit_rate,
        "directional_call_count": int(called.sum()),
        "directional_coverage": float(np.mean(called)),
        "neutral_forecast_rate": float(1.0 - np.mean(called)),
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
    if n < 2 * block_length:
        return {
            "status": "insufficient_effective_blocks",
            "lower_95": None,
            "upper_95": None,
            "block_length_months": int(block_length),
            "approximate_non_overlapping_blocks": float(n / block_length),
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
        "block_length_months": int(block_length),
        "approximate_non_overlapping_blocks": float(n / block_length),
        "replicates": int(len(skills)),
    }


def _probability_scores(probabilities: np.ndarray, outcomes: np.ndarray) -> dict:
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-8, 1.0 - 1e-8)
    y = np.asarray(outcomes, dtype=float)
    brier = float(np.mean((p - y) ** 2))
    log_loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    neutral_brier = float(np.mean((0.5 - y) ** 2))
    return {
        "brier_score": brier,
        "log_loss": log_loss,
        "brier_skill_vs_neutral_50pct": (
            float(1.0 - brier / neutral_brier) if neutral_brier > 0 else None
        ),
        "outcome_up_rate": float(np.mean(y)),
        "mean_probability_up": float(np.mean(p)),
    }


def _first_release_for_month(frame: pd.DataFrame, month: pd.Timestamp):
    """Earliest ALFRED availability date for an observation month."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["realtime_start"] = pd.to_datetime(data["realtime_start"], errors="coerce")
    data = data.dropna(subset=["date", "realtime_start"])
    # Callers may pass either a Timestamp or an already-normalized Period.
    # pd.Timestamp(Period) is ambiguous in pandas and raises ValueError.
    period = month if isinstance(month, pd.Period) else pd.Timestamp(month).to_period("M")
    selected = data[data["date"].dt.to_period("M") == period]
    if selected.empty:
        return None
    return selected["realtime_start"].min()


def _completed_spot_months(spot_frame: pd.DataFrame) -> set[pd.Period]:
    """Identify months followed by an observation in the next calendar month.

    DEXUSEU is a daily business-day series. A monthly mean is not treated as
    realized until observations from the next month appear, which avoids
    scoring on a partial current month without imposing an arbitrary freshness
    cutoff on the latest FRED observation.
    """
    if not isinstance(spot_frame, pd.DataFrame) or "date" not in spot_frame.columns:
        raise ValueError("Spot outcome data must contain a date column.")
    dates = pd.to_datetime(spot_frame["date"], errors="coerce").dropna()
    periods = set(dates.dt.to_period("M"))
    return {period for period in periods if period + 1 in periods}


def evaluate_macro_forecasts(
    releases: dict[str, pd.DataFrame],
    horizons_years=(1, 3, 5),
    min_train_months: int = 120,
    step_months: int = 1,
    pi_us: float = 0.02,
    pi_ez: float = 0.02,
    as_of_date=None,
    realized_releases: dict[str, pd.DataFrame] | None = None,
    horizons_months: tuple[int, ...] | None = None,
) -> dict:
    """Replay the production macro rule using only ALFRED releases known at origin.

    The current-vintage monthly spot history supplies realized future outcomes.
    For each historical origin, the model's entire estimation frame is rebuilt
    from releases available by that origin, including only revisions published
    by that date.
    """
    if min_train_months < 120 or step_months < 1:
        raise ValueError("min_train_months must be >=120 and step_months positive.")
    if as_of_date is None:
        as_of_date = pd.Timestamp.now(tz="UTC")
    # Historical ALFRED vintages may begin later than the current FRED series
    # history. Use current FRED snapshots only for realized target outcomes;
    # all forecast inputs continue to come from point-in-time ALFRED vintages.
    outcome_releases = realized_releases if realized_releases is not None else releases
    evaluation_frame = build_macro_vintage_frame(outcome_releases, as_of_date)
    # Score only completed spot months. A new month appearing in the daily
    # series is evidence that the preceding month's observations are no longer
    # the latest partial period. The final available month remains in the raw
    # source manifest but is not scored as a completed monthly outcome.
    completed_months = _completed_spot_months(
        outcome_releases[SERIES_IDS["spot"]]
    )
    evaluation_frame = evaluation_frame[
        evaluation_frame.index.to_period("M").isin(completed_months)
    ]
    if evaluation_frame.empty:
        raise ValueError("No completed monthly spot outcomes are available for evaluation.")
    # A monthly DEXUSEU mean is not usable until the final daily observation
    # in that month has first appeared in ALFRED. FRED's daily series can be
    # published after calendar month-end, so MonthBegin(1) is not a safe proxy.
    spot_availability = spot_month_availability_dates(releases[SERIES_IDS["spot"]])
    if len(evaluation_frame) <= min_train_months:
        raise ValueError("Insufficient completed monthly macro observations.")

    # Preserve the original whole-year interface for existing callers while
    # allowing the same vintage-aware evaluator to score strategic monthly
    # horizons. Each monthly horizon is converted to years only at the model
    # boundary; realized targets remain exact calendar-month offsets.
    normalized_horizons = []
    if horizons_months is not None:
        if not horizons_months:
            raise ValueError("horizons_months must contain at least one horizon.")
        for raw_months in horizons_months:
            if isinstance(raw_months, bool) or not isinstance(raw_months, (int, np.integer)) or raw_months < 1:
                raise ValueError("Monthly forecast horizons must be positive whole months.")
            months = int(raw_months)
            normalized_horizons.append((f"{months}m", months, months / 12.0))
    else:
        for raw_years in horizons_years:
            years = float(raw_years)
            if not math.isfinite(years) or years < 1 or not years.is_integer():
                raise ValueError("Forecast horizons must be positive whole years.")
            whole_years = int(years)
            normalized_horizons.append((str(whole_years), whole_years * 12, float(whole_years)))

    reports = {}
    origin_frame_cache = {}
    origin_fit_cache = {}
    for horizon_label, horizon_months, years in normalized_horizons:
        predictions = {
            "macro_model": [],
            "macro_trailing_5y_inflation": [],
            "random_walk": [],
            "relative_ppp": [],
            "trailing_inflation_ppp": [],
        }
        actuals = []
        origin_spots = []
        p_up_values = []
        trailing_macro_p_up_values = []
        lower90_values = []
        upper90_values = []
        lower50_values = []
        upper50_values = []
        origin_dates = []
        skipped_origins = 0
        skipped_cpi_vintage = {"us_cpi": 0, "ez_cpi": 0}

        for i in range(min_train_months - 1, len(evaluation_frame) - horizon_months, step_months):
            origin_date = evaluation_frame.index[i]
            # Use the first date on which every daily FX observation in this
            # reference month had appeared, not a calendar-month heuristic.
            origin_available_date = spot_availability.get(origin_date)
            if pd.isna(origin_available_date):
                skipped_origins += 1
                continue
            # The real-rate row for a spot month uses the preceding month's
            # CPI. Both CPI releases must actually have been published too.
            cpi_reference_month = origin_date.to_period("M") - 1
            cpi_release_dates = [
                _first_release_for_month(releases[series_id], cpi_reference_month)
                for series_id in (SERIES_IDS["us_cpi"], SERIES_IDS["ez_cpi"])
            ]
            # The CPI values must already have been published when the
            # completed FX month became observable. Moving the forecast date
            # forward to a much later first ALFRED vintage while retaining this
            # old origin month would create look-ahead bias.
            unavailable_cpi = False
            for series_key, release_date in zip(("us_cpi", "ez_cpi"), cpi_release_dates):
                if release_date is None or pd.isna(release_date):
                    skipped_cpi_vintage[series_key] += 1
                    unavailable_cpi = True
                elif pd.Timestamp(release_date) > pd.Timestamp(origin_available_date):
                    skipped_cpi_vintage[series_key] += 1
                    unavailable_cpi = True
            if unavailable_cpi:
                skipped_origins += 1
                continue
            if origin_date not in origin_frame_cache:
                origin_frame_cache[origin_date] = build_macro_vintage_frame(
                    releases, origin_available_date
                )
            origin_frame = origin_frame_cache[origin_date]
            # At the availability date, some observations from the following
            # month may already exist. They are partial-month data and must not
            # enter a model whose origin is the last completed month.
            origin_frame = origin_frame.loc[origin_frame.index <= origin_date]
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

            actual_spot = float(evaluation_frame["spot"].iloc[i + horizon_months])
            actual_log = math.log(actual_spot)
            origin_log = math.log(origin_spot)
            inflation_drift = inflation_differential_log_drift(pi_us, pi_ez, years)

            # Simple, origin-only relative-PPP benchmark: annualized five-year
            # CPI growth differential observed at the forecast origin. This is
            # distinct from the production model's fixed inflation assumptions.
            trailing_inflation_drift = 0.0
            if len(origin_frame) > 60:
                prior = origin_frame.iloc[-61]
                trailing_inflation_drift = (
                    math.log(float(origin_row["us_cpi"]) / float(prior["us_cpi"]))
                    - math.log(float(origin_row["ez_cpi"]) / float(prior["ez_cpi"]))
                ) * (years / 5.0)

            # Candidate macro model: estimate annualized inflation from the
            # latest five years of CPI vintages available at this origin.
            # This candidate is scored independently; it does not silently
            # replace the production request's explicit inflation assumptions.
            us_inflation_5y = math.expm1(
                (math.log(float(origin_row["us_cpi"])) -
                 math.log(float(origin_frame.iloc[-61]["us_cpi"]))) / 5.0
            )
            ez_inflation_5y = math.expm1(
                (math.log(float(origin_row["ez_cpi"])) -
                 math.log(float(origin_frame.iloc[-61]["ez_cpi"]))) / 5.0
            )
            trailing_macro = forecast_macro_from_history(
                spot=origin_spot,
                us_cpi=float(origin_row["us_cpi"]),
                euro_cpi=float(origin_row["ez_cpi"]),
                q_history=origin_frame["q"].to_numpy(dtype=float),
                horizon_years=years,
                pi_us=us_inflation_5y,
                pi_euro=ez_inflation_5y,
                fitted_dynamics=origin_fit_cache[origin_date],
            )
            predictions["macro_model"].append(math.log(forecast["median_rate"]))
            predictions["macro_trailing_5y_inflation"].append(
                math.log(trailing_macro["median_rate"])
            )
            trailing_macro_p_up_values.append(float(trailing_macro["p_up"]))
            predictions["random_walk"].append(origin_log)
            predictions["relative_ppp"].append(origin_log + inflation_drift)
            predictions["trailing_inflation_ppp"].append(
                origin_log + trailing_inflation_drift
            )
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
            reports[horizon_label] = {
                "status": "insufficient_origins",
                "sample_count": n,
                "minimum_required": 20,
                "skipped_origins": int(skipped_origins),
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
        trailing_ppp_error = np.abs(score_arrays["trailing_inflation_ppp"] - actual_array)
        trailing_macro_error = np.abs(score_arrays["macro_trailing_5y_inflation"] - actual_array)
        model_mae = model_scores["macro_model"]["mae_log_bps"]
        rw_mae = model_scores["random_walk"]["mae_log_bps"]
        ppp_mae = model_scores["relative_ppp"]["mae_log_bps"]

        outcomes = (actual_array > origin_array).astype(float)
        probabilities = np.asarray(p_up_values, dtype=float)
        low90 = np.asarray(lower90_values, dtype=float)
        high90 = np.asarray(upper90_values, dtype=float)
        low50 = np.asarray(lower50_values, dtype=float)
        high50 = np.asarray(upper50_values, dtype=float)

        block_length_origins = max(1, int(math.ceil(horizon_months / step_months)))
        approximate_non_overlapping = int(
            math.floor(max(n - 1, 0) * step_months / horizon_months) + 1
        )
        reports[horizon_label] = {
            "status": "scored",
            "horizon_months": int(horizon_months),
            "sample_count": int(n),
            "step_months": int(step_months),
            "first_origin": origin_dates[0],
            "last_origin": origin_dates[-1],
            "skipped_origins": int(skipped_origins),
            "skipped_due_to_unavailable_cpi_vintage": {
                key: int(value) for key, value in skipped_cpi_vintage.items()
            },
            "model_selection": "fixed rule; no model selection on evaluation outcomes",
            "models": model_scores,
            "mae_skill_vs_random_walk": (
                float(1.0 - model_mae / rw_mae) if rw_mae > 0 else None
            ),
            "mae_skill_vs_trailing_inflation_ppp": (
                float(1.0 - model_mae / model_scores["trailing_inflation_ppp"]["mae_log_bps"])
                if model_scores["trailing_inflation_ppp"]["mae_log_bps"] > 0 else None
            ),
            "mae_skill_vs_macro_trailing_5y_inflation": (
                float(1.0 - model_mae / model_scores["macro_trailing_5y_inflation"]["mae_log_bps"])
                if model_scores["macro_trailing_5y_inflation"]["mae_log_bps"] > 0 else None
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
                "vs_trailing_inflation_ppp": _block_bootstrap_skill(
                    model_error, trailing_ppp_error, block_length_origins
                ),
                "vs_macro_trailing_5y_inflation": _block_bootstrap_skill(
                    model_error, trailing_macro_error, block_length_origins
                ),
            },
            "probability_diagnostics": _probability_scores(probabilities, outcomes),
            "trailing_5y_macro_probability_diagnostics": _probability_scores(
                np.asarray(trailing_macro_p_up_values, dtype=float), outcomes
            ),
            "interval_diagnostics": {
                "coverage_90": float(np.mean((actual_array >= low90) & (actual_array <= high90))),
                "coverage_50": float(np.mean((actual_array >= low50) & (actual_array <= high50))),
                "mean_width_90_log_bps": float(np.mean(high90 - low90) * 10000.0),
                "pinball_q10_log_bps": _pinball(actual_array, low90, 0.10),
                "pinball_q50_log_bps": _pinball(
                    actual_array, score_arrays["macro_model"], 0.50
                ),
                "pinball_q90_log_bps": _pinball(actual_array, high90, 0.90),
            },
            "approximate_non_overlapping_origin_count": approximate_non_overlapping,
            "bootstrap_block_length_origins": block_length_origins,
            "inference_warning": (
                "Monthly forecast origins overlap. Block-bootstrap uncertainty uses "
                "a block equal to the forecast horizon; the effective number of "
                "independent blocks is small, especially at five years. Treat scores "
                "as descriptive until a longer independent evaluation is available."
            ),
        }

    return {
        "status": "success",
        "quote_convention": "USD per EUR",
        "real_exchange_rate_definition": (
            "log(USD_per_EUR) + log(EUR_CPI) - log(US_CPI)"
        ),
        "evaluation": "ALFRED point-in-time expanding-origin replay",
        "data_vintage_method": (
            "Forecast inputs are reconstructed from ALFRED vintages valid at "
            "the availability date: after all daily FX observations for the "
            "completed spot month and the preceding-month CPI releases are "
            "published. Partial observations from later months are excluded. "
            "Current FRED snapshots are used only to score realized future FX "
            "outcomes, never as forecast inputs."
        ),
        "inflation_assumptions": {
            "us_annual": float(pi_us),
            "euro_area_annual": float(pi_ez),
            "method": "fixed assumptions identical to the production request defaults",
        },
        "minimum_training_months": int(min_train_months),
        "step_months": int(step_months),
        "horizons": reports,
    }
