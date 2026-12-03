"""Leakage-aware expanding-origin evaluation for the long-horizon EUR/USD macro model.

Monthly observations are evaluated at historical origins. Every fit and inflation
estimate uses information available at that origin; outcomes are scored only after
the requested horizon has elapsed. Scores are descriptive, not promotion evidence.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


def _validate_macro_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"spot", "us_cpi", "ez_cpi"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Macro frame must contain {sorted(required)}")
    data = frame.copy().sort_index()
    data.index = pd.to_datetime(data.index)
    if data.index.has_duplicates or not data.index.is_monotonic_increasing:
        raise ValueError("Macro observations must have unique chronological timestamps.")
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=list(required))
    values = data[list(required)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Spot and CPI levels must be finite.")
    if (values <= 0).any():
        raise ValueError("Spot and CPI levels must be positive.")
    # Forecast horizons are expressed in months, so row offsets are valid only
    # when the evaluation frame contains one observation for every calendar month.
    months = data.index.to_period("M").asi8
    if len(months) > 1 and not np.all(np.diff(months) == 1):
        raise ValueError("Macro observations must form a contiguous monthly series.")
    return data


def _fit_q_dynamics(history: np.ndarray) -> tuple[float, float, float, float]:
    """Fit one expanding-origin q model and run its stationarity check once."""
    q = np.asarray(history, dtype=float)
    if len(q) < 36 or not np.isfinite(q).all():
        raise ValueError("At least 36 finite real-exchange-rate observations are required.")
    x = np.column_stack([np.ones(len(q) - 1), q[:-1]])
    intercept, phi = np.linalg.lstsq(x, q[1:], rcond=None)[0]
    try:
        # Explicit result_object=False keeps compatibility with the tuple API
        # while avoiding statsmodels' forward-compatibility warning.
        try:
            adf_result = adfuller(
                q, regression="c", autolag="AIC", result_object=False
            )
        except TypeError:
            # statsmodels 0.14 does not expose result_object yet.
            adf_result = adfuller(q, regression="c", autolag="AIC")
        adf_p = float(adf_result[1])
    except (ValueError, np.linalg.LinAlgError):
        adf_p = 1.0
    drift = float(np.mean(np.diff(q)))
    return float(intercept), float(phi), adf_p, drift


def _forecast_q_from_fit(
    history: np.ndarray,
    horizon_months: int,
    fitted: tuple[float, float, float, float],
) -> tuple[float, str]:
    """Project q at a requested horizon from a cached origin-specific fit."""
    q = np.asarray(history, dtype=float)
    intercept, phi, adf_p, drift = fitted
    if 0.0 < phi < 1.0 and adf_p < 0.05:
        q_bar = float(intercept / (1.0 - phi))
        return float(q_bar + phi ** horizon_months * (q[-1] - q_bar)), "AR1_mean_reverting"
    return float(q[-1] + drift * horizon_months), "random_walk_with_drift"


def _score(actual: np.ndarray, predicted: np.ndarray, origin_spot: np.ndarray) -> dict:
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    actual_change = np.asarray(actual) - np.asarray(origin_spot)
    predicted_change = np.asarray(predicted) - np.asarray(origin_spot)
    valid_direction = np.abs(actual_change) > 1e-12
    hit_rate = (
        float(np.mean(np.sign(predicted_change[valid_direction]) ==
                       np.sign(actual_change[valid_direction])))
        if valid_direction.any() else None
    )
    mae = float(np.mean(np.abs(error)))
    return {
        "sample_count": int(len(error)),
        "mae_log_bps": mae * 10000.0,
        "rmse_log_bps": float(np.sqrt(np.mean(error ** 2))) * 10000.0,
        "mean_error_log_bps": float(np.mean(error)) * 10000.0,
        "directional_hit_rate": hit_rate,
    }


def evaluate_macro_forecasts(frame: pd.DataFrame, horizons_years=(1, 3, 5),
                             min_train_months: int = 120, step_months: int = 1) -> dict:
    """Compare the current macro rule with random-walk and relative-PPP baselines."""
    data = _validate_macro_frame(frame)
    if min_train_months < 36 or step_months < 1:
        raise ValueError("min_train_months must be >=36 and step_months must be positive.")
    spot = data["spot"].to_numpy(dtype=float)
    us = data["us_cpi"].to_numpy(dtype=float)
    ez = data["ez_cpi"].to_numpy(dtype=float)
    log_s, log_us, log_ez = np.log(spot), np.log(us), np.log(ez)
    # USD per EUR quote: q = log(S) + log(P_EUR) - log(P_US).
    q = log_s + log_ez - log_us
    reports = {}
    # The same origin appears in multiple horizon evaluations. Fit its AR/ADF
    # state once and reuse it for 1-, 3- and 5-year projections.
    origin_fit_cache = {}
    for years in horizons_years:
        years = int(years)
        if years < 1:
            raise ValueError("Forecast horizons must be positive whole years.")
        h = years * 12
        origins = range(max(min_train_months, 12), len(data) - h, step_months)
        actuals, origin_spots = [], []
        predictions = {"macro_model": [], "random_walk": [], "relative_ppp": []}
        model_types = {"AR1_mean_reverting": 0, "random_walk_with_drift": 0}
        origin_dates = []
        for i in origins:
            # CPI observations have already been lagged by one month upstream.
            # Trailing 12-month inflation is therefore known at this origin.
            pi_us = float(log_us[i] - log_us[i - 12])
            pi_ez = float(log_ez[i] - log_ez[i - 12])
            inflation_carry = (pi_us - pi_ez) * years
            if i not in origin_fit_cache:
                origin_fit_cache[i] = _fit_q_dynamics(q[:i + 1])
            q_hat, model_type = _forecast_q_from_fit(q[:i + 1], h, origin_fit_cache[i])
            model_types[model_type] += 1
            macro_log_spot = q_hat + log_us[i] - log_ez[i] + inflation_carry
            ppp_log_spot = q[i] + log_us[i] - log_ez[i] + inflation_carry
            predictions["macro_model"].append(macro_log_spot)
            predictions["random_walk"].append(log_s[i])
            predictions["relative_ppp"].append(ppp_log_spot)
            actuals.append(log_s[i + h])
            origin_spots.append(log_s[i])
            origin_dates.append(data.index[i].isoformat())
        actuals = np.asarray(actuals, dtype=float)
        origin_spots = np.asarray(origin_spots, dtype=float)
        n = len(actuals)
        if n < 20:
            reports[str(years)] = {
                "status": "insufficient_origins", "sample_count": n,
                "minimum_required": 20, "models": {},
            }
            continue
        model_scores = {
            name: _score(actuals, np.asarray(values), origin_spots)
            for name, values in predictions.items()
        }
        ppp_mae = model_scores["relative_ppp"]["mae_log_bps"]
        rw_mae = model_scores["random_walk"]["mae_log_bps"]
        model_mae = model_scores["macro_model"]["mae_log_bps"]
        reports[str(years)] = {
            "status": "scored",
            "horizon_months": h,
            "sample_count": n,
            "step_months": int(step_months),
            "first_origin": origin_dates[0],
            "last_origin": origin_dates[-1],
            "model_selection": "none; fixed expanding-origin comparison",
            "model_type_counts": model_types,
            "models": model_scores,
            "mae_skill_vs_random_walk": (
                float(1.0 - model_mae / rw_mae) if rw_mae > 0 else None
            ),
            "mae_skill_vs_relative_ppp": (
                float(1.0 - model_mae / ppp_mae) if ppp_mae > 0 else None
            ),
            "inference_warning": (
                "Forecast origins overlap at this horizon; observations are not independent. "
                "Scores are descriptive and do not establish a tradable edge."
            ),
        }
    return {
        "status": "success",
        "quote_convention": "USD per EUR",
        "real_exchange_rate_definition": "log(USD_per_EUR) + log(EUR_CPI) - log(US_CPI)",
        "evaluation": "expanding_origin; point-in-time trailing inflation; no future data in fitting",
        "minimum_training_months": int(min_train_months),
        "step_months": int(step_months),
        "horizons": reports,
    }
