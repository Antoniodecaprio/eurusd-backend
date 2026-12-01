"""Independent ARIMA engine for the EUR/USD macro real-exchange-rate series.

This module intentionally has no dependency on MSM, GaussianMixture, regime
labels, or any other model's validation result. ARIMA can fit, validate, and
forecast on its own. Regime models may consume its diagnostics downstream, but
must never be able to prevent its initialization or forecast generation.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

logger = logging.getLogger("eurusd_forecaster.arima")


@dataclass
class ARIMAResult:
    status: str
    order: tuple[int, int, int]
    observations: int
    forecast: list[float]
    lower_90: list[float]
    upper_90: list[float]
    fitted_last: Optional[float]
    aic: Optional[float]
    bic: Optional[float]
    adf_p_value: Optional[float]
    validation: dict[str, Any]
    selection: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["order"] = list(self.order)
        return result


def _clean_series(values: pd.Series | Any) -> pd.Series:
    series = pd.Series(values).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if isinstance(series.index, pd.DatetimeIndex):
        series = series[~series.index.duplicated(keep="last")].sort_index()
    return series


def _safe_adf_p(series: pd.Series) -> Optional[float]:
    try:
        if len(series) < 25 or float(series.std()) <= 1e-12:
            return None
        return float(adfuller(series.to_numpy(), regression="c", autolag="AIC")[1])
    except Exception as exc:
        logger.info("ARIMA ADF diagnostic unavailable (%s)", type(exc).__name__)
        return None


def _fit_one(series: pd.Series, order: tuple[int, int, int]):
    # Keep deterministic trend compatible with the integration order.
    trend = "c" if order[1] == 0 else "t"
    model = ARIMA(
        series,
        order=order,
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=False,
    )
    return model.fit(method_kwargs={"warn_convergence": False})


def _candidate_orders(max_p: int, max_q: int) -> list[tuple[int, int, int]]:
    # Small bounded search: predictable startup and no external auto-ARIMA
    # dependency. Differencing is tested both ways; diagnostics choose by AIC.
    orders = [
        (p, d, q)
        for d in (0, 1)
        for p in range(max_p + 1)
        for q in range(max_q + 1)
        if (p, d, q) != (0, 0, 0)
    ]
    return sorted(orders, key=lambda item: (sum(item), item[1], item[0], item[2]))


def _select_order(train: pd.Series, max_p: int, max_q: int):
    successful = []
    failures = []
    for order in _candidate_orders(max_p, max_q):
        try:
            fitted = _fit_one(train, order)
            aic = float(fitted.aic)
            if math.isfinite(aic):
                successful.append((aic, order, fitted))
        except Exception as exc:
            failures.append({"order": list(order), "error": type(exc).__name__})
    if successful:
        successful.sort(key=lambda item: item[0])
        return successful[0][1], successful[0][2], {
            "criterion": "AIC",
            "candidates_attempted": len(_candidate_orders(max_p, max_q)),
            "candidates_fitted": len(successful),
            "failed_candidates": failures[:8],
        }
    # A deliberately simple, independent fallback. The full engine still
    # produces a forecast if higher-order candidates fail.
    fallback_order = (0, 1, 0)
    fitted = _fit_one(train, fallback_order)
    return fallback_order, fitted, {
        "criterion": "independent_random_walk_fallback",
        "candidates_attempted": len(_candidate_orders(max_p, max_q)),
        "candidates_fitted": 0,
        "failed_candidates": failures[:8],
    }


def _validation(train: pd.Series, test: pd.Series, order: tuple[int, int, int]) -> dict[str, Any]:
    """One chronological holdout; informational only, never a startup gate."""
    try:
        fitted = _fit_one(train, order)
        predicted = np.asarray(fitted.forecast(steps=len(test)), dtype=float)
        actual = test.to_numpy(dtype=float)
        mae = float(np.mean(np.abs(actual - predicted)))
        rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

        # Naive last-value and train-mean-change baselines are reported beside
        # ARIMA. Positive skill is useful evidence, not proof of profitability.
        naive = np.repeat(float(train.iloc[-1]), len(test))
        naive_mae = float(np.mean(np.abs(actual - naive)))
        scale = naive_mae
        skill = float(1.0 - mae / scale) if scale > 1e-12 else None
        return {
            "status": "completed",
            "observations": int(len(test)),
            "mae": mae,
            "rmse": rmse,
            "naive_last_value_mae": naive_mae,
            "mae_skill_vs_naive": skill,
            "beats_naive_mae": bool(mae < naive_mae),
            "role": "diagnostic_only_not_a_forecast_availability_gate",
        }
    except Exception as exc:
        logger.warning("ARIMA holdout validation failed (%s)", type(exc).__name__)
        return {
            "status": "unavailable",
            "error": type(exc).__name__,
            "role": "diagnostic_only_not_a_forecast_availability_gate",
        }


def forecast_arima(
    values: pd.Series | Any,
    steps: int,
    *,
    max_p: int = 3,
    max_q: int = 3,
    validation_size: int = 12,
    min_observations: int = 48,
) -> dict[str, Any]:
    """Fit ARIMA to a monthly log real-exchange-rate series and forecast it.

    MSM/regime outputs are intentionally not accepted as arguments. A failed
    regime fit or regime validation therefore cannot block this function.
    """
    if not isinstance(steps, int) or steps < 1 or steps > 120:
        raise ValueError("steps must be an integer between 1 and 120")
    series = _clean_series(values)
    if len(series) < min_observations:
        raise ValueError(
            f"ARIMA requires at least {min_observations} clean observations; got {len(series)}"
        )
    if not np.isfinite(series.to_numpy()).all() or float(series.std()) <= 1e-12:
        raise ValueError("ARIMA input must contain finite, non-constant observations")

    # Holdout is used only to report out-of-sample evidence. Model fitting and
    # forecast generation proceed even if the holdout diagnostic cannot run.
    holdout_n = min(max(6, validation_size), max(0, len(series) // 4))
    train = series.iloc[:-holdout_n] if holdout_n and len(series) - holdout_n >= 36 else series
    test = series.iloc[-holdout_n:] if train is not series else series.iloc[0:0]

    order, selected_fit, selection = _select_order(train, max_p, max_q)
    validation = _validation(train, test, order) if len(test) >= 6 else {
        "status": "insufficient_holdout",
        "observations": int(len(test)),
        "role": "diagnostic_only_not_a_forecast_availability_gate",
    }

    # Refit selected order on the complete available history for live forecast.
    try:
        final_fit = _fit_one(series, order)
    except Exception as exc:
        logger.warning("Selected ARIMA order failed on full sample (%s); using ARIMA(0,1,0)", type(exc).__name__)
        order = (0, 1, 0)
        final_fit = _fit_one(series, order)
        selection["full_sample_fallback"] = "ARIMA(0,1,0)"

    predicted = final_fit.get_forecast(steps=steps)
    mean = np.asarray(predicted.predicted_mean, dtype=float)
    interval = np.asarray(predicted.conf_int(alpha=0.10), dtype=float)
    lower = interval[:, 0]
    upper = interval[:, 1]
    if not (np.isfinite(mean).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise RuntimeError("ARIMA returned non-finite forecast values")

    return ARIMAResult(
        status="success",
        order=order,
        observations=int(len(series)),
        forecast=mean.tolist(),
        lower_90=lower.tolist(),
        upper_90=upper.tolist(),
        fitted_last=float(final_fit.fittedvalues.iloc[-1]),
        aic=float(final_fit.aic) if math.isfinite(float(final_fit.aic)) else None,
        bic=float(final_fit.bic) if math.isfinite(float(final_fit.bic)) else None,
        adf_p_value=_safe_adf_p(series),
        validation=validation,
        selection=selection,
    ).to_dict()
