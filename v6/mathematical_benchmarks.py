"""Research-only H1/72 mathematical benchmark suite.

Every candidate is evaluated on common chronological, non-overlapping
72-completed-bar origins. ZERO_RETURN_EWMA is the primary benchmark: zero
conditional mean with an independently estimated RiskMetrics EWMA variance.
HAR-RV and Student-t GARCH/GJR-GARCH are volatility challengers, not production
forecast replacements. No candidate is automatically promoted.
"""
from __future__ import annotations

from math import erf, log, sqrt
import warnings
from typing import Any

import numpy as np
import pandas as pd

HORIZON_BARS = 72
DAILY_EWMA_LAMBDA = 0.94
H1_BARS_PER_ACTIVE_DAY = 24
# Preserve the daily RiskMetrics decay when moving to 24 observed H1 bars.
EWMA_LAMBDA = DAILY_EWMA_LAMBDA ** (1.0 / H1_BARS_PER_ACTIVE_DAY)
PIP_FACTOR = 10000.0
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
NORMAL_Z = {
    0.05: -1.6448536269514722,
    0.25: -0.6744897501960817,
    0.50: 0.0,
    0.75: 0.6744897501960817,
    0.95: 1.6448536269514722,
}


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(float(value) / sqrt(2.0)))


def _validate_h1_timestamps(index: pd.DatetimeIndex) -> dict[str, Any]:
    """Reject unexplained intraday holes; allow the normal weekend FX closure."""
    if index.tz is None:
        raise ValueError("benchmark_h1_timestamps_must_be_timezone_aware")
    utc = index.tz_convert("UTC")
    deltas = np.diff(utc.asi8) / 3.6e12
    invalid = []
    weekend_gaps = []
    holiday_gaps = []
    for i, hours in enumerate(deltas):
        if abs(float(hours) - 1.0) <= (1.0 / 60.0):
            continue
        start, end = utc[i], utc[i + 1]
        ordinary_weekend_closed = (
            30.0 <= float(hours) <= 96.0
            and start.weekday() in (4, 5)
            and end.weekday() in (6, 0, 1)
        )
        # EUR/USD may close early for Christmas. Allow this longer gap only
        # when explicitly anchored on 24/25 December, not any Thursday closure.
        christmas_session_closed = (
            60.0 <= float(hours) <= 96.0
            and (start.month, start.day) in {(12, 24), (12, 25)}
            and end.weekday() in (6, 0, 1)
        )
        if ordinary_weekend_closed:
            weekend_gaps.append(float(hours))
        elif christmas_session_closed:
            holiday_gaps.append(float(hours))
        else:
            invalid.append({
                "start": start.isoformat(),
                "end": end.isoformat(),
                "gap_hours": round(float(hours), 3),
            })
    if invalid:
        raise ValueError(
            "benchmark_unexplained_h1_timestamp_gaps:"
            + str(invalid[:5])
        )
    return {
        "status": "valid",
        "basis": "UTC hourly bars; Friday/Saturday to Sunday/Monday/Tuesday closure gaps allowed up to 96h",
        "intraday_gap_count": 0,
        "weekend_session_gap_count": len(weekend_gaps),
        "weekend_session_gap_hours": weekend_gaps[:20],
        "recognised_holiday_session_gap_count": len(holiday_gaps),
        "recognised_holiday_session_gap_hours": holiday_gaps[:20],
        "timezone": "UTC",
    }


def _probability_reliability(rows: list[dict[str, Any]], bins: int = 10) -> dict[str, Any]:
    """Equal-width reliability bins; descriptive only and not a calibrator."""
    if not rows:
        return {"status": "not_evaluable", "n": 0, "bins": []}
    probabilities = np.clip(
        np.asarray([row["probability_up"] for row in rows], dtype=float),
        0.0, 1.0,
    )
    outcomes = np.asarray([row["actual_up"] for row in rows], dtype=float)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    summary = []
    ece = 0.0
    n = len(probabilities)
    for i in range(int(bins)):
        mask = (
            (probabilities >= edges[i])
            & (
                probabilities <= edges[i + 1]
                if i == int(bins) - 1
                else probabilities < edges[i + 1]
            )
        )
        count = int(mask.sum())
        if count:
            mean_probability = float(np.mean(probabilities[mask]))
            observed_frequency = float(np.mean(outcomes[mask]))
            gap = abs(mean_probability - observed_frequency)
            ece += (count / n) * gap
        else:
            mean_probability = observed_frequency = gap = None
        summary.append({
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "n": count,
            "mean_probability_up": mean_probability,
            "observed_up_frequency": observed_frequency,
            "absolute_calibration_gap": gap,
        })
    return {
        "status": "descriptive_reliability_check",
        "n": n,
        "expected_calibration_error": float(ece),
        "bins": summary,
        "interpretation": (
            "Equal-width bins are descriptive. With few origins, bin estimates are noisy; "
            "they are not used to recalibrate probabilities or promote models."
        ),
    }


def _laplace_smoothed_prevalence(
    labels: list[int] | np.ndarray,
    *,
    minimum_observations: int = 5,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> dict[str, Any]:
    """Beta-prior smoothed training-only up-frequency for binary H-bar labels."""
    values = np.asarray(labels, dtype=float).reshape(-1)
    if not np.isfinite(values).all() or np.any((values != 0.0) & (values != 1.0)):
        raise ValueError("historical_prevalence_labels_must_be_binary")
    a, b = float(alpha), float(beta)
    if not np.isfinite([a, b]).all() or a <= 0.0 or b <= 0.0:
        raise ValueError("historical_prevalence_beta_prior_invalid")
    n = int(len(values))
    if n < int(minimum_observations):
        return {
            "probability_up": 0.5,
            "status": "insufficient_history_fallback",
            "observations": n,
            "up_count": int(values.sum()) if n else 0,
            "prior_alpha": a,
            "prior_beta": b,
        }
    up = int(values.sum())
    probability = (up + a) / (n + a + b)
    return {
        "probability_up": float(np.clip(probability, 0.001, 0.999)),
        "status": "laplace_smoothed_training_prevalence",
        "observations": n,
        "up_count": up,
        "prior_alpha": a,
        "prior_beta": b,
    }


def _past_only_volatility_regime(
    training_returns: np.ndarray,
    *,
    lookback_bars: int = 24,
    high_quantile: float = 0.75,
) -> dict[str, Any]:
    """Classify only from completed returns before the forecast origin."""
    values = np.asarray(training_returns, dtype=float).reshape(-1)
    width = int(lookback_bars)
    if width < 2 or len(values) < width * 3 or not np.isfinite(values).all():
        raise ValueError("volatility_regime_insufficient_training_returns")
    rolling_rv = np.asarray([
        float(np.sum(values[i-width+1:i+1] ** 2))
        for i in range(width - 1, len(values))
    ], dtype=float)
    if len(rolling_rv) < 3 or not np.isfinite(rolling_rv).all():
        raise ValueError("volatility_regime_invalid_rolling_variance")
    threshold = float(np.quantile(rolling_rv, float(high_quantile)))
    current = float(rolling_rv[-1])
    return {
        "label": "high_volatility" if current >= threshold else "normal_volatility",
        "lookback_bars": width,
        "high_quantile": float(high_quantile),
        "current_trailing_realized_variance": current,
        "training_high_volatility_threshold": threshold,
        "training_windows": int(len(rolling_rv)),
        "classification_timestamp_policy": "uses only returns ending at forecast origin",
        "uses_future_observations": False,
    }


def _ewma_one_bar_variance(returns: np.ndarray, decay: float = EWMA_LAMBDA) -> float:
    """RiskMetrics-style zero-mean EWMA conditional variance after the last return."""
    values = np.asarray(returns, dtype=float).reshape(-1)
    if len(values) < 30 or not np.isfinite(values).all():
        raise ValueError("ewma_insufficient_or_invalid_returns")
    lam = float(decay)
    if not 0.0 < lam < 1.0:
        raise ValueError("ewma_decay_must_be_between_zero_and_one")
    seed_n = min(50, len(values))
    variance = float(np.mean(values[:seed_n] ** 2))
    for value in values[seed_n:]:
        variance = lam * variance + (1.0 - lam) * float(value) ** 2
    if not np.isfinite(variance) or variance <= 1e-14:
        variance = max(float(np.var(values, ddof=1)), 1e-12)
    return float(variance)


def _ewma_horizon_variance(
    returns: np.ndarray,
    horizon_bars: int = HORIZON_BARS,
    decay: float = EWMA_LAMBDA,
) -> dict[str, Any]:
    """Expected integrated H-bar variance under mean-reverting EWMA forecasts."""
    values = np.asarray(returns, dtype=float).reshape(-1)
    horizon = int(horizon_bars)
    lam = float(decay)
    if horizon < 1:
        raise ValueError("ewma_horizon_must_be_positive")
    if not 0.0 < lam < 1.0:
        raise ValueError("ewma_decay_must_be_between_zero_and_one")
    one_bar = _ewma_one_bar_variance(values, decay=lam)
    long_run = float(np.mean(values ** 2))
    if not np.isfinite(long_run) or long_run <= 1e-14:
        long_run = max(float(np.var(values, ddof=1)), 1e-12)
    powers = np.power(lam, np.arange(horizon, dtype=float))
    expected_path = long_run + (one_bar - long_run) * powers
    integrated = float(np.sum(expected_path))
    if not np.isfinite(integrated) or integrated <= 1e-12:
        raise ValueError("ewma_integrated_horizon_variance_invalid")
    return {
        "one_bar_variance": float(one_bar),
        "long_run_variance": float(long_run),
        "horizon_variance": integrated,
        "horizon_bars": horizon,
        "decay": lam,
        "mean_future_bar_variance": float(integrated / horizon),
        "terminal_expected_variance": float(expected_path[-1]),
        "method": "RiskMetrics_EWMA_expected_integrated_variance_with_long_run_reversion",
        "uses_future_observations": False,
        "assumption": "future squared returns have expectation equal to the training-period long-run second moment",
    }



def _har_rv_forecast(
    returns: np.ndarray,
    horizon_bars: int = HORIZON_BARS,
    *,
    block_bars: int = 24,
    ridge_alpha: float = 5.0,
) -> dict[str, Any]:
    """HAR-RV on 24-observed-H1-bar blocks, recursively forecast forward.

    These fixed observed-bar blocks are not calendar-day or broker-session
    buckets. The model predicts next-block log realised variance using the
    prior 1, 5 and 22 block RVs. It is a slow variance challenger only.
    """
    values = np.asarray(returns, dtype=float).reshape(-1)
    if not np.isfinite(values).all() or len(values) < 900:
        raise ValueError("har_rv_insufficient_or_invalid_returns")
    block = int(block_bars)
    if block < 2 or horizon_bars % block:
        raise ValueError("har_rv_horizon_must_be_multiple_of_block_bars")
    blocks_n = len(values) // block
    blocks = values[-blocks_n * block:].reshape(blocks_n, block)
    rv = np.sum(blocks ** 2, axis=1)
    log_rv = np.log(np.maximum(rv, 1e-14))
    x_rows, y_rows = [], []
    for target_index in range(22, len(log_rv)):
        x_rows.append([
            log_rv[target_index - 1],
            float(np.mean(log_rv[target_index - 5:target_index])),
            float(np.mean(log_rv[target_index - 22:target_index])),
        ])
        y_rows.append(log_rv[target_index])
    if len(y_rows) < 25:
        raise ValueError("har_rv_insufficient_training_blocks")

    from sklearn.linear_model import Ridge
    model = Ridge(alpha=float(ridge_alpha), fit_intercept=True)
    model.fit(np.asarray(x_rows, dtype=float), np.asarray(y_rows, dtype=float))
    history = list(map(float, log_rv))
    lower, upper = np.quantile(log_rv, [0.01, 0.99])
    predicted_blocks = []
    for _ in range(horizon_bars // block):
        x = np.asarray([[
            history[-1],
            float(np.mean(history[-5:])),
            float(np.mean(history[-22:])),
        ]])
        next_log_rv = float(np.clip(float(model.predict(x)[0]), lower, upper))
        next_rv = float(np.exp(next_log_rv))
        predicted_blocks.append(next_rv)
        history.append(next_log_rv)
    integrated_variance = float(sum(predicted_blocks))
    if not np.isfinite(integrated_variance) or integrated_variance <= 1e-12:
        raise ValueError("har_rv_forecast_variance_invalid")
    return {
        "variance": integrated_variance,
        "block_forecasts": predicted_blocks,
        "training_blocks": int(len(y_rows)),
        "block_bars": block,
        "method": "ridge_har_rv_log_variance_1_5_22_observed_bar_blocks",
        "ridge_alpha": float(ridge_alpha),
        "uses_future_observations": False,
    }


def _garch_t_forecast(
    returns: np.ndarray,
    horizon_bars: int = HORIZON_BARS,
    *,
    gjr: bool = False,
    egarch: bool = False,
    simulations: int = 1500,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Fit GARCH(1,1) or GJR-GARCH(1,1) with Student-t shocks and simulate H bars."""
    values = np.asarray(returns, dtype=float).reshape(-1)[-2000:]
    if len(values) < 500 or not np.isfinite(values).all():
        raise ValueError("garch_insufficient_or_invalid_returns")
    try:
        from arch import arch_model
    except ImportError as exc:
        raise RuntimeError("arch_dependency_not_installed") from exc

    scaled = values * PIP_FACTOR
    if gjr and egarch:
        raise ValueError("garch_variant_must_be_exclusive")
    volatility_model = "EGARCH" if egarch else "GARCH"
    asymmetric_order = 1 if (gjr or egarch) else 0
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
    diagnostic_lags = min(10, max(2, len(scaled) // 20))
    pre_fit_ljung = acorr_ljungbox(
        scaled, lags=[diagnostic_lags], return_df=True
    )
    pre_fit_ljung_statistic = float(pre_fit_ljung["lb_stat"].iloc[-1])
    pre_fit_ljung_pvalue = float(pre_fit_ljung["lb_pvalue"].iloc[-1])
    initial_arch_lm_stat, initial_arch_lm_pvalue, _, _ = het_arch(
        scaled, nlags=diagnostic_lags
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = arch_model(
            scaled,
            mean="Zero",
            vol=volatility_model,
            p=1,
            o=asymmetric_order,
            q=1,
            dist="t",
            rescale=False,
        )
        fitted = model.fit(
            disp="off",
            show_warning=False,
            options={"maxiter": 160},
        )
    convergence = int(getattr(fitted, "convergence_flag", 1))
    standardized_residuals = np.asarray(fitted.std_resid, dtype=float)
    standardized_residuals = standardized_residuals[np.isfinite(standardized_residuals)]
    if len(standardized_residuals) < 100:
        raise ValueError("garch_too_few_standardized_residuals")
    residual_lags = min(10, max(2, len(standardized_residuals) // 20))
    residual_ljung = acorr_ljungbox(
        standardized_residuals, lags=[residual_lags], return_df=True
    )
    residual_arch_stat, residual_arch_pvalue, _, _ = het_arch(
        standardized_residuals, nlags=residual_lags
    )
    residual_ljung_pvalue = float(residual_ljung["lb_pvalue"].iloc[-1])
    residual_diagnostics = {
        "pre_fit_return_ljung_box_statistic": pre_fit_ljung_statistic,
        "pre_fit_return_ljung_box_pvalue": pre_fit_ljung_pvalue,
        "pre_fit_serial_dependence_detected_at_5pct": bool(pre_fit_ljung_pvalue < 0.05),
        "initial_arch_lm_statistic": float(initial_arch_lm_stat),
        "initial_arch_lm_pvalue": float(initial_arch_lm_pvalue),
        "standardized_residual_ljung_box_statistic": float(residual_ljung["lb_stat"].iloc[-1]),
        "standardized_residual_ljung_box_pvalue": residual_ljung_pvalue,
        "standardized_residual_arch_lm_statistic": float(residual_arch_stat),
        "standardized_residual_arch_lm_pvalue": float(residual_arch_pvalue),
        "lags": int(residual_lags),
        "pre_fit_arch_effect_detected_at_5pct": bool(initial_arch_lm_pvalue < 0.05),
        "residual_mean_autocorrelation_detected_at_5pct": bool(residual_ljung_pvalue < 0.05),
        "residual_arch_effect_detected_at_5pct": bool(residual_arch_pvalue < 0.05),
        "adequacy_status": (
            "residual_diagnostics_flagged"
            if residual_ljung_pvalue < 0.05 or residual_arch_pvalue < 0.05
            else "no_5pct_residual_diagnostic_rejection"
        ),
        "interpretation": "Pre-fit Ljung-Box checks the zero-mean/serial-independence assumption; ARCH-LM checks volatility clustering; post-fit standardized-residual tests check remaining dependence. These are specification checks, not proof of correct conditional distribution or out-of-sample forecast value.",
    }
    params = fitted.params
    omega = float(params.get("omega", np.nan))
    alpha = float(params.get("alpha[1]", np.nan))
    beta = float(params.get("beta[1]", np.nan))
    gamma = float(params.get("gamma[1]", 0.0)) if gjr else 0.0
    degrees = float(params.get("nu", np.nan))
    persistence = alpha + beta + 0.5 * gamma
    if egarch:
        # EGARCH evolves log conditional variance; positivity of omega/alpha
        # is not required. The key persistence check is |beta| < 1.
        stationarity_measure = abs(beta)
        stable = stationarity_measure < 0.999
    else:
        stationarity_measure = persistence
        stable = (
            omega > 0
            and alpha >= 0
            and beta >= 0
            and (alpha + gamma >= 0 if gjr else gamma == 0.0)
            and persistence < 0.999
        )
    if (
        convergence != 0
        or not np.isfinite([omega, alpha, beta, gamma, degrees]).all()
        or degrees <= 2.05
        or not stable
    ):
        raise ValueError(
            "garch_fit_failed_convergence_or_stationarity_gate:"
            f"variant={'EGARCH' if egarch else 'GJR-GARCH' if gjr else 'GARCH'},"
            f"convergence={convergence},omega={omega:.6g},alpha={alpha:.6g},"
            f"gamma={gamma:.6g},beta={beta:.6g},"
            f"stationarity_measure={stationarity_measure:.6g},"
            f"nu={degrees:.6g}"
        )

    rng = np.random.default_rng(int(seed))
    standardizer = sqrt(degrees / (degrees - 2.0))
    if egarch:
        def standardized_student_t(shape):
            return rng.standard_t(degrees, size=shape) / standardizer

        simulated_forecast = fitted.forecast(
            horizon=int(horizon_bars),
            method="simulation",
            simulations=max(500, int(simulations)),
            reindex=False,
            rng=standardized_student_t,
        )
        path_values = getattr(
            getattr(simulated_forecast, "simulations", None), "values", None
        )
        if path_values is None:
            raise ValueError("egarch_simulation_paths_unavailable")
        paths = np.asarray(path_values, dtype=float)
        if paths.ndim != 3 or paths.shape[-1] != int(horizon_bars):
            raise ValueError("egarch_simulation_path_shape_invalid")
        terminal_pips = np.sum(paths[-1], axis=1)
        simulated = terminal_pips / PIP_FACTOR
    else:
        conditional_vol = np.asarray(fitted.conditional_volatility, dtype=float)
        variance_state = np.full(
            max(500, int(simulations)), float(conditional_vol[-1] ** 2), dtype=float
        )
        if not np.isfinite(variance_state).all() or variance_state[0] <= 0:
            raise ValueError("garch_last_conditional_variance_invalid")
        cumulative = np.zeros(len(variance_state), dtype=float)
        for _ in range(int(horizon_bars)):
            shock = rng.standard_t(degrees, size=len(cumulative)) / standardizer
            epsilon = np.sqrt(np.maximum(variance_state, 1e-12)) * shock
            cumulative += epsilon
            variance_state = (
                omega + alpha * epsilon ** 2 + beta * variance_state
                + gamma * epsilon ** 2 * (epsilon < 0.0)
            )
            variance_state = np.maximum(variance_state, 1e-12)
        simulated = cumulative / PIP_FACTOR
    quantile_values = np.quantile(simulated, QUANTILES)
    forecast_variance = float(np.mean(simulated ** 2))
    if not np.isfinite(forecast_variance) or forecast_variance <= 1e-12:
        raise ValueError("garch_simulated_integrated_variance_invalid")
    return {
        "variance": forecast_variance,
        "mean": 0.0,
        "probability_up": float(np.mean(simulated > 0.0)),
        "quantiles": {
            f"q{int(q * 100):02d}": float(value)
            for q, value in zip(QUANTILES, quantile_values)
        },
        "method": (
            "EGARCH_1_1_student_t_arch_simulation" if egarch else
            "GJR_GARCH_1_1_student_t_simulation" if gjr else
            "GARCH_1_1_student_t_simulation"
        ),
        "training_observations": int(len(values)),
        "simulations": int(len(simulated)),
        "omega": omega,
        "alpha": alpha,
        "gamma": gamma,
        "beta": beta,
        "persistence": float(stationarity_measure),
        "stationarity_measure": float(stationarity_measure),
        "stationarity_measure_definition": "abs(beta)" if egarch else "alpha + beta + 0.5*gamma",
        "degrees_of_freedom": degrees,
        "convergence_flag": convergence,
        "residual_diagnostics": residual_diagnostics,
        "stationarity_gate": (
            "abs(beta) < 0.999" if egarch else
            "omega>0; alpha>=0; beta>=0; alpha+gamma>=0; alpha+beta+0.5*gamma<0.999"
            if gjr else
            "omega>0; alpha>=0; beta>=0; alpha+beta<0.999"
        ),
        "uses_future_observations": False,
    }


def _normal_forecast(mean: float, variance: float) -> dict[str, Any]:
    if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 1e-12:
        raise ValueError("normal_forecast_invalid_mean_or_variance")
    sigma = sqrt(float(variance))
    return {
        "mean": float(mean),
        "variance": float(variance),
        "probability_up": float(np.clip(_normal_cdf(float(mean) / sigma), 0.001, 0.999)),
        "quantiles": {
            f"q{int(q * 100):02d}": float(mean + NORMAL_Z[q] * sigma)
            for q in QUANTILES
        },
        "method": "normal_moment_approximation",
    }


def _pinball(actual: float, forecast: float, quantile: float) -> float:
    error = float(actual) - float(forecast)
    return float(max(quantile * error, (quantile - 1.0) * error) * PIP_FACTOR)


def _wilson_lower_bound(successes: int, trials: int, z: float = 1.959963984540054) -> float | None:
    """Two-sided 95% Wilson lower confidence bound for a binomial rate."""
    n = int(trials)
    k = int(successes)
    if n <= 0 or k < 0 or k > n:
        return None
    p = k / n
    z2 = float(z) ** 2
    denominator = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    radius = float(z) * sqrt((p * (1.0 - p) / n) + z2 / (4.0 * n ** 2))
    return float(max(0.0, (centre - radius) / denominator))


def _metric_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"status": "insufficient_evaluations", "n": 0}
    actual = np.asarray([r["actual_return"] for r in rows], dtype=float)
    predicted = np.asarray([r["mean"] for r in rows], dtype=float)
    outcome = np.asarray([r["actual_up"] for r in rows], dtype=float)
    probabilities = np.clip(
        np.asarray([r["probability_up"] for r in rows], dtype=float),
        1e-8, 1.0 - 1e-8,
    )
    forecast_var = np.maximum(
        np.asarray([r["variance"] for r in rows], dtype=float), 1e-12
    )
    actual_rv = np.maximum(
        np.asarray([r["realized_variance"] for r in rows], dtype=float), 1e-12
    )
    error_pips = (predicted - actual) * PIP_FACTOR
    # A 50/50 probability is a neutral forecast, not a bullish forecast.
    # Exclude exact/near ties from directional accuracy and report directional
    # coverage separately so the zero-return baseline is not mislabeled UP.
    directional_mask = np.abs(probabilities - 0.5) > 1e-12
    directional_call_count = int(directional_mask.sum())
    directional_accuracy = (
        float(np.mean(
            (probabilities[directional_mask] > 0.5)
            == (outcome[directional_mask] == 1.0)
        ))
        if directional_call_count else None
    )
    directional_coverage = float(directional_call_count / len(probabilities))
    pinball = {}
    for q in QUANTILES:
        key = f"q{int(q * 100):02d}"
        losses = [
            _pinball(r["actual_return"], r["quantiles"][key], q)
            for r in rows if key in r["quantiles"]
        ]
        if losses:
            pinball[key] = {"mean_loss_pips": float(np.mean(losses)), "n": len(losses)}
    q05 = np.asarray([r["quantiles"].get("q05", np.nan) for r in rows])
    q25 = np.asarray([r["quantiles"].get("q25", np.nan) for r in rows])
    q75 = np.asarray([r["quantiles"].get("q75", np.nan) for r in rows])
    q95 = np.asarray([r["quantiles"].get("q95", np.nan) for r in rows])
    valid_90 = (
        np.isfinite(actual) & np.isfinite(q05) & np.isfinite(q95)
        & (q05 <= q95)
    )
    coverage_90_n = int(valid_90.sum())
    coverage_90_successes = int(np.sum(
        valid_90 & (actual >= q05) & (actual <= q95)
    ))
    coverage_90_rate = (
        float(coverage_90_successes / coverage_90_n)
        if coverage_90_n else None
    )
    coverage_90_wilson_lower = _wilson_lower_bound(
        coverage_90_successes, coverage_90_n
    )
    reliability = _probability_reliability(rows)
    return {
        "status": "provisional" if len(rows) < 30 else "evaluated",
        "n": int(len(rows)),
        "mae_return_pips": float(np.mean(np.abs(error_pips))),
        "rmse_return_pips": float(np.sqrt(np.mean(error_pips ** 2))),
        "bias_return_pips": float(np.mean(error_pips)),
        "brier_score": float(np.mean((probabilities - outcome) ** 2)),
        "log_loss": float(-np.mean(
            outcome * np.log(probabilities) + (1.0 - outcome) * np.log(1.0 - probabilities)
        )),
        "directional_accuracy": directional_accuracy,
        "directional_call_count": directional_call_count,
        "directional_coverage": directional_coverage,
        "directional_tie_count": int(len(probabilities) - directional_call_count),
        "mean_predicted_probability_up": float(np.mean(probabilities)),
        "observed_up_frequency": float(np.mean(outcome)),
        "probability_reliability": reliability,
        "qlike": float(np.mean(np.log(forecast_var) + actual_rv / forecast_var)),
        "interval_50_coverage": float(np.mean((actual >= q25) & (actual <= q75))) if np.isfinite(q25).all() and np.isfinite(q75).all() else None,
        "interval_90_coverage": coverage_90_rate,
        "interval_90_coverage_n": coverage_90_n,
        "interval_90_coverage_successes": coverage_90_successes,
        "interval_90_coverage_wilson_lower_95": coverage_90_wilson_lower,
        "mean_interval_50_width_pips": float(np.nanmean(q75 - q25) * PIP_FACTOR),
        "mean_interval_90_width_pips": float(np.nanmean(q95 - q05) * PIP_FACTOR),
        "quantile_pinball_loss": pinball,
    }


def _moving_block_bootstrap_improvement(
    baseline_losses: np.ndarray,
    candidate_losses: np.ndarray,
    *,
    block_length: int = 3,
    replicates: int = 1500,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Paired circular moving-block CI for baseline loss minus candidate loss."""
    base = np.asarray(baseline_losses, dtype=float).reshape(-1)
    candidate = np.asarray(candidate_losses, dtype=float).reshape(-1)
    if base.shape != candidate.shape:
        raise ValueError("paired_bootstrap_loss_arrays_must_match")
    valid = np.isfinite(base) & np.isfinite(candidate)
    difference = base[valid] - candidate[valid]
    n = len(difference)
    if n < 12:
        return {
            "status": "insufficient_independent_origins", "n": n,
            "minimum_n": 12,
            "mean_improvement": float(np.mean(difference)) if n else None,
            "lower_95": None, "upper_95": None,
        }
    length = max(1, min(int(block_length), n))
    independent_blocks = n // length
    if independent_blocks < 12:
        return {
            "status": "insufficient_independent_blocks",
            "n": n,
            "block_length_origins": length,
            "independent_blocks": int(independent_blocks),
            "minimum_independent_blocks": 12,
            "mean_improvement": float(np.mean(difference)),
            "lower_95": None,
            "upper_95": None,
        }
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / length))
    offsets = np.arange(length)
    boot = np.empty(int(replicates), dtype=float)
    for b in range(int(replicates)):
        starts = rng.integers(0, n, size=n_blocks)
        indexes = np.concatenate([(start + offsets) % n for start in starts])[:n]
        boot[b] = float(np.mean(difference[indexes]))
    return {
        "status": "estimated", "n": n, "block_length_origins": length,
        "replicates": int(replicates),
        "mean_improvement": float(np.mean(difference)),
        "lower_95": float(np.quantile(boot, 0.025)),
        "upper_95": float(np.quantile(boot, 0.975)),
        "positive_means_candidate_better": True,
        "method": "paired_circular_moving_block_bootstrap",
    }


def _origin_block_lengths(
    rows: list[dict[str, Any]],
    horizon_bars: int = HORIZON_BARS,
) -> tuple[int, ...]:
    """Choose bootstrap blocks spanning 1x, 1.5x and 2x the bar horizon."""
    positions = sorted({
        int(row["origin_position"])
        for row in rows
        if row.get("origin_position") is not None
    })
    if len(positions) >= 2:
        steps = np.diff(np.asarray(positions, dtype=int))
        positive = steps[steps > 0]
        step = float(np.median(positive)) if len(positive) else float(horizon_bars)
    else:
        step = float(horizon_bars)
    base = max(1, int(np.ceil(float(horizon_bars) / max(step, 1.0))))
    lengths = {
        base,
        max(base + 1, int(np.ceil(base * 1.5))),
        max(base + 2, int(np.ceil(base * 2.0))),
    }
    return tuple(sorted(lengths))



def _probability_skill_comparison(
    candidate_rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    *,
    include_final_holdout: bool = False,
    holdout_fraction: float = 0.20,
) -> dict[str, Any]:
    """Compare probabilities on common origins; reserve the latest block as a lockbox."""
    reference_by_origin = {row["origin"]: row for row in reference_rows}
    common = [row for row in candidate_rows if row["origin"] in reference_by_origin]
    reference = [reference_by_origin[row["origin"]] for row in common]
    if not common:
        return {"status": "no_common_origins", "n_common_origins": 0}

    n_total = len(common)
    forecast_availability = float(n_total / len(reference_rows)) if reference_rows else 0.0
    forecast_coverage_gate = forecast_availability >= 0.95
    holdout_n = max(1, int(np.ceil(n_total * float(holdout_fraction)))) if n_total >= 10 else 0
    development_n = n_total - holdout_n
    dev_candidate, dev_reference = common[:development_n], reference[:development_n]
    hold_candidate, hold_reference = common[development_n:], reference[development_n:]
    candidate_p = np.clip(np.asarray([r["probability_up"] for r in dev_candidate], dtype=float), 1e-8, 1.0-1e-8)
    reference_p = np.clip(np.asarray([r["probability_up"] for r in dev_reference], dtype=float), 1e-8, 1.0-1e-8)
    y = np.asarray([r["actual_up"] for r in dev_candidate], dtype=float)
    candidate_brier = (candidate_p - y) ** 2
    reference_brier = (reference_p - y) ** 2
    candidate_log = -(y*np.log(candidate_p) + (1.0-y)*np.log(1.0-candidate_p))
    reference_log = -(y*np.log(reference_p) + (1.0-y)*np.log(1.0-reference_p))
    block_lengths = _origin_block_lengths(dev_candidate)
    bootstrap = {
        str(length): _moving_block_bootstrap_improvement(
            reference_brier, candidate_brier,
            block_length=length, seed=20261400+length,
        )
        for length in block_lengths
    }
    folds = []
    for number, selection in enumerate(np.array_split(np.arange(development_n), 3), start=1):
        cp, rp, outcomes = candidate_p[selection], reference_p[selection], y[selection]
        if not len(outcomes):
            folds.append({"fold": number, "n": 0, "brier_skill": None})
            continue
        cb, rb = (cp-outcomes)**2, (rp-outcomes)**2
        folds.append({
            "fold": number,
            "period_start": dev_candidate[int(selection[0])]["origin"],
            "period_end": dev_candidate[int(selection[-1])]["origin"],
            "n": int(len(outcomes)),
            "candidate_brier": float(np.mean(cb)),
            "reference_brier": float(np.mean(rb)),
            "brier_skill": float(1.0-np.mean(cb)/np.mean(rb)) if np.mean(rb)>0 else None,
            "candidate_log_loss": float(np.mean(-(outcomes*np.log(cp)+(1.0-outcomes)*np.log(1.0-cp)))),
            "reference_log_loss": float(np.mean(-(outcomes*np.log(rp)+(1.0-outcomes)*np.log(1.0-rp)))),
        })
    positive_folds = sum(1 for fold in folds if fold.get("brier_skill") is not None and fold["brier_skill"] > 0)
    robust_bootstrap = bool(all(
        item.get("status") == "estimated" and item.get("lower_95") is not None and item["lower_95"] > 0
        for item in bootstrap.values()
    ))
    dev_cb = float(np.mean(candidate_brier)) if len(candidate_brier) else None
    dev_rb = float(np.mean(reference_brier)) if len(reference_brier) else None
    dev_cl = float(np.mean(candidate_log)) if len(candidate_log) else None
    dev_rl = float(np.mean(reference_log)) if len(reference_log) else None

    holdout = {
        "status": "not_released",
        "n_withheld_origins": int(len(hold_candidate)),
        "release_policy": "release only after development decisions and candidate specifications are frozen",
    }
    if include_final_holdout and hold_candidate:
        hp = np.clip(np.asarray([r["probability_up"] for r in hold_candidate], dtype=float), 1e-8, 1.0-1e-8)
        hr = np.clip(np.asarray([r["probability_up"] for r in hold_reference], dtype=float), 1e-8, 1.0-1e-8)
        hy = np.asarray([r["actual_up"] for r in hold_candidate], dtype=float)
        cb = float(np.mean((hp-hy)**2))
        rb = float(np.mean((hr-hy)**2))
        cl = float(np.mean(-(hy*np.log(hp)+(1.0-hy)*np.log(1.0-hp))))
        rl = float(np.mean(-(hy*np.log(hr)+(1.0-hy)*np.log(1.0-hr))))
        holdout = {
            "status": "released_confirmatory_only",
            "n": int(len(hold_candidate)),
            "candidate_brier": cb,
            "reference_brier": rb,
            "brier_skill": float(1.0-cb/rb) if rb > 0 else None,
            "candidate_log_loss": cl,
            "reference_log_loss": rl,
            "log_loss_not_worse": bool(cl <= rl),
            "warning": "Do not tune models, features or thresholds on this released holdout.",
        }
    development_gate = bool(
        development_n >= 100 and positive_folds >= 2 and robust_bootstrap
        and dev_cl is not None and dev_rl is not None and dev_cl <= dev_rl
        and forecast_coverage_gate
    )
    holdout_gate = bool(
        holdout.get("status") == "released_confirmatory_only"
        and holdout.get("brier_skill") is not None
        and holdout["brier_skill"] > 0
        and holdout.get("log_loss_not_worse") is True
    )
    return {
        "status": "provisional" if development_n < 100 else "development_evaluated",
        "n_common_origins": int(n_total),
        "development_n_origins": int(development_n),
        "final_holdout_n_origins_withheld": int(holdout_n),
        "development_candidate_brier": dev_cb,
        "development_reference_brier": dev_rb,
        "development_brier_skill": float(1.0-dev_cb/dev_rb) if dev_cb is not None and dev_rb is not None and dev_rb > 0 else None,
        "development_candidate_log_loss": dev_cl,
        "development_reference_log_loss": dev_rl,
        "development_log_loss_skill": float(1.0-dev_cl/dev_rl) if dev_cl is not None and dev_rl is not None and dev_rl > 0 else None,
        "chronological_development_folds": folds,
        "positive_brier_skill_fold_count": int(positive_folds),
        "paired_brier_bootstrap_by_horizon_block": bootstrap,
        "robust_positive_bootstrap_all_block_lengths": robust_bootstrap,
        "forecast_availability_rate": forecast_availability,
        "minimum_forecast_availability_rate": 0.95,
        "forecast_coverage_gate_passed": forecast_coverage_gate,
        "development_gate_passed": development_gate,
        "final_holdout": holdout,
        "promotion_gate_passed": bool(development_gate and holdout_gate),
        "origin_alignment": "exact timestamp intersection",
        "bootstrap_policy": {
            "block_lengths_in_origins": list(block_lengths),
            "minimum_independent_blocks_per_length": 12,
            "interpretation": "block lengths span 1x, 1.5x and 2x the 72-bar forecast horizon",
        },
        "reference": "rolling training-only Laplace-smoothed Beta(1,1) prevalence from prior non-overlapping 72-bar labels",
    }



def _skill_report(
    candidate_rows: list[dict[str, Any]],
    baseline_rows: list[dict[str, Any]],
    *,
    include_final_holdout: bool = False,
    holdout_fraction: float = 0.20,
) -> dict[str, Any]:
    """Compare candidates on development origins and keep the latest block as lockbox."""
    baseline_by_origin = {row["origin"]: row for row in baseline_rows}
    common = [row for row in candidate_rows if row["origin"] in baseline_by_origin]
    base = [baseline_by_origin[row["origin"]] for row in common]
    if not common:
        return {"status": "no_common_origins", "n": 0}
    n_total = len(common)
    forecast_availability = float(n_total / len(baseline_rows)) if baseline_rows else 0.0
    forecast_coverage_gate = forecast_availability >= 0.95
    holdout_n = max(1, int(np.ceil(n_total * float(holdout_fraction)))) if n_total >= 10 else 0
    development_n = n_total - holdout_n
    dev_candidate, dev_base = common[:development_n], base[:development_n]
    hold_candidate, hold_base = common[development_n:], base[development_n:]
    candidate_metrics, baseline_metrics = _metric_row(dev_candidate), _metric_row(dev_base)

    skill = {}
    for metric, key in (
        ("rmse_skill", "rmse_return_pips"), ("mae_skill", "mae_return_pips"),
        ("brier_skill", "brier_score"), ("log_loss_skill", "log_loss"),
    ):
        bv, cv = baseline_metrics.get(key), candidate_metrics.get(key)
        skill[metric] = float(1.0-cv/bv) if bv is not None and cv is not None and bv > 0 else None
    # QLIKE contains log forecast variance and can be negative; compare its
    # paired loss difference rather than computing an invalid ratio.
    qlike_improvement = (
        float(baseline_metrics["qlike"] - candidate_metrics["qlike"])
        if baseline_metrics.get("qlike") is not None and candidate_metrics.get("qlike") is not None
        else None
    )

    base_brier = np.asarray([(r["probability_up"]-r["actual_up"])**2 for r in dev_base], dtype=float)
    cand_brier = np.asarray([(r["probability_up"]-r["actual_up"])**2 for r in dev_candidate], dtype=float)
    base_se = np.asarray([((r["mean"]-r["actual_return"])*PIP_FACTOR)**2 for r in dev_base], dtype=float)
    cand_se = np.asarray([((r["mean"]-r["actual_return"])*PIP_FACTOR)**2 for r in dev_candidate], dtype=float)
    base_qlike = np.asarray([
        np.log(max(float(r["variance"]), 1e-12)) + float(r["realized_variance"])/max(float(r["variance"]), 1e-12)
        for r in dev_base
    ], dtype=float)
    cand_qlike = np.asarray([
        np.log(max(float(r["variance"]), 1e-12)) + float(r["realized_variance"])/max(float(r["variance"]), 1e-12)
        for r in dev_candidate
    ], dtype=float)
    block_lengths = _origin_block_lengths(dev_candidate)
    brier_bootstrap = {
        str(length): _moving_block_bootstrap_improvement(
            base_brier, cand_brier, block_length=length, seed=20261229+length
        ) for length in block_lengths
    }
    qlike_bootstrap = {
        str(length): _moving_block_bootstrap_improvement(
            base_qlike, cand_qlike, block_length=length, seed=20261329+length
        ) for length in block_lengths
    }
    bootstrap = {
        "brier_score": _moving_block_bootstrap_improvement(
            base_brier, cand_brier, block_length=block_lengths[0], seed=20261229
        ),
        "squared_return_error": _moving_block_bootstrap_improvement(
            base_se, cand_se, block_length=block_lengths[0], seed=20261230
        ),
        "qlike": _moving_block_bootstrap_improvement(
            base_qlike, cand_qlike, block_length=block_lengths[0], seed=20261231
        ),
        "block_length_sensitivity": {
            "tested_origin_block_lengths": list(block_lengths),
            "brier_score": brier_bootstrap,
            "qlike": qlike_bootstrap,
            "minimum_independent_blocks_per_length": 12,
        },
    }

    folds = []
    for number, indexes in enumerate(np.array_split(np.arange(development_n), 3), start=1):
        crows = [dev_candidate[int(i)] for i in indexes]
        brows = [dev_base[int(i)] for i in indexes]
        folds.append({
            "fold": number,
            "period_start": crows[0]["origin"] if crows else None,
            "period_end": crows[-1]["origin"] if crows else None,
            "n": len(crows),
            "candidate": _metric_row(crows),
            "zero_return_ewma_baseline": _metric_row(brows),
        })
    positive_brier_folds = sum(
        1 for f in folds if f["n"] and f["candidate"].get("brier_score") is not None
        and f["zero_return_ewma_baseline"].get("brier_score") is not None
        and f["candidate"]["brier_score"] < f["zero_return_ewma_baseline"]["brier_score"]
    )
    positive_qlike_folds = sum(
        1 for f in folds if f["n"] and f["candidate"].get("qlike") is not None
        and f["zero_return_ewma_baseline"].get("qlike") is not None
        and f["candidate"]["qlike"] < f["zero_return_ewma_baseline"]["qlike"]
    )

    def robust(results: dict[str, dict[str, Any]]) -> bool:
        return bool(all(
            x.get("status") == "estimated" and x.get("lower_95") is not None and x["lower_95"] > 0
            for x in results.values()
        ))
    def mean_pinball(metrics: dict[str, Any]) -> float | None:
        vals = [
            float(x["mean_loss_pips"])
            for x in (metrics.get("quantile_pinball_loss") or {}).values()
            if x.get("mean_loss_pips") is not None and np.isfinite(float(x["mean_loss_pips"]))
        ]
        return float(np.mean(vals)) if vals else None

    candidate_pinball, baseline_pinball = mean_pinball(candidate_metrics), mean_pinball(baseline_metrics)
    coverage_folds = sum(
        1 for f in folds if f["candidate"].get("interval_90_coverage") is not None
        and 0.87 <= f["candidate"]["interval_90_coverage"] <= 0.93
    )
    directional_dev_gate = bool(
        development_n >= 100 and positive_brier_folds >= 2 and robust(brier_bootstrap)
        and skill["rmse_skill"] is not None and skill["rmse_skill"] >= 0
        and skill["log_loss_skill"] is not None and skill["log_loss_skill"] >= 0
        and qlike_improvement is not None and qlike_improvement >= 0
        and forecast_coverage_gate
    )
    variance_dev_gate = bool(
        development_n >= 100 and positive_qlike_folds >= 2 and robust(qlike_bootstrap)
        and candidate_pinball is not None and baseline_pinball is not None
        and candidate_pinball < baseline_pinball and coverage_folds >= 2
        and candidate_metrics.get("interval_90_coverage_wilson_lower_95") is not None
        and candidate_metrics["interval_90_coverage_wilson_lower_95"] >= 0.70
        and forecast_coverage_gate
    )

    regime_breakdown = {}
    for regime in ("normal_volatility", "high_volatility"):
        cr = [row for row in dev_candidate if row.get("volatility_regime") == regime]
        br = [baseline_by_origin[row["origin"]] for row in cr]
        if cr:
            cm, bm = _metric_row(cr), _metric_row(br)
            regime_breakdown[regime] = {
                "n_development_origins": len(cr),
                "candidate": cm, "zero_return_ewma_baseline": bm,
                "brier_skill": 1.0-cm["brier_score"]/bm["brier_score"] if bm["brier_score"] > 0 else None,
                "qlike_improvement": float(bm["qlike"] - cm["qlike"]),
                "interpretation": "development-only; regime labels use only information available before each origin",
            }
        else:
            regime_breakdown[regime] = {"status": "no_development_origins", "n_development_origins": 0}

    final_holdout = {
        "status": "not_released",
        "n_withheld_origins": int(len(hold_candidate)),
        "release_policy": "release once after development and candidate choices are frozen",
    }
    if include_final_holdout and hold_candidate:
        cm, bm = _metric_row(hold_candidate), _metric_row(hold_base)
        hold_skills = {}
        for metric, key in (
            ("brier_skill", "brier_score"), ("log_loss_skill", "log_loss"),
            ("rmse_skill", "rmse_return_pips"),
        ):
            bv, cv = bm.get(key), cm.get(key)
            hold_skills[metric] = float(1.0-cv/bv) if bv is not None and cv is not None and bv > 0 else None
        hold_skills["qlike_improvement"] = (
            float(bm["qlike"] - cm["qlike"])
            if bm.get("qlike") is not None and cm.get("qlike") is not None
            else None
        )
        final_holdout = {
            "status": "released_confirmatory_only",
            "n": int(len(hold_candidate)),
            "candidate": cm,
            "zero_return_ewma_baseline": bm,
            "skill_vs_zero_return": hold_skills,
            "warning": "Do not tune models or features using this released holdout.",
        }
    final_holdout_available = final_holdout.get("status") == "released_confirmatory_only"
    holdout_skills = final_holdout.get("skill_vs_zero_return", {})
    directional_holdout_gate = bool(
        final_holdout_available
        and directional_dev_gate
        and holdout_skills.get("brier_skill") is not None
        and holdout_skills["brier_skill"] > 0
        and holdout_skills.get("log_loss_skill") is not None
        and holdout_skills["log_loss_skill"] >= 0
    )
    variance_holdout_gate = bool(
        final_holdout_available
        and variance_dev_gate
        and holdout_skills.get("qlike_improvement") is not None
        and holdout_skills["qlike_improvement"] > 0
    )
    holdout_ok = bool(directional_holdout_gate or variance_holdout_gate)
    reasons = []
    if development_n < 100:
        reasons.append("fewer_than_100_development_origins")
    if not forecast_coverage_gate:
        reasons.append("forecast_availability_below_95pct_of_reference_origins")
    if positive_brier_folds < 2:
        reasons.append("brier_skill_not_positive_in_at_least_two_of_three_development_windows")
    if not robust(brier_bootstrap):
        reasons.append("brier_bootstrap_not_positive_at_all_horizon_scaled_block_lengths")
    if positive_qlike_folds < 2:
        reasons.append("qlike_loss_not_lower_in_at_least_two_of_three_development_windows")
    if not robust(qlike_bootstrap):
        reasons.append("qlike_bootstrap_not_positive_at_all_horizon_scaled_block_lengths")
    if final_holdout.get("status") != "released_confirmatory_only":
        reasons.append("final_confirmatory_holdout_still_withheld")
    elif not holdout_ok:
        reasons.append("final_confirmatory_holdout_did_not_confirm_development_gate")

    return {
        "status": "provisional" if development_n < 100 else "development_evaluated",
        "n_common_origins": int(n_total),
        "development_n_origins": int(development_n),
        "final_holdout_n_origins_withheld": int(len(hold_candidate)),
        "candidate": candidate_metrics,
        "zero_return_ewma_baseline": baseline_metrics,
        "skill_vs_zero_return": skill,
        "paired_block_bootstrap": bootstrap,
        "chronological_development_windows": folds,
        "volatility_regime_breakdown": regime_breakdown,
        "mean_pinball_loss_pips": {
            "candidate": candidate_pinball,
            "zero_return_ewma_baseline": baseline_pinball,
        },
        "positive_brier_skill_development_window_count": int(positive_brier_folds),
        "positive_qlike_improvement_development_window_count": int(positive_qlike_folds),
        "forecast_availability_rate": forecast_availability,
        "minimum_forecast_availability_rate": 0.95,
        "forecast_coverage_gate_passed": forecast_coverage_gate,
        "directional_development_gate_passed": directional_dev_gate,
        "variance_distribution_development_gate_passed": variance_dev_gate,
        "directional_promotion_eligible": directional_holdout_gate,
        "variance_promotion_eligible": variance_holdout_gate,
        "gate_components": {
            "development_origins": int(development_n),
            "minimum_development_origins": 100,
            "positive_brier_folds": int(positive_brier_folds),
            "required_positive_brier_folds": 2,
            "brier_bootstrap_robust": robust(brier_bootstrap),
            "rmse_skill": skill["rmse_skill"],
            "log_loss_skill": skill["log_loss_skill"],
            "qlike_improvement": qlike_improvement,
            "positive_qlike_folds": int(positive_qlike_folds),
            "required_positive_qlike_folds": 2,
            "qlike_bootstrap_robust": robust(qlike_bootstrap),
            "candidate_pinball_loss": candidate_pinball,
            "baseline_pinball_loss": baseline_pinball,
            "90pct_coverage_windows_in_87_93_range": int(coverage_folds),
            "final_holdout_status": final_holdout.get("status"),
            "final_holdout_skill": final_holdout.get("skill_vs_zero_return"),
        },
        "final_holdout": final_holdout,
        "promotion_eligible": holdout_ok,
        "promotion_failure_reasons": reasons,
        "promotion_policy": {
            "directional_model": ">=100 development origins; >=95% forecast availability; Brier improvement in at least two of three chronological windows; positive horizon-block bootstrap lower 95% bounds; non-negative RMSE, log-loss and QLIKE improvement; confirmatory holdout must also pass.",
            "variance_distribution_model": ">=100 development origins; >=95% forecast availability; QLIKE improvement in at least two of three windows; positive horizon-block bootstrap bounds; lower pinball loss; 90% interval coverage 87-93% in at least two windows; confirmatory holdout must confirm.",
            "automatic_promotion": False,
            "holdout_use": "single confirmatory release after development decisions are frozen",
        },
    }



def evaluate_mathematical_benchmarks(
    candles: pd.DataFrame,
    *,
    timeframe: str = "H1",
    horizon_bars: int = HORIZON_BARS,
    minimum_training_candles: int = 1200,
    max_origins: int = 400,
    origin_step_bars: int = 6,
    max_garch_origins: int = 2,
    include_garch: bool = False,
    release_final_holdout: bool = False,
) -> dict[str, Any]:
    """Evaluate mathematical challengers on identical chronological H1/72 origins."""
    tf = str(timeframe).strip().upper()
    horizon = int(horizon_bars)
    if tf != "H1" or horizon != HORIZON_BARS:
        raise ValueError("mathematical_benchmark_currently_requires_H1_72_bar_horizon")
    if max_garch_origins < 1 or max_garch_origins > 4:
        raise ValueError("max_garch_origins_must_be_between_1_and_4")
    if not isinstance(include_garch, (bool, np.bool_)):
        raise ValueError("include_garch_must_be_boolean")
    if not 1 <= int(origin_step_bars) <= 72:
        raise ValueError("origin_step_bars_must_be_between_1_and_72")
    if not isinstance(release_final_holdout, (bool, np.bool_)):
        raise ValueError("release_final_holdout_must_be_boolean")
    if not isinstance(candles.index, pd.DatetimeIndex) or candles.index.has_duplicates:
        raise ValueError("benchmark_requires_unique_datetime_index")
    frame = candles.sort_index()
    timestamp_quality = _validate_h1_timestamps(pd.DatetimeIndex(frame.index))
    close = pd.to_numeric(frame["close"], errors="coerce")
    prices = close.to_numpy(dtype=float)
    if len(prices) < minimum_training_candles + horizon + 2:
        raise ValueError("benchmark_insufficient_candles")
    if not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("benchmark_invalid_or_missing_closes_not_compressed")
    logs = np.log(prices)
    returns = np.diff(logs)
    candidates = list(range(
        int(minimum_training_candles) - 1,
        len(prices) - horizon,
        int(origin_step_bars),
    ))
    if len(candidates) > int(max_origins):
        chosen = np.linspace(0, len(candidates) - 1, int(max_origins)).round().astype(int)
        origins = [candidates[i] for i in np.unique(chosen)]
    else:
        origins = candidates
    if len(origins) < 5:
        raise ValueError("benchmark_too_few_outer_origins")
    garch_indexes = set()
    if include_garch:
        selected = np.linspace(0, len(origins) - 1, min(max_garch_origins, len(origins))).round().astype(int)
        garch_indexes = set(int(x) for x in np.unique(selected))
    model_names = (
        "ZERO_RETURN_EWMA", "SHRUNK_DRIFT_EWMA", "HAR_RV_ZERO_DRIFT",
        "GARCH_T_ZERO_DRIFT", "GJR_GARCH_T_ZERO_DRIFT", "EGARCH_T_ZERO_DRIFT", "PAST_PREVALENCE",
    )
    rows_by_model = {name: [] for name in model_names}
    failures = {name: {} for name in model_names}

    for origin_number, origin in enumerate(origins):
        train_returns = returns[:origin]
        future_returns = returns[origin:origin + horizon]
        if len(future_returns) != horizon or not np.isfinite(train_returns).all() or not np.isfinite(future_returns).all():
            continue
        actual = float(logs[origin + horizon] - logs[origin])
        realized_variance = float(np.sum(future_returns ** 2))
        if not np.isfinite(actual) or not np.isfinite(realized_variance) or realized_variance <= 0:
            continue
        regime = _past_only_volatility_regime(train_returns)
        common = {
            "origin": str(frame.index[origin].isoformat()),
            "origin_position": int(origin),
            "target_timestamp": str(frame.index[origin + horizon].isoformat()),
            "target_position": int(origin + horizon),
            "actual_return": actual,
            "actual_up": int(actual > 0.0),
            "realized_variance": realized_variance,
            "volatility_regime": regime["label"],
            "volatility_regime_diagnostics": regime,
        }
        try:
            ewma_variance = _ewma_horizon_variance(
                train_returns, horizon_bars=horizon, decay=EWMA_LAMBDA
            )
            horizon_variance = ewma_variance["horizon_variance"]
            zero = _normal_forecast(0.0, horizon_variance)
            zero["diagnostics"] = ewma_variance
            rows_by_model["ZERO_RETURN_EWMA"].append({**common, **zero})
            drift = float(np.mean(train_returns[-200:]) * horizon * 0.25)
            shrunk = _normal_forecast(drift, horizon_variance)
            shrunk["diagnostics"] = {
                "drift_shrinkage": 0.25,
                "drift_lookback_bars": min(200, len(train_returns)),
                "ewma_variance": ewma_variance,
            }
            rows_by_model["SHRUNK_DRIFT_EWMA"].append({**common, **shrunk})
            past_labels = [
                int(logs[start + horizon] - logs[start] > 0.0)
                for start in range(0, origin - horizon + 1, horizon)
            ][-30:]
            prevalence_estimate = _laplace_smoothed_prevalence(
                past_labels,
                minimum_observations=5,
                alpha=1.0,
                beta=1.0,
            )
            prevalence = dict(zero)
            prevalence["probability_up"] = prevalence_estimate["probability_up"]
            prevalence["method"] = "past_only_laplace_smoothed_non_overlapping_horizon_prevalence"
            prevalence["prevalence_diagnostics"] = prevalence_estimate
            rows_by_model["PAST_PREVALENCE"].append({**common, **prevalence})
        except Exception as exc:
            for name in ("ZERO_RETURN_EWMA", "SHRUNK_DRIFT_EWMA", "PAST_PREVALENCE"):
                key = type(exc).__name__
                failures[name][key] = failures[name].get(key, 0) + 1

        try:
            har = _har_rv_forecast(train_returns, horizon)
            har_forecast = _normal_forecast(0.0, har["variance"])
            har_forecast["diagnostics"] = har
            rows_by_model["HAR_RV_ZERO_DRIFT"].append({**common, **har_forecast})
        except Exception as exc:
            key = type(exc).__name__
            failures["HAR_RV_ZERO_DRIFT"][key] = failures["HAR_RV_ZERO_DRIFT"].get(key, 0) + 1

        if origin_number in garch_indexes:
            for gjr, egarch, name in (
                (False, False, "GARCH_T_ZERO_DRIFT"),
                (True, False, "GJR_GARCH_T_ZERO_DRIFT"),
                (False, True, "EGARCH_T_ZERO_DRIFT"),
            ):
                try:
                    fitted = _garch_t_forecast(
                        train_returns, horizon, gjr=gjr, egarch=egarch,
                        simulations=1500,
                        seed=20261229 + origin * (3 if egarch else 2 if gjr else 1),
                    )
                    rows_by_model[name].append({
                        **common,
                        "mean": 0.0,
                        "variance": fitted["variance"],
                        "probability_up": fitted["probability_up"],
                        "quantiles": fitted["quantiles"],
                        "method": fitted["method"],
                        "diagnostics": fitted,
                    })
                except Exception as exc:
                    key = type(exc).__name__
                    failures[name][key] = failures[name].get(key, 0) + 1

    baseline = rows_by_model["ZERO_RETURN_EWMA"]
    if not baseline:
        raise ValueError("zero_return_ewma_baseline_unavailable")
    models = {}
    for name in model_names:
        if name == "ZERO_RETURN_EWMA":
            continue
        candidate_rows = rows_by_model[name]
        metrics = _metric_row(candidate_rows)
        comparison = _skill_report(
            candidate_rows, baseline,
            include_final_holdout=release_final_holdout,
        )
        prevalence_comparison = _probability_skill_comparison(
            candidate_rows, rows_by_model["PAST_PREVALENCE"],
            include_final_holdout=release_final_holdout,
        )
        if name != "PAST_PREVALENCE":
            directional_pass = bool(
                comparison.get("directional_promotion_eligible")
                and prevalence_comparison.get("promotion_gate_passed")
            )
            comparison["directional_promotion_eligible"] = directional_pass
            comparison["promotion_eligible"] = bool(
                directional_pass or comparison.get("variance_promotion_eligible", False)
            )
            if not prevalence_comparison.get("promotion_gate_passed"):
                comparison.setdefault("promotion_failure_reasons", []).append(
                    "historical_prevalence_benchmark_not_beaten"
                )
        else:
            comparison["historical_prevalence_self_comparison"] = True
        models[name] = {
            "metrics": comparison.get("candidate", metrics),
            "all_data_metrics": (
                metrics if release_final_holdout
                else {"status": "withheld_to_preserve_final_holdout"}
            ),
            "versus_zero_return_ewma": comparison,
            "versus_historical_prevalence": prevalence_comparison,
            "fit_failures": failures[name],
            "paired_origin_policy": "exact origin timestamp intersection",
            "sample_scope": "all origins" if len(candidate_rows) == len(baseline) else "model-specific subset; paired baseline recomputed on same origins",
        }

    return {
        "status": "research_evaluated",
        "symbol": "EUR/USD",
        "timeframe": tf,
        "horizon_bars": horizon,
        "horizon_definition": "the exact 72nd subsequent completed H1 candle; weekends do not change the bar count",
        "origin_count_available": len(origins),
        "historical_prevalence_baseline": {
            "model": "PAST_PREVALENCE",
            "probability_method": "rolling training-only Laplace-smoothed up-frequency with Beta(1,1) prior over at most 30 non-overlapping 72-bar labels",
            "metrics": _metric_row(rows_by_model["PAST_PREVALENCE"][:int(np.floor(len(rows_by_model["PAST_PREVALENCE"]) * 0.8))]),
        },
        "zero_return_baseline": {
            "model": "ZERO_RETURN_EWMA",
            "mean_log_return": 0.0,
            "probability_up": 0.5,
            "variance_method": (
                "Zero-mean RiskMetrics EWMA; daily lambda=0.94 converted to "
                f"H1 observed-bar lambda={EWMA_LAMBDA:.8f} over 24 active bars/day; "
                "expected future conditional variance reverts geometrically toward the training-period long-run second moment"
            ),
            "metrics": _metric_row(baseline[:int(np.floor(len(baseline) * 0.8))]),
        },
        "models": models,
        "timestamp_quality": timestamp_quality,
        "origins": {
            "first": str(frame.index[origins[0]].isoformat()),
            "last": str(frame.index[origins[-1]].isoformat()),
            "minimum_training_candles": int(minimum_training_candles),
            "maximum_outer_origins": int(max_origins),
            "origin_step_bars": int(origin_step_bars),
            "target_windows_overlap": bool(origin_step_bars < horizon),
            "approximate_independent_horizon_blocks": int(
                len(origins) // max(1, int(np.ceil(horizon / origin_step_bars)))
            ),
            "development_fraction": 0.80,
            "final_holdout_fraction": 0.20,
            "final_holdout_released": bool(release_final_holdout),
            "requested_garch_origins": len(garch_indexes),
        },
        "methodology": {
            "target": "log close-to-close return over 72 subsequent observed H1 candles",
            "realized_variance": "sum of squared H1 log returns over the 72-bar forecast window",
            "qlike": "log(forecast integrated variance) + realised integrated variance / forecast integrated variance",
            "bootstrap": "paired circular moving-block bootstrap with origin blocks spanning 1x, 1.5x and 2x the 72-bar horizon; require at least 12 effective blocks at each length",
            "folds": "three chronological development windows; latest 20% reserved as a separate confirmatory holdout",
            "promotion": "at least 100 development origins; positive skill in at least two of three windows; horizon-scaled bootstrap confirmation; separate final holdout must also pass",
            "limitations": [
                "HAR uses rolling 24-observed-H1-bar blocks, not verified UTC or broker trading sessions.",
                "GARCH/GJR/EGARCH are opt-in only and fit on at most four evenly spaced origins to bound single-instance CPU.",

                "EWMA and HAR predictive tails use a Gaussian approximation; coverage and pinball scores evaluate its adequacy.",
                "GARCH/GJR Student-t terminal distributions are simulated and are not assumed calibrated.",
                "The default run excludes ARCH-family fits; enable_garch explicitly for a separate, bounded challenger run.",
            "No candidate changes the production Forecast Arena or main forecast endpoint.",
            ],
        },
        "trading_enabled": False,
        "automatic_promotion": False,
    }
