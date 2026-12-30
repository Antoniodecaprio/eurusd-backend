"""Research model candidates for the EUR/USD Forecast Arena.

These models produce conditional distributions, not trading instructions.
All fits use only observations available at the forecast origin.
"""
from __future__ import annotations

from math import erf, exp, isfinite, log, pi, sqrt
import os
import threading
import warnings
from typing import Any
from threading import Event
from time import perf_counter
from datetime import datetime, timezone

import numpy as np
import platform
import pandas as pd
import requests

# Numba/LLVM is optional and is intentionally not imported at API startup.
# The adaptive forecast path uses the NumPy reference implementation and must
# stay within the small Render memory budget. Enable JIT only on a deployment
# with sufficient spare RAM by setting V6_ENABLE_MSM_NUMBA=1.
_MSM_NUMBA_AVAILABLE = False
_MSM_NUMBA_LOAD_ATTEMPTED = False
_MSM_NUMBA_IMPORT_LOCK = threading.Lock()
_msm_expectation_numba_kernel = None


def _cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(float(z) / sqrt(2.0)))


def _distribution(mean_log: float, variance_log: float, spot: float,
                  *, status: str = "available",
                  diagnostics: dict[str, Any] | None = None) -> dict[str, Any]:
    variance_log = max(float(variance_log), 1e-14)
    sd = sqrt(variance_log)
    reference_log = log(float(spot))
    median = exp(float(mean_log))
    return {
        "status": status,
        "mean_log_price": float(mean_log),
        "variance_log_price": float(variance_log),
        "median": median,
        "interval_50": {
            "lower": exp(float(mean_log) - 0.6744897501960817 * sd),
            "upper": exp(float(mean_log) + 0.6744897501960817 * sd),
        },
        "interval_90": {
            "lower": exp(float(mean_log) - 1.6448536269514722 * sd),
            "upper": exp(float(mean_log) + 1.6448536269514722 * sd),
        },
        "probability_up": _cdf((float(mean_log) - reference_log) / sd),
        "probability_down": _cdf((reference_log - float(mean_log)) / sd),
        "reference_price": float(spot),
        "diagnostics": diagnostics or {},
    }


def _valid_log_prices(prices: Any, minimum: int = 180) -> np.ndarray:
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if len(values) < minimum:
        raise ValueError(f"insufficient_history: need {minimum}, got {len(values)}")
    return np.log(values)


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    design = np.column_stack([np.ones(len(x)), x])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("regression_not_identifiable")
    residuals = y - design @ beta
    return beta, residuals


def _return_tail_diagnostics(returns: Any) -> dict[str, Any]:
    """Describe empirical one-bar tails and extreme moves without changing model fit."""
    values = np.asarray(returns, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if len(values) < 20:
        raise ValueError("tail_diagnostics_insufficient_returns")
    center = float(np.mean(values))
    scale = float(np.std(values, ddof=1))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("tail_diagnostics_zero_variance")
    standardized = (values - center) / scale
    absolute = np.abs(standardized)
    centered = values - center
    m2 = float(np.mean(centered ** 2))
    excess_kurtosis = float(np.mean(centered ** 4) / (m2 * m2) - 3.0) if m2 > 0 else 0.0
    return {
        "observations": int(len(values)),
        "return_mean": center,
        "return_sample_std": scale,
        "skewness": float(np.mean(centered ** 3) / (m2 ** 1.5)) if m2 > 0 else 0.0,
        "excess_kurtosis": excess_kurtosis,
        "absolute_return_p99_in_sigma": float(np.quantile(absolute, 0.99)),
        "absolute_return_p995_in_sigma": float(np.quantile(absolute, 0.995)),
        "maximum_absolute_return_in_sigma": float(np.max(absolute)),
        "exceedance_rate_over_3sigma": float(np.mean(absolute > 3.0)),
        "exceedance_rate_over_5sigma": float(np.mean(absolute > 5.0)),
        "interpretation": "descriptive_in_sample_unconditional_return_tail_diagnostics_not_a_tail_model_or_jump_probability",
    }


def _msm_conditional_innovation_diagnostics(returns, filtered_probabilities, means, variances, transition):
    """Assess one-step-ahead standardized innovations using filtered states only."""
    values = np.asarray(returns, dtype=float).reshape(-1)
    alpha = np.asarray(filtered_probabilities, dtype=float)
    state_means = np.asarray(means, dtype=float).reshape(-1)
    state_variances = np.asarray(variances, dtype=float).reshape(-1)
    matrix = np.asarray(transition, dtype=float)
    if (alpha.shape != (len(values), 2) or state_means.shape != (2,) or state_variances.shape != (2,) or matrix.shape != (2, 2) or len(values) < 21):
        raise ValueError("msm_conditional_diagnostics_invalid_shapes_or_history")
    if (not np.all(np.isfinite(values)) or not np.all(np.isfinite(alpha)) or not np.all(np.isfinite(state_means)) or not np.all(np.isfinite(state_variances)) or not np.all(np.isfinite(matrix)) or np.any(state_variances <= 0) or np.any(alpha < 0) or np.any(matrix < 0) or not np.allclose(alpha.sum(axis=1), 1.0, atol=1e-6) or not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-6)):
        raise ValueError("msm_conditional_diagnostics_invalid_probabilities_or_parameters")
    predicted_probabilities = alpha[:-1] @ matrix
    predictive_mean = predicted_probabilities @ state_means
    predictive_second = predicted_probabilities @ (state_variances + state_means ** 2)
    predictive_variance = np.maximum(predictive_second - predictive_mean ** 2, 1e-14)
    innovations = (values[1:] - predictive_mean) / np.sqrt(predictive_variance)
    if not np.all(np.isfinite(innovations)):
        raise ValueError("msm_conditional_diagnostics_nonfinite_innovations")
    centered = innovations - float(np.mean(innovations))
    variance = float(np.mean(centered ** 2))
    autocorrelations = {}
    if variance > 0:
        for lag in (1, 2, 5, 10):
            if len(centered) > lag:
                autocorrelations[str(lag)] = float(np.dot(centered[:-lag], centered[lag:]) / ((len(centered) - lag) * variance))
    m2 = float(np.mean(centered ** 2))
    return {
        "observations": int(len(innovations)),
        "standardized_innovation_mean": float(np.mean(innovations)),
        "standardized_innovation_std": float(np.std(innovations, ddof=1)),
        "standardized_innovation_skewness": float(np.mean(centered ** 3) / (m2 ** 1.5)) if m2 > 0 else 0.0,
        "standardized_innovation_excess_kurtosis": float(np.mean(centered ** 4) / (m2 * m2) - 3.0) if m2 > 0 else 0.0,
        "absolute_innovation_p99": float(np.quantile(np.abs(innovations), 0.99)),
        "exceedance_rate_over_3": float(np.mean(np.abs(innovations) > 3.0)),
        "exceedance_rate_over_5": float(np.mean(np.abs(innovations) > 5.0)),
        "autocorrelation": autocorrelations,
        "method": "one_step_ahead_filtered_state_probabilities_propagated_before_observing_next_return",
        "interpretation": "conditional_in_sample_innovation_diagnostic_not_out_of_sample_calibration_or_a_tail_model",
    }

def _msm_expectation_python(returns: np.ndarray, means: np.ndarray, variances: np.ndarray,
                    transition: np.ndarray, initial: np.ndarray,
                    variance_floor: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Scaled two-state forward/backward E-step with vectorized transition statistics."""
    n = len(returns)
    log_emission = np.empty((n, 2), dtype=float)
    for state in range(2):
        var = max(float(variances[state]), variance_floor)
        log_emission[:, state] = -0.5 * (
            np.log(2.0 * pi * var) + (returns - means[state]) ** 2 / var
        )

    log_transition = np.log(np.maximum(transition, 1e-300))
    log_alpha = np.empty((n, 2), dtype=float)
    scales = np.empty(n, dtype=float)
    raw0 = np.log(max(float(initial[0]), 1e-300)) + log_emission[0, 0]
    raw1 = np.log(max(float(initial[1]), 1e-300)) + log_emission[0, 1]
    scales[0] = np.logaddexp(raw0, raw1)
    log_alpha[0] = (raw0 - scales[0], raw1 - scales[0])

    for t in range(1, n):
        raw0 = np.logaddexp(
            log_alpha[t - 1, 0] + log_transition[0, 0],
            log_alpha[t - 1, 1] + log_transition[1, 0],
        ) + log_emission[t, 0]
        raw1 = np.logaddexp(
            log_alpha[t - 1, 0] + log_transition[0, 1],
            log_alpha[t - 1, 1] + log_transition[1, 1],
        ) + log_emission[t, 1]
        scales[t] = np.logaddexp(raw0, raw1)
        log_alpha[t] = (raw0 - scales[t], raw1 - scales[t])

    log_beta = np.zeros((n, 2), dtype=float)
    for t in range(n - 2, -1, -1):
        log_beta[t, 0] = np.logaddexp(
            log_transition[0, 0] + log_emission[t + 1, 0] + log_beta[t + 1, 0],
            log_transition[0, 1] + log_emission[t + 1, 1] + log_beta[t + 1, 1],
        ) - scales[t + 1]
        log_beta[t, 1] = np.logaddexp(
            log_transition[1, 0] + log_emission[t + 1, 0] + log_beta[t + 1, 0],
            log_transition[1, 1] + log_emission[t + 1, 1] + log_beta[t + 1, 1],
        ) - scales[t + 1]

    gamma_log = log_alpha + log_beta
    gamma_norm = np.logaddexp(gamma_log[:, 0], gamma_log[:, 1])
    gamma = np.exp(gamma_log - gamma_norm[:, None])

    log_xi = (
        log_alpha[:-1, :, None]
        + log_transition[None, :, :]
        + log_emission[1:, None, :]
        + log_beta[1:, None, :]
    )
    xi_norm = np.logaddexp(
        np.logaddexp(log_xi[:, 0, 0], log_xi[:, 0, 1]),
        np.logaddexp(log_xi[:, 1, 0], log_xi[:, 1, 1]),
    )
    xi_sum = np.array([
        [np.exp(log_xi[:, i, j] - xi_norm).sum() for j in range(2)]
        for i in range(2)
    ])
    return float(scales.sum()), np.exp(log_alpha), gamma, xi_sum


def _msm_logaddexp_numba(left, right):
    """Stable scalar logaddexp used inside the compiled forward/backward pass."""
    if left == -np.inf:
        return right
    if right == -np.inf:
        return left
    if left < right:
        left, right = right, left
    return left + np.log1p(np.exp(right - left))


def _msm_expectation_numba_python_kernel(
    returns, means, variances, transition, initial, variance_floor
):
    """Numba implementation of the unchanged two-state forward/backward E-step."""
    n = len(returns)
    log_emission = np.empty((n, 2), dtype=np.float64)
    for state in range(2):
        variance = max(float(variances[state]), float(variance_floor))
        constant = -0.5 * np.log(2.0 * np.pi * variance)
        mean = float(means[state])
        for t in range(n):
            difference = returns[t] - mean
            log_emission[t, state] = (
                constant - 0.5 * difference * difference / variance
            )

    log_transition = np.empty((2, 2), dtype=np.float64)
    for i in range(2):
        for j in range(2):
            probability = max(float(transition[i, j]), 1e-300)
            log_transition[i, j] = np.log(probability)

    log_alpha = np.empty((n, 2), dtype=np.float64)
    scales = np.empty(n, dtype=np.float64)
    initial_0 = max(float(initial[0]), 1e-300)
    initial_1 = max(float(initial[1]), 1e-300)
    raw_0 = np.log(initial_0) + log_emission[0, 0]
    raw_1 = np.log(initial_1) + log_emission[0, 1]
    scales[0] = _msm_logaddexp_numba(raw_0, raw_1)
    log_alpha[0, 0] = raw_0 - scales[0]
    log_alpha[0, 1] = raw_1 - scales[0]

    # Forward filter: retain the same normalized log probabilities and scales.
    for t in range(1, n):
        raw_0 = _msm_logaddexp_numba(
            log_alpha[t - 1, 0] + log_transition[0, 0],
            log_alpha[t - 1, 1] + log_transition[1, 0],
        ) + log_emission[t, 0]
        raw_1 = _msm_logaddexp_numba(
            log_alpha[t - 1, 0] + log_transition[0, 1],
            log_alpha[t - 1, 1] + log_transition[1, 1],
        ) + log_emission[t, 1]
        scales[t] = _msm_logaddexp_numba(raw_0, raw_1)
        log_alpha[t, 0] = raw_0 - scales[t]
        log_alpha[t, 1] = raw_1 - scales[t]

    # Backward smoother with the same forward scaling constants.
    log_beta = np.zeros((n, 2), dtype=np.float64)
    for t in range(n - 2, -1, -1):
        log_beta[t, 0] = _msm_logaddexp_numba(
            log_transition[0, 0] + log_emission[t + 1, 0] + log_beta[t + 1, 0],
            log_transition[0, 1] + log_emission[t + 1, 1] + log_beta[t + 1, 1],
        ) - scales[t + 1]
        log_beta[t, 1] = _msm_logaddexp_numba(
            log_transition[1, 0] + log_emission[t + 1, 0] + log_beta[t + 1, 0],
            log_transition[1, 1] + log_emission[t + 1, 1] + log_beta[t + 1, 1],
        ) - scales[t + 1]

    gamma = np.empty((n, 2), dtype=np.float64)
    for t in range(n):
        gamma_0 = log_alpha[t, 0] + log_beta[t, 0]
        gamma_1 = log_alpha[t, 1] + log_beta[t, 1]
        gamma_norm = _msm_logaddexp_numba(gamma_0, gamma_1)
        gamma[t, 0] = np.exp(gamma_0 - gamma_norm)
        gamma[t, 1] = np.exp(gamma_1 - gamma_norm)

    # Expected transition counts, normalized independently at each time.
    xi_sum = np.zeros((2, 2), dtype=np.float64)
    for t in range(n - 1):
        xi_00 = (
            log_alpha[t, 0] + log_transition[0, 0]
            + log_emission[t + 1, 0] + log_beta[t + 1, 0]
        )
        xi_01 = (
            log_alpha[t, 0] + log_transition[0, 1]
            + log_emission[t + 1, 1] + log_beta[t + 1, 1]
        )
        xi_10 = (
            log_alpha[t, 1] + log_transition[1, 0]
            + log_emission[t + 1, 0] + log_beta[t + 1, 0]
        )
        xi_11 = (
            log_alpha[t, 1] + log_transition[1, 1]
            + log_emission[t + 1, 1] + log_beta[t + 1, 1]
        )
        xi_norm = _msm_logaddexp_numba(
            _msm_logaddexp_numba(xi_00, xi_01),
            _msm_logaddexp_numba(xi_10, xi_11),
        )
        xi_sum[0, 0] += np.exp(xi_00 - xi_norm)
        xi_sum[0, 1] += np.exp(xi_01 - xi_norm)
        xi_sum[1, 0] += np.exp(xi_10 - xi_norm)
        xi_sum[1, 1] += np.exp(xi_11 - xi_norm)

    return float(np.sum(scales)), np.exp(log_alpha), gamma, xi_sum

def _load_msm_numba_kernel():
    """Load the optional MSM JIT only when explicitly enabled on a large instance.

    The NumPy implementation remains the default and computes the same
    forward/backward likelihood and filtered/smoothed probabilities. Keeping
    Numba out of API startup avoids its LLVM runtime consuming forecast-path
    memory when the user is not running the MSM research model.
    """
    global _MSM_NUMBA_AVAILABLE, _MSM_NUMBA_LOAD_ATTEMPTED
    global _msm_expectation_numba_kernel, _msm_logaddexp_numba

    enabled = os.getenv("V6_ENABLE_MSM_NUMBA", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return None
    if _MSM_NUMBA_LOAD_ATTEMPTED:
        return _msm_expectation_numba_kernel

    with _MSM_NUMBA_IMPORT_LOCK:
        if _MSM_NUMBA_LOAD_ATTEMPTED:
            return _msm_expectation_numba_kernel
        _MSM_NUMBA_LOAD_ATTEMPTED = True
        try:
            from numba import njit
            _msm_logaddexp_numba = njit(nogil=True, cache=False)(_msm_logaddexp_numba)
            _msm_expectation_numba_kernel = njit(
                nogil=True, cache=False
            )(_msm_expectation_numba_python_kernel)
            _MSM_NUMBA_AVAILABLE = True
        except Exception:
            # Preserve the existing reference fallback if the optional runtime
            # is missing or cannot initialise in this environment.
            _msm_expectation_numba_kernel = None
            _MSM_NUMBA_AVAILABLE = False
    return _msm_expectation_numba_kernel



def _msm_expectation(
    returns: np.ndarray, means: np.ndarray, variances: np.ndarray,
    transition: np.ndarray, initial: np.ndarray, variance_floor: float,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Run the numerically equivalent compiled MSM E-step when available."""
    kernel = _load_msm_numba_kernel()
    if kernel is None:
        return _msm_expectation_python(
            returns, means, variances, transition, initial, variance_floor
        )
    return kernel(
        np.ascontiguousarray(returns, dtype=np.float64),
        np.ascontiguousarray(means, dtype=np.float64),
        np.ascontiguousarray(variances, dtype=np.float64),
        np.ascontiguousarray(transition, dtype=np.float64),
        np.ascontiguousarray(initial, dtype=np.float64),
        float(variance_floor),
    )



def _msm_predictive_moments(initial: np.ndarray, means: np.ndarray,
                            variances: np.ndarray, transition: np.ndarray,
                            horizon_bars: int) -> tuple[float, float]:
    """Exact cumulative-return mean and variance for a Markov-additive model."""
    state_probability = np.asarray(initial, dtype=float).copy()
    state_first = np.zeros(2, dtype=float)
    state_second = np.zeros(2, dtype=float)
    for _step in range(int(horizon_bars)):
        next_probability = np.zeros(2, dtype=float)
        next_first = np.zeros(2, dtype=float)
        next_second = np.zeros(2, dtype=float)
        for i in range(2):
            for j in range(2):
                next_probability[j] += state_probability[i] * transition[i, j]
                mu, var = float(means[j]), float(variances[j])
                next_first[j] += transition[i, j] * (
                    state_first[i] + state_probability[i] * mu
                )
                next_second[j] += transition[i, j] * (
                    state_second[i] + 2.0 * mu * state_first[i]
                    + state_probability[i] * (mu * mu + var)
                )
        state_probability, state_first, state_second = (
            next_probability, next_first, next_second
        )
    expected = float(state_first.sum())
    variance = float(state_second.sum() - expected * expected)
    return expected, variance


def fit_msm(prices: Any, horizon_bars: int, *, max_iter: int = 300,
            n_starts: int = 8, random_seed: int = 2026,
            cancel_event: Event | None = None) -> dict[str, Any]:
    """Fit a two-state Gaussian Markov-switching return model robustly.

    Uses deterministic multi-start EM, explicit convergence/collapse checks,
    and Markov-additive moment recursion so forecast variance includes
    serial dependence induced by persistent regimes.
    """
    fit_started = perf_counter()
    expectation_calls = 0
    expectation_seconds = 0.0
    x = _valid_log_prices(prices)
    returns = np.diff(x)[-2500:]
    if len(returns) < 150:
        raise ValueError("msm_insufficient_returns")
    if int(horizon_bars) < 1 or int(horizon_bars) > 1000:
        raise ValueError("msm_invalid_horizon")
    if int(n_starts) < 2 or int(n_starts) > 20:
        raise ValueError("msm_invalid_start_count")

    global_var = max(float(np.var(returns)), 1e-12)
    variance_floor = max(global_var * 1e-4, 1e-12)
    variance_ceiling = max(global_var * 100.0, variance_floor * 10.0)
    rng = np.random.default_rng(random_seed)
    best = None
    start_summaries = []

    def expectation(means, variances, transition, initial):
        nonlocal expectation_calls, expectation_seconds
        started = perf_counter()
        result = _msm_expectation(
            returns, means, variances, transition, initial, variance_floor
        )
        expectation_seconds += perf_counter() - started
        expectation_calls += 1
        return result

    q10, q90 = np.quantile(returns, [0.10, 0.90])
    for start_id in range(int(n_starts)):
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("msm_cancelled_after_model_timeout")
        # FX regimes often differ mainly in volatility, not mean return.
        # Initialise variance-separated states instead of forcing artificial
        # mean separation, while allowing alternative mean/variance starts.
        means = np.array([float(np.mean(returns)), float(np.mean(returns))], dtype=float)
        if start_id == 0:
            variance_factors = np.array([0.45, 2.20], dtype=float)
        else:
            low = float(rng.uniform(0.20, 0.85))
            high = float(rng.uniform(1.25, 3.50))
            variance_factors = np.array([low, high], dtype=float)
        variances = np.clip(global_var * variance_factors, variance_floor * 2.0, variance_ceiling * 0.8)
        transition = np.array([[0.94, 0.06], [0.06, 0.94]], dtype=float)
        initial = np.array([0.5, 0.5], dtype=float)
        previous_ll = -np.inf
        converged = False
        iterations = 0

        for iteration in range(int(max_iter)):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("msm_cancelled_after_model_timeout")
            ll, alpha, gamma, xi_sum = expectation(
                means, variances, transition, initial
            )
            iterations = iteration + 1
            new_initial = np.maximum(gamma[0], 1e-8)
            new_initial /= new_initial.sum()
            new_transition = xi_sum + 0.5  # weak symmetric Dirichlet smoothing
            new_transition /= new_transition.sum(axis=1, keepdims=True)

            new_means = means.copy()
            new_variances = variances.copy()
            for state in range(2):
                weights = gamma[:, state]
                mass = float(weights.sum())
                if mass < 10.0:
                    break
                new_means[state] = float(np.sum(weights * returns) / mass)
                raw_var = float(np.sum(weights * (returns-new_means[state])**2) / mass)
                new_variances[state] = float(np.clip(raw_var, variance_floor, variance_ceiling))
            else:
                delta = max(
                    float(np.max(np.abs(new_means-means))) / max(sqrt(global_var), 1e-12),
                    float(np.max(np.abs(new_variances-variances))) / max(global_var, 1e-12),
                    float(np.max(np.abs(new_transition-transition))),
                )
                means, variances = new_means, new_variances
                transition, initial = new_transition, new_initial
                if np.isfinite(previous_ll) and abs(ll-previous_ll) <= 1e-8*(1+abs(ll)) and delta < 1e-5:
                    converged = True
                    break
                previous_ll = ll
                continue
            # A collapsed state invalidates this initialization.
            break

        final_ll, alpha, gamma, _ = expectation(means, variances, transition, initial)
        occupancy = gamma.mean(axis=0)
        mean_separation = abs(float(means[1]-means[0])) / max(sqrt(global_var), 1e-12)
        variance_ratio = float(max(variances) / max(min(variances), variance_floor))
        # Admit either a meaningful conditional-mean split or a volatility
        # split. Reject effectively identical states, not valid volatility-only
        # regimes common in FX returns.
        separated = mean_separation >= 0.10 or variance_ratio >= 1.50
        healthy = (
            converged and np.all(occupancy >= 0.02)
            and np.all(variances > variance_floor*1.001)
            and np.all(variances < variance_ceiling*0.999)
            and separated and np.all(np.isfinite(transition))
            and np.all(transition >= 0.0)
        )
        start_summaries.append({
            "start": start_id, "log_likelihood": float(final_ll),
            "converged": converged, "state_occupancy": occupancy.tolist(),
            "separated_states": bool(separated), "mean_separation_sigma": float(mean_separation),
            "variance_ratio": float(variance_ratio), "admissible": bool(healthy),
            "iterations": iterations,
        })
        if healthy and (best is None or final_ll > best["log_likelihood"]):
            best = {
                "log_likelihood": float(final_ll), "means": means.copy(),
                "variances": variances.copy(), "transition": transition.copy(),
                "initial": initial.copy(), "alpha": alpha.copy(),
                "occupancy": occupancy.copy(), "iterations": iterations,
            }

    if best is None:
        raise ValueError("msm_no_stable_converged_two_state_solution")

    means = best["means"]
    variances = best["variances"]
    transition = best["transition"]
    order = np.argsort(means)
    means = means[order]
    variances = variances[order]
    transition = transition[np.ix_(order, order)]
    filtered = best["alpha"][-1, order]
    filtered /= filtered.sum()

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("msm_cancelled_after_model_timeout")

    # Exact moments are computed independently of the Monte Carlo quantiles.
    expected_cumulative, forecast_variance = _msm_predictive_moments(
        filtered, means, variances, transition, int(horizon_bars)
    )
    if not np.isfinite(forecast_variance) or forecast_variance <= 0:
        raise ValueError("msm_predictive_variance_invalid")
    conditional_innovation_diagnostics = _msm_conditional_innovation_diagnostics(
        returns, best["alpha"], best["means"], best["variances"], best["transition"]
    )

    # The predictive law is a Gaussian mixture over future regime paths,
    # not generally one Gaussian. Simulate that mixture to obtain quantiles
    # and directional probabilities without imposing a normal shape.
    simulation_count = 20000
    simulation_rng = np.random.default_rng(random_seed + 1)
    simulated_states = simulation_rng.choice(2, size=simulation_count, p=filtered)
    simulated_cumulative = np.zeros(simulation_count, dtype=float)
    for _step in range(int(horizon_bars)):
        next_states = np.empty(simulation_count, dtype=int)
        for state in range(2):
            mask = simulated_states == state
            count = int(mask.sum())
            if count:
                next_states[mask] = simulation_rng.choice(
                    2, size=count, p=transition[state]
                )
        simulated_cumulative += simulation_rng.normal(
            means[next_states], np.sqrt(variances[next_states])
        )
        simulated_states = next_states

    if not np.all(np.isfinite(simulated_cumulative)):
        raise ValueError("msm_predictive_simulation_nonfinite")
    quantiles = np.quantile(simulated_cumulative, [0.05, 0.25, 0.50, 0.75, 0.95])
    spot = exp(float(x[-1]))
    result = _distribution(
        float(x[-1] + expected_cumulative), forecast_variance, spot,
        diagnostics={
            "states": [
                {"mean_return_log_per_bar": float(means[i]),
                 "volatility_log_per_bar": float(sqrt(variances[i])),
                 "filtered_probability": float(filtered[i]),
                 "long_run_occupancy": float(best["occupancy"][order[i]])}
                for i in range(2)
            ],
            "transition_matrix": transition.tolist(),
            "expected_regime_duration_bars": [
                float(1.0/max(1.0-transition[i, i], 1e-12)) for i in range(2)
            ],
            "log_likelihood": best["log_likelihood"],
            "iterations": best["iterations"],
            "converged": True,
            "successful_initializations": sum(1 for item in start_summaries if item["admissible"]),
            "attempted_initializations": int(n_starts),
            "initialization_diagnostics": start_summaries,
            "predictive_variance_method": "markov_additive_state_conditional_first_second_moment_recursion_includes_regime_persistence_covariance",
            "expectation_method": "scaled_two_state_log_forward_backward_with_vectorized_transition_statistics",
            "expectation_backend": "numba_nopython" if _MSM_NUMBA_AVAILABLE else "python_reference_fallback",
            "expectation_evaluations": int(expectation_calls),
            "expectation_seconds": float(expectation_seconds),
            "fit_seconds": float(perf_counter() - fit_started),
            "estimation_return_observations": int(len(returns)),
            "return_tail_diagnostics": _return_tail_diagnostics(returns),
            "conditional_innovation_diagnostics": conditional_innovation_diagnostics,
            "interpretation": "two-state Gaussian Markov regime model; states are statistical regimes, not causal market labels",
            "limitations": [
                "Two states are a hypothesis; model order must be compared out of sample.",
                "Gaussian emissions may understate heavy tails and jump risk.",
                "Filtered probabilities are model-conditional and may be unstable near regime transitions.",
                "A converged fit is not evidence of predictive superiority; rolling-origin scoring is required.",
            ],
        },
    )

    result.update({
        "median": float(exp(float(quantiles[2]) + float(x[-1]))),
        "interval_50": {
            "lower": float(exp(float(x[-1]) + float(quantiles[1]))),
            "upper": float(exp(float(x[-1]) + float(quantiles[3]))),
        },
        "interval_90": {
            "lower": float(exp(float(x[-1]) + float(quantiles[0]))),
            "upper": float(exp(float(x[-1]) + float(quantiles[4]))),
        },
        "probability_up": float(np.mean(simulated_cumulative > 0.0)),
        "probability_down": float(np.mean(simulated_cumulative < 0.0)),
    })
    result["diagnostics"].update({
        "predictive_distribution": "20k_path_monte_carlo_gaussian_markov_mixture",
        "simulation_paths": simulation_count,
        "simulation_seed": random_seed + 1,
        "moment_matched_gaussian_is_not_used_for_reported_quantiles_or_directional_probability": True,
    })
    return result

def _tar_setar_predictive_paths(
    current_return: float,
    threshold: float,
    fits: list[tuple[np.ndarray, np.ndarray, float]],
    horizon_bars: int,
    *,
    simulation_count: int = 20000,
    random_seed: int = 2026,
) -> np.ndarray:
    """Simulate recursive SETAR cumulative returns with regime-specific residual bootstrap.

    Every simulated return determines the next threshold regime. This propagates
    nonlinear regime-transition uncertainty into the predictive distribution.
    Fitted-parameter uncertainty is not included.
    """
    if int(horizon_bars) < 1 or int(horizon_bars) > 1000:
        raise ValueError("tar_invalid_horizon")
    if int(simulation_count) < 1000 or int(simulation_count) > 500000:
        raise ValueError("tar_invalid_simulation_count")
    if not np.isfinite(float(current_return)) or not np.isfinite(float(threshold)):
        raise ValueError("tar_non_finite_state")
    if len(fits) != 2:
        raise ValueError("tar_invalid_regime_fits")
    residual_pools = []
    coefficients = []
    for beta, residuals, _sse in fits:
        beta_values = np.asarray(beta, dtype=float)
        residual_values = np.asarray(residuals, dtype=float)
        residual_values = residual_values[np.isfinite(residual_values)]
        if (beta_values.shape != (2,) or not np.all(np.isfinite(beta_values))
                or len(residual_values) < 2):
            raise ValueError("tar_invalid_regime_distribution")
        coefficients.append(beta_values)
        residual_pools.append(residual_values)
    rng = np.random.default_rng(int(random_seed))
    state = np.full(int(simulation_count), float(current_return), dtype=float)
    cumulative = np.zeros(int(simulation_count), dtype=float)
    for _step in range(int(horizon_bars)):
        regimes = (state > float(threshold)).astype(int)
        next_state = np.empty_like(state)
        for regime in (0, 1):
            indices = np.flatnonzero(regimes == regime)
            if not len(indices):
                continue
            beta = coefficients[regime]
            pool = residual_pools[regime]
            sampled = pool[rng.integers(0, len(pool), size=len(indices))]
            next_state[indices] = beta[0] + beta[1] * state[indices] + sampled
        if not np.all(np.isfinite(next_state)):
            raise ValueError("tar_predictive_simulation_non_finite")
        cumulative += next_state
        state = next_state
    if not np.all(np.isfinite(cumulative)):
        raise ValueError("tar_predictive_distribution_non_finite")
    return cumulative


def fit_tar_setar(
    prices: Any,
    horizon_bars: int,
    *,
    simulation_count: int = 20000,
    random_seed: int = 2026,
) -> dict[str, Any]:
    """Two-regime SETAR with recursive, regime-aware residual-bootstrap forecasts."""
    x = _valid_log_prices(prices)
    if int(horizon_bars) < 1 or int(horizon_bars) > 1000:
        raise ValueError("tar_invalid_horizon")
    returns = np.diff(x)[-3000:]
    lagged, target = returns[:-1], returns[1:]
    if len(target) < 150:
        raise ValueError("tar_insufficient_returns")

    best = None
    threshold_candidates = np.quantile(lagged, np.linspace(0.25, 0.75, 11))
    for threshold in threshold_candidates:
        masks = [lagged <= threshold, lagged > threshold]
        if min(int(mask.sum()) for mask in masks) < 35:
            continue
        fits = []
        total_sse = 0.0
        try:
            for mask in masks:
                beta, residuals = _ols(lagged[mask], target[mask])
                if not np.all(np.isfinite(beta)) or not np.all(np.isfinite(residuals)):
                    raise ValueError("tar_non_finite_regression")
                sse = float(residuals @ residuals)
                if not np.isfinite(sse):
                    raise ValueError("tar_non_finite_sse")
                fits.append((beta, residuals, sse))
                total_sse += sse
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        if best is None or total_sse < best[0]:
            best = (total_sse, float(threshold), fits)

    if best is None:
        raise ValueError("tar_no_threshold_with_sufficient_regime_samples")

    _, threshold, fits = best
    current_return = float(returns[-1])
    simulated_cumulative = _tar_setar_predictive_paths(
        current_return, threshold, fits, int(horizon_bars),
        simulation_count=int(simulation_count), random_seed=int(random_seed),
    )
    mean_cumulative = float(np.mean(simulated_cumulative))
    variance = float(np.var(simulated_cumulative, ddof=1))
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("tar_predictive_variance_invalid")

    quantiles = np.quantile(simulated_cumulative, [0.05, 0.25, 0.50, 0.75, 0.95])
    spot = exp(float(x[-1]))
    result = _distribution(
        float(x[-1] + mean_cumulative), variance, spot,
        diagnostics={
            "threshold_lagged_return": threshold,
            "regime_coefficients": [
                {"intercept": float(item[0][0]), "lag_coefficient": float(item[0][1]),
                 "residual_sigma": float(sqrt(max(np.var(item[1], ddof=2), 1e-10))),
                 "observations": int(len(item[1]))}
                for item in fits
            ],
            "forecast_regime_path": [],
            "regime_path_truncated": False,
            "threshold_search": "minimum in-sample SSE over 11 interior empirical quantiles",
            "predictive_distribution_method": "recursive_regime_conditioned_empirical_residual_bootstrap",
            "simulation_paths": int(simulation_count),
            "simulation_seed": int(random_seed),
            "parameter_uncertainty_included": False,
            "residual_dependence_assumption": "iid_within_each_fitted_regime",
            "limitations": [
                "Fitted-parameter and threshold-selection uncertainty are not included.",
                "Residuals are resampled independently within each regime.",
                "Threshold and regime stability require rolling-origin assessment.",
            ],
        },
    )
    result.update({
        "median": float(exp(float(x[-1]) + float(quantiles[2]))),
        "interval_50": {
            "lower": float(exp(float(x[-1]) + float(quantiles[1]))),
            "upper": float(exp(float(x[-1]) + float(quantiles[3]))),
        },
        "interval_90": {
            "lower": float(exp(float(x[-1]) + float(quantiles[0]))),
            "upper": float(exp(float(x[-1]) + float(quantiles[4]))),
        },
        "probability_up": float(np.mean(simulated_cumulative > 0.0)),
        "probability_down": float(np.mean(simulated_cumulative < 0.0)),
        "quantiles_log_return": {
            "q05": float(quantiles[0]), "q25": float(quantiles[1]),
            "q50": float(quantiles[2]), "q75": float(quantiles[3]),
            "q95": float(quantiles[4]),
        },
    })
    result["diagnostics"]["regime_occupancy"] = [
        float(np.mean(returns[:-1] <= threshold)),
        float(np.mean(returns[:-1] > threshold)),
    ]
    result["diagnostics"]["regime_observations"] = [int(len(item[1])) for item in fits]
    result["diagnostics"]["threshold_percentile_in_training"] = float(np.mean(lagged <= threshold))
    result["diagnostics"]["predictive_variance_method"] = (
        "sample_variance_of_recursive_regime_conditioned_predictive_paths"
    )
    return result

def diagnose_arima_order_stability(prices: Any, selected_order: tuple[int, int, int]) -> dict[str, Any]:
    """Expensive, opt-in order-stability study; never runs in routine forecasts."""
    sample = _valid_log_prices(prices)[-1800:]
    from statsmodels.tsa.arima.model import ARIMA

    stability_orders = []
    stability_failures = 0
    for fraction in (0.65, 0.80):
        sub = sample[-max(180, int(len(sample) * fraction)):]
        sub_best = None
        for d in (0, 1):
            for p in range(3):
                for q in range(3):
                    if p == 0 and d == 0 and q == 0:
                        continue
                    try:
                        subfit = ARIMA(
                            sub, order=(p, d, q),
                            trend=("c" if d == 0 else "n"),
                            enforce_stationarity=True,
                            enforce_invertibility=True,
                        ).fit(method_kwargs={"maxiter": 60})
                        n_sub, k_sub = int(subfit.nobs), int(len(subfit.params))
                        aic_sub = float(subfit.aic)
                        if (not np.isfinite(aic_sub) or n_sub <= k_sub + 1
                                or not bool(getattr(subfit, "mle_retvals", {}).get("converged", True))):
                            continue
                        aicc_sub = aic_sub + (2.0*k_sub*(k_sub+1))/(n_sub-k_sub-1)
                        if sub_best is None or aicc_sub < sub_best[0]:
                            sub_best = (aicc_sub, (p, d, q))
                    except Exception:
                        stability_failures += 1
        stability_orders.append({
            "training_fraction": fraction,
            "selected_order": list(sub_best[1]) if sub_best else None,
            "selected_aicc": float(sub_best[0]) if sub_best else None,
        })
    available = [tuple(item["selected_order"]) for item in stability_orders if item["selected_order"]]
    rate = (float(sum(item == tuple(selected_order) for item in available) / len(available))
            if available else None)
    return {
        "order_stability_windows": stability_orders,
        "order_stability_rate": rate,
        "order_stability_failures": stability_failures,
        "diagnostic_fits": 34,
        "note": "Research diagnostic only; not executed by the routine forecast path.",
    }


# Include the genuine random-walk ARIMA(0,1,0) baseline. It is not a
# synthetic forecast fallback: it is a fitted member of the same likelihood
# comparison and provides a low-parameter specification when richer orders
# are weakly identified.
ARIMA_CANDIDATE_PQ = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0))
ARIMA_MAXITER = 40
ARIMA_BASELINE_RETRY_MAXITER = 120
ARIMA_PRICE_SCALE = 10000.0  # fit log prices in basis-point units for better optimizer conditioning


def _arima_fit_is_usable(fitted: Any) -> bool:
    try:
        n = int(fitted.nobs)
        k = int(len(fitted.params))
        aic = float(fitted.aic)
        retvals = getattr(fitted, "mle_retvals", {}) or {}
        return bool(
            np.isfinite(aic)
            and n > k + 1
            and retvals.get("converged", True)
        )
    except (AttributeError, TypeError, ValueError):
        return False


def _fit_arima_baseline_with_retry(model: Any) -> tuple[Any, list[dict[str, Any]]]:
    """Fit the low-parameter ARIMA baseline, retrying L-BFGS with Powell.

    The retry is deliberately limited to the (0,d,0) baseline. It gives the
    model one robust alternate optimizer without multiplying the runtime of
    every candidate in the grid. A failed fit is never relabelled successful.
    """
    attempts: list[dict[str, Any]] = []
    first_fit = None
    try:
        first_fit = model.fit(method_kwargs={"maxiter": ARIMA_MAXITER})
        retvals = getattr(first_fit, "mle_retvals", {}) or {}
        attempts.append({
            "optimizer": "lbfgs",
            "converged": bool(retvals.get("converged", True)),
            "iterations": retvals.get("iterations", retvals.get("nit")),
        })
        if _arima_fit_is_usable(first_fit):
            return first_fit, attempts
    except Exception as exc:
        attempts.append({
            "optimizer": "lbfgs",
            "converged": False,
            "error_type": type(exc).__name__,
        })

    start_params = None
    if first_fit is not None:
        try:
            candidate_params = np.asarray(first_fit.params, dtype=float)
            if candidate_params.size and np.isfinite(candidate_params).all():
                start_params = candidate_params
        except (AttributeError, TypeError, ValueError):
            start_params = None

    try:
        retry_kwargs = {
            "maxiter": ARIMA_BASELINE_RETRY_MAXITER,
            "method": "powell",
            "disp": False,
        }
        if start_params is None:
            retried = model.fit(method_kwargs=retry_kwargs)
        else:
            retried = model.fit(start_params=start_params, method_kwargs=retry_kwargs)
        retvals = getattr(retried, "mle_retvals", {}) or {}
        attempts.append({
            "optimizer": "powell",
            "converged": bool(retvals.get("converged", True)),
            "iterations": retvals.get("iterations", retvals.get("nit")),
        })
        if _arima_fit_is_usable(retried):
            return retried, attempts
    except Exception as exc:
        attempts.append({
            "optimizer": "powell",
            "converged": False,
            "error_type": type(exc).__name__,
        })

    raise ValueError("arima_baseline_optimizer_retries_exhausted")


def _arima_candidate_specs(differencing_order: int) -> tuple[tuple[int, int, int, str], ...]:
    """Return a bounded ARIMA grid, including drift when first-differenced.

    A constant is valid for stationary levels (d=0). For d=1, statsmodels
    represents a constant mean in first differences as a linear time trend
    in levels (trend='t'). Both drift and zero-drift specifications are
    evaluated rather than assuming EUR/USD has exactly zero expected return.
    """
    d = int(differencing_order)
    if d not in (0, 1):
        raise ValueError("arima_unsupported_differencing_order")
    trends = ("c",) if d == 0 else ("n", "t")
    return tuple((p, d, q, trend) for p, q in ARIMA_CANDIDATE_PQ for trend in trends)


def _select_arima_differencing_order(sample: np.ndarray) -> tuple[int, dict[str, Any]]:
    """Choose d from stationarity tests; reserve AICc for p/q selection."""
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
        values = np.asarray(sample, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, adf_level_p, *_ = adfuller(values, regression="c", autolag="AIC")
            _, kpss_level_p, *_ = kpss(values, regression="c", nlags="auto")
        if not np.isfinite(adf_level_p) or not np.isfinite(kpss_level_p):
            raise ValueError("stationarity_test_non_finite")
        levels_stationary = bool(adf_level_p < 0.05 and kpss_level_p >= 0.05)
        differencing_order = 0 if levels_stationary else 1
        diagnostics: dict[str, Any] = {
            "status": "available",
            "method": "ADF_KPSS_joint_level_stationarity_rule",
            "significance_level": 0.05,
            "adf_level_p_value": float(adf_level_p),
            "kpss_level_p_value": float(kpss_level_p),
            "level_stationarity_supported": levels_stationary,
            "chosen_differencing_order": differencing_order,
        }
        if differencing_order == 1 and len(values) > 30:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, adf_diff_p, *_ = adfuller(np.diff(values), regression="c", autolag="AIC")
                _, kpss_diff_p, *_ = kpss(np.diff(values), regression="c", nlags="auto")
            diagnostics.update({
                "adf_first_difference_p_value": float(adf_diff_p),
                "kpss_first_difference_p_value": float(kpss_diff_p),
                "first_difference_stationarity_supported": bool(adf_diff_p < 0.05 and kpss_diff_p >= 0.05),
            })
        return differencing_order, diagnostics
    except Exception as exc:
        return 1, {
            "status": "fallback_first_difference",
            "method": "conservative_first_difference_on_stationarity_test_failure",
            "reason": type(exc).__name__,
            "chosen_differencing_order": 1,
        }


def _arima_heavy_tail_distribution(
    mean_log: float,
    forecast_variance: float,
    spot: float,
    horizon_bars: int,
    residuals: Any,
    *,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ARIMA predictive distribution with EWMA volatility and t tails.

    The ARIMA mean dynamics remain unchanged. Its Gaussian one-fit variance is
    adjusted using recent residual volatility, while robust residual kurtosis
    determines the finite-horizon Student-t tail thickness. This is a
    conditional distribution, not a calibrated success probability.
    """
    from scipy.stats import t as student_t

    values = np.asarray(residuals, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 30:
        raise ValueError("arima_residual_history_too_short_for_distribution")

    center = float(np.median(values))
    centered = values - center
    unconditional_variance = float(np.mean(centered ** 2))
    if not np.isfinite(unconditional_variance) or unconditional_variance <= 1e-14:
        raise ValueError("arima_residual_variance_invalid")

    # EWMA reacts to recent volatility while retaining a stable long-run scale.
    ewma_lambda = 0.94
    initial_count = min(len(centered), max(30, min(200, len(centered) // 5)))
    ewma_variance = float(np.mean(centered[:initial_count] ** 2))
    for residual in centered[initial_count:]:
        ewma_variance = (
            ewma_lambda * ewma_variance
            + (1.0 - ewma_lambda) * float(residual ** 2)
        )
    volatility_ratio_raw = ewma_variance / unconditional_variance
    volatility_ratio = float(np.clip(volatility_ratio_raw, 0.25, 4.0))
    adjusted_variance = max(float(forecast_variance) * volatility_ratio, 1e-14)

    # Estimate ordinary tail shape after limiting the influence of the most
    # extreme 0.5% of observations. The raw tail statistics remain reported.
    lower_bound, upper_bound = np.quantile(centered, [0.005, 0.995])
    winsorized = np.clip(centered, lower_bound, upper_bound)
    winsor_scale = float(np.sqrt(np.mean(winsorized ** 2)))
    if not np.isfinite(winsor_scale) or winsor_scale <= 1e-14:
        raise ValueError("arima_winsorized_residual_scale_invalid")
    standardized_winsorized = winsorized / winsor_scale
    excess_kurtosis = max(
        0.0, float(np.mean(standardized_winsorized ** 4) - 3.0)
    )

    raw_sigma = float(np.sqrt(unconditional_variance))
    raw_standardized = centered / raw_sigma
    raw_excess_kurtosis = float(np.mean(raw_standardized ** 4) - 3.0)
    raw_abs_p99_ratio = float(
        np.quantile(np.abs(centered), 0.99) / max(raw_sigma, 1e-14)
    )
    extreme_residual_rate = float(np.mean(np.abs(raw_standardized) > 4.0))

    # For a sum of h innovations, excess kurtosis falls approximately as 1/h.
    # Convert the robust one-step estimate to an effective finite-horizon df.
    effective_df = float(np.clip(
        4.0 + 6.0 * max(1, int(horizon_bars)) / max(excess_kurtosis, 0.03),
        4.1, 200.0,
    ))
    scale = float(np.sqrt(
        adjusted_variance * (effective_df - 2.0) / effective_df
    ))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("arima_predictive_scale_invalid")

    q25 = float(student_t.ppf(0.25, df=effective_df))
    q75 = float(student_t.ppf(0.75, df=effective_df))
    q05 = float(student_t.ppf(0.05, df=effective_df))
    q95 = float(student_t.ppf(0.95, df=effective_df))
    log_spot = log(float(spot))
    z_reference = (log_spot - float(mean_log)) / scale
    probability_up = float(student_t.sf(z_reference, df=effective_df))
    probability_up = float(np.clip(probability_up, 0.0, 1.0))

    details = dict(diagnostics or {})
    details.update({
        "forecast_distribution_method": "aicc_specification_mixture_student_t_ewma",
        "volatility_model": "ewma_residual_variance",
        "ewma_lambda": ewma_lambda,
        "ewma_residual_variance": ewma_variance,
        "unconditional_residual_variance": unconditional_variance,
        "volatility_adjustment_raw": float(volatility_ratio_raw),
        "volatility_adjustment_applied": volatility_ratio,
        "robust_winsorized_excess_kurtosis": excess_kurtosis,
        "raw_residual_excess_kurtosis": raw_excess_kurtosis,
        "effective_student_t_degrees_of_freedom": effective_df,
        "residual_abs_p99_over_sigma": raw_abs_p99_ratio,
        "residual_extreme_rate_over_4_sigma": extreme_residual_rate,
        "residual_tail_winsorization_quantiles": [0.005, 0.995],
        "parameter_uncertainty_note": (
            "AICc averaging captures some specification uncertainty; "
            "parameter uncertainty and future structural breaks remain additional."
        ),
    })
    distribution = _distribution(
        float(mean_log), adjusted_variance, float(spot), diagnostics=details
    )
    distribution.update({
        "median": float(exp(float(mean_log))),
        "variance_log_price": adjusted_variance,
        "interval_50": {
            "lower": float(exp(float(mean_log) + scale * q25)),
            "upper": float(exp(float(mean_log) + scale * q75)),
        },
        "interval_90": {
            "lower": float(exp(float(mean_log) + scale * q05)),
            "upper": float(exp(float(mean_log) + scale * q95)),
        },
        "probability_up": probability_up,
        "probability_down": float(1.0 - probability_up),
    })
    return distribution


def fit_arima(prices: Any, horizon_bars: int, *, expensive_diagnostics: bool = False) -> dict[str, Any]:
    """Fit and AICc-average compact ARIMA specifications with robust tails.

    Candidate selection remains deterministic and bounded. ADF/KPSS tests
    choose differencing separately; AICc compares p/q orders only at that fixed d.
    Close specifications with the same differencing order are averaged, reducing
    dependence on one information-criterion winner. Forecast uncertainty then
    uses recent EWMA residual volatility and finite-horizon Student-t tails.
    """
    x = _valid_log_prices(prices)
    if int(horizon_bars) < 1 or int(horizon_bars) > 1000:
        raise ValueError("arima_invalid_horizon")
    # EUR/USD log-price changes are around 1e-4. Scaling the log-price
    # level to basis-point units improves likelihood optimizer conditioning;
    # every forecast moment and residual is converted back before reporting.
    sample = x[-1800:] * ARIMA_PRICE_SCALE
    try:
        import scipy
        import statsmodels
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

        differencing_order, differencing_diagnostics = _select_arima_differencing_order(sample)
        candidate_specs = _arima_candidate_specs(differencing_order)
        candidates = []
        candidate_summaries: list[dict[str, Any]] = []
        failures = 0
        for p, d, q, trend in candidate_specs:
            candidate_started = perf_counter()
            summary: dict[str, Any] = {"order": [p, d, q], "trend": trend}
            try:
                candidate_model = ARIMA(
                    sample, order=(p, d, q), trend=trend,
                    enforce_stationarity=True, enforce_invertibility=True,
                )
                if (p, q) == (0, 0):
                    fitted_candidate, optimizer_attempts = _fit_arima_baseline_with_retry(
                        candidate_model
                    )
                    summary["optimizer_attempts"] = optimizer_attempts
                    summary["optimizer"] = optimizer_attempts[-1]["optimizer"]
                else:
                    fitted_candidate = candidate_model.fit(
                        method_kwargs={"maxiter": ARIMA_MAXITER}
                    )
                    summary["optimizer"] = "lbfgs"
                n = int(fitted_candidate.nobs)
                k = int(len(fitted_candidate.params))
                aic = float(fitted_candidate.aic)
                retvals = getattr(fitted_candidate, "mle_retvals", {}) or {}
                iterations = retvals.get("iterations", retvals.get("nit"))
                summary["iterations"] = int(iterations) if iterations is not None else None
                converged = bool(retvals.get("converged", True))
                if not np.isfinite(aic) or n <= k + 1:
                    failures += 1
                    summary["status"] = "invalid_information_criterion"
                elif not converged:
                    failures += 1
                    summary["status"] = "optimizer_not_converged"
                else:
                    aicc = aic + (2.0 * k * (k + 1)) / (n - k - 1)
                    candidates.append((float(aicc), (p, d, q), trend, fitted_candidate))
                    summary.update({"status": "converged", "aicc": float(aicc)})
            except Exception as exc:
                failures += 1
                summary.update({"status": "failed", "error_type": type(exc).__name__})
            summary["runtime_ms"] = round((perf_counter() - candidate_started) * 1000.0, 3)
            candidate_summaries.append(summary)

        if not candidates:
            raise ValueError("arima_no_converged_candidate")

        candidates.sort(key=lambda item: item[0])
        aicc, order, selected_trend, fitted = candidates[0]

        # AICc comparisons across different differencing orders can be difficult
        # to interpret. Average only nearby specifications with the same d.
        eligible = [
            item for item in candidates
            if item[1][1] == order[1] and item[0] - aicc <= 8.0
        ][:8]
        raw_weights = np.asarray(
            [np.exp(-0.5 * min(item[0] - aicc, 1400.0)) for item in eligible],
            dtype=float,
        )
        raw_weights /= max(float(raw_weights.sum()), 1e-300)

        forecast_components = []
        for weight, (candidate_aicc, candidate_order, candidate_trend, candidate_fit) in zip(raw_weights, eligible):
            try:
                prediction = candidate_fit.get_forecast(steps=int(horizon_bars))
                candidate_mean = (
                    float(np.asarray(prediction.predicted_mean)[-1]) / ARIMA_PRICE_SCALE
                )
                candidate_variance = (
                    float(np.asarray(prediction.var_pred_mean, dtype=float)[-1])
                    / (ARIMA_PRICE_SCALE ** 2)
                )
                if (np.isfinite(candidate_mean) and np.isfinite(candidate_variance)
                        and candidate_variance > 1e-14):
                    forecast_components.append({
                        "weight": float(weight),
                        "mean": candidate_mean,
                        "variance": candidate_variance,
                        "order": candidate_order,
                        "trend": candidate_trend,
                        "aicc": float(candidate_aicc),
                    })
            except Exception:
                continue
        if not forecast_components:
            raise ValueError("arima_no_valid_ensemble_forecast")

        weight_sum = sum(item["weight"] for item in forecast_components)
        for item in forecast_components:
            item["weight"] /= weight_sum
        mean = float(sum(item["weight"] * item["mean"] for item in forecast_components))
        variance = float(sum(
            item["weight"] * (
                item["variance"] + (item["mean"] - mean) ** 2
            ) for item in forecast_components
        ))
        if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 1e-14:
            raise ValueError("arima_nonfinite_forecast")

        residuals = np.asarray(fitted.resid, dtype=float) / ARIMA_PRICE_SCALE
        residuals = residuals[np.isfinite(residuals)]
        # Independent GARCH(1,1)-t volatility challenger. It does not replace
        # ARIMA's forecast; its distribution is exposed for later rolling-origin
        # comparison. Scale returns to basis points for numerical stability.
        garch_challenger = {"status": "unavailable", "reason": "arch_package_not_installed"}
        try:
            from arch import arch_model
            if len(residuals) >= 250:
                scaled_residuals = residuals * 10000.0
                garch_fit = arch_model(
                    scaled_residuals, mean="Zero", vol="GARCH", p=1, o=0, q=1,
                    dist="t", rescale=False,
                ).fit(disp="off", show_warning=False, options={"maxiter": 500})
                if int(garch_fit.convergence_flag) == 0:
                    garch_forecast = garch_fit.forecast(
                        horizon=int(horizon_bars), reindex=False
                    )
                    step_variances = np.asarray(
                        garch_forecast.variance.iloc[-1], dtype=float
                    ) / 100000000.0
                    cumulative_garch_variance = float(np.sum(step_variances))
                    if np.all(np.isfinite(step_variances)) and cumulative_garch_variance > 1e-14:
                        garch_challenger = _arima_heavy_tail_distribution(
                            mean, cumulative_garch_variance, exp(float(x[-1])),
                            int(horizon_bars), residuals,
                        )
                        garch_challenger["diagnostics"].update({
                            "volatility_model": "GARCH(1,1)-Student-t",
                            "garch_parameters": {
                                key: float(value) for key, value in garch_fit.params.items()
                            },
                            "garch_log_likelihood": float(garch_fit.loglikelihood),
                            "garch_converged": True,
                            "forecast_variance_sum_log_returns": cumulative_garch_variance,
                            "residual_scale_basis_points": 10000,
                        })
                else:
                    garch_challenger["reason"] = "garch_optimizer_not_converged"
            else:
                garch_challenger["reason"] = "garch_insufficient_residual_history"
        except Exception as garch_exc:
            garch_challenger["reason"] = (
                f"garch_challenger_failed:{type(garch_exc).__name__}:{str(garch_exc)[:100]}"
            )
        diagnostic_lag = min(24, max(1, len(residuals) // 5))
        try:
            lb = acorr_ljungbox(residuals, lags=[diagnostic_lag], return_df=True)
            ljung_box_p = float(lb["lb_pvalue"].iloc[-1])
        except Exception:
            ljung_box_p = None
        try:
            arch_p = float(het_arch(
                residuals, nlags=min(12, max(1, len(residuals) // 10))
            )[1])
        except Exception:
            arch_p = None

        stability = (
            diagnose_arima_order_stability(prices, order)
            if expensive_diagnostics else {
                "order_stability_windows": [],
                "order_stability_rate": None,
                "order_stability_failures": 0,
                "diagnostic_fits": 0,
                "note": "Deferred to opt-in research diagnostics to keep routine forecast latency bounded.",
            }
        )
        residual_sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else None
        residual_excess_kurtosis = (
            float(np.mean(((residuals - np.mean(residuals)) / residual_sigma) ** 4) - 3.0)
            if residual_sigma and residual_sigma > 0 else None
        )
        residual_tail_ratio = (
            float(np.quantile(np.abs(residuals - np.median(residuals)), 0.99) / residual_sigma)
            if residual_sigma and residual_sigma > 0 else None
        )
        warnings = []
        if ljung_box_p is not None and ljung_box_p < 0.05:
            warnings.append("remaining_residual_autocorrelation")
        if arch_p is not None and arch_p < 0.05:
            warnings.append("conditional_heteroskedasticity_detected")
        if residual_excess_kurtosis is not None and residual_excess_kurtosis > 3.0:
            warnings.append("heavy_tailed_residuals")
        if (stability["order_stability_rate"] is not None
                and stability["order_stability_rate"] < 0.5):
            warnings.append("selected_order_unstable_across_training_windows")

        ensemble_diagnostics = [{
            "order": list(item["order"]),
            "trend": item["trend"],
            "aicc": item["aicc"],
            "delta_aicc": float(item["aicc"] - aicc),
            "weight": item["weight"],
        } for item in forecast_components]
        ensemble_effective_count = float(
            1.0 / sum(item["weight"] ** 2 for item in forecast_components)
        )
        diagnostics = {
            "order": list(order),
            "selection_criterion": "AICc",
            "selected_aicc": float(aicc),
            "candidate_orders_searched": len(candidate_specs),
            "candidate_orders": [list(item) for item in candidate_specs],
            "candidate_search_profile": "bounded_aicc_grid_with_random_walk_baseline_and_optimizer_retry_v5",
            "candidate_maxiter": ARIMA_MAXITER,
            "baseline_retry_maxiter": ARIMA_BASELINE_RETRY_MAXITER,
            "input_price_scale": ARIMA_PRICE_SCALE,
            "input_price_scale_units": "log_price_basis_points",
            "runtime_versions": {
                "python": platform.python_version(),
                "statsmodels": statsmodels.__version__,
                "scipy": scipy.__version__,
            },
            "selected_trend": selected_trend,
            "drift_candidate_count": int(sum(spec[3] == "t" for spec in candidate_specs)),
            "candidate_fit_summaries": candidate_summaries,
            "differencing_selection": differencing_diagnostics,
            "converged_candidates": len(candidates),
            "failed_or_nonconverged_candidates": failures,
            "training_observations": int(len(sample)),
            "aicc_ensemble": ensemble_diagnostics,
            "aicc_ensemble_effective_count": ensemble_effective_count,
            "aicc_ensemble_differencing_order": int(order[1]),
            "garch_challenger_status": garch_challenger.get("status"),
            "garch_challenger_reason": garch_challenger.get("reason"),
            "garch_challenger": garch_challenger,
            "ljung_box_p_value": ljung_box_p,
            "arch_lm_p_value": arch_p,
            "residual_excess_kurtosis": residual_excess_kurtosis,
            "residual_abs_tail_p99_over_sigma": residual_tail_ratio,
            "order_stability_windows": stability["order_stability_windows"],
            "order_stability_rate": stability["order_stability_rate"],
            "order_stability_failures": stability["order_stability_failures"],
            "expensive_diagnostics_enabled": bool(expensive_diagnostics),
            "diagnostic_fit_count": int(stability["diagnostic_fits"]),
            "evidence_status": (
                "supported" if not warnings else
                "weak" if len(warnings) <= 2 else "unreliable"
            ),
            "evidence_warnings": warnings,
            "residual_diagnostics_warning": (
                "Low diagnostic p-values indicate remaining serial correlation or conditional heteroskedasticity; "
                "they are warnings, not automatic proof that another model forecasts better."
            ),
            "validation_requirement": (
                "Compare this selected specification against random walk and alternatives using identical rolling-origin forecasts."
            ),
            "converged": True,
            "warning": (
                "AICc averaging and Student-t/EWMA uncertainty improve specification and innovation treatment; "
                "parameter uncertainty and structural breaks remain additional."
            ),
        }
        return _arima_heavy_tail_distribution(
            mean, variance, exp(float(x[-1])), int(horizon_bars), residuals,
            diagnostics=diagnostics,
        )
    except Exception as exc:
        raise ValueError(f"arima_fit_failed:{type(exc).__name__}:{str(exc)[:120]}") from exc


def backtest_arima_rolling_origin(
    prices: Any, horizon_bars: int = 72, *, max_origins: int = 6,
    min_train: int = 600, step_bars: int | None = None,
) -> dict[str, Any]:
    """Opt-in leakage-safe rolling-origin comparison: ARIMA vs random walk.

    Each forecast is fitted only on prices strictly before its origin. The
    realized target is the close exactly horizon_bars ahead. Origins are
    non-overlapping by default, and this diagnostic never runs in live cycles.
    """
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    horizon = int(horizon_bars)
    count = int(max_origins)
    minimum = int(min_train)
    step = int(step_bars if step_bars is not None else horizon)
    if horizon < 1 or horizon > 1000:
        raise ValueError("rolling_backtest_invalid_horizon")
    if count < 2 or count > 20:
        raise ValueError("rolling_backtest_invalid_origin_count")
    if minimum < 300 or step < horizon:
        raise ValueError("rolling_backtest_invalid_training_or_step")
    last_origin = len(values) - horizon
    first_origin = last_origin - (count - 1) * step
    if first_origin < minimum:
        raise ValueError(
            f"rolling_backtest_insufficient_history: need_at_least_{minimum + (count-1)*step + horizon}, got_{len(values)}"
        )

    origins = list(range(first_origin, last_origin + 1, step))
    rows = []
    failures = []
    for origin in origins:
        train = values[:origin]
        spot = float(train[-1])
        actual = float(values[origin + horizon - 1])
        try:
            forecast = fit_arima(train, horizon)
            if forecast.get("status") != "available":
                raise ValueError("arima_forecast_unavailable")
            median = float(forecast["median"])
            lower = float(forecast["interval_90"]["lower"])
            upper = float(forecast["interval_90"]["upper"])
            interval_50 = forecast.get("interval_50", {})
            lower_50 = float(interval_50["lower"]) if interval_50.get("lower") is not None else None
            upper_50 = float(interval_50["upper"]) if interval_50.get("upper") is not None else None
            probability_up = float(forecast["probability_up"])
            if not np.isfinite(probability_up) or not 0.0 <= probability_up <= 1.0:
                raise ValueError("arima_probability_up_invalid")
            realized_up = bool(actual > spot)
            clipped_probability = float(np.clip(probability_up, 1e-6, 1.0 - 1e-6))
            garch = forecast.get("diagnostics", {}).get("garch_challenger", {})
            garch_median = (
                float(garch["median"])
                if garch.get("status") == "available" and garch.get("median") is not None
                else None
            )
            rows.append({
                "origin_index": int(origin),
                "training_observations": int(len(train)),
                "reference_price": spot,
                "actual_price": actual,
                "arima_median": median,
                "arima_absolute_error": abs(median - actual),
                "arima_squared_error": (median - actual) ** 2,
                "arima_direction_correct": bool((median > spot) == realized_up),
                "arima_predicted_up": bool(median > spot),
                "arima_signed_error_pips": float((median - actual) * 10000.0),
                "arima_probability_up": probability_up,
                "arima_realized_up": realized_up,
                "arima_brier_score": (probability_up - float(realized_up)) ** 2,
                "arima_log_loss": -(
                    float(realized_up) * np.log(clipped_probability)
                    + (1.0 - float(realized_up)) * np.log(1.0 - clipped_probability)
                ),
                "arima_50_interval_covered": (
                    bool(lower_50 <= actual <= upper_50)
                    if lower_50 is not None and upper_50 is not None else None
                ),
                "arima_50_interval_width_pips": (
                    float((upper_50 - lower_50) * 10000.0)
                    if lower_50 is not None and upper_50 is not None else None
                ),
                "arima_90_interval_covered": bool(lower <= actual <= upper),
                "arima_90_interval_width_pips": float((upper - lower) * 10000.0),
                "arima_90_interval_score_pips": float(
                    (upper - lower) * 10000.0
                    + 20.0 * max(0.0, (lower - actual) * 10000.0)
                    + 20.0 * max(0.0, (actual - upper) * 10000.0)
                ),
                "random_walk_forecast": spot,
                "random_walk_absolute_error": abs(spot - actual),
                "random_walk_squared_error": (spot - actual) ** 2,
                "random_walk_direction_correct": None,
                "garch_median": garch_median,
                "garch_absolute_error": abs(garch_median - actual) if garch_median is not None else None,
            })
        except Exception as exc:
            failures.append({
                "origin_index": int(origin),
                "reason": f"{type(exc).__name__}:{str(exc)[:160]}",
            })

    if not rows:
        return {
            "status": "unavailable", "reason": "no_successful_arima_origins",
            "requested_origins": count, "successful_origins": 0,
            "failures": failures, "observations": [],
        }

    def metrics(prefix: str) -> dict[str, Any]:
        errors = np.asarray([row[f"{prefix}_absolute_error"] for row in rows], dtype=float)
        squared = np.asarray([row[f"{prefix}_squared_error"] for row in rows], dtype=float)
        direction_key = f"{prefix}_direction_correct"
        direction_values = [
            row[direction_key] for row in rows
            if row.get(direction_key) is not None
        ]
        result = {
            "mae": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(squared))),
            # A zero-drift random walk predicts no direction. Do not score its
            # unchanged spot forecast as a directional call (which inflated it
            # to 100% whenever the realized move was non-zero).
            "directional_accuracy": (
                float(np.mean(direction_values)) if direction_values else None
            ),
        }
        return result

    arima_metrics = metrics("arima")
    baseline_metrics = metrics("random_walk")
    actual_up = np.asarray([row["arima_realized_up"] for row in rows], dtype=bool)
    predicted_up = np.asarray([row["arima_predicted_up"] for row in rows], dtype=bool)
    true_positive = int(np.sum(predicted_up & actual_up))
    false_positive = int(np.sum(predicted_up & ~actual_up))
    true_negative = int(np.sum(~predicted_up & ~actual_up))
    false_negative = int(np.sum(~predicted_up & actual_up))
    observed_up_frequency = float(np.mean(actual_up))
    predicted_up_frequency = float(np.mean(predicted_up))
    arima_metrics["directional_accuracy"] = float(np.mean(predicted_up == actual_up))
    class_recalls = []
    if true_positive + false_negative:
        class_recalls.append(true_positive / (true_positive + false_negative))
    if true_negative + false_positive:
        class_recalls.append(true_negative / (true_negative + false_positive))
    arima_metrics["balanced_directional_accuracy"] = (
        float(np.mean(class_recalls)) if len(class_recalls) == 2 else None
    )
    arima_metrics["directional_confusion"] = {
        "true_up_predicted_up": true_positive,
        "true_down_predicted_up": false_positive,
        "true_down_predicted_down": true_negative,
        "true_up_predicted_down": false_negative,
    }
    arima_metrics["predicted_up_frequency"] = predicted_up_frequency
    arima_metrics["observed_up_frequency"] = observed_up_frequency
    arima_metrics["directional_bias"] = float(predicted_up_frequency - observed_up_frequency)
    arima_metrics["directional_bias_abs"] = abs(arima_metrics["directional_bias"])
    arima_metrics["mean_signed_error_pips"] = float(np.mean([
        row["arima_signed_error_pips"] for row in rows
    ]))
    arima_metrics["mae_pips"] = float(arima_metrics["mae"] * 10000.0)
    baseline_metrics["mae_pips"] = float(baseline_metrics["mae"] * 10000.0)
    arima_metrics["interval_90_coverage"] = float(np.mean([
        row["arima_90_interval_covered"] for row in rows
    ]))
    arima_metrics["interval_90_mean_width_pips"] = float(np.mean([
        row["arima_90_interval_width_pips"] for row in rows
    ]))
    arima_metrics["interval_90_mean_score_pips"] = float(np.mean([
        row["arima_90_interval_score_pips"] for row in rows
    ]))
    arima_metrics["brier_score"] = float(np.mean([
        row["arima_brier_score"] for row in rows
    ]))
    arima_metrics["log_loss"] = float(np.mean([
        row["arima_log_loss"] for row in rows
    ]))
    arima_metrics["mean_probability_up"] = float(np.mean([
        row["arima_probability_up"] for row in rows
    ]))
    arima_metrics["brier_skill_vs_random_walk"] = float(
        1.0 - arima_metrics["brier_score"] / 0.25
    )
    arima_metrics["log_loss_skill_vs_random_walk"] = float(
        1.0 - arima_metrics["log_loss"] / np.log(2.0)
    )
    # Preserve the original response keys for existing Research clients.
    arima_metrics["brier_skill_vs_50pct"] = arima_metrics["brier_skill_vs_random_walk"]
    arima_metrics["log_loss_skill_vs_50pct"] = arima_metrics["log_loss_skill_vs_random_walk"]
    baseline_metrics["brier_score"] = 0.25
    baseline_metrics["log_loss"] = float(np.log(2.0))
    baseline_metrics["mean_probability_up"] = 0.5
    interval_50_rows = [row for row in rows if row["arima_50_interval_covered"] is not None]
    if interval_50_rows:
        arima_metrics["interval_50_coverage"] = float(np.mean([
            row["arima_50_interval_covered"] for row in interval_50_rows
        ]))
        arima_metrics["interval_50_mean_width_pips"] = float(np.mean([
            row["arima_50_interval_width_pips"] for row in interval_50_rows
        ]))
    arima_metrics["interval_90_mean_width_pips"] = float(np.mean([
        row["arima_90_interval_width_pips"] for row in rows
    ]))
    garch_rows = [row for row in rows if row["garch_absolute_error"] is not None]
    garch_metrics = None
    if garch_rows:
        garch_errors = np.asarray([row["garch_absolute_error"] for row in garch_rows])
        garch_metrics = {
            "mae": float(np.mean(garch_errors)),
            "evaluated_origins": len(garch_rows),
        }

    return {
        "status": "available",
        "method": "rolling_origin_non_overlapping_horizon",
        "target": f"close_{horizon}_bars_after_origin",
        "horizon_bars": horizon,
        "requested_origins": count,
        "successful_origins": len(rows),
        "failed_origins": len(failures),
        "origins_non_overlapping": bool(step >= horizon),
        "arima": arima_metrics,
        "random_walk_baseline": baseline_metrics,
        "garch_volatility_challenger": garch_metrics,
        "arima_mae_skill_vs_random_walk": (
            float(1.0 - arima_metrics["mae"] / baseline_metrics["mae"])
            if baseline_metrics["mae"] > 0 else None
        ),
        "arima_brier_skill_vs_random_walk": arima_metrics["brier_skill_vs_random_walk"],
        "arima_log_loss_skill_vs_random_walk": arima_metrics["log_loss_skill_vs_random_walk"],
        "temporal_integrity": {
            "forecast_training_ends_before_origin": True,
            "evaluation_target_is_horizon_bars_after_origin": True,
            "origins_are_non_overlapping": bool(step >= horizon),
            "origin_order_is_chronological": True,
            "evaluation_targets_used_for_model_fit": False,
        },
        "failures": failures,
        "observations": rows,
        "interpretation": (
            "Research diagnostic only. Small samples are noisy; no model promotion "
            "or forecast-weight changes are made from this backtest."
        ),
    }



def backtest_arima_multiple_horizons(
    prices: Any, horizons_bars: Any = (24, 72, 168), *,
    max_origins: int = 6, min_train: int = 600,
) -> dict[str, Any]:
    """Run comparable ARIMA-vs-random-walk validation at several horizons.

    Each horizon is evaluated independently with non-overlapping origins.
    Results are not pooled across horizons because forecast difficulty and
    target intervals differ. This is a research diagnostic, not promotion logic.
    """
    horizons = tuple(dict.fromkeys(int(value) for value in horizons_bars))
    if not horizons or len(horizons) > 4 or any(value < 1 or value > 1000 for value in horizons):
        raise ValueError("arima_multi_horizon_invalid_horizons")
    # Warm native numerical imports on the request thread before starting
    # workers. Statsmodels/SciPy may import compiled extensions on first use;
    # doing that concurrently can contend on Python's module import lock.
    from concurrent.futures import ThreadPoolExecutor
    try:
        from scipy.linalg import cython_blas  # noqa: F401
        from scipy.stats import t as student_t  # noqa: F401
        from statsmodels.tsa.arima.model import ARIMA  # noqa: F401
        from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch  # noqa: F401
    except Exception:
        # Preserve the existing per-origin unavailable result if an optional
        # research dependency is absent or cannot be imported in this runtime.
        pass
    try:
        from arch import arch_model  # noqa: F401
    except Exception:
        pass

    # Horizons are independent experiments. Run at most two concurrently to
    # overlap the numerical fitting work without changing training windows,
    # candidate specifications, iteration limits, seeds, or scoring formulas.
    with ThreadPoolExecutor(
        max_workers=min(2, len(horizons)),
        thread_name_prefix="eurusd-arima-horizon",
    ) as pool:
        futures = {
            horizon: pool.submit(
                backtest_arima_rolling_origin,
                prices,
                horizon_bars=horizon,
                max_origins=max_origins,
                min_train=min_train,
            )
            for horizon in horizons
        }
        # Collect in caller-specified order so the API response stays stable.
        results = {
            str(horizon): futures[horizon].result()
            for horizon in horizons
        }
    available = [item for item in results.values() if item.get("status") == "available"]
    return {
        "status": "available" if available else "unavailable",
        "method": "independent_non_overlapping_rolling_origins_per_horizon",
        "horizons_bars": list(horizons),
        "max_origins_per_horizon": int(max_origins),
        "results_by_horizon": results,
        "interpretation": (
            "Compare models within each horizon only. Small samples are noisy; "
            "do not promote models or change ensemble weights from this diagnostic."
        ),
    }


def backtest_msm_rolling_origin(
    prices: Any, horizon_bars: int = 72, *, max_origins: int = 8,
    min_train: int = 2501, step_bars: int | None = None,
    random_seed: int = 2026,
) -> dict[str, Any]:
    """Opt-in rolling-origin MSM vs zero-drift random-walk evaluation.

    Every MSM fit sees only observations strictly before its forecast origin.
    Origins are non-overlapping by default. The default minimum training prefix
    supplies the estimator's full existing 2500-return window at every origin.
    Full production fit workload and simulation count are retained per origin.
    """
    values = np.asarray(prices, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    horizon, count, minimum = int(horizon_bars), int(max_origins), int(min_train)
    step = int(step_bars if step_bars is not None else horizon)
    if horizon < 1 or horizon > 1000:
        raise ValueError("msm_rolling_backtest_invalid_horizon")
    if count < 2 or count > 20:
        raise ValueError("msm_rolling_backtest_invalid_origin_count")
    if minimum < 150 or step < horizon:
        raise ValueError("msm_rolling_backtest_invalid_training_or_step")
    last_origin = len(values) - horizon
    first_origin = last_origin - (count - 1) * step
    if first_origin < minimum:
        raise ValueError(
            f"msm_rolling_backtest_insufficient_history: need_at_least_{minimum + (count-1)*step + horizon}, got_{len(values)}"
        )

    rows, failures = [], []
    for origin_number, origin in enumerate(range(first_origin, last_origin + 1, step)):
        train = values[:origin]
        spot, actual = float(train[-1]), float(values[origin + horizon - 1])
        try:
            origin_fit_started = perf_counter()
            forecast = fit_msm(train, horizon, random_seed=int(random_seed))
            origin_fit_runtime_seconds = perf_counter() - origin_fit_started
            if forecast.get("status") != "available":
                raise ValueError("msm_forecast_unavailable")
            diagnostics = forecast.get("diagnostics", {})
            states = diagnostics.get("states", [])
            transition = np.asarray(diagnostics.get("transition_matrix"), dtype=float)
            if len(states) != 2 or transition.shape != (2, 2):
                raise ValueError("msm_regime_diagnostics_missing")
            # Match regimes by volatility, not by arbitrary state label.
            order = np.argsort([float(state["volatility_log_per_bar"]) for state in states])
            ordered_states = [states[int(i)] for i in order]
            ordered_transition = transition[np.ix_(order, order)]
            median = float(forecast["median"])
            lower = float(forecast["interval_90"]["lower"])
            upper = float(forecast["interval_90"]["upper"])
            low_vol, high_vol = (
                float(ordered_states[0]["volatility_log_per_bar"]),
                float(ordered_states[1]["volatility_log_per_bar"]),
            )
            rows.append({
                "origin_index": int(origin),
                "training_observations": int(len(train)),
                "reference_price": spot,
                "actual_price": actual,
                "msm_median": median,
                "msm_absolute_error": abs(median - actual),
                "msm_squared_error": (median - actual) ** 2,
                "msm_direction_correct": bool((median >= spot) == (actual >= spot)),
                "msm_90_interval_covered": bool(lower <= actual <= upper),
                "random_walk_forecast": spot,
                "random_walk_absolute_error": abs(spot - actual),
                "random_walk_squared_error": (spot - actual) ** 2,
                "random_walk_direction_correct": bool((spot >= spot) == (actual >= spot)),
                "low_volatility": low_vol,
                "high_volatility": high_vol,
                "high_to_low_volatility_ratio": high_vol / max(low_vol, 1e-15),
                "high_volatility_occupancy": float(ordered_states[1]["long_run_occupancy"]),
                "low_regime_persistence": float(ordered_transition[0, 0]),
                "high_regime_persistence": float(ordered_transition[1, 1]),
                "log_likelihood": float(diagnostics["log_likelihood"]),
                "iterations": int(diagnostics["iterations"]),
                "successful_initializations": int(diagnostics["successful_initializations"]),
                "fit_runtime_seconds": float(origin_fit_runtime_seconds),
                "e_step_runtime_seconds": float(diagnostics.get("expectation_seconds", 0.0)),
                "e_step_evaluations": int(diagnostics.get("expectation_evaluations", 0)),
                "estimation_backend": str(diagnostics.get("expectation_backend", "unknown")),
            })
        except Exception as exc:
            failures.append({
                "origin_index": int(origin),
                "reason": f"{type(exc).__name__}:{str(exc)[:160]}",
            })

    if not rows:
        return {
            "status": "unavailable", "reason": "no_successful_msm_origins",
            "requested_origins": count, "successful_origins": 0,
            "failures": failures, "observations": [],
        }

    def metrics(prefix: str) -> dict[str, float]:
        errors = np.asarray([row[f"{prefix}_absolute_error"] for row in rows], dtype=float)
        squared = np.asarray([row[f"{prefix}_squared_error"] for row in rows], dtype=float)
        return {
            "mae": float(np.mean(errors)),
            "rmse": float(np.sqrt(np.mean(squared))),
            "directional_accuracy": float(np.mean([row[f"{prefix}_direction_correct"] for row in rows])),
        }

    def stability(key: str) -> dict[str, float]:
        values_for_key = np.asarray([row[key] for row in rows], dtype=float)
        mean = float(np.mean(values_for_key))
        return {
            "mean": mean,
            "minimum": float(np.min(values_for_key)),
            "maximum": float(np.max(values_for_key)),
            "coefficient_of_variation": (
                float(np.std(values_for_key, ddof=1) / abs(mean))
                if len(values_for_key) > 1 and abs(mean) > 1e-15 else 0.0
            ),
        }

    msm_metrics, baseline_metrics = metrics("msm"), metrics("random_walk")
    msm_metrics["interval_90_coverage"] = float(np.mean([
        row["msm_90_interval_covered"] for row in rows
    ]))
    return {
        "status": "available",
        "method": "expanding_window_rolling_origin",
        "target": f"close_{horizon}_bars_after_origin",
        "horizon_bars": horizon,
        "requested_origins": count,
        "successful_origins": len(rows),
        "failed_origins": len(failures),
        "origins_non_overlapping": bool(step >= horizon),
        "runtime": {
            "total_fit_seconds": float(sum(row["fit_runtime_seconds"] for row in rows)),
            "mean_fit_seconds": float(np.mean([row["fit_runtime_seconds"] for row in rows])),
            "maximum_fit_seconds": float(np.max([row["fit_runtime_seconds"] for row in rows])),
            "mean_e_step_seconds": float(np.mean([row["e_step_runtime_seconds"] for row in rows])),
            "total_e_step_evaluations": int(sum(row["e_step_evaluations"] for row in rows)),
            "backends": sorted(set(row["estimation_backend"] for row in rows)),
        },
        "msm": msm_metrics,
        "random_walk_baseline": baseline_metrics,
        "msm_mae_skill_vs_random_walk": (
            float(1.0 - msm_metrics["mae"] / baseline_metrics["mae"])
            if baseline_metrics["mae"] > 0 else None
        ),
        "regime_stability": {
            "high_to_low_volatility_ratio": stability("high_to_low_volatility_ratio"),
            "high_volatility_occupancy": stability("high_volatility_occupancy"),
            "low_regime_persistence": stability("low_regime_persistence"),
            "high_regime_persistence": stability("high_regime_persistence"),
        },
        "failures": failures,
        "observations": rows,
        "workload": {
            "fit_iterations": 300,
            "initialization_starts": 8,
            "simulation_paths_per_origin": 20000,
            "training_observations_per_fit": "at least 2501 prices; estimator uses its existing 2500-return window",
        },
        "interpretation": (
            "Research diagnostic only. A small number of origins is descriptive, not proof of superiority. "
            "No model promotion or forecast-weight changes are made."
        ),
    }


# Cache validated observations briefly; never let a process retain stale macro data indefinitely.
# Values are (monotonic fetch time, immutable-by-copy pandas Series).
_FRED_CACHE: dict[str, tuple[float, pd.Series]] = {}
FRED_CACHE_TTL_SECONDS = 900

def _parse_fred_observations(payload: Any, series_id: str) -> pd.Series:
    """Validate the FRED JSON envelope and retain only finite numeric observations."""
    if not isinstance(payload, dict):
        raise ValueError(f"fred_invalid_response:{series_id}:expected_object")
    if payload.get("error_code") is not None or payload.get("error_message"):
        # Never include request parameters: they contain the private API key.
        code = str(payload.get("error_code") or "unknown")
        raise ValueError(f"fred_api_error:{series_id}:code_{code}")
    rows = payload.get("observations")
    if not isinstance(rows, list):
        raise ValueError(f"fred_invalid_response:{series_id}:observations_missing")
    values: dict[pd.Timestamp, float] = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("value") in (None, ".", ""):
            continue
        stamp = pd.to_datetime(row.get("date"), errors="coerce", utc=True)
        try:
            value = float(row["value"])
        except (TypeError, ValueError, OverflowError):
            continue
        if pd.isna(stamp) or not np.isfinite(value):
            continue
        values[pd.Timestamp(stamp)] = value
    series = pd.Series(values, dtype=float).sort_index()
    if series.empty:
        raise ValueError(f"fred_series_empty:{series_id}")
    return series


_FRED_HTTP_LOCAL = threading.local()


def _fred_observations(
    series_id: str, api_key: str, observation_start: str = "1999-01-01"
) -> pd.Series:
    series_id = str(series_id).strip().upper()
    observation_start = str(observation_start).strip()
    if not series_id or not api_key.strip():
        raise ValueError("fred_request_missing_series_or_api_key")
    # Keep the longer history for macro fair-value research, while allowing
    # live context consumers to request a bounded recent window.
    key = f"{series_id}:{observation_start}"
    cached = _FRED_CACHE.get(key)
    now = perf_counter()
    ttl = max(0.0, min(float(os.getenv("FRED_CACHE_TTL_SECONDS", FRED_CACHE_TTL_SECONDS)), 86400.0))
    if cached is not None:
        fetched_at, cached_series = cached
        if now - fetched_at < ttl:
            return cached_series.copy()
        _FRED_CACHE.pop(key, None)
    session = getattr(_FRED_HTTP_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        _FRED_HTTP_LOCAL.session = session
    response = session.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series_id, "api_key": api_key, "file_type": "json",
            "observation_start": observation_start, "sort_order": "asc",
        },
        timeout=(3, 12),
    )
    response.raise_for_status()
    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError(f"fred_invalid_json:{series_id}") from exc
    series = _parse_fred_observations(payload, series_id)
    _FRED_CACHE[key] = (perf_counter(), series.copy())
    return series.copy()

def _macro_monthly_alignment(
    us_cpi: pd.Series, eu_cpi: pd.Series, fx: pd.Series
) -> pd.DataFrame:
    """Align macro price indices conservatively to the following observation month.

    CPI/HICP month-M values are not generally public until month M+1. A
    one-observation-month lag is a conservative release-timing proxy; it does
    not reconstruct ALFRED first-release or revision vintages.
    """
    us_monthly = us_cpi.resample("MS").last().shift(1)
    euro_monthly = eu_cpi.resample("MS").last().shift(1)
    fx_monthly = fx.resample("MS").mean()
    monthly = pd.concat(
        {"us_cpi": us_monthly, "eu_cpi": euro_monthly, "fx": fx_monthly},
        axis=1,
    ).dropna()
    return monthly[(monthly > 0).all(axis=1)]


def fit_macro_fair_value(prices: Any, horizon_bars: int,
                         timeframe: str = "H1") -> dict[str, Any]:
    """PPP-style macro fair value with an estimated error-correction speed.

    The model uses US CPI, euro-area HICP and FRED EUR/USD history. It does
    not manufacture a fair value if the required macro series are unavailable.
    """
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if not api_key:
        raise ValueError("macro_unavailable:FRED_API_KEY_not_configured")

    try:
        us_cpi = _fred_observations("CPIAUCSL", api_key)
        eu_cpi = _fred_observations("CP0000EZ19M086NEST", api_key)
        fx = _fred_observations("DEXUSEU", api_key)
    except ValueError as exc:
        # Parser errors are deliberately sanitized and identify the failed
        # series/code without exposing request URLs or the FRED API key.
        reason = str(exc)
        if reason.startswith(("fred_api_error:", "fred_invalid_", "fred_series_empty:", "fred_request_")):
            raise ValueError(f"macro_data_fetch_failed:{reason}") from exc
        raise ValueError(f"macro_data_fetch_failed:{type(exc).__name__}") from exc
    except Exception as exc:
        # Do not stringify HTTP/client exceptions: their URLs may contain the API key.
        raise ValueError(f"macro_data_fetch_failed:{type(exc).__name__}") from exc

    monthly = _macro_monthly_alignment(us_cpi, eu_cpi, fx)
    monthly = monthly[(monthly > 0).all(axis=1)]
    if len(monthly) < 60:
        raise ValueError("macro_insufficient_overlapping_monthly_observations")

    # Relative price-level anchor: one FX observation at the first common month.
    relative_price = (
        np.log(monthly["us_cpi"] / monthly["us_cpi"].iloc[0])
        - np.log(monthly["eu_cpi"] / monthly["eu_cpi"].iloc[0])
    )
    fair_value = float(monthly["fx"].iloc[0] * np.exp(relative_price.iloc[-1]))
    gap = np.log(monthly["fx"].to_numpy()) - np.log(
        monthly["fx"].iloc[0] * np.exp(relative_price.to_numpy())
    )
    beta, residuals = _ols(gap[:-1], gap[1:])
    intercept, phi = map(float, beta)
    residual_var = max(float(np.var(residuals, ddof=2)), 1e-10)
    gap_se = sqrt(residual_var / len(residuals))
    half_life_months = log(0.5) / log(phi) if 0 < phi < 1 else None

    x = _valid_log_prices(prices)
    spot = exp(float(x[-1]))
    monthly_bars = {"M15": 2880.0, "H1": 720.0, "H4": 180.0, "D1": 30.0}.get(timeframe.upper(), 720.0)
    gap_now = log(fair_value / spot)
    correction = 0.0
    status = "candidate_only_no_stable_error_correction"
    if 0 < phi < 1:
        monthly_fraction = float(horizon_bars) / monthly_bars
        correction = (1.0 - phi ** monthly_fraction) * gap_now
        status = "available_with_estimated_error_correction"

    returns = np.diff(x)
    one_bar_var = max(float(np.var(returns[-1000:], ddof=1)), 1e-10)
    variance = one_bar_var * int(horizon_bars)
    result = _distribution(
        float(x[-1] + correction), variance, spot, status="available",
        diagnostics={
            "error_correction_status": status,
            "fair_value_price": fair_value,
            "fair_value_gap_pips": float((fair_value - spot) * 10000.0),
            "us_cpi_latest": float(monthly["us_cpi"].iloc[-1]),
            "euro_area_hicp_latest": float(monthly["eu_cpi"].iloc[-1]),
            "monthly_observations": int(len(monthly)),
            "gap_ar1_phi": phi,
            "gap_ar1_intercept": intercept,
            "gap_residual_sigma": float(sqrt(residual_var)),
            "half_life_months": half_life_months,
            "error_correction_supported": bool(0 < phi < 1),
            "macro_sources": ["FRED:CPIAUCSL", "FRED:CP0000EZ19M086NEST", "FRED:DEXUSEU"],
            "cpi_availability_alignment": "one_observation_month_lag_proxy",
            "historical_revision_vintage_status": "current_revised_series_not_ALFRED_first_release_vintages",
            "assumptions": [
                "PPP-style relative price-level anchor; not a tradable target.",
                "Short-horizon correction uses an estimated monthly gap persistence.",
                "CPI/HICP observation months are lagged one month as a conservative release-timing proxy.",
                "FRED current historical values are revised series, not ALFRED first-release vintages.",
                "No interest-rate differential is included in this first implementation.",
            ],
        },
    )
    # Carry raw macro series only to the Arena persistence boundary. The
    # Arena removes this private payload before storing public forecast output.
    result["_source_observations"] = {
        "FRED:CPIAUCSL": [{"observed_at": stamp.isoformat(), "value": float(value)}
                           for stamp, value in us_cpi.items()],
        "FRED:CP0000EZ19M086NEST": [{"observed_at": stamp.isoformat(), "value": float(value)}
                                    for stamp, value in eu_cpi.items()],
        "FRED:DEXUSEU": [{"observed_at": stamp.isoformat(), "value": float(value)}
                         for stamp, value in fx.items()],
    }
    return result


BASE_MODEL_RUNNERS = {
    "MSM": fit_msm,
    "TAR_SETAR": fit_tar_setar,
    "ARIMA": fit_arima,
}


def _warm_arena_model_dependencies() -> None:
    """Import heavy numerical runtimes before worker threads start.

    SciPy/Statsmodels perform native extension imports during first use. Doing
    those imports concurrently from model workers can deadlock Python's module
    lock (observed for scipy.linalg.cython_blas). Warm the shared runtimes on
    the request thread, then allow isolated models to fit concurrently.
    """
    from scipy.linalg import cython_blas  # noqa: F401
    from scipy.stats import t as student_t  # noqa: F401
    from statsmodels.tsa.arima.model import ARIMA  # noqa: F401
    from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch  # noqa: F401
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor  # noqa: F401
    from sklearn.linear_model import Ridge  # noqa: F401
    from sklearn.pipeline import make_pipeline  # noqa: F401
    from sklearn.preprocessing import StandardScaler  # noqa: F401


def run_new_models(prices: Any, horizon_bars: int,
                   timeframe: str = "H1", *, focus_profile: str = "standard",
                   currency_candles: Any | None = None) -> dict[str, dict[str, Any]]:
    """Run Arena models with bounded CPU concurrency and cooperative cancellation."""
    from concurrent.futures import ThreadPoolExecutor, wait

    runners = dict(BASE_MODEL_RUNNERS)
    cancel_events = {name: Event() for name in runners}
    if runners.get("MSM") is fit_msm:
        def arena_msm(values, horizon):
            # Preserve the full estimator workload in Arena execution.
            result = fit_msm(
                values, horizon, cancel_event=cancel_events["MSM"],
            )
            if isinstance(result, dict):
                result.setdefault("diagnostics", {})["fit_profile"] = "full_8_starts_300_iterations"
            return result
        runners["MSM"] = arena_msm
    if focus_profile == "expanded_diagnostics":
        runners["ARIMA"] = lambda values, horizon: fit_arima(
            values, horizon, expensive_diagnostics=True
        )
    runners["MACRO_FAIR_VALUE"] = lambda values, horizon: fit_macro_fair_value(
        values, horizon, timeframe=timeframe
    )
    if currency_candles is not None:
        cancel_events["CURRENCY_DERIVED"] = Event()
        def currency_runner(values, horizon):
            from .currency_intelligence import fit_currency_derived_forecast
            return fit_currency_derived_forecast(
                currency_candles, horizon_bars=horizon, timeframe=timeframe,
                cancel_event=cancel_events["CURRENCY_DERIVED"],
            )
        runners["CURRENCY_DERIVED"] = currency_runner

    def execute(model_id, runner):
        started_at = datetime.now(timezone.utc)
        execution_started_at[model_id] = started_at
        clock = perf_counter()
        try:
            result = runner(prices, horizon_bars)
            if not isinstance(result, dict):
                raise TypeError("model_runner_must_return_a_distribution_dictionary")
        except Exception as exc:
            result = {"status": "unavailable", "reason": str(exc)[:240], "diagnostics": {}}
        completed_at = datetime.now(timezone.utc)
        if not isinstance(result.get("diagnostics"), dict):
            result["diagnostics"] = {}
        result["diagnostics"].update({
            "aire_runtime_ms": round((perf_counter() - clock) * 1000.0, 3),
            "aire_started_at_utc": started_at.isoformat(),
            "aire_completed_at_utc": completed_at.isoformat(),
            "focus_compute_profile": focus_profile,
        })
        return model_id, result

    try:
        timeout_seconds = max(0.05, float(os.getenv("AIRE_MODEL_TIMEOUT_SECONDS", "300")))
    except (TypeError, ValueError):
        timeout_seconds = 180.0
    results = {}
    execution_started_at = {}
    submitted_at = {name: datetime.now(timezone.utc) for name in runners}
    # Warm native numerical libraries on this thread before concurrent fits.
    # This avoids first-import races between SciPy/Statsmodels worker threads.
    _warm_arena_model_dependencies()
    # All five standalone candidates are independently compute-bounded. Start
    # them together: serial queueing caused macro/currency models to be marked
    # timed out before they had a fair execution window.
    pool = ThreadPoolExecutor(
        max_workers=min(5, max(1, len(runners))),
        thread_name_prefix="eurusd-model",
    )
    futures = {pool.submit(execute, name, runner): name for name, runner in runners.items()}
    done, pending = wait(futures, timeout=timeout_seconds)
    for future in done:
        model_id, result = future.result()
        results[model_id] = result
    for future in pending:
        model_id = futures[future]
        if model_id in cancel_events:
            cancel_events[model_id].set()
        future.cancel()
        now = datetime.now(timezone.utc)
        started_at = execution_started_at.get(model_id)
        started = started_at is not None
        results[model_id] = {
            "status": "unavailable",
            "reason": (
                f"model_execution_timeout_after_{timeout_seconds:g}_seconds"
                if started else "model_not_started_before_cycle_timeout"
            ),
            "diagnostics": {
                "aire_runtime_ms": max(0.0, (now - started_at).total_seconds() * 1000.0) if started else 0.0,
                "aire_started_at_utc": started_at.isoformat() if started else None,
                "aire_submitted_at_utc": submitted_at[model_id].isoformat(),
                "aire_completed_at_utc": now.isoformat(),
                "execution_started": started,
                "execution_timed_out": True,
                "execution_cancel_requested": True,
                "focus_compute_profile": focus_profile,
            },
        }
    pool.shutdown(wait=False, cancel_futures=True)
    return {model_id: results[model_id] for model_id in runners}
