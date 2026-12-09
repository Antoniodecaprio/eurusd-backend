"""Accuracy-first 72h EUR/USD forecasting challenger.

All validation is chronological and purged by the target horizon. The module
keeps unconditional direction separate from significant-move direction, uses
EWMA as the mandatory volatility benchmark, and only promotes candidates when
out-of-sample gates are met. Training is offline; inference loads a versioned
joblib artifact and does not refit models.
"""
from __future__ import annotations

import json
import logging
import os
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t
from scipy.integrate import trapezoid
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

LOG = logging.getLogger(__name__)
EPS = 1e-8
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
FEATURES = (
    "ret_1h", "ret_6h", "ret_24h", "ret_72h",
    "rv_24h", "rv_72h", "vol_of_vol", "gk_rv_24h",
    "hour_sin", "hour_cos", "session_asia", "session_london",
    "session_new_york", "dxy_ret_1h", "dxy_available",
    "regime_high_vol_probability",
)


def _finite(a):
    return np.asarray(a, dtype=float)


def build_features(ohlc: pd.DataFrame) -> pd.DataFrame:
    """Build causal H1 features. Optional context columns are accepted if present."""
    required = {"Open", "High", "Low", "Close"}
    if not required.issubset(ohlc.columns):
        raise ValueError(f"OHLC input must contain {sorted(required)}")
    x = ohlc.copy().sort_index()
    close = pd.to_numeric(x["Close"], errors="coerce").where(lambda s: s > 0)
    logret = np.log(close).diff()
    x["ret_1h"] = logret
    x["ret_6h"] = logret.rolling(6, min_periods=6).sum()
    x["ret_24h"] = logret.rolling(24, min_periods=24).sum()
    x["ret_72h"] = logret.rolling(72, min_periods=72).sum()
    x["rv_24h"] = logret.pow(2).rolling(24, min_periods=24).sum().pow(0.5)
    x["rv_72h"] = logret.pow(2).rolling(72, min_periods=72).sum().pow(0.5)
    x["vol_of_vol"] = x["rv_24h"].rolling(72, min_periods=48).std()
    # Garman-Klass range estimator; requires valid OHLC, not close-only proxies.
    hl = np.log(x["High"] / x["Low"])
    co = np.log(x["Close"] / x["Open"])
    gk_var = 0.5 * hl.pow(2) - (2.0 * np.log(2.0) - 1.0) * co.pow(2)
    x["gk_rv_24h"] = gk_var.clip(lower=0).rolling(24, min_periods=24).sum().pow(0.5)
    idx = pd.DatetimeIndex(pd.to_datetime(x.index, utc=True))
    hour = idx.hour.to_numpy()
    x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    x["session_asia"] = ((hour >= 0) & (hour < 8)).astype(float)
    x["session_london"] = ((hour >= 7) & (hour < 16)).astype(float)
    x["session_new_york"] = ((hour >= 12) & (hour < 21)).astype(float)
    # Context is optional. Missing context is represented explicitly by zero plus
    # availability columns rather than silently fabricating market information.
    if "Close_DXY" in x:
        # Prefer aligned closes and calculate log returns consistently with EUR/USD.
        dxy_close = pd.to_numeric(x["Close_DXY"], errors="coerce").where(lambda v: v > 0)
        dxy_returns = np.log(dxy_close).diff()
        inferred_available = dxy_returns.notna().astype(float)
    elif "dxy_ret_1h" in x:
        dxy_returns = pd.to_numeric(x["dxy_ret_1h"], errors="coerce")
        inferred_available = dxy_returns.notna().astype(float)
    else:
        dxy_returns = pd.Series(np.nan, index=x.index, dtype=float)
        inferred_available = pd.Series(0.0, index=x.index, dtype=float)
    if "dxy_available" in x:
        explicit_available = pd.to_numeric(x["dxy_available"], errors="coerce").fillna(0.0)
        x["dxy_available"] = explicit_available.clip(0.0, 1.0) * inferred_available
    else:
        x["dxy_available"] = inferred_available
    x["dxy_ret_1h"] = dxy_returns.where(x["dxy_available"] > 0, 0.0).fillna(0.0)
    # Fast causal volatility-state proxy used as a generic feature. It is not
    # represented as a Markov-switching probability. The separate Markov model
    # is exposed as a current-state diagnostic only (see markov_regime_state).
    vol = x["rv_24h"]
    rolling_q = vol.rolling(24 * 30, min_periods=24 * 7).quantile(0.70)
    x["regime_high_vol_probability"] = (vol > rolling_q).astype(float)
    x.loc[rolling_q.isna(), "regime_high_vol_probability"] = 0.5
    return x



def _propagate_markov_regime_probability(transition, filtered):
    """Propagate a filtered state posterior using statsmodels' column-stochastic matrix."""
    matrix = np.asarray(transition, dtype=float)
    posterior = np.asarray(filtered, dtype=float).reshape(-1)
    if (matrix.shape != (2, 2) or posterior.shape != (2,)
            or not np.isfinite(matrix).all() or not np.isfinite(posterior).all()
            or np.any(matrix < 0) or np.any(posterior < 0)
            or not np.allclose(matrix.sum(axis=0), 1.0, atol=1e-4)
            or posterior.sum() <= 0):
        raise ValueError("Invalid Markov transition matrix or filtered posterior.")
    posterior = posterior / posterior.sum()
    return matrix @ posterior




def _normal_absolute_tail_probability(threshold, means, variances):
    """P(|X| > threshold) for a Gaussian mixture with supplied state weights."""
    threshold = float(threshold)
    means = np.asarray(means, dtype=float).reshape(-1)
    variances = np.asarray(variances, dtype=float).reshape(-1)
    if (not np.isfinite(threshold) or threshold <= 0 or len(means) != len(variances)
            or not np.isfinite(means).all() or not np.isfinite(variances).all()
            or np.any(variances <= 0)):
        raise ValueError("Invalid Gaussian-mixture tail parameters.")
    upper = norm.sf((threshold - means) / np.sqrt(variances))
    lower = norm.cdf((-threshold - means) / np.sqrt(variances))
    return np.clip(upper + lower, 0.0, 1.0)




def _extract_markov_state_parameters(fit):
    """Read regime-specific means and variances across statsmodels result wrappers."""
    names = list(fit.model.param_names)
    values = np.asarray(fit.params, dtype=float).reshape(-1)
    if len(names) != len(values):
        raise ValueError("Markov parameter names and values are misaligned.")
    params = dict(zip(names, values))
    means, variances = [], []
    for state in range(2):
        mean_key = f"const[{state}]"
        variance_key = f"sigma2[{state}]"
        if variance_key not in params:
            raise ValueError(f"Missing Markov variance parameter: {variance_key}")
        means.append(float(params.get(mean_key, params.get("const", 0.0))))
        variances.append(float(params[variance_key]))
    if not np.isfinite(means).all() or not np.isfinite(variances).all() or np.any(np.asarray(variances) <= 0):
        raise ValueError("Markov state parameters are invalid.")
    return means, variances



def markov_regime_state(returns: pd.Series, absolute_return_threshold: float | None = None) -> dict:
    """Estimate the current high-volatility regime with a filtered 2-state model.

    This is a current-origin diagnostic, not a historical training feature.
    Parameters are estimated only from the supplied history available now;
    filtered probabilities are used, never smoothed probabilities.
    """
    r = pd.Series(returns).dropna().astype(float)
    r = r.tail(24 * 365 * 3)
    if len(r) < 24 * 30:
        return {"status": "insufficient_history", "high_vol_probability": None}
    try:
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
        model = MarkovRegression(r * 10000.0, k_regimes=2, trend="c",
                                 switching_variance=True)
        fit = model.fit(disp=False, maxiter=100, search_reps=0)
        probabilities = np.asarray(fit.filtered_marginal_probabilities)
        mean_params, variance_params = _extract_markov_state_parameters(fit)
        if probabilities.ndim != 2 or probabilities.shape[1] != 2:
            return {"status": "model_output_unavailable", "high_vol_probability": None}
        high_state = int(np.argmax(variance_params))
        transition_raw = np.asarray(fit.regime_transition, dtype=float)
        if transition_raw.ndim == 3:
            transition = transition_raw[:, :, -1]
        elif transition_raw.ndim == 2:
            transition = transition_raw
        else:
            return {"status": "transition_output_unavailable", "high_vol_probability": None}
        filtered = np.asarray(probabilities[-1], dtype=float)
        # statsmodels parameterizes P(next=i | current=j), so columns sum to one.
        next_probability = _propagate_markov_regime_probability(transition, filtered)
        return {
            "status": "available",
            "high_vol_probability": float(np.clip(probabilities[-1, high_state], 0.0, 1.0)),
            "next_period_high_vol_probability": float(
                np.clip(next_probability[high_state], 0.0, 1.0)
            ),
            "next_period_exceedance_probability": (
                float(np.dot(
                    next_probability,
                    _normal_absolute_tail_probability(
                        float(absolute_return_threshold) * 10000.0,
                        mean_params,
                        variance_params,
                    ),
                ))
                if absolute_return_threshold is not None
                and float(absolute_return_threshold) > 0 else None
            ),
            "transition_matrix": transition.tolist(),
            "high_state_index": int(high_state),
            "filtered_state_probabilities": np.asarray(probabilities[-1], dtype=float).tolist(),
            "state_means": mean_params,
            "state_variances": variance_params,
            "observations": int(len(r)),
            "method": "two_state_markov_regression_filtered_probability",
        }
    except Exception as exc:
        LOG.info("Markov regime diagnostic unavailable: %s", exc)
        return {"status": "fit_failed", "high_vol_probability": None}



def hmm_regime_state(returns: pd.Series, max_iter: int = 60,
                     absolute_return_threshold: float | None = None) -> dict:
    """Fit a two-state Gaussian HMM to log absolute returns and return filtered state.

    The observation is log(|r|), robustly standardized and clipped. Baum-Welch
    estimates emissions/transitions; the final probability is forward-filtered
    only. This is a diagnostic, not a trade gate or a supervised feature.
    """
    r = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    r = r.tail(24 * 365 * 3)
    if len(r) < 24 * 30:
        return {"status": "insufficient_history", "high_vol_probability": None}
    obs = np.log(np.maximum(np.abs(r.to_numpy()), 1e-10))
    center = float(np.median(obs))
    scale = float(1.4826 * np.median(np.abs(obs - center)))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.std(obs))
    if not np.isfinite(scale) or scale < 1e-6:
        return {"status": "degenerate_observations", "high_vol_probability": None}
    z = np.clip((obs - center) / scale, -8.0, 8.0)
    n = len(z)
    means = np.array([np.quantile(z, 0.30), np.quantile(z, 0.80)], dtype=float)
    variances = np.full(2, max(float(np.var(z)) * 0.5, 0.10))
    transition = np.array([[0.97, 0.03], [0.03, 0.97]], dtype=float)
    initial = np.array([0.5, 0.5], dtype=float)
    tiny = 1e-12

    def emissions():
        v = np.maximum(variances, 1e-3)
        return -0.5 * (np.log(2.0 * np.pi * v)[None, :]
                       + (z[:, None] - means[None, :]) ** 2 / v[None, :])

    try:
        previous_ll = -np.inf
        for _ in range(max(1, min(int(max_iter), 100))):
            log_emit = emissions()
            log_a = np.log(np.maximum(transition, tiny))
            log_alpha = np.empty((n, 2), dtype=float)
            log_alpha[0] = np.log(np.maximum(initial, tiny)) + log_emit[0]
            for i in range(1, n):
                log_alpha[i] = log_emit[i] + logsumexp(
                    log_alpha[i - 1][:, None] + log_a, axis=0
                )
            log_likelihood = float(logsumexp(log_alpha[-1]))
            log_beta = np.zeros((n, 2), dtype=float)
            for i in range(n - 2, -1, -1):
                log_beta[i] = logsumexp(
                    log_a + log_emit[i + 1][None, :] + log_beta[i + 1][None, :],
                    axis=1
                )
            log_gamma = log_alpha + log_beta
            log_gamma -= logsumexp(log_gamma, axis=1)[:, None]
            gamma = np.exp(log_gamma)
            xi_sum = np.zeros((2, 2), dtype=float)
            for i in range(n - 1):
                log_xi = (log_alpha[i][:, None] + log_a
                          + log_emit[i + 1][None, :] + log_beta[i + 1][None, :]
                          - log_likelihood)
                xi_sum += np.exp(log_xi)
            initial = np.maximum(gamma[0], tiny)
            initial /= initial.sum()
            transition = xi_sum / np.maximum(xi_sum.sum(axis=1, keepdims=True), tiny)
            weights = np.maximum(gamma.sum(axis=0), tiny)
            means = (gamma * z[:, None]).sum(axis=0) / weights
            variances = (gamma * (z[:, None] - means[None, :]) ** 2).sum(axis=0) / weights
            variances = np.maximum(variances, 1e-3)
            if abs(log_likelihood - previous_ll) < 1e-5:
                break
            previous_ll = log_likelihood

        # Re-filter with final parameters; no smoothed probability is exposed.
        log_emit = emissions()
        log_a = np.log(np.maximum(transition, tiny))
        log_alpha = np.empty((n, 2), dtype=float)
        log_alpha[0] = np.log(np.maximum(initial, tiny)) + log_emit[0]
        for i in range(1, n):
            log_alpha[i] = log_emit[i] + logsumexp(
                log_alpha[i - 1][:, None] + log_a, axis=0
            )
        filtered = np.exp(log_alpha[-1] - logsumexp(log_alpha[-1]))
        high_state = int(np.argmax(means))
        # One-step-ahead state probability: filtered posterior at t propagated
        # through the row-stochastic transition matrix to t+1.
        next_state_probability = filtered @ transition
        return {
            "status": "available",
            "high_vol_probability": float(np.clip(filtered[high_state], 0.0, 1.0)),
            "next_period_high_vol_probability": float(
                np.clip(next_state_probability[high_state], 0.0, 1.0)
            ),
            "next_period_exceedance_probability": (
                float(np.clip(np.sum(
                    next_state_probability * norm.sf(
                        (np.log(float(absolute_return_threshold)) - center - scale * means)
                        / (scale * np.sqrt(np.maximum(variances, 1e-6)))
                    )
                ), 0.0, 1.0))
                if absolute_return_threshold is not None
                and float(absolute_return_threshold) > 0 else None
            ),
            "state_means_standardized_log_abs_return": means.tolist(),
            "high_state_index": int(high_state),
            "filtered_state_probabilities": filtered.tolist(),
            "state_variances": variances.tolist(),
            "transition_matrix": transition.tolist(),
            "high_state_persistence": float(np.clip(transition[high_state, high_state], 0.0, 1.0)),
            "observations": int(n),
            "method": "two_state_gaussian_hmm_baum_welch_forward_filter",
        }
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
        LOG.info("HMM regime diagnostic unavailable: %s", exc)
        return {"status": "fit_failed", "high_vol_probability": None}



def ewma_variance(returns, lam: float = 0.94) -> float:
    r = _finite(returns)
    r = r[np.isfinite(r)]
    if len(r) < 20:
        raise ValueError("At least 20 finite returns are required for EWMA volatility.")
    warmup = min(50, len(r))
    var = float(np.var(r[:warmup], ddof=1))
    for value in r[warmup:]:
        var = lam * var + (1.0 - lam) * float(value * value)
    return max(var, EPS)


def _har_variance_forecast(returns: pd.Series, horizon: int = 72) -> float:
    """HAR-RV forecast from daily RV lags; uses only history available at origin."""
    r2 = returns.pow(2)
    daily = r2.resample("1D").sum().dropna()
    # Exclude the current UTC day: its realized variance is incomplete and
    # must not leak into the HAR daily lag features.
    if len(r2.index):
        current_day = pd.Timestamp(r2.index[-1]).normalize()
        daily = daily.loc[daily.index < current_day]
    if len(daily) < 30:
        return float(r2.tail(24 * 30).mean() * horizon)
    frame = pd.DataFrame({
        "rv_1": daily.shift(1),
        "rv_5": daily.rolling(5).mean().shift(1),
        "rv_22": daily.rolling(22).mean().shift(1),
        "target": daily,
    }).dropna()
    if len(frame) < 20:
        return float(r2.tail(24 * 30).mean() * horizon)
    model = LinearRegression(positive=True)
    model.fit(frame[["rv_1", "rv_5", "rv_22"]], frame["target"])
    latest = pd.DataFrame([{
        "rv_1": daily.iloc[-1],
        "rv_5": daily.tail(5).mean(),
        "rv_22": daily.tail(22).mean(),
    }])
    daily_var = max(float(model.predict(latest)[0]), EPS)
    return daily_var * max(1.0, horizon / 24.0)


def volatility_candidates(returns: pd.Series, horizon: int = 72) -> dict:
    """EWMA, HAR-RV, and optional Student-t GARCH/GJR-GARCH variance forecasts."""
    r = returns.dropna().astype(float)
    forecasts = {"ewma": ewma_variance(r.to_numpy()) * horizon,
                 "har_rv": _har_variance_forecast(r, horizon)}
    try:
        from arch import arch_model
        # Keep repeated offline walk-forward fits bounded. The EWMA/HAR
        # benchmarks still use the full available history; GARCH estimation
        # uses a rolling three-year window to avoid quadratic training time.
        garch_returns = r.tail(24 * 365 * 3)
        scaled = garch_returns * 10000.0
        for name, o in (("garch_t", 0), ("gjr_garch_t", 1)):
            model = arch_model(scaled, mean="Zero", vol="GARCH", p=1, o=o, q=1,
                               dist="t", rescale=False)
            fitted = model.fit(disp="off", show_warning=False, options={"maxiter": 150})
            fc = fitted.forecast(horizon=horizon, reindex=False)
            forecasts[name] = max(float(fc.variance.iloc[-1].sum()) / 1e8, EPS)
    except Exception as exc:
        LOG.info("ARCH volatility candidates unavailable; EWMA/HAR remain active: %s", exc)
    return {k: float(max(v, EPS)) for k, v in forecasts.items() if np.isfinite(v)}


def purged_walk_forward_splits(frame: pd.DataFrame, horizon: int = 72,
                               n_splits: int = 3, min_train: int = 500,
                               min_test: int = 100):
    """Expanding folds; every training label must mature before the test origin."""
    if len(frame) < min_train + horizon + min_test:
        return []
    first = min_train + horizon
    available = len(frame) - first
    count = min(n_splits, available // min_test)
    if count < 1:
        return []
    block = available // count
    folds = []
    ends = pd.to_datetime(frame["target_end_time"], utc=True)
    for i in range(count):
        left = first + i * block
        right = len(frame) if i == count - 1 else first + (i + 1) * block
        test = frame.iloc[left:right].copy()
        train = frame.iloc[:left].copy()
        train = train.loc[ends.iloc[:left] < test.index[0]]
        if len(train) >= min_train and len(test) >= min_test and train["direction"].nunique() == 2:
            folds.append((train, test))
    return folds


def _fit_quantiles(x, y):
    models = {}
    for q in QUANTILES:
        model = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=100, learning_rate=0.04,
            max_leaf_nodes=7, min_samples_leaf=25, l2_regularization=5.0,
            random_state=2026,
        )
        model.fit(x, y)
        models[str(q)] = model
    return models


def _quantile_predict(models, x):
    # Enforce a non-crossing predictive distribution before calibration/use.
    return np.sort(np.column_stack([models[str(q)].predict(x) for q in QUANTILES]), axis=1)


def _conformal_adjustment(actual, predicted, coverage, lower_index=0, upper_index=-1):
    # Symmetric CQR score; finite-sample higher quantile, time-ordered calibration block.
    # Indices allow separate central-50% (q25/q75) and central-90% (q05/q95)
    # intervals to receive their own calibration adjustment.
    lo, hi = predicted[:, lower_index], predicted[:, upper_index]
    scores = np.maximum(lo - actual, actual - hi)
    scores = np.sort(scores[np.isfinite(scores)])
    if len(scores) < 30:
        return 0.0
    rank = min(len(scores) - 1, int(np.ceil((len(scores) + 1) * coverage)) - 1)
    return float(scores[rank])


def _fit_direction_models(x, y):
    logistic = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.15, max_iter=1000))
    tree = HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.035, max_leaf_nodes=7,
        min_samples_leaf=25, l2_regularization=5.0, random_state=2027,
    )
    logistic.fit(x, y)
    tree.fit(x, y)
    return logistic, tree


def _prob(model, x):
    p = np.asarray(model.predict_proba(x), dtype=float)
    classes = list(model.classes_) if hasattr(model, "classes_") else [0, 1]
    if 1 not in classes:
        return np.full(len(x), EPS)
    return np.clip(p[:, classes.index(1)], EPS, 1.0 - EPS)


def _distribution_p_up(q):
    # Piecewise-linear CDF interpolation around zero; tails are not extrapolated
    # into false certainty when zero lies outside the central quantile range.
    probs = np.asarray(QUANTILES, dtype=float)
    out = []
    for row in q:
        order = np.argsort(row)
        vals, ps = row[order], probs[order]
        if vals[0] >= 0:
            # All fitted quantiles are above zero: P(return > 0) is high.
            # Do not extrapolate a tail probability beyond observed quantiles.
            out.append(0.95)
        elif vals[-1] <= 0:
            # All fitted quantiles are below zero: P(return > 0) is low.
            out.append(0.05)
        else:
            out.append(float(np.interp(0.0, vals, ps)))
    return np.clip(np.asarray(out), 0.05, 0.95)


def _fit_blend_weights(y, prediction_matrix, regularization=0.02, step=0.05):
    """Fit non-negative simplex weights on a chronological calibration block.

    A small quadratic penalty toward equal weights reduces calibration-block
    overfit. The held-out test block is never used to choose weights.
    """
    y = np.asarray(y, dtype=int)
    matrix = np.asarray(prediction_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != len(y) or matrix.shape[1] < 2:
        raise ValueError("Prediction matrix must be n_samples by n_models.")
    if not np.isfinite(matrix).all():
        raise ValueError("Blend predictions must be finite.")
    n_models = matrix.shape[1]
    equal = np.full(n_models, 1.0 / n_models)
    best_weights, best_score = equal, float("inf")
    units = int(round(1.0 / step))
    if abs(units * step - 1.0) > 1e-9:
        raise ValueError("Blend grid step must divide 1 exactly.")
    # Enumerate simplex grid; for three models at 0.05 this is 231 candidates.
    def visit(prefix, remaining, depth):
        nonlocal best_weights, best_score
        if depth == n_models - 1:
            weights = np.asarray(prefix + [remaining * step], dtype=float)
            p = np.clip(matrix @ weights, EPS, 1.0 - EPS)
            score = brier_score_loss(y, p) + regularization * float(np.sum((weights - equal) ** 2))
            if score < best_score:
                best_score, best_weights = score, weights
            return
        for value in range(remaining + 1):
            visit(prefix + [value * step], remaining - value, depth + 1)
    visit([], units, 0)
    return best_weights.astype(float)


def _best_shrinkage(y, p, base_rate):
    # Choose lambda on a separate chronological calibration block; regularized
    # toward zero so small calibration samples cannot create an exaggerated edge.
    grid = np.linspace(0.0, 1.0, 21)
    scores = []
    for lam in grid:
        candidate = np.clip(base_rate + lam * (p - base_rate), EPS, 1 - EPS)
        scores.append(brier_score_loss(y, candidate) + 0.002 * lam * lam)
    return float(grid[int(np.argmin(scores))])


def _brier_skill(y, p, base):
    model = float(brier_score_loss(y, p))
    baseline_probabilities = (
        np.full(len(y), float(base), dtype=float)
        if np.isscalar(base) else np.asarray(base, dtype=float)
    )
    if len(baseline_probabilities) != len(y):
        raise ValueError("Baseline probability vector must match evaluation labels.")
    baseline = float(brier_score_loss(y, np.clip(baseline_probabilities, EPS, 1.0 - EPS)))
    return model, baseline, float(1.0 - model / baseline) if baseline > 0 else None


def _pinball(y, qhat, q):
    e = np.asarray(y) - np.asarray(qhat)
    return float(np.mean(np.maximum(q * e, (q - 1.0) * e)))

def _moving_block_brier_skill(y, probabilities, baseline_probabilities,
                               block_length=72, n_bootstrap=2000, seed=20261202,
                               segments=None):
    """Paired moving-block bootstrap without joining separate test folds.

    Blocks preserve serial dependence within each chronological test segment.
    Segment boundaries are never crossed; this avoids inventing adjacency
    between folds when a fold was skipped or the evaluation windows are gapped.
    """
    if segments is None:
        segments = [(y, probabilities, baseline_probabilities)]
    normalized = []
    for seg_y, seg_p, seg_base in segments:
        seg_y = np.asarray(seg_y, dtype=int)
        seg_p = np.clip(np.asarray(seg_p, dtype=float), EPS, 1.0 - EPS)
        seg_base = np.clip(np.asarray(seg_base, dtype=float), EPS, 1.0 - EPS)
        if len(seg_y) != len(seg_p) or len(seg_y) != len(seg_base):
            raise ValueError("Each bootstrap segment must have aligned labels and probabilities.")
        if len(seg_y):
            normalized.append((seg_y, seg_p, seg_base))
    n = sum(len(a[0]) for a in normalized)
    if not normalized or any(len(a[0]) < block_length for a in normalized):
        return {
            "lower_95": None, "upper_95": None, "probability_positive_skill": None,
            "mean_skill": None, "sample_count": n, "block_length": block_length,
            "segment_count": len(normalized),
            "status": "insufficient_samples_for_segmented_overlapping_horizon_bootstrap",
        }
    rng = np.random.default_rng(seed)
    skills = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        ys, ps, bases = [], [], []
        for seg_y, seg_p, seg_base in normalized:
            n_seg = len(seg_y)
            starts = np.arange(0, n_seg - block_length + 1)
            n_blocks = int(np.ceil(n_seg / block_length))
            chosen = rng.choice(starts, size=n_blocks, replace=True)
            idx = np.concatenate([
                np.arange(start, start + block_length) for start in chosen
            ])[:n_seg]
            ys.append(seg_y[idx]); ps.append(seg_p[idx]); bases.append(seg_base[idx])
        yb, pb, bb = np.concatenate(ys), np.concatenate(ps), np.concatenate(bases)
        model_loss = brier_score_loss(yb, pb)
        baseline_loss = brier_score_loss(yb, bb)
        skills[i] = (baseline_loss - model_loss) / max(baseline_loss, EPS)
    return {
        "lower_95": float(np.quantile(skills, 0.025)),
        "upper_95": float(np.quantile(skills, 0.975)),
        "probability_positive_skill": float(np.mean(skills > 0)),
        "mean_skill": float(np.mean(skills)),
        "sample_count": n, "block_length": int(block_length),
        "segment_count": len(normalized),
        "bootstrap_replicates": int(n_bootstrap),
        "status": "ok",
    }



def _moving_block_quantile_skill(actual, candidate_quantiles, baseline_quantiles,
                                  block_length=72, n_bootstrap=2000, seed=20261203):
    """Paired moving-block bootstrap for mean pinball skill vs a fixed benchmark."""
    y = np.asarray(actual, dtype=float).reshape(-1)
    candidate = np.asarray(candidate_quantiles, dtype=float)
    baseline = np.asarray(baseline_quantiles, dtype=float)
    if (candidate.shape != baseline.shape or candidate.ndim != 2
            or candidate.shape[0] != len(y)
            or candidate.shape[1] != len(QUANTILES)):
        raise ValueError("Quantile predictions must align with targets and the quantile grid.")
    if not (np.isfinite(y).all() and np.isfinite(candidate).all()
            and np.isfinite(baseline).all()):
        raise ValueError("Quantile bootstrap inputs must be finite.")
    if len(y) < block_length:
        return {
            "status": "insufficient_samples_for_overlapping_horizon_bootstrap",
            "sample_count": int(len(y)), "block_length": int(block_length),
            "lower_95": None, "upper_95": None,
            "probability_positive_skill": None, "mean_skill": None,
        }
    def mean_pinball(target, prediction):
        losses = [
            _pinball(target, prediction[:, i], q)
            for i, q in enumerate(QUANTILES)
        ]
        return float(np.mean(losses))
    candidate_loss = mean_pinball(y, candidate)
    baseline_loss = mean_pinball(y, baseline)
    point_skill = (baseline_loss - candidate_loss) / max(baseline_loss, EPS)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, len(y) - block_length + 1)
    n_blocks = int(np.ceil(len(y) / block_length))
    skills = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([
            np.arange(start, start + block_length) for start in chosen
        ])[:len(y)]
        base_loss = mean_pinball(y[idx], baseline[idx])
        model_loss = mean_pinball(y[idx], candidate[idx])
        skills[i] = (base_loss - model_loss) / max(base_loss, EPS)
    per_quantile = {}
    for i, q in enumerate(QUANTILES):
        candidate_q_loss = _pinball(y, candidate[:, i], q)
        baseline_q_loss = _pinball(y, baseline[:, i], q)
        per_quantile[str(q)] = {
            "candidate_pinball": candidate_q_loss,
            "normal_baseline_pinball": baseline_q_loss,
            "skill": (
                float(1.0 - candidate_q_loss / baseline_q_loss)
                if baseline_q_loss > 0 else None
            ),
        }
    return {
        "status": "ok", "sample_count": int(len(y)),
        "block_length": int(block_length), "bootstrap_replicates": int(n_bootstrap),
        "candidate_mean_pinball": candidate_loss,
        "normal_baseline_mean_pinball": baseline_loss,
        "per_quantile": per_quantile,
        "candidate_crps": _quantile_crps(y, candidate),
        "normal_baseline_crps": _quantile_crps(y, baseline),
        "skill": float(point_skill),
        "lower_95": float(np.quantile(skills, 0.025)),
        "upper_95": float(np.quantile(skills, 0.975)),
        "probability_positive_skill": float(np.mean(skills > 0.0)),
        "mean_skill": float(np.mean(skills)),
    }


def _qlike_loss_vector(realized, forecast):
    """Per-observation canonical QLIKE loss for positive realized/forecast variance."""
    r = np.maximum(np.asarray(realized, dtype=float), EPS)
    f = np.maximum(np.asarray(forecast, dtype=float), EPS)
    if r.shape != f.shape:
        raise ValueError("Realized and forecast variance arrays must have identical shapes.")
    ratio = r / f
    return ratio - np.log(ratio) - 1.0


def _qlike(realized, forecast):
    """Mean canonical QLIKE loss for positive realized and forecast variance."""
    losses = _qlike_loss_vector(realized, forecast)
    return float(np.mean(losses))


def _quantile_crps(y, quantile_predictions):
    """Approximate CRPS by integrating pinball loss over the fitted quantile grid."""
    y = np.asarray(y, dtype=float)
    qhat = np.asarray(quantile_predictions, dtype=float)
    losses = np.column_stack([
        np.maximum(q * (y - qhat[:, i]), (q - 1.0) * (y - qhat[:, i]))
        for i, q in enumerate(QUANTILES)
    ])
    return float(2.0 * trapezoid(losses, x=np.asarray(QUANTILES), axis=1).mean())


def _reliability_bins(y, p, bins=10):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.any():
            rows.append({
                "lower": float(edges[i]), "upper": float(edges[i + 1]),
                "mean_probability": float(p[mask].mean()),
                "observed_frequency": float(y[mask].mean()),
                "count": int(mask.sum()),
            })
    return rows


def _pit_histogram(actual, quantile_predictions, bins=10):
    """Approximate PIT by monotone interpolation on the predicted quantile grid."""
    qgrid = np.asarray(QUANTILES, dtype=float)
    actual = np.asarray(actual, dtype=float)
    preds = np.sort(np.asarray(quantile_predictions, dtype=float), axis=1)
    pit = []
    for value, row in zip(actual, preds):
        unique_values, first = np.unique(row, return_index=True)
        unique_q = qgrid[first]
        if len(unique_values) < 2:
            pit.append(float(np.mean(qgrid)))
        else:
            pit.append(float(np.clip(np.interp(value, unique_values, unique_q,
                                               left=0.0, right=1.0), 0.0, 1.0)))
    counts, edges = np.histogram(pit, bins=bins, range=(0.0, 1.0))
    return {"edges": edges.tolist(), "counts": counts.tolist(), "sample_count": len(pit)}


def _dm_test(loss_a, loss_b, max_lag=71):
    """Newey-West Diebold-Mariano test; positive statistic favours candidate B."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < max(100, 2 * (max_lag + 1)):
        return {"statistic": None, "p_value": None, "n": n, "status": "insufficient_sample"}
    mean = float(d.mean())
    centered = d - mean
    lrv = float(np.dot(centered, centered) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        lrv += 2.0 * weight * float(np.dot(centered[lag:], centered[:-lag]) / n)
    if lrv <= 0:
        return {"statistic": None, "p_value": None, "n": n, "status": "nonpositive_long_run_variance"}
    stat = mean / np.sqrt(lrv / n)
    return {"statistic": float(stat), "p_value": float(2 * norm.sf(abs(stat))),
            "n": n, "status": "ok", "positive_favours_candidate": True}


def _supervised(ohlc, horizon=72, neutral_vol_fraction=0.10):
    # Keep feature and target rows aligned even if a caller supplies unsorted bars.
    ohlc = ohlc.sort_index().copy()
    x = build_features(ohlc)
    close = pd.to_numeric(ohlc["Close"], errors="coerce")
    logret = np.log(close).diff()
    future = np.log(close.shift(-horizon) / close)
    # Expected horizon volatility uses only returns available at the forecast origin.
    sigma = x["rv_24h"].clip(lower=1e-6) * np.sqrt(horizon / 24.0)
    x["target_return"] = future
    x["target_sigma"] = sigma
    x["scaled_return"] = future / sigma
    x["direction"] = np.where(future.notna(), (future > 0).astype(float), np.nan)
    # Missing future returns (the final horizon rows) must remain unlabelled;
    # NaN > threshold is False in NumPy and would otherwise become a fake zero.
    significant = future.notna() & sigma.notna() & (future.abs() > neutral_vol_fraction * sigma)
    x["significant_direction"] = np.where(
        significant, (future > 0).astype(float), np.nan
    )
    # At origin t, sum exactly the next horizon returns: r[t+1] ... r[t+h].
    future_r2 = logret.pow(2).shift(-1)
    x["realized_future_variance"] = (
        future_r2.iloc[::-1].rolling(horizon, min_periods=horizon).sum().iloc[::-1]
    )
    x["target_end_time"] = pd.Series(x.index, index=x.index).shift(-horizon)
    return x.replace([np.inf, -np.inf], np.nan)


def _three_way_calibration_blocks(cal: pd.DataFrame, horizon: int = 72,
                                   min_block: int = 30):
    """Chronological blend/conformal/shrinkage blocks with horizon embargoes.

    Label windows in adjacent blocks must have matured before the next block
    starts. A row-count embargo is applied, then target_end_time is checked as
    a second safeguard for missing/irregular H1 timestamps.
    """
    if horizon < 1 or min_block < 1:
        raise ValueError("horizon and min_block must be positive.")
    usable = len(cal) - 2 * horizon
    block_size = usable // 3
    if block_size < min_block:
        raise ValueError(
            f"Need at least {3 * min_block + 2 * horizon} calibration rows "
            "for three blocks with non-overlapping target horizons."
        )
    b1 = cal.iloc[:block_size].copy()
    c_start = block_size + horizon
    c_end = c_start + block_size
    b2 = cal.iloc[c_start:c_end].copy()
    s_start = c_end + horizon
    b3 = cal.iloc[s_start:].copy()
    if len(b2) < min_block or len(b3) < min_block:
        raise ValueError("Embargoed calibration blocks are too small.")
    if "target_end_time" in cal.columns:
        b1 = b1.loc[pd.to_datetime(b1["target_end_time"], utc=True) <
                    pd.to_datetime(b2.index[0], utc=True)]
        b2 = b2.loc[pd.to_datetime(b2["target_end_time"], utc=True) <
                    pd.to_datetime(b3.index[0], utc=True)]
    if min(len(b1), len(b2), len(b3)) < min_block:
        raise ValueError("Maturity checks leave an undersized calibration block.")
    return b1, b2, b3



def _is_non_overlapping_origin(position: int, last_position: int | None, horizon: int) -> bool:
    """Whether a forward realized-variance target is disjoint from the last one."""
    if horizon < 1 or position < 0 or (last_position is not None and last_position < 0):
        raise ValueError("Origin positions and horizon are invalid.")
    return last_position is None or position - last_position >= horizon



def _regime_stability_report(records, min_samples: int = 30) -> dict:
    """Score OOS direction probabilities by causal origin-time regime buckets."""
    if min_samples < 1:
        raise ValueError("min_samples must be positive.")
    groups = {
        "low_volatility": lambda row: row["volatility_state"] < 0.5,
        "high_volatility": lambda row: row["volatility_state"] > 0.5,
        "unclassified_volatility": lambda row: row["volatility_state"] == 0.5,
        "range_or_weak_trend": lambda row: row["trend_strength"] is not None and row["trend_strength"] < 0.5,
        "stronger_trend": lambda row: row["trend_strength"] is not None and row["trend_strength"] >= 0.5,
    }
    result = {"minimum_sample_count": int(min_samples), "label_method": {
        "volatility": "causal_rolling_30_day_70th_percentile_proxy_at_forecast_origin; exactly_0.5_is_unclassified",
        "trend": "abs_trailing_72h_log_return_divided_by_trailing_72h_realized_volatility; threshold=0.5",
    }, "groups": {}}
    for name, predicate in groups.items():
        selected = [row for row in records if predicate(row)]
        n = len(selected)
        item = {"sample_count": int(n), "status": "scored" if n >= min_samples else "insufficient_sample"}
        if n:
            y = np.asarray([row["actual"] for row in selected], dtype=int)
            p = np.clip(np.asarray([row["probability"] for row in selected], dtype=float), EPS, 1.0-EPS)
            prior = np.clip(np.asarray([row["baseline"] for row in selected], dtype=float), EPS, 1.0-EPS)
            model_brier = float(np.mean((p-y)**2))
            baseline_brier = float(np.mean((prior-y)**2))
            item.update({
                "event_rate_up": float(np.mean(y)),
                "brier_score": model_brier,
                "baseline_brier_score": baseline_brier,
                "brier_skill_score": float((baseline_brier-model_brier)/max(baseline_brier, EPS)),
                "mean_probability_up": float(np.mean(p)),
            })
        else:
            item.update({"brier_score": None, "baseline_brier_score": None,
                         "brier_skill_score": None, "mean_probability_up": None})
        result["groups"][name] = item
    scored = [v for v in result["groups"].values() if v["status"] == "scored"]
    result["status"] = "available" if scored else "insufficient_regime_samples"
    result["interpretation"] = "Descriptive OOS stability diagnostic only; regime slices do not alter model weights or promotion gates."
    return result


def _causal_shock_threshold(absolute_returns: pd.Series, lookback_hours: int = 24 * 30,
                           min_periods: int = 24 * 7, quantile: float = 0.99) -> pd.Series:
    """Prior-history absolute-return quantile, aligned to each forecast origin.

    The shift(1) is essential: the threshold at t uses bars strictly before t.
    The current completed return at t may then be compared with that threshold.
    """
    if lookback_hours < 1 or min_periods < 1 or min_periods > lookback_hours:
        raise ValueError("Invalid shock-threshold rolling-window configuration.")
    if not 0.0 < quantile < 1.0:
        raise ValueError("Shock quantile must be strictly between zero and one.")
    values = pd.to_numeric(pd.Series(absolute_returns), errors="coerce").abs()
    values = values.replace([np.inf, -np.inf], np.nan)
    return values.shift(1).rolling(
        lookback_hours, min_periods=min_periods
    ).quantile(quantile)


def _shock_stability_report(records, min_samples: int = 30) -> dict:
    """Compare OOS forecasts made at causally identified shock and non-shock origins."""
    if min_samples < 1:
        raise ValueError("min_samples must be positive.")
    groups = {
        "shock_origin": [row for row in records if row.get("shock_origin") is True],
        "non_shock_origin": [row for row in records if row.get("shock_origin") is False],
    }
    result = {
        "minimum_sample_count": int(min_samples),
        "shock_definition": "completed_origin_H1_absolute_log_return_exceeds_prior_30_day_99th_percentile; threshold_shifted_one_bar_to_exclude_current_and_future_data",
        "forecast_target": "next_72_completed_H1_bars_from_forecast_origin",
        "groups": {},
    }
    for name, selected in groups.items():
        n = len(selected)
        item = {"sample_count": int(n),
                "status": "scored" if n >= min_samples else "insufficient_sample"}
        if n:
            y = np.asarray([row["actual"] for row in selected], dtype=int)
            p = np.clip(np.asarray([row["probability"] for row in selected], dtype=float), EPS, 1.0-EPS)
            prior = np.clip(np.asarray([row["baseline"] for row in selected], dtype=float), EPS, 1.0-EPS)
            model_brier = float(np.mean((p-y)**2))
            baseline_brier = float(np.mean((prior-y)**2))
            item.update({
                "event_rate_up": float(np.mean(y)),
                "mean_probability_up": float(np.mean(p)),
                "brier_score": model_brier,
                "baseline_brier_score": baseline_brier,
                "brier_skill_score": float((baseline_brier-model_brier)/max(baseline_brier, EPS)),
                "log_loss": float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))),
            })
        else:
            item.update({"event_rate_up": None, "mean_probability_up": None,
                         "brier_score": None, "baseline_brier_score": None,
                         "brier_skill_score": None, "log_loss": None})
        result["groups"][name] = item
    result["status"] = (
        "available" if any(v["status"] == "scored" for v in result["groups"].values())
        else "insufficient_shock_samples"
    )
    result["interpretation"] = (
        "Descriptive conditional OOS diagnostics only. Shock classification is known at the forecast origin; "
        "it does not use the future 72-hour target and does not alter model fitting, weights, or promotion gates."
    )
    return result



def _shock_sensitivity_report(ohlc: pd.DataFrame, records, min_samples: int = 30) -> dict:
    """Repeat conditional OOS scoring across predeclared causal shock definitions."""
    if min_samples < 1:
        raise ValueError("min_samples must be positive.")
    ordered = ohlc.sort_index()
    close = pd.to_numeric(ordered["Close"], errors="coerce")
    absolute_returns = np.log(close).diff().abs()
    lookbacks_days = (7, 30, 60)
    quantiles = (0.95, 0.975, 0.99)
    reports = {}
    for days in lookbacks_days:
        lookback_hours = days * 24
        min_periods = min(7 * 24, lookback_hours)
        for quantile in quantiles:
            thresholds = _causal_shock_threshold(
                absolute_returns, lookback_hours=lookback_hours,
                min_periods=min_periods, quantile=quantile,
            )
            classified = []
            for row in records:
                ts = pd.Timestamp(row["timestamp"])
                threshold = thresholds.get(ts, np.nan)
                move = absolute_returns.get(ts, np.nan)
                is_shock = (
                    bool(move > threshold)
                    if np.isfinite(move) and np.isfinite(threshold) else None
                )
                classified.append({**row, "shock_origin": is_shock})
            key = f"{days}d_q{quantile:g}"
            report = _shock_stability_report(classified, min_samples=min_samples)
            report["lookback_days"] = int(days)
            report["quantile"] = float(quantile)
            report["threshold_method"] = "rolling_quantile_of_absolute_H1_log_returns_shifted_one_bar"
            reports[key] = report
    scored = [
        item for item in reports.values()
        if item["groups"]["shock_origin"]["status"] == "scored"
    ]
    return {
        "status": "available" if scored else "insufficient_shock_samples",
        "definitions_tested": int(len(reports)),
        "lookback_days": list(lookbacks_days),
        "quantiles": list(quantiles),
        "minimum_sample_count": int(min_samples),
        "definitions": reports,
        "interpretation": (
            "Sensitivity analysis across predeclared thresholds; all classifications use only completed "
            "origin-time returns and strictly prior rolling history. Results are descriptive, not a "
            "threshold-selection exercise or promotion gate."
        ),
    }


def _temporal_stability_report(records, windows: int = 4, min_samples: int = 30) -> dict:
    """Measure chronological OOS score drift without refitting or reordering predictions."""
    if windows < 2 or min_samples < 1:
        raise ValueError("windows must be >= 2 and min_samples must be positive.")
    ordered = sorted(records, key=lambda row: pd.Timestamp(row["timestamp"]))
    if not ordered:
        return {"status": "insufficient_temporal_samples", "windows": [],
                "minimum_sample_count": int(min_samples)}
    chunks = [chunk for chunk in np.array_split(np.arange(len(ordered)), min(windows, len(ordered))) if len(chunk)]
    reports = []
    for index, positions in enumerate(chunks):
        selected = [ordered[int(position)] for position in positions]
        y = np.asarray([row["actual"] for row in selected], dtype=int)
        p = np.clip(np.asarray([row["probability"] for row in selected], dtype=float), EPS, 1.0-EPS)
        prior = np.clip(np.asarray([row["baseline"] for row in selected], dtype=float), EPS, 1.0-EPS)
        model_brier = float(np.mean((p-y)**2))
        base_brier = float(np.mean((prior-y)**2))
        model_logloss = float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
        reports.append({
            "window": int(index+1), "sample_count": int(len(selected)),
            "start": str(ordered[int(positions[0])]["timestamp"]),
            "end": str(ordered[int(positions[-1])]["timestamp"]),
            "status": "scored" if len(selected) >= min_samples else "insufficient_sample",
            "event_rate_up": float(np.mean(y)),
            "mean_probability_up": float(np.mean(p)),
            "brier_score": model_brier,
            "baseline_brier_score": base_brier,
            "brier_skill_score": float((base_brier-model_brier)/max(base_brier, EPS)),
            "log_loss": model_logloss,
        })
    eligible = [item for item in reports if item["status"] == "scored"]
    drift = None
    if len(eligible) >= 2:
        first, last = eligible[0], eligible[-1]
        drift = {
            "first_to_last_brier_change": float(last["brier_score"]-first["brier_score"]),
            "first_to_last_brier_skill_change": float(last["brier_skill_score"]-first["brier_skill_score"]),
            "score_deteriorated": bool(last["brier_score"] > first["brier_score"]),
            "skill_deteriorated": bool(last["brier_skill_score"] < first["brier_skill_score"]),
            "interpretation": "Descriptive endpoint comparison; not a statistical change-point test.",
        }
    return {
        "status": "available" if eligible else "insufficient_temporal_samples",
        "window_count": int(len(reports)), "minimum_sample_count": int(min_samples),
        "windows": reports, "first_to_last_drift": drift,
        "interpretation": "Chronological OOS score monitoring only; windows do not alter fitting, weights, or promotion gates.",
    }


def evaluate_accuracy_engine(ohlc: pd.DataFrame, horizon: int = 72,
                             n_splits: int = 3) -> dict:
    """Purged OOS evaluation. No fitted object or score is reused across folds."""
    data = _supervised(ohlc, horizon=horizon).dropna(
        subset=list(FEATURES) + ["target_return", "target_sigma", "direction",
                                "realized_future_variance", "target_end_time"]
    )
    folds = purged_walk_forward_splits(data, horizon=horizon, n_splits=n_splits)
    if len(folds) < 2:
        raise ValueError("Not enough matured H1 history for at least two purged folds.")
    ys, ps, bases, qys, qpreds = [], [], [], [], []
    bootstrap_segments = []
    volatility_realized = {name: {} for name in ("ewma", "har_rv", "garch_t", "gjr_garch_t")}
    volatility_forecasts = {name: {} for name in volatility_realized}
    fold_results = []
    stability_records = []
    origin_log_returns = np.log(pd.to_numeric(ohlc.sort_index()["Close"], errors="coerce")).diff()
    origin_abs_returns = origin_log_returns.abs()
    shock_thresholds = _causal_shock_threshold(origin_abs_returns)
    # Keep volatility-target origins non-overlapping and limit expensive GARCH
    # fits for short horizons. A minimum 24-observation spacing is used for the
    # volatility tournament; the direction model still scores every test origin.
    data_positions = pd.Series(np.arange(len(data)), index=data.index)
    last_volatility_origin_position = None
    for train, test in folds:
        fold_vol_realized = {name: {} for name in volatility_realized}
        fold_vol_forecasts = {name: {} for name in volatility_forecasts}
        # Volatility benchmarks are evaluated independently of direction-model
        # calibration. A skipped direction fold must not erase valid variance
        # forecast origins from the volatility tournament.
        for ts in test.index:
            origin_position = int(data_positions.loc[ts])
            if _is_non_overlapping_origin(
                origin_position, last_volatility_origin_position, max(horizon, 24)
            ):
                history = ohlc.loc[:ts, "Close"].astype(float)
                r = np.log(history).diff().dropna()
                candidates = volatility_candidates(r, horizon=horizon)
                realized = float(data.loc[ts, "realized_future_variance"])
                for name, forecast in candidates.items():
                    volatility_realized[name][ts] = realized
                    volatility_forecasts[name][ts] = forecast
                    fold_vol_realized[name][ts] = realized
                    fold_vol_forecasts[name][ts] = forecast
                last_volatility_origin_position = origin_position
        split = max(50, int(len(train) * 0.80))
        fit, cal = train.iloc[:split].copy(), train.iloc[split:].copy()
        # Purge fit rows whose 72h outcome would not yet be known at the
        # first calibration origin. The calibration block is never in-sample.
        fit = fit.loc[pd.to_datetime(fit["target_end_time"], utc=True) < cal.index[0]]
        if len(fit) < 100 or fit["direction"].nunique() < 2:
            continue
        try:
            blend_cal, conformal_cal, shrink_cal = _three_way_calibration_blocks(
                cal, horizon=horizon, min_block=30
            )
        except ValueError:
            continue
        features = list(FEATURES)
        qmodels = _fit_quantiles(fit[features], fit["scaled_return"])
        qconformal = _quantile_predict(qmodels, conformal_cal[features])
        qadj90 = max(0.0, _conformal_adjustment(
            conformal_cal["scaled_return"].to_numpy(), qconformal, 0.90
        ))
        direction_models = _fit_direction_models(fit[features], fit["direction"].astype(int))
        sig_fit = fit.dropna(subset=["significant_direction"])
        sig_models = (_fit_direction_models(sig_fit[features], sig_fit["significant_direction"].astype(int))
                      if len(sig_fit) >= 100 and sig_fit["significant_direction"].nunique() == 2 else None)
        blend_components = np.column_stack([
            _distribution_p_up(_quantile_predict(qmodels, blend_cal[features])),
            _prob(direction_models[0], blend_cal[features]),
            _prob(direction_models[1], blend_cal[features]),
        ])
        blend_weights = _fit_blend_weights(
            blend_cal["direction"].astype(int).to_numpy(), blend_components
        )
        shrink_components = np.column_stack([
            _distribution_p_up(_quantile_predict(qmodels, shrink_cal[features])),
            _prob(direction_models[0], shrink_cal[features]),
            _prob(direction_models[1], shrink_cal[features]),
        ])
        p_shrink_cal = shrink_components @ blend_weights
        base = float(shrink_cal["direction"].mean())
        shrink = _best_shrinkage(
            shrink_cal["direction"].astype(int).to_numpy(), p_shrink_cal, base
        )
        qtest = _quantile_predict(qmodels, test[features])
        pdist = _distribution_p_up(qtest)
        test_components = np.column_stack([
            pdist, _prob(direction_models[0], test[features]),
            _prob(direction_models[1], test[features]),
        ])
        ptest = test_components @ blend_weights
        ptest = np.clip(base + shrink * (ptest - base), EPS, 1 - EPS)
        # Regime labels are formed from features known at each forecast origin.
        # The trailing volatility proxy is causal; trend strength uses only the
        # trailing 72 completed returns. No future outcome enters the buckets.
        trend_strength = (test["ret_72h"].abs() / test["rv_72h"].clip(lower=EPS)).replace(
            [np.inf, -np.inf], np.nan
        )
        for ts, actual, probability, prior, vol_state, trend_value in zip(
            test.index, test["direction"].astype(int).to_numpy(), ptest,
            np.full(len(test), base, dtype=float),
            test["regime_high_vol_probability"].to_numpy(),
            trend_strength.to_numpy(),
        ):
            threshold = shock_thresholds.get(ts, np.nan)
            current_abs_return = origin_abs_returns.get(ts, np.nan)
            shock_known = bool(
                np.isfinite(threshold) and np.isfinite(current_abs_return)
                and current_abs_return > threshold
            ) if np.isfinite(threshold) and np.isfinite(current_abs_return) else None
            stability_records.append({
                "timestamp": str(ts), "actual": int(actual),
                "probability": float(probability), "baseline": float(prior),
                "volatility_state": float(vol_state),
                "trend_strength": float(trend_value) if np.isfinite(trend_value) else None,
                "shock_origin": shock_known,
                "shock_threshold_abs_return": float(threshold) if np.isfinite(threshold) else None,
                "origin_abs_return": float(current_abs_return) if np.isfinite(current_abs_return) else None,
            })
        sig_test = test.dropna(subset=["significant_direction"])
        sig_blend_cal = blend_cal.dropna(subset=["significant_direction"])
        sig_shrink_cal = shrink_cal.dropna(subset=["significant_direction"])
        if (sig_models is not None and len(sig_blend_cal) >= 30
                and len(sig_shrink_cal) >= 30 and len(sig_test)
                and sig_blend_cal["significant_direction"].nunique() == 2
                and sig_shrink_cal["significant_direction"].nunique() == 2
                and sig_test["significant_direction"].nunique() == 2):
            sig_blend_components = np.column_stack([
                _prob(sig_models[0], sig_blend_cal[features]),
                _prob(sig_models[1], sig_blend_cal[features]),
            ])
            sig_blend_weights = _fit_blend_weights(
                sig_blend_cal["significant_direction"].astype(int).to_numpy(),
                sig_blend_components,
            )
            sig_shrink_components = np.column_stack([
                _prob(sig_models[0], sig_shrink_cal[features]),
                _prob(sig_models[1], sig_shrink_cal[features]),
            ])
            psig_cal = sig_shrink_components @ sig_blend_weights
            sig_base = float(sig_shrink_cal["significant_direction"].mean())
            sig_lambda = _best_shrinkage(
                sig_shrink_cal["significant_direction"].astype(int).to_numpy(), psig_cal, sig_base
            )
            sig_test_components = np.column_stack([
                _prob(sig_models[0], sig_test[features]),
                _prob(sig_models[1], sig_test[features]),
            ])
            psig = sig_test_components @ sig_blend_weights
            psig = np.clip(sig_base + sig_lambda * (psig - sig_base), EPS, 1 - EPS)
            sig_brier = float(brier_score_loss(sig_test["significant_direction"].astype(int), psig))
        else:
            sig_base, sig_brier, sig_lambda, sig_blend_weights = None, None, None, None
        ytest = test["direction"].astype(int).to_numpy()
        model_bs, base_bs, bss = _brier_skill(ytest, ptest, base)
        # Volatility forecast candidates are evaluated at each test origin.
        # Volatility candidates are sampled once per 72 H1 bars so their
        # three-day realized-variance targets do not overlap. All origins causal.
        fold_paired_qlike = {}
        ewma_fold_origins = set(fold_vol_realized["ewma"])
        for vol_name in fold_vol_realized:
            if vol_name == "ewma":
                continue
            paired_fold_origins = sorted(ewma_fold_origins & set(fold_vol_realized[vol_name]))
            if paired_fold_origins:
                fold_paired_qlike[vol_name] = {
                    "ewma": _qlike(
                        [fold_vol_realized["ewma"][ts] for ts in paired_fold_origins],
                        [fold_vol_forecasts["ewma"][ts] for ts in paired_fold_origins],
                    ),
                    "candidate": _qlike(
                        [fold_vol_realized[vol_name][ts] for ts in paired_fold_origins],
                        [fold_vol_forecasts[vol_name][ts] for ts in paired_fold_origins],
                    ),
                    "sample_count": len(paired_fold_origins),
                }
        pinballs = {str(q): _pinball(test["scaled_return"], qtest[:, i], q)
                    for i, q in enumerate(QUANTILES)}
        normal_baseline = np.column_stack([norm.ppf(q) * np.ones(len(test)) for q in QUANTILES])
        normal_pinballs = {str(q): _pinball(test["scaled_return"], normal_baseline[:, i], q)
                           for i, q in enumerate(QUANTILES)}
        coverage90 = float(np.mean((test["scaled_return"].to_numpy() >= qtest[:, 0] - qadj90)
                                   & (test["scaled_return"].to_numpy() <= qtest[:, -1] + qadj90)))
        ys.extend(ytest.tolist()); ps.extend(ptest.tolist())
        fold_baseline = np.full(len(ytest), base, dtype=float)
        bases.extend(fold_baseline.tolist())
        bootstrap_segments.append((ytest, ptest, fold_baseline))
        qys.extend(test["scaled_return"].tolist())
        qpreds.extend(qtest.tolist())
        fold_results.append({
            "sample_count": len(test), "brier_score": model_bs,
            "baseline_brier_score": base_bs, "brier_skill_score": bss,
            "pinball_loss": pinballs, "normal_baseline_pinball_loss": normal_pinballs,
            "crps": _quantile_crps(test["scaled_return"].to_numpy(), qtest),
            "coverage_90": coverage90,
            "volatility_qlike": {
                "ewma": _qlike(
                    [fold_vol_realized["ewma"][ts] for ts in sorted(fold_vol_realized["ewma"])],
                    [fold_vol_forecasts["ewma"][ts] for ts in sorted(fold_vol_forecasts["ewma"])],
                ) if fold_vol_realized["ewma"] else None,
            },
            "volatility_paired_qlike": fold_paired_qlike,
            "shrinkage_lambda": shrink,
            "blend_weights": blend_weights.tolist(),
            "significant_move_blend_weights": (
                sig_blend_weights.tolist() if sig_blend_weights is not None else None
            ),
            "significant_move_sample_count": int(len(sig_test)),
            "significant_move_brier_score": sig_brier,
            "significant_move_base_rate": sig_base,
            "significant_move_shrinkage_lambda": sig_lambda,
        })
    if len(fold_results) < 2:
        raise ValueError("At least two valid calibration/test folds are required.")
    y, p = np.asarray(ys), np.asarray(ps)
    # Preserve the fold-specific past-only prevalence baseline for each test
    # observation; a pooled single prior would subtly change the benchmark.
    pooled_base = np.asarray(bases, dtype=float)
    bs, bbs, bss = _brier_skill(y, p, pooled_base)
    direction_uncertainty = _moving_block_brier_skill(
        y, p, pooled_base, block_length=horizon, n_bootstrap=2000,
        segments=bootstrap_segments,
    )
    # Pair each challenger against EWMA on identical forecast origins.
    paired_volatility = {}
    volatility_dm = {}
    fold_volatility_wins = {}
    for name in volatility_realized:
        if name == "ewma":
            continue
        paired = sorted(set(volatility_realized["ewma"]) & set(volatility_realized[name]))
        if not paired:
            continue
        realized = np.asarray([volatility_realized[name][ts] for ts in paired], dtype=float)
        candidate = np.asarray([volatility_forecasts[name][ts] for ts in paired], dtype=float)
        ewma_realized = np.asarray([volatility_realized["ewma"][ts] for ts in paired], dtype=float)
        ewma_forecast = np.asarray([volatility_forecasts["ewma"][ts] for ts in paired], dtype=float)
        paired_volatility[name] = {
            "candidate_qlike": _qlike(realized, candidate),
            "ewma_qlike_same_origins": _qlike(ewma_realized, ewma_forecast),
            "sample_count": len(paired),
        }
        candidate_loss = _qlike_loss_vector(realized, candidate)
        ewma_loss = _qlike_loss_vector(ewma_realized, ewma_forecast)
        # Use the exact same per-observation QLIKE loss as the headline score.
        # Origins are sampled every horizon bars, so target windows do not
        # overlap; a zero-lag DM comparison avoids inventing serial independence.
        volatility_dm[name] = _dm_test(ewma_loss, candidate_loss, max_lag=0)
        wins = 0
        evaluated = 0
        for fold in fold_results:
            scores = fold.get("volatility_paired_qlike", {}).get(name)
            if scores is not None:
                evaluated += 1
                wins += int(scores["candidate"] < scores["ewma"])
        fold_volatility_wins[name] = {
            "wins": wins, "evaluated_folds": evaluated,
            "wins_majority": bool(evaluated > 0 and wins > evaluated / 2),
        }
    ewma_origins = sorted(volatility_realized["ewma"])
    ewma_score = _qlike(
        [volatility_realized["ewma"][ts] for ts in ewma_origins],
        [volatility_forecasts["ewma"][ts] for ts in ewma_origins],
    ) if ewma_origins else None
    candidate_names = list(paired_volatility)
    best_volatility = (
        max(candidate_names, key=lambda name:
            paired_volatility[name]["ewma_qlike_same_origins"] - paired_volatility[name]["candidate_qlike"])
        if candidate_names else "ewma" if ewma_score is not None else None
    )
    candidate_vol_beats_ewma = bool(
        best_volatility and best_volatility != "ewma"
        and paired_volatility[best_volatility]["candidate_qlike"]
        < paired_volatility[best_volatility]["ewma_qlike_same_origins"]
        and fold_volatility_wins.get(best_volatility, {}).get("wins_majority", False)
    )
    candidate_pinball = {
        str(q): _pinball(np.asarray(qys), np.asarray(qpreds)[:, i], q)
        for i, q in enumerate(QUANTILES)
    }
    normal_pinball = {
        str(q): _pinball(np.asarray(qys), norm.ppf(q) * np.ones(len(qys)), q)
        for q in QUANTILES
    }
    aggregate_pinball_better = float(np.mean(list(candidate_pinball.values()))) < float(np.mean(list(normal_pinball.values())))
    regime_stability = _regime_stability_report(stability_records)
    temporal_stability = _temporal_stability_report(stability_records)
    shock_stability = _shock_stability_report(stability_records)
    shock_sensitivity = _shock_sensitivity_report(ohlc, stability_records)
    return {
        "status": "evaluated", "horizon_hours": int(horizon),
        "regime_stability": regime_stability,
        "temporal_stability": temporal_stability,
        "shock_stability": shock_stability,
        "shock_sensitivity": shock_sensitivity,
        "sample_count": int(len(y)), "fold_count": len(fold_results),
        "brier_score": bs, "baseline_brier_score": bbs,
        "brier_skill_score": bss,
        "direction_bss_uncertainty": direction_uncertainty,
        "pinball_loss": candidate_pinball,
        "normal_baseline_pinball_loss": normal_pinball,
        "quantile_pinball_beats_normal": bool(aggregate_pinball_better),
        "crps": _quantile_crps(np.asarray(qys), np.asarray(qpreds)),
        "reliability": _reliability_bins(y, p),
        "pit_histogram": _pit_histogram(np.asarray(qys), np.asarray(qpreds)),
        "coverage_90": float(np.mean([
            f["coverage_90"] for f in fold_results
        ])),
        "volatility_qlike": {"ewma_full_origins": ewma_score},
        "volatility_paired_comparisons": paired_volatility,
        "volatility_fold_wins": fold_volatility_wins,
        "volatility_dm_tests_vs_ewma": volatility_dm,
        "best_volatility_candidate": best_volatility,
        "volatility_beats_ewma": bool(
            candidate_vol_beats_ewma
        ),
        "folds": fold_results,
        "promotion_gates": {
            "direction_bss_nonnegative": bool(bss is not None and bss >= 0),
            "coverage_90_87_to_93": bool(0.87 <= np.mean([f["coverage_90"] for f in fold_results]) <= 0.93),
            "volatility_baseline_recorded": bool(ewma_score is not None),
            "volatility_candidate_beats_ewma": candidate_vol_beats_ewma,
            "volatility_candidate_has_dm_evidence": bool(
                best_volatility in volatility_dm
                and volatility_dm[best_volatility].get("statistic") is not None
                and volatility_dm[best_volatility]["statistic"] > 0
                and volatility_dm[best_volatility].get("p_value") is not None
                and volatility_dm[best_volatility]["p_value"] < 0.10
            ),
            "direction_bss_confidence_positive": bool(
                direction_uncertainty.get("lower_95") is not None
                and direction_uncertainty["lower_95"] > 0
                and direction_uncertainty.get("probability_positive_skill", 0) >= 0.95
            ),
            "quantile_pinball_beats_normal": bool(aggregate_pinball_better),
            "promote_direction": bool(
                bss is not None and bss >= 0
                and direction_uncertainty.get("lower_95") is not None
                and direction_uncertainty["lower_95"] > 0
                and direction_uncertainty.get("probability_positive_skill", 0) >= 0.95
            ),
        },
        "validation_method": f"expanding_purged_walk_forward_with_{int(horizon)}h_embargo_and_inner_calibration",
    }





def _student_t_absolute_tail_probability(threshold, variance, degrees_freedom):
    """Two-sided event probability for a unit-variance standardized Student-t."""
    threshold, variance, degrees_freedom = map(float, (threshold, variance, degrees_freedom))
    if (not np.isfinite(threshold) or threshold <= 0 or not np.isfinite(variance)
            or variance <= 0 or not np.isfinite(degrees_freedom) or degrees_freedom <= 2):
        raise ValueError("Invalid Student-t tail parameters.")
    scale = np.sqrt(variance) * np.sqrt((degrees_freedom - 2.0) / degrees_freedom)
    return float(np.clip(2.0 * student_t.sf(threshold / scale, df=degrees_freedom), 0.0, 1.0))



def _garch_next_hour_exceedance_probability(
    returns: pd.Series, absolute_return_threshold: float, asymmetry: int = 0
):
    """Student-t GARCH/GJR probability for the next H1 absolute-return event."""
    if asymmetry not in (0, 1):
        raise ValueError("asymmetry must be 0 (GARCH) or 1 (GJR-GARCH).")
    r = pd.Series(returns).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    r = r.tail(24 * 365 * 3)
    if len(r) < 24 * 30 or absolute_return_threshold <= 0:
        return None
    try:
        from arch import arch_model
        fitted = arch_model(
            r * 10000.0, mean="Zero", vol="GARCH", p=1, o=asymmetry, q=1,
            dist="t", rescale=False,
        ).fit(disp="off", show_warning=False, options={"maxiter": 150})
        variance = float(fitted.forecast(horizon=1, reindex=False).variance.iloc[-1, 0])
        degrees_freedom = float(fitted.params.get("nu", np.nan))
        if not np.isfinite(variance) or variance <= 0 or not np.isfinite(degrees_freedom) or degrees_freedom <= 2:
            return None
        # arch's Student-t innovations are standardized to unit variance.
        return _student_t_absolute_tail_probability(
            float(absolute_return_threshold) * 10000.0,
            variance, degrees_freedom,
        )
    except Exception as exc:
        LOG.info("Student-t GARCH event probability unavailable: %s", exc)
        return None


def evaluate_regime_challengers(
    ohlc: pd.DataFrame,
    step_hours: int = 24,
    max_origins: int = 24,
    min_history: int = 24 * 30,
    event_quantile: float = 0.80,
    history_hours: int = 24 * 365,
) -> dict:
    """Chronological next-H1 volatility-event tournament.

    Every probability is generated using only history available at its origin.
    Markov/HMM are compared with an origin-known empirical base rate, Gaussian
    EWMA, Student-t GARCH and Student-t GJR-GARCH. This is separate from the
    72-hour EUR/USD direction forecast.
    """
    if step_hours < 1 or max_origins < 1 or min_history < 100 or history_hours < min_history:
        raise ValueError("step_hours/max_origins/min_history/history_hours are invalid.")
    if not 0.5 < event_quantile < 1.0:
        raise ValueError("event_quantile must be between 0.5 and 1.0.")
    if "Close" not in ohlc:
        raise ValueError("OHLC input must contain Close.")
    close = pd.to_numeric(ohlc.sort_index()["Close"], errors="coerce")
    returns = np.log(close).diff().replace([np.inf, -np.inf], np.nan).dropna()
    first_origin = max(min_history, 24 * 30)
    origins = list(range(first_origin, len(returns) - 1, step_hours))
    origins = origins[-max_origins:]
    names = ("markov", "hmm", "ewma_normal", "garch_t", "gjr_garch_t")
    rows = {name: [] for name in names}
    rows["empirical_base_rate"] = []
    skipped = {name: 0 for name in names}
    for end in origins:
        # Fixed rolling estimation window bounds repeated latent-state fits.
        history = returns.iloc[max(0, end - history_hours):end]
        threshold = float(history.abs().quantile(event_quantile))
        if not np.isfinite(threshold) or threshold <= 0:
            for name in names:
                skipped[name] += 1
            continue
        actual = int(abs(float(returns.iloc[end])) > threshold)
        base_probability = float(np.mean(history.abs().to_numpy() > threshold))
        rows["empirical_base_rate"].append((actual, base_probability, base_probability, int(end)))

        ewma_var_bps = ewma_variance(history.to_numpy()) * 1e8
        ewma_probability = float(_normal_absolute_tail_probability(
            threshold * 10000.0, [0.0], [ewma_var_bps]
        )[0])
        rows["ewma_normal"].append((actual, ewma_probability, base_probability, int(end)))

        for name, asymmetry in (("garch_t", 0), ("gjr_garch_t", 1)):
            probability = _garch_next_hour_exceedance_probability(
                history, threshold, asymmetry=asymmetry
            )
            if probability is None or not np.isfinite(probability):
                skipped[name] += 1
            else:
                rows[name].append((actual, float(probability), base_probability, int(end)))

        markov = markov_regime_state(history, absolute_return_threshold=threshold)
        if markov.get("status") == "available" and markov.get("next_period_exceedance_probability") is not None:
            rows["markov"].append((actual, markov["next_period_exceedance_probability"], base_probability, int(end)))
        else:
            skipped["markov"] += 1
        hmm = hmm_regime_state(history, absolute_return_threshold=threshold)
        if hmm.get("status") == "available" and hmm.get("next_period_exceedance_probability") is not None:
            rows["hmm"].append((actual, hmm["next_period_exceedance_probability"], base_probability, int(end)))
        else:
            skipped["hmm"] += 1

    def score(items, paired_baseline=False):
        if not items:
            return {"status": "no_valid_predictions", "sample_count": 0}
        y = np.asarray([item[0] for item in items], dtype=int)
        p = np.clip(np.asarray([item[1] for item in items], dtype=float), EPS, 1.0 - EPS)
        if paired_baseline:
            baseline_p = np.clip(np.asarray([item[2] for item in items], dtype=float), EPS, 1.0 - EPS)
        else:
            baseline_p = p
        model_brier = float(brier_score_loss(y, p))
        baseline_brier = float(brier_score_loss(y, baseline_p))
        model_logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        baseline_logloss = float(-np.mean(y * np.log(baseline_p) + (1-y) * np.log(1-baseline_p)))
        return {
            "status": "scored",
            "sample_count": int(len(y)),
            "event_rate": float(np.mean(y)),
            "brier": model_brier,
            "baseline_brier": baseline_brier,
            "brier_skill": float((baseline_brier-model_brier) / max(baseline_brier, EPS)),
            "log_loss": model_logloss,
            "baseline_log_loss": baseline_logloss,
            "log_loss_skill": float((baseline_logloss-model_logloss) / max(baseline_logloss, EPS)),
            "reliability_bins": _reliability_bins(y, p),
            "baseline_probability_mean": float(np.mean(baseline_p)),
            "baseline_method": "origin_specific_rolling_empirical_event_rate" if paired_baseline else "self_reference",
        }

    # Pairwise model comparisons use only forecast origins where both
    # candidates produced a probability. This prevents a failed fit from
    # changing the evaluation sample and creating misleading score differences.
    pairwise = {}
    for left_index, left_name in enumerate(names):
        left_map = {item[3]: item for item in rows[left_name]}
        for right_name in names[left_index + 1:]:
            right_map = {item[3]: item for item in rows[right_name]}
            common_origins = sorted(set(left_map) & set(right_map))
            if not common_origins:
                pairwise[f"{left_name}_vs_{right_name}"] = {
                    "status": "no_common_origins", "sample_count": 0
                }
                continue
            left_score = score([left_map[key] for key in common_origins], paired_baseline=True)
            right_score = score([right_map[key] for key in common_origins], paired_baseline=True)
            pairwise[f"{left_name}_vs_{right_name}"] = {
                "status": "paired",
                "sample_count": int(len(common_origins)),
                left_name: left_score,
                right_name: right_score,
                "brier_difference_left_minus_right": float(left_score["brier"] - right_score["brier"]),
                "log_loss_difference_left_minus_right": float(left_score["log_loss"] - right_score["log_loss"]),
            }

    return {
        "status": "available" if rows["empirical_base_rate"] else "insufficient_history",
        "target": "next_H1_absolute_return_exceeds_trailing_quantile",
        "event_quantile": float(event_quantile),
        "step_hours": int(step_hours),
        "history_hours": int(history_hours),
        "forecast_origins": int(len(origins)),
        "skipped": skipped,
        "models": {
            name: score(rows[name], paired_baseline=True)
            for name in names
        } | {
            "empirical_base_rate": score(rows["empirical_base_rate"])
        },
        "pairwise_common_origin_comparisons": pairwise,
        "interpretation": (
            "This scores next-hour volatility-event probabilities, not 72-hour "
            "direction. Compare all candidates on identical forecast origins; "
            "do not promote any model from a small exploratory sample."
        ),
    }



def _training_data_manifest(ohlc: pd.DataFrame, source_metadata: dict | None = None) -> dict:
    """Fingerprint the exact H1 bars used for training and preserve source claims."""
    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(ohlc.columns):
        raise ValueError("Training manifest requires complete OHLC columns.")
    ordered = ohlc.sort_index()[required].apply(pd.to_numeric, errors="coerce")
    if ordered.empty or ordered.isna().any().any():
        raise ValueError("Training history contains empty or non-numeric OHLC values.")
    if ordered.index.has_duplicates or not ordered.index.is_monotonic_increasing:
        raise ValueError("Training history index must be unique and chronological.")
    if (ordered <= 0).any().any():
        raise ValueError("Training OHLC values must be positive.")
    if (ordered["High"] < ordered[["Open", "Close", "Low"]].max(axis=1)).any():
        raise ValueError("Training history contains High below Open/Close/Low.")
    if (ordered["Low"] > ordered[["Open", "Close", "High"]].min(axis=1)).any():
        raise ValueError("Training history contains Low above Open/Close/High.")
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(ordered, index=True).to_numpy().tobytes()
    ).hexdigest()
    metadata = source_metadata or {}
    index = pd.to_datetime(ordered.index, utc=True)
    return {
        "timeframe": "H1",
        "rows": int(len(ordered)),
        "start_utc": index[0].isoformat(),
        "end_utc": index[-1].isoformat(),
        "ohlc_sha256": digest,
        "source_label": str(metadata.get("source_label", "unspecified")),
        "source_endpoint": metadata.get("source_endpoint"),
        "source_symbol": metadata.get("symbol"),
        "source_timeframe": metadata.get("timeframe", "H1"),
        "provenance_note": str(metadata.get("provenance_note", "")),
        "independence_verified": bool(metadata.get("independence_verified", False)),
        "acquisition_csv_sha256": metadata.get("csv_sha256"),
        "acquisition_manifest_sha256": metadata.get("manifest_sha256"),
        "independence_policy": (
            "Source independence is unverified unless explicitly attested; "
            "do not count BiQuote as independent historical confirmation when its upstream lineage is unknown."
        ),
    }



def _artifact_destination(output_path: str, promotion_passed: bool) -> str:
    """Keep rejected research artifacts away from the configured live artifact path."""
    if promotion_passed:
        return output_path
    root, extension = os.path.splitext(output_path)
    return f"{root}.rejected{extension}" if extension else output_path + ".rejected"



def _chronological_development_holdout(data: pd.DataFrame, horizon: int = 72,
                                      holdout_fraction: float = 0.20,
                                      min_holdout: int = 100):
    """Create a sealed final chronological holdout with label-maturity purges."""
    if horizon < 1 or not 0.05 <= holdout_fraction <= 0.40 or min_holdout < 1:
        raise ValueError("Invalid final holdout configuration.")
    if not isinstance(data.index, pd.DatetimeIndex) or not data.index.is_monotonic_increasing:
        raise ValueError("Holdout data must have a chronological DatetimeIndex.")
    if "target_end_time" not in data:
        raise ValueError("Holdout data requires target_end_time.")
    split = int(len(data) * (1.0 - holdout_fraction))
    development, holdout = data.iloc[:split].copy(), data.iloc[split:].copy()
    if len(holdout) < min_holdout or len(development) < 1000:
        raise ValueError("Insufficient history for a sealed chronological holdout.")
    holdout_start = pd.to_datetime(holdout.index[0], utc=True)
    development = development.loc[
        pd.to_datetime(development["target_end_time"], utc=True) < holdout_start
    ]
    fit_split = int(len(development) * 0.70)
    fit, calibration = development.iloc[:fit_split].copy(), development.iloc[fit_split:].copy()
    if calibration.empty:
        raise ValueError("Development calibration block is empty.")
    calibration_start = pd.to_datetime(calibration.index[0], utc=True)
    fit = fit.loc[
        pd.to_datetime(fit["target_end_time"], utc=True) < calibration_start
    ]
    if len(fit) < 500 or len(calibration) < (3 * 30 + 2 * horizon):
        raise ValueError("Insufficient matured development data for fitting and calibration.")
    if not (pd.to_datetime(fit["target_end_time"], utc=True) < calibration_start).all():
        raise AssertionError("Fit labels overlap the calibration block.")
    if not (pd.to_datetime(development["target_end_time"], utc=True) < holdout_start).all():
        raise AssertionError("Development labels overlap the sealed holdout.")
    return fit, calibration, holdout


def _sealed_holdout_direction_report(y, probabilities, baseline_probability,
                                     start, end, horizon: int = 72) -> dict:
    """Score a frozen model once on a final chronological block."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), EPS, 1.0 - EPS)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("Sealed holdout labels and predictions must be non-empty and aligned.")
    baseline = np.full(len(y), float(baseline_probability), dtype=float)
    model_brier, baseline_brier, skill = _brier_skill(y, p, baseline)
    uncertainty = _moving_block_brier_skill(
        y, p, baseline, block_length=horizon, n_bootstrap=2000
    )
    return {
        "status": "scored", "sample_count": int(len(y)),
        "start_utc": pd.Timestamp(start).isoformat(),
        "end_utc": pd.Timestamp(end).isoformat(),
        "brier_score": model_brier, "baseline_brier_score": baseline_brier,
        "brier_skill_score": skill,
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "event_rate_up": float(np.mean(y)), "mean_probability_up": float(np.mean(p)),
        "baseline_probability": float(baseline_probability),
        "brier_skill_uncertainty": uncertainty,
        "model_refit_during_holdout": False,
        "used_for_model_selection_or_calibration": False,
    }



def _moving_block_qlike_skill(realized, candidate, baseline, block_length=4,
                              n_bootstrap=2000, seed=20261205):
    """Paired moving-block bootstrap for QLIKE skill on chronological forecasts."""
    r = np.asarray(realized, dtype=float).reshape(-1)
    c = np.asarray(candidate, dtype=float).reshape(-1)
    b = np.asarray(baseline, dtype=float).reshape(-1)
    if r.shape != c.shape or r.shape != b.shape:
        raise ValueError("Realized and forecast variance arrays must align.")
    if (not np.isfinite(r).all() or not np.isfinite(c).all()
            or not np.isfinite(b).all() or np.any(r < 0)
            or np.any(c <= 0) or np.any(b <= 0)):
        raise ValueError("QLIKE bootstrap inputs must be finite and forecasts positive.")
    if block_length < 1 or n_bootstrap < 1:
        raise ValueError("Bootstrap block length and replicate count must be positive.")
    if len(r) < block_length:
        return {
            "status": "insufficient_samples_for_block_bootstrap",
            "sample_count": int(len(r)), "block_length": int(block_length),
            "skill": None, "lower_95": None, "upper_95": None,
            "probability_positive_skill": None,
        }
    candidate_loss = _qlike_loss_vector(r, c)
    baseline_loss = _qlike_loss_vector(r, b)
    base_mean = float(np.mean(baseline_loss))
    point_skill = float((base_mean - np.mean(candidate_loss)) / max(base_mean, EPS))
    starts = np.arange(0, len(r) - block_length + 1)
    n_blocks = int(np.ceil(len(r) / block_length))
    rng = np.random.default_rng(seed)
    skills = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([
            np.arange(start, start + block_length) for start in chosen
        ])[:len(r)]
        cb = float(np.mean(_qlike_loss_vector(r[idx], b[idx])))
        cc = float(np.mean(_qlike_loss_vector(r[idx], c[idx])))
        skills[i] = (cb - cc) / max(cb, EPS)
    return {
        "status": "ok", "sample_count": int(len(r)),
        "block_length": int(block_length), "bootstrap_replicates": int(n_bootstrap),
        "candidate_qlike": float(np.mean(candidate_loss)),
        "baseline_qlike": base_mean, "skill": point_skill,
        "lower_95": float(np.quantile(skills, 0.025)),
        "upper_95": float(np.quantile(skills, 0.975)),
        "probability_positive_skill": float(np.mean(skills > 0.0)),
        "mean_bootstrap_skill": float(np.mean(skills)),
    }


def _sealed_holdout_volatility_report(ohlc: pd.DataFrame, holdout: pd.DataFrame,
                                      selected_candidate: str, horizon: int = 72,
                                      min_forecasts: int = 30) -> dict:
    """Confirm the development-selected volatility challenger on sealed origins.

    Candidate choice is frozen from development walk-forward scores. Forecasts
    at each holdout origin use only bars available through that origin; realized
    forward variance is read only for scoring after the forecast is generated.
    """
    eligible = {"har_rv", "garch_t", "gjr_garch_t"}
    if selected_candidate not in eligible:
        return {
            "status": "no_development_selected_challenger",
            "development_selected_candidate": selected_candidate,
            "candidate_beats_ewma": False,
            "holdout_used_for_model_selection": False,
        }
    if len(holdout) < horizon * min_forecasts:
        return {
            "status": "insufficient_holdout_origins",
            "development_selected_candidate": selected_candidate,
            "required_holdout_rows": int(horizon * min_forecasts),
            "available_holdout_rows": int(len(holdout)),
            "candidate_beats_ewma": False,
            "holdout_used_for_model_selection": False,
        }
    ordered = ohlc.sort_index()
    realized_values, candidate_values, ewma_values, timestamps = [], [], [], []
    # Select non-overlapping H1 forecast origins. A forecast spans the next
    # horizon observed bars, matching _supervised's realized-variance target.
    for position in range(0, len(holdout), horizon):
        ts = holdout.index[position]
        actual = float(holdout["realized_future_variance"].iloc[position])
        history = ordered.loc[:ts, "Close"].astype(float)
        returns = np.log(history).diff().dropna()
        try:
            forecasts = volatility_candidates(returns, horizon=horizon)
        except Exception as exc:
            LOG.info("Sealed holdout volatility forecast unavailable at %s: %s", ts, exc)
            continue
        candidate_forecast = forecasts.get(selected_candidate)
        ewma_forecast = forecasts.get("ewma")
        if (not np.isfinite(actual) or actual < 0 or candidate_forecast is None
                or ewma_forecast is None or not np.isfinite(candidate_forecast)
                or not np.isfinite(ewma_forecast)):
            continue
        realized_values.append(max(actual, EPS))
        candidate_values.append(max(float(candidate_forecast), EPS))
        ewma_values.append(max(float(ewma_forecast), EPS))
        timestamps.append(pd.Timestamp(ts).isoformat())
    n = len(realized_values)
    report = {
        "status": "scored" if n >= min_forecasts else "insufficient_valid_forecasts",
        "development_selected_candidate": selected_candidate,
        "selection_source": "development_walk_forward_only",
        "sample_count": n, "minimum_required_forecasts": int(min_forecasts),
        "first_origin_utc": timestamps[0] if timestamps else None,
        "last_origin_utc": timestamps[-1] if timestamps else None,
        "origin_spacing_bars": int(horizon),
        "candidate_beats_ewma": False,
        "holdout_used_for_model_selection": False,
        "forecasts_use_only_history_available_at_each_origin": True,
    }
    if n < min_forecasts:
        return report
    skill = _moving_block_qlike_skill(
        realized_values, candidate_values, ewma_values,
        block_length=4, n_bootstrap=2000,
    )
    report.update({
        "candidate_qlike": skill["candidate_qlike"],
        "ewma_qlike_same_origins": skill["baseline_qlike"],
        "paired_qlike_skill_vs_ewma": skill,
        "candidate_beats_ewma": bool(
            skill["status"] == "ok" and skill["skill"] > 0.0
            and skill["lower_95"] is not None and skill["lower_95"] > 0.0
            and skill["probability_positive_skill"] >= 0.95
        ),
    })
    return report


def train_artifact(ohlc: pd.DataFrame, output_path: str, horizon: int = 72, source_metadata: dict | None = None) -> dict:
    """Evaluate first; rejected candidates must never overwrite a live artifact."""
    data_manifest = _training_data_manifest(ohlc, source_metadata)
    ordered_ohlc = ohlc.sort_index().copy()
    data = _supervised(ordered_ohlc, horizon=horizon).dropna(
        subset=list(FEATURES) + ["scaled_return", "direction", "target_end_time"]
    )
    fit, cal, holdout = _chronological_development_holdout(
        data, horizon=horizon, holdout_fraction=0.20, min_holdout=100
    )
    holdout_start = pd.to_datetime(holdout.index[0], utc=True)
    development_ohlc = ordered_ohlc.loc[
        pd.to_datetime(ordered_ohlc.index, utc=True) < holdout_start
    ].copy()
    # Even the walk-forward research report is restricted to development data.
    # The final block is scored separately below and never enters fold diagnostics.
    metrics = evaluate_accuracy_engine(development_ohlc, horizon=horizon)
    metrics["walk_forward_evaluation_period"] = {
        "development_only": True,
        "end_before_holdout_start_utc": holdout_start.isoformat(),
    }
    qmodels = _fit_quantiles(fit[list(FEATURES)], fit["scaled_return"])
    blend_cal, conformal_cal, shrink_cal = _three_way_calibration_blocks(
        cal, horizon=horizon, min_block=30
    )
    qconformal = _quantile_predict(qmodels, conformal_cal[list(FEATURES)])
    calibration_actual = conformal_cal["scaled_return"].to_numpy()
    qadj90 = max(0.0, _conformal_adjustment(
        calibration_actual, qconformal, 0.90, lower_index=0, upper_index=-1
    ))
    qadj50 = max(0.0, _conformal_adjustment(
        calibration_actual, qconformal, 0.50, lower_index=1, upper_index=3
    ))
    dmodels = _fit_direction_models(fit[list(FEATURES)], fit["direction"].astype(int))
    sig_fit = fit.dropna(subset=["significant_direction"])
    sig_models = (_fit_direction_models(sig_fit[list(FEATURES)], sig_fit["significant_direction"].astype(int))
                  if len(sig_fit) >= 100 and sig_fit["significant_direction"].nunique() == 2 else None)
    blend_components = np.column_stack([
        _distribution_p_up(_quantile_predict(qmodels, blend_cal[list(FEATURES)])),
        _prob(dmodels[0], blend_cal[list(FEATURES)]),
        _prob(dmodels[1], blend_cal[list(FEATURES)]),
    ])
    blend_weights = _fit_blend_weights(
        blend_cal["direction"].astype(int).to_numpy(), blend_components
    )
    shrink_components = np.column_stack([
        _distribution_p_up(_quantile_predict(qmodels, shrink_cal[list(FEATURES)])),
        _prob(dmodels[0], shrink_cal[list(FEATURES)]),
        _prob(dmodels[1], shrink_cal[list(FEATURES)]),
    ])
    p_shrink_cal = shrink_components @ blend_weights
    base = float(shrink_cal["direction"].mean())
    shrink = _best_shrinkage(
        shrink_cal["direction"].astype(int).to_numpy(), p_shrink_cal, base
    )
    # Score the sealed final block with frozen fit/calibration objects.
    holdout_q = _quantile_predict(qmodels, holdout[list(FEATURES)])
    holdout_components = np.column_stack([
        _distribution_p_up(holdout_q),
        _prob(dmodels[0], holdout[list(FEATURES)]),
        _prob(dmodels[1], holdout[list(FEATURES)]),
    ])
    holdout_probability = np.clip(
        base + shrink * (holdout_components @ blend_weights - base), EPS, 1.0 - EPS
    )
    holdout_y = holdout["direction"].astype(int).to_numpy()
    sealed_holdout = _sealed_holdout_direction_report(
        holdout_y, holdout_probability, base, holdout.index[0], holdout.index[-1],
        horizon=horizon,
    )
    holdout_actual = holdout["scaled_return"].to_numpy(dtype=float)
    holdout_pinball = {
        str(q): _pinball(holdout_actual, holdout_q[:, i], q)
        for i, q in enumerate(QUANTILES)
    }
    holdout_normal_q = np.tile(
        norm.ppf(np.asarray(QUANTILES, dtype=float)), (len(holdout), 1)
    )
    holdout_normal_pinball = {
        str(q): _pinball(holdout_actual, holdout_normal_q[:, i], q)
        for i, q in enumerate(QUANTILES)
    }
    holdout_quantile_skill = _moving_block_quantile_skill(
        holdout_actual, holdout_q, holdout_normal_q,
        block_length=horizon, n_bootstrap=2000,
    )
    holdout_coverage90 = float(np.mean(
        (holdout["scaled_return"].to_numpy() >= holdout_q[:, 0] - qadj90)
        & (holdout["scaled_return"].to_numpy() <= holdout_q[:, -1] + qadj90)
    ))
    sealed_holdout.update({
        "quantile_pinball_loss": holdout_pinball,
        "normal_baseline_quantile_pinball_loss": holdout_normal_pinball,
        "quantile_pinball_skill_vs_normal": holdout_quantile_skill,
        "quantile_pinball_beats_normal": bool(
            holdout_quantile_skill.get("status") == "ok"
            and holdout_quantile_skill.get("skill") is not None
            and holdout_quantile_skill["skill"] > 0.0
            and holdout_quantile_skill.get("lower_95") is not None
            and holdout_quantile_skill["lower_95"] > 0.0
            and holdout_quantile_skill.get("probability_positive_skill", 0.0) >= 0.95
        ),
        "coverage_90": holdout_coverage90,
        "conformal_adjustment": float(qadj90),
        "fit_end_utc": pd.Timestamp(fit.index[-1]).isoformat(),
        "calibration_start_utc": pd.Timestamp(cal.index[0]).isoformat(),
        "calibration_end_utc": pd.Timestamp(cal.index[-1]).isoformat(),
        "holdout_start_utc": pd.Timestamp(holdout.index[0]).isoformat(),
        "embargo_hours": int(horizon),
        "interpretation": "One chronological final test block; model and calibration remain frozen throughout.",
    })
    metrics["sealed_final_holdout"] = sealed_holdout
    sealed_volatility = _sealed_holdout_volatility_report(
        ordered_ohlc, holdout, metrics.get("best_volatility_candidate"),
        horizon=horizon, min_forecasts=30,
    )
    metrics["sealed_final_holdout"]["volatility"] = sealed_volatility
    metrics.setdefault("promotion_gates", {})["sealed_holdout_nonnegative_skill"] = bool(
        sealed_holdout["sample_count"] >= 100
        and sealed_holdout["brier_skill_score"] is not None
        and sealed_holdout["brier_skill_score"] > 0.0
        and sealed_holdout["brier_skill_uncertainty"].get("lower_95") is not None
        and sealed_holdout["brier_skill_uncertainty"]["lower_95"] > 0.0
        and sealed_holdout["brier_skill_uncertainty"].get("probability_positive_skill", 0.0) >= 0.95
    )
    metrics["promotion_gates"]["sealed_holdout_quantiles_beat_normal"] = bool(
        sealed_holdout["quantile_pinball_beats_normal"]
    )
    metrics["promotion_gates"]["sealed_holdout_volatility_beats_ewma"] = bool(
        sealed_volatility.get("candidate_beats_ewma", False)
    )
    sig_blend_cal = blend_cal.dropna(subset=["significant_direction"])
    sig_shrink_cal = shrink_cal.dropna(subset=["significant_direction"])
    sig_base = None
    sig_shrink = 0.0
    sig_blend_weights = None
    if (sig_models is not None and len(sig_blend_cal) >= 30
            and len(sig_shrink_cal) >= 30
            and sig_blend_cal["significant_direction"].nunique() == 2
            and sig_shrink_cal["significant_direction"].nunique() == 2):
        sig_blend_components = np.column_stack([
            _prob(sig_models[0], sig_blend_cal[list(FEATURES)]),
            _prob(sig_models[1], sig_blend_cal[list(FEATURES)]),
        ])
        sig_blend_weights = _fit_blend_weights(
            sig_blend_cal["significant_direction"].astype(int).to_numpy(),
            sig_blend_components,
        )
        sig_shrink_components = np.column_stack([
            _prob(sig_models[0], sig_shrink_cal[list(FEATURES)]),
            _prob(sig_models[1], sig_shrink_cal[list(FEATURES)]),
        ])
        sig_base = float(sig_shrink_cal["significant_direction"].mean())
        psig_cal = sig_shrink_components @ sig_blend_weights
        sig_shrink = _best_shrinkage(
            sig_shrink_cal["significant_direction"].astype(int).to_numpy(), psig_cal, sig_base
        )
    artifact = {
        "schema_version": 3, "created_at": datetime.now(timezone.utc).isoformat(),
        "horizon_hours": int(horizon), "horizon_definition": f"{int(horizon)} completed observed H1 bars",
        "features": list(FEATURES),
        "training_data_manifest": data_manifest,
        # Require substantial observed DXY history before allowing this
        # optional context into live inference.
        "dxy_context_trained": bool(
            "dxy_available" in data.columns
            and float(pd.to_numeric(data["dxy_available"], errors="coerce").fillna(0).mean()) >= 0.50
        ),
        "quantile_models": qmodels, "direction_models": dmodels,
        "significant_direction_models": sig_models,
        "significant_move_base_rate": sig_base,
        "significant_move_shrinkage_lambda": float(sig_shrink),
        "significant_move_blend_weights": (
            sig_blend_weights.tolist() if sig_models is not None and sig_base is not None
            else None
        ),
        "blend_weights": blend_weights.tolist(),
        "conformal_q90": qadj90, "conformal_q50": qadj50,
        "base_rate": base, "shrinkage_lambda": shrink,
        "validation": metrics, "promotion_passed": bool(
            # Require evidence of positive out-of-sample skill, not merely a
            # non-negative point estimate. This prevents a noisy zero-edge
            # challenger from being labelled promoted.
            metrics["promotion_gates"]["promote_direction"]
            and metrics["promotion_gates"]["coverage_90_87_to_93"]
            and metrics["promotion_gates"]["quantile_pinball_beats_normal"]
            and metrics["promotion_gates"]["volatility_candidate_beats_ewma"]
            and metrics["promotion_gates"]["volatility_candidate_has_dm_evidence"]
            and metrics["promotion_gates"]["sealed_holdout_nonnegative_skill"]
            and metrics["promotion_gates"]["sealed_holdout_quantiles_beat_normal"]
            and metrics["promotion_gates"]["sealed_holdout_volatility_beats_ewma"]
        ),
    }
    # A rejected candidate is useful for research, but it must never replace
    # the configured live artifact. The CLI exits non-zero after reporting it.
    destination = _artifact_destination(output_path, artifact["promotion_passed"])
    os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
    joblib.dump(artifact, destination, compress=3)
    with open(destination + ".json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in artifact.items() if k not in ("quantile_models", "direction_models", "significant_direction_models")},
                  f, indent=2, default=str)
    result = {k: v for k, v in artifact.items()
              if k not in ("quantile_models", "direction_models", "significant_direction_models")}
    result["artifact_saved_to"] = destination
    result["deployable_artifact_written"] = bool(artifact["promotion_passed"])
    return result


def load_artifact(path: str):
    if not path or not os.path.isfile(path):
        return None
    try:
        artifact = joblib.load(path)
        if artifact.get("schema_version") != 3:
            return None
        return artifact
    except Exception:
        LOG.exception("Accuracy-first model artifact could not be loaded")
        return None


def _align_live_feature_context(artifact: dict, feature_row: pd.DataFrame) -> pd.DataFrame:
    """Match optional live context to the context available during training."""
    aligned = feature_row.copy()
    if not artifact.get("dxy_context_trained", False):
        for column in ("dxy_ret_1h", "dxy_available"):
            if column in aligned.columns:
                aligned[column] = 0.0
    return aligned


def build_timestamped_forecast_path(
    quantiles_log_return,
    spot_price: float,
    origin_timestamp,
    horizon_hours: int = 72,
    step_hours: int = 6,
) -> list[dict]:
    """Project calibrated terminal quantiles to intermediate elapsed-time horizons.

    This is a diffusion-scaled marginal path derived from the trained terminal
    distribution, not a separately trained model at each intermediate horizon
    and not a linear interpolation of endpoint prices. Median drift scales with
    elapsed time; deviations around the median scale with square-root time.
    Timestamps are elapsed UTC clock time, not exchange-session-adjusted bars.
    """
    qret = np.asarray(quantiles_log_return, dtype=float).reshape(-1)
    spot = float(spot_price)
    horizon = int(horizon_hours)
    step = int(step_hours)
    if qret.size != len(QUANTILES) or not np.isfinite(qret).all():
        raise ValueError("A finite five-quantile terminal log-return distribution is required.")
    if np.any(np.diff(qret) < -1e-12):
        raise ValueError("Terminal log-return quantiles must be monotonically ordered.")
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("spot_price must be finite and positive.")
    if horizon < 1 or step < 1 or step > horizon:
        raise ValueError("Forecast horizon and step must be positive, with step <= horizon.")
    origin = pd.Timestamp(origin_timestamp)
    if pd.isna(origin):
        raise ValueError("Forecast origin timestamp is invalid.")
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")

    median_terminal = float(qret[2])
    path = []
    steps = list(range(step, horizon, step)) + [horizon]
    for elapsed in steps:
        fraction = float(elapsed) / float(horizon)
        scaled = median_terminal * fraction + (qret - median_terminal) * np.sqrt(fraction)
        prices = spot * np.exp(scaled)
        if not np.isfinite(prices).all() or np.any(prices <= 0):
            raise ValueError("Timestamped path produced invalid price quantiles.")
        path.append({
            "elapsed_hours": int(elapsed),
            "timestamp_utc": (origin + pd.Timedelta(hours=elapsed)).isoformat(),
            "median_price": float(prices[2]),
            "lower_price_90": float(prices[0]),
            "lower_price_50": float(prices[1]),
            "upper_price_50": float(prices[3]),
            "upper_price_90": float(prices[4]),
            "quantile_prices": {
                str(level): float(value)
                for level, value in zip(QUANTILES, prices)
            },
        })
    return path


def predict_artifact(artifact: dict, feature_row: pd.DataFrame, spot_price: float | None = None) -> dict:
    """Fast, no-fit inference with optional conversion from log returns to spot prices."""
    if artifact is None:
        raise ValueError("No trained accuracy-first artifact is available.")
    features = artifact["features"]
    feature_row = _align_live_feature_context(artifact, feature_row)
    x = feature_row[features].tail(1)
    if x.empty or not np.isfinite(x.to_numpy(dtype=float)).all():
        raise ValueError("Live accuracy-first features are incomplete or non-finite.")
    q = _quantile_predict(artifact["quantile_models"], x)[0]
    sigma = max(float(feature_row["rv_24h"].iloc[-1]) * np.sqrt(artifact["horizon_hours"] / 24), EPS)
    qret = q * sigma
    qret[0] -= artifact["conformal_q90"] * sigma
    qret[-1] += artifact["conformal_q90"] * sigma
    # Backward-compatible default for artifacts trained before the 50% band.
    conformal_q50 = max(0.0, float(artifact.get("conformal_q50", 0.0)))
    # Keep the calibrated central-50% interval nested inside the 90% interval.
    # In unusual calibration samples q50's correction can exceed q90's; cap it
    # at the available inner-to-outer quantile spacing rather than crossing bands.
    max_q50_adjustment = max(
        0.0, min(qret[1] - qret[0], qret[4] - qret[3])
    )
    conformal_q50 = min(conformal_q50, max_q50_adjustment / sigma)
    qret[1] -= conformal_q50 * sigma
    qret[3] += conformal_q50 * sigma
    pdist = float(_distribution_p_up(q.reshape(1, -1))[0])
    p1 = float(_prob(artifact["direction_models"][0], x)[0])
    p2 = float(_prob(artifact["direction_models"][1], x)[0])
    weights = np.asarray(artifact.get("blend_weights", [1 / 3, 1 / 3, 1 / 3]), dtype=float)
    raw = float(np.dot(weights, np.asarray([pdist, p1, p2], dtype=float)))
    base = float(artifact["base_rate"])
    lam = float(artifact["shrinkage_lambda"])
    p_up = float(np.clip(base + lam * (raw - base), EPS, 1 - EPS))
    # Quantile outputs are cumulative log returns from the forecast-origin spot.
    # Convert with exp() so all price levels remain positive and ordered.
    price_forecast = None
    if spot_price is not None:
        spot = float(spot_price)
        if not np.isfinite(spot) or spot <= 0:
            raise ValueError("spot_price must be a finite positive EUR/USD price.")
        if not np.isfinite(qret).all():
            raise ValueError("Quantile model returned non-finite log-return predictions.")
        with np.errstate(over="ignore", invalid="ignore"):
            price_values = spot * np.exp(qret)
        if not np.isfinite(price_values).all() or np.any(price_values <= 0):
            raise ValueError("Quantile model produced invalid EUR/USD price levels.")
        # The feed timestamps label H1 candle OPEN times, while spot_price is
        # that completed candle's CLOSE. Anchor the forecast after the close.
        forecast_origin = pd.Timestamp(feature_row.index[-1]) + pd.Timedelta(hours=1)
        forecast_path = build_timestamped_forecast_path(
            qret, spot, forecast_origin,
            horizon_hours=int(artifact["horizon_hours"]),
            step_hours=min(6, int(artifact["horizon_hours"])),
        )
        price_forecast = {
            "spot_price": spot,
            "forecast_origin_timestamp_utc": pd.Timestamp(forecast_origin).tz_localize("UTC").isoformat()
                if pd.Timestamp(forecast_origin).tzinfo is None
                else pd.Timestamp(forecast_origin).tz_convert("UTC").isoformat(),
            "forecast_path": forecast_path,
            "forecast_path_method": "diffusion_scaled_terminal_quantiles",
            "forecast_path_timestamp_basis": "elapsed_UTC_clock_hours_not_exchange_session_adjusted",
            "median_price": float(price_values[2]),
            "lower_price_90": float(price_values[0]),
            "upper_price_90": float(price_values[-1]),
            "lower_price_50": float(price_values[1]),
            "upper_price_50": float(price_values[3]),
            "interval_50_level": 0.50,
            "interval_90_level": 0.90,
            "quantile_prices": {
                str(level): float(value)
                for level, value in zip(QUANTILES, price_values)
            },
            "interval_level": 0.90,
            "price_basis": "last_completed_H1_close",
            "transformation": "spot_price * exp(cumulative_log_return_quantile)",
        }
    return {
        "probability_up_unconditional": p_up,
        "probability_up_raw": raw,
        "probability_up_distribution": pdist,
        "probability_up_classifiers": {"logistic": p1, "hist_gradient": p2},
        "base_rate": base, "shrinkage_lambda": lam,
        "quantiles_log_return": {str(q): float(v) for q, v in zip(QUANTILES, qret)},
        "median_log_return": float(qret[2]),
        "interval_90_log_return": [float(qret[0]), float(qret[-1])],
        "price_forecast": price_forecast,
        "median_price": price_forecast["median_price"] if price_forecast else None,
        "lower_price_90": price_forecast["lower_price_90"] if price_forecast else None,
        "upper_price_90": price_forecast["upper_price_90"] if price_forecast else None,
        "lower_price_50": price_forecast["lower_price_50"] if price_forecast else None,
        "upper_price_50": price_forecast["upper_price_50"] if price_forecast else None,
        "forecast_price_quantiles": price_forecast["quantile_prices"] if price_forecast else None,
        "forecast_path": price_forecast["forecast_path"] if price_forecast else None,
        "forecast_path_method": price_forecast["forecast_path_method"] if price_forecast else None,
        "forecast_origin_timestamp_utc": price_forecast["forecast_origin_timestamp_utc"] if price_forecast else None,
        "forecast_path_timestamp_basis": price_forecast["forecast_path_timestamp_basis"] if price_forecast else None,
        "expected_volatility_horizon": float(sigma),
        "expected_volatility_72h": float(sigma) if int(artifact["horizon_hours"]) == 72 else None,
        "promotion_passed": bool(artifact.get("promotion_passed", False)),
        "artifact_created_at": artifact.get("created_at"),
        "training_data_manifest": artifact.get("training_data_manifest", {}),
        "validation": artifact.get("validation", {}),
        "significant_move_probability": (
            float(np.clip(
                float(artifact.get("significant_move_base_rate") or 0.5)
                + float(artifact.get("significant_move_shrinkage_lambda", 0.0)) * (
                    float(np.dot(
                        np.asarray(artifact.get("significant_move_blend_weights", [0.5, 0.5])),
                        np.asarray([
                            _prob(artifact["significant_direction_models"][0], x)[0],
                            _prob(artifact["significant_direction_models"][1], x)[0],
                        ]),
                    )) - float(artifact.get("significant_move_base_rate") or 0.5)
                ), EPS, 1.0 - EPS
            ))
            if artifact.get("significant_direction_models") is not None
            and artifact.get("significant_move_base_rate") is not None else None
        ),
        "significant_move_base_rate": artifact.get("significant_move_base_rate"),
        "horizon_definition": artifact.get("horizon_definition", "72 completed H1 bars"),
        "significant_move_note": (
            "Conditional probability of an up move given an absolute return above 0.10 predicted volatility."
            if artifact.get("significant_direction_models") is not None
            else "Insufficient two-class significant-move history; not estimated."
        ),
    }


def next_fx_h1_close_timestamps(origin_timestamp, max_bars: int) -> list[str]:
    """Approximate FX H1 close timestamps using the New York weekly session.

    Session model: Sunday 17:00 through Friday 17:00 America/New_York.
    It does not model broker-specific maintenance breaks or market holidays.
    """
    from zoneinfo import ZoneInfo

    if max_bars < 1:
        raise ValueError("max_bars must be positive.")
    origin = pd.Timestamp(origin_timestamp)
    if pd.isna(origin):
        raise ValueError("Forecast origin timestamp is invalid.")
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    zone = ZoneInfo("America/New_York")
    candidate = origin
    closes = []
    for _ in range(max_bars * 3 + 72):
        local = candidate.to_pydatetime().astimezone(zone)
        weekday, hour = local.weekday(), local.hour
        is_open = (
            weekday in (0, 1, 2, 3)
            or (weekday == 4 and hour < 17)
            or (weekday == 6 and hour >= 17)
        )
        if is_open:
            closes.append((candidate + pd.Timedelta(hours=1)).isoformat())
            if len(closes) == max_bars:
                return closes
        candidate += pd.Timedelta(hours=1)
    raise RuntimeError("Unable to construct future FX session timestamps.")


def train_multi_horizon_artifacts(
    ohlc: pd.DataFrame,
    output_path: str,
    horizons: tuple[int, ...] = (6, 12, 24, 48, 72),
    source_metadata: dict | None = None,
) -> dict:
    """Train separate purged models per horizon and write only validated bundles.

    Each horizon is trained and evaluated independently. A deployable curve
    requires at least two horizons to pass every development and sealed-holdout
    promotion gate. Failed candidates remain in separate research artifacts.
    """
    values = tuple(int(value) for value in horizons)
    if (not values or len(set(values)) != len(values)
            or any(value < 1 or value > 24 * 30 for value in values)):
        raise ValueError("horizons must be unique positive H1-bar counts no greater than 720.")
    root, extension = os.path.splitext(output_path)
    extension = extension or ".joblib"
    results = {}
    accepted_artifacts = {}
    for horizon in values:
        candidate_path = f"{root}_h{horizon}{extension}"
        result = train_artifact(
            ohlc, candidate_path, horizon=horizon, source_metadata=source_metadata
        )
        results[str(horizon)] = result
        candidate_file = result.get("artifact_saved_to")
        if not candidate_file or not os.path.isfile(candidate_file):
            raise RuntimeError(f"Missing trained artifact for {horizon} H1 bars.")
        candidate = joblib.load(candidate_file)
        if bool(result.get("promotion_passed")) and bool(candidate.get("promotion_passed")):
            accepted_artifacts[str(horizon)] = candidate

    min_curve_horizons = 2
    curve_promoted = len(accepted_artifacts) >= min_curve_horizons
    all_horizons_promoted = len(accepted_artifacts) == len(values)
    bundle = {
        "bundle_schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "requested_horizons_h1_bars": list(values),
        "promoted_horizons_h1_bars": [int(key) for key in accepted_artifacts],
        "horizon_definition": "Each horizon is a separate target over completed observed H1 bars; forecast timestamps use an approximate New York weekly FX session.",
        "promotion_passed": bool(curve_promoted),
        "all_horizons_promoted": bool(all_horizons_promoted),
        "artifacts": accepted_artifacts,
        "validation_summary": {
            horizon: {
                "promotion_passed": bool(item.get("promotion_passed")),
                "artifact_saved_to": item.get("artifact_saved_to"),
                "sealed_final_holdout": item.get("sealed_final_holdout"),
                "promotion_gates": item.get("promotion_gates"),
                "evaluation_summary": item.get("validation", item),
            }
            for horizon, item in results.items()
        },
    }
    destination = output_path if curve_promoted else _artifact_destination(output_path, False)
    os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
    temporary = destination + ".tmp"
    joblib.dump(bundle, temporary, compress=3)
    os.replace(temporary, destination)
    report = {key: value for key, value in bundle.items() if key != "artifacts"}
    report["artifact_saved_to"] = destination
    report["deployable_artifact_written"] = bool(curve_promoted)
    report["minimum_promoted_horizons_for_curve"] = min_curve_horizons
    with open(destination + ".json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    return report


def load_accuracy_bundle(path: str):
    """Load a promoted horizon bundle; also wraps older single-horizon artifacts."""
    if not path or not os.path.isfile(path):
        return None
    try:
        payload = joblib.load(path)
        if payload.get("bundle_schema_version") == 1:
            if not isinstance(payload.get("artifacts"), dict):
                return None
            if not payload.get("promotion_passed") or len(payload["artifacts"]) < 2:
                return None
            return payload
        if payload.get("schema_version") == 3 and payload.get("promotion_passed"):
            horizon = str(int(payload.get("horizon_hours", 72)))
            return {
                "bundle_schema_version": 1,
                "created_at": payload.get("created_at"),
                "requested_horizons_h1_bars": [int(horizon)],
                "promoted_horizons_h1_bars": [int(horizon)],
                "horizon_definition": "legacy single-horizon artifact; not a multi-point predictive curve",
                "promotion_passed": False,
                "all_horizons_promoted": False,
                "artifacts": {horizon: payload},
                "validation_summary": {horizon: {"promotion_passed": True}},
            }
        return None
    except Exception:
        LOG.exception("Accuracy-first bundle could not be loaded")
        return None


def predict_accuracy_bundle(
    bundle: dict,
    feature_row: pd.DataFrame,
    spot_price: float,
) -> dict:
    """Return directly trained marginal forecasts for each promoted horizon."""
    if not isinstance(bundle, dict) or not isinstance(bundle.get("artifacts"), dict):
        raise ValueError("A valid accuracy model bundle is required.")
    spot = float(spot_price)
    if not np.isfinite(spot) or spot <= 0:
        raise ValueError("spot_price must be finite and positive.")
    if len(bundle["artifacts"]) < 2:
        raise ValueError("At least two promoted horizon models are required for a forecast curve.")
    origin = pd.Timestamp(feature_row.index[-1]) + pd.Timedelta(hours=1)
    origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    horizons = sorted(
        ((int(key), artifact) for key, artifact in bundle["artifacts"].items()),
        key=lambda item: item[0],
    )
    target_timestamps = next_fx_h1_close_timestamps(origin, max(key for key, _ in horizons))
    path = []
    summaries = {}
    detailed_results = {}
    for horizon, artifact in horizons:
        result = predict_artifact(artifact, feature_row, spot_price=spot)
        point = {
            "horizon_h1_bars": int(horizon),
            "target_close_timestamp_utc": target_timestamps[horizon - 1],
            "median_price": float(result["median_price"]),
            "lower_price_90": float(result["lower_price_90"]),
            "lower_price_50": float(result["lower_price_50"]),
            "upper_price_50": float(result["upper_price_50"]),
            "upper_price_90": float(result["upper_price_90"]),
            "quantile_prices": result["forecast_price_quantiles"],
            "probability_up": float(result["probability_up_unconditional"]),
            "promotion_passed": bool(result.get("promotion_passed", False)),
            "model_horizon_hours": int(artifact["horizon_hours"]),
        }
        path.append(point)
        summaries[str(horizon)] = {
            "median_price": point["median_price"],
            "lower_price_90": point["lower_price_90"],
            "upper_price_90": point["upper_price_90"],
            "probability_up": point["probability_up"],
            "promotion_passed": point["promotion_passed"],
            "expected_volatility": result.get("expected_volatility_horizon"),
            "sealed_holdout": result.get("validation", {}).get("sealed_final_holdout", {}),
        }
        detailed_results[str(horizon)] = result
    preferred = next((item for item in path if item["horizon_h1_bars"] == 72), path[-1])
    preferred_result = detailed_results[str(preferred["horizon_h1_bars"])]
    return {
        "status": "promoted_curve" if bundle.get("all_horizons_promoted") else "partially_promoted_curve",
        "promotion_passed": bool(bundle.get("promotion_passed")),
        "all_horizons_promoted": bool(bundle.get("all_horizons_promoted")),
        "forecast_origin_timestamp_utc": origin.isoformat(),
        "forecast_path": path,
        "forecast_path_method": "independent_direct_horizon_models",
        "forecast_path_timestamp_basis": "estimated_future_FX_H1_closes_New_York_weekly_hours_without_holiday_calendar",
        "horizons_h1_bars": [int(item["horizon_h1_bars"]) for item in path],
        "horizon_forecasts": summaries,
        "median_price": preferred["median_price"],
        "lower_price_90": preferred["lower_price_90"],
        "upper_price_90": preferred["upper_price_90"],
        "lower_price_50": preferred["lower_price_50"],
        "upper_price_50": preferred["upper_price_50"],
        "forecast_price_quantiles": preferred["quantile_prices"],
        "probability_up_unconditional": preferred["probability_up"],
        "expected_volatility_horizon": preferred_result.get("expected_volatility_horizon"),
        "expected_volatility_72h": preferred_result.get("expected_volatility_72h"),
        "artifact_created_at": bundle.get("created_at"),
        "validation_summary": bundle.get("validation_summary", {}),
        "horizon_definition": bundle.get("horizon_definition"),
    }
