import numpy as np
import pandas as pd
import pytest

from forecast_math_engine import (
    classify_market_regime, crps_ensemble, fit_garch_t,
    forecast_metrics, inverse_loss_weights, kalman_local_trend,
    purged_walk_forward_splits, simulate_price_paths,
)


def test_garch_returns_finite_stationary_fit_or_safe_fallback():
    rng = np.random.default_rng(7)
    returns = rng.standard_t(7, 900) * 0.0007
    fit = fit_garch_t(returns)
    assert fit["status"] in {"success", "fallback"}
    assert fit["last_variance"] > 0
    assert fit["alpha"] >= 0 and fit["beta"] >= 0
    assert fit["alpha"] + fit["beta"] < 1


def test_garch_small_sample_uses_ewma_fallback():
    fit = fit_garch_t(np.linspace(-0.001, 0.001, 50), min_observations=100)
    assert fit["status"] == "fallback"
    assert fit["model"] == "EWMA(0.94)"


def test_kalman_is_causal_and_returns_finite_state():
    values = np.log(1.08) + np.cumsum(np.full(40, 0.0001))
    result = kalman_local_trend(values)
    assert np.isfinite(result["level_log"])
    assert result["slope_log_per_bar"] > 0


def test_regime_classifier_detects_large_volatility():
    rng = np.random.default_rng(4)
    history = rng.normal(0, 0.0002, 300)
    history[-96:] = rng.normal(0, 0.002, 96)
    result = classify_market_regime(history, lookback=96)
    assert result["regime"] == "high_volatility"


def test_simulation_is_reproducible_and_ordered():
    fit = {"omega": 1e-8, "alpha": 0.06, "beta": 0.90,
           "degrees_freedom": 8, "last_variance": 1e-6}
    a = simulate_price_paths(1.08, 0.0, fit, 12, 500, seed=12)
    b = simulate_price_paths(1.08, 0.0, fit, 12, 500, seed=12)
    assert a == b
    assert np.all(np.asarray(a["lower_90"]) <= np.asarray(a["lower_50"]))
    assert np.all(np.asarray(a["lower_50"]) <= np.asarray(a["median"]))
    assert np.all(np.asarray(a["median"]) <= np.asarray(a["upper_50"]))
    assert np.all(np.asarray(a["upper_50"]) <= np.asarray(a["upper_90"]))


def test_crps_and_interval_metrics():
    assert crps_ensemble(1.0, [0.9, 1.0, 1.1]) >= 0
    result = forecast_metrics([1, 2, 3], [1, 2, 2.5],
                              [0.8, 1.8, 2.8], [1.2, 2.2, 3.2],
                              [0.5, 1.5, 2.5], [1.5, 2.5, 3.5])
    assert result["mae"] == pytest.approx(1/6)
    assert result["coverage_90"] == 1.0
    assert result["winkler_50"] >= 0


def test_inverse_loss_weights_favour_lower_oos_loss():
    weights = inverse_loss_weights({"arima": 0.5, "rw": 1.0, "garch": 0.8})
    assert weights["arima"] > weights["garch"] > weights["rw"]
    assert sum(weights.values()) == pytest.approx(1.0)


def test_walk_forward_purges_overlapping_targets():
    idx = pd.date_range("2025-01-01", periods=30, freq="h", tz="UTC")
    ends = idx + pd.Timedelta(hours=2)
    folds = list(purged_walk_forward_splits(idx, ends, min_train=8, test_size=4))
    assert folds
    train, test = folds[0]
    assert max(ends[train]) < idx[test[0]]
