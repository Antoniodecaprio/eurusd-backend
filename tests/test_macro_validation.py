import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from macro_validation import evaluate_macro_forecasts


def synthetic_macro(n=420, seed=17):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1990-01-31", periods=n, freq="ME")
    us_inflation = 0.0025
    ez_inflation = 0.0018
    us = 100 * np.exp(np.arange(n) * us_inflation)
    ez = 100 * np.exp(np.arange(n) * ez_inflation)
    q = np.zeros(n)
    noise = rng.normal(0, 0.006, n)
    for i in range(1, n):
        q[i] = 0.92 * q[i - 1] + noise[i]
    spot = np.exp(q + np.log(us) - np.log(ez))
    return pd.DataFrame({"spot": spot, "us_cpi": us, "ez_cpi": ez}, index=idx)


def test_macro_backtest_returns_all_requested_horizons_and_baselines():
    result = evaluate_macro_forecasts(synthetic_macro(), horizons_years=(1, 3, 5))
    assert result["quote_convention"] == "USD per EUR"
    assert set(result["horizons"]) == {"1", "3", "5"}
    for horizon in result["horizons"].values():
        assert horizon["status"] == "scored"
        assert set(horizon["models"]) == {"macro_model", "random_walk", "relative_ppp"}
        assert horizon["sample_count"] >= 20


def test_macro_backtest_uses_only_expanding_origins():
    frame = synthetic_macro(300)
    result = evaluate_macro_forecasts(
        frame, horizons_years=(1,), min_train_months=120, step_months=3
    )
    report = result["horizons"]["1"]
    assert report["first_origin"] >= frame.index[120].isoformat()
    assert report["last_origin"] < frame.index[-12].isoformat()
    assert report["step_months"] == 3


def test_macro_backtest_rejects_invalid_levels():
    frame = synthetic_macro()
    frame.iloc[10, frame.columns.get_loc("spot")] = 0.0
    with pytest.raises(ValueError):
        evaluate_macro_forecasts(frame)


def test_macro_backtest_rejects_bad_horizon_or_training_window():
    frame = synthetic_macro()
    with pytest.raises(ValueError):
        evaluate_macro_forecasts(frame, horizons_years=(0,))
    with pytest.raises(ValueError):
        evaluate_macro_forecasts(frame, min_train_months=12)


def test_macro_backtest_rejects_nonfinite_levels_and_missing_months():
    frame = synthetic_macro()
    frame.iloc[10, frame.columns.get_loc("spot")] = np.inf
    with pytest.raises(ValueError, match="finite"):
        evaluate_macro_forecasts(frame)

    frame = synthetic_macro()
    frame = frame.drop(frame.index[50])
    with pytest.raises(ValueError, match="contiguous monthly"):
        evaluate_macro_forecasts(frame)
