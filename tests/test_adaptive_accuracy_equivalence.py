"""Equivalence and leakage tests for the vectorized adaptive accuracy engine."""
import math
import time

import numpy as np
import pandas as pd
import pytest

from v6 import adaptive_accuracy as new
from v6 import adaptive_accuracy_reference as old

# Timestamps are intentionally checked against their semantics separately:
# the legacy reference labels the next candle as the origin.
IGNORED_KEYS = {"timings_ms", "forecast_origin", "target_timestamp", "range_calibration"}
REL_TOL, ABS_TOL = 1e-9, 1e-12
WORST = {"rel": 0.0, "path": ""}


def make_candles(n, seed, freq="h", base_vol=4e-4):
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n)
    alpha, beta = 0.08, 0.90
    omega = base_vol ** 2 * (1 - alpha - beta)
    returns = np.empty(n)
    variance = base_vol ** 2
    for i in range(n):
        returns[i] = math.sqrt(variance) * shocks[i]
        variance = omega + alpha * returns[i] ** 2 + beta * variance
    returns += 2e-5 * np.sin(np.arange(n) / 400.0)
    close = 1.08 * np.exp(np.cumsum(returns))
    return pd.DataFrame({"close": close}, index=pd.date_range("2024-01-01", periods=n, freq=freq))


def flat_feed(n, seed):
    df = make_candles(n, seed)
    close = df["close"].to_numpy().copy()
    for start, stop in ((700, 1100), (1500, 1560), (n - 400, n - 150)):
        close[start:stop] = close[start]
    df["close"] = close
    return df


def sparse_spikes(n, seed):
    rng = np.random.default_rng(seed)
    returns = np.zeros(n)
    spikes = rng.random(n) < 0.03
    returns[spikes] = rng.choice([-5e-4, 5e-4], size=spikes.sum())
    close = 1.08 * np.exp(np.cumsum(returns))
    return pd.DataFrame({"close": close}, index=pd.date_range("2024-01-01", periods=n, freq="h"))


def compare(a, b, path="result"):
    if isinstance(a, dict):
        assert isinstance(b, dict), f"{path}: type differs"
        keys_a, keys_b = set(a) - IGNORED_KEYS, set(b) - IGNORED_KEYS
        assert keys_a == keys_b, f"{path}: keys differ {sorted(keys_a ^ keys_b)}"
        for key in sorted(keys_a):
            compare(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), f"{path}: sequence differs"
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]")
    elif a is None or b is None or isinstance(a, (bool, str)):
        assert a == b, f"{path}: {a!r} != {b!r}"
    elif isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        assert a == b, f"{path}: {a!r} != {b!r}"
    else:
        x, y = float(a), float(b)
        assert math.isclose(x, y, rel_tol=REL_TOL, abs_tol=ABS_TOL), f"{path}: {x!r} != {y!r}"
        rel = abs(x - y) / max(abs(x), abs(y), 1e-300)
        if rel > WORST["rel"] and abs(x - y) > 0:
            WORST.update(rel=rel, path=path)


def selected_configs(result):
    return {h: [(s["drift_shrinkage"], s["volatility_window"])
                for s in body["selected_configuration_by_origin"]]
            for h, body in result["horizons"].items()}


def run_both(df, timeframe, **kwargs):
    started = time.perf_counter()
    expected = old.adaptive_accuracy_validation(df, timeframe, **kwargs)
    old_seconds = time.perf_counter() - started
    started = time.perf_counter()
    actual = new.adaptive_accuracy_validation(df, timeframe, **kwargs)
    new_seconds = time.perf_counter() - started
    print(f"  old {old_seconds:6.2f}s   new {new_seconds:6.3f}s   ({old_seconds / max(new_seconds, 1e-9):,.0f}x)")
    return expected, actual


CASES = [
    pytest.param(make_candles(1800, 1), "H1", dict(max_origins=6), id="h1-default-horizons"),
    pytest.param(make_candles(2500, 2), "H1", dict(max_origins=8, minimum_training_candles=600), id="h1-larger-training"),
    pytest.param(make_candles(1600, 3, freq="15min"), "M15", dict(max_origins=5), id="m15"),
    pytest.param(make_candles(1200, 4, freq="4h"), "H4", dict(max_origins=6, minimum_training_candles=300), id="h4-short-history-origin-200"),
    pytest.param(make_candles(1500, 5, freq="D"), "D1", dict(max_origins=5), id="d1"),
    pytest.param(make_candles(1700, 6), "H1", dict(max_origins=6, horizons=[3, 7, 30]), id="custom-horizons"),
    pytest.param(flat_feed(1900, 7), "H1", dict(max_origins=6, horizons=[1, 4, 12]), id="flat-feed-zero-variance"),
    pytest.param(sparse_spikes(1800, 8), "H1", dict(max_origins=6, horizons=[1, 4, 12]), id="sparse-spikes-fallback"),
    pytest.param(make_candles(440, 9), "H1", dict(max_origins=5), id="tuning-failures-tiny-history"),
]


@pytest.mark.parametrize("df,timeframe,kwargs", CASES)
def test_matches_previous_engine(df, timeframe, kwargs):
    expected, actual = run_both(df, timeframe, **kwargs)
    assert selected_configs(expected) == selected_configs(actual)
    compare(expected, actual)


def test_report_worst_numeric_difference():
    print(f"\n  largest relative difference: {WORST['rel']:.2e} at {WORST['path']}")
    assert WORST["rel"] < REL_TOL


def test_forecast_origin_and_target_timestamps_are_semantically_correct():
    df = make_candles(1800, 10)
    horizon = 4
    result = new.adaptive_accuracy_validation(df, "H1", max_origins=6, horizons=[horizon])
    rows = result["horizons"][str(horizon)]["selected_configuration_by_origin"]
    for row in rows:
        origin = pd.Timestamp(row["forecast_origin"])
        target = pd.Timestamp(row["target_timestamp"])
        assert origin in df.index
        assert target in df.index
        assert target - origin == pd.Timedelta(hours=horizon)


def test_future_data_cannot_change_earlier_selections():
    horizon, cutoff = 12, 1800
    df = make_candles(2400, seed=11)
    kwargs = dict(max_origins=8, horizons=[horizon])
    baseline = new.adaptive_accuracy_validation(df, "H1", **kwargs)
    shifted = df.copy()
    rng = np.random.default_rng(99)
    walk = np.exp(np.cumsum(rng.normal(0, 0.004, len(df) - cutoff)))
    shifted.iloc[cutoff:, shifted.columns.get_loc("close")] = df["close"].to_numpy()[cutoff:] * walk
    perturbed = new.adaptive_accuracy_validation(shifted, "H1", **kwargs)
    outers, _ = new._plan_origins(len(df), horizon, 400, 8)
    safe = sum(1 for outer in outers if outer <= cutoff)
    assert safe >= 4
    before = selected_configs(baseline)[str(horizon)][:safe]
    after = selected_configs(perturbed)[str(horizon)][:safe]
    assert before == after


def test_baseline_is_zero_drift_row_of_the_grid():
    result = new.adaptive_accuracy_validation(make_candles(1800, 12), "H1", max_origins=6, horizons=[4])
    body = result["horizons"]["4"]
    assert body["random_walk_baseline"]["n"] == body["adaptive_model"]["n"] > 0


def test_endpoint_reports_timings(monkeypatch):
    df = make_candles(1500, 13)
    metadata = {"quality": {"ready": True, "stale": False}, "source": "synthetic"}
    monkeypatch.setattr(new, "fetch_timeframe", lambda *args, **kwargs: (df, metadata))
    result = new.get_adaptive_accuracy(timeframe="H1", minimum_training_candles=400, max_origins=5)
    assert result["data"]["source"] == "synthetic"
    assert {"data_fetch", "validation_total", "endpoint_total"} <= set(result["timings_ms"])


def test_runtime_at_reported_scale():
    df = make_candles(4999, seed=21)
    started = time.perf_counter()
    result = new.adaptive_accuracy_validation(df, "H1", max_origins=12)
    seconds = time.perf_counter() - started
    print(f"\n  new engine, 4,999 candles, 12 origins: {seconds:.2f}s  {result['timings_ms']}")
    assert seconds < 20
