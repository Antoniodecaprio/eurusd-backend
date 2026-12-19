import numpy as np
import pandas as pd

from v6.adaptive_accuracy import adaptive_accuracy_validation


def _frame(n=1100, seed=17):
    rng = np.random.default_rng(seed)
    logp = np.empty(n)
    logp[0] = np.log(1.08)
    logp[1:] = logp[0] + np.cumsum(0.00001 + rng.normal(0, 0.0006, n - 1))
    idx = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame({"close": np.exp(logp)}, index=idx)


def test_forecast_origin_is_last_observed_candle_and_target_is_horizon_end():
    frame = _frame()
    result = adaptive_accuracy_validation(
        frame, "H1", minimum_training_candles=400, max_origins=5, horizons=[4]
    )
    rows = result["horizons"]["4"]["selected_configuration_by_origin"]
    assert rows
    for row in rows:
        origin = pd.Timestamp(row["forecast_origin"])
        target = pd.Timestamp(row["target_timestamp"])
        # The origin is a real observed candle; target is exactly horizon bars later.
        assert origin in frame.index
        assert target in frame.index
        assert target == origin + pd.Timedelta(hours=4)


def test_selected_configuration_metadata_has_no_future_target_as_origin():
    frame = _frame()
    result = adaptive_accuracy_validation(
        frame, "H1", minimum_training_candles=400, max_origins=5, horizons=[1]
    )
    rows = result["horizons"]["1"]["selected_configuration_by_origin"]
    assert rows
    for row in rows:
        assert pd.Timestamp(row["forecast_origin"]) < pd.Timestamp(row["target_timestamp"])
