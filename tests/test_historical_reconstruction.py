import numpy as np
import pandas as pd

from scripts.reconstruct_historical_forecasts import (
    add_historical_targets,
    chronological_split,
    matured_training_rows,
)


def test_point_in_time_training_excludes_every_unmatured_72h_target():
    index = pd.date_range("2020-01-01", periods=240, freq="h", tz="UTC")
    close = 1.10 + np.arange(len(index), dtype=float) * 0.00001
    frame = pd.DataFrame({"Close": close}, index=index)
    data = add_historical_targets(frame, horizon_hours=72)
    origin = index[150] + pd.Timedelta(hours=1)
    training = matured_training_rows(data, origin)
    assert not training.empty
    assert (training["target_end_time"] < origin).all()
    assert training.index.max() < origin
    assert training.index.max() == index[77]
    assert data.loc[index[77], "target_end_time"] < origin
    assert data.loc[index[78], "target_end_time"] == origin


def test_historical_development_and_holdout_split_is_chronological():
    records = [
        {"timestamp": pd.Timestamp("2021-01-01", tz="UTC").isoformat()},
        {"timestamp": pd.Timestamp("2022-01-01", tz="UTC").isoformat()},
        {"timestamp": pd.Timestamp("2023-01-01", tz="UTC").isoformat()},
        {"timestamp": pd.Timestamp("2024-01-01", tz="UTC").isoformat()},
        {"timestamp": pd.Timestamp("2025-01-01", tz="UTC").isoformat()},
    ]
    development, holdout = chronological_split(records, 0.60)
    assert len(development) == 3
    assert len(holdout) == 2
    assert development[-1]["timestamp"] < holdout[0]["timestamp"]
    assert set(row["timestamp"] for row in development).isdisjoint(
        row["timestamp"] for row in holdout
    )
