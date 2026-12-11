import numpy as np
import pandas as pd

from main import _add_prior_swing_proximity_features


def test_swing_proximity_uses_only_prior_completed_bars():
    frame = pd.DataFrame(
        {
            "High": [1.10, 1.11, 1.12, 1.13, 1.14, 1.15],
            "Low": [1.08, 1.09, 1.10, 1.11, 1.12, 1.13],
            "Close": [1.09, 1.10, 1.11, 1.12, 1.13, 1.145],
        },
        index=pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC"),
    )
    result = _add_prior_swing_proximity_features(frame.copy(), window=5)

    assert np.isnan(result["swing_high"].iloc[4])
    assert result["swing_high"].iloc[5] == 1.14
    assert result["swing_low"].iloc[5] == 1.08
    assert result["near_swing_high"].iloc[5] == 1.0
    assert result["near_swing_low"].iloc[5] == 0.0


def test_current_bar_extreme_does_not_change_its_prior_swing_reference():
    frame = pd.DataFrame(
        {
            "High": [1.10, 1.11, 1.12, 1.13, 1.14, 1.50],
            "Low": [1.08, 1.09, 1.10, 1.11, 1.12, 0.90],
            "Close": [1.09, 1.10, 1.11, 1.12, 1.13, 1.145],
        },
        index=pd.date_range("2026-01-01", periods=6, freq="h", tz="UTC"),
    )
    result = _add_prior_swing_proximity_features(frame, window=5)
    assert result["swing_high"].iloc[-1] == 1.14
    assert result["swing_low"].iloc[-1] == 1.08
