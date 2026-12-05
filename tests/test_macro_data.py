import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from macro_data import SERIES_IDS, build_macro_vintage_frame


def releases():
    months = pd.date_range("2020-01-31", periods=8, freq="ME")
    spot = pd.DataFrame({
        "date": months,
        "realtime_start": months + pd.Timedelta(days=0),
        "value": np.linspace(1.10, 1.17, len(months)),
    })
    cpi_months = pd.date_range("2019-12-31", periods=8, freq="ME")
    us = pd.DataFrame({
        "date": cpi_months,
        "realtime_start": cpi_months + pd.Timedelta(days=15),
        "value": np.linspace(250, 257, len(months)),
    })
    ez = pd.DataFrame({
        "date": cpi_months,
        "realtime_start": cpi_months + pd.Timedelta(days=15),
        "value": np.linspace(105, 108, len(months)),
    })
    return {SERIES_IDS["spot"]: spot, SERIES_IDS["us_cpi"]: us, SERIES_IDS["ez_cpi"]: ez}


def test_vintage_frame_uses_only_releases_available_at_origin():
    data = releases()
    # A revision published after the requested origin must not change the result.
    data[SERIES_IDS["us_cpi"]] = pd.concat([
        data[SERIES_IDS["us_cpi"]],
        pd.DataFrame({
            "date": [pd.Timestamp("2020-02-29")],
            "realtime_start": [pd.Timestamp("2020-06-01")],
            "value": [999.0],
        }),
    ], ignore_index=True)
    result = build_macro_vintage_frame(data, "2020-05-31")
    assert not result.empty
    assert result.loc[pd.Timestamp("2020-03-31"), "us_cpi"] != 999.0


def test_vintage_frame_uses_revision_once_it_is_published():
    data = releases()
    data[SERIES_IDS["us_cpi"]] = pd.concat([
        data[SERIES_IDS["us_cpi"]],
        pd.DataFrame({
            "date": [pd.Timestamp("2020-02-29")],
            "realtime_start": [pd.Timestamp("2020-06-01")],
            "value": [251.25],
        }),
    ], ignore_index=True)
    result = build_macro_vintage_frame(data, "2020-06-30")
    assert result.loc[pd.Timestamp("2020-03-31"), "us_cpi"] == pytest.approx(251.25)


def test_cpi_observation_is_lagged_one_month_and_real_rate_sign_is_correct():
    result = build_macro_vintage_frame(releases(), "2020-08-31")
    row = result.loc[pd.Timestamp("2020-03-31")]
    assert row["us_cpi"] == pytest.approx(250.0 + 1.0)
    expected_q = np.log(row["spot"]) + np.log(row["ez_cpi"]) - np.log(row["us_cpi"])
    assert row["q"] == pytest.approx(expected_q)


def test_missing_required_series_and_invalid_values_fail_closed():
    data = releases()
    data.pop(SERIES_IDS["ez_cpi"])
    with pytest.raises(ValueError, match="Missing required"):
        build_macro_vintage_frame(data, "2020-08-31")

    data = releases()
    data[SERIES_IDS["spot"]].loc[0, "value"] = 0.0
    with pytest.raises(ValueError, match="No usable"):
        build_macro_vintage_frame(data, "2020-08-31")
