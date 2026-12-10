import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from macro_data import (SERIES_IDS, build_macro_vintage_frame, spot_month_availability_dates, rebase_cpi_indices, monthly_gap_diagnostics)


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
    assert row["us_cpi"] == pytest.approx(252.0)
    expected_q = np.log(row["spot"]) + np.log(row["ez_cpi"]) - np.log(row["us_cpi"])
    assert row["q"] == pytest.approx(expected_q)


def test_missing_required_series_and_invalid_values_fail_closed():
    data = releases()
    data.pop(SERIES_IDS["ez_cpi"])
    with pytest.raises(ValueError, match="Missing required"):
        build_macro_vintage_frame(data, "2020-08-31")

    data = releases()
    data[SERIES_IDS["spot"]]["value"] = 0.0
    with pytest.raises(ValueError, match="No usable"):
        build_macro_vintage_frame(data, "2020-08-31")



def test_realtime_end_excludes_expired_vintage_at_origin():
    data = releases()
    sid = SERIES_IDS["us_cpi"]
    data[sid]["realtime_end"] = pd.Timestamp("2020-12-31")
    data[sid] = pd.concat([
        data[sid],
        pd.DataFrame({
            "date": [pd.Timestamp("2019-12-31")],
            "realtime_start": [pd.Timestamp("2020-01-01")],
            "realtime_end": [pd.Timestamp("2020-02-29")],
            "value": [240.0],
        }),
        pd.DataFrame({
            "date": [pd.Timestamp("2019-12-31")],
            "realtime_start": [pd.Timestamp("2020-03-01")],
            "realtime_end": [pd.Timestamp("2262-04-11")],
            "value": [241.0],
        }),
    ], ignore_index=True)
    result = build_macro_vintage_frame(data, "2020-04-01")
    assert result.loc[pd.Timestamp("2020-01-31"), "us_cpi"] == pytest.approx(241.0)


def test_invalid_realtime_window_fails_closed():
    data = releases()
    sid = SERIES_IDS["us_cpi"]
    data[sid]["realtime_end"] = data[sid]["realtime_start"] - pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="reversed"):
        build_macro_vintage_frame(data, "2020-08-31")



def test_monthly_spot_availability_uses_last_daily_observation_release():
    daily = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-30", "2020-01-31", "2020-02-03"]),
        "realtime_start": pd.to_datetime(["2020-01-30", "2020-02-03", "2020-02-03"]),
        "realtime_end": pd.to_datetime(["2020-02-02", "2262-04-11", "2262-04-11"]),
        "value": [1.10, 1.11, 1.12],
    })
    availability = spot_month_availability_dates(daily)
    assert availability.loc[pd.Timestamp("2020-01-31")] == pd.Timestamp("2020-02-03")
    assert availability.loc[pd.Timestamp("2020-02-29")] == pd.Timestamp("2020-02-03")



def test_cpi_rebasing_uses_one_common_month_and_preserves_relative_q_changes():
    dates = pd.date_range("2014-12-31", periods=4, freq="ME")
    us = pd.Series([240.0, 250.0, 252.0, 255.0], index=dates)
    euro = pd.Series([100.0, 101.0, 102.0, 103.0], index=dates)
    us_rebased, euro_rebased = rebase_cpi_indices(us, euro, "2015-01")
    assert us_rebased.loc[pd.Timestamp("2015-01-31")] == pytest.approx(100.0)
    assert euro_rebased.loc[pd.Timestamp("2015-01-31")] == pytest.approx(100.0)
    q_original = np.log(euro) - np.log(us)
    q_rebased = np.log(euro_rebased) - np.log(us_rebased)
    assert np.diff(q_rebased.to_numpy()) == pytest.approx(np.diff(q_original.to_numpy()))


def test_gap_diagnostics_identify_source_and_do_not_fill_missing_month():
    months = pd.date_range("2025-09-30", periods=4, freq="ME")
    spot = pd.Series([1.16, 1.15, 1.14], index=[months[0], months[1], months[3]])
    us = pd.Series([300.0, 301.0, 302.0, 303.0], index=months)
    euro = pd.Series([125.0, 126.0, 127.0, 128.0], index=months)
    result = monthly_gap_diagnostics({"spot": spot, "us_cpi": us, "ez_cpi": euro}, start="2025-09-30")
    assert result["status"] == "gaps_detected"
    assert result["missing_months_by_source"]["spot"] == ["2025-11"]
    assert result["missing_months_by_source"]["us_cpi"] == []
    assert result["missing_months_by_source"]["ez_cpi"] == []
    assert len(spot.dropna()) == 3


def test_alfred_origin_without_common_base_keeps_native_scale():
    data = releases()
    result = build_macro_vintage_frame(data, "2020-05-31")
    assert not result.empty
    assert result.attrs["cpi_base_month"] is None


def test_gap_aware_fit_uses_only_adjacent_month_transitions():
    from macro_math import fit_real_rate_dynamics

    dates = pd.date_range("2000-01-31", periods=150, freq="ME").delete(80)
    values = 0.2 + 0.02 * np.sin(np.arange(len(dates)) / 5.0)
    fit = fit_real_rate_dynamics(values, min_observations=100, observation_dates=dates)
    assert fit["sample_count"] == 149
    assert fit["adjacent_transition_count"] == 147
    assert fit["stationarity_sample_count"] == 80
    assert fit["stationary"] is False
    assert fit["model_type"] == "random_walk_fallback"


def test_alfred_frame_uses_january_2015_as_common_cpi_base():
    spot_dates = pd.date_range("2015-02-02", periods=2, freq="ME")
    cpi_dates = pd.to_datetime(["2015-01-31"])
    releases_data = {
        SERIES_IDS["spot"]: pd.DataFrame({
            "date": spot_dates,
            "realtime_start": spot_dates + pd.Timedelta(days=1),
            "value": [1.13, 1.14],
        }),
        SERIES_IDS["us_cpi"]: pd.DataFrame({
            "date": cpi_dates,
            "realtime_start": [pd.Timestamp("2015-02-15")],
            "value": [233.707],
        }),
        SERIES_IDS["ez_cpi"]: pd.DataFrame({
            "date": cpi_dates,
            "realtime_start": [pd.Timestamp("2015-02-15")],
            "value": [100.0],
        }),
    }
    # Add a second CPI observation so both lagged series align to March too.
    for sid, value in ((SERIES_IDS["us_cpi"], 234.0), (SERIES_IDS["ez_cpi"], 100.2)):
        releases_data[sid] = pd.concat([
            releases_data[sid],
            pd.DataFrame({
                "date": [pd.Timestamp("2015-02-28")],
                "realtime_start": [pd.Timestamp("2015-03-15")],
                "value": [value],
            }),
        ], ignore_index=True)
    result = build_macro_vintage_frame(releases_data, "2015-04-30")
    feb = result.loc[pd.Timestamp("2015-02-28")]
    assert feb["us_cpi"] == pytest.approx(100.0)
    assert feb["ez_cpi"] == pytest.approx(100.0)
    assert result.attrs["cpi_base_month"] == "2015-01"
