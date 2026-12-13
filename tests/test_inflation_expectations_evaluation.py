from datetime import date

import numpy as np
import pandas as pd

from scripts.run_inflation_expectations_evaluation import (
    build_paired_forecasts,
    non_overlapping_subset,
    score_rows,
)


def _spot_fixtures(months=48):
    month_ends = pd.date_range("2022-01-31", periods=months, freq="ME")
    values = 1.05 + np.arange(months) * 0.001
    daily = pd.Series(values, index=month_ends)
    releases = pd.DataFrame({
        "date": month_ends,
        "realtime_start": month_ends + pd.Timedelta(days=2),
        "realtime_end": pd.Timestamp("2262-04-11"),
        "value": values,
    })
    return releases, daily


def test_paired_forecast_uses_completed_month_known_after_both_releases():
    releases, current = _spot_fixtures()
    philly = {"2024Q1": {"value_pct": 3.0, "release_date": date(2024, 4, 15)}}
    ecb = {"2024Q1": {"value_pct": 2.0, "target_period": "2025-03"}}
    rows, skipped = build_paired_forecasts(
        philly=philly,
        ecb=ecb,
        ecb_release_dates={"2024Q1": date(2024, 4, 18)},
        spot_releases=releases,
        current_spot=current,
        as_of_date=date(2026, 12, 13),
        minimum_monthly_observations=1,
    )
    assert len(rows) == 1
    assert rows[0]["available_date"] == "2024-04-18"
    assert rows[0]["origin_month"] == "2024-03"
    assert rows[0]["target_month"] == "2025-03"
    assert rows[0]["us_inflation_expectation_pct"] == 3.0
    assert rows[0]["euro_inflation_expectation_pct"] == 2.0
    assert rows[0]["origin_spot"] > 0 and rows[0]["actual_spot"] > 0
    assert skipped["future_or_missing_target_month"] == 0


def test_future_survey_round_is_not_used_before_both_publication_dates():
    releases, current = _spot_fixtures()
    philly = {"2025Q4": {"value_pct": 2.0, "release_date": date(2026, 1, 15)}}
    ecb = {"2025Q4": {"value_pct": 2.1}}
    rows, skipped = build_paired_forecasts(
        philly=philly,
        ecb=ecb,
        ecb_release_dates={"2025Q4": date(2026, 2, 2)},
        spot_releases=releases,
        current_spot=current,
        as_of_date=date(2026, 1, 31),
        minimum_monthly_observations=1,
    )
    assert rows == []
    assert skipped["future_survey_round"] == 1


def test_non_overlapping_subset_keeps_origins_at_least_one_year_apart():
    rows = [
        {"origin_month": "2024-01"},
        {"origin_month": "2024-04"},
        {"origin_month": "2024-07"},
        {"origin_month": "2024-10"},
        {"origin_month": "2025-01"},
        {"origin_month": "2025-04"},
    ]
    selected = non_overlapping_subset(rows)
    assert [row["origin_month"] for row in selected] == ["2024-01", "2025-01"]


def test_identical_survey_challenger_and_random_walk_have_zero_skill():
    rows = []
    for i in range(24):
        origin = 1.10 + i * 0.001
        actual = origin * (1.0 + (0.003 if i % 2 else -0.002))
        rows.append({
            "origin_spot": origin,
            "actual_log_spot": np.log(actual),
            "survey_ppp_log_forecast": np.log(origin),
        })
    result = score_rows(rows, block_length=4, replicates=100, seed=1)
    assert result["status"] == "scored"
    assert result["mae_skill_vs_random_walk"] == 0.0
    assert result["block_bootstrap_skill_95"]["lower_95"] == 0.0
    assert result["block_bootstrap_skill_95"]["upper_95"] == 0.0
