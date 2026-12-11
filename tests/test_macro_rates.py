import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import numpy as np
import pytest

from macro_rates import build_rate_yield_context


def sample_series():
    dates = pd.date_range("2026-08-01", "2026-12-09", freq="D")
    return {
        "fed_effective": pd.Series(4.0, index=dates),
        "fed_funds_monthly": pd.Series([4.0], index=[pd.Timestamp("2026-11-01")]),
        "ecb_deposit": pd.Series(2.0, index=dates),
        "us_10y": pd.Series(4.2, index=dates),
        "euro_10y": pd.Series(3.0, index=dates),
    }


def test_fresh_policy_and_yield_differentials_are_calculated():
    result = build_rate_yield_context(sample_series(), "2026-12-10")
    assert result["policy_rate_differential_us_minus_euro_pp"] == pytest.approx(2.0)
    assert result["10y_yield_differential_us_minus_euro_pp"] == pytest.approx(1.2)
    assert result["us_10y_minus_effective_fed_rate_pp"] == pytest.approx(0.2)
    assert result["short_rate_parity_carry_proxy_log_annualized"] is not None


def test_stale_euro_yield_is_not_used_as_a_yield_differential():
    data = sample_series()
    data["euro_10y"] = pd.Series([3.0], index=[pd.Timestamp("2026-01-01")])
    result = build_rate_yield_context(data, "2026-12-10")
    assert result["policy_rate_differential_us_minus_euro_pp"] == pytest.approx(2.0)
    assert result["10y_yield_differential_us_minus_euro_pp"] is None
    assert result["sources"]["IRLTLT01EZM156N"]["fresh"] is False


def test_missing_auxiliary_series_does_not_create_zero_differentials():
    result = build_rate_yield_context({}, "2026-12-10")
    assert result["status"] == "partial_or_unavailable"
    assert result["policy_rate_differential_us_minus_euro_pp"] is None
    assert result["10y_yield_differential_us_minus_euro_pp"] is None
    assert result["uip_log_carry_annualized"] is None


def test_policy_rate_spread_change_uses_three_month_prior_observations():
    dates = pd.to_datetime(["2026-09-10", "2026-12-09"])
    data = {
        "fed_effective": pd.Series([3.0, 4.0], index=dates),
        "ecb_deposit": pd.Series([2.0, 2.0], index=dates),
    }
    result = build_rate_yield_context(data, "2026-12-10")
    assert result["policy_rate_differential_change_3m_pp"] == pytest.approx(1.0)


def test_point_in_time_rate_features_are_lagged_and_never_use_future_observations():
    from macro_rates import build_rate_yield_feature_frame

    dates = pd.to_datetime(["2026-12-01", "2026-12-03", "2026-12-05"])
    series = {
        "fed_effective": pd.Series([4.0, 4.5, 5.0], index=dates),
        "ecb_deposit": pd.Series([2.0, 2.0, 2.0], index=dates),
        "us_10y": pd.Series([4.0, 4.1, 4.2], index=dates),
        "euro_10y": pd.Series([3.0], index=[pd.Timestamp("2026-10-20")]),
    }
    candles = pd.to_datetime([
        "2026-12-01T12:00:00Z",
        "2026-12-02T12:00:00Z",
        "2026-12-04T12:00:00Z",
        "2026-12-06T12:00:00Z",
    ])
    features = build_rate_yield_feature_frame(candles, series)

    assert pd.isna(features.iloc[0]["policy_rate_differential_us_euro_pp"])
    assert pd.isna(features.iloc[1]["policy_rate_differential_us_euro_pp"])
    assert features.iloc[2]["policy_rate_differential_us_euro_pp"] == pytest.approx(2.0)
    assert features.iloc[3]["policy_rate_differential_us_euro_pp"] == pytest.approx(2.0)
    # The October monthly euro yield is not available until its 45-day lag expires.
    assert pd.isna(features.iloc[0]["yield_differential_10y_us_euro_pp"])
    assert pd.isna(features.iloc[1]["yield_differential_10y_us_euro_pp"])
    assert features.iloc[2]["yield_differential_10y_us_euro_pp"] == pytest.approx(1.1)
    assert features.iloc[3]["yield_differential_10y_us_euro_pp"] == pytest.approx(1.1)



def test_taylor_rule_differential_uses_released_cpi_and_policy_rates():
    from macro_rates import build_rate_yield_feature_frame

    months = pd.date_range("2024-01-31", periods=30, freq="ME")
    us_cpi = pd.Series(100.0 * (1.002 ** np.arange(30)) * (1.0 + 0.0002 * np.arange(30) ** 2), index=months)
    euro_cpi = pd.Series(100.0 * (1.001 ** np.arange(30)) * (1.0 + 0.0001 * np.arange(30) ** 2), index=months)
    daily = pd.date_range("2026-05-01", "2026-07-15", freq="D")
    series = {
        "fed_effective": pd.Series(4.0, index=daily),
        "ecb_deposit": pd.Series(2.0, index=daily),
        "us_cpi": us_cpi,
        "euro_cpi": euro_cpi,
    }
    candles = pd.to_datetime(["2026-05-10T12:00:00Z", "2026-05-21T12:00:00Z"])
    result = build_rate_yield_feature_frame(candles, series)
    implied = result["taylor_rule_implied_rate_differential_us_euro_pp"]
    stance = result["taylor_rule_stance_gap_differential_us_euro_pp"]
    assert np.isfinite(implied).all()
    assert np.isfinite(stance).all()
    assert implied.iloc[0] != pytest.approx(implied.iloc[1])



def test_three_month_change_uses_calendar_time_not_row_count():
    from macro_rates import build_rate_yield_feature_frame

    daily = pd.date_range("2026-01-01", "2026-07-01", freq="D")
    fed = pd.Series(3.0, index=daily)
    fed.loc[fed.index >= "2026-04-01"] = 4.0
    ecb = pd.Series(2.0, index=daily)
    # Deliberately irregular candle history with a long weekend/holiday gap.
    candles = pd.to_datetime([
        "2026-01-01T12:00:00Z",
        "2026-03-30T12:00:00Z",
        "2026-04-01T12:00:00Z",
        "2026-06-30T12:00:00Z",
        "2026-07-01T12:00:00Z",
    ])
    features = build_rate_yield_feature_frame(
        candles, {"fed_effective": fed, "ecb_deposit": ecb}
    )
    assert features.iloc[-1]["policy_rate_differential_change_3m_pp"] == pytest.approx(1.0)
    assert features.iloc[3]["policy_rate_differential_change_3m_pp"] == pytest.approx(1.0)


def test_monthly_fed_funds_fills_missing_daily_dff_without_zero_imputation():
    from macro_rates import build_rate_yield_feature_frame

    candles = pd.to_datetime(["2026-11-10T12:00:00Z", "2026-12-25T12:00:00Z"])
    series = {
        "fed_funds_monthly": pd.Series([4.25], index=[pd.Timestamp("2026-11-01")]),
        "ecb_deposit": pd.Series([2.0], index=[pd.Timestamp("2026-12-20")]),
    }
    features = build_rate_yield_feature_frame(candles, series)
    assert pd.isna(features.iloc[0]["policy_rate_differential_us_euro_pp"])
    assert features.iloc[1]["policy_rate_differential_us_euro_pp"] == pytest.approx(2.25)



def test_taylor_features_use_alfred_revisions_as_known_at_each_origin():
    from macro_rates import build_rate_yield_feature_frame

    us_vintages = pd.DataFrame([
        {"date": "2025-01-01", "realtime_start": "2025-01-15", "value": 100.0},
        {"date": "2026-01-01", "realtime_start": "2026-01-15", "value": 110.0},
        # A later revision must not alter the January forecast origin.
        {"date": "2025-01-01", "realtime_start": "2026-02-15", "value": 101.0},
    ])
    euro_vintages = pd.DataFrame([
        {"date": "2025-01-01", "realtime_start": "2025-01-15", "value": 100.0},
        {"date": "2026-01-01", "realtime_start": "2026-01-15", "value": 105.0},
    ])
    daily = pd.date_range("2026-01-01", "2026-02-28", freq="D")
    series = {
        "fed_effective": pd.Series(4.0, index=daily),
        "ecb_deposit": pd.Series(2.0, index=daily),
        "us_cpi": pd.Series([100.0, 110.0], index=pd.to_datetime(["2025-01-01", "2026-01-01"])),
        "euro_cpi": pd.Series([100.0, 105.0], index=pd.to_datetime(["2025-01-01", "2026-01-01"])),
        "us_cpi_vintages": us_vintages,
        "euro_cpi_vintages": euro_vintages,
    }
    candles = pd.to_datetime(["2026-01-20T12:00:00Z", "2026-02-20T12:00:00Z"])
    features = build_rate_yield_feature_frame(candles, series)
    assert features.attrs["taylor_cpi_vintage_mode"] == "alfred"
    # January uses the 10% inflation vintage; February uses the revised 9% vintage.
    us_inflation_jan = 10.0
    us_inflation_feb = (110.0 / 101.0 - 1.0) * 100.0
    euro_inflation = 5.0
    rule_jan = (us_inflation_jan - euro_inflation) * 1.5
    rule_feb = (us_inflation_feb - euro_inflation) * 1.5
    assert features.iloc[0]["taylor_rule_implied_rate_differential_us_euro_pp"] == pytest.approx(rule_jan)
    assert features.iloc[1]["taylor_rule_implied_rate_differential_us_euro_pp"] == pytest.approx(rule_feb)


def test_real_rate_and_inflation_differentials_are_point_in_time_features():
    from macro_rates import build_rate_yield_feature_frame

    months = pd.date_range("2025-01-31", periods=14, freq="ME")
    us_cpi = pd.Series(100.0 * (1.003 ** np.arange(14)), index=months)
    euro_cpi = pd.Series(100.0 * (1.001 ** np.arange(14)), index=months)
    daily = pd.date_range("2026-01-01", "2026-03-31", freq="D")
    series = {
        "fed_effective": pd.Series(4.0, index=daily),
        "ecb_deposit": pd.Series(2.0, index=daily),
        "us_10y": pd.Series(4.5, index=daily),
        "euro_10y": pd.Series([3.0], index=[pd.Timestamp("2026-01-31")]),
        "us_cpi": us_cpi,
        "euro_cpi": euro_cpi,
    }
    candles = pd.to_datetime(["2026-03-25T12:00:00Z"])
    features = build_rate_yield_feature_frame(candles, series)

    inflation_gap = features["inflation_differential_us_euro_pp"]
    real_rate_gap = features["ex_post_real_policy_rate_differential_us_euro_pp"]
    assert np.isfinite(inflation_gap).all()
    assert np.isfinite(real_rate_gap).all()
    np.testing.assert_allclose(real_rate_gap, 2.0 - inflation_gap)
    assert features["us_10y_minus_policy_rate_pp"].iloc[-1] == pytest.approx(0.5)
    assert features["euro_10y_minus_policy_rate_pp"].iloc[-1] == pytest.approx(1.0)


def test_new_macro_feature_lineage_is_explicit():
    from macro_rates import build_rate_yield_feature_frame

    months = pd.date_range("2024-01-31", periods=30, freq="ME")
    daily = pd.date_range("2026-05-01", "2026-07-15", freq="D")
    series = {
        "fed_effective": pd.Series(4.0, index=daily),
        "ecb_deposit": pd.Series(2.0, index=daily),
        "us_cpi": pd.Series(100.0 * (1.002 ** np.arange(30)), index=months),
        "euro_cpi": pd.Series(100.0 * (1.001 ** np.arange(30)), index=months),
    }
    features = build_rate_yield_feature_frame(
        pd.to_datetime(["2026-06-20T12:00:00Z"]), series
    )
    lineage = features.attrs["feature_lineage"]
    assert "CPIAUCSL" in lineage["ex_post_real_policy_rate_differential_us_euro_pp"]
    assert "ECBDFR" in lineage["euro_10y_minus_policy_rate_pp"]


def test_daily_macro_inputs_expire_when_stale_but_monthly_yields_keep_separate_age_rule():
    from macro_rates import build_rate_yield_feature_frame

    candles = pd.to_datetime(["2026-12-20T12:00:00Z"])
    series = {
        "fed_effective": pd.Series([4.0], index=[pd.Timestamp("2026-12-01")]),
        "ecb_deposit": pd.Series([2.0], index=[pd.Timestamp("2026-12-01")]),
        "us_10y": pd.Series([4.5], index=[pd.Timestamp("2026-12-01")]),
        "euro_10y": pd.Series([3.0], index=[pd.Timestamp("2026-10-01")]),
    }
    features = build_rate_yield_feature_frame(candles, series)
    assert pd.isna(features.iloc[0]["policy_rate_differential_us_euro_pp"])
    assert pd.isna(features.iloc[0]["yield_differential_10y_us_euro_pp"])


def test_policy_rate_spread_names_do_not_claim_conventional_term_spread():
    from macro_rates import build_rate_yield_feature_frame

    dates = pd.date_range("2026-11-01", "2026-12-20", freq="D")
    series = {
        "fed_effective": pd.Series(4.0, index=dates),
        "ecb_deposit": pd.Series(2.0, index=dates),
        "us_10y": pd.Series(4.5, index=dates),
        "euro_10y": pd.Series(3.0, index=[pd.Timestamp("2026-10-01")]),
    }
    features = build_rate_yield_feature_frame(
        pd.to_datetime(["2026-12-20T12:00:00Z"]), series
    )
    assert features["us_10y_minus_policy_rate_pp"].iloc[-1] == pytest.approx(0.5)
    assert features["euro_10y_minus_policy_rate_pp"].iloc[-1] == pytest.approx(1.0)
    assert "us_10y_term_spread_pp" not in features.columns
