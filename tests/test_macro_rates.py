import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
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
