import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from macro_math import (
    inflation_differential_log_drift,
    ppp_implied_usd_per_eur,
    real_exchange_rate_log,
)


def test_real_rate_is_unity_at_relative_ppp():
    # USD per EUR equals the US price level divided by the euro-area price level.
    q = real_exchange_rate_log(120.0 / 100.0, 120.0, 100.0)
    assert q == pytest.approx(0.0, abs=1e-12)


def test_ppp_anchor_reconstructs_usd_per_eur_quote():
    spot = 1.20
    q = real_exchange_rate_log(spot, 120.0, 100.0)
    assert ppp_implied_usd_per_eur(q, 120.0, 100.0) == pytest.approx(spot)


def test_relative_ppp_inflation_drift_has_correct_quote_direction():
    # Higher US inflation means one euro buys more dollars over the horizon.
    drift = inflation_differential_log_drift(0.03, 0.02, 1.0)
    assert drift == pytest.approx(0.01)
    assert math.exp(drift) > 1.0


@pytest.mark.parametrize("args", [
    (0.0, 100.0, 100.0),
    (1.1, -1.0, 100.0),
    (float("nan"), 100.0, 100.0),
])
def test_real_rate_rejects_invalid_levels(args):
    with pytest.raises(ValueError):
        real_exchange_rate_log(*args)


def test_ppp_anchor_rejects_invalid_cpi():
    with pytest.raises(ValueError):
        ppp_implied_usd_per_eur(0.0, 100.0, 0.0)


def test_inflation_drift_rejects_negative_horizon():
    with pytest.raises(ValueError):
        inflation_differential_log_drift(0.03, 0.02, -1.0)
