import numpy as np
import pandas as pd
import pytest

from v6.probabilistic_forecast import (
    ForecastModelError, fit_ou, forecast_distribution, build_forecast,
)


def simulate_ou(n=1800, phi=0.94, seed=17):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = np.log(1.08)
    equilibrium = np.log(1.10)
    sigma = 0.0015
    for i in range(1, n):
        x[i] = equilibrium + phi * (x[i - 1] - equilibrium) + rng.normal(0, sigma)
    return np.exp(x)


def test_ou_fit_recovers_persistent_mean_reversion():
    prices = simulate_ou()
    fit = fit_ou(prices)
    assert 0.90 < fit["phi"] < 0.98
    assert fit["fit_status"] == "supported_with_caveats"


def test_forecast_intervals_are_nested_and_probabilities_sum():
    fit = fit_ou(simulate_ou())
    result = forecast_distribution(fit, timeframe="H1", horizons=[1, 4, 24])
    assert result["status"] == "forecast_available"
    for row in result["forecasts"]:
        assert row["interval_90"]["lower"] < row["interval_50"]["lower"]
        assert row["interval_50"]["lower"] < row["median"]
        assert row["median"] < row["interval_50"]["upper"]
        assert row["interval_50"]["upper"] < row["interval_90"]["upper"]
        assert row["probability_above_reference"] + row["probability_below_reference"] == pytest.approx(1.0)


def test_random_walk_like_series_does_not_get_forced_into_ou():
    rng = np.random.default_rng(8)
    log_prices = np.log(1.08) + np.cumsum(rng.normal(0, 0.001, 1800))
    with pytest.raises(ForecastModelError):
        fit_ou(np.exp(log_prices))


def test_flat_and_short_series_fail_closed():
    with pytest.raises(ForecastModelError):
        fit_ou(np.ones(300) * 1.08)
    with pytest.raises(ForecastModelError):
        fit_ou(np.linspace(1.08, 1.09, 40))


def test_build_forecast_rejects_duplicate_timestamps():
    prices = simulate_ou(300)
    index = pd.date_range("2025-01-01", periods=300, freq="h", tz="UTC")
    index = index.to_list()
    index[-1] = index[-2]
    frame = pd.DataFrame({"close": prices}, index=pd.DatetimeIndex(index))
    with pytest.raises(ForecastModelError, match="duplicate"):
        build_forecast(frame, "H1")
