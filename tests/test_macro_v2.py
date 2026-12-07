import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


def _macro_frame():
    index = pd.date_range("2010-01-31", periods=180, freq="ME")
    t = np.arange(len(index), dtype=float)
    us_cpi = 218.0 * np.exp(0.0020 * t)
    euro_cpi = 101.0 * np.exp(0.0015 * t)
    q = 0.03 + 0.025 * np.sin(t / 18.0) + 0.0001 * t
    spot = np.exp(q) * us_cpi / euro_cpi
    return pd.DataFrame({
        "spot": spot, "us_cpi": us_cpi, "ez_cpi": euro_cpi,
        "p_us": np.log(us_cpi), "p_ez": np.log(euro_cpi),
        "q": np.log(spot) + np.log(euro_cpi) - np.log(us_cpi),
    }, index=index)


def test_versioned_macro_route_uses_current_engine_and_monthly_path(monkeypatch):
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda _: _macro_frame())
    client = TestClient(main.app)
    response = client.post("/forecast/v2", json={
        "horizon_years": 1.0, "pi_us": 0.02, "pi_ez": 0.02
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "1.2"
    data = payload["data"]
    assert data["current_state"]["live_quote_available"] is False
    assert data["current_state"]["reference_rate_type"] == "latest_completed_monthly_FRED_observation"
    assert data["current_state"]["quote_convention"] == "USD per EUR"
    assert len(data["forecast_path"]) == 12
    assert data["forecast_path"][0]["month"] == 1
    assert data["forecast_path"][-1]["month"] == 12
    terminal = data["forecast"]
    assert terminal["ci_90_low"] <= terminal["median_rate"] <= terminal["ci_90_high"]
    assert terminal["ci_50_low"] <= terminal["median_rate"] <= terminal["ci_50_high"]
    assert data["forecast_path"][-1]["median_rate"] == terminal["median_rate"]
    assert data["tp_sl_available"] is False


def test_versioned_macro_route_rejects_invalid_horizon():
    client = TestClient(main.app)
    response = client.post("/forecast/v2", json={"horizon_years": 0})
    assert response.status_code == 422


def test_legacy_and_versioned_macro_routes_are_same_implementation(monkeypatch):
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda _: _macro_frame())
    client = TestClient(main.app)
    legacy = client.post("/forecast", json={"horizon_years": 1.0})
    versioned = client.post("/forecast/v2", json={"horizon_years": 1.0})
    assert legacy.status_code == versioned.status_code == 200
    assert legacy.json()["data"]["forecast"] == versioned.json()["data"]["forecast"]
    assert legacy.json()["data"]["forecast_path"] == versioned.json()["data"]["forecast_path"]


def test_macro_loader_uses_same_hicp_series_and_monthly_average_spot(monkeypatch):
    requested = []

    class FakeFred:
        def __init__(self, api_key):
            assert api_key == "test-key"

        def get_series(self, series_id):
            requested.append(series_id)
            if series_id == "DEXUSEU":
                return pd.Series([1.10, 1.14, 1.20, 1.24], index=pd.to_datetime([
                    "2020-01-02", "2020-01-31", "2020-02-03", "2020-02-28"
                ]))
            if series_id == "CPIAUCSL":
                return pd.Series([250.0, 251.0, 252.0], index=pd.to_datetime([
                    "2019-12-31", "2020-01-31", "2020-02-29"
                ]))
            if series_id == "CP0000EZCCM086NEST":
                return pd.Series([105.0, 105.5, 106.0], index=pd.to_datetime([
                    "2019-12-31", "2020-01-31", "2020-02-29"
                ]))
            raise AssertionError(f"Unexpected series requested: {series_id}")

    monkeypatch.setattr(main, "FRED_API_KEY", "test-key")
    monkeypatch.setattr(main, "Fred", FakeFred)
    main.fetch_macro_data_cached.cache_clear()
    try:
        frame = main.fetch_macro_data_cached("loader-parity-test")
    finally:
        main.fetch_macro_data_cached.cache_clear()

    assert requested == ["DEXUSEU", "CPIAUCSL", "CP0000EZCCM086NEST"]
    assert frame.loc[pd.Timestamp("2020-01-31"), "spot"] == pytest.approx(1.12)
    assert frame.loc[pd.Timestamp("2020-02-29"), "spot"] == pytest.approx(1.22)
    assert frame.loc[pd.Timestamp("2020-01-31"), "us_cpi"] == pytest.approx(250.0)
    assert frame.loc[pd.Timestamp("2020-01-31"), "ez_cpi"] == pytest.approx(105.0)
