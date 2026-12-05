import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
        "p_us": np.log(us_cpi), "p_ez": np.log(euro_cpi),\n        "q": np.log(spot) + np.log(euro_cpi) - np.log(us_cpi),
    }, index=index)


def test_versioned_macro_route_uses_current_engine_and_monthly_path(monkeypatch):
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda _: _macro_frame())
    client = TestClient(main.app)
    response = client.post("/forecast/v2", json={
        "horizon_years": 1.0, "pi_us": 0.02, "pi_ez": 0.02
    })
    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "1.1"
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
