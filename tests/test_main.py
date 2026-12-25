import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main

client = TestClient(main.app)


def test_root_endpoint_and_request_validation():
    root = client.get('/')
    assert root.status_code == 200
    assert root.json()['status'].startswith('API is running')
    invalid = client.post('/short_term_forecast', json={'forecast_days': 0})
    assert invalid.status_code == 422


def synthetic_ohlc(n=120):
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    base = 1.10 + 0.003 * np.sin(np.arange(n) / 4.0) + np.arange(n) * 0.00001
    return pd.DataFrame({
        "Open": base - 0.0002,
        "High": base + 0.0008,
        "Low": base - 0.0008,
        "Close": base,
    }, index=idx)


def test_flutter_adapter_encodes_unavailable_values_for_strict_numeric_clients():
    payload = main.adapt_for_flutter({"target_price": None, "stop_loss": float("nan"), "last_rsi": 52.0})
    assert payload["target_price"] == 0.0
    assert payload["target_price_available"] is False
    assert payload["stop_loss"] == 0.0
    assert payload["stop_loss_available"] is False
    assert payload["last_rsi"] == 52.0
    assert payload["last_rsi_available"] is True


def test_rsi_is_bounded_and_flat_series_is_neutral():
    flat = pd.Series(np.full(40, 1.1))
    rsi = main.calculate_wilder_rsi(flat, period=14)
    assert np.isfinite(rsi.iloc[-1])
    assert rsi.iloc[-1] == 50.0
    rising = pd.Series(np.linspace(1.0, 1.1, 60))
    rsi_up = main.calculate_wilder_rsi(rising, period=14)
    assert 0.0 <= rsi_up.iloc[-1] <= 100.0
    assert rsi_up.iloc[-1] == 100.0


def test_atr_and_adx_return_finite_latest_values_on_valid_ohlc():
    frame = synthetic_ohlc()
    atr = main.calculate_true_wilder_atr(frame, window=14)
    adx, plus_di, minus_di, rising = main.calculate_true_wilder_adx(frame, window=14)
    assert np.isfinite(atr.iloc[-1]) and atr.iloc[-1] > 0
    assert np.isfinite(adx.iloc[-1])
    assert np.isfinite(plus_di.iloc[-1])
    assert np.isfinite(minus_di.iloc[-1])
    assert isinstance(bool(rising.iloc[-1]), bool)


def test_entry_level_builder_returns_only_confirmed_directional_candidates():
    frame = synthetic_ohlc()
    price = float(frame["Close"].iloc[-1])
    buy = main.build_forecast_entry_levels(
        frame, atr=0.001, direction="BUY", current_price=price, spread_pips=1.0
    )
    sell = main.build_forecast_entry_levels(
        frame, atr=0.001, direction="SELL", current_price=price, spread_pips=1.0
    )
    assert buy["entry_level_method"] == "confirmed_H1_pivots_plus_ATR"
    assert buy["entry_structure_valid"] is True
    assert buy["pullback_buy_price"] > 0
    assert buy["breakout_buy_price"] > 0
    assert buy["pullback_sell_price"] is None
    assert buy["breakout_sell_price"] is None
    assert sell["entry_structure_valid"] is True
    assert sell["pullback_sell_price"] > 0
    assert sell["breakout_sell_price"] > 0
    assert sell["pullback_buy_price"] is None
    assert sell["breakout_buy_price"] is None
    assert buy["entry_buffer_pips"] > 0
    assert buy["support_reference"] < buy["resistance_reference"]


def test_entry_level_builder_withholds_candidates_without_directional_confirmation():
    frame = synthetic_ohlc()
    result = main.build_forecast_entry_levels(
        frame, atr=0.001, direction="HOLD",
        current_price=float(frame["Close"].iloc[-1]), spread_pips=1.0
    )
    assert result["entry_structure_valid"] is False
    assert result["entry_structure_status"] == "direction_not_confirmed"
    assert all(result[key] is None for key in (
        "buy_price", "sell_price", "pullback_buy_price", "breakout_buy_price",
        "pullback_sell_price", "breakout_sell_price"
    ))


def test_entry_level_builder_does_not_fallback_to_unconfirmed_range_extremes():
    idx = pd.date_range("2026-01-01", periods=60, freq="h", tz="UTC")
    base = np.linspace(1.10, 1.12, len(idx))
    monotonic = pd.DataFrame({
        "Open": base, "High": base + 0.0002,
        "Low": base - 0.0002, "Close": base,
    }, index=idx)
    result = main.build_forecast_entry_levels(
        monotonic, atr=0.001, direction="BUY", current_price=float(base[-1]),
        spread_pips=0.5
    )
    assert result["entry_structure_valid"] is False
    assert result["entry_structure_status"] == "confirmed_swing_structure_missing"
    assert result["buy_price"] is None
    assert result["support_reference"] is None


def test_entry_level_builder_fails_closed_on_insufficient_history():
    result = main.build_forecast_entry_levels(
        synthetic_ohlc(20), atr=0.001, direction="BUY", current_price=1.1, spread_pips=1.0
    )
    assert result["buy_price"] is None
    assert result["sell_price"] is None
    assert result["setup_type"] == "NONE"


def test_calendar_response_has_explicit_risk_and_block_fields():
    result = main.get_static_calendar(3)
    assert result["risk"] in {"LOW", "HIGH"}
    assert isinstance(result["blocking_window_active"], bool)
    assert isinstance(result["events_in_horizon"], list)


def test_forecast_horizon_request_validation():
    assert main.ShortTermRequest(forecast_days=1).forecast_days == 1
    assert main.ShortTermRequest(forecast_days=7).forecast_days == 7


def test_entry_levels_fail_closed_when_spread_dominates_volatility():
    frame = synthetic_ohlc()
    result = main.build_forecast_entry_levels(
        frame, atr=0.001, direction="BUY", current_price=float(frame["Close"].iloc[-1]),
        spread_pips=5.0
    )
    assert result["buy_price"] is None
    assert result["sell_price"] is None
    assert result["setup_type"] == "NONE"


def test_short_term_response_exposes_wrapped_and_flat_schema():
    payload = {
        "signal": "HOLD",
        "target_price": None,
        "stop_loss": None,
        "tp_sl_available": False,
        "probability_up": 0.57,
    }
    result = main.short_term_api_response("success", payload)
    assert result["status"] == "success"
    assert result["schema_version"] == "1.1"
    assert result["data"]["signal"] == "HOLD"
    assert result["signal"] == "HOLD"
    assert result["data"]["target_price"] == 0.0
    assert result["target_price"] == 0.0
    assert result["data"]["target_price_available"] is False
    assert result["target_price_available"] is False
    assert result["tp_sl_available"] is False
    assert result["probability_up"] == 0.57


def test_hourly_feed_validator_accepts_fresh_completed_candles_and_excludes_open_hour():
    now = pd.Timestamp("2026-12-02T12:35:00Z")
    frame = synthetic_ohlc(240)
    frame.index = pd.date_range(end="2026-12-02T11:00:00Z", periods=240, freq="h")
    # Add a still-forming 12:00 candle; retain all 240 completed candles through 11:00.
    forming = frame.iloc[[-1]].copy()
    forming.index = [pd.Timestamp("2026-12-02T12:00:00Z")]
    frame = pd.concat([frame, forming])
    clean, meta = main.validate_hourly_ohlc(frame, "test-feed", now_utc=now)
    assert clean.index[-1] == pd.Timestamp("2026-12-02T11:00:00Z")
    assert meta["source"] == "test-feed"
    assert meta["candle_age_minutes"] == 95.0
    assert meta["valid_completed_candles"] == 240


def test_hourly_feed_validator_rejects_stale_feed_even_with_many_rows():
    now = pd.Timestamp("2026-12-02T12:35:00Z")
    frame = synthetic_ohlc(300)
    frame.index = pd.date_range(end="2026-12-02T07:00:00Z", periods=300, freq="h")
    try:
        main.validate_hourly_ohlc(frame, "stale-feed", now_utc=now)
        assert False, "stale data must be rejected"
    except ValueError as exc:
        assert "stale" in str(exc).lower()


def test_hourly_feed_validator_rejects_invalid_ohlc_rows():
    now = pd.Timestamp("2026-12-02T12:35:00Z")
    frame = synthetic_ohlc(240)
    frame.index = pd.date_range(end="2026-12-02T11:00:00Z", periods=240, freq="h")
    frame.iloc[-45:, frame.columns.get_loc("High")] = 0.5
    try:
        main.validate_hourly_ohlc(frame, "corrupt-feed", now_utc=now)
        assert False, "corrupt OHLC data must be rejected"
    except ValueError as exc:
        assert "valid completed candles" in str(exc)



def test_purged_walk_forward_folds_preserve_two_folds_after_72h_embargo():
    n = 999
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "target": np.tile([0, 1], n // 2) if n % 2 == 0 else np.resize([0, 1], n),
        "target_end_time": idx + pd.Timedelta(hours=72),
    }, index=idx)

    folds = main.purged_walk_forward_folds(
        frame, n_folds=2, min_train=350, min_test=100
    )

    assert len(folds) == 2
    for train_fold, test_fold in folds:
        assert len(train_fold) >= 350
        assert train_fold["target_end_time"].max() < test_fold.index[0]
        assert train_fold.index.max() < test_fold.index[0]
    assert folds[0][1].index.max() < folds[1][1].index.min()


def test_purged_walk_forward_folds_fail_closed_when_history_cannot_support_embargo():
    n = 500
    idx = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "target": np.resize([0, 1], n),
        "target_end_time": idx + pd.Timedelta(hours=72),
    }, index=idx)

    folds = main.purged_walk_forward_folds(
        frame, n_folds=2, min_train=350, min_test=100
    )
    assert folds == []

def test_probability_engine_cache_reuses_only_identical_completed_data(monkeypatch):
    frame = synthetic_ohlc(180)
    frame["target"] = np.tile([0, 1], 90)
    frame["target_end_time"] = frame.index + pd.Timedelta(hours=72)
    features = ["Close"]
    live = frame[features].iloc[-1:].copy()
    calls = {"count": 0}

    def fake_engine(df_train, features, x_live, outer_folds):
        calls["count"] += 1
        return {"probability_up": 0.61, "nested": {"samples": len(df_train)}}

    monkeypatch.setattr(main, "run_probability_engine", fake_engine)
    main._PROBABILITY_CACHE.clear()
    folds = [(frame.iloc[:100], frame.iloc[100:120])]

    first, first_hit = main.run_probability_engine_cached(
        frame, features, live, folds, forecast_days=3
    )
    assert first_hit is False
    first["nested"]["samples"] = -1

    second, second_hit = main.run_probability_engine_cached(
        frame, features, live, folds, forecast_days=3
    )
    assert second_hit is True
    assert second["nested"]["samples"] == len(frame)
    assert calls["count"] == 1

    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("Close")] += 0.0001
    changed_live = changed[features].iloc[-1:].copy()
    third, third_hit = main.run_probability_engine_cached(
        changed, features, changed_live, folds, forecast_days=3
    )
    assert third_hit is False
    assert calls["count"] == 2


def test_runtime_indicator_and_signal_inputs_are_assigned_before_use():
    source = Path(main.__file__).read_text()
    required_assignments = [
        'current_rsi = _finite_last("rsi")',
        'current_plus_di = _finite_last("plus_di")',
        'current_minus_di = _finite_last("minus_di")',
        'current_trend = int(df["trend_direction"].iloc[-1])',
        'current_z = _finite_last("z_score")',
        'adx_is_rising = bool(df["adx_rising"].iloc[-1])',
        'expected_move = current_price * float(probability_metrics["expected_absolute_return"])',
    ]
    for assignment in required_assignments:
        assert assignment in source


def test_short_term_endpoint_completes_without_undefined_runtime_locals(monkeypatch):
    now = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=1)
    idx = pd.date_range(end=now, periods=1200, freq="h")
    t = np.arange(len(idx), dtype=float)
    close = 1.08 + 0.00025 * np.sin(t / 7.0) + 0.0000003 * t
    candles = pd.DataFrame({
        "Open": close - 0.00003,
        "High": close + 0.00045,
        "Low": close - 0.00045,
        "Close": close,
    }, index=idx)

    class FakeTicker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            return candles.copy() if self.symbol == "EURUSD=X" else pd.DataFrame()

    monkeypatch.setattr(main, "TWELVE_DATA_KEY", None)
    monkeypatch.setattr(main.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(
        main, "validate_hourly_ohlc",
        lambda frame, source, now_utc=None: (
            candles.copy(),
            {
                "source": "test-feed",
                "last_candle_timestamp_utc": candles.index[-1].isoformat(),
                "candle_age_minutes": 60.0,
                "valid_completed_candles": len(candles),
            },
        ),
    )
    monkeypatch.setattr(
        main, "fetch_biquote_quote",
        lambda: {"available": False, "source": "BiQuote"},
    )
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda key: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(main, "save_journal_record", lambda record: None)
    monkeypatch.setattr(main, "get_last_signal", lambda: "HOLD")
    monkeypatch.setattr(main, "send_telegram_alert", lambda message: None)

    metrics = {
        "probability_up": 0.52,
        "raw_probability_up": 0.52,
        "xgb_probability": 0.51,
        "rf_probability": 0.53,
        "model_disagreement": 0.02,
        "validation_brier_score": 0.24,
        "baseline_brier_score": 0.25,
        "brier_skill_score": 0.04,
        "validation_accuracy": 0.55,
        "baseline_accuracy": 0.50,
        "validation_sample_count": 200,
        "validation_fold_count": 2,
        "validation_expected_fold_count": 2,
        "validation_complete": True,
        "validation_status": "complete",
        "validation_fold_diagnostics": [],
        "validation_folds_bss": [0.02, 0.03],
        "validation_folds_bss_mean": 0.025,
        "validation_folds_bss_std": 0.005,
        "probability_calibration": "test_identity",
        "probability_estimator_mode": "multi_layer_stack",
        "probability_is_fallback": False,
        "calibration_oof_sample_count": 150,
        "calibrated_validation_brier_score": None,
        "calibrated_validation_log_loss": None,
        "calibrated_validation_sample_count": 0,
        "calibration_gate": 0.0,
        "covariate_drift_score": 0.0,
        "covariate_drift_gate": 1.0,
        "ensemble_model_names": ["xgb", "rf"],
        "model_comparison": {
            "same_oos_samples": True,
            "sample_count": 200,
            "log_loss_improvement": 0.02,
            "architecture_consistent": True,
            "paired_block_bootstrap_brier_difference": {"low": 0.001, "high": 0.02},
        },
        "magnitude_skill_score": 0.03,
        "signed_return_skill_score": 0.02,
        "expected_absolute_return": 0.001,
        "expected_signed_return": 0.0001,
        "magnitude_validation_mae": 0.0005,
        "magnitude_baseline_mae": 0.00052,
        "magnitude_validation_sample_count": 200,
        "signed_return_validation_mae": 0.0006,
        "signed_return_baseline_mae": 0.00061,
        "magnitude_model_diagnostics": [],
        "live_magnitude_model_diagnostics": {"up": {"status": "hist_gradient_boosting"}, "down": {"status": "hist_gradient_boosting"}},
        "model_weights": {"xgb": 0.5, "rf": 0.5},
        "target_up_rate": 0.5,
    }
    monkeypatch.setattr(
        main, "run_probability_engine_cached",
        lambda **kwargs: (metrics, False),
    )

    response = client.post("/short_term_forecast", json={"forecast_days": 3})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert payload["data"]["current_price"] > 0
    assert payload["data"]["last_rsi_available"] is True
    assert payload["data"]["atr_value_available"] is True
    assert payload["data"]["probability_engine_cache_hit"] is False
    assert payload["data"]["validation_complete"] is True
    assert payload["data"]["validation_expected_fold_count"] == 2
    assert payload["data"]["probability_estimator_mode"] == "multi_layer_stack"
    assert payload["data"]["probability_is_fallback"] is False
    assert payload["data"]["signal"] == "HOLD"
    assert payload["data"]["response_state"] == "quote_unavailable"
    assert payload["data"]["signal"] == "HOLD"
    assert payload["data"]["signal_eligible"] is False
    assert payload["data"]["tp_sl_available"] is False


def test_biquote_is_explicitly_unverified_and_not_independent(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "symbol": "EURUSD",
                "bid": 1.08000,
                "ask": 1.08010,
                "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
                "marketState": "open",
            }

    monkeypatch.setattr(main.requests, "get", lambda *args, **kwargs: FakeResponse())
    quote = main.fetch_biquote_quote()

    assert quote["available"] is True
    assert quote["source"] == "BiQuote"
    assert quote["source_verified_as_execution_broker"] is False
    assert quote["source_independence"] == "unverified"
    assert quote["independent_confirmation_eligible"] is False
    assert quote["quote_role"] == "indicative_snapshot_and_price_sanity_check_only"


def test_biquote_failure_keeps_independence_unverified(monkeypatch):
    def fail_request(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(main.requests, "get", fail_request)
    quote = main.fetch_biquote_quote()

    assert quote["available"] is False
    assert quote["source_independence"] == "unverified"
    assert quote["independent_confirmation_eligible"] is False


def test_macro_forecast_uses_existing_route_and_returns_monthly_path(monkeypatch):
    idx = pd.date_range("2010-01-31", periods=180, freq="ME")
    us_cpi = 200.0 + np.arange(180) * 0.35
    euro_cpi = 100.0 + np.arange(180) * 0.20
    spot = 1.10 + 0.04 * np.sin(np.arange(180) / 13.0)
    frame = pd.DataFrame({
        "spot": spot,
        "us_cpi": us_cpi,
        "ez_cpi": euro_cpi,
    }, index=idx)
    frame["s"] = np.log(frame["spot"])
    frame["p_us"] = np.log(frame["us_cpi"])
    frame["p_ez"] = np.log(frame["ez_cpi"])
    frame["q"] = frame["s"] + frame["p_ez"] - frame["p_us"]

    fallback = {
        "model_type": "random_walk_fallback",
        "stationary": False,
        "intercept": None,
        "phi": 1.0,
        "q_equilibrium": None,
        "innovation_std_monthly": float("nan"),
        "difference_std_monthly": 0.002,
        "drift_monthly": 0.0,
        "adf_p_value": 0.5,
        "kpss_p_value": 0.01,
        "sample_count": len(frame),
    }
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda key: frame.copy())
    monkeypatch.setattr(main, "fit_real_rate_dynamics", lambda q: fallback.copy())

    response = client.post("/forecast", json={"horizon_years": 1.0})
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert payload["data"]["current_state"]["quote_convention"] == "USD per EUR"
    assert payload["data"]["current_state"]["live_quote_available"] is False
    assert payload["data"]["current_state"]["deviation_q_available"] is False
    assert len(payload["data"]["forecast_path"]) == 12
    first = payload["data"]["forecast_path"][0]
    last = payload["data"]["forecast_path"][-1]
    assert first["timestamp"] > idx[-1].strftime("%Y-%m-%d")
    assert last["horizon_years"] == 1.0
    assert last["ci_90_low"] <= last["ci_50_low"] <= last["median_rate"]
    assert last["median_rate"] <= last["ci_50_high"] <= last["ci_90_high"]
    assert last["median_rate"] == payload["data"]["forecast"]["median_rate"]


def test_macro_data_builder_uses_usd_per_eur_real_rate_convention(monkeypatch):
    idx = pd.date_range("2010-01-01", periods=150, freq="MS")
    spot = pd.Series(np.linspace(1.05, 1.20, len(idx)), index=idx)
    us_cpi = pd.Series(np.linspace(200.0, 250.0, len(idx)), index=idx)
    euro_cpi = pd.Series(np.linspace(100.0, 125.0, len(idx)), index=idx)

    def fake_fetch(series_map, api_key, observation_start):
        assert api_key == "test-key"
        assert set(series_map.values()) == {"DEXUSEU", "CPIAUCSL", "CP0000EZCCM086NEST"}
        return {"spot": spot, "us_cpi": us_cpi, "ez_cpi": euro_cpi}

    monkeypatch.setattr(main, "FRED_API_KEY", "test-key")
    monkeypatch.setattr(main, "fetch_fred_series_map", fake_fetch)
    main.fetch_macro_data_cached.cache_clear()
    try:
        frame = main.fetch_macro_data_cached("macro-convention-test")
    finally:
        main.fetch_macro_data_cached.cache_clear()
    row = frame.iloc[-1]
    expected = np.log(row["spot"]) + np.log(row["ez_cpi"]) - np.log(row["us_cpi"])
    reversed_convention = np.log(row["spot"]) + np.log(row["us_cpi"]) - np.log(row["ez_cpi"])
    assert np.isclose(row["q"], expected)
    assert not np.isclose(row["q"], reversed_convention)


def test_dxy_features_are_excluded_when_feed_is_unavailable():
    eur_only = main.short_term_feature_columns(False)
    with_dxy = main.short_term_feature_columns(True)
    assert "dxy_ret_1h" not in eur_only
    assert "dxy_corr" not in eur_only
    assert "dxy_ret_1h" in with_dxy
    assert "dxy_corr" in with_dxy
    assert set(eur_only).issubset(with_dxy)


def test_entry_setup_freshness_accepts_recent_valid_setup():
    now = pd.Timestamp("2026-12-06T08:00:00Z").to_pydatetime()
    setup = {
        "signal": "BUY",
        "created_at": "2026-12-06T07:30:00+00:00",
        "forecast_days": 3,
        "candle_timestamp_utc": "2026-12-06T07:00:00Z",
    }
    assert main.is_entry_setup_fresh(setup, now_utc=now)


def test_entry_setup_freshness_rejects_stale_missing_future_and_expired_setups():
    now = pd.Timestamp("2026-12-06T08:00:00Z").to_pydatetime()
    base = {
        "signal": "SELL",
        "created_at": "2026-12-06T07:30:00+00:00",
        "forecast_days": 3,
        "candle_timestamp_utc": "2026-12-06T07:00:00Z",
    }
    stale = {**base, "candle_timestamp_utc": "2026-12-06T05:00:00Z"}
    future = {**base, "candle_timestamp_utc": "2026-12-06T09:00:00Z"}
    expired = {**base, "created_at": "2026-12-01T07:30:00+00:00"}
    missing = {**base, "candle_timestamp_utc": None}
    assert not main.is_entry_setup_fresh(stale, now_utc=now)
    assert not main.is_entry_setup_fresh(future, now_utc=now)
    assert not main.is_entry_setup_fresh(expired, now_utc=now)
    assert not main.is_entry_setup_fresh(missing, now_utc=now)


def test_openapi_contract_keeps_forecast_and_execution_routes_versioned():
    schema = main.app.openapi()
    assert schema["info"]["version"] == "4.4.0"
    paths = schema["paths"]
    assert {"/forecast", "/forecast/v2", "/short_term_forecast", "/backtest"} <= set(paths)
    forecast_fields = schema["components"]["schemas"]["ForecastRequest"]["properties"]
    assert {"horizon_years", "pi_us", "pi_ez"} <= set(forecast_fields)
    short_term_fields = schema["components"]["schemas"]["ShortTermRequest"]["properties"]
    assert "forecast_days" in short_term_fields
    assert paths["/forecast"]["post"]["requestBody"]
    assert paths["/short_term_forecast"]["post"]["requestBody"]


def test_macro_catalog_exposes_series_provenance_and_download_routes():
    response = client.get("/macro/catalog")
    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "1.0"
    assert payload["series"]["ez_cpi"]["series_id"] == "CP0000EZCCM086NEST"
    assert payload["exports"]["aligned_csv"] == "/macro/data.csv?limit=600"
    assert "FRED current snapshots and ALFRED vintages are distinct" in payload["provider_policy"]


def test_aligned_macro_csv_download_uses_normalized_production_frame(monkeypatch):
    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    frame = pd.DataFrame({
        "spot": [1.08, 1.09, 1.10],
        "us_cpi": [300.0, 301.0, 302.0],
        "ez_cpi": [120.0, 120.5, 121.0],
        "q": [0.0, 0.01, 0.02],
    }, index=idx)
    monkeypatch.setattr(main, "fetch_macro_data_cached", lambda key: frame.copy())

    response = client.get("/macro/data.csv?limit=2")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert 'filename="eurusd_macro_aligned.csv"' in response.headers["content-disposition"]
    assert "observation_month,spot,us_cpi,ez_cpi,q" in response.text
    assert "2024-02-29,1.09,301.0,120.5,0.01" in response.text
    assert "2024-01-31" not in response.text


def test_aligned_macro_csv_rejects_unsafe_limits():
    assert client.get("/macro/data.csv?limit=0").status_code == 422
    assert client.get("/macro/data.csv?limit=601").status_code == 422


def test_raw_macro_source_export_whitelists_series_and_requires_key(monkeypatch):
    monkeypatch.setattr(main, "FRED_API_KEY", None)
    assert client.get("/macro/source/UNKNOWN.csv").status_code == 404
    assert client.get("/macro/source/DEXUSEU.csv").status_code == 503


def test_raw_macro_source_export_current_snapshot_csv(monkeypatch):
    class FakeFred:
        def __init__(self, api_key):
            assert api_key == "test-key"

        def get_series(self, series_id, **kwargs):
            assert series_id == "DEXUSEU"
            assert kwargs == {"observation_start": "2020-01-01", "observation_end": "2020-02-01"}
            return pd.Series([1.11, 1.12], index=pd.to_datetime(["2020-01-02", "2020-02-01"]))

    monkeypatch.setattr(main, "FRED_API_KEY", "test-key")
    monkeypatch.setattr(main, "Fred", FakeFred)
    response = client.get("/macro/source/DEXUSEU.csv?start_date=2020-01-01&end_date=2020-02-01")
    assert response.status_code == 200
    assert "date,value" in response.text
    assert "2020-01-02,1.11" in response.text
    assert response.headers["x-data-provider"] == "FRED"


def test_raw_macro_source_export_rejects_invalid_date_range():
    assert client.get("/macro/source/DEXUSEU.csv?start_date=2021-02-01&end_date=2021-01-01").status_code == 422


def test_raw_macro_source_export_alfred_vintage_csv(monkeypatch):
    captured = []

    class FakeResponse:
        def raise_for_status(self):
            return None
        def json(self):
            return {
                "count": 2,
                "observations": [
                    {"date": "2020-02-01", "realtime_start": "2020-03-15",
                     "realtime_end": "9999-12-31", "value": "100.2"},
                    {"date": "2020-03-01", "realtime_start": "2020-04-15",
                     "realtime_end": "9999-12-31", "value": "100.4"},
                ],
            }

    def fake_get(url, params, timeout):
        captured.append(dict(params))
        return FakeResponse()

    monkeypatch.setattr(main, "FRED_API_KEY", "test-key")
    monkeypatch.setattr(main.requests, "get", fake_get)
    response = client.get(
        "/macro/source/CP0000EZCCM086NEST.csv?vintages=true"
        "&start_date=2020-02-01&end_date=2020-03-01"
    )
    assert response.status_code == 200
    assert response.headers["x-data-provider"] == "ALFRED"
    assert response.headers["x-data-vintage-mode"] == "historical-releases"
    assert "realtime_start,realtime_end,value" in response.text
    assert "2020-02-01,2020-03-15,9999-12-31,100.2" in response.text
    assert "2020-01-01" not in response.text
    assert captured[0]["observation_start"] == "2020-02-01"
    assert captured[0]["observation_end"] == "2020-03-01"
    assert captured[0]["output_type"] == 1


def test_fred_vintage_export_paginates_long_daily_series(monkeypatch):
    calls = []

    class FakeResponse:
        def __init__(self, payload):
            self.payload = payload
        def raise_for_status(self):
            return None
        def json(self):
            return self.payload

    def fake_get(url, params, timeout):
        calls.append(dict(params))
        if params["offset"] == 0:
            rows = [
                {"date": "2000-01-03", "realtime_start": "2000-01-04",
                 "realtime_end": "9999-12-31", "value": "6.5"}
                for _ in range(1000)
            ]
        else:
            rows = [{
                "date": "2000-01-04", "realtime_start": "2000-01-05",
                "realtime_end": "9999-12-31", "value": "6.6"
            }]
        return FakeResponse({"count": 1001, "observations": rows})

    monkeypatch.setattr(main, "FRED_API_KEY", "test-key")
    monkeypatch.setattr(main.requests, "get", fake_get)
    frame = main.fetch_fred_all_releases_paginated(
        "DGS10", observation_start="1998-01-01", observation_end="2026-12-31"
    )
    assert len(frame) == 1001
    assert [call["offset"] for call in calls] == [0, 1000]
    assert all(call["series_id"] == "DGS10" for call in calls)
    assert all(call["observation_start"] == "1998-01-01" for call in calls)
    assert all(call["observation_end"] == "2026-12-31" for call in calls)


def test_scheduled_forecast_oidc_claims_are_pinned_to_repository_branch_and_workflow():
    claims = {
        "repository": "Antoniodecaprio/eurusd-backend",
        "ref": "refs/heads/main",
        "workflow_ref": (
            "Antoniodecaprio/eurusd-backend/"
            ".github/workflows/scheduled-eurusd-forecast.yml@refs/heads/main"
        ),
    }
    assert main._scheduled_forecast_claims_are_trusted(claims)
    for key, value in (
        ("repository", "another/repository"),
        ("ref", "refs/heads/feature"),
        ("workflow_ref", "another/workflow.yml@refs/heads/main"),
    ):
        altered = dict(claims)
        altered[key] = value
        assert not main._scheduled_forecast_claims_are_trusted(altered)
    assert not main._scheduled_forecast_claims_are_trusted({})


def test_forecast_horizon_expiry_skips_the_weekend_fx_closure():
    expiry = main.forecast_horizon_expiry_utc("2026-12-25T20:00:00Z", 2)
    assert expiry == "2026-12-27T23:00:00Z"
    local = pd.Timestamp(expiry).tz_convert("America/New_York")
    assert local.weekday() == 6
    assert local.hour == 18


def test_forecast_horizon_expiry_rejects_missing_or_invalid_inputs():
    assert main.forecast_horizon_expiry_utc(None, 72) is None
    assert main.forecast_horizon_expiry_utc("not-a-time", 72) is None
    assert main.forecast_horizon_expiry_utc("2026-12-25T20:00:00Z", 0) is None
