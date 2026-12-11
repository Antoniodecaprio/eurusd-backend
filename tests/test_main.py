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


def test_entry_level_builder_returns_ordered_positive_candidates():
    frame = synthetic_ohlc()
    result = main.build_forecast_entry_levels(
        frame, atr=0.001, direction="BUY", current_price=float(frame["Close"].iloc[-1]),
        spread_pips=1.0
    )
    assert result["entry_level_method"] == "confirmed_H1_pivots_plus_ATR"
    assert result["pullback_buy_price"] > 0
    assert result["breakout_buy_price"] > 0
    assert result["pullback_sell_price"] > 0
    assert result["breakout_sell_price"] > 0
    assert result["entry_buffer_pips"] > 0
    assert result["support_reference"] < result["resistance_reference"]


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
        'expected_move = current_atr * np.sqrt(float(periods_ahead))',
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
        "validation_folds_bss": [0.02, 0.03],
        "validation_folds_bss_mean": 0.025,
        "validation_folds_bss_std": 0.005,
        "probability_calibration": "test_identity",
        "calibration_oof_sample_count": 150,
        "calibrated_validation_brier_score": None,
        "calibrated_validation_log_loss": None,
        "calibrated_validation_sample_count": 0,
        "calibration_gate": 0.0,
        "covariate_drift_score": 0.0,
        "covariate_drift_gate": 1.0,
        "ensemble_model_names": ["xgb", "rf"],
        "model_comparison": {"same_oos_samples": True, "sample_count": 200},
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
    assert payload["data"]["signal"] == "HOLD"
    assert payload["data"]["response_state"] == "quote_unavailable"


def test_h1_gap_register_endpoint_exposes_classifications_without_price_mutation():
    response = client.get("/data-quality/gap-register")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    data = payload["data"]
    assert data["record_count"] == 11
    assert data["is_price_data"] is False
    assert data["mutates_market_history"] is False
    assert sum(data["classification_counts"].values()) == 11
    assert any(row["gap_id"] == "H1GAP-2023-20230222T1500Z" for row in data["records"])
    assert all(float(row["elapsed_hours"]) > 1.05 for row in data["records"])

def test_outcome_snapshot_persists_provenance_and_ignores_duplicate_conflict(monkeypatch):
    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", True)
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(main, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(main, "SUPABASE_KEY", "service-key")
    monkeypatch.setattr(main.requests, "post", fake_post)
    result = main.save_forecast_outcome_snapshot(
        "2026-12-01T10:00:00Z", "2026-12-04T10:00:00Z",
        1.105, 0.63, 72, 72, "Twelve Data",
    )
    assert result["status"] == "saved"
    assert captured["url"].endswith("/forecast_outcome_ledger")
    assert captured["params"]["on_conflict"] == "forecast_origin_utc,horizon_hours,origin_source"
    assert captured["json"]["origin_source"] == "Twelve Data"
    assert captured["json"]["outcome_status"] == "pending"
    assert captured["json"]["probability_up"] == 0.63


def test_outcome_snapshot_rejects_invalid_probability_without_database_write(monkeypatch):
    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", True)
    calls = {"count": 0}

    def fake_post(*args, **kwargs):
        calls["count"] += 1
        raise AssertionError("database must not be called for invalid input")

    monkeypatch.setattr(main, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(main, "SUPABASE_KEY", "service-key")
    monkeypatch.setattr(main.requests, "post", fake_post)
    result = main.save_forecast_outcome_snapshot(
        "2026-12-01T10:00:00Z", "2026-12-04T10:00:00Z",
        1.105, 1.2, 72, 72, "Twelve Data",
    )
    assert result["status"] == "unavailable"
    assert calls["count"] == 0


def test_outcome_snapshot_is_nonfatal_when_supabase_is_not_configured(monkeypatch):
    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", True)
    monkeypatch.setattr(main, "SUPABASE_URL", "")
    monkeypatch.setattr(main, "SUPABASE_KEY", "")
    result = main.save_forecast_outcome_snapshot(
        "2026-12-01T10:00:00Z", "2026-12-04T10:00:00Z",
        1.105, 0.63, 72, 72, "Twelve Data",
    )
    assert result["status"] == "not_configured"



def test_resolver_uses_nth_completed_candle_after_origin_and_same_source(monkeypatch):
    captured = {}

    class FakeResponse:
        def __init__(self, payload=None):
            self.payload = payload or []

        def raise_for_status(self):
            return None

        def json(self):
            return self.payload

    def fake_get(url, **kwargs):
        captured["get"] = kwargs
        return FakeResponse([{
            "forecast_id": "f-123",
            "forecast_origin_utc": "2026-12-01T12:00:00Z",
            "horizon_candles": 2,
            "origin_source": "Twelve Data",
        }])

    def fake_patch(url, **kwargs):
        captured["patch"] = kwargs
        return FakeResponse()

    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", True)
    monkeypatch.setattr(main, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(main, "SUPABASE_KEY", "service-key")
    monkeypatch.setattr(main.requests, "get", fake_get)
    monkeypatch.setattr(main.requests, "patch", fake_patch)
    idx = pd.to_datetime([
        "2026-12-01T12:00:00Z",
        "2026-12-01T13:00:00Z",
        "2026-12-01T14:00:00Z",
        "2026-12-01T15:00:00Z",
    ])
    frame = pd.DataFrame({"Close": [1.10, 1.101, 1.102, 1.103]}, index=idx)
    result = main.resolve_matured_forecast_outcomes(frame, "Twelve Data")
    assert result["resolved_count"] == 1
    assert captured["get"]["params"]["origin_source"] == "eq.Twelve Data"
    assert captured["get"]["params"]["select"] == "forecast_id,forecast_origin_utc,horizon_candles,origin_source"
    assert captured["patch"]["json"]["realized_time_utc"] == "2026-12-01T14:00:00+00:00"
    assert captured["patch"]["json"]["target_price"] == 1.102
    assert captured["patch"]["json"]["outcome_source"] == "Twelve Data"


def test_resolver_is_disabled_by_default_and_does_not_call_database(monkeypatch):
    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", False)
    monkeypatch.setattr(main.requests, "get", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    result = main.resolve_matured_forecast_outcomes(synthetic_ohlc(), "Twelve Data")
    assert result["status"] == "disabled"


def test_forecast_performance_endpoint_fails_closed_when_ledger_disabled(monkeypatch):
    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", False)
    response = client.get("/forecast-performance")
    assert response.status_code == 503


def test_resolver_waits_for_full_bar_horizon_across_market_closure(monkeypatch):
    captured = {}

    class FakeResponse:
        def __init__(self, payload=None):
            self.payload = payload or []
        def raise_for_status(self):
            return None
        def json(self):
            return self.payload

    def fake_get(url, **kwargs):
        captured["get"] = kwargs
        return FakeResponse([{
            "forecast_id": "weekend-case",
            "forecast_origin_utc": "2026-12-04T20:00:00Z",
            "horizon_candles": 3,
            "origin_source": "Twelve Data",
        }])

    def fake_patch(url, **kwargs):
        captured["patch"] = kwargs
        return FakeResponse()

    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", True)
    monkeypatch.setattr(main, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(main, "SUPABASE_KEY", "service-key")
    monkeypatch.setattr(main.requests, "get", fake_get)
    monkeypatch.setattr(main.requests, "patch", fake_patch)
    idx = pd.to_datetime([
        "2026-12-04T20:00:00Z",
        "2026-12-07T00:00:00Z",
        "2026-12-07T01:00:00Z",
        "2026-12-07T02:00:00Z",
    ])
    frame = pd.DataFrame({"Close": [1.10, 1.11, 1.12, 1.13]}, index=idx)
    result = main.resolve_matured_forecast_outcomes(frame, "Twelve Data")
    assert result["resolved_count"] == 1
    assert captured["patch"]["json"]["realized_time_utc"] == "2026-12-07T02:00:00+00:00"
    assert captured["patch"]["json"]["target_price"] == 1.13


def test_resolver_does_not_resolve_until_horizon_bar_exists(monkeypatch):
    class FakeResponse:
        def __init__(self, payload=None):
            self.payload = payload or []
        def raise_for_status(self):
            return None
        def json(self):
            return self.payload

    def fake_get(url, **kwargs):
        return FakeResponse([{
            "forecast_id": "not-yet-matured",
            "forecast_origin_utc": "2026-12-01T12:00:00Z",
            "horizon_candles": 3,
            "origin_source": "Twelve Data",
        }])

    def fail_patch(*args, **kwargs):
        raise AssertionError("forecast must remain pending until all horizon candles exist")

    monkeypatch.setattr(main, "ENABLE_FORECAST_OUTCOME_LEDGER", True)
    monkeypatch.setattr(main, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(main, "SUPABASE_KEY", "service-key")
    monkeypatch.setattr(main.requests, "get", fake_get)
    monkeypatch.setattr(main.requests, "patch", fail_patch)
    idx = pd.to_datetime(["2026-12-01T12:00:00Z", "2026-12-01T13:00:00Z", "2026-12-01T14:00:00Z"])
    frame = pd.DataFrame({"Close": [1.10, 1.11, 1.12]}, index=idx)
    result = main.resolve_matured_forecast_outcomes(frame, "Twelve Data")
    assert result["resolved_count"] == 0
