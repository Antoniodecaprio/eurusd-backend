import numpy as np
import pandas as pd

from trade_risk import (
    backtest_atr_forecasts, completed_daily_ohlc,
    classify_liquidity_risk, directional_lean_fields,
    trade_levels, wilder_atr, _paired_block_bootstrap_mean_ci, trade_ready_gate,
    execution_alert_signal,
)


def test_directional_lean_reports_direction_even_when_unproven():
    result = directional_lean_fields(0.54, validation_pass=False)
    assert result["directional_lean"] == "BUY"
    assert result["lean_confidence"] == 0.54
    assert result["lean_strength"] == "weak"
    assert result["lean_validation_status"] == "unproven"


def test_directional_lean_uses_sell_below_half_and_strength_bands():
    sell = directional_lean_fields(0.46, validation_pass=True)
    moderate = directional_lean_fields(0.57, validation_pass=True)
    strong = directional_lean_fields(0.62, validation_pass=True)
    assert sell["directional_lean"] == "SELL"
    assert sell["lean_confidence"] == 0.54
    assert moderate["lean_strength"] == "moderate"
    assert strong["lean_strength"] == "strong"
    assert strong["lean_validation_status"] == "validated"


def test_missing_or_invalid_probability_is_model_unavailable():
    for value in (None, np.nan, -0.1, 1.1, "invalid"):
        result = directional_lean_fields(value, validation_pass=True)
        assert result["directional_lean"] is None
        assert result["lean_status"] == "model unavailable"
        assert result["lean_validation_status"] == "unavailable"


def test_trade_levels_use_ask_for_buy_and_bid_for_sell():
    buy = trade_levels("BUY", bid=1.10000, ask=1.10010, atr=0.00100)
    sell = trade_levels("SELL", bid=1.10000, ask=1.10010, atr=0.00100)
    assert buy["entry"] == 1.10010
    assert buy["stop_loss"] < buy["entry"] < buy["take_profit"]
    assert sell["entry"] == 1.10000
    assert sell["take_profit"] < sell["entry"] < sell["stop_loss"]


def test_trade_levels_are_unavailable_when_quote_or_atr_is_missing_or_invalid():
    assert trade_levels("BUY", None, 1.1, 0.001) is None
    assert trade_levels("BUY", 1.1, None, 0.001) is None
    assert trade_levels("BUY", 1.1, 1.1001, None) is None
    assert trade_levels("BUY", 1.1002, 1.1001, 0.001) is None
    assert trade_levels("SELL", 1.1, 1.1001, 0) is None


def test_sunday_session_is_merged_into_monday_and_only_completed_days_are_used():
    idx = pd.date_range("2026-01-04 20:00", "2026-01-05 23:00", freq="h", tz="UTC")
    values = np.arange(len(idx), dtype=float)
    frame = pd.DataFrame({"Open": 1.10 + values*0.00001, "High": 1.101 + values*0.00001,
                          "Low": 1.099 + values*0.00001, "Close": 1.10 + values*0.00001}, index=idx)
    completed = completed_daily_ohlc(frame, as_of=pd.Timestamp("2026-01-06 00:00", tz="UTC"))
    assert pd.Timestamp("2026-01-05 00:00", tz="UTC") in completed.index
    monday = completed.loc[pd.Timestamp("2026-01-05 00:00", tz="UTC")]
    assert monday["Open"] == frame.loc[pd.Timestamp("2026-01-04 20:00", tz="UTC"), "Open"]
    assert monday["High"] == frame["High"].max()
    partial = completed_daily_ohlc(frame, as_of=pd.Timestamp("2026-01-05 12:00", tz="UTC"))
    assert pd.Timestamp("2026-01-05 00:00", tz="UTC") not in partial.index


def test_wilder_atr_uses_all_first_fourteen_completed_true_ranges():
    idx = pd.date_range("2026-01-01", periods=14, freq="D", tz="UTC")
    frame = pd.DataFrame({"High": 1.11, "Low": 1.09, "Close": 1.10}, index=idx)
    assert wilder_atr(frame.iloc[:13], period=14) is None
    assert np.isclose(wilder_atr(frame, period=14), 0.02)


def test_backtest_applies_stop_first_when_one_hour_touches_both_levels():
    timestamp = pd.Timestamp("2026-01-01 12:10", tz="UTC")
    idx = pd.date_range("2026-01-01 13:00", periods=75, freq="h", tz="UTC")
    frame = pd.DataFrame({"Open": np.full(len(idx), 1.10010),
                          "High": np.full(len(idx), 1.10300), "Low": np.full(len(idx), 1.09700),
                          "Close": np.full(len(idx), 1.10010)}, index=idx)
    record = {"timestamp": timestamp.isoformat(), "directional_lean": "BUY",
              "lean_validation_status": "validated", "quote_bid": 1.10000,
              "quote_ask": 1.10010, "daily_atr_14": 0.001}
    result = backtest_atr_forecasts([record], frame)
    assert result["metrics_all_leans"]["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "stop_loss"


def test_backtest_skips_missing_quote_and_reports_no_trades():
    result = backtest_atr_forecasts(
        [{"timestamp": "2026-01-01T12:00:00Z", "directional_lean": "SELL", "daily_atr_14": 0.001}],
        pd.DataFrame({"Open": [1.1], "High": [1.2], "Low": [1.0], "Close": [1.1]},
                     index=pd.to_datetime(["2026-01-01T13:00:00Z"])),
    )
    assert result["status"] == "insufficient_matured_forecasts"
    assert result["skipped"]["missing_quote_or_atr"] == 1


def test_strength_groups_compare_all_strategies_on_identical_origins_and_account_spread_once():
    timestamp = pd.Timestamp("2026-01-01 12:10", tz="UTC")
    idx = pd.date_range("2026-01-01 13:00", periods=80, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "Open": np.full(len(idx), 1.10010),
        "High": np.full(len(idx), 1.10100),
        "Low": np.full(len(idx), 1.09900),
        "Close": np.full(len(idx), 1.10010),
    }, index=idx)
    records = [{
        "timestamp": timestamp.isoformat(), "directional_lean": "BUY",
        "prob_up": 0.56, "lean_strength": "moderate",
        "lean_validation_status": "unproven", "quote_bid": 1.10000,
        "quote_ask": 1.10010, "daily_atr_14": 0.001,
    }]
    result = backtest_atr_forecasts(
        records, frame, commission_round_turn_pips=0.8,
        buy_swap_pips_per_24h=0.2, sell_swap_pips_per_24h=0.4,
    )
    group = result["strength_breakdown"]["moderate"]
    assert group["origin_count"] == 1
    assert group["same_entry_timestamps"] is True
    assert group["model"]["trade_count"] == 1
    assert group["always_buy"]["trade_count"] == 1
    assert group["always_sell"]["trade_count"] == 1
    buy_trade = result["metrics_always_buy"]["all"]
    trade = result["trades"]
    model = next(row for row in trade if row["strategy"] == "model")
    assert np.isclose(model["net_pips"], model["gross_pips"] - 0.8 - model["swap_charge_pips_prorated"])
    assert np.isclose(model["swap_charge_pips_prorated"], 0.2 * model["holding_hours_actual"] / 24.0, atol=0.0001)
    assert result["cost_assumptions"]["spread_accounting"].startswith("Spread is included once")
    assert result["cost_assumptions"]["net_metrics_available"] is True


def test_backtest_does_not_report_net_results_without_explicit_commission_and_both_swaps():
    timestamp = pd.Timestamp("2026-01-01 12:10", tz="UTC")
    idx = pd.date_range("2026-01-01 13:00", periods=80, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "Open": np.full(len(idx), 1.10010), "High": np.full(len(idx), 1.10100),
        "Low": np.full(len(idx), 1.09900), "Close": np.full(len(idx), 1.10010),
    }, index=idx)
    record = {"timestamp": timestamp.isoformat(), "directional_lean": "SELL",
              "lean_strength": "weak", "quote_bid": 1.10000,
              "quote_ask": 1.10010, "daily_atr_14": 0.001}
    result = backtest_atr_forecasts([record], frame)
    assert result["cost_assumptions"]["net_metrics_available"] is False
    assert result["metrics_all_leans"]["total_net_pips"] is None
    assert result["metrics_all_leans"]["total_gross_pips"] is not None


def test_backtest_includes_h1_bar_opened_at_exact_forecast_timestamp():
    timestamp = pd.Timestamp("2026-01-01 13:00", tz="UTC")
    idx = pd.date_range("2026-01-01 13:00", periods=74, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "Open": np.full(len(idx), 1.10010),
        "High": np.full(len(idx), 1.10300),
        "Low": np.full(len(idx), 1.09700),
        "Close": np.full(len(idx), 1.10010),
    }, index=idx)
    record = {
        "timestamp": timestamp.isoformat(), "directional_lean": "BUY",
        "lean_validation_status": "unproven", "quote_bid": 1.10000,
        "quote_ask": 1.10010, "daily_atr_14": 0.001,
    }
    result = backtest_atr_forecasts([record], frame)
    assert result["metrics_all_leans"]["trade_count"] == 1
    assert result["trades"][0]["exit_reason"] == "stop_loss"
    assert result["trades"][0]["exit_timestamp"] == "2026-01-01T14:00:00+00:00"



def test_paired_block_bootstrap_ci_detects_positive_and_negative_edge():
    rng = np.random.default_rng(20261217)
    positive = 1.2 + rng.normal(0.0, 0.15, 160)
    negative = -0.8 + rng.normal(0.0, 0.15, 160)

    positive_ci = _paired_block_bootstrap_mean_ci(positive, seed=42)
    negative_ci = _paired_block_bootstrap_mean_ci(negative, seed=42)

    assert positive_ci["status"] == "available"
    assert positive_ci["confidence_level"] == 0.95
    assert positive_ci["lower"] > 0.0
    assert positive_ci["lower_bound_above_zero"] is True
    assert negative_ci["status"] == "available"
    assert negative_ci["upper"] < 0.0


def test_paired_block_bootstrap_ci_refuses_small_or_invalid_samples():
    assert _paired_block_bootstrap_mean_ci([0.1] * 29)["status"] == "insufficient_sample"
    invalid = _paired_block_bootstrap_mean_ci([0.1, np.nan, 0.2])
    assert invalid["status"] == "unavailable_invalid_differences"



def test_christmas_liquidity_risk_is_high_even_with_low_spread_and_fresh_quote():
    result = classify_liquidity_risk(
        now_utc="2026-12-25T12:00:00Z",
        quote_available=True,
        quote_age_seconds=5,
        spread_pips=0.4,
        candle_age_minutes=60,
    )
    assert result["risk"] == "HIGH"
    assert result["holiday_name"] == "Christmas Day"
    assert result["session_status"] == "major_holiday"
    assert result["order_book_observed"] is False
    assert "major USD/EUR financial-centre holiday" in result["reason"]


def test_normal_session_needs_fresh_quote_before_liquidity_can_be_low():
    normal = classify_liquidity_risk(
        now_utc="2026-01-14T15:00:00Z",
        quote_available=True,
        quote_age_seconds=10,
        spread_pips=0.4,
        candle_age_minutes=60,
    )
    missing_quote = classify_liquidity_risk(
        now_utc="2026-01-14T15:00:00Z",
        quote_available=False,
        quote_age_seconds=None,
        spread_pips=None,
        candle_age_minutes=60,
    )
    assert normal["risk"] == "LOW"
    assert missing_quote["risk"] == "UNKNOWN"
    assert missing_quote["session_status"] == "quote_unavailable"


def test_spread_and_weekend_sessions_raise_liquidity_risk_independently():
    wide_spread = classify_liquidity_risk(
        now_utc="2026-01-14T15:00:00Z",
        quote_available=True,
        quote_age_seconds=5,
        spread_pips=2.5,
        candle_age_minutes=60,
    )
    weekend = classify_liquidity_risk(
        now_utc="2026-01-10T15:00:00Z",
        quote_available=False,
        quote_age_seconds=None,
        spread_pips=None,
        candle_age_minutes=None,
    )
    assert wide_spread["risk"] == "HIGH"
    assert weekend["risk"] == "HIGH"
    assert weekend["session_status"] == "weekly_market_closed"

def test_trade_ready_requires_complete_atr_plan_and_low_liquidity():
    plan = {"entry": 1.1001, "stop_loss": 1.0991, "take_profit": 1.1016}
    assert trade_ready_gate(True, plan, "LOW")
    assert not trade_ready_gate(True, plan, "MODERATE")
    assert not trade_ready_gate(True, plan, "HIGH")
    assert not trade_ready_gate(True, plan, "UNKNOWN")
    assert not trade_ready_gate(False, plan, "LOW")
    assert not trade_ready_gate(True, None, "LOW")
    assert not trade_ready_gate(True, {}, "LOW")

def test_execution_alerts_never_emit_buy_or_sell_without_trade_readiness():
    assert execution_alert_signal("BUY", False) == "HOLD"
    assert execution_alert_signal("SELL", False) == "HOLD"
    assert execution_alert_signal("HOLD", True) == "HOLD"
    assert execution_alert_signal("BUY", True) == "BUY"
    assert execution_alert_signal("SELL", True) == "SELL"
