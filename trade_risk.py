"""Directional lean and ATR-based risk levels for EUR/USD."""
from __future__ import annotations
from typing import Any
import calendar
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if np.isfinite(result) else None


def directional_lean_fields(p_up: Any, validation_pass: bool) -> dict:
    """Expose the model lean independently of the actionable trade signal."""
    p = _number(p_up)
    if p is None or not 0 <= p <= 1:
        return {"directional_lean": None, "lean_confidence": None,
                "lean_strength": None, "lean_validation_status": "unavailable",
                "lean_status": "model unavailable"}
    confidence = max(p, 1.0 - p)
    strength = "weak" if confidence < 0.55 else "moderate" if confidence < 0.60 else "strong"
    return {
        "directional_lean": "BUY" if p >= 0.5 else "SELL",
        "lean_confidence": round(float(confidence), 4),
        "lean_strength": strength,
        "lean_validation_status": "validated" if bool(validation_pass) else "unproven",
        "lean_status": "available",
    }


def completed_daily_ohlc(hourly_ohlc: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Aggregate completed UTC H1 bars into completed D1 candles; merge Sunday into Monday."""
    cols = ["Open", "High", "Low", "Close"]
    if not isinstance(hourly_ohlc, pd.DataFrame) or hourly_ohlc.empty or any(c not in hourly_ohlc for c in cols):
        return pd.DataFrame(columns=cols)
    frame = hourly_ohlc[cols].copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=cols)
    valid = ((frame[cols] > 0).all(axis=1)
             & (frame["High"] >= frame[["Open", "Low", "Close"]].max(axis=1))
             & (frame["Low"] <= frame[["Open", "High", "Close"]].min(axis=1)))
    frame = frame.loc[valid]
    if frame.empty:
        return pd.DataFrame(columns=cols)
    cutoff = pd.Timestamp(as_of) if as_of is not None else frame.index.max() + pd.Timedelta(hours=1)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    frame = frame.loc[(frame.index + pd.Timedelta(hours=1)) <= cutoff].copy()
    if frame.empty:
        return pd.DataFrame(columns=cols)
    labels = frame.index.normalize()
    labels = labels + pd.to_timedelta((frame.index.dayofweek == 6).astype(int), unit="D")
    daily = frame.groupby(labels).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
    daily.index = pd.to_datetime(daily.index, utc=True)
    return daily.loc[(daily.index + pd.Timedelta(days=1)) <= cutoff].dropna(subset=cols)


def wilder_atr(ohlc: pd.DataFrame, period: int = 14) -> float | None:
    """Wilder ATR seeded from period completed true ranges."""
    if period < 1 or not isinstance(ohlc, pd.DataFrame) or len(ohlc) < period:
        return None
    if any(c not in ohlc for c in ("High", "Low", "Close")):
        return None
    high = pd.to_numeric(ohlc["High"], errors="coerce").to_numpy(float)
    low = pd.to_numeric(ohlc["Low"], errors="coerce").to_numpy(float)
    close = pd.to_numeric(ohlc["Close"], errors="coerce").to_numpy(float)
    if not (np.isfinite(high).all() and np.isfinite(low).all() and np.isfinite(close).all()):
        return None
    if np.any(high < low) or np.any(low <= 0) or np.any(close <= 0):
        return None
    tr = np.empty(len(ohlc), dtype=float)
    tr[0] = high[0] - low[0]
    for i in range(1, len(ohlc)):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
    # Seed Wilder ATR from the first 14 completed true ranges.
    atr = float(np.mean(tr[:period]))
    for value in tr[period:]:
        atr = ((period - 1) * atr + float(value)) / period
    return atr if np.isfinite(atr) and atr > 0 else None


def daily_atr_from_hourly(hourly_ohlc: pd.DataFrame, as_of=None, period: int = 14) -> dict:
    daily = completed_daily_ohlc(hourly_ohlc, as_of=as_of)
    value = wilder_atr(daily, period)
    return {
        "value": value, "period": int(period), "timeframe": "D1",
        "method": "Wilder_RMA", "completed_daily_bars": int(len(daily)),
        "as_of_utc": daily.index[-1].isoformat() if not daily.empty else None,
        "status": "available" if value is not None else "unavailable_insufficient_completed_daily_bars",
    }


def trade_levels(side: str, bid: Any, ask: Any, atr: Any,
                 stop_atr: float = 1.0, target_atr: float = 1.5,
                 tick_size: float = 0.00001) -> dict | None:
    """Indicative levels: BUY enters Ask; SELL enters Bid."""
    side = str(side or "").upper()
    bid, ask, atr = _number(bid), _number(ask), _number(atr)
    if side not in ("BUY", "SELL") or bid is None or ask is None or atr is None:
        return None
    if not (0 < bid <= ask and atr > 0):
        return None
    if not np.isfinite([stop_atr, target_atr, tick_size]).all() or min(stop_atr, target_atr, tick_size) <= 0:
        return None
    d = 1.0 if side == "BUY" else -1.0
    entry = ask if side == "BUY" else bid
    snap = lambda x: round(round(x / tick_size) * tick_size, 5)
    entry, stop, target = snap(entry), snap(entry - d * stop_atr * atr), snap(entry + d * target_atr * atr)
    if side == "BUY" and not stop < entry < target:
        return None
    if side == "SELL" and not target < entry < stop:
        return None
    return {"side": side, "entry": entry, "stop_loss": stop, "take_profit": target,
            "atr": round(atr, 6), "atr_timeframe": "D1", "atr_period": 14,
            "stop_atr_multiple": float(stop_atr), "take_profit_atr_multiple": float(target_atr),
            "risk_reward_ratio": float(target_atr / stop_atr),
            "quote_side_used": "ask" if side == "BUY" else "bid", "label": "indicative"}


def trade_ready_gate(entry_candidate_gate: bool, risk_plan: dict | None,
                     liquidity_risk: Any) -> bool:
    """Require a valid entry, complete ATR plan and LOW liquidity-risk state."""
    return bool(
        entry_candidate_gate
        and isinstance(risk_plan, dict)
        and bool(risk_plan)
        and str(liquidity_risk or "").upper() == "LOW"
    )


def execution_alert_signal(signal: Any, trade_ready: bool) -> str:
    """Only expose BUY/SELL to execution alerts after all trade-readiness gates pass."""
    side = str(signal or "").upper()
    return side if bool(trade_ready) and side in ("BUY", "SELL") else "HOLD"


def _record_number(record: dict, key: str) -> float | None:
    return _number(record.get(key))


def _exit_touch(side: str, bar: pd.Series, spread: float, stop: float, target: float):
    """Mid OHLC plus constant half-spread; ambiguous same-bar touches score as SL."""
    half = spread / 2.0
    op, hi, lo = float(bar["Open"]), float(bar["High"]), float(bar["Low"])
    if side == "BUY":
        op, hi, lo = op-half, hi-half, lo-half  # estimated Bid
        if op <= stop: return op, "stop_loss_gap"
        if op >= target: return op, "take_profit_gap"
        if lo <= stop: return stop, "stop_loss"
        if hi >= target: return target, "take_profit"
    else:
        op, hi, lo = op+half, hi+half, lo+half  # estimated Ask
        if op >= stop: return op, "stop_loss_gap"
        if op <= target: return op, "take_profit_gap"
        if hi >= stop: return stop, "stop_loss"
        if lo <= target: return target, "take_profit"
    return None, None



def _metrics(trades: list[dict]) -> dict:
    if not trades:
        return {
            "trade_count": 0, "wins": 0, "losses": 0, "flat": 0,
            "win_rate": None, "win_rate_net": None,
            "total_gross_pips": 0.0, "expectancy_gross_pips": None,
            "total_net_pips": None, "expectancy_net_pips": None,
            "profit_factor": None,
        }
    gross = np.asarray([float(t["gross_pips"]) for t in trades], dtype=float)
    gross_wins = int((gross > 0).sum())
    gross_losses = int((gross < 0).sum())
    gross_flat = int((gross == 0).sum())
    costs_available = all(t.get("net_pips") is not None for t in trades)
    net = np.asarray([float(t["net_pips"]) for t in trades], dtype=float) if costs_available else None
    if net is not None:
        wins, losses, flat = int((net > 0).sum()), int((net < 0).sum()), int((net == 0).sum())
        gross_profit = float(net[net > 0].sum()) if wins else 0.0
        gross_loss = float(-net[net < 0].sum()) if losses else 0.0
        profit_factor = float(gross_profit / gross_loss) if gross_loss else None
        total_net = float(net.sum())
        expectancy_net = float(net.mean())
        net_win_rate = float(wins / (wins + losses)) if wins + losses else None
    else:
        wins, losses, flat = gross_wins, gross_losses, gross_flat
        profit_factor = total_net = expectancy_net = net_win_rate = None
    return {
        "trade_count": len(trades), "wins": wins, "losses": losses, "flat": flat,
        "win_rate": float(gross_wins / (gross_wins + gross_losses)) if gross_wins + gross_losses else None,
        "win_rate_net": net_win_rate,
        "total_gross_pips": float(gross.sum()),
        "expectancy_gross_pips": float(gross.mean()),
        "total_net_pips": total_net, "expectancy_net_pips": expectancy_net,
        "profit_factor": profit_factor,
        "exit_counts": {reason: int(sum(t["exit_reason"].startswith(reason) for t in trades))
                        for reason in ("take_profit", "stop_loss", "time_exit")},
    }


def _simulate_atr_trade(side: str, timestamp: pd.Timestamp, bid: float, ask: float,
                        atr: float, future: pd.DataFrame, expiry: pd.Timestamp,
                        stop_atr: float, target_atr: float,
                        commission_round_turn_pips: float | None,
                        swap_pips_per_24h: float | None) -> dict | None:
    """Simulate one side. Spread is paid only through Bid/Ask entry and exit prices."""
    levels = trade_levels(side, bid, ask, atr, stop_atr, target_atr)
    if levels is None:
        return None
    spread = ask - bid
    exit_price = exit_reason = exit_time = None
    bars_before_expiry = future.loc[future.index < expiry]
    for bar_time, bar in bars_before_expiry.iterrows():
        exit_price, exit_reason = _exit_touch(
            side, bar, spread, levels["stop_loss"], levels["take_profit"]
        )
        if exit_price is not None:
            exit_time = bar_time + pd.Timedelta(hours=1)
            break
    if exit_price is None:
        after_expiry = future.loc[future.index >= expiry]
        if after_expiry.empty:
            return None
        bar_time = after_expiry.index[0]
        mid = float(after_expiry.iloc[0]["Open"])
        exit_price = mid - spread / 2.0 if side == "BUY" else mid + spread / 2.0
        exit_reason, exit_time = "time_exit", bar_time
    sign = 1.0 if side == "BUY" else -1.0
    gross_pips = sign * (float(exit_price) - float(levels["entry"])) * 10000.0
    holding_hours_actual = (pd.Timestamp(exit_time) - timestamp).total_seconds() / 3600
    swap_charge_pips = (
        float(swap_pips_per_24h) * holding_hours_actual / 24.0
        if swap_pips_per_24h is not None else None
    )
    costs_available = commission_round_turn_pips is not None and swap_charge_pips is not None
    net_pips = (
        gross_pips - float(commission_round_turn_pips) - swap_charge_pips
        if costs_available else None
    )
    return {
        "side": side, "entry": levels["entry"], "stop_loss": levels["stop_loss"],
        "take_profit": levels["take_profit"], "exit_price": round(float(exit_price), 5),
        "exit_reason": exit_reason, "exit_timestamp": pd.Timestamp(exit_time).isoformat(),
        "holding_hours_actual": round(holding_hours_actual, 2),
        "spread_pips_accounted_by_quotes": round(spread * 10000.0, 2),
        "gross_pips": round(float(gross_pips), 4),
        "commission_round_turn_pips": commission_round_turn_pips,
        "swap_pips_per_24h": swap_pips_per_24h,
        "swap_charge_pips_prorated": round(float(swap_charge_pips), 4) if swap_charge_pips is not None else None,
        "net_pips": round(float(net_pips), 4) if net_pips is not None else None,
    }



def _paired_block_bootstrap_mean_ci(
    differences: list[float] | np.ndarray,
    block_length: int = 5,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> dict:
    """95% moving-block bootstrap CI for paired mean net-pip edge."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        return {"status": "unavailable_invalid_differences", "sample_count": 0,
                "mean_edge_pips": None, "lower": None, "upper": None}
    n = int(values.size)
    if n < 30 or block_length < 1 or block_length > n or n_bootstrap < 1000:
        return {"status": "insufficient_sample", "sample_count": n,
                "mean_edge_pips": float(values.mean()) if n else None,
                "lower": None, "upper": None}
    rng = np.random.default_rng(seed)
    blocks_per_sample = int(np.ceil(n / block_length))
    max_start = n - block_length + 1
    offsets = np.arange(block_length)
    bootstrap_means = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        starts = rng.integers(0, max_start, size=blocks_per_sample)
        sampled = np.concatenate([values[start + offsets] for start in starts])[:n]
        bootstrap_means[index] = float(sampled.mean())
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "status": "available",
        "sample_count": n,
        "mean_edge_pips": float(values.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "confidence_level": 0.95,
        "method": "paired_moving_block_bootstrap_mean_difference",
        "block_length_origins": block_length,
        "bootstrap_resamples": n_bootstrap,
        "seed": seed,
        "lower_bound_above_zero": bool(lower > 0.0),
    }


def backtest_atr_forecasts(records: list[dict], hourly_ohlc: pd.DataFrame,
                           holding_hours: int = 72, stop_atr: float = 1.0,
                           target_atr: float = 1.5,
                           commission_round_turn_pips: float | None = None,
                           buy_swap_pips_per_24h: float | None = None,
                           sell_swap_pips_per_24h: float | None = None) -> dict:
    """Compare model leans with always-BUY/SELL on identical, non-overlapping origins.

    Strength labels are descriptive groups. Within each group's exact forecast
    timestamps, all three strategies are independently simulated with the same
    ATR multipliers and 72-hour holding limit. Bid/Ask entry and exit prices
    account for spread; no additional spread deduction is made.
    """
    if holding_hours != 72:
        raise ValueError("The initial ATR risk backtest is fixed at 72 hours.")
    if not isinstance(hourly_ohlc, pd.DataFrame) or hourly_ohlc.empty:
        return {"status": "unavailable", "reason": "historical_hourly_ohlc_unavailable", "trade_count": 0}
    frame = hourly_ohlc[["Open", "High", "Low", "Close"]].copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    for column in ("Open", "High", "Low", "Close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
    if frame.empty:
        return {"status": "unavailable", "reason": "historical_hourly_ohlc_unavailable", "trade_count": 0}
    if commission_round_turn_pips is not None and commission_round_turn_pips < 0:
        raise ValueError("Commission must be a non-negative round-turn cost in pips.")
    for value in (buy_swap_pips_per_24h, sell_swap_pips_per_24h):
        if value is not None and not np.isfinite(float(value)):
            raise ValueError("Swap inputs must be finite signed pips per 24 hours.")
    costs_configured = all(value is not None for value in (
        commission_round_turn_pips, buy_swap_pips_per_24h, sell_swap_pips_per_24h
    ))
    ordered = sorted((row for row in records if isinstance(row, dict)),
                     key=lambda row: str(row.get("timestamp", "")))
    skipped = {"missing_direction": 0, "missing_quote_or_atr": 0,
               "overlapping": 0, "not_matured": 0}
    origins = []
    next_origin_allowed = None
    for record in ordered:
        timestamp = pd.to_datetime(record.get("timestamp"), utc=True, errors="coerce")
        if pd.isna(timestamp):
            skipped["missing_direction"] += 1
            continue
        side = str(record.get("directional_lean") or "").upper()
        probability = _record_number(record, "prob_up")
        if side not in ("BUY", "SELL"):
            if probability is None or not 0 <= probability <= 1:
                skipped["missing_direction"] += 1
                continue
            side = "BUY" if probability >= 0.5 else "SELL"
        if next_origin_allowed is not None and timestamp < next_origin_allowed:
            skipped["overlapping"] += 1
            continue
        bid, ask = _record_number(record, "quote_bid"), _record_number(record, "quote_ask")
        atr = _record_number(record, "daily_atr_14")
        if atr is None:
            atr = daily_atr_from_hourly(frame, as_of=timestamp)["value"]
        if bid is None or ask is None or atr is None or bid <= 0 or ask < bid or atr <= 0:
            skipped["missing_quote_or_atr"] += 1
            continue
        expiry = timestamp + pd.Timedelta(hours=holding_hours)
        # All strategies start from the same timestamp list. Wait for a full
        # holding window before opening another origin, even if one strategy
        # exits early; this avoids strategy-dependent sample selection.
        # Yahoo/Twelve Data H1 timestamps label candle opens. A candle opened
        # at the forecast timestamp is fully observable one hour later; do not
        # skip it when the forecast timestamp is exactly on the hour.
        first_full = timestamp.ceil("h")
        future = frame.loc[frame.index >= first_full]
        if future.empty or not (future.index >= expiry).any():
            skipped["not_matured"] += 1
            continue
        strength = str(record.get("lean_strength") or "unclassified").lower()
        if strength not in ("weak", "moderate", "strong"):
            strength = "unclassified"
        origins.append({
            "timestamp": timestamp, "model_side": side, "strength": strength,
            "validation_status": record.get("lean_validation_status", "unknown") or "unknown",
            "bid": bid, "ask": ask, "atr": atr, "expiry": expiry, "future": future,
        })
        next_origin_allowed = timestamp + pd.Timedelta(hours=holding_hours)

    model_trades, buy_trades, sell_trades = [], [], []
    strength_breakdown = {
        key: {"origin_count": 0, "model": [], "always_buy": [], "always_sell": []}
        for key in ("weak", "moderate", "strong", "unclassified")
    }
    for origin in origins:
        timestamp = origin["timestamp"]
        for strategy, side, target in (
            ("model", origin["model_side"], model_trades),
            ("always_buy", "BUY", buy_trades),
            ("always_sell", "SELL", sell_trades),
        ):
            swap = buy_swap_pips_per_24h if side == "BUY" else sell_swap_pips_per_24h
            outcome = _simulate_atr_trade(
                side, timestamp, origin["bid"], origin["ask"], origin["atr"],
                origin["future"], origin["expiry"], stop_atr, target_atr,
                commission_round_turn_pips if costs_configured else None,
                swap if costs_configured else None,
            )
            if outcome is None:
                skipped["not_matured"] += 1
                continue
            trade = {
                "timestamp": timestamp.isoformat(), "strategy": strategy,
                "strength": origin["strength"], "validation_status": origin["validation_status"],
                **outcome,
            }
            target.append(trade)
            strength_breakdown[origin["strength"]][strategy].append(trade)
        strength_breakdown[origin["strength"]]["origin_count"] += 1

    def grouped_metrics(rows):
        validated = [row for row in rows if row["validation_status"] == "validated"]
        unproven = [row for row in rows if row["validation_status"] != "validated"]
        return {"all": _metrics(rows), "validated": _metrics(validated), "unproven": _metrics(unproven)}

    groups_output = {}
    for strength, group in strength_breakdown.items():
        model_times = {trade["timestamp"] for trade in group["model"]}
        buy_times = {trade["timestamp"] for trade in group["always_buy"]}
        sell_times = {trade["timestamp"] for trade in group["always_sell"]}
        groups_output[strength] = {
            "origin_count": group["origin_count"],
            "model": _metrics(group["model"]),
            "always_buy": _metrics(group["always_buy"]),
            "always_sell": _metrics(group["always_sell"]),
            "same_entry_timestamps": model_times == buy_times == sell_times == {
                trade["timestamp"] for trade in group["model"]
            } and len(model_times) == group["origin_count"],
        }
    model_by_time = {row["timestamp"]: row for row in model_trades}
    buy_by_time = {row["timestamp"]: row for row in buy_trades}
    sell_by_time = {row["timestamp"]: row for row in sell_trades}
    model_times = set(model_by_time)
    buy_times = set(buy_by_time)
    sell_times = set(sell_by_time)
    paired_times = sorted(model_times & buy_times & sell_times)
    paired_timestamp_coverage = (
        model_times == buy_times == sell_times
        and len(model_times) == len(origins)
    )
    if costs_configured and paired_times:
        model_minus_buy = [
            float(model_by_time[t]["net_pips"]) - float(buy_by_time[t]["net_pips"])
            for t in paired_times
        ]
        model_minus_sell = [
            float(model_by_time[t]["net_pips"]) - float(sell_by_time[t]["net_pips"])
            for t in paired_times
        ]
        edge_intervals = {
            "model_minus_always_buy": _paired_block_bootstrap_mean_ci(
                model_minus_buy, seed=42
            ),
            "model_minus_always_sell": _paired_block_bootstrap_mean_ci(
                model_minus_sell, seed=43
            ),
            "paired_timestamp_count": len(paired_times),
            "same_complete_timestamps": bool(paired_timestamp_coverage),
        }
    else:
        unavailable = {
            "status": "net_costs_unavailable" if not costs_configured else "no_paired_trades",
            "sample_count": len(paired_times),
            "mean_edge_pips": None, "lower": None, "upper": None,
        }
        edge_intervals = {
            "model_minus_always_buy": dict(unavailable),
            "model_minus_always_sell": dict(unavailable),
            "paired_timestamp_count": len(paired_times),
            "same_complete_timestamps": bool(paired_timestamp_coverage),
        }

    return {
        "status": "evaluated" if origins else "insufficient_matured_forecasts",
        "holding_hours": holding_hours, "stop_atr_multiple": float(stop_atr),
        "target_atr_multiple": float(target_atr),
        "gross_break_even_win_rate_before_costs": float(stop_atr / (stop_atr + target_atr)),
        "origin_count": len(origins),
        "paired_edge_confidence_intervals": edge_intervals,
        "metrics_model_lean": grouped_metrics(model_trades),
        "metrics_all_leans": _metrics(model_trades),
        "metrics_validated_leans": _metrics([row for row in model_trades if row["validation_status"] == "validated"]),
        "metrics_unproven_leans": _metrics([row for row in model_trades if row["validation_status"] != "validated"]),
        "metrics_always_buy": grouped_metrics(buy_trades),
        "metrics_always_sell": grouped_metrics(sell_trades),
        "strength_breakdown": groups_output,
        "skipped": skipped,
        "trades": (model_trades + buy_trades + sell_trades)[-150:],
        "cost_assumptions": {
            "entry": "BUY at Bid/Ask quote Ask; SELL at quote Bid",
            "exit": "BUY exits at estimated Bid; SELL exits at estimated Ask",
            "spread_accounting": "Spread is included once through Bid/Ask entry and exit prices; no additional spread deduction.",
            "commission_round_turn_pips": commission_round_turn_pips,
            "buy_swap_pips_per_24h": buy_swap_pips_per_24h,
            "sell_swap_pips_per_24h": sell_swap_pips_per_24h,
            "swap_method": "Signed per-24h pip rate prorated by actual holding hours; this is an approximation, not exact broker rollover/triple-swap accounting.",
            "net_metrics_available": costs_configured,
            "missing_cost_inputs": [] if costs_configured else [
                key for key, value in (
                    ("commission_round_turn_pips", commission_round_turn_pips),
                    ("buy_swap_pips_per_24h", buy_swap_pips_per_24h),
                    ("sell_swap_pips_per_24h", sell_swap_pips_per_24h),
                ) if value is None
            ],
            "same_candle_stop_and_target": "stop_loss_first",
            "time_exit": "first available H1 open at/after 72 hours",
        },
        "limitations": [
            "BiQuote is indicative and not verified as the user's MT5 execution feed.",
            "The historical H1 file contains mid OHLC; exits convert it to Bid/Ask using the forecast's saved entry spread.",
            "Commission and directional swap are included only when all three explicit cost inputs are supplied; swap is prorated by actual holding hours and does not model broker-specific rollover/triple-swap events.",
            "Weak, moderate and strong are descriptive model groups; each group's BUY/SELL baselines use identical forecast timestamps.",
            "Research replay only; results do not validate model probability or establish profitability.",
        ],
        "minimum_sample_for_interpretation": 100,
    }


def _easter_sunday(year: int) -> dt.date:
    """Gregorian Easter date, used only to flag major FX-centre holidays."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _observed_weekday(year: int, month: int, day: int) -> dt.date:
    """US-style weekday observation for fixed-date bank holidays."""
    value = dt.date(year, month, day)
    if value.weekday() == 5:
        return value - dt.timedelta(days=1)
    if value.weekday() == 6:
        return value + dt.timedelta(days=1)
    return value


def _nth_weekday(year: int, month: int, weekday: int, occurrence: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (occurrence - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    last_day = calendar.monthrange(year, month)[1]
    value = dt.date(year, month, last_day)
    return value - dt.timedelta(days=(value.weekday() - weekday) % 7)


def _fx_holiday_liquidity_flag(local_date: dt.date) -> tuple[str, str | None]:
    """Return a conservative USD/EUR-centre holiday flag; not an event calendar."""
    year = local_date.year
    easter = _easter_sunday(year)
    good_friday = easter - dt.timedelta(days=2)
    easter_monday = easter + dt.timedelta(days=1)

    boxing_day = dt.date(year, 12, 26)
    if boxing_day.weekday() >= 5:
        boxing_day += dt.timedelta(days=7 - boxing_day.weekday())
    high_holidays = {
        _observed_weekday(year, 1, 1): "New Year's Day",
        _observed_weekday(year, 12, 25): "Christmas Day",
        boxing_day: "Boxing Day",
        good_friday: "Good Friday",
    }
    if local_date in high_holidays:
        return "HIGH", high_holidays[local_date]

    thanksgiving = _nth_weekday(year, 11, 3, 4)
    moderate_holidays = {
        dt.date(year, 12, 24): "Christmas Eve",
        dt.date(year, 12, 31): "New Year's Eve",
        dt.date(year, 5, 1): "Labour Day (Europe)",
        easter_monday: "Easter Monday",
        _observed_weekday(year, 7, 4): "US Independence Day",
        _last_weekday(year, 5, 0): "US Memorial Day",
        _nth_weekday(year, 9, 0, 1): "US Labor Day",
        thanksgiving: "US Thanksgiving",
        thanksgiving + dt.timedelta(days=1): "US post-Thanksgiving session",
    }
    if local_date in moderate_holidays:
        return "MODERATE", moderate_holidays[local_date]
    return "LOW", None


def classify_liquidity_risk(
    now_utc=None,
    quote_available: bool | None = None,
    quote_age_seconds: Any = None,
    spread_pips: Any = None,
    candle_age_minutes: Any = None,
) -> dict:
    """Classify session/liquidity conditions independently of scheduled event risk.

    Holiday and FX-session warnings are rule-based calendar proxies. Spread and
    quote age are observable feed-quality proxies, not a consolidated spot-FX
    order-book measurement. Missing quote evidence never becomes LOW risk.
    """
    stamp = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    new_york = stamp.to_pydatetime().astimezone(ZoneInfo("America/New_York"))
    local_date = new_york.date()
    holiday_level, holiday_name = _fx_holiday_liquidity_flag(local_date)

    reasons: list[str] = []
    risk_order = {"LOW": 0, "UNKNOWN": 0, "MODERATE": 1, "HIGH": 2}
    risk = holiday_level
    session_status = "normal_session"

    if holiday_level == "HIGH":
        session_status = "major_holiday"
        reasons.append(
            f"{holiday_name} is a major USD/EUR financial-centre holiday; "
            "thin or very limited EUR/USD liquidity is expected."
        )
    elif holiday_level == "MODERATE":
        session_status = "reduced_liquidity_session"
        reasons.append(
            f"{holiday_name} can reduce participation across major USD/EUR centres."
        )

    # FX normally closes Friday 17:00 New York and reopens Sunday 17:00 New York.
    weekday, hour = new_york.weekday(), new_york.hour
    if weekday == 5 or (weekday == 6 and hour < 17) or (weekday == 4 and hour >= 17):
        risk = "HIGH"
        session_status = "weekly_market_closed"
        reasons.append("The standard OTC FX weekend closure/reopen window is active.")
    elif weekday == 6 and hour >= 17 and risk_order[risk] < risk_order["MODERATE"]:
        risk = "MODERATE"
        session_status = "weekly_reopening"
        reasons.append("The weekly FX session has just reopened; liquidity may be uneven.")

    spread = _number(spread_pips)
    quote_age = _number(quote_age_seconds)
    candle_age = _number(candle_age_minutes)

    if spread is not None:
        if spread > 2.0:
            risk = "HIGH"
            reasons.append(f"The indicative spread is wide ({spread:.2f} pips).")
        elif spread > 1.0 and risk_order[risk] < risk_order["MODERATE"]:
            risk = "MODERATE"
            reasons.append(f"The indicative spread is elevated ({spread:.2f} pips).")

    if quote_available is True and quote_age is not None:
        if quote_age > 45.0:
            if risk_order[risk] < risk_order["MODERATE"]:
                risk = "MODERATE"
            reasons.append(f"The indicative quote is old ({quote_age:.0f} seconds).")
        elif quote_age > 30.0 and risk_order[risk] < risk_order["MODERATE"]:
            risk = "MODERATE"
            reasons.append(f"The indicative quote is ageing ({quote_age:.0f} seconds).")
    elif quote_available is not True and risk_order[risk] < risk_order["MODERATE"]:
        risk = "UNKNOWN"
        session_status = "quote_unavailable"
        reasons.append("A fresh indicative quote is unavailable, so normal liquidity cannot be confirmed.")

    if candle_age is not None and candle_age > 90.0 and risk_order[risk] < risk_order["MODERATE"]:
        risk = "MODERATE"
        reasons.append(f"The latest completed H1 candle is ageing ({candle_age:.0f} minutes).")

    if not reasons:
        reasons.append("No holiday, session, spread or freshness warning was detected by the available proxies.")

    return {
        "risk": risk,
        "reason": " ".join(reasons),
        "session_status": session_status,
        "holiday_name": holiday_name,
        "method": "rule_based_holiday_fx_session_and_indicative_spread_freshness_proxies",
        "order_book_observed": False,
    }
