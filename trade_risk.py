"""Directional lean and ATR-based risk levels for EUR/USD."""
from __future__ import annotations
from typing import Any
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
        return {"trade_count": 0, "wins": 0, "losses": 0, "flat": 0,
                "win_rate": None, "total_net_pips": 0.0,
                "expectancy_net_pips": None, "profit_factor": None}
    vals = np.asarray([t["net_pips"] for t in trades], dtype=float)
    wins, losses, flat = int((vals > 0).sum()), int((vals < 0).sum()), int((vals == 0).sum())
    gw = float(vals[vals > 0].sum()) if wins else 0.0
    gl = float(-vals[vals < 0].sum()) if losses else 0.0
    return {"trade_count": len(trades), "wins": wins, "losses": losses, "flat": flat,
            "win_rate": float(wins/(wins+losses)) if wins+losses else None,
            "total_net_pips": float(vals.sum()), "expectancy_net_pips": float(vals.mean()),
            "profit_factor": float(gw/gl) if gl else float("inf") if gw else None,
            "exit_counts": {r: int(sum(t["exit_reason"].startswith(r) for t in trades))
                            for r in ("take_profit", "stop_loss", "time_exit")}}


def backtest_atr_forecasts(records: list[dict], hourly_ohlc: pd.DataFrame,
                           holding_hours: int = 72, stop_atr: float = 1.0,
                           target_atr: float = 1.5) -> dict:
    """Research replay of journaled leans; uses non-overlapping positions and 72h time exits."""
    if holding_hours != 72:
        raise ValueError("The initial ATR risk backtest is fixed at 72 hours.")
    if not isinstance(hourly_ohlc, pd.DataFrame) or hourly_ohlc.empty:
        return {"status": "unavailable", "reason": "historical_hourly_ohlc_unavailable", "trade_count": 0}
    frame = hourly_ohlc[["Open", "High", "Low", "Close"]].copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    if frame.empty:
        return {"status": "unavailable", "reason": "historical_hourly_ohlc_unavailable", "trade_count": 0}
    ordered = sorted((r for r in records if isinstance(r, dict)), key=lambda r: str(r.get("timestamp", "")))
    trades, skipped = [], {"missing_direction": 0, "missing_quote_or_atr": 0, "overlapping": 0, "not_matured": 0}
    next_entry_allowed = None
    for record in ordered:
        side = str(record.get("directional_lean") or "").upper()
        if side not in ("BUY", "SELL"):
            p = _record_number(record, "prob_up")
            if p is None or not 0 <= p <= 1:
                skipped["missing_direction"] += 1
                continue
            side = "BUY" if p >= 0.5 else "SELL"
        timestamp = pd.to_datetime(record.get("timestamp"), utc=True, errors="coerce")
        if pd.isna(timestamp):
            skipped["missing_direction"] += 1
            continue
        if next_entry_allowed is not None and timestamp < next_entry_allowed:
            skipped["overlapping"] += 1
            continue
        bid, ask = _record_number(record, "quote_bid"), _record_number(record, "quote_ask")
        atr = _record_number(record, "daily_atr_14")
        if atr is None:
            atr = daily_atr_from_hourly(frame, as_of=timestamp)["value"]
        levels = trade_levels(side, bid, ask, atr, stop_atr, target_atr)
        if levels is None:
            skipped["missing_quote_or_atr"] += 1
            continue
        spread = ask - bid
        expiry = timestamp + pd.Timedelta(hours=72)
        # Do not use any of the H1 candle already forming when the forecast was issued.
        first_full = timestamp.floor("h") + pd.Timedelta(hours=1)
        future = frame.loc[(frame.index >= first_full) & (frame.index < expiry)]
        exit_price = exit_reason = exit_time = None
        for bar_time, bar in future.iterrows():
            exit_price, exit_reason = _exit_touch(side, bar, spread, levels["stop_loss"], levels["take_profit"])
            if exit_price is not None:
                exit_time = bar_time + pd.Timedelta(hours=1)
                break
        if exit_price is None:
            after_expiry = frame.loc[frame.index >= expiry]
            if after_expiry.empty:
                skipped["not_matured"] += 1
                continue
            bar_time = after_expiry.index[0]
            mid = float(after_expiry.iloc[0]["Open"])
            exit_price = mid-spread/2 if side == "BUY" else mid+spread/2
            exit_reason, exit_time = "time_exit", bar_time
        sign = 1.0 if side == "BUY" else -1.0
        net_pips = sign * (float(exit_price)-float(levels["entry"])) * 10000.0
        trades.append({"timestamp": timestamp.isoformat(), "side": side,
                       "validation_status": record.get("lean_validation_status", "unknown") or "unknown",
                       "entry": levels["entry"], "stop_loss": levels["stop_loss"],
                       "take_profit": levels["take_profit"], "exit_price": round(float(exit_price), 5),
                       "exit_reason": exit_reason, "exit_timestamp": pd.Timestamp(exit_time).isoformat(),
                       "holding_hours_actual": round((pd.Timestamp(exit_time)-timestamp).total_seconds()/3600, 2),
                       "spread_pips_assumed": round(spread*10000, 2), "net_pips": round(float(net_pips), 2)})
        next_entry_allowed = pd.Timestamp(exit_time)
    validated = [t for t in trades if t["validation_status"] == "validated"]
    unproven = [t for t in trades if t["validation_status"] != "validated"]
    return {"status": "evaluated" if trades else "insufficient_matured_forecasts",
            "holding_hours": 72, "stop_atr_multiple": float(stop_atr),
            "target_atr_multiple": float(target_atr),
            "gross_break_even_win_rate_before_costs": float(stop_atr/(stop_atr+target_atr)),
            "metrics_all_leans": _metrics(trades), "metrics_validated_leans": _metrics(validated),
            "metrics_unproven_leans": _metrics(unproven), "skipped": skipped, "trades": trades[-100:],
            "cost_assumptions": {"entry": "BUY at saved Ask; SELL at saved Bid",
                "exit": "BUY closed at estimated Bid; SELL closed at estimated Ask",
                "historical_exit_spread": "entry snapshot spread held constant during trade",
                "commission_included": False, "swap_or_financing_included": False,
                "same_candle_stop_and_target": "stop_loss_first",
                "time_exit": "first available H1 open at/after 72 hours"},
            "limitations": ["BiQuote is indicative and not verified as the user's MT5 execution feed.",
                "H1 OHLC has no historical bid/ask; exit prices use the entry spread as an approximation.",
                "Commission and swap/financing are not included because broker-specific historical charges are unavailable.",
                "Research replay only; results do not validate model probability or establish profitability."],
            "minimum_sample_for_interpretation": 30,
            "sample_interpretation": "Do not compare or optimize multipliers until at least 30 matured non-overlapping forecasts are available."}
