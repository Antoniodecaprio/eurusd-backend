"""Descriptive technical context for V6 forecast paths.

Indicators are reported as features, not independent directional votes. All
calculations use completed OHLC candles supplied by the caller.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from .bybit_market_data import fetch_candles as fetch_bybit_candles
from .data_quality import normalise_candles, resample_completed
from .twelvedata import fetch_candles as fetch_twelvedata_candles


class TechnicalFeatureError(ValueError):
    """Invalid or insufficient OHLC input."""


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    result = 100 - 100 / (1 + rs)
    result = result.mask((loss == 0) & (gain > 0), 100.0)
    result = result.mask((gain == 0) & (loss > 0), 0.0)
    return result


def build_technical_context(candles: pd.DataFrame) -> dict[str, Any]:
    """Calculate trend, momentum, volatility and reversal context without voting.

    Expects chronological completed candles with high, low and close. Values
    are descriptive and must not be interpreted as calibrated probabilities.
    """
    required = {"high", "low", "close"}
    if candles is None or not isinstance(candles, pd.DataFrame) or not required.issubset(candles.columns):
        raise TechnicalFeatureError("ohlc_requires_high_low_close_columns")
    frame = candles.copy().sort_index()
    for col in required:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=list(required))
    frame = frame.loc[(frame["close"] > 0) & (frame["high"] >= frame["low"])]
    if len(frame) < 60:
        raise TechnicalFeatureError("technical_context_requires_at_least_60_valid_candles")

    high, low, close = frame["high"], frame["low"], frame["close"]
    previous_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False, min_periods=200).mean()
    rsi = _rsi(close)
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_safe = atr.replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr_safe
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_upper, bb_lower = bb_mid + 2 * bb_std, bb_mid - 2 * bb_std
    price = float(close.iloc[-1])
    atr_now = float(atr.iloc[-1])
    if not np.isfinite([price, atr_now]).all() or atr_now <= 0:
        raise TechnicalFeatureError("technical_indicators_not_estimable")

    def value(series: pd.Series) -> float | None:
        item = series.iloc[-1]
        return float(item) if pd.notna(item) and np.isfinite(item) else None

    e20, e50, e200 = value(ema20), value(ema50), value(ema200)
    rsi_now, adx_now = value(rsi), value(adx)
    pdi, mdi = value(plus_di), value(minus_di)
    hist_now, hist_prev = value(macd_hist), value(macd_hist.iloc[:-1])
    upper, lower = value(bb_upper), value(bb_lower)
    bb_width = ((upper - lower) / price) if upper is not None and lower is not None else None
    atr_pct = atr_now / price
    atr_history = atr.dropna().tail(100)
    atr_percentile = float((atr_history <= atr_now).mean()) if len(atr_history) >= 20 else None

    aligned_up = bool(e20 is not None and e50 is not None and price > e20 > e50)
    aligned_down = bool(e20 is not None and e50 is not None and price < e20 < e50)
    long_term_up = bool(e200 is not None and price > e200)
    long_term_down = bool(e200 is not None and price < e200)
    if aligned_up and long_term_up:
        trend_state = "bullish_alignment"
    elif aligned_down and long_term_down:
        trend_state = "bearish_alignment"
    elif aligned_up or aligned_down:
        trend_state = "mixed_timeframe_alignment"
    else:
        trend_state = "range_or_transition"

    # Trend strength is an ADX descriptor, not a probability of continuation.
    trend_strength = (
        "strong" if adx_now is not None and adx_now >= 25
        else "developing" if adx_now is not None and adx_now >= 18
        else "weak_or_ranging" if adx_now is not None else "unavailable"
    )
    reversal_flags = []
    if rsi_now is not None and (rsi_now >= 70 or rsi_now <= 30):
        reversal_flags.append("rsi_extreme")
    if upper is not None and price >= upper:
        reversal_flags.append("upper_bollinger_extension")
    if lower is not None and price <= lower:
        reversal_flags.append("lower_bollinger_extension")
    if hist_now is not None and hist_prev is not None and hist_now * hist_prev < 0:
        reversal_flags.append("macd_histogram_zero_cross")
    if e20 is not None and abs(price - e20) >= 2 * atr_now:
        reversal_flags.append("price_extended_from_ema20")

    return {
        "status": "descriptive_only",
        "calibration": "technical indicators are not probabilities and do not independently generate a trade signal",
        "latest_completed_candle": frame.index[-1].isoformat() if hasattr(frame.index[-1], "isoformat") else str(frame.index[-1]),
        "price": price,
        "trend": {
            "state": trend_state,
            "strength": trend_strength,
            "adx_14": adx_now,
            "plus_di_14": pdi,
            "minus_di_14": mdi,
            "ema_20": e20,
            "ema_50": e50,
            "ema_200": e200,
            "ema_alignment_up": aligned_up,
            "ema_alignment_down": aligned_down,
        },
        "momentum": {
            "rsi_14": rsi_now,
            "macd": value(macd_line),
            "macd_signal": value(macd_signal),
            "macd_histogram": hist_now,
        },
        "volatility": {
            "atr_14_price": atr_now,
            "atr_14_pips": atr_now * 10000.0,
            "atr_fraction": atr_pct,
            "atr_percentile_100": atr_percentile,
            "bollinger_upper_20_2": upper,
            "bollinger_lower_20_2": lower,
            "bollinger_width_fraction": bb_width,
        },
        "reversal_risk_flags": reversal_flags,
        "reversal_risk_state": "elevated_context" if reversal_flags else "no_extreme_flag",
        "lookback_candles": int(len(frame)),
    }


# ---------------------------------------------------------------------------
# Chart-analysis extension: causal indicators, confirmed structure and
# automatically derived Fibonacci levels. This router is independent from
# the forecast-path calculation so optional chart analysis can fail alone.
# ---------------------------------------------------------------------------
chart_router = APIRouter()
_PIP_SIZE = 0.0001


def _chart_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    return out.mask((loss == 0) & (gain > 0), 100.0).mask((gain == 0) & (loss > 0), 0.0)


def _chart_indicators(frame: pd.DataFrame) -> tuple[dict[str, Any], dict[str, pd.Series]]:
    """Calculate common chart studies; volume studies are conditional on data."""
    o, h, l, c = (frame[x] for x in ("open", "high", "low", "close"))
    prev = c.shift()
    tr = pd.concat([h-l, (h-prev).abs(), (l-prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    ema = {n: c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (20, 50, 200)}
    sma = {n: c.rolling(n, min_periods=n).mean() for n in (20, 50)}
    wma = c.rolling(20).apply(lambda x: float(np.dot(x, np.arange(1, 21))/210.0), raw=True)
    rsi = _chart_rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    up, down = h.diff(), -l.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_di = 100*plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()/atr.replace(0, np.nan)
    minus_di = 100*minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean()/atr.replace(0, np.nan)
    dx = 100*(plus_di-minus_di).abs()/(plus_di+minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    stoch_k = 100*(c-l.rolling(14).min())/(h.rolling(14).max()-l.rolling(14).min()).replace(0, np.nan)
    stoch_d = stoch_k.rolling(3).mean()
    typical = (h+l+c)/3
    typical_mean = typical.rolling(20).mean()
    typical_mad = typical.rolling(20).apply(lambda x: float(np.mean(np.abs(x-np.mean(x)))), raw=True)
    cci = (typical-typical_mean)/(0.015*typical_mad.replace(0, np.nan))
    bb_mid, bb_std = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    bb_upper, bb_lower = bb_mid+2*bb_std, bb_mid-2*bb_std
    kel_mid = c.ewm(span=20, adjust=False).mean()
    kel_upper, kel_lower = kel_mid+2*atr, kel_mid-2*atr
    don_upper, don_lower = h.rolling(20).max(), l.rolling(20).min()
    tenkan = (h.rolling(9).max()+l.rolling(9).min())/2
    kijun = (h.rolling(26).max()+l.rolling(26).min())/2
    span_a, span_b = (tenkan+kijun)/2, (h.rolling(52).max()+l.rolling(52).min())/2
    # Parabolic SAR. State updates use current and prior bars only.
    sar_values = np.full(len(frame), np.nan)
    if len(frame) > 2:
        bull = bool(c.iloc[1] >= c.iloc[0])
        ep = float(h.iloc[:2].max() if bull else l.iloc[:2].min())
        sar_values[1] = float(l.iloc[:2].min() if bull else h.iloc[:2].max())
        af, step, cap = 0.02, 0.02, 0.20
        for i in range(2, len(frame)):
            candidate = sar_values[i-1] + af*(ep-sar_values[i-1])
            if bull:
                candidate = min(candidate, float(l.iloc[i-1]), float(l.iloc[i-2]))
                if float(l.iloc[i]) < candidate:
                    bull, candidate, ep, af = False, ep, float(l.iloc[i]), step
                elif float(h.iloc[i]) > ep:
                    ep, af = float(h.iloc[i]), min(cap, af+step)
            else:
                candidate = max(candidate, float(h.iloc[i-1]), float(h.iloc[i-2]))
                if float(h.iloc[i]) > candidate:
                    bull, candidate, ep, af = True, ep, float(h.iloc[i]), step
                elif float(l.iloc[i]) < ep:
                    ep, af = float(l.iloc[i]), min(cap, af+step)
            sar_values[i] = candidate
    series = {
        "sma_20":sma[20], "sma_50":sma[50], "wma_20":wma,
        "ema_20":ema[20], "ema_50":ema[50], "ema_200":ema[200],
        "rsi_14":rsi, "macd":macd, "macd_signal":macd_signal, "macd_histogram":macd-macd_signal,
        "adx_14":adx, "plus_di_14":plus_di, "minus_di_14":minus_di,
        "stochastic_k_14":stoch_k, "stochastic_d_3":stoch_d, "cci_20":cci, "atr_14":atr,
        "bollinger_upper_20_2":bb_upper, "bollinger_middle_20":bb_mid, "bollinger_lower_20_2":bb_lower,
        "keltner_upper_20_2atr":kel_upper, "keltner_middle_20":kel_mid, "keltner_lower_20_2atr":kel_lower,
        "donchian_upper_20":don_upper, "donchian_lower_20":don_lower,
        "ichimoku_tenkan_9":tenkan, "ichimoku_kijun_26":kijun,
        "ichimoku_span_a_unshifted":span_a, "ichimoku_span_b_unshifted":span_b,
        "parabolic_sar":pd.Series(sar_values, index=frame.index),
    }
    volume_note = "unavailable: provider supplied no volume field"
    volume_profile = None
    if "volume" in frame:
        volume = pd.to_numeric(frame["volume"], errors="coerce")
        if volume.notna().sum() >= 20 and (volume.dropna() >= 0).all():
            volume = volume.fillna(0)
            vwap = (typical*volume).rolling(24).sum()/volume.rolling(24).sum().replace(0, np.nan)
            series["rolling_vwap_24"] = vwap
            volume_note = "provider volume supplied; semantics are source-dependent and not consolidated spot-FX volume"
            valid = volume > 0
            if valid.sum() >= 20:
                hist, edges = np.histogram(c[valid], bins=24, weights=volume[valid])
                volume_profile = [{"lower":float(edges[i]),"upper":float(edges[i+1]),"volume":float(hist[i])} for i in range(len(hist))]
    latest = {}
    for name, values in series.items():
        v = values.iloc[-1]
        latest[name] = float(v) if pd.notna(v) and np.isfinite(v) else None
    latest["volume_semantics"] = volume_note
    latest["volume_profile_24_bins"] = volume_profile
    return latest, series


def _confirmed_chart_swings(frame: pd.DataFrame, left: int = 3, right: int = 3) -> list[dict[str, Any]]:
    """Fractal pivots are only emitted after right-side bars have completed."""
    highs, lows = frame.high.to_numpy(), frame.low.to_numpy()
    found = []
    for i in range(left, len(frame)-right):
        hs, ls = highs[i-left:i+right+1], lows[i-left:i+right+1]
        is_high = highs[i] == np.max(hs) and np.count_nonzero(hs == highs[i]) == 1
        is_low = lows[i] == np.min(ls) and np.count_nonzero(ls == lows[i]) == 1
        if is_high or is_low:
            found.append({
                "type":"swing_high" if is_high else "swing_low",
                "price":float(highs[i] if is_high else lows[i]),
                "pivot_time":frame.index[i].isoformat(),
                "confirmed_at":frame.index[i+right].isoformat(),
                "left_bars":left,"right_bars":right,"bars_to_confirmation":right,
            })
    return found


def _chart_structure_fibonacci(frame: pd.DataFrame, swings: list[dict[str, Any]]) -> dict[str, Any]:
    highs=[s for s in swings if s["type"]=="swing_high"]
    lows=[s for s in swings if s["type"]=="swing_low"]
    high=highs[-1] if highs else None
    low=lows[-1] if lows else None
    close=float(frame.close.iloc[-1])
    state="range_or_unconfirmed"
    prior_trend="unclassified"
    if len(highs)>1 and len(lows)>1:
        prior_high, prior_low=highs[-2], lows[-2]
        if high and low and high["price"] < prior_high["price"] and low["price"] < prior_low["price"]:
            prior_trend="bearish"
            state="lower_high_lower_low"
        elif high and low and high["price"] > prior_high["price"] and low["price"] > prior_low["price"]:
            prior_trend="bullish"
            state="higher_high_higher_low"
    structure_event="none"
    if high and low:
        if close > high["price"]:
            structure_event="bullish_change_of_character" if prior_trend=="bearish" else "bullish_break_of_structure"
            state=structure_event
        elif close < low["price"]:
            structure_event="bearish_change_of_character" if prior_trend=="bullish" else "bearish_break_of_structure"
            state=structure_event
    fib=None
    if high and low and high["pivot_time"] != low["pivot_time"]:
        lo,hi=sorted((low["price"],high["price"]))
        span=hi-lo
        if span>0:
            upswing=low["pivot_time"] < high["pivot_time"]
            ratios=(0.0,0.236,0.382,0.5,0.618,0.786,1.0)
            fib={
                "status":"descriptive_swing_levels",
                "direction":"upswing" if upswing else "downswing",
                "swing_low":low,"swing_high":high,
                "retracements":[
                    {"ratio":r,"price":float(hi-r*span if upswing else lo+r*span),
                     "distance_from_close_pips":float(((hi-r*span if upswing else lo+r*span)-close)/_PIP_SIZE)}
                    for r in ratios
                ],
                "extensions":[
                    {"ratio":r,"price":float(lo+r*span if upswing else hi-r*span)}
                    for r in (1.272,1.414,1.618,2.0,2.618)
                ],
                "warning":"Levels are descriptive projections from confirmed swings, not calibrated support, resistance or price targets.",
            }
    # Cluster only confirmed swing prices. The tolerance scales with current
    # ATR, while every constituent pivot remains available for audit.
    prev_close=frame.close.shift()
    tr=pd.concat([frame.high-frame.low,(frame.high-prev_close).abs(),(frame.low-prev_close).abs()],axis=1).max(axis=1)
    atr=float(tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean().iloc[-1])
    tolerance=max(0.15*atr, 1.0*_PIP_SIZE) if np.isfinite(atr) else 1.0*_PIP_SIZE
    clusters=[]
    for swing in swings[-80:]:
        price=float(swing["price"])
        match=next((cluster for cluster in clusters if abs(float(np.mean(cluster["prices"]))-price)<=tolerance),None)
        if match is None:
            clusters.append({"prices":[price],"types":[swing["type"]],"confirmed_at":[swing["confirmed_at"]]})
        else:
            match["prices"].append(price)
            match["types"].append(swing["type"])
            match["confirmed_at"].append(swing["confirmed_at"])
    levels=[]
    for cluster in clusters:
        level=float(np.mean(cluster["prices"]))
        levels.append({
            "price":level,"touch_count":len(cluster["prices"]),
            "kind":"mixed" if len(set(cluster["types"]))>1 else cluster["types"][0],
            "position":"resistance" if level>close else "support" if level<close else "at_market",
            "tolerance_pips":float(tolerance/_PIP_SIZE),
            "latest_confirmation":max(cluster["confirmed_at"]),
        })
    levels.sort(key=lambda x:abs(x["price"]-close))
    # Classic floor-pivot arithmetic from the previous completed candle.
    # It is explicitly labelled previous-bar pivots, not a daily pivot unless
    # the requested timeframe itself is D1.
    prior=frame.iloc[-2]
    pivot=float((prior.high+prior.low+prior.close)/3.0)
    range_size=float(prior.high-prior.low)
    previous_bar_pivots={
        "source_candle_time":frame.index[-2].isoformat(),
        "pivot":pivot,"r1":float(2*pivot-prior.low),"s1":float(2*pivot-prior.high),
        "r2":float(pivot+range_size),"s2":float(pivot-range_size),
        "method":"classic_floor_pivots_from_previous_completed_candle",
        "timeframe_semantics":"D1 floor pivots only when timeframe=D1; otherwise prior-bar reference levels.",
    }
    return {
        "market_structure":state,"market_structure_event":structure_event,
        "prior_swing_trend":prior_trend,
        "latest_confirmed_swing_high":high,"latest_confirmed_swing_low":low,
        "confirmed_swings":swings[-100:],"support_resistance_levels":levels[:20],"fibonacci":fib,
        "previous_bar_pivots":previous_bar_pivots,
        "confirmation_policy":"A pivot is available only after three subsequent completed candles; pivot_time differs from confirmed_at.",
        "support_resistance_method":"confirmed fractal pivots clustered within max(0.15*ATR14, 1 pip); descriptive only, not a probability.",
    }


def build_chart_analysis(candles: pd.DataFrame, *, include_indicator_series: bool = True) -> dict[str, Any]:
    """Create the versioned chart contract from completed, validated OHLC candles."""
    required={"open","high","low","close"}
    if not isinstance(candles,pd.DataFrame) or not required.issubset(candles.columns):
        raise TechnicalFeatureError("completed_ohlc_columns_required")
    frame=candles.copy().sort_index()
    if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.has_duplicates:
        raise TechnicalFeatureError("unique_datetime_index_required")
    frame.index=frame.index.tz_localize("UTC") if frame.index.tz is None else frame.index.tz_convert("UTC")
    for col in required: frame[col]=pd.to_numeric(frame[col],errors="coerce")
    frame=frame.replace([np.inf,-np.inf],np.nan).dropna(subset=list(required))
    valid=(frame[list(required)]>0).all(axis=1) & (frame.high>=frame[["open","close","low"]].max(axis=1)) & (frame.low<=frame[["open","close","high"]].min(axis=1))
    frame=frame.loc[valid]
    if len(frame)<60: raise TechnicalFeatureError("at_least_60_valid_completed_candles_required")
    latest,series=_chart_indicators(frame)
    swings=_confirmed_chart_swings(frame)
    candles_out=[]
    for stamp,row in frame.iterrows():
        candle={"time":stamp.isoformat(),"open":float(row.open),"high":float(row.high),"low":float(row.low),"close":float(row.close)}
        if "volume" in frame:
            volume_value=pd.to_numeric(pd.Series([row.get("volume")]),errors="coerce").iloc[0]
            candle["volume"]=float(volume_value) if pd.notna(volume_value) and np.isfinite(volume_value) else None
        candles_out.append(candle)
    result={
        "schema_version":"1.0","instrument":"EUR/USD","status":"ready",
        "price_basis":"provider_completed_candle_close_not_executable_bid_ask",
        "latest_completed_candle":frame.index[-1].isoformat(),"candle_count":len(frame),
        "indicators_latest":latest,"structure":_chart_structure_fibonacci(frame,swings),
        "candles":candles_out,
        "limitations":[
            "Technical indicators are descriptive and are not calibrated directional probabilities.",
            "Spot FX has no consolidated exchange volume; tick/provider volume is not centralised traded volume.",
            "Automatic Fibonacci levels use confirmed historical swings and are not validated predictive features.",
        ],
    }
    if include_indicator_series:
        result["indicator_series"]={name:[None if not np.isfinite(v) else float(v) for v in values.to_numpy(dtype=float)] for name,values in series.items()}
    return result


def _bybit_completed_frame(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert only completed Bybit EURUSDUSDT bars into the chart-analysis frame."""
    rows = [
        dict(row) for row in (payload.get("candles") or [])
        if isinstance(row, dict) and row.get("is_complete") is True and not row.get("is_forming")
    ]
    if not rows:
        raise TechnicalFeatureError("bybit_returned_no_completed_candles")
    frame = pd.DataFrame(rows)
    if "time" not in frame:
        raise TechnicalFeatureError("bybit_candle_timestamps_missing")
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["time"]).set_index("time").sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    for column in ("open", "high", "low", "close"):
        if column not in frame:
            raise TechnicalFeatureError(f"bybit_{column}_missing")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "volume" in frame:
        frame["volume"] = pd.to_numeric(frame["volume"], errors="coerce")
    return frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close"])


@chart_router.get("/v6/chart-analysis")
def get_chart_analysis(
    timeframe: str = Query("H1"),
    limit: int = Query(500, ge=100, le=2000),
    start_time: str | None = Query(None),
    end_time: str | None = Query(None),
    include_indicator_series: bool = Query(True),
    provider: str = Query("twelve_data"),
):
    """Return chart studies computed from the exact provider selected by the chart."""
    from .probabilistic_forecast import BAR_MINUTES

    selected_provider = provider.strip().lower()
    if selected_provider not in {"twelve_data", "bybit"}:
        raise HTTPException(status_code=400, detail="Use provider=twelve_data or provider=bybit")
    tf = timeframe.upper()
    if tf not in BAR_MINUTES:
        raise HTTPException(status_code=422, detail="unsupported_timeframe")
    try:
        start = pd.Timestamp(start_time) if start_time else None
        end = pd.Timestamp(end_time) if end_time else None
        if start is not None:
            start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        if end is not None:
            end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        if start is not None and end is not None and start >= end:
            raise TechnicalFeatureError("start_time_must_precede_end_time")

        now = pd.Timestamp.now(tz="UTC")
        if selected_provider == "bybit":
            provider_payload = fetch_bybit_candles(tf, limit=min(limit, 1000))
            candles = _bybit_completed_frame(provider_payload)
            quality = {
                "ready": len(candles) >= 60,
                "stale": False,
                "candle_count": len(candles),
                "last_candle_close_utc": provider_payload.get("last_completed_candle_time"),
                "source_response_age_seconds": provider_payload.get("source_response_age_seconds"),
                "freshness_semantics": "Bybit REST response age; not a continuous tick-age measurement",
            }
            metadata = {
                "source": "Bybit EURUSDUSDT linear perpetual",
                "quality": quality,
                "retrieved_at_utc": provider_payload.get("retrieved_at_utc"),
                "last_completed_candle_close_utc": provider_payload.get("last_completed_candle_time"),
                "limitations": [
                    "USDT-settled perpetual derivative; not OTC spot EUR/USD.",
                    "Derivative contract volume is not consolidated spot-FX traded volume.",
                    "Funding and basis can cause divergence from OTC spot EUR/USD.",
                ],
            }
            provider_metadata = {
                "provider": "Bybit",
                "provider_family": "bybit_linear",
                "provider_instrument": provider_payload.get("provider_instrument", "EURUSDUSDT"),
                "instrument_type": "USDT-settled FX perpetual derivative",
                "source_semantics": provider_payload.get("source_semantics", {}),
            }
            stale = False
            market_closed = False
            candles_limit = min(limit, 1000)
        else:
            source_tf = "H1" if tf == "H4" else tf
            outputsize = min(5000, limit * (4 if tf == "H4" else 1) + 4)
            raw = fetch_twelvedata_candles(source_tf, outputsize=outputsize, allow_stale=False)
            source_fetched_at = raw.attrs.get("source_fetched_at_utc") or raw.attrs.get("retrieved_at_utc")
            completed_source, source_quality = normalise_candles(
                raw, source_tf, "Twelve Data", now=now, minimum_candles=1,
            )
            if tf == "H4":
                derived = resample_completed(completed_source, "H1", "H4", now=now)
                candles, quality_obj = normalise_candles(
                    derived, "H4", "Twelve Data H1-to-H4 aggregation",
                    now=now, minimum_candles=1,
                )
            else:
                candles, quality_obj = completed_source, source_quality
            quality = quality_obj.as_dict()
            metadata = {
                "source": "Twelve Data",
                "quality": quality,
                "retrieved_at_utc": raw.attrs.get("retrieved_at_utc"),
                "last_completed_candle_close_utc": quality.get("last_candle_close_utc"),
                "source_fetched_at_utc": source_fetched_at,
                "stale_cache_fallback": False,
                "limitations": [
                    "Provider OHLC research prices are not executable broker bid/ask quotes.",
                    "OTC spot FX has no consolidated exchange volume.",
                ],
            }
            provider_metadata = {
                "provider": "Twelve Data",
                "provider_family": "twelve_data",
                "provider_instrument": "EUR/USD",
                "instrument_type": "OTC FX research price series",
                "source_semantics": {
                    "price": "Twelve Data EUR/USD provider OHLC",
                    "not_executable_broker_quote": True,
                    "volume": "OTC FX volume unavailable or provider-specific; not consolidated traded volume",
                },
            }
            stale = bool(quality.get("stale") or metadata.get("stale_cache_fallback"))
            market_closed = str(quality.get("market_session_status", "")).lower() in {"closed", "market_closed"}
            if quality.get("ready") is False and not stale and not market_closed:
                raise TechnicalFeatureError("market_data_quality_gate_failed")
            candles_limit = limit

        available_start = candles.index[0].isoformat() if len(candles) else None
        available_end = candles.index[-1].isoformat() if len(candles) else None
        if start is not None:
            candles = candles.loc[candles.index >= start]
        if end is not None:
            candles = candles.loc[candles.index <= end]
        candles = candles.tail(candles_limit)
        result = build_chart_analysis(candles, include_indicator_series=include_indicator_series)
        result["timeframe"] = tf
        result["provider"] = provider_metadata["provider"]
        result["provider_family"] = provider_metadata["provider_family"]
        result["provider_instrument"] = provider_metadata["provider_instrument"]
        result["instrument_type"] = provider_metadata["instrument_type"]
        result["source_semantics"] = provider_metadata["source_semantics"]
        result["price_basis"] = (
            "bybit_eurusdusdt_completed_candle_last_trade_not_otc_spot"
            if selected_provider == "bybit"
            else "twelve_data_completed_provider_ohlc_not_executable_bid_ask"
        )
        result["status"] = "stale" if stale else "market_closed" if market_closed else "ready"
        result["history_window"] = {
            "requested_start_utc": start.isoformat() if start is not None else None,
            "requested_end_utc": end.isoformat() if end is not None else None,
            "available_start_utc": available_start,
            "available_end_utc": available_end,
            "returned_candles": len(candles),
            "limit": limit,
            "pagination_note": "The selected provider exposes a bounded recent history window; older history requires a dedicated historical-page adapter.",
        }
        result["data"] = {
            "source": metadata.get("source"),
            "quality": quality,
            "retrieved_at_utc": metadata.get("retrieved_at_utc"),
            "last_completed_candle_close_utc": metadata.get("last_completed_candle_close_utc"),
            "stale_cache_fallback": metadata.get("stale_cache_fallback", False),
            "freshness_status": "stale" if stale else "market_closed" if market_closed else "provider_snapshot" if selected_provider == "bybit" else "current",
            "source_response_age_seconds": quality.get("source_response_age_seconds"),
            "limitations": metadata.get("limitations", []),
        }
        result["trading_enabled"] = False
        return result
    except TechnicalFeatureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Chart analysis unavailable: {type(exc).__name__}") from exc
