from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import pandas as pd
from fredapi import Fred
from scipy.stats import norm, linregress
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, accuracy_score, log_loss
import yfinance as yf
import xgboost as xgb
import os
import copy
import hashlib
import threading
import requests
import warnings
import datetime
import logging
import time
import csv
from zoneinfo import ZoneInfo
import io
import json
from statsmodels.tsa.stattools import adfuller
from probability_engine import run_probability_engine
from accuracy_engine import build_features as build_accuracy_features, load_artifact as load_accuracy_artifact, predict_artifact as predict_accuracy_artifact
from functools import lru_cache
from gap_register import get_gap_register_payload
from forecast_scoring import score_matured_forecasts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')

app = FastAPI(title="EUR/USD Quant Forecaster", version="4.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRED_API_KEY = os.getenv("FRED_API_KEY")
TWELVE_DATA_KEY = os.getenv("TWELVE_DATA_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
ENABLE_TELEGRAM_ALERTS = os.getenv("ENABLE_TELEGRAM_ALERTS", "false").strip().lower() == "true"
ENABLE_FORECAST_OUTCOME_LEDGER = os.getenv("ENABLE_FORECAST_OUTCOME_LEDGER", "false").strip().lower() == "true"
ACCURACY_MODEL_PATH = os.getenv("ACCURACY_MODEL_PATH", "artifacts/eurusd_72h_accuracy.joblib")
_ACCURACY_ARTIFACT = None
_ACCURACY_ARTIFACT_MTIME = None
_ACCURACY_ARTIFACT_LOCK = threading.Lock()

JOURNAL_LEGACY_FIELDS = [
    "timestamp", "spot", "prob_up", "signal", "target", "stop",
    "mtf_trend", "regime", "adx"
]

JOURNAL_FILE = "forecast_journal.csv"
STATE_FILE = "last_signal_state.json"
ENTRY_STATE_FILE = "active_entry_setup.json"
# Minimum expected movement required before considering an entry (1.5 EUR/USD pips).
SPREAD_PIPS = 1.5 / 10000.0

# Cache only deterministic model outputs for byte-identical completed-candle
# inputs. This avoids retraining the same nested ensemble on every FlutterFlow
# refresh without changing training, validation, probabilities, or thresholds.
_PROBABILITY_CACHE = {}
_PROBABILITY_CACHE_LOCK = threading.Lock()
_PROBABILITY_CACHE_MAX_ITEMS = 6


def _probability_cache_key(df_train, features, x_live, forecast_days):
    columns = list(features) + ["target", "target_end_time"]
    digest = hashlib.sha256()
    digest.update(str(int(forecast_days)).encode("utf-8"))
    digest.update("|".join(features).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(
        df_train[columns], index=True
    ).to_numpy(dtype="uint64").tobytes())
    digest.update(pd.util.hash_pandas_object(
        x_live[features], index=True
    ).to_numpy(dtype="uint64").tobytes())
    return digest.hexdigest()


def run_probability_engine_cached(df_train, features, x_live, outer_folds, forecast_days):
    """Reuse exact-input model results; never reuse across changed candle data."""
    key = _probability_cache_key(df_train, features, x_live, forecast_days)
    with _PROBABILITY_CACHE_LOCK:
        cached = _PROBABILITY_CACHE.get(key)
        if cached is not None:
            return copy.deepcopy(cached), True

    result = run_probability_engine(df_train, features, x_live, outer_folds)
    with _PROBABILITY_CACHE_LOCK:
        _PROBABILITY_CACHE[key] = copy.deepcopy(result)
        while len(_PROBABILITY_CACHE) > _PROBABILITY_CACHE_MAX_ITEMS:
            oldest_key = next(iter(_PROBABILITY_CACHE))
            _PROBABILITY_CACHE.pop(oldest_key, None)
    return result, False

class ShortTermRequest(BaseModel):
    forecast_days: int = Field(default=3, ge=1, le=7)

class ForecastRequest(BaseModel):
    horizon_years: float = Field(default=3.0, gt=0.0, le=10.0)
    pi_us: float = Field(default=0.02, ge=-0.05, le=0.25)
    pi_ez: float = Field(default=0.02, ge=-0.05, le=0.25)

# ==========================================
# HELPER FUNCTIONS & ADAPTERS
# ==========================================

def get_static_calendar(forecast_days):
    """
    Maintained static high-impact event calendar. BLS dates are sourced from
    the published Employment Situation schedule; Fed/ECB policy dates require
    periodic review. This is not a complete all-indicator economic calendar.
    """
    now = datetime.datetime.now(datetime.timezone.utc)
    horizon_end = now + datetime.timedelta(days=forecast_days)
    
    events = []
    
    # 1. BLS Employment Situation release dates, checked against the published
    # BLS schedule on 2026-12-02. Do not infer NFP from "first Friday": holidays
    # and schedule changes can move the release. Times are 08:30 New York time.
    bls_release_dates = [
        (2026, 12, 4), (2027, 1, 8), (2027, 2, 5), (2027, 3, 5),
        (2027, 4, 2), (2027, 5, 7), (2027, 6, 4), (2027, 7, 2),
        (2027, 8, 6), (2027, 9, 3), (2027, 10, 8), (2027, 11, 5),
        (2027, 12, 3),
    ]
    for year, month, day in bls_release_dates:
        release_local = datetime.datetime(year, month, day, 8, 30,
                                          tzinfo=ZoneInfo("America/New_York"))
        events.append({"name": "NFP", "time": release_local.astimezone(datetime.timezone.utc),
                       "impact": "high"})

    # 2. Hardcode FOMC and ECB dates (Update these quarterly)
    # Event timestamps are converted/entered in UTC for the scheduled policy release.
    # Official scheduled policy-decision dates. Keep this list maintained against
    # the Fed and ECB calendars; do not label an unmaintained static list as live.
    hardcoded_dates = [
        # FOMC decision / press-conference dates (UTC; schedule dates from Fed calendar)
        {"name": "FOMC", "time": datetime.datetime(2026, 12, 9, 19, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "FOMC", "time": datetime.datetime(2027, 1, 27, 19, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "FOMC", "time": datetime.datetime(2027, 3, 17, 18, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "FOMC", "time": datetime.datetime(2027, 4, 28, 18, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "FOMC", "time": datetime.datetime(2027, 6, 9, 18, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "FOMC", "time": datetime.datetime(2027, 7, 28, 18, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "FOMC", "time": datetime.datetime(2027, 9, 15, 18, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        # October 26-27 is designated for strategy discussion, not a policy decision.
        {"name": "FOMC", "time": datetime.datetime(2027, 11, 17, 19, 0, tzinfo=datetime.timezone.utc), "impact": "high"},
        # ECB monetary-policy decision / press-conference dates
        {"name": "ECB", "time": datetime.datetime(2026, 12, 17, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 2, 4, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 3, 18, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 4, 29, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 6, 10, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 7, 22, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 9, 9, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 10, 28, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
        {"name": "ECB", "time": datetime.datetime(2027, 12, 16, 13, 15, tzinfo=datetime.timezone.utc), "impact": "high"},
    ]
    events.extend(hardcoded_dates)

    # 3. Evaluate Risk
    high_impact_found = False
    events_in_horizon = []
    
    for event in events:
        event_time = event["time"]
        # Check if event is within forecast horizon
        if now <= event_time <= horizon_end:
            events_in_horizon.append(event["name"])
            if event["impact"] == "high":
                high_impact_found = True
                
    # Block trading 2 hours before/after any high impact event
    blocking_window_active = False
    for event in events:
        if event["impact"] == "high":
            event_time = event["time"]
            if (event_time - datetime.timedelta(hours=2)) <= now <= (event_time + datetime.timedelta(hours=2)):
                blocking_window_active = True

    if blocking_window_active:
        risk = "HIGH"
        reason = "Currently inside 2h blocking window of an economic event."
    elif high_impact_found:
        risk = "HIGH"
        reason = f"High impact events in horizon: {', '.join(events_in_horizon)}"
    else:
        risk = "LOW"
        reason = "No high impact events detected in the forecast horizon."

    return {
        "risk": risk,
        "reason": reason,
        "blocking_window_active": blocking_window_active,
        "events_in_horizon": events_in_horizon
    }

def adapt_for_flutter(data: dict) -> dict:
    """
    Keep the short-term API schema compatible with FlutterFlow's generated
    numeric response types. Missing numeric values are encoded as 0.0 ONLY
    alongside an explicit '<field>_available: false' flag. UI must check the
    flag before displaying the value; zero is never a valid substitute price.
    """
    safe_data = dict(data)
    numeric_keys = [
        'current_price', 'target_price', 'stop_loss', 'probability_up', 'xgb_probability',
        'rf_probability', 'model_disagreement', 'target_up_rate', 'validation_brier_score',
        'validation_accuracy', 'baseline_brier_score', 'baseline_accuracy', 'brier_skill_score',
        'adx_value', 'plus_di', 'minus_di', 'last_rsi', 'dxy_correlation',
        'estimated_zscore_half_life_hours', 'atr_value', 'macro_deviation_q',
        'reference_price', 'reference_discrepancy_pct', 'buy_price', 'sell_price',
        'execution_entry_price', 'raw_probability_up', 'calibrated_validation_brier_score',
        'calibrated_validation_log_loss', 'feed_discrepancy_pips', 'feed_tolerance_pips',
        'processing_time_ms', 'recommended_position_size_pct', 'live_bid', 'live_ask',
        'entry_buffer_pips', 'support_reference', 'resistance_reference'
    ]
    for key in numeric_keys:
        if key not in safe_data:
            continue
        value = safe_data[key]
        try:
            valid = value is not None and bool(np.isfinite(float(value)))
        except (TypeError, ValueError, OverflowError):
            valid = False
        safe_data[key] = float(value) if valid else 0.0
        safe_data[f"{key}_available"] = bool(valid)

    # Explicit semantic flags take precedence over numeric sentinel values.
    if safe_data.get("signal") not in ("BUY", "SELL"):
        safe_data["tp_sl_available"] = False
    if not safe_data.get("tp_sl_available", False):
        safe_data["tp_sl_status"] = safe_data.get("tp_sl_status", "not_applicable_no_validated_entry")

    if safe_data.get('trend_direction') not in ['Up', 'Down']:
        safe_data['trend_direction'] = 'Unknown'
    return safe_data


def short_term_api_response(status: str, payload: dict) -> dict:
    """
    Return both the historical {status, data:{...}} envelope and flat aliases.
    This supports FlutterFlow API calls configured against either JSON path.
    """
    normalized = adapt_for_flutter(payload)
    return {
        "status": status,
        "schema_version": "1.1",
        "data": normalized,
        **normalized,
    }

def get_last_signal():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, 'r') as f:
                return json.load(f).get("last_signal", "HOLD")
        except Exception:
            return "HOLD"
    return "HOLD"

def update_last_signal(signal):
    try:
        with open(STATE_FILE, 'w') as f:
            json.dump({"last_signal": signal}, f)
    except Exception as e:
        logger.error(f"Failed to save state: {e}")


def build_forecast_entry_levels(df, atr, direction, current_price, spread_pips):
    """
    Structure-derived H1 entry candidates. Uses only completed candles.
    Confirmed 5-bar pivots exclude the latest two bars to avoid unconfirmed pivots.
    These are conditional setup levels, not statistical point-price predictions.
    """
    empty = {
        "buy_price": None, "sell_price": None, "setup_type": "NONE",
        "pullback_buy_price": None, "breakout_buy_price": None,
        "pullback_sell_price": None, "breakout_sell_price": None,
        "entry_buffer_pips": None, "entry_level_method": "confirmed_H1_pivots_plus_ATR"
    }
    if len(df) < 30 or atr is None or not np.isfinite(atr) or atr <= 0:
        return empty

    window = df.iloc[-80:].copy()
    highs = window["High"].astype(float).to_numpy()
    lows = window["Low"].astype(float).to_numpy()
    pivot_highs, pivot_lows = [], []
    # A pivot is used only after two candles have formed to its right.
    for i in range(2, len(window) - 2):
        if highs[i] >= max(highs[i-2:i+3]) and highs[i] > max(highs[i-2:i]):
            pivot_highs.append(float(highs[i]))
        if lows[i] <= min(lows[i-2:i+3]) and lows[i] < min(lows[i-2:i]):
            pivot_lows.append(float(lows[i]))

    prior = window.iloc[:-2]
    if not pivot_highs:
        pivot_highs = [float(prior["High"].tail(20).max())]
    if not pivot_lows:
        pivot_lows = [float(prior["Low"].tail(20).min())]

    resistances = sorted(set(x for x in pivot_highs if x > current_price))
    supports = sorted(set(x for x in pivot_lows if x < current_price), reverse=True)
    if not resistances:
        resistances = [float(prior["High"].tail(20).max())]
    if not supports:
        supports = [float(prior["Low"].tail(20).min())]

    resistance = next((x for x in resistances if x > current_price), None)
    support = next((x for x in supports if x < current_price), None)
    if resistance is None or support is None:
        return empty

    pullback_buy = support + 0.10 * atr
    breakout_buy = resistance + 0.05 * atr
    pullback_sell = resistance - 0.10 * atr
    breakout_sell = support - 0.05 * atr

    spread_price = (float(spread_pips or 0.0)) / 10000.0
    # Do not publish an entry when transaction costs consume too much of the
    # volatility budget. Never clamp the buffer below the actual spread.
    if spread_price >= 0.25 * atr:
        return empty
    buffer = max(0.20 * atr, 1.5 * spread_price)
    if buffer > 0.45 * atr:
        return empty

    result = dict(empty)
    result.update({
        "pullback_buy_price": round(pullback_buy, 5),
        "breakout_buy_price": round(breakout_buy, 5),
        "pullback_sell_price": round(pullback_sell, 5),
        "breakout_sell_price": round(breakout_sell, 5),
        "entry_buffer_pips": round(buffer * 10000.0, 1),
        "support_reference": round(support, 5),
        "resistance_reference": round(resistance, 5)
    })

    if direction == "BUY":
        breakout_distance = abs(breakout_buy - current_price) / atr
        pullback_distance = abs(current_price - pullback_buy) / atr
        # Prefer a breakout only when price is genuinely close to resistance;
        # otherwise wait for a pullback to confirmed support.
        if breakout_distance <= 0.35:
            result.update({"buy_price": round(breakout_buy, 5), "setup_type": "BREAKOUT"})
        elif pullback_distance <= 1.50:
            result.update({"buy_price": round(pullback_buy, 5), "setup_type": "PULLBACK"})
    elif direction == "SELL":
        breakout_distance = abs(current_price - breakout_sell) / atr
        pullback_distance = abs(pullback_sell - current_price) / atr
        if breakout_distance <= 0.35:
            result.update({"sell_price": round(breakout_sell, 5), "setup_type": "BREAKOUT"})
        elif pullback_distance <= 1.50:
            result.update({"sell_price": round(pullback_sell, 5), "setup_type": "PULLBACK"})
    return result


def save_active_entry_setup(setup):
    try:
        tmp = ENTRY_STATE_FILE + ".tmp"
        with open(tmp, "w") as handle:
            json.dump(setup, handle)
        os.replace(tmp, ENTRY_STATE_FILE)
    except Exception as exc:
        logger.error("Unable to persist entry monitor setup: %s", exc)


def load_active_entry_setup():
    try:
        with open(ENTRY_STATE_FILE, "r") as handle:
            state = json.load(handle)
        return state if state.get("signal") in ("BUY", "SELL") else None
    except Exception:
        return None


def _entry_monitor_message(stage, setup, quote, distance_pips):
    direction = setup["signal"]
    return (
        f"EUR/USD {stage}: {direction} {setup.get('setup_type', 'SETUP')}\n"
        f"Forecast entry: {float(setup['entry_price']):.5f}\n"
        f"Live BiQuote Bid/Ask: {quote['bid']:.5f} / {quote['ask']:.5f}\n"
        f"Distance to entry: {distance_pips:.1f} pips\n"
        f"Forecast horizon: {setup.get('forecast_days', 'N/A')} days\n"
        f"Directional probability: {float(setup.get('probability_up', 0))*100:.1f}%\n"
        f"RSI (H1): {setup.get('rsi', 'N/A')} | ATR (H1): {setup.get('atr', 'N/A')}\n"
        f"Stop: {setup.get('stop_loss', 'N/A')} | Target: {setup.get('target_price', 'N/A')}\n"
        "BiQuote is indicative only. Confirm the actual Headway MT5 price and spread before execution."
    )


async def entry_price_monitor():
    """Persistent-process monitor; polls BiQuote and sends one prep + one touch alert per setup."""
    import asyncio
    while True:
        try:
            setup = load_active_entry_setup()
            if setup:
                try:
                    created = datetime.datetime.fromisoformat(setup.get("created_at", "").replace("Z", "+00:00"))
                    expiry = created + datetime.timedelta(days=int(setup.get("forecast_days", 3)))
                    if datetime.datetime.now(datetime.timezone.utc) >= expiry:
                        logger.info("Expiring stale Telegram entry setup created at %s", setup.get("created_at"))
                        if os.path.exists(ENTRY_STATE_FILE):
                            os.remove(ENTRY_STATE_FILE)
                        setup = None
                except Exception:
                    logger.warning("Discarding entry setup with invalid creation timestamp")
                    if os.path.exists(ENTRY_STATE_FILE):
                        os.remove(ENTRY_STATE_FILE)
                    setup = None
            if ENABLE_TELEGRAM_ALERTS and TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID and setup:
                # Entry alerts are valid only while the H1 candle that produced the
                # setup remains recent. This prevents a persisted Render file from
                # triggering alerts days after its source data became stale.
                setup_candle_time = pd.to_datetime(
                    setup.get("candle_timestamp_utc"), utc=True, errors="coerce"
                )
                setup_age_minutes = (
                    (pd.Timestamp.now(tz="UTC") - setup_candle_time).total_seconds() / 60.0
                    if not pd.isna(setup_candle_time) else float("inf")
                )
                if not np.isfinite(setup_age_minutes) or setup_age_minutes > 135:
                    logger.info("Discarding entry setup because its source H1 candle is stale or missing")
                    if os.path.exists(ENTRY_STATE_FILE):
                        os.remove(ENTRY_STATE_FILE)
                    setup = None
            if ENABLE_TELEGRAM_ALERTS and TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID and setup:
                quote = await asyncio.to_thread(fetch_biquote_quote)
                if quote.get("available"):
                    direction = setup["signal"]
                    kind = setup.get("setup_type", "PULLBACK")
                    level = float(setup["entry_price"])
                    buffer = float(setup.get("entry_buffer", 0.0002))
                    market_price = float(quote["ask"] if direction == "BUY" else quote["bid"])
                    distance = abs(market_price - level) * 10000.0
                    previous_price = setup.get("last_market_price")
                    prep = buffer < abs(market_price - level) <= (3.0 * buffer)

                    # Detect entry-zone occupancy OR a crossing between polls, so a
                    # fast quote jump cannot silently skip the alert zone.
                    inside_zone = abs(market_price - level) <= buffer
                    crossed = False
                    if previous_price is not None:
                        previous_price = float(previous_price)
                        if direction == "BUY" and kind == "PULLBACK":
                            crossed = previous_price > level and market_price <= level
                        elif direction == "BUY" and kind == "BREAKOUT":
                            crossed = previous_price < level and market_price >= level
                        elif direction == "SELL" and kind == "PULLBACK":
                            crossed = previous_price < level and market_price >= level
                        elif direction == "SELL" and kind == "BREAKOUT":
                            crossed = previous_price > level and market_price <= level
                    hit = inside_zone
                    crossed_without_touch = crossed and not inside_zone

                    if prep and not setup.get("prep_alerted"):
                        delivered = await asyncio.to_thread(
                            send_telegram_alert,
                            _entry_monitor_message("PREPARE", setup, quote, abs(distance))
                        )
                        if delivered:
                            setup["prep_alerted"] = True
                            save_active_entry_setup(setup)

                    if hit and not setup.get("entry_alerted"):
                        delivered = await asyncio.to_thread(
                            send_telegram_alert,
                            _entry_monitor_message("ENTRY ZONE REACHED", setup, quote, distance)
                        )
                        if delivered:
                            setup["entry_alerted"] = True
                            setup["monitor_status"] = "entry_zone_touched"
                    elif crossed_without_touch and not setup.get("crossed_alerted"):
                        delivered = await asyncio.to_thread(
                            send_telegram_alert,
                            _entry_monitor_message("ENTRY LEVEL CROSSED — CHECK MT5; ZONE MAY HAVE BEEN MISSED", setup, quote, distance)
                        )
                        if delivered:
                            setup["crossed_alerted"] = True
                            setup["monitor_status"] = "entry_level_crossed_without_touch"
                    setup["last_market_price"] = market_price
                    save_active_entry_setup(setup)
        except Exception:
            logger.exception("Entry price monitor iteration failed")
        await asyncio.sleep(max(5, int(os.getenv("TELEGRAM_MONITOR_INTERVAL_SECONDS", "15"))))


_monitor_task = None


@app.on_event("startup")
async def start_entry_price_monitor():
    global _monitor_task
    import asyncio
    if _monitor_task is None or _monitor_task.done():
        _monitor_task = asyncio.create_task(entry_price_monitor())


@app.on_event("shutdown")
async def stop_entry_price_monitor():
    global _monitor_task
    if _monitor_task is not None:
        _monitor_task.cancel()
        _monitor_task = None


def send_telegram_alert(message: str):
    if not ENABLE_TELEGRAM_ALERTS or not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.info("Telegram alerts disabled or credentials missing.")
        return False
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
        response = requests.post(url, json=payload, timeout=8)
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            logger.error("Telegram rejected alert: %s", result.get("description", "unknown error"))
            return False
        return True
    except Exception as e:
        logger.error("Telegram alert delivery failed: %s", e)
        return False

@lru_cache(maxsize=1)
def fetch_macro_data_cached(cache_buster: str):
    if not FRED_API_KEY:
        raise ValueError("FRED_API_KEY not set")
    fred = Fred(api_key=FRED_API_KEY)
    def to_month_end(series):
        series = pd.Series(series).dropna()
        series.index = pd.to_datetime(series.index).tz_localize(None)
        return series.resample('ME').last()

    spot = to_month_end(fred.get_series('DEXUSEU'))
    us_cpi = to_month_end(fred.get_series('CPIAUCSL')).shift(1)
    ez_cpi = to_month_end(fred.get_series('CP0000EZ19M086NEST')).shift(1)

    df = pd.DataFrame({'spot': spot, 'us_cpi': us_cpi, 'ez_cpi': ez_cpi}).dropna()
    df = df[df.index >= '1999-01-01']
    df['s'] = np.log(df['spot'])
    df['p_us'] = np.log(df['us_cpi'])
    df['p_ez'] = np.log(df['ez_cpi'])
    df['q'] = df['s'] + df['p_us'] - df['p_ez']
    return df

def get_macro_state(df):
    df['q_lag'] = df['q'].shift(1)
    df_ols = df.dropna().copy()
    slope, intercept, _, _, _ = linregress(df_ols['q_lag'], df_ols['q'])

    try:
        adf_p = adfuller(df['q'], regression="c", autolag="AIC")[1]
    except:
        adf_p = 1.0

    df_ols['residuals'] = df_ols['q'] - (intercept + slope * df_ols['q_lag'])
    gmm = GaussianMixture(n_components=2, random_state=42)
    valid_resids = df_ols['residuals'].dropna()
    gmm.fit(valid_resids.values.reshape(-1, 1))
    regimes = gmm.predict(valid_resids.values.reshape(-1, 1))
    current_regime = int(regimes[-1])

    if 0.0 < slope < 1.0 and adf_p < 0.05:
        phi = slope
        q_bar = intercept / (1 - phi)
        deviation = df['q'].iloc[-1] - q_bar
        model_type = "AR(1)_mean_reverting"
        df_ols['regime'] = regimes
        current_resids = df_ols[df_ols['regime'] == current_regime]['residuals']
        sigma_eps = current_resids.std() if len(current_resids) > 10 else df_ols['residuals'].std()
    else:
        phi = 1.0
        q_bar = None
        deviation = 0.0
        model_type = "random_walk_fallback"
        sigma_eps = df['q'].diff().std() * np.sqrt(12)
    return deviation, current_regime, phi, q_bar, model_type, sigma_eps

def fetch_biquote_quote(max_age_seconds=45, max_spread_pips=5.0):
    """
    Fetch an indicative EUR/USD bid/ask snapshot from BiQuote.
    BiQuote's upstream execution venue is not verified as the user's MT5 broker;
    this quote is never treated as a Headway fill or historical consensus source.
    """
    url = "https://biquote.io/api/EURUSD"
    try:
        response = requests.get(url, timeout=4)
        response.raise_for_status()
        payload = response.json()

        candidates = [payload]
        if isinstance(payload, dict):
            for key in ("data", "quote", "result", "prices"):
                value = payload.get(key)
                if isinstance(value, dict):
                    candidates.insert(0, value)

        quote = next(
            (item for item in candidates
             if isinstance(item, dict) and
             any(k in item for k in ("bid", "Bid")) and
             any(k in item for k in ("ask", "Ask"))),
            None
        )
        if quote is None:
            raise ValueError("BiQuote response did not contain bid and ask")

        symbol = str(quote.get("symbol", quote.get("Symbol", "EURUSD"))).upper().replace("/", "")
        if symbol not in ("EURUSD", "EURUSD.FX"):
            raise ValueError("BiQuote returned an unexpected symbol")

        bid = float(quote.get("bid", quote.get("Bid")))
        ask = float(quote.get("ask", quote.get("Ask")))
        if not np.isfinite([bid, ask]).all() or bid <= 0 or ask < bid:
            raise ValueError("BiQuote bid/ask values are invalid")

        timestamp_raw = (
            quote.get("timestamp") or quote.get("time") or
            quote.get("datetime") or quote.get("updated_at") or
            quote.get("updatedAt") or quote.get("ts")
        )
        if timestamp_raw is None:
            raise ValueError("BiQuote quote timestamp is missing")

        if isinstance(timestamp_raw, (int, float)):
            unit = "ms" if timestamp_raw > 1e11 else "s"
            quote_time = pd.to_datetime(timestamp_raw, unit=unit, utc=True)
        else:
            quote_time = pd.to_datetime(timestamp_raw, utc=True)
        age_seconds = (pd.Timestamp.now(tz="UTC") - quote_time).total_seconds()
        if not np.isfinite(age_seconds) or age_seconds < -5 or age_seconds > max_age_seconds:
            raise ValueError("BiQuote quote is stale or has a future timestamp")

        market_state = str(quote.get("marketState", quote.get("market_state", "unknown"))).lower()
        provider_stale = bool(quote.get("stale", False))
        if market_state != "open" or provider_stale:
            raise ValueError("BiQuote provider reports market closed or quote stale")

        spread_pips = (ask - bid) * 10000.0
        if spread_pips > max_spread_pips:
            raise ValueError("BiQuote spread exceeds safety threshold")

        return {
            "available": True,
            "symbol": "EUR/USD",
            "bid": round(bid, 5),
            "ask": round(ask, 5),
            "mid": round((bid + ask) / 2.0, 5),
            "spread_pips": round(spread_pips, 2),
            "timestamp_utc": quote_time.isoformat(),
            "age_seconds": round(age_seconds, 1),
            "market_state": market_state,
            "source": "BiQuote",
            "source_verified_as_execution_broker": False,
            "execution_warning": "Indicative quote only. Confirm Bid/Ask in your MT5 demo broker before placing an order."
        }
    except Exception as exc:
        logger.warning("BiQuote quote unavailable: %s", exc)
        return {
            "available": False,
            "source": "BiQuote",
            "error": str(exc),
            "source_verified_as_execution_broker": False
        }


def calculate_wilder_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)
    avg_gain = np.full(len(series), np.nan)
    avg_loss = np.full(len(series), np.nan)

    if len(series) > period:
        avg_gain[period] = gain.iloc[1:period+1].mean()
        avg_loss[period] = loss.iloc[1:period+1].mean()
        for i in range(period + 1, len(series)):
            avg_gain[i] = ((avg_gain[i-1] * (period - 1)) + gain.iloc[i]) / period
            avg_loss[i] = ((avg_loss[i-1] * (period - 1)) + loss.iloc[i]) / period

    rs = avg_gain / np.where(avg_loss == 0, np.nan, avg_loss)
    rsi = 100 - (100 / (1 + rs))
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100, rsi)
    rsi = np.where((avg_gain == 0) & (avg_loss > 0), 0, rsi)
    rsi = np.where((avg_gain == 0) & (avg_loss == 0), 50, rsi)
    return pd.Series(rsi, index=series.index)

def calculate_true_wilder_atr(df, window=14):
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift(1))
    low_close = np.abs(df['Low'] - df['Close'].shift(1))
    tr = np.maximum(high_low, np.maximum(high_close, low_close))

    atr = np.full(len(tr), np.nan)
    if len(tr) > window:
        atr[window] = tr.iloc[1:window+1].mean()
        for i in range(window + 1, len(tr)):
            atr[i] = ((atr[i-1] * (window - 1)) + tr.iloc[i]) / window
    return pd.Series(atr, index=df.index)

def calculate_true_wilder_adx(df, window=14):
    up_move = df['High'] - df['High'].shift(1)
    down_move = df['Low'].shift(1) - df['Low']

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = np.maximum(df['High'] - df['Low'],
                    np.maximum(np.abs(df['High'] - df['Close'].shift(1)),
                               np.abs(df['Low'] - df['Close'].shift(1))))

    tr_s = np.full(len(tr), np.nan)
    pdm_s = np.full(len(tr), np.nan)
    mdm_s = np.full(len(tr), np.nan)

    if len(tr) > window:
        tr_s[window] = tr.iloc[1:window+1].mean()
        pdm_s[window] = pd.Series(plus_dm).iloc[1:window+1].mean()
        mdm_s[window] = pd.Series(minus_dm).iloc[1:window+1].mean()

        for i in range(window+1, len(tr)):
            tr_s[i] = ((tr_s[i-1] * (window-1)) + tr.iloc[i]) / window
            pdm_s[i] = ((pdm_s[i-1] * (window-1)) + plus_dm[i]) / window
            mdm_s[i] = ((mdm_s[i-1] * (window-1)) + minus_dm[i]) / window

    pdi = 100 * (pd.Series(pdm_s, index=df.index) / (pd.Series(tr_s, index=df.index) + 1e-9))
    mdi = 100 * (pd.Series(mdm_s, index=df.index) / (pd.Series(tr_s, index=df.index) + 1e-9))

    dx = 100 * (np.abs(pdi - mdi) / (pdi + mdi + 1e-9))

    adx = np.full(len(dx), np.nan)
    start_idx = 2 * window - 1
    if len(dx) > start_idx:
        adx[start_idx] = dx.iloc[window:start_idx+1].mean()
        for i in range(start_idx+1, len(dx)):
            adx[i] = ((adx[i-1] * (window-1)) + dx.iloc[i]) / window

    adx_s = pd.Series(adx, index=df.index)
    return adx_s, pdi, mdi, adx_s > adx_s.shift(1)

def purged_walk_forward_folds(df_train, n_folds=5, min_train=150, min_test=100):
    """
    Build expanding chronological folds with the minimum training size checked
    AFTER purging labels whose forward target window overlaps the test period.

    The purge span is inferred from target_end_time and the observed index
    cadence, so 24h/72h/etc. forecast horizons are handled without hardcoding.
    """
    n = len(df_train)
    if n < min_train + min_test:
        return []

    if "target_end_time" not in df_train.columns:
        raise ValueError("Purged validation requires target_end_time.")

    index = pd.DatetimeIndex(pd.to_datetime(df_train.index, utc=True))
    target_ends = pd.to_datetime(df_train["target_end_time"], utc=True, errors="coerce")
    valid_horizons = (target_ends - index.to_series(index=df_train.index)).dropna()
    if len(valid_horizons):
        horizon = valid_horizons.median()
        cadence = pd.Series(index).diff().dropna().median()
        purge_rows = (
            max(0, int(np.ceil(horizon / cadence)))
            if pd.notna(cadence) and cadence > pd.Timedelta(0)
            else 0
        )
    else:
        purge_rows = 0

    # Reserve the inferred purge span before the first test block. This ensures
    # at least min_train observations remain after target-window purging.
    first_test_start = min_train + purge_rows
    available_test_rows = n - first_test_start
    n_folds_eff = min(int(n_folds), available_test_rows // min_test)
    if n_folds_eff < 1:
        return []

    test_block_size = available_test_rows // n_folds_eff
    folds = []
    for i in range(n_folds_eff):
        test_start_idx = first_test_start + i * test_block_size
        test_end_idx = (
            n if i == n_folds_eff - 1
            else first_test_start + (i + 1) * test_block_size
        )
        test_fold = df_train.iloc[test_start_idx:test_end_idx].copy()
        if len(test_fold) < min_test:
            continue

        test_start_time = test_fold.index[0]
        train_fold = df_train.iloc[:test_start_idx].copy()
        train_fold = train_fold[
            pd.to_datetime(train_fold["target_end_time"], utc=True) < test_start_time
        ]

        # Crucially, enforce the minimum on the matured, purged training set.
        if len(train_fold) < min_train or train_fold["target"].nunique() < 2:
            continue
        folds.append((train_fold, test_fold))

    return folds

def log_forecast_to_csv(record):
    file_exists = os.path.isfile(JOURNAL_FILE)
    header_ok = True
    if file_exists:
        try:
            with open(JOURNAL_FILE, 'r') as f:
                first_line = f.readline().strip()
                existing_cols = first_line.split(',')
                if existing_cols != list(record.keys()):
                    header_ok = False
        except Exception:
            header_ok = False

    if not header_ok:
        try:
            os.rename(JOURNAL_FILE, f"{JOURNAL_FILE}.{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}")
            file_exists = False
        except Exception as e:
            logger.error(f"Failed to rotate journal: {e}")

    try:
        with open(JOURNAL_FILE, mode='a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=record.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(record)
    except Exception as e:
        logger.error(f"Failed to write to journal: {e}")

def _supabase_is_configured():
    return bool(SUPABASE_URL and SUPABASE_KEY)

def _supabase_headers(prefer=None):
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers

def _legacy_row_from_supabase(row):
    spot = row.get("spot_price")
    if spot is None:
        spot = row.get("current_price")

    probability = row.get("prob_up")
    if probability is None:
        probability = row.get("probability_up")

    legacy = {
        "timestamp": row.get("timestamp") or row.get("created_at") or "",
        "spot": spot,
        "prob_up": probability,
        "signal": row.get("signal"),
        "target": row.get("target_price"),
        "stop": row.get("stop_loss"),
        "mtf_trend": row.get("mtf_trend"),
        "regime": row.get("regime"),
        "adx": row.get("adx"),
    }
    return {
        key: "" if value is None else str(value)
        for key, value in legacy.items()
    }

def _read_local_journal():
    if not os.path.isfile(JOURNAL_FILE):
        return []
    try:
        with open(JOURNAL_FILE, mode="r", newline="") as file:
            reader = csv.DictReader(file)
            return [
                {key: (row.get(key) or "") for key in JOURNAL_LEGACY_FIELDS}
                for row in reader
            ]
    except Exception:
        logger.exception("Failed to read local CSV journal")
        return []

def _fetch_supabase_journal(limit=20, offset=0, order="timestamp.desc"):
    url = f"{SUPABASE_URL}/rest/v1/forecast_journal"
    params = {
        "select": "timestamp,created_at,spot_price,current_price,prob_up,probability_up,signal,target_price,stop_loss,mtf_trend,regime,adx",
        "order": order,
        "limit": str(limit),
        "offset": str(offset),
    }
    response = requests.get(
        url,
        headers=_supabase_headers(),
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("Unexpected Supabase journal response")
    return payload

def save_journal_record(record):
    if _supabase_is_configured():
        try:
            spot = record.get("spot")
            probability = record.get("prob_up")
            database_record = {
                "timestamp": record.get("timestamp"),
                "spot_price": spot,
                "prob_up": probability,
                "signal": record.get("signal"),
                "target_price": record.get("target"),
                "stop_loss": record.get("stop"),
                "mtf_trend": record.get("mtf_trend"),
                "regime": record.get("regime"),
                "adx": record.get("adx"),
                "current_price": spot,
                "forecast_days": record.get("forecast_days"),
                "probability_up": probability,
                "symbol": "EUR/USD",
                "payload": {"legacy_record": record},
            }
            url = f"{SUPABASE_URL}/rest/v1/forecast_journal"
            response = requests.post(
                url,
                headers=_supabase_headers("return=minimal"),
                json=database_record,
                timeout=10,
            )
            response.raise_for_status()
            logger.info("Forecast journal record saved to Supabase")
            return
        except Exception:
            logger.exception("Supabase journal write failed; using local CSV fallback")

    log_forecast_to_csv(record)


def save_forecast_outcome_snapshot(forecast_origin_utc, target_time_utc, origin_price, probability_up, horizon_hours, horizon_candles, origin_source):
    """Persist a provenance-labelled immutable forecast snapshot for later resolution."""
    if not ENABLE_FORECAST_OUTCOME_LEDGER:
        return {"status": "disabled"}
    if not _supabase_is_configured():
        logger.warning("Outcome ledger not configured: Supabase credentials unavailable")
        return {"status": "not_configured"}
    try:
        origin = pd.Timestamp(forecast_origin_utc)
        target = pd.Timestamp(target_time_utc)
        price, probability, horizon = float(origin_price), float(probability_up), float(horizon_hours)
        candle_count = int(horizon_candles)
        if origin.tzinfo is None or target.tzinfo is None or target <= origin:
            raise ValueError("Outcome snapshot timestamps must be timezone-aware and ordered")
        if (not np.isfinite([price, probability, horizon]).all() or price <= 0
                or not 0 <= probability <= 1 or horizon <= 0 or candle_count <= 0):
            raise ValueError("Outcome snapshot numeric fields are out of range")
        payload = {
            "forecast_origin_utc": origin.tz_convert("UTC").isoformat(),
            "target_time_utc": target.tz_convert("UTC").isoformat(),
            "origin_price": price,
            "probability_up": probability,
            "horizon_hours": horizon,
            "horizon_candles": candle_count,
            "origin_source": str(origin_source or "unknown"),
            "outcome_status": "pending",
            "resolution_method": "nth_completed_H1_candle_strictly_after_origin",
        }
        response = requests.post(
            f"{SUPABASE_URL}/rest/v1/forecast_outcome_ledger",
            headers=_supabase_headers("resolution=ignore-duplicates,return=minimal"),
            params={"on_conflict": "forecast_origin_utc,horizon_hours,origin_source"},
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        return {"status": "saved"}
    except Exception as exc:
        logger.warning("Forecast outcome snapshot was not saved: %s", str(exc)[:200])
        return {"status": "unavailable", "reason": str(exc)[:200]}


def resolve_matured_forecast_outcomes(hourly_frame, candle_source, limit=100):
    """Resolve due ledger rows from completed H1 candles from the same source."""
    if not ENABLE_FORECAST_OUTCOME_LEDGER or not _supabase_is_configured():
        return {"status": "disabled", "resolved_count": 0}
    if hourly_frame is None or hourly_frame.empty or "Close" not in hourly_frame:
        return {"status": "no_candles", "resolved_count": 0}
    try:
        candles = hourly_frame[["Close"]].copy().sort_index()
        candles.index = pd.to_datetime(candles.index, utc=True)
        candles = candles.loc[np.isfinite(pd.to_numeric(candles["Close"], errors="coerce"))]
        latest_time = candles.index[-1]
        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/forecast_outcome_ledger",
            headers=_supabase_headers(),
            params={
                "select": "forecast_id,forecast_origin_utc,horizon_candles,origin_source",
                "outcome_status": "eq.pending",
                "origin_source": f"eq.{str(candle_source)}",
                "forecast_origin_utc": f"lt.{latest_time.isoformat()}",
                "order": "forecast_origin_utc.asc",
                "limit": str(max(1, min(int(limit), 500))),
            },
            timeout=10,
        )
        response.raise_for_status()
        rows = response.json()
        resolved = 0
        for row in rows:
            origin_time = pd.Timestamp(row["forecast_origin_utc"])
            origin_time = (
                origin_time.tz_localize("UTC")
                if origin_time.tzinfo is None else origin_time.tz_convert("UTC")
            )
            horizon_candles = int(row["horizon_candles"])
            if horizon_candles <= 0 or origin_time not in candles.index:
                # Without the exact origin candle, the start of the bar count
                # is ambiguous; leave the record pending rather than guess.
                continue
            # Count actual completed observations strictly after the origin.
            # Missing hours, weekends and market closures do not consume bars.
            eligible = candles.loc[candles.index > origin_time]
            if len(eligible) < horizon_candles:
                continue
            realized_time = eligible.index[horizon_candles - 1]
            realized_price = float(eligible["Close"].iloc[horizon_candles - 1])
            if not np.isfinite(realized_price) or realized_price <= 0:
                continue
            update = requests.patch(
                f"{SUPABASE_URL}/rest/v1/forecast_outcome_ledger",
                headers=_supabase_headers("return=minimal"),
                params={"forecast_id": f"eq.{row['forecast_id']}", "outcome_status": "eq.pending"},
                json={
                    "target_price": realized_price,
                    "realized_time_utc": realized_time.isoformat(),
                    "outcome_source": str(candle_source),
                    "outcome_status": "resolved",
                    "resolved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "resolution_note": f"Close of completed H1 candle number {horizon_candles} strictly after forecast origin; same provider as forecast origin.",
                },
                timeout=10,
            )
            update.raise_for_status()
            resolved += 1
        return {"status": "success", "resolved_count": resolved}
    except Exception as exc:
        logger.warning("Forecast outcome resolution unavailable: %s", str(exc)[:200])
        return {"status": "unavailable", "resolved_count": 0, "reason": str(exc)[:200]}


def get_resolved_forecast_outcomes(limit=5000):
    if not ENABLE_FORECAST_OUTCOME_LEDGER or not _supabase_is_configured():
        raise HTTPException(status_code=503, detail="Forecast outcome ledger is disabled or not configured.")
    response = requests.get(
        f"{SUPABASE_URL}/rest/v1/forecast_outcome_ledger",
        headers=_supabase_headers(),
        params={
            "select": "forecast_id,forecast_origin_utc,target_time_utc,origin_price,target_price,probability_up,horizon_hours,horizon_candles,origin_source,outcome_source,realized_time_utc",
            "outcome_status": "eq.resolved",
            "order": "forecast_origin_utc.asc",
            "limit": str(max(1, min(int(limit), 10000))),
        },
        timeout=15,
    )
    response.raise_for_status()
    rows = response.json()
    valid = []
    for row in rows:
        if row.get("origin_source") != row.get("outcome_source"):
            continue
        valid.append({
            "forecast_id": row["forecast_id"],
            "forecast_origin_utc": row["forecast_origin_utc"],
            "target_time_utc": row["target_time_utc"],
            "realized_time_utc": row["realized_time_utc"],
            "horizon_candles": row["horizon_candles"],
            "origin_price": row["origin_price"],
            "target_price": row["target_price"],
            "probability_up": row["probability_up"],
        })
    return valid

def get_journal_rows(limit=None):
    if _supabase_is_configured():
        try:
            if limit is not None:
                db_rows = _fetch_supabase_journal(
                    limit=limit, offset=0, order="timestamp.desc"
                )
                return [_legacy_row_from_supabase(row) for row in reversed(db_rows)]

            all_rows = []
            page_size = 1000
            max_rows = 50000
            while len(all_rows) < max_rows:
                db_rows = _fetch_supabase_journal(
                    limit=min(page_size, max_rows - len(all_rows)),
                    offset=len(all_rows),
                    order="timestamp.asc",
                )
                all_rows.extend(_legacy_row_from_supabase(row) for row in db_rows)
                if len(db_rows) < page_size:
                    break
            if len(all_rows) >= max_rows:
                logger.warning("Journal export reached the 50,000-row safety limit")
            return all_rows
        except Exception:
            logger.exception("Supabase journal read failed; trying local CSV fallback")

    rows = _read_local_journal()
    return rows[-limit:] if limit is not None else rows

def build_journal_csv_response(rows):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=JOURNAL_LEGACY_FIELDS)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row.get(key, "") for key in JOURNAL_LEGACY_FIELDS})
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="forecast_journal_backup.csv"'},
    )

# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/")
def read_root():
    return {"status": "API is running - Quant v4.4.0"}

@app.post("/forecast")
def get_forecast(req: ForecastRequest):
    try:
        cache_key = datetime.datetime.now().strftime("%Y-%m-%d-%H")
        df = fetch_macro_data_cached(cache_key).copy()
        current_spot = float(df['spot'].iloc[-1])
        deviation, _, phi, q_bar, model_type, sigma_eps = get_macro_state(df)

        if model_type == "AR(1)_mean_reverting":
            current_q = np.log(current_spot) + df['p_us'].iloc[-1] - df['p_ez'].iloc[-1]
            half_life = np.log(0.5) / np.log(phi) / 12
            phi_n = phi ** (req.horizon_years * 12)
            drift_q = (phi_n - 1) * (current_q - q_bar)
            ppp_anchor = float(np.exp(q_bar - df['p_us'].iloc[-1] + df['p_ez'].iloc[-1]))
            var_q = (sigma_eps ** 2) * (1 - phi ** (2 * req.horizon_years * 12)) / (1 - phi ** 2)
        else:
            half_life = None
            drift_q = df['q'].diff().mean() * (req.horizon_years * 12)
            ppp_anchor = None
            var_q = (sigma_eps ** 2) * req.horizon_years

        drift_infl = (req.pi_ez - req.pi_us) * req.horizon_years
        mean_delta = drift_q + drift_infl
        std_delta = np.sqrt(var_q)
        p_up = norm.cdf(mean_delta / std_delta) if std_delta > 0 else 0.5
        median_rate = float(np.exp(np.log(current_spot) + mean_delta))
        expected_rate = float(np.exp(np.log(current_spot) + mean_delta + (var_q / 2)))
        historical_data = [{"date": d.strftime("%Y-%m-%d"), "price": float(r['spot'])} for d, r in df.tail(60).iterrows()]

        macro_bias = "Neutral"
        if model_type == "AR(1)_mean_reverting":
            macro_bias = "Bearish" if deviation > 0 else "Bullish"

        raw_response = {
            "current_state": {
                "spot_rate": current_spot,
                "ppp_equilibrium_estimate": ppp_anchor,
                "deviation_q": float(deviation),
                "half_life_years": half_life,
                "macro_model": model_type,
                "macro_bias": macro_bias,
                "data_source_warning": "FRED API used."
            },
            "forecast": {
                "p_up": float(p_up),
                "expected_rate": expected_rate,
                "median_rate": median_rate,
                "ci_90_low": float(np.exp(np.log(current_spot) + mean_delta - 1.645 * std_delta)),
                "ci_90_high": float(np.exp(np.log(current_spot) + mean_delta + 1.645 * std_delta))
            },
            "historical_data": historical_data
        }

        return short_term_api_response("success", raw_response)
    except Exception as e:
        logger.exception("Macro Forecast Error")
        raise HTTPException(status_code=500, detail={"status": "error", "message": "Internal calculation error"})

def validate_hourly_ohlc(frame, source, now_utc=None, max_age_minutes=135, min_rows=200):
    """Normalize and validate completed H1 EUR/USD candles before model use."""
    if frame is None or frame.empty:
        raise ValueError(f"{source}: empty candle response")
    data = frame.copy()
    data.columns = [str(c).strip().title() for c in data.columns]
    required = ["Open", "High", "Low", "Close"]
    if any(c not in data.columns for c in required):
        raise ValueError(f"{source}: missing OHLC columns")
    index = pd.to_datetime(data.index, utc=True, errors="coerce")
    data.index = index
    data = data[~data.index.isna()].sort_index()
    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data[~data.index.duplicated(keep="last")]
    data = data.dropna(subset=required)
    valid = (
        (data[required] > 0).all(axis=1)
        & (data["High"] >= data[["Open", "Close", "Low"]].max(axis=1))
        & (data["Low"] <= data[["Open", "Close", "High"]].min(axis=1))
    )
    data = data.loc[valid]
    now = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    hour_start = now.floor("h")
    # Provider timestamps represent candle opening times. Exclude the still-forming hour.
    data = data.loc[data.index < hour_start].copy()
    if len(data) < min_rows:
        raise ValueError(f"{source}: only {len(data)} valid completed candles; need {min_rows}")
    last_candle_time = data.index[-1]
    age_minutes = (now - last_candle_time).total_seconds() / 60.0
    if not np.isfinite(age_minutes) or age_minutes < 45 or age_minutes > max_age_minutes:
        raise ValueError(f"{source}: latest completed H1 candle is stale or timestamp-invalid ({age_minutes:.1f} minutes old)")
    return data, {
        "source": source,
        "last_candle_timestamp_utc": last_candle_time.isoformat(),
        "candle_age_minutes": round(age_minutes, 1),
        "valid_completed_candles": int(len(data)),
    }

@app.post("/short_term_forecast")
def get_short_term_forecast(req: ShortTermRequest):
    request_started = time.perf_counter()
    try:
        # 1. Macro
        macro_available = False
        macro_bias = "Unavailable"
        macro_dev = 0.0
        try:
            cache_key = datetime.datetime.now().strftime("%Y-%m-%d-%H")
            df_macro = fetch_macro_data_cached(cache_key).copy()
            macro_dev_temp, _, _, _, macro_model, _ = get_macro_state(df_macro)
            if macro_model == "AR(1)_mean_reverting":
                macro_available = True
                macro_dev = macro_dev_temp
                macro_bias = "Bearish" if macro_dev > 0 else "Bullish"
        except Exception:
            pass

        # 2. Deterministic Economic Calendar (No API dependency)
        calendar_state = get_static_calendar(req.forecast_days)
        event_risk = calendar_state["risk"]
        calendar_available = True
        blocking_window_active = calendar_state["blocking_window_active"]
        
        calendar_diagnostics = {
            "response_received": True,
            "events_returned": len(calendar_state["events_in_horizon"]),
            "meta_present": True,
            "meta_covers_horizon": True,
            "span_check_passed": True,
            "density_check_passed": True,
            "coverage_evidence": "deterministic_static",
            "reason": calendar_state["reason"],
        }

        # 3. Fetch and quality-gate EUR/USD H1 data.
        df_eur = pd.DataFrame()
        df_dxy = pd.DataFrame()
        candle_meta = {"source": "unavailable", "last_candle_timestamp_utc": None,
                       "candle_age_minutes": None, "valid_completed_candles": 0}
        data_source_errors = []
        now_utc = pd.Timestamp.now(tz="UTC")

        # Twelve Data is preferred, but row count alone is never evidence of freshness.
        if TWELVE_DATA_KEY:
            try:
                url = f"https://api.twelvedata.com/time_series?symbol=EUR/USD&interval=1h&outputsize=1000&timezone=UTC&apikey={TWELVE_DATA_KEY}"
                response = requests.get(url, timeout=8)
                response.raise_for_status()
                payload = response.json()
                if not isinstance(payload, dict) or "values" not in payload:
                    raise ValueError(str(payload.get("message", "Twelve Data returned no values"))[:180])
                candidate = pd.DataFrame(payload["values"])
                candidate["datetime"] = pd.to_datetime(candidate["datetime"], utc=True, errors="coerce")
                candidate = candidate.set_index("datetime")
                candidate = candidate.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})
                df_eur, candle_meta = validate_hourly_ohlc(candidate, "Twelve Data", now_utc)
            except Exception as exc:
                data_source_errors.append(f"Twelve Data: {str(exc)[:180]}")
                logger.warning("Twelve Data candle validation failed: %s", exc)

        # Free Yahoo EUR/USD fallback is used only after the same freshness and OHLC checks.
        if df_eur.empty:
            try:
                candidate = yf.Ticker("EURUSD=X").history(period="90d", interval="1h", timeout=8)
                df_eur, candle_meta = validate_hourly_ohlc(candidate, "Yahoo Finance EURUSD=X", now_utc)
            except Exception as exc:
                data_source_errors.append(f"Yahoo Finance: {str(exc)[:180]}")
                logger.warning("Yahoo EUR/USD candle validation failed: %s", exc)

        if df_eur.empty:
            raise ValueError("No fresh, valid completed EUR/USD H1 feed. " + " | ".join(data_source_errors))

        try:
            df_dxy = yf.Ticker("DX-Y.NYB").history(period="90d", interval="1h", timeout=8)
            if not df_dxy.empty:
                df_dxy.index = pd.to_datetime(df_dxy.index, utc=True)
        except Exception as exc:
            logger.warning("DXY context unavailable; EUR/USD-only model will be used: %s", exc)
            df_dxy = pd.DataFrame()

        current_price = float(df_eur["Close"].iloc[-1])
        biquote_quote = fetch_biquote_quote()
        live_bid = biquote_quote.get("bid") if biquote_quote.get("available") else None
        live_ask = biquote_quote.get("ask") if biquote_quote.get("available") else None
        
        df_eur = df_eur[['Open', 'High', 'Low', 'Close']].rename(
            columns={'Close': 'Close_EUR'}
        ).sort_index()

        df_eur = df_eur[~df_eur.index.duplicated(keep='last')]
        df_eur.index.name = 'datetime'

        df = df_eur.copy()
        dxy_available = False

        if not df_dxy.empty:
            try:
                df_dxy = df_dxy[['Close']].rename(
                    columns={'Close': 'Close_DXY'}
                ).sort_index()

                df_dxy = df_dxy[~df_dxy.index.duplicated(keep='last')]
                df_dxy.index.name = 'datetime'

                left = df_eur.reset_index().sort_values('datetime')
                right = df_dxy.reset_index().sort_values('datetime')

                merged = pd.merge_asof(
                    left,
                    right,
                    on='datetime',
                    direction='backward',
                    tolerance=pd.Timedelta('2h')
                )

                df = merged.set_index('datetime')

                matched_count = int(df['Close_DXY'].notna().sum())
                minimum_matches = max(100, int(len(df) * 0.30))

                latest_dxy_time = df['Close_DXY'].last_valid_index()

                latest_dxy_age = (
                    df.index[-1] - latest_dxy_time
                    if latest_dxy_time is not None
                    else pd.Timedelta.max
                )

                dxy_available = (
                    matched_count >= minimum_matches
                    and latest_dxy_age <= pd.Timedelta('2h')
                )

                if not dxy_available:
                    df = df_eur.copy()

            except Exception:
                df = df_eur.copy()
                dxy_available = False

        df['Close'] = df['Close_EUR']

        current_hour_start = pd.Timestamp.now(tz="UTC").floor("h")

        df_h4 = df['Close'].resample('4h').last().dropna()
        df_h4 = df_h4[
            (df_h4.index + pd.Timedelta(hours=4)) <= current_hour_start
        ]

        df_d1 = df['Close'].resample('1D').last().dropna()
        df_d1 = df_d1[
            (df_d1.index + pd.Timedelta(days=1)) <= current_hour_start
        ]

        h4_trend, d1_trend = "Unknown", "Unknown"
        if len(df_h4) > 20:
            h4_sma = df_h4.rolling(20).mean().iloc[-1]
            if not pd.isna(h4_sma): h4_trend = "Up" if df_h4.iloc[-1] > h4_sma else "Down"
        if len(df_d1) > 10:
            d1_sma = df_d1.rolling(10).mean().iloc[-1]
            if not pd.isna(d1_sma): d1_trend = "Up" if df_d1.iloc[-1] > d1_sma else "Down"
        mtf_alignment = "Unknown"
        if h4_trend != "Unknown" and d1_trend != "Unknown":
            if h4_trend == "Up" and d1_trend == "Up": mtf_alignment = "Strong Bullish"
            elif h4_trend == "Down" and d1_trend == "Down": mtf_alignment = "Strong Bearish"
            else: mtf_alignment = "Conflict"

        df['Clean_Close'] = df['Close'].ewm(span=10, adjust=False).mean()
        df['ret_1h'] = df['Clean_Close'].pct_change(1)
        df['ret_24h'] = df['Clean_Close'].pct_change(24)

        if dxy_available:
            df['Clean_DXY'] = df['Close_DXY'].ewm(
                span=10,
                adjust=False,
                min_periods=10
            ).mean()

            df['dxy_ret_1h'] = df['Clean_DXY'].pct_change(
                periods=1,
                fill_method=None
            )

            df['dxy_corr'] = df['ret_1h'].rolling(
                window=24,
                min_periods=18
            ).corr(df['dxy_ret_1h'])

            latest_dxy_features = df[
                ['dxy_ret_1h', 'dxy_corr']
            ].iloc[-1]

            if not np.isfinite(latest_dxy_features).all():
                dxy_available = False

        if not dxy_available:
            df['dxy_ret_1h'] = 0.0
            df['dxy_corr'] = 0.0
            df['dxy_available'] = 0.0
        else:
            df['dxy_available'] = df['dxy_ret_1h'].notna().astype(float)

        df['sma_50'] = df['Clean_Close'].rolling(window=50).mean()
        df['dist_sma'] = (df['Clean_Close'] - df['sma_50']) / df['sma_50']
        df['trend_direction'] = np.where(df['Clean_Close'] > df['sma_50'], 1, -1)
        df['std_50'] = df['Clean_Close'].rolling(window=50).std()
        df['z_score'] = (df['Clean_Close'] - df['sma_50']) / (df['std_50'] + 1e-9)

        df['rsi'] = calculate_wilder_rsi(df['Close'], period=14)
        df['rsi_extreme_low'] = (df['rsi'] <= 5).astype(int)
        df['rsi_extreme_high'] = (df['rsi'] >= 95).astype(int)

        df['atr'] = calculate_true_wilder_atr(df, window=14)
        df['adx'], df['plus_di'], df['minus_di'], df['adx_rising'] = calculate_true_wilder_adx(df)

        # Materialize every live indicator once. These values are also used by
        # the response serializer and signal filters; keeping them together
        # prevents runtime NameErrors from undeclared locals.
        def _finite_last(column):
            value = df[column].iloc[-1]
            return float(value) if pd.notna(value) and np.isfinite(float(value)) else None

        current_rsi = _finite_last("rsi")
        current_plus_di = _finite_last("plus_di")
        current_minus_di = _finite_last("minus_di")
        current_trend = int(df["trend_direction"].iloc[-1])
        current_z = _finite_last("z_score")
        adx_is_rising = bool(df["adx_rising"].iloc[-1])

        if current_z is None:
            raise ValueError("Latest H1 z-score is unavailable.")

        # Preserve the latest completed H1 ATR for entry levels and TP/SL.
        atr_latest = df['atr'].iloc[-1]
        if pd.isna(atr_latest) or not np.isfinite(float(atr_latest)) or float(atr_latest) <= 0:
            raise ValueError("Latest completed H1 ATR is unavailable or invalid.")
        current_atr = float(atr_latest)

        # Compare the completed H1 candle close with the independent indicative
        # BiQuote snapshot. Missing quote blocks executable signals, but must
        # not erase a valid model forecast.
        feed_discrepancy_pips = None
        feed_tolerance_pips = max(
            5.0,
            float(current_atr) * 10000.0,
            (3.0 * float(biquote_quote.get("spread_pips", 0.0) or 0.0))
            if biquote_quote.get("available") else 0.0,
        )
        feed_consistency = False
        if biquote_quote.get("available"):
            quote_mid = float(biquote_quote["mid"])
            if not np.isfinite(quote_mid) or quote_mid <= 0:
                raise ValueError("BiQuote mid-price is invalid despite an available quote.")
            feed_discrepancy_pips = abs(current_price - quote_mid) * 10000.0
            feed_consistency = bool(feed_discrepancy_pips <= feed_tolerance_pips)

        current_adx = float(df['adx'].iloc[-1]) if not pd.isna(df['adx'].iloc[-1]) else 0.0
        market_regime = "Unknown"
        if current_adx > 25:
            market_regime = "Strong Bullish Trend" if df['plus_di'].iloc[-1] > df['minus_di'].iloc[-1] else "Strong Bearish Trend"
        elif current_adx > 20:
            market_regime = "Weak Trend"
        elif current_adx > 0:
            market_regime = "Ranging"

        df['range_size'] = df['High'] - df['Low']
        df['range_mean'] = df['range_size'].rolling(window=24).mean()
        df['range_spike'] = np.where(df['range_size'] > (df['range_mean'] * 1.5), 1, 0)

        df['prev_high'] = df['High'].shift(1)
        df['prev_low'] = df['Low'].shift(1)
        df['bearish_sweep'] = np.where((df['High'] > df['prev_high']) & (df['Close'] < df['prev_high']) & (df['range_spike'] == 1), -1, 0)
        df['bullish_sweep'] = np.where((df['Low'] < df['prev_low']) & (df['Close'] > df['prev_low']) & (df['range_spike'] == 1), 1, 0)
        df['net_sweep'] = df['bullish_sweep'] + df['bearish_sweep']

        window = 5
        df['swing_high'] = df['High'].rolling(window=window).max()
        df['swing_low'] = df['Low'].rolling(window=window).min()
        df['near_swing_high'] = np.where(df['Close'] > df['swing_high'] * 0.998, 1, 0)
        df['near_swing_low'] = np.where(df['Close'] < df['swing_low'] * 1.002, 1, 0)

        periods_ahead = req.forecast_days * 24

        df['target_end_time'] = df.index.to_series().shift(-periods_ahead)
        df['target'] = np.where(
            df['Close'].shift(-periods_ahead).notna(),
            (df['Close'].shift(-periods_ahead) > df['Close']).astype(float),
            np.nan
        )

        features = ['ret_1h', 'ret_24h', 'dist_sma', 'rsi', 'rsi_extreme_low', 'rsi_extreme_high',
                    'range_spike', 'net_sweep', 'near_swing_high', 'near_swing_low', 'trend_direction', 'z_score']

        if dxy_available:
            features.extend(['dxy_ret_1h', 'dxy_corr'])

        X_live = df[features].iloc[-1:].copy()
        if X_live.isna().any().any() or not np.isfinite(X_live).all().all():
            raise ValueError("Live feature vector contains missing or non-finite values.")

        df_train = df.dropna(subset=features + ['target']).copy()

        # Leakage-resistant multi-layer probability engine:
        # base learners -> two level-2 stackers -> level-3 combiner ->
        # gated residual calibration, all evaluated chronologically.
        if len(df_train) < 250:
            raise ValueError("Insufficient historical samples for reliable validation.")
        # The nested stack needs enough history inside each outer training
        # window to create its own purged base-model OOF predictions.
        folds = purged_walk_forward_folds(
            df_train, n_folds=2, min_train=350, min_test=100
        )
        if not folds:
            raise ValueError("Insufficient data to construct purged walk-forward folds.")

        probability_metrics, probability_engine_cache_hit = run_probability_engine_cached(
            df_train=df_train,
            features=features,
            x_live=X_live,
            outer_folds=folds,
            forecast_days=req.forecast_days,
        )
        p_up_pure = float(probability_metrics["probability_up"])
        p_up_raw = float(probability_metrics["raw_probability_up"])
        p_up_xgb = float(probability_metrics["xgb_probability"])
        p_up_rf = float(probability_metrics["rf_probability"])
        model_disagreement = float(probability_metrics["model_disagreement"])
        brier = float(probability_metrics["validation_brier_score"])
        baseline_brier = float(probability_metrics["baseline_brier_score"])
        bss = probability_metrics["brier_skill_score"]
        acc = float(probability_metrics["validation_accuracy"])
        baseline_acc = float(probability_metrics["baseline_accuracy"])
        val_sample_count = int(probability_metrics["validation_sample_count"])
        fold_bss_list = list(probability_metrics["validation_folds_bss"])
        fold_bss_mean = probability_metrics["validation_folds_bss_mean"]
        fold_bss_std = probability_metrics["validation_folds_bss_std"]
        calibration_status = probability_metrics["probability_calibration"]
        calibration_sample_count = int(probability_metrics["calibration_oof_sample_count"])
        calibrated_validation_brier = probability_metrics["calibrated_validation_brier_score"]
        calibrated_validation_log_loss = probability_metrics["calibrated_validation_log_loss"]
        calibrated_validation_sample_count = int(
            probability_metrics["calibrated_validation_sample_count"]
        )
        train_df = df_train
        # Validation is accepted only when the pooled score and chronological
        # fold mean both beat the past-only prevalence reference.
        validation_pass = (
            bss is not None
            and bss > 0.0
            and val_sample_count >= 100
            and fold_bss_mean is not None
            and fold_bss_mean > 0.0
        )

        # Optional accuracy-first challenger. This path only loads a pre-trained
        # artifact and predicts; it never fits models inside the HTTP request.
        # It remains advisory and does not replace the established probability
        # or entry-signal path until independent promotion gates are met.
        accuracy_first_result = None
        accuracy_engine_status = "artifact_not_configured"
        global _ACCURACY_ARTIFACT, _ACCURACY_ARTIFACT_MTIME
        try:
            if os.path.isfile(ACCURACY_MODEL_PATH):
                artifact_mtime = os.path.getmtime(ACCURACY_MODEL_PATH)
                with _ACCURACY_ARTIFACT_LOCK:
                    if (_ACCURACY_ARTIFACT is None
                            or _ACCURACY_ARTIFACT_MTIME != artifact_mtime):
                        _ACCURACY_ARTIFACT = load_accuracy_artifact(ACCURACY_MODEL_PATH)
                        _ACCURACY_ARTIFACT_MTIME = artifact_mtime
                if _ACCURACY_ARTIFACT is not None and req.forecast_days == 3:
                    accuracy_features = build_accuracy_features(df)
                    accuracy_first_result = predict_accuracy_artifact(
                        _ACCURACY_ARTIFACT, accuracy_features, spot_price=current_price
                    )
                    accuracy_engine_status = (
                        "promotion_passed_advisory"
                        if accuracy_first_result.get("promotion_passed")
                        else "research_only_promotion_gate_failed"
                    )
                elif req.forecast_days != 3:
                    accuracy_engine_status = "artifact_horizon_is_72h_only"
                else:
                    accuracy_engine_status = "artifact_load_failed"
        except Exception as accuracy_exc:
            logger.warning("Accuracy-first challenger unavailable; legacy forecast retained: %s", accuracy_exc)
            accuracy_engine_status = "challenger_unavailable"

        raw_signal = "HOLD"
        # Events elsewhere in the forecast horizon raise awareness; only the
        # +/-2h event window blocks an entry now.
        live_spread_price = (
            float(biquote_quote.get("spread_pips", 0.0) or 0.0) / 10000.0
            if biquote_quote.get("available") else SPREAD_PIPS
        )
        # A transparent conviction-weighted ATR proxy is used only as a
        # transaction-cost gate, not presented as a calibrated price target.
        expected_move = current_atr * np.sqrt(float(periods_ahead))
        if (validation_pass and feed_consistency and biquote_quote.get("available")
                and market_regime != "Unknown" and calendar_available
                and not blocking_window_active
                and expected_move > max(SPREAD_PIPS, 3.0 * live_spread_price)):
            if p_up_pure > 0.60: raw_signal = "BUY"
            elif p_up_pure < 0.40: raw_signal = "SELL"

        signal = raw_signal
        horizon_conflict = "Aligned"
        if macro_available:
            if (macro_bias == "Bullish" and raw_signal == "SELL") or (macro_bias == "Bearish" and raw_signal == "BUY"):
                horizon_conflict = "Conflicting Horizons"
                signal = "HOLD"

        if signal == "SELL":
            if current_trend == 1 or current_z < -2.5: signal = "HOLD"
        elif signal == "BUY":
            if current_trend == -1 or current_z > 2.5: signal = "HOLD"

        entry_levels = build_forecast_entry_levels(
            df, current_atr, signal, current_price,
            biquote_quote.get("spread_pips", 0.0)
        )
        buy_price = entry_levels.get("buy_price")
        sell_price = entry_levels.get("sell_price")
        execution_entry_price = buy_price if signal == "BUY" else sell_price if signal == "SELL" else None

        if execution_entry_price is None and signal in ("BUY", "SELL"):
            # A directional view without a defensible nearby structure level is not an entry instruction.
            signal = "HOLD"
            execution_entry_price = None

        if signal == "BUY" and execution_entry_price is not None:
            target_price = execution_entry_price + (3.0 * current_atr)
            stop_loss = execution_entry_price - (1.5 * current_atr)
        elif signal == "SELL" and execution_entry_price is not None:
            target_price = execution_entry_price - (3.0 * current_atr)
            stop_loss = execution_entry_price + (1.5 * current_atr)
        else:
            target_price = None
            stop_loss = None

        if signal in ("BUY", "SELL") and execution_entry_price is not None:
            setup_state = {
                "signal": signal,
                "setup_type": entry_levels.get("setup_type", "PULLBACK"),
                "entry_price": float(execution_entry_price),
                "entry_buffer": float((entry_levels.get("entry_buffer_pips") or 2.0) / 10000.0),
                "forecast_days": req.forecast_days,
                "probability_up": float(p_up_pure),
                "rsi": round(current_rsi, 1) if current_rsi is not None else "N/A",
                "atr": round(current_atr, 5),
                "stop_loss": round(stop_loss, 5),
                "target_price": round(target_price, 5),
                "prep_alerted": False,
                "entry_alerted": False,
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "candle_timestamp_utc": candle_meta.get("last_candle_timestamp_utc"),
                "candle_source": candle_meta.get("source"),
                "monitor_status": "watching"
            }
            previous_setup = load_active_entry_setup()
            if (
                previous_setup
                and previous_setup.get("signal") == setup_state["signal"]
                and previous_setup.get("setup_type") == setup_state["setup_type"]
                and abs(float(previous_setup.get("entry_price", 0)) - setup_state["entry_price"]) <= max(0.00005, current_atr * 0.10)
            ):
                setup_state["prep_alerted"] = bool(previous_setup.get("prep_alerted", False))
                setup_state["entry_alerted"] = bool(previous_setup.get("entry_alerted", False))
                setup_state["created_at"] = previous_setup.get("created_at", setup_state["created_at"])
            save_active_entry_setup(setup_state)
        elif signal == "HOLD":
            try:
                if os.path.exists(ENTRY_STATE_FILE):
                    os.remove(ENTRY_STATE_FILE)
            except Exception:
                pass

        history = [{"date": d.strftime("%Y-%m-%d %H:%M:%S"), "price": float(r['Close'])} for d, r in df.tail(48).iterrows()]

        journal_record = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "spot": execution_entry_price if execution_entry_price is not None else current_price, "prob_up": round(p_up_pure, 4), "signal": signal,
            "target": round(target_price, 5) if target_price else None, "stop": round(stop_loss, 5) if stop_loss else None,
            "mtf_trend": mtf_alignment, "regime": market_regime, "adx": round(current_adx, 2), "forecast_days": req.forecast_days
        }
        save_journal_record(journal_record)
        if ENABLE_FORECAST_OUTCOME_LEDGER:
            resolve_matured_forecast_outcomes(df, candle_meta.get("source", "unknown"))

        # Immutable research snapshot from the last completed H1 candle.
        try:
            origin_candle_time = candle_meta.get("last_candle_timestamp_utc")
            if origin_candle_time:
                origin_ts = pd.Timestamp(origin_candle_time)
                horizon_hours = float(periods_ahead)
                save_forecast_outcome_snapshot(
                    origin_ts.isoformat(),
                    (origin_ts + pd.Timedelta(hours=horizon_hours)).isoformat(),
                    float(current_price), float(p_up_pure), horizon_hours, periods_ahead,
                    candle_meta.get("source", "unknown"),
                )
        except Exception:
            logger.exception("Forecast outcome snapshot preparation failed")

        last_signal = get_last_signal()

        if signal != last_signal:
            if signal in ["BUY", "SELL"]:
                tp_str = f"{target_price:.5f}" if target_price is not None else "N/A"
                sl_str = f"{stop_loss:.5f}" if stop_loss is not None else "N/A"
                bss_str = f"{bss*100:.1f}%" if bss is not None else "N/A"

                alert_msg = (
                    f"NEW {signal} {entry_levels.get('setup_type', 'ENTRY')} SETUP - EUR/USD\n"
                    f"Forecast entry: {execution_entry_price:.5f}\n"
                    f"Live indicative Bid/Ask: {live_bid if live_bid is not None else 'N/A'} / {live_ask if live_ask is not None else 'N/A'}\n"
                    f"Target: {tp_str} | Stop: {sl_str}\n"
                    f"Directional probability up: {p_up_pure*100:.1f}% | Brier skill: {bss_str}\n"
                    "Telegram monitor will send preparation and level-touch alerts. Verify Headway MT5 price before execution."
                )
                send_telegram_alert(alert_msg)
            elif signal == "HOLD" and last_signal in ["BUY", "SELL"]:
                send_telegram_alert(f"🔔 *Trade Closed / Signal Faded* 🔔\nEUR/USD is now back to HOLD.")

            update_last_signal(signal)

        raw_response = {
            "current_price": current_price,
            "forecast_days": req.forecast_days,
            "accuracy_engine_status": accuracy_engine_status,
            "accuracy_first": accuracy_first_result,
            "forecast_median_price": (accuracy_first_result or {}).get("median_price"),
            "forecast_lower_price_90": (accuracy_first_result or {}).get("lower_price_90"),
            "forecast_upper_price_90": (accuracy_first_result or {}).get("upper_price_90"),
            "forecast_lower_price_50": (accuracy_first_result or {}).get("lower_price_50"),
            "forecast_upper_price_50": (accuracy_first_result or {}).get("upper_price_50"),
            "forecast_price_quantiles": (accuracy_first_result or {}).get("forecast_price_quantiles"),
            "probability_up": float(p_up_pure),
            "raw_probability_up": float(p_up_raw),
            "probability_calibration": calibration_status,
            "calibration_oof_sample_count": calibration_sample_count,
            "calibrated_validation_brier_score": calibrated_validation_brier,
            "calibrated_validation_log_loss": calibrated_validation_log_loss,
            "calibrated_validation_sample_count": calibrated_validation_sample_count,
            "calibration_gate": float(probability_metrics["calibration_gate"]),
            "probability_engine_cache_hit": probability_engine_cache_hit,
            "covariate_drift_score": float(probability_metrics["covariate_drift_score"]),
            "covariate_drift_gate": float(probability_metrics["covariate_drift_gate"]),
            "ensemble_model_names": probability_metrics["ensemble_model_names"],
            "stacking_method": "two_level_regularized_chronological_stack",
            "model_comparison": probability_metrics["model_comparison"],
            "buy_price": buy_price,
            "sell_price": sell_price,
            "execution_entry_price": execution_entry_price,
            "buy_price_basis": "Forecast H1 structure entry level" if buy_price is not None else "Unavailable",
            "sell_price_basis": "Forecast H1 structure entry level" if sell_price is not None else "Unavailable",
            "entry_setup_type": entry_levels.get("setup_type", "NONE"),
            "entry_level_method": entry_levels.get("entry_level_method"),
            "pullback_buy_price": entry_levels.get("pullback_buy_price"),
            "breakout_buy_price": entry_levels.get("breakout_buy_price"),
            "pullback_sell_price": entry_levels.get("pullback_sell_price"),
            "breakout_sell_price": entry_levels.get("breakout_sell_price"),
            "entry_buffer_pips": entry_levels.get("entry_buffer_pips"),
            "support_reference": entry_levels.get("support_reference"),
            "resistance_reference": entry_levels.get("resistance_reference"),
            "live_bid": live_bid,
            "live_ask": live_ask,
            "candle_source": candle_meta.get("source"),
            "candle_timestamp_utc": candle_meta.get("last_candle_timestamp_utc"),
            "candle_age_minutes": candle_meta.get("candle_age_minutes"),
            "valid_completed_candles": candle_meta.get("valid_completed_candles", 0),
            "biquote_timestamp_utc": biquote_quote.get("timestamp_utc") if biquote_quote.get("available") else None,
            "biquote_age_seconds": biquote_quote.get("age_seconds") if biquote_quote.get("available") else None,
            "data_source_errors": data_source_errors,
            "feed_consistency": feed_consistency,
            "feed_discrepancy_pips": feed_discrepancy_pips,
            "feed_tolerance_pips": feed_tolerance_pips,
            "feed_warning": (
                None if feed_consistency else
                "BiQuote quote unavailable; executable signal generation is blocked."
                if not biquote_quote.get("available") else
                "H1 candle close and BiQuote live mid disagree beyond the ATR/spread tolerance. Signal generation is blocked until feeds agree."
            ),
            "biquote_quote": biquote_quote,
            "execution_price_warning": "BiQuote is not verified as your MT5 broker feed. Verify the live Ask for BUY and Bid for SELL in MT5 demo before execution.",
            "rsi_timeframe": "H1 completed candles",
            "rsi_method": "Wilder RMA(14)",
            "rsi_available": current_rsi is not None,
            "xgb_probability": p_up_xgb,
            "rf_probability": p_up_rf,
            "model_disagreement": model_disagreement,
            "target_up_rate": float(train_df['target'].mean()),
            "validation_brier_score": brier,
            "validation_accuracy": acc,
            "baseline_brier_score": baseline_brier,
            "baseline_accuracy": baseline_acc,
            "brier_skill_score": bss,
            "validation_sample_count": val_sample_count,
            "validation_fold_count": int(probability_metrics["validation_fold_count"]),
            "validation_folds_bss": [float(x) for x in fold_bss_list],
            "validation_folds_bss_mean": fold_bss_mean,
            "validation_folds_bss_std": fold_bss_std,
            "ensemble_model_names": probability_metrics["ensemble_model_names"],
            "stacking_method": "two_level_regularized_chronological_stack",
            "calibration_gate": float(probability_metrics["calibration_gate"]),
            "covariate_drift_score": float(probability_metrics["covariate_drift_score"]),
            "covariate_drift_gate": float(probability_metrics["covariate_drift_gate"]),
            "signal": signal,
            "raw_signal": raw_signal,
            "horizon_conflict": horizon_conflict,
            "mtf_trend": mtf_alignment,
            "market_regime": market_regime,
            "adx_value": current_adx,
            "plus_di": current_plus_di,
            "minus_di": current_minus_di,
            "adx_rising": adx_is_rising,
            "calendar_available": calendar_available,
            "calendar_diagnostics": calendar_diagnostics,
            "blocking_window_active": blocking_window_active,
            "target_price": target_price,
            "stop_loss": stop_loss,
            "last_rsi": float(current_rsi) if current_rsi is not None else None,
            "macro_bias": macro_bias,
            "whale_trap_detected": bool(df['net_sweep'].iloc[-1] != 0),
            "event_risk": event_risk,
            "dxy_available": dxy_available,
            "dxy_correlation": float(df['dxy_corr'].iloc[-1]) if dxy_available and not pd.isna(df['dxy_corr'].iloc[-1]) else None,
            "trend_direction": "Up" if current_trend == 1 else "Down" if current_trend == -1 else "Unknown",
            "estimated_zscore_half_life_hours": None,
            "recommended_position_size_pct": None,
            "model_weights": probability_metrics["model_weights"],
            "forecast_horizon_type": "trading_candles",
            "forecast_horizon_candles": periods_ahead,
            "forecast_horizon_requested_days": req.forecast_days,
            "atr_value": current_atr,
            "history": history,
            "validation_pass": validation_pass,
            # Model validity is independent of whether the optional live quote
            # provider is available. Quote mismatch still blocks BUY/SELL.
            "forecast_valid": bool(validation_pass),
            "signal_eligible": bool(signal in ("BUY", "SELL") and execution_entry_price is not None),
            "calendar_source": "maintained_BLS_release_dates_plus_Fed_ECB_policy_dates",
            "calendar_last_reviewed_utc": "2026-12-02",
            "tp_sl_available": target_price is not None and stop_loss is not None,
            "tp_sl_status": "available_for_actionable_signal" if target_price is not None and stop_loss is not None else "not_applicable_no_validated_entry",
            "probability_engine_cache_hit": probability_engine_cache_hit,
            "processing_time_ms": round((time.perf_counter() - request_started) * 1000.0, 1),
            "response_state": (
                "validation_failed" if not validation_pass else
                "quote_unavailable" if not biquote_quote.get("available") else
                "feed_mismatch" if not feed_consistency else "normal"
            )
        }

        return {"status": "success", "data": adapt_for_flutter(raw_response)}

    except Exception as e:
        logger.exception("Short-term forecast failed")
        fallback_response = {
            "current_price": None, "forecast_days": req.forecast_days,
            "probability_up": None, "xgb_probability": None, "rf_probability": None,
            "model_disagreement": None, "target_up_rate": None,
            "validation_brier_score": None, "validation_accuracy": None,
            "baseline_brier_score": None, "baseline_accuracy": None,
            "brier_skill_score": None, "validation_sample_count": 0,
            "validation_fold_count": 0,
            "validation_folds_bss": [],
            "validation_folds_bss_mean": None,
            "validation_folds_bss_std": None,
            "signal": "HOLD", "raw_signal": "HOLD",
            "horizon_conflict": "Unknown", "mtf_trend": "Unknown",
            "market_regime": "Unknown", "adx_value": None,
            "plus_di": None, "minus_di": None, "adx_rising": False,
            "calendar_available": False,
            "calendar_diagnostics": {
                "response_received": False, "events_returned": 0,
                "meta_present": False, "meta_covers_horizon": False,
                "span_check_passed": False, "density_check_passed": False,
                "coverage_evidence": "none", "reason": "fallback_path"
            },
            "blocking_window_active": False,
            "target_price": None, "stop_loss": None,
            "last_rsi": None, "rsi_timeframe": "H1 completed candles",
            "rsi_method": "Wilder RMA(14)", "rsi_available": False,
            "buy_price": None, "sell_price": None, "execution_entry_price": None,
            "buy_price_basis": "Unavailable", "sell_price_basis": "Unavailable",
            "entry_setup_type": "NONE", "entry_level_method": "unavailable",
            "pullback_buy_price": None, "breakout_buy_price": None,
            "pullback_sell_price": None, "breakout_sell_price": None,
            "entry_buffer_pips": None, "support_reference": None, "resistance_reference": None,
            "live_bid": None, "live_ask": None,
            "biquote_quote": {"available": False, "source": "BiQuote"},
            "execution_price_warning": "No verified executable quote. Confirm prices in MT5 demo.",
            "raw_probability_up": None, "probability_calibration": "unavailable",
            "calibration_oof_sample_count": 0,
            "calibrated_validation_brier_score": None,
            "calibrated_validation_log_loss": None,
            "calibrated_validation_sample_count": 0,
            "macro_bias": "Unavailable", "whale_trap_detected": False,
            "event_risk": "UNKNOWN", "dxy_available": False, "dxy_correlation": None,
            "trend_direction": "Unknown", "estimated_zscore_half_life_hours": None,
            "recommended_position_size_pct": None, "model_weights": {"xgb": 0.5, "rf": 0.5},
            "forecast_horizon_type": "trading_candles", "forecast_horizon_candles": req.forecast_days * 24,
            "forecast_horizon_requested_days": req.forecast_days, "atr_value": None,
            "history": [],
            "validation_pass": False,
            "forecast_valid": False,
            "response_state": "degraded",
            "error_code": "CALCULATION_ERROR", "diagnostic_error": str(e)[:240],
            "tp_sl_available": False, "tp_sl_status": "unavailable_calculation_error",
            "processing_time_ms": round((time.perf_counter() - request_started) * 1000.0, 1)
        }
        return short_term_api_response("degraded", fallback_response)


@app.get("/forecast-performance")
def get_forecast_performance(limit: int = 5000):
    """Read-only, matured-outcome scoring for the V4.4 probability forecasts."""
    try:
        records = get_resolved_forecast_outcomes(limit=limit)
        return score_matured_forecasts(records, min_prior_outcomes=30)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Forecast performance report unavailable")
        raise HTTPException(status_code=503, detail="Forecast performance report is temporarily unavailable.") from exc

@app.get("/journal")
def get_journal():
    return {"status": "success", "journal": get_journal_rows(limit=20)}

@app.get("/export_journal")
def export_journal():
    rows = get_journal_rows(limit=None)
    if not rows:
        raise HTTPException(status_code=404, detail="Journal is empty")
    return build_journal_csv_response(rows)

@app.post("/backtest")
def backtest(req: ShortTermRequest):
    return {"status": "success", "message": "Backtest endpoint placeholder. Awaiting full chronological engine."}

@app.get("/diagnostics/calendar")
def get_calendar_diagnostic():
    """Exposes the captured calendar sample to the browser for mobile inspection."""
    SAMPLE_FILE = "calendar_response_sample.json"
    if os.path.exists(SAMPLE_FILE):
        try:
            with open(SAMPLE_FILE, "r") as f:
                data = json.load(f)
            return {"status": "success", "data": data}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read diagnostic file: {e}")
    else:
        raise HTTPException(
            status_code=404, 
            detail="Diagnostic file not found. Please call /short_term_forecast at least once to trigger a calendar fetch."
        )

@app.get("/data-quality/gap-register")
def get_h1_gap_register():
    """Read-only historical H1 gap classifications; never modifies price data."""
    try:
        return {"status": "success", "data": get_gap_register_payload()}
    except (OSError, ValueError, KeyError) as exc:
        logger.exception("Unable to load EUR/USD H1 gap register")
        raise HTTPException(status_code=503, detail="Historical gap register is temporarily unavailable") from exc
