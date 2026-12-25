from fastapi import FastAPI, HTTPException, BackgroundTasks, Header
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
import hmac
import threading
import requests
import warnings
import datetime
import logging
import time
import csv
from zoneinfo import ZoneInfo
import jwt
from jwt import PyJWKClient
from jwt.exceptions import InvalidTokenError, PyJWKClientConnectionError
import io
import json
from statsmodels.tsa.stattools import adfuller
from probability_engine import run_probability_engine
from advanced_features import build_advanced_feature_frame
from short_term_features import (
    build_short_term_features,
    FEATURE_COLUMNS as SHORT_TERM_FEATURE_COLUMNS,
    SCREENED_FEATURE_COLUMNS,
)
from short_term_fan import build_conditional_fan_path
from market_microstructure import analyze_market_structure
from macro_data import SERIES_IDS
from macro_rates import RATE_SERIES, build_rate_yield_context, build_rate_yield_feature_frame
from fred_fetch import fetch_fred_series_map
from inflation_expectations import fetch_current_expectations
from macro_math import (
    fit_real_rate_dynamics,
    forecast_macro_from_history,
)
from trade_risk import (
    directional_lean_fields, daily_atr_from_hourly,
    trade_levels, backtest_atr_forecasts, classify_liquidity_risk,
    trade_ready_gate, execution_alert_signal,
)
from functools import lru_cache
from concurrent.futures import Future

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


GITHUB_OIDC_ISSUER = "https://token.actions.githubusercontent.com"
GITHUB_OIDC_AUDIENCE = "eurusd-v44-scheduler"
GITHUB_OIDC_REPOSITORY = "Antoniodecaprio/eurusd-backend"
GITHUB_OIDC_REF = "refs/heads/main"
GITHUB_OIDC_WORKFLOW_REF = (
    "Antoniodecaprio/eurusd-backend/"
    ".github/workflows/scheduled-eurusd-forecast.yml@refs/heads/main"
)
_GITHUB_OIDC_JWKS = PyJWKClient(
    f"{GITHUB_OIDC_ISSUER}/.well-known/jwks",
    cache_jwk_set=True,
    lifespan=3600,
)


def _scheduled_forecast_claims_are_trusted(claims):
    """Pin scheduled work to this repository, protected branch and workflow."""
    return bool(
        isinstance(claims, dict)
        and claims.get("repository") == GITHUB_OIDC_REPOSITORY
        and claims.get("ref") == GITHUB_OIDC_REF
        and claims.get("workflow_ref") == GITHUB_OIDC_WORKFLOW_REF
    )


def _verify_scheduled_forecast_oidc_token(token):
    """Verify a short-lived GitHub Actions OIDC token without shared static secrets."""
    if not isinstance(token, str) or not token or len(token) > 20000:
        raise HTTPException(status_code=403, detail="Missing or invalid scheduled-workflow identity.")
    try:
        signing_key = _GITHUB_OIDC_JWKS.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=GITHUB_OIDC_AUDIENCE,
            issuer=GITHUB_OIDC_ISSUER,
            leeway=60,
            options={"require": ["exp", "iat", "iss", "aud"]},
        )
    except PyJWKClientConnectionError as exc:
        logger.warning("GitHub Actions OIDC key retrieval failed: %s", exc)
        raise HTTPException(status_code=503, detail="Scheduled-workflow identity verification is temporarily unavailable.") from exc
    except InvalidTokenError as exc:
        raise HTTPException(status_code=403, detail="Scheduled-workflow identity token was rejected.") from exc
    except Exception as exc:
        logger.exception("Unexpected GitHub Actions OIDC verification failure")
        raise HTTPException(status_code=503, detail="Scheduled-workflow identity verification failed.") from exc
    if not _scheduled_forecast_claims_are_trusted(claims):
        raise HTTPException(status_code=403, detail="This repository, branch or workflow is not authorized to trigger forecasts.")
    return claims


def forecast_horizon_expiry_utc(candle_timestamp_utc, horizon_candles):
    """Return the expected end of H1 trading bars using the standard FX 24x5 week.

    Weekend closure follows 17:00 America/New_York Friday to 17:00 Sunday.
    Bank holidays are not modeled here; the separate liquidity-risk gate handles
    holidays and the UI also requires a fresh snapshot, quote and completed candle.
    """
    try:
        parsed = pd.to_datetime(candle_timestamp_utc, utc=True, errors="coerce")
        count = int(horizon_candles)
        if pd.isna(parsed) or count <= 0 or count > 24 * 7:
            return None
        cursor = parsed.to_pydatetime().astimezone(datetime.timezone.utc)
        remaining = count
        iterations = 0
        fx_tz = ZoneInfo("America/New_York")
        while remaining > 0 and iterations < count * 3 + 72:
            cursor += datetime.timedelta(hours=1)
            iterations += 1
            local = cursor.astimezone(fx_tz)
            weekday = local.weekday()
            market_closed = (
                weekday == 5
                or (weekday == 6 and local.hour < 17)
                or (weekday == 4 and local.hour >= 17)
            )
            if not market_closed:
                remaining -= 1
        if remaining:
            return None
        # The accepted timestamps above are H1 candle open times. Expiry is
        # the close of the final forecast candle, one hour after its open.
        cursor += datetime.timedelta(hours=1)
        return cursor.isoformat(timespec="seconds").replace("+00:00", "Z")
    except (TypeError, ValueError, OverflowError):
        return None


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

JOURNAL_LEGACY_FIELDS = [
    "timestamp", "spot", "prob_up", "signal", "target", "stop",
    "mtf_trend", "regime", "adx", "directional_lean", "lean_confidence",
    "lean_strength", "lean_validation_status", "daily_atr_14",
    "quote_bid", "quote_ask", "quote_timestamp_utc", "quote_spread_pips",
    "atr_entry_price", "atr_stop_loss", "atr_take_profit", "risk_level_status",
    "candle_timestamp_utc"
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
_SCHEDULED_FORECAST_LOCK = threading.Lock()
_PROBABILITY_CACHE_LOCK = threading.Lock()
_PROBABILITY_CACHE_MAX_ITEMS = 6
# Identical concurrent requests share one in-flight calculation per process.
# This prevents duplicate nested-CV training on the memory-constrained Render worker.
_PROBABILITY_INFLIGHT = {}
_ADVANCED_FEATURE_CACHE = {}
_ADVANCED_FEATURE_CACHE_LOCK = threading.Lock()
_ADVANCED_FEATURE_CACHE_MAX_ITEMS = 3


def build_advanced_features_cached(frame):
    """Cache deterministic advanced model output for byte-identical candle history."""
    close_frame = frame[["Close"]].copy()
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(close_frame, index=True).to_numpy(dtype="uint64").tobytes())
    key = digest.hexdigest()
    with _ADVANCED_FEATURE_CACHE_LOCK:
        cached = _ADVANCED_FEATURE_CACHE.get(key)
        if cached is not None:
            features, diagnostics = cached
            return features.copy(), copy.deepcopy(diagnostics), True
    features, diagnostics = build_advanced_feature_frame(close_frame)
    with _ADVANCED_FEATURE_CACHE_LOCK:
        _ADVANCED_FEATURE_CACHE[key] = (features.copy(), copy.deepcopy(diagnostics))
        while len(_ADVANCED_FEATURE_CACHE) > _ADVANCED_FEATURE_CACHE_MAX_ITEMS:
            _ADVANCED_FEATURE_CACHE.pop(next(iter(_ADVANCED_FEATURE_CACHE)), None)
    return features, diagnostics, False

# DXY is contextual only. Cache briefly and cool down after provider failure.
_DXY_CACHE_LOCK = threading.Lock()
_DXY_CACHE_TTL_SECONDS = 20 * 60
_DXY_FAILURE_COOLDOWN_SECONDS = 5 * 60
_DXY_CACHE_FRAME = None
_DXY_CACHE_TIME = 0.0
_DXY_FAILURE_UNTIL = 0.0


def fetch_dxy_hourly_cached():
    """Fetch DXY outside the lock; cache successes and throttle repeated failures."""
    global _DXY_CACHE_FRAME, _DXY_CACHE_TIME, _DXY_FAILURE_UNTIL
    now = time.monotonic()
    with _DXY_CACHE_LOCK:
        if (_DXY_CACHE_FRAME is not None
                and now - _DXY_CACHE_TIME <= _DXY_CACHE_TTL_SECONDS):
            return _DXY_CACHE_FRAME.copy(), "cached"
        if now < _DXY_FAILURE_UNTIL:
            return pd.DataFrame(), "cooldown_unavailable"

    try:
        frame = yf.Ticker("DX-Y.NYB").history(
            period="90d", interval="1h", timeout=8
        )
        if frame is None or frame.empty:
            raise ValueError("Yahoo returned empty DXY history")
        frame = frame.copy()
        frame.index = pd.to_datetime(frame.index, utc=True)
        with _DXY_CACHE_LOCK:
            _DXY_CACHE_FRAME = frame.copy()
            _DXY_CACHE_TIME = time.monotonic()
            _DXY_FAILURE_UNTIL = 0.0
        return frame, "fresh"
    except Exception as exc:
        with _DXY_CACHE_LOCK:
            _DXY_FAILURE_UNTIL = time.monotonic() + _DXY_FAILURE_COOLDOWN_SECONDS
        logger.warning("DXY provider failed; EUR/USD-only mode during cooldown: %s", exc)
        return pd.DataFrame(), "unavailable"



def _probability_cache_key(df_train, features, x_live, forecast_days):
    columns = list(features) + ["target", "target_end_time"]
    if "target_log_return" in df_train.columns:
        columns.append("target_log_return")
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
    """Cache exact-input results and coalesce identical concurrent calculations."""
    key = _probability_cache_key(df_train, features, x_live, forecast_days)
    with _PROBABILITY_CACHE_LOCK:
        cached = _PROBABILITY_CACHE.get(key)
        if cached is not None:
            return copy.deepcopy(cached), True

        pending = _PROBABILITY_INFLIGHT.get(key)
        is_owner = pending is None
        if is_owner:
            pending = Future()
            _PROBABILITY_INFLIGHT[key] = pending

    if not is_owner:
        # A concurrent request waits for the one calculation already in progress.
        # Exceptions are propagated to every waiter; no fallback forecast is made.
        return copy.deepcopy(pending.result()), True

    try:
        result = run_probability_engine(df_train, features, x_live, outer_folds)
        cached_result = copy.deepcopy(result)
        with _PROBABILITY_CACHE_LOCK:
            _PROBABILITY_CACHE[key] = cached_result
            while len(_PROBABILITY_CACHE) > _PROBABILITY_CACHE_MAX_ITEMS:
                oldest_key = next(iter(_PROBABILITY_CACHE))
                _PROBABILITY_CACHE.pop(oldest_key, None)
            _PROBABILITY_INFLIGHT.pop(key, None)
        pending.set_result(cached_result)
        return result, False
    except BaseException as exc:
        with _PROBABILITY_CACHE_LOCK:
            _PROBABILITY_INFLIGHT.pop(key, None)
        pending.set_exception(exc)
        raise

def short_term_feature_columns(dxy_available: bool, macro_features: list[str] | None = None) -> list[str]:
    """Return model inputs; DXY is included only when its feed passed quality checks."""
    features = [
        "ret_1h", "ret_24h", "dist_sma", "rsi", "rsi_extreme_low",
        "rsi_extreme_high", "range_spike", "net_sweep", "near_swing_high",
        "near_swing_low", "trend_direction", "z_score",
        "atr_pct", "adx", "di_spread", "macd_pct", "realized_vol_24",
    ]
    if dxy_available:
        features.extend(["dxy_ret_1h", "dxy_corr"])
    if macro_features:
        features.extend(macro_features)
    return features


class ShortTermRequest(BaseModel):
    forecast_days: int = Field(default=3, ge=1, le=7)


class ATRBacktestRequest(BaseModel):
    forecast_days: int = Field(default=3, ge=1, le=7)
    commission_round_turn_pips: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    buy_swap_pips_per_24h: float | None = Field(default=None, allow_inf_nan=False)
    sell_swap_pips_per_24h: float | None = Field(default=None, allow_inf_nan=False)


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
        'estimated_zscore_half_life_hours', 'atr_value', 'daily_atr_14',
        'atr_entry_price', 'atr_stop_loss', 'atr_take_profit', 'lean_confidence', 'macro_deviation_q',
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
    Build directional H1 entry candidates only from valid completed candles and
    confirmed five-bar swing pivots. No range-extreme fallback is permitted.
    """
    side = str(direction or "").upper()
    empty = {
        "buy_price": None, "sell_price": None, "setup_type": "NONE",
        "pullback_buy_price": None, "breakout_buy_price": None,
        "pullback_sell_price": None, "breakout_sell_price": None,
        "entry_buffer_pips": None,
        "entry_level_method": "confirmed_H1_pivots_plus_ATR",
        "entry_structure_valid": False,
        "entry_structure_status": "unavailable",
        "support_reference": None, "resistance_reference": None,
    }
    if side not in ("BUY", "SELL"):
        return {**empty, "entry_structure_status": "direction_not_confirmed"}
    if not isinstance(df, pd.DataFrame) or len(df) < 30:
        return {**empty, "entry_structure_status": "insufficient_completed_candles"}
    if atr is None or not np.isfinite(atr) or atr <= 0:
        return {**empty, "entry_structure_status": "atr_unavailable"}
    try:
        price = float(current_price)
        window = df[["Open", "High", "Low", "Close"]].iloc[-80:].apply(
            pd.to_numeric, errors="coerce"
        ).copy()
    except (KeyError, TypeError, ValueError, OverflowError):
        return {**empty, "entry_structure_status": "invalid_ohlc_columns_or_price"}
    if not np.isfinite(price) or price <= 0 or len(window) < 30:
        return {**empty, "entry_structure_status": "invalid_price_or_insufficient_history"}
    values = window[["Open", "High", "Low", "Close"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        return {**empty, "entry_structure_status": "invalid_ohlc_values"}
    valid_rows = (
        (window["High"] >= window[["Open", "Low", "Close"]].max(axis=1))
        & (window["Low"] <= window[["Open", "High", "Close"]].min(axis=1))
    )
    if not bool(valid_rows.all()):
        return {**empty, "entry_structure_status": "invalid_candle_structure"}

    highs = window["High"].to_numpy(dtype=float)
    lows = window["Low"].to_numpy(dtype=float)
    pivot_highs, pivot_lows = [], []
    # Each pivot is confirmed only after two completed candles to its right.
    for i in range(2, len(window) - 2):
        if highs[i] > max(highs[i-2:i]) and highs[i] >= max(highs[i+1:i+3]):
            pivot_highs.append(float(highs[i]))
        if lows[i] < min(lows[i-2:i]) and lows[i] <= min(lows[i+1:i+3]):
            pivot_lows.append(float(lows[i]))

    # Both sides of the current price must be supported by confirmed pivots.
    # Do not substitute unconfirmed 20-bar extrema when a pivot is missing.
    resistances = sorted({value for value in pivot_highs if value > price})
    supports = sorted(
        {value for value in pivot_lows if value < price}, reverse=True
    )
    if not resistances or not supports:
        return {**empty, "entry_structure_status": "confirmed_swing_structure_missing"}

    resistance = resistances[0]
    support = supports[0]
    spread_value = 0.0 if spread_pips is None else float(spread_pips)
    if not np.isfinite(spread_value) or spread_value < 0:
        return {**empty, "entry_structure_status": "invalid_spread"}
    spread_price = spread_value / 10000.0
    if spread_price >= 0.25 * atr:
        return {**empty, "entry_structure_status": "spread_dominates_atr"}
    buffer = max(0.20 * atr, 1.5 * spread_price)
    if buffer > 0.45 * atr:
        return {**empty, "entry_structure_status": "entry_buffer_excessive"}

    result = {
        **empty,
        "entry_structure_valid": True,
        "entry_structure_status": "confirmed_swing_structure",
        "entry_buffer_pips": round(buffer * 10000.0, 1),
        "support_reference": round(support, 5),
        "resistance_reference": round(resistance, 5),
    }
    if side == "BUY":
        pullback_buy = support + 0.10 * atr
        breakout_buy = resistance + 0.05 * atr
        result["pullback_buy_price"] = round(pullback_buy, 5)
        result["breakout_buy_price"] = round(breakout_buy, 5)
        breakout_distance = abs(breakout_buy - price) / atr
        pullback_distance = abs(price - pullback_buy) / atr
        if breakout_distance <= 0.35:
            result.update({"buy_price": round(breakout_buy, 5), "setup_type": "BREAKOUT"})
        elif pullback_distance <= 1.50:
            result.update({"buy_price": round(pullback_buy, 5), "setup_type": "PULLBACK"})
    else:
        pullback_sell = resistance - 0.10 * atr
        breakout_sell = support - 0.05 * atr
        result["pullback_sell_price"] = round(pullback_sell, 5)
        result["breakout_sell_price"] = round(breakout_sell, 5)
        breakout_distance = abs(price - breakout_sell) / atr
        pullback_distance = abs(pullback_sell - price) / atr
        if breakout_distance <= 0.35:
            result.update({"sell_price": round(breakout_sell, 5), "setup_type": "BREAKOUT"})
        elif pullback_distance <= 1.50:
            result.update({"sell_price": round(pullback_sell, 5), "setup_type": "PULLBACK"})
    if result["setup_type"] == "NONE":
        result["entry_structure_status"] = "confirmed_structure_no_nearby_entry"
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


def is_entry_setup_fresh(setup, now_utc=None, max_candle_age_minutes=135):
    """Fail closed for expired setups or setups based on stale/future H1 candles."""
    if not isinstance(setup, dict) or setup.get("signal") not in ("BUY", "SELL"):
        return False
    now = now_utc or datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        return False
    try:
        created = datetime.datetime.fromisoformat(
            str(setup.get("created_at", "")).replace("Z", "+00:00")
        )
        if created.tzinfo is None:
            return False
        horizon_days = int(setup.get("forecast_days", 0))
        if horizon_days < 1 or horizon_days > 7:
            return False
        if now >= created + datetime.timedelta(days=horizon_days):
            return False
        candle_time = pd.to_datetime(
            setup.get("candle_timestamp_utc"), utc=True, errors="coerce"
        )
        if pd.isna(candle_time):
            return False
        age_minutes = (pd.Timestamp(now).tz_convert("UTC") - candle_time).total_seconds() / 60.0
        if not np.isfinite(age_minutes) or age_minutes < 0 or age_minutes > max_candle_age_minutes:
            return False
        return True
    except (TypeError, ValueError, OverflowError):
        return False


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
            if setup and not is_entry_setup_fresh(setup):
                logger.info("Discarding expired, malformed, stale or future-dated entry setup")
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
    def to_month_end(series, aggregation="last"):
        series = pd.Series(series).dropna()
        series.index = pd.to_datetime(series.index).tz_localize(None)
        monthly = series.resample("ME")
        return monthly.mean() if aggregation == "mean" else monthly.last()

    # Fetch independent inputs concurrently. The previous serial FRED calls
    # made the first cold-cache forecast exceed the frontend request timeout.
    required_series = {
        "spot": SERIES_IDS["spot"],
        "us_cpi": SERIES_IDS["us_cpi"],
        "ez_cpi": SERIES_IDS["ez_cpi"],
    }
    fetched = fetch_fred_series_map(
        required_series, FRED_API_KEY, observation_start="1999-01-01"
    )
    missing = sorted(set(required_series) - set(fetched))
    if missing:
        raise ValueError(f"Required FRED macro series unavailable: {missing}")

    # Match the ALFRED evaluator: monthly-average DEXUSEU and the
    # composition-consistent euro-area HICP series across the full history.
    spot = to_month_end(fetched["spot"], aggregation="mean")
    us_cpi = to_month_end(fetched["us_cpi"]).shift(1)
    ez_cpi = to_month_end(fetched["ez_cpi"]).shift(1)

    df = pd.DataFrame({'spot': spot, 'us_cpi': us_cpi, 'ez_cpi': ez_cpi}).dropna()
    df = df[df.index >= '1999-01-01']
    df['s'] = np.log(df['spot'])
    df['p_us'] = np.log(df['us_cpi'])
    df['p_ez'] = np.log(df['ez_cpi'])
    # FRED DEXUSEU is USD per EUR: q = log(S * EUR_CPI / US_CPI).
    df['q'] = df['s'] + df['p_ez'] - df['p_us']
    return df

@lru_cache(maxsize=1)
def fetch_rate_yield_history_cached(cache_buster: str):
    """Fetch raw FRED rate/yield histories once per hour for point-in-time features."""
    if not FRED_API_KEY:
        return {}
    fred = Fred(api_key=FRED_API_KEY)
    fetched = {}
    for key, series_id in RATE_SERIES.items():
        if key in ("us_cpi", "euro_cpi"):
            try:
                releases = fred.get_series_all_releases(series_id)
                if isinstance(releases, pd.DataFrame) and not releases.empty:
                    fetched[f"{key}_vintages"] = releases
            except Exception as exc:
                logger.warning("ALFRED vintages unavailable for %s; publication-lag proxy may be used: %s", series_id, exc)
        try:
            values = fred.get_series(series_id, observation_start="1999-01-01")
            if values is not None and len(values):
                fetched[key] = pd.Series(values).dropna()
        except Exception as exc:
            logger.warning("Short-term macro feature %s unavailable: %s", series_id, exc)
    return fetched


@lru_cache(maxsize=1)
def fetch_rate_yield_context_cached(cache_buster: str):
    """Fetch optional rate/yield series; never fail the core forecast."""
    empty = {}
    if not FRED_API_KEY:
        return build_rate_yield_context(empty)
    # These five inputs are independent and diagnostic-only. Fetch them in
    # parallel and exclude CPI series already loaded by the core macro path.
    context_keys = (
        "fed_effective", "fed_funds_monthly", "ecb_deposit", "us_10y", "euro_10y"
    )
    context_series = {key: RATE_SERIES[key] for key in context_keys}
    fetched = fetch_fred_series_map(
        context_series, FRED_API_KEY, observation_start="1999-01-01"
    )
    return build_rate_yield_context(fetched)


def get_macro_state(df):
    """Return macro context using the same USD-per-EUR real-rate model as /forecast."""
    q_history = pd.to_numeric(df["q"], errors="coerce").dropna().to_numpy(dtype=float)
    fit = fit_real_rate_dynamics(q_history)
    current_q = float(q_history[-1])
    deviation = (
        current_q - float(fit["q_equilibrium"])
        if fit["stationary"] else 0.0
    )
    # Keep the legacy six-value return contract for existing short-term callers.
    # Regime labels are not used as independent model evidence.
    regime = 0
    sigma = (
        float(fit["innovation_std_monthly"])
        if fit["stationary"]
        else float(fit["difference_std_monthly"])
    )
    return (
        deviation,
        regime,
        float(fit["phi"]),
        fit["q_equilibrium"],
        fit["model_type"],
        sigma,
    )

def fetch_biquote_quote(max_age_seconds=45, max_spread_pips=5.0):
    """
    Fetch an indicative EUR/USD bid/ask snapshot from BiQuote.
    Upstream lineage and execution venue are unverified. This is not an
    independent confirmation source, a Headway quote, or a broker fill.
    It may only provide an indicative quote snapshot and a price-sanity check.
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
            "source_independence": "unverified",
            "independent_confirmation_eligible": False,
            "quote_role": "indicative_snapshot_and_price_sanity_check_only",
            "execution_warning": "Indicative quote only; upstream lineage and broker identity are unverified. Confirm Bid/Ask in your MT5 demo broker before execution."
        }
    except Exception as exc:
        logger.warning("BiQuote quote unavailable: %s", exc)
        return {
            "available": False,
            "source": "BiQuote",
            "error": str(exc),
            "source_verified_as_execution_broker": False,
            "source_independence": "unverified",
            "independent_confirmation_eligible": False,
            "quote_role": "indicative_snapshot_and_price_sanity_check_only"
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
    saved_payload = row.get("payload") or {}
    saved_record = saved_payload.get("legacy_record", {}) if isinstance(saved_payload, dict) else {}
    if isinstance(saved_record, dict):
        for key in JOURNAL_LEGACY_FIELDS:
            if key in saved_record:
                legacy[key] = saved_record.get(key)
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
        "select": "timestamp,created_at,spot_price,current_price,prob_up,probability_up,signal,target_price,stop_loss,mtf_trend,regime,adx,payload",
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
    """Persist to Supabase without allowing journal faults to fail the forecast."""
    if not _supabase_is_configured():
        logger.error("Forecast journal unavailable: Supabase is not configured")
        return False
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
            url, headers=_supabase_headers("return=minimal"),
            json=database_record, timeout=10,
        )
        response.raise_for_status()
        logger.info("Forecast journal record saved to Supabase")
        return True
    except Exception:
        logger.exception("Supabase journal write failed; forecast will continue without journal persistence")
        return False

def get_journal_rows(limit=None):
    if not _supabase_is_configured():
        raise RuntimeError("Durable forecast journal unavailable: Supabase is not configured")
    try:
        if limit is not None:
            db_rows = _fetch_supabase_journal(limit=limit, offset=0, order="timestamp.desc")
            return [_legacy_row_from_supabase(row) for row in reversed(db_rows)]
        all_rows = []
        page_size = 1000
        max_rows = 50000
        while len(all_rows) < max_rows:
            db_rows = _fetch_supabase_journal(
                limit=min(page_size, max_rows - len(all_rows)),
                offset=len(all_rows), order="timestamp.asc",
            )
            all_rows.extend(_legacy_row_from_supabase(row) for row in db_rows)
            if len(db_rows) < page_size:
                break
        if len(all_rows) >= max_rows:
            logger.warning("Journal export reached the 50,000-row safety limit")
        return all_rows
    except Exception as exc:
        logger.exception("Supabase journal read failed; refusing ephemeral CSV fallback")
        raise RuntimeError("Durable forecast journal read failed") from exc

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

@app.get("/macro/catalog")
def get_macro_catalog():
    """Machine-readable catalogue of supported macro source series and exports."""
    definitions = {
        "spot": {
            "series_id": SERIES_IDS["spot"],
            "name": "EUR/USD reference exchange rate",
            "provider": "FRED",
            "frequency": "daily source; monthly average in aligned dataset",
            "unit": "USD per EUR",
            "role": "macro reference price; not a broker execution quote",
        },
        "us_cpi": {
            "series_id": SERIES_IDS["us_cpi"],
            "name": "US Consumer Price Index",
            "provider": "FRED/ALFRED",
            "frequency": "monthly",
            "unit": "index",
            "role": "one-month-lagged macro input",
        },
        "ez_cpi": {
            "series_id": SERIES_IDS["ez_cpi"],
            "name": "Euro-area HICP",
            "provider": "FRED/ALFRED",
            "frequency": "monthly",
            "unit": "index",
            "role": "one-month-lagged macro input",
        },
        "us_policy_rate": {
            "series_id": "FEDFUNDS",
            "name": "Federal Funds Rate",
            "provider": "FRED",
            "frequency": "monthly",
            "unit": "percent",
            "role": "US monetary-policy stance; contextual macro indicator",
        },
        "us_effective_rate": {
            "series_id": "DFF",
            "name": "Effective Federal Funds Rate",
            "provider": "FRED",
            "frequency": "daily",
            "unit": "percent",
            "role": "high-frequency US short-term policy-rate context",
        },
        "us_10y_yield": {
            "series_id": "DGS10",
            "name": "10-Year Treasury Constant Maturity Rate",
            "provider": "FRED",
            "frequency": "daily",
            "unit": "percent",
            "role": "long-term US yield and rate-differential context",
        },
        "ecb_deposit_rate": {
            "series_id": "ECBDFR",
            "name": "ECB Deposit Facility Rate",
            "provider": "FRED / European Central Bank",
            "frequency": "daily, 7-day",
            "unit": "percent",
            "role": "euro-area policy rate for short-rate differential",
        },
        "euro_10y_yield": {
            "series_id": "IRLTLT01EZM156N",
            "name": "Euro-area 10-Year Government Bond Yield",
            "provider": "FRED / OECD",
            "frequency": "monthly",
            "unit": "percent",
            "role": "long-term euro-area yield comparison; monthly and freshness-gated",
        },
    }
    return {
        "status": "success",
        "schema_version": "1.0",
        "provider_policy": "FRED current snapshots and ALFRED vintages are distinct; no silent provider substitution.",
        "series": definitions,
        "exports": {
            "aligned_json": "/macro/data?limit=120",
            "aligned_csv": "/macro/data.csv?limit=600",
            "source_current_csv": "/macro/source/{series_id}.csv",
            "source_vintages_csv": "/macro/source/{series_id}.csv?vintages=true",
        },
    }


@app.get("/macro/inflation-expectations")
def get_macro_inflation_expectations():
    """Research-only forward-looking inflation expectations; never used in /forecast."""
    cache_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d-%H")
    return {
        "status": "success",
        "schema_version": "1.0",
        "data": fetch_current_expectations(cache_key),
    }


@app.get("/macro/data.csv")
def download_aligned_macro_csv(limit: int = 600):
    """Download normalized monthly inputs used by the production macro model."""
    if limit < 1 or limit > 600:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 600")
    try:
        cache_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d-%H")
        frame = fetch_macro_data_cached(cache_key).tail(limit).copy()
        output = io.StringIO()
        frame.index.name = "observation_month"
        frame.reset_index().to_csv(output, index=False, date_format="%Y-%m-%d")
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="eurusd_macro_aligned.csv"',
                "X-Data-Provider": "FRED",
                "X-Data-Schema-Version": "1.0",
                "X-Data-Transformation": "monthly-average DEXUSEU; one-month-lagged CPI; q=ln(spot)+ln(euro_hicp)-ln(us_cpi)",
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Aligned macro CSV export failed")
        raise HTTPException(status_code=503, detail="Macro data is temporarily unavailable")


def fetch_fred_all_releases_paginated(series_id: str, observation_start=None, observation_end=None):
    """Fetch complete FRED/ALFRED vintage rows with explicit pagination."""
    if not FRED_API_KEY:
        raise ValueError("FRED API key is not configured")

    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "output_type": 1,
        "realtime_start": "1776-07-04",
        "realtime_end": "9999-12-31",
        "limit": 1000,
        "offset": 0,
    }
    if observation_start:
        params["observation_start"] = observation_start
    if observation_end:
        params["observation_end"] = observation_end

    rows = []
    expected_count = None
    page_size = int(params["limit"])
    max_rows = 100000
    while True:
        response = requests.get(url, params=params, timeout=25)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
            raise ValueError("FRED returned an invalid observations payload")
        page = payload["observations"]
        count = int(payload.get("count", len(page)))
        if expected_count is None:
            expected_count = count
            if expected_count > max_rows:
                raise HTTPException(
                    status_code=413,
                    detail="Vintage export exceeds the 100,000-row safety limit; narrow the date range",
                )
        elif count != expected_count:
            raise ValueError("FRED vintage observation count changed during pagination")
        if not page and params["offset"] < expected_count:
            raise ValueError("FRED returned an empty vintage page before completion")
        rows.extend(page)
        params["offset"] += len(page)
        if params["offset"] >= expected_count:
            break
        if len(page) < page_size:
            raise ValueError("FRED returned a short vintage page before completion")

    return pd.DataFrame(rows)


@app.get("/macro/source/{series_id}.csv")
def download_macro_source_csv(
    series_id: str,
    vintages: bool = False,
    start_date: str | None = None,
    end_date: str | None = None,
):
    """Download a whitelisted raw FRED series or its ALFRED vintage history."""
    # Download-only indicators supplement the three required production
    # inputs in SERIES_IDS; they do not become mandatory model dependencies.
    allowed = set(SERIES_IDS.values()) | {
        "FEDFUNDS", "DFF", "DGS10", "ECBDFR", "IRLTLT01EZM156N"
    }
    if series_id not in allowed:
        raise HTTPException(status_code=404, detail="Unsupported macro series ID")
    try:
        start = pd.Timestamp(start_date).date().isoformat() if start_date else None
        end = pd.Timestamp(end_date).date().isoformat() if end_date else None
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Dates must use valid YYYY-MM-DD values")
    if start and end and start > end:
        raise HTTPException(status_code=422, detail="start_date must not be after end_date")
    if not FRED_API_KEY:
        raise HTTPException(status_code=503, detail="FRED data access is not configured")

    try:
        fred = Fred(api_key=FRED_API_KEY)
        if vintages:
            # Apply observation-date bounds at the provider and page all
            # vintage rows. A single-page fetch can omit long daily series.
            frame = fetch_fred_all_releases_paginated(
                series_id,
                observation_start=start,
                observation_end=end,
            )
            aliases = {str(col).strip().lower(): col for col in frame.columns}
            date_col = aliases.get("date") or aliases.get("observation_date")
            if date_col is None:
                raise ValueError("Vintage response did not contain an observation date")
            frame = frame.rename(columns={date_col: "date"})
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            frame = frame.dropna(subset=["date"])
            filename = f"{series_id}_alfred_vintages.csv"
            provider = "ALFRED"
        else:
            kwargs = {}
            if start:
                kwargs["observation_start"] = start
            if end:
                kwargs["observation_end"] = end
            series = fred.get_series(series_id, **kwargs)
            frame = pd.Series(series, name="value").rename_axis("date").reset_index()
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            filename = f"{series_id}_fred_current.csv"
            provider = "FRED"
        if frame.empty:
            raise HTTPException(status_code=404, detail="No observations found for the requested date range")
        output = io.StringIO()
        frame.to_csv(output, index=False, date_format="%Y-%m-%d")
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Data-Provider": provider,
                "X-Data-Series": series_id,
                "X-Data-Retrieved-At-UTC": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "X-Data-Vintage-Mode": "historical-releases" if vintages else "current-snapshot",
            },
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Raw macro source export failed for %s", series_id)
        raise HTTPException(status_code=503, detail="The requested source data is temporarily unavailable")


@app.get("/macro/data")
def get_macro_data(limit: int = 120):
    """Return cached, aligned monthly macro inputs for diagnostics and clients."""
    if limit < 1 or limit > 600:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 600")
    try:
        cache_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d-%H")
        frame = fetch_macro_data_cached(cache_key)
        selected = frame.tail(limit)
        records = []
        for date, row in selected.iterrows():
            records.append({
                "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
                "spot": float(row["spot"]),
                "us_cpi": float(row["us_cpi"]),
                "euro_hicp": float(row["ez_cpi"]),
                "real_exchange_rate_log": float(row["q"]),
            })
        return {
            "status": "success",
            "schema_version": "1.0",
            "source": {
                "spot": "FRED DEXUSEU (monthly average, USD per EUR)",
                "us_cpi": "FRED CPIAUCSL (one-month publication lag)",
                "euro_hicp": "FRED CP0000EZCCM086NEST (one-month publication lag)",
            },
            "observation_count": int(len(frame)),
            "returned_count": int(len(records)),
            "first_observation": (
                pd.Timestamp(frame.index.min()).strftime("%Y-%m-%d") if not frame.empty else None
            ),
            "last_observation": (
                pd.Timestamp(frame.index.max()).strftime("%Y-%m-%d") if not frame.empty else None
            ),
            "cache": {
                "policy": "hourly process-local cache",
                "hits": fetch_macro_data_cached.cache_info().hits,
                "misses": fetch_macro_data_cached.cache_info().misses,
            },
            "data": records,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Macro data retrieval endpoint failed")
        raise HTTPException(status_code=503, detail="Macro data is temporarily unavailable")

def macro_flutter_response(payload: dict) -> dict:
    """Adapt nested macro numeric fields without changing short-term response handling."""
    def adapt(value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if isinstance(item, (dict, list)):
                    result[key] = adapt(item)
                elif item is None and key in {
                    "ppp_equilibrium_estimate", "half_life_years",
                    "deviation_q", "ci_50_low", "ci_50_high",
                    "ci_90_low", "ci_90_high", "expected_rate",
                    "median_rate", "p_up",
                }:
                    result[key] = 0.0
                    result[key + "_available"] = False
                elif isinstance(item, (bool, np.bool_)):
                    result[key] = bool(item)
                elif isinstance(item, (int, float, np.number)):
                    valid = bool(np.isfinite(float(item)))
                    result[key] = float(item) if valid else 0.0
                    result[key + "_available"] = valid
                else:
                    result[key] = item
            return result
        if isinstance(value, list):
            return [adapt(item) for item in value]
        return value

    normalized = adapt(payload)
    return {
        "status": "success",
        "schema_version": "1.2",
        "data": normalized,
        **normalized,
    }


@app.post("/forecast/v2")
@app.post("/forecast")
def get_forecast(req: ForecastRequest):
    """Long-horizon macro forecast using one consistent USD-per-EUR convention."""
    try:
        cache_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d-%H")
        df = fetch_macro_data_cached(cache_key).copy()
        if len(df) < 120:
            raise ValueError("At least 120 aligned monthly FRED observations are required.")

        spot = float(df["spot"].iloc[-1])
        us_cpi = float(df["us_cpi"].iloc[-1])
        euro_cpi = float(df["ez_cpi"].iloc[-1])
        q_history = df["q"].to_numpy(dtype=float)
        fitted = fit_real_rate_dynamics(q_history)

        terminal = forecast_macro_from_history(
            spot=spot,
            us_cpi=us_cpi,
            euro_cpi=euro_cpi,
            q_history=q_history,
            horizon_years=req.horizon_years,
            pi_us=req.pi_us,
            pi_euro=req.pi_ez,
            fitted_dynamics=fitted,
        )

        # Build one point for every forecast month. Each point is derived from
        # the same fitted origin state and the same CPI/inflation assumptions.
        origin_date = pd.Timestamp(df.index[-1])
        forecast_path = []
        for month in range(1, int(round(req.horizon_years * 12)) + 1):
            horizon = month / 12.0
            point = forecast_macro_from_history(
                spot=spot,
                us_cpi=us_cpi,
                euro_cpi=euro_cpi,
                q_history=q_history,
                horizon_years=horizon,
                pi_us=req.pi_us,
                pi_euro=req.pi_ez,
                fitted_dynamics=fitted,
            )
            forecast_path.append({
                "timestamp": (origin_date + pd.DateOffset(months=month)).strftime("%Y-%m-%d"),
                "month": month,
                "horizon_years": float(horizon),
                "median_rate": point["median_rate"],
                "expected_rate": point["expected_rate"],
                "ci_50_low": point["ci_50_low"],
                "ci_50_high": point["ci_50_high"],
                "ci_90_low": point["ci_90_low"],
                "ci_90_high": point["ci_90_high"],
                "p_up": point["p_up"],
            })

        # Optional policy/yield context. A failed or stale auxiliary source
        # is reported as unavailable and never blocks the CPI/spot forecast.
        rate_cache_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d-%H")
        rate_yield_context = fetch_rate_yield_context_cached(rate_cache_key)

        observation_date = origin_date.strftime("%Y-%m-%d")
        observation_age_days = max(
            0, (pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() -
                origin_date.normalize()).days
        )
        current_state = {
            # Retained for backward compatibility; this is a monthly FRED
            # reference observation, not a live executable market quote.
            "spot_rate": spot,
            "reference_rate": spot,
            "reference_rate_type": "latest_completed_monthly_FRED_observation",
            "reference_observation_date": observation_date,
            "reference_observation_age_days": int(observation_age_days),
            "quote_convention": "USD per EUR",
            "live_quote_available": False,
            "ppp_equilibrium_estimate": terminal["ppp_equilibrium_estimate"],
            "deviation_q": terminal["deviation_q"],
            "half_life_years": terminal["half_life_years"],
            "macro_model": terminal["macro_model"],
            "macro_bias": (
                "Bearish" if terminal["deviation_q"] > 0 else "Bullish"
            ) if fitted["stationary"] else "Neutral",
            "data_source_warning": (
                "FRED monthly reference data; not a live quote or executable price."
            ),
            "macro_diagnostics": terminal["macro_diagnostics"],
            "rate_yield_context": rate_yield_context,
        }
        forecast = {
            "horizon_years": float(req.horizon_years),
            "p_up": terminal["p_up"],
            "expected_rate": terminal["expected_rate"],
            "median_rate": terminal["median_rate"],
            "ci_50_low": terminal["ci_50_low"],
            "ci_50_high": terminal["ci_50_high"],
            "ci_90_low": terminal["ci_90_low"],
            "ci_90_high": terminal["ci_90_high"],
            "variance_log_change": terminal["variance_log_change"],
            "std_log_change": terminal["std_log_change"],
        }
        historical_data = [
            {"date": d.strftime("%Y-%m-%d"), "price": float(row["spot"])}
            for d, row in df.tail(120).iterrows()
        ]
        raw_response = {
            "current_state": current_state,
            "forecast": forecast,
            "forecast_path": forecast_path,
            "historical_data": historical_data,
            "tp_sl_available": False,
            "tp_sl_status": "not_applicable_macro_horizon",
            "trend_direction": (
                "Up" if terminal["p_up"] > 0.55 else
                "Down" if terminal["p_up"] < 0.45 else "Unknown"
            ),
        }
        response = macro_flutter_response(raw_response)
        if not fitted["stationary"]:
            response["data"]["current_state"]["deviation_q_available"] = False
            response["current_state"]["deviation_q_available"] = False
        return response
    except ValueError as exc:
        logger.warning("Macro forecast input/data validation failed: %s", exc)
        raise HTTPException(
            status_code=422,
            detail={"status": "error", "message": str(exc)}
        )
    except Exception:
        logger.exception("Macro Forecast Error")
        raise HTTPException(
            status_code=500,
            detail={"status": "error", "message": "Internal calculation error"}
        )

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

def _add_prior_swing_proximity_features(frame, window=5):
    """Compare the current close with prior completed bars, excluding current bar."""
    if window < 2:
        raise ValueError("Swing window must be at least two bars.")
    prior_high = frame["High"].rolling(window=window, min_periods=window).max().shift(1)
    prior_low = frame["Low"].rolling(window=window, min_periods=window).min().shift(1)
    frame["swing_high"] = prior_high
    frame["swing_low"] = prior_low
    frame["near_swing_high"] = np.where(
        prior_high.notna(), (frame["Close"] > prior_high * 0.998).astype(float), np.nan
    )
    frame["near_swing_low"] = np.where(
        prior_low.notna(), (frame["Close"] < prior_low * 1.002).astype(float), np.nan
    )
    return frame


@app.post("/short_term_forecast")
def get_short_term_forecast(req: ShortTermRequest):
    request_started = time.perf_counter()
    try:
        # The short-term model excludes macro bias until it passes a
        # source-matched out-of-sample ablation.
        macro_available = False
        macro_bias = "Unavailable"
        macro_dev = 0.0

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
                # A 500-row advanced-feature calibration plus purged 5-fold
                # validation needs materially more than 1,000 raw candles.
                url = f"https://api.twelvedata.com/time_series?symbol=EUR/USD&interval=1h&outputsize=2500&timezone=UTC&apikey={TWELVE_DATA_KEY}"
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
                candidate = yf.Ticker("EURUSD=X").history(period="180d", interval="1h", timeout=8)
                df_eur, candle_meta = validate_hourly_ohlc(candidate, "Yahoo Finance EURUSD=X", now_utc)
            except Exception as exc:
                data_source_errors.append(f"Yahoo Finance: {str(exc)[:180]}")
                logger.warning("Yahoo EUR/USD candle validation failed: %s", exc)

        if df_eur.empty:
            raise ValueError("No fresh, valid completed EUR/USD H1 feed. " + " | ".join(data_source_errors))

        # DXY is disabled in the short-term model pending ablation.
        df_dxy = pd.DataFrame()
        dxy_fetch_status = "disabled_by_policy"

        current_price = float(df_eur["Close"].iloc[-1])
        daily_atr_meta = daily_atr_from_hourly(df_eur, as_of=now_utc, period=14)
        daily_atr_14 = daily_atr_meta.get("value")
        try:
            market_structure = analyze_market_structure(df_eur)
        except Exception as microstructure_exc:
            logger.warning("Market-structure context unavailable: %s", microstructure_exc)
            market_structure = {"status": "unavailable", "method": "OHLC_price_action_proxies", "forecast_role": "advisory_context_only_not_used_to_change_probability_or_signal"}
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
                df_dxy.index = pd.to_datetime(df_dxy.index, utc=True, errors="coerce")
                df_dxy = df_dxy[~df_dxy.index.isna()]
                df_dxy = df_dxy[~df_dxy.index.duplicated(keep='last')]
                df_dxy["Close_DXY"] = pd.to_numeric(df_dxy["Close_DXY"], errors="coerce")
                df_dxy = df_dxy[np.isfinite(df_dxy["Close_DXY"]) & (df_dxy["Close_DXY"] > 0)]
                # Yahoo timestamps denote candle opens. Exclude the currently
                # forming DXY hour before any as-of join with completed EURUSD bars.
                dxy_hour_start = pd.Timestamp.now(tz="UTC").floor("h")
                df_dxy = df_dxy.loc[df_dxy.index < dxy_hour_start]
                df_dxy.index.name = 'datetime'
                if df_dxy.empty:
                    raise ValueError("DXY has no valid completed hourly candles")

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

                # Keep any time-aligned DXY history even below the strict feed-quality
                # threshold. The model can use partial history with fold-local imputation.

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

        dxy_has_observations = "Close_DXY" in df and bool(df["Close_DXY"].notna().any())
        if dxy_has_observations:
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

        if not dxy_has_observations:
            # Missing DXY is unavailable information, not a measured zero move.
            df['dxy_ret_1h'] = np.nan
            df['dxy_corr'] = np.nan
        dxy_feature_available = bool(
            df['dxy_ret_1h'].notna().sum() >= max(24, int(len(df) * 0.05))
        )

        df['sma_50'] = df['Clean_Close'].rolling(window=50).mean()
        df['dist_sma'] = (df['Clean_Close'] - df['sma_50']) / df['sma_50']
        df['trend_direction'] = np.where(df['sma_50'].notna(), np.where(df['Clean_Close'] > df['sma_50'], 1.0, -1.0), np.nan)
        df['std_50'] = df['Clean_Close'].rolling(window=50).std()
        df['z_score'] = (df['Clean_Close'] - df['sma_50']) / (df['std_50'] + 1e-9)

        df['rsi'] = calculate_wilder_rsi(df['Close'], period=14)
        df['rsi_extreme_low'] = (df['rsi'] <= 5).astype(float).where(df['rsi'].notna(), np.nan)
        df['rsi_extreme_high'] = (df['rsi'] >= 95).astype(float).where(df['rsi'].notna(), np.nan)

        df['atr'] = calculate_true_wilder_atr(df, window=14)
        df['adx'], df['plus_di'], df['minus_di'], df['adx_rising'] = calculate_true_wilder_adx(df)

        # Additional volatility/trend/momentum features are model inputs.
        df["atr_pct"] = df["atr"] / df["Close"].replace(0, np.nan)
        df["di_spread"] = (df["plus_di"] - df["minus_di"]) / 100.0
        ema12 = df["Close"].ewm(span=12, adjust=False, min_periods=12).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False, min_periods=26).mean()
        df["macd_pct"] = (ema12 - ema26) / df["Close"].replace(0, np.nan)
        df["realized_vol_24"] = np.log(df["Close"]).diff().rolling(24, min_periods=24).std()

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

        # Z-score and ATR support tactical context and entry construction;
        # their absence must not erase an otherwise valid probabilistic forecast.
        atr_latest = df['atr'].iloc[-1]
        current_atr = (
            float(atr_latest) if pd.notna(atr_latest)
            and np.isfinite(float(atr_latest)) and float(atr_latest) > 0 else None
        )

        # Compare the completed H1 candle close with the indicative BiQuote
        # snapshot as a price-sanity check only. Provider independence and
        # upstream lineage are unverified; this is not cross-provider consensus.
        # Missing quote blocks an actionable setup, but must not erase a valid
        # model forecast.
        feed_discrepancy_pips = None
        # ATR must never widen the spot/quote discrepancy ceiling.
        feed_tolerance_pips = 5.0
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
        df['range_spike'] = np.where(df['range_mean'].notna(), (df['range_size'] > (df['range_mean'] * 1.5)).astype(float), np.nan)

        df['prev_high'] = df['High'].shift(1)
        df['prev_low'] = df['Low'].shift(1)
        df['bearish_sweep'] = np.where(df['prev_high'].notna() & df['range_spike'].notna(), np.where((df['High'] > df['prev_high']) & (df['Close'] < df['prev_high']) & (df['range_spike'] == 1), -1.0, 0.0), np.nan)
        df['bullish_sweep'] = np.where(df['prev_low'].notna() & df['range_spike'].notna(), np.where((df['Low'] < df['prev_low']) & (df['Close'] > df['prev_low']) & (df['range_spike'] == 1), 1.0, 0.0), np.nan)
        df['net_sweep'] = df['bullish_sweep'] + df['bearish_sweep']

        df = _add_prior_swing_proximity_features(df, window=5)
        # Causal return, volatility, regression and candle-shape features.
        df = build_short_term_features(df)

        periods_ahead = req.forecast_days * 24

        df['target_end_time'] = df.index.to_series().shift(-periods_ahead)
        df['target'] = np.where(
            df['Close'].shift(-periods_ahead).notna(),
            (df['Close'].shift(-periods_ahead) > df['Close']).astype(float),
            np.nan
        )
        # Magnitude target is the absolute future log return over the identical horizon.
        df["target_log_return"] = np.log(df["Close"].shift(-periods_ahead) / df["Close"])

        # Short-term FRED/rates/yields/inflation inputs are disabled until
        # their incremental value is established on the same historical origins.
        macro_features = []
        macro_cpi_vintage_mode = "disabled_by_policy"
        macro_feature_audit = {
            "status": "disabled_by_policy_pending_out_of_sample_ablation",
            "selected_features": [],
            "candidate_features": [],
            "lineage": {},
        }
        rate_history_status = "disabled_by_policy"

        # GARCH/EGARCH/regime and other advanced models are disabled until
        # a source-matched chronological ablation proves incremental value.
        advanced_feature_diagnostics = {
            "status": "disabled_by_policy_pending_out_of_sample_ablation",
            "models": {},
        }
        advanced_feature_cache_hit = False
        advanced_features = []

        # The five OHLC range-volatility estimators passed the same-source,
        # purged five-fold paired Brier/log-loss/calibration screen. They are
        # included as candidate inputs; the overall validation gate remains
        # unchanged and still controls whether any actionable signal is allowed.
        # Exact live counterpart of build_price_only_feature_frame() in the
        # offline reconstruction: common price/technical + screened OHLC inputs.
        features = (
            short_term_feature_columns(dxy_available=False, macro_features=[])
            + list(SCREENED_FEATURE_COLUMNS)
        )
        for name in features:
            df[name] = pd.to_numeric(df[name], errors="coerce").replace([np.inf, -np.inf], np.nan)
        # Retain partially observed optional inputs. Each fold fits its own imputer;
        # missingness indicators let the model distinguish absence from a zero value.
        features = [
            name for name in features
            if name in df and int(df[name].notna().sum()) >= max(25, int(len(df) * 0.05))
        ]
        missingness_features = []
        for name in list(features):
            missing_name = f"{name}__missing"
            if df[name].isna().any():
                df[missing_name] = df[name].isna().astype(float)
                missingness_features.append(missing_name)
        features.extend(missingness_features)
        if not features:
            raise ValueError("No usable model features remain after source coverage checks.")

        X_live = df[features].iloc[-1:].copy()
        df_train = df.dropna(subset=['target']).copy()

        # Runtime lineage audit: each reported source is tied to the actual
        # model-input columns, rather than merely listing providers configured
        # elsewhere in the application.
        technical_feature_names = [
            name for name in short_term_feature_columns(False, [])
            if name in features
        ]
        dxy_feature_names = [name for name in ("dxy_ret_1h", "dxy_corr") if name in features]
        advanced_feature_names = [name for name in advanced_features if name in features]
        source_to_forecast_audit = {
            "market_candles": {
                "status": "available",
                "provider": candle_meta.get("source"),
                "last_candle_timestamp_utc": candle_meta.get("last_candle_timestamp_utc"),
                "feature_names": technical_feature_names,
                "used_in_model": bool(technical_feature_names),
            },
            "dxy": {
                "status": "fresh" if dxy_available else "partial_historical_context" if dxy_feature_available else "unavailable_or_quality_rejected",
                "provider_fetch_status": dxy_fetch_status,
                "latest_matched_age_minutes": (
                    round((df.index[-1] - df["Close_DXY"].last_valid_index()).total_seconds() / 60.0, 1)
                    if dxy_available and df["Close_DXY"].last_valid_index() is not None else None
                ),
                "feature_names": dxy_feature_names,
                "used_in_model": bool(dxy_feature_names),
            },
            "fred_rates_yields_inflation": {
                "status": rate_history_status,
                "cpi_vintage_mode": macro_cpi_vintage_mode,
                "feature_audit": macro_feature_audit,
                "feature_names": list(macro_features),
                "used_in_model": bool(macro_features),
            },
            "advanced_market_models": {
                "status": advanced_feature_diagnostics.get("status", "available"),
                "models": advanced_feature_diagnostics.get("models", {}),
                "feature_names": advanced_feature_names,
                "used_in_model": bool(advanced_feature_names),
            },
            "final_model_inputs": {
                "feature_names": list(features),
                "feature_count": int(len(features)),
                "complete_training_rows": int(len(df_train)),
                "latest_row_complete": bool(X_live.notna().any(axis=1).iloc[0]),
                "fold_local_imputation": True,
                "missingness_indicator_features": list(missingness_features),
                "feature_observed_fraction": {
                    name: float(df[name].notna().mean()) for name in features
                    if not name.endswith("__missing")
                },
            },
        }

        # Leakage-resistant multi-layer probability engine:
        # base learners -> two level-2 stackers -> level-3 combiner ->
        # gated residual calibration, all evaluated chronologically.
        if len(df_train) < 250:
            raise ValueError("Insufficient historical samples for reliable validation.")
        # Five expanding outer folds improve regime/time coverage. The raw
        # candle request is sized to retain enough rows after advanced-feature
        # calibration and target-window purging; do not silently reduce folds.
        folds = purged_walk_forward_folds(
            df_train, n_folds=5, min_train=350, min_test=100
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
        # Quantile regression is fitted to the selected request horizon; expose
        # that exact target rather than the former hard-coded 72-hour label.
        return_distribution_meta = probability_metrics.get("return_distribution")
        if isinstance(return_distribution_meta, dict):
            return_distribution_meta["target"] = f"{periods_ahead}_h1_bars_log_return"
            return_distribution_meta["horizon_bars"] = int(periods_ahead)
        p_up_pure = float(probability_metrics["probability_up"])
        p_up_raw = float(probability_metrics["raw_probability_up"])
        # Construct a time-evolving short-term fan from completed H1 return
        # blocks, conditioned on the latest volatility state and anchored to
        # the separately scored terminal quantile distribution.
        short_term_fan_path = {
            "status": "unavailable",
            "reason": "terminal_quantile_distribution_unavailable",
            "path": [],
        }
        try:
            terminal_distribution = probability_metrics.get("return_distribution") or {}
            terminal_quantiles = terminal_distribution.get("quantiles") or {}
            if terminal_distribution.get("status") == "available":
                short_term_fan_path = build_conditional_fan_path(
                    close=df["Close"],
                    current_price=current_price,
                    terminal_quantiles=terminal_quantiles,
                    expected_signed_return=float(
                        probability_metrics.get("expected_signed_return")
                    ),
                    horizon_bars=periods_ahead,
                    simulations=1000,
                    block_length=6,
                    seed=int(pd.Timestamp(df.index[-1]).value % (2**32)),
                )
                short_term_fan_path["distribution_quality"] = (
                    terminal_distribution.get("quality") or {
                        "status": "not_validated",
                        "issues": ["distribution_quality_not_reported"],
                    }
                )
            else:
                short_term_fan_path["reason"] = (
                    terminal_distribution.get("reason")
                    or terminal_distribution.get("status")
                    or "terminal_quantile_distribution_unavailable"
                )
        except Exception as fan_exc:
            logger.warning("Short-term fan path unavailable: %s", fan_exc)
            short_term_fan_path = {
                "status": "unavailable",
                "reason": str(fan_exc)[:180],
                "path": [],
            }
        p_up_xgb = probability_metrics.get("xgb_probability")
        p_up_rf = probability_metrics.get("rf_probability")
        model_disagreement = probability_metrics.get("model_disagreement")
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
        model_comparison = probability_metrics.get("model_comparison") or {}
        paired_brier = model_comparison.get("paired_block_bootstrap_brier_difference") or {}
        logloss_improvement = model_comparison.get("log_loss_improvement")
        validation_pass = (
            bss is not None
            and bss > 0.0
            and val_sample_count >= 100
            and fold_bss_mean is not None
            and fold_bss_mean > 0.0
            and logloss_improvement is not None
            and logloss_improvement > 0.0
            and probability_metrics.get("validation_complete", False)
            and probability_metrics.get("validation_fold_count")
                == probability_metrics.get("validation_expected_fold_count")
            and model_comparison.get("architecture_consistent", False)
            and probability_metrics.get("magnitude_skill_score") is not None
            and probability_metrics["magnitude_skill_score"] > 0.0
            and probability_metrics.get("signed_return_skill_score") is not None
            and probability_metrics["signed_return_skill_score"] > 0.0
            and paired_brier.get("low") is not None
            and paired_brier["low"] > 0.0
        )
        lean_fields = directional_lean_fields(p_up_pure, validation_pass)

        raw_signal = "HOLD"
        # The model can take minutes, so refresh the quote immediately before
        # deciding signal eligibility and constructing levels.
        biquote_quote = fetch_biquote_quote()
        live_bid = biquote_quote.get("bid") if biquote_quote.get("available") else None
        live_ask = biquote_quote.get("ask") if biquote_quote.get("available") else None
        feed_tolerance_pips = 5.0
        feed_discrepancy_pips = None
        feed_consistency = False
        if biquote_quote.get("available"):
            quote_mid = float(biquote_quote["mid"])
            feed_discrepancy_pips = abs(current_price - quote_mid) * 10000.0
            feed_consistency = bool(
                np.isfinite(feed_discrepancy_pips)
                and feed_discrepancy_pips <= feed_tolerance_pips
            )
        # Events elsewhere in the forecast horizon raise awareness; only the
        # +/-2h event window blocks an entry now.
        live_spread_price = (
            float(biquote_quote.get("spread_pips", 0.0) or 0.0) / 10000.0
            if biquote_quote.get("available") else SPREAD_PIPS
        )
        # Use the separately validated sign-magnitude model for expected
        # absolute price movement. ATR is retained for structure/stop sizing,
        # not misused as a sqrt-time forecast of expected movement.
        expected_move = current_price * float(probability_metrics["expected_absolute_return"])
        if (validation_pass and current_atr is not None and current_z is not None
                and feed_consistency and biquote_quote.get("available")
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
            if current_trend == 1 or (current_z is not None and current_z < -2.5): signal = "HOLD"
        elif signal == "BUY":
            if current_trend == -1 or (current_z is not None and current_z > 2.5): signal = "HOLD"

        # BiQuote is indicative only and its upstream lineage is unverified.
        # Keep the statistical forecast intact, but fail closed for actionable
        # BUY/SELL setups unless the quote passes freshness, spread and
        # candle-price sanity checks.
        if signal in ("BUY", "SELL") and (
            not biquote_quote.get("available") or not feed_consistency
        ):
            signal = "HOLD"

        # Entry candidates require a current, internally consistent quote,
        # a confirmed direction, and valid completed-candle swing structure.
        quote_gate_passed = bool(biquote_quote.get("available") and feed_consistency)
        confirmed_side = signal if signal in ("BUY", "SELL") else None
        if quote_gate_passed and confirmed_side:
            entry_levels = build_forecast_entry_levels(
                df, current_atr, confirmed_side, current_price,
                biquote_quote.get("spread_pips", 0.0)
            )
        else:
            entry_levels = {
                "buy_price": None, "sell_price": None, "setup_type": "NONE",
                "pullback_buy_price": None, "breakout_buy_price": None,
                "pullback_sell_price": None, "breakout_sell_price": None,
                "entry_buffer_pips": None, "entry_level_method": "withheld_quote_or_direction_gate",
                "entry_structure_valid": False,
                "entry_structure_status": (
                    "quote_unavailable_or_inconsistent" if not quote_gate_passed
                    else "direction_not_confirmed"
                ),
                "support_reference": None, "resistance_reference": None,
            }
        buy_price = entry_levels.get("buy_price")
        sell_price = entry_levels.get("sell_price")
        execution_entry_price = (
            buy_price if confirmed_side == "BUY"
            else sell_price if confirmed_side == "SELL" else None
        )
        entry_candidate_gate = bool(
            quote_gate_passed
            and confirmed_side in ("BUY", "SELL")
            and entry_levels.get("entry_structure_valid") is True
            and entry_levels.get("setup_type") in ("PULLBACK", "BREAKOUT")
            and execution_entry_price is not None
        )
        if confirmed_side and not entry_candidate_gate:
            signal = "HOLD"
            execution_entry_price = None

        # ATR levels are never generated from directional_lean alone.
        atr_levels = (
            trade_levels(
                confirmed_side, live_bid, live_ask, daily_atr_14,
                stop_atr=1.0, target_atr=1.5, tick_size=0.00001
            )
            if entry_candidate_gate and daily_atr_14 is not None else None
        )
        # Liquidity is independent of the economic calendar. A structurally
        # valid setup is not trade-ready unless the current liquidity proxy is LOW.
        liquidity_state = classify_liquidity_risk(
            now_utc=pd.Timestamp.now(tz="UTC"),
            quote_available=bool(biquote_quote.get("available")),
            quote_age_seconds=biquote_quote.get("age_seconds"),
            spread_pips=biquote_quote.get("spread_pips"),
            candle_age_minutes=candle_meta.get("candle_age_minutes"),
        )
        # Entry eligibility and risk-level readiness are separate states.
        trade_ready = trade_ready_gate(
            entry_candidate_gate, atr_levels, liquidity_state.get("risk")
        )
        execution_blockers = []
        if not validation_pass:
            execution_blockers.append("forecast_validation_not_passed")
        if blocking_window_active:
            execution_blockers.append("high_impact_event_blocking_window")
        if not biquote_quote.get("available"):
            quote_error = str(biquote_quote.get("error", "")).lower()
            execution_blockers.append(
                "quote_stale_or_unavailable" if "stale" in quote_error
                else "quote_unavailable"
            )
        elif not feed_consistency:
            execution_blockers.append("feed_price_mismatch")
        if confirmed_side is None:
            execution_blockers.append(
                "model_unavailable" if lean_fields.get("directional_lean") is None
                else "no_directional_confirmation"
            )
        if quote_gate_passed and confirmed_side and entry_levels.get("entry_structure_valid") is not True:
            execution_blockers.append("invalid_candle_structure")
        if confirmed_side and execution_entry_price is None:
            execution_blockers.append("no_validated_structure_entry")
        if daily_atr_14 is None:
            execution_blockers.append("daily_atr_unavailable")
        if liquidity_state.get("risk") != "LOW":
            execution_blockers.append("liquidity_risk_not_low")
        if horizon_conflict == "Conflicting Horizons":
            execution_blockers.append("macro_horizon_conflict")
        atr_entry_price = atr_levels.get("entry") if trade_ready and atr_levels else None
        atr_stop_loss = atr_levels.get("stop_loss") if trade_ready and atr_levels else None
        atr_take_profit = atr_levels.get("take_profit") if trade_ready and atr_levels else None
        risk_level_status = (
            "indicative_trade_ready" if trade_ready else
            "withheld_feed_mismatch_or_stale_quote"
            if not quote_gate_passed else
            "unavailable_no_directional_confirmation"
            if confirmed_side is None else
            "unavailable_no_valid_candle_structure"
            if entry_levels.get("entry_structure_valid") is not True else
            "unavailable_no_nearby_structure_entry"
            if execution_entry_price is None else
            "unavailable_daily_atr"
            if daily_atr_14 is None else
            "unavailable_liquidity_risk"
            if liquidity_state.get("risk") != "LOW" else
            "unavailable_atr_level_calculation"
        )
        target_price = atr_take_profit if trade_ready else None
        stop_loss = atr_stop_loss if trade_ready else None
        if trade_ready and entry_candidate_gate and execution_entry_price is not None and confirmed_side in ("BUY", "SELL"):
            setup_state = {
                "signal": signal,
                "setup_type": entry_levels.get("setup_type", "PULLBACK"),
                "entry_price": float(execution_entry_price),
                "risk_entry_price": float(atr_entry_price) if atr_entry_price is not None else None,
                "entry_buffer": float((entry_levels.get("entry_buffer_pips") or 2.0) / 10000.0),
                "forecast_days": req.forecast_days,
                "probability_up": float(p_up_pure),
                "rsi": round(current_rsi, 1) if current_rsi is not None else "N/A",
                "atr": round(current_atr, 5) if current_atr is not None else None,
                "daily_atr_14": round(daily_atr_14, 6) if daily_atr_14 is not None else None,
                "stop_loss": round(stop_loss, 5) if stop_loss is not None else None,
                "target_price": round(target_price, 5) if target_price is not None else None,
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
        else:
            # Any failed execution gate invalidates the prior active setup,
            # even when the directional model still leans BUY or SELL.
            try:
                if os.path.exists(ENTRY_STATE_FILE):
                    os.remove(ENTRY_STATE_FILE)
            except Exception:
                pass

        history = [{"date": d.strftime("%Y-%m-%d %H:%M:%S"), "price": float(r['Close'])} for d, r in df.tail(48).iterrows()]

        forecast_timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        journal_record = {
            "timestamp": forecast_timestamp, "spot": current_price,
            "prob_up": round(p_up_pure, 4), "signal": signal,
            "target": round(target_price, 5) if target_price is not None else None,
            "stop": round(stop_loss, 5) if stop_loss is not None else None,
            "mtf_trend": mtf_alignment, "regime": market_regime,
            "adx": round(current_adx, 2), "forecast_days": req.forecast_days,
            "directional_lean": lean_fields.get("directional_lean"),
            "lean_confidence": lean_fields.get("lean_confidence"),
            "lean_strength": lean_fields.get("lean_strength"),
            "lean_validation_status": lean_fields.get("lean_validation_status"),
            "daily_atr_14": round(daily_atr_14, 6) if daily_atr_14 is not None else None,
            "quote_bid": live_bid, "quote_ask": live_ask,
            "quote_timestamp_utc": biquote_quote.get("timestamp_utc"),
            "quote_spread_pips": biquote_quote.get("spread_pips"),
            "atr_entry_price": atr_entry_price, "atr_stop_loss": atr_stop_loss,
            "atr_take_profit": atr_take_profit, "risk_level_status": risk_level_status,
            "candle_timestamp_utc": candle_meta.get("last_candle_timestamp_utc")
        }
        journal_saved = False  # save after assembling the complete response snapshot

        last_signal = get_last_signal()
        alert_signal = execution_alert_signal(signal, trade_ready)

        if alert_signal != last_signal:
            if alert_signal in ["BUY", "SELL"]:
                # trade_ready guarantees that the entry, stop and target are complete.
                tp_str = f"{target_price:.5f}"
                sl_str = f"{stop_loss:.5f}"
                bss_str = f"{bss*100:.1f}%" if bss is not None else "N/A"

                alert_msg = (
                    f"NEW {alert_signal} {entry_levels.get('setup_type', 'ENTRY')} SETUP - EUR/USD\n"
                    f"Forecast entry: {execution_entry_price:.5f}\n"
                    f"Live indicative Bid/Ask: {live_bid if live_bid is not None else 'N/A'} / {live_ask if live_ask is not None else 'N/A'}\n"
                    f"Target: {tp_str} | Stop: {sl_str}\n"
                    f"Directional probability up: {p_up_pure*100:.1f}% | Brier skill: {bss_str}\n"
                    "Trade-readiness gates passed. Verify Headway MT5 price before execution."
                )
                send_telegram_alert(alert_msg)
            elif last_signal in ["BUY", "SELL"] and signal in ["BUY", "SELL"]:
                send_telegram_alert(
                    f"⚠️ *EUR/USD setup suspended* ⚠️\n"
                    f"Directional model side remains {signal}, but the execution gates are no longer satisfied. "
                    f"Liquidity risk: {liquidity_state.get('risk', 'UNKNOWN')}. No trade-ready entry is available."
                )
            elif last_signal in ["BUY", "SELL"]:
                send_telegram_alert(f"🔔 *Trade signal faded* 🔔\nEUR/USD returned to HOLD. No active trade-ready setup remains.")

            update_last_signal(alert_signal)

        raw_response = {
            "current_price": current_price,
            "forecast_days": req.forecast_days,
            "probability_up": float(p_up_pure),
            "raw_probability_up": float(p_up_raw),
            "distribution_implied_probability_up": probability_metrics.get("distribution_implied_probability_up"),
            "probability_distribution_gap": probability_metrics.get("probability_distribution_gap"),
            "simple_average_probability_up": probability_metrics.get("simple_average_probability_up"),
            "simple_average_validation_brier_score": probability_metrics.get("simple_average_validation_brier_score"),
            "simple_average_validation_brier_skill_score": probability_metrics.get("simple_average_validation_brier_skill_score"),
            "simple_average_validation_log_loss": probability_metrics.get("simple_average_validation_log_loss"),
            "simple_average_fallback_eligible": probability_metrics.get("simple_average_fallback_eligible", False),
            "simple_average_fold_win_rate": probability_metrics.get("simple_average_fold_win_rate"),
            "probability_calibration": calibration_status,
            "probability_estimator_mode": probability_metrics["probability_estimator_mode"],
            "probability_is_fallback": bool(probability_metrics["probability_is_fallback"]),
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
            "advanced_feature_models": advanced_feature_diagnostics,
            "advanced_feature_cache_hit": advanced_feature_cache_hit,
            "advanced_feature_names": advanced_features,
            "screened_feature_names": [
                name for name in SCREENED_FEATURE_COLUMNS if name in features
            ],
            "screened_feature_context_role": (
                "included_in_candidate_model_after_same_source_purged_ablation; "
                "overall_forecast_validation_gate_still_controls_signal"
            ),
            "screened_feature_context": {
                name: (
                    float(df[name].iloc[-1])
                    if name in df and pd.notna(df[name].iloc[-1])
                    and np.isfinite(float(df[name].iloc[-1])) else None
                )
                for name in SCREENED_FEATURE_COLUMNS
            },
            "model_feature_count": int(len(features)),
            "short_term_feature_context_role": "diagnostic_only_not_used_by_directional_model_pending_source_matched_ablation",
            "short_term_feature_context": {
                name: (
                    float(df[name].iloc[-1])
                    if name in df and pd.notna(df[name].iloc[-1])
                    and np.isfinite(float(df[name].iloc[-1])) else None
                )
                for name in SHORT_TERM_FEATURE_COLUMNS
            },
            "macro_feature_names": macro_features,
            "macro_feature_audit": macro_feature_audit,
            "source_to_forecast_audit": source_to_forecast_audit,
            "macro_cpi_vintage_mode": macro_cpi_vintage_mode,
            "expected_absolute_return": probability_metrics.get("expected_absolute_return"),
            "expected_signed_return": probability_metrics.get("expected_signed_return"),
            "return_distribution": probability_metrics.get("return_distribution"),
            "short_term_fan_path": short_term_fan_path,
            "distribution_validation": (probability_metrics.get("return_distribution") or {}).get("validation"),
            "distribution_quantile_price_levels": {
                key: round(current_price * float(np.exp(value)), 6)
                for key, value in ((probability_metrics.get("return_distribution") or {}).get("quantiles") or {}).items()
                if value is not None and np.isfinite(float(value))
            },
            "probability_strength": (
                "high_model_probability_not_independently_validated"
                if p_up_pure >= 0.70 or p_up_pure <= 0.30 else
                "moderate_model_probability" if p_up_pure >= 0.60 or p_up_pure <= 0.40 else
                "near_neutral_model_probability"
            ),
            "expected_absolute_move_pips": current_price * float(probability_metrics["expected_absolute_return"]) * 10000.0,
            "expected_signed_move_pips": current_price * float(probability_metrics["expected_signed_return"]) * 10000.0,
            "magnitude_validation_mae": probability_metrics.get("magnitude_validation_mae"),
            "magnitude_baseline_mae": probability_metrics.get("magnitude_baseline_mae"),
            "magnitude_skill_score": probability_metrics.get("magnitude_skill_score"),
            "magnitude_validation_sample_count": probability_metrics.get("magnitude_validation_sample_count"),
            "magnitude_model_diagnostics": probability_metrics.get("magnitude_model_diagnostics"),
            "live_magnitude_model_diagnostics": probability_metrics.get("live_magnitude_model_diagnostics"),
            "signed_return_validation_mae": probability_metrics.get("signed_return_validation_mae"),
            "signed_return_baseline_mae": probability_metrics.get("signed_return_baseline_mae"),
            "signed_return_skill_score": probability_metrics.get("signed_return_skill_score"),
            "model_comparison": probability_metrics["model_comparison"],
            "probability_reliability": probability_metrics.get("probability_reliability"),
            "buy_price": buy_price,
            "sell_price": sell_price,
            "execution_entry_price": execution_entry_price,
            "setup_entry_candidate_price": buy_price if signal == "BUY" else sell_price if signal == "SELL" else None,
            "directional_lean": lean_fields.get("directional_lean"),
            "lean_confidence": lean_fields.get("lean_confidence"),
            "lean_strength": lean_fields.get("lean_strength"),
            "lean_validation_status": lean_fields.get("lean_validation_status"),
            "lean_status": lean_fields.get("lean_status"),
            "journal_saved": journal_saved,
            "journal_warning": None if journal_saved else "Forecast journal save is pending.",
            "forecast_timestamp_utc": forecast_timestamp,
            "model_feature_policy": "price_technical_plus_screened_OHLC_only; DXY_macro_and_advanced_market_models_disabled_pending_ablation",
            "trade_ready": trade_ready,
            "execution_blockers": execution_blockers,
            "daily_atr_14": daily_atr_14,
            "daily_atr_metadata": daily_atr_meta,
            "atr_entry_price": atr_entry_price,
            "atr_stop_loss": atr_stop_loss,
            "atr_take_profit": atr_take_profit,
            "risk_level_status": risk_level_status,
            "risk_levels_label": "indicative" if atr_levels else "unavailable",
            "risk_level_reference_only": False,
            "risk_level_method": "D1_Wilder_ATR14_stop_1.0_target_1.5",
            "buy_price_basis": "Forecast H1 structure entry level" if buy_price is not None else "Unavailable",
            "sell_price_basis": "Forecast H1 structure entry level" if sell_price is not None else "Unavailable",
            "entry_setup_type": entry_levels.get("setup_type", "NONE"),
            "entry_structure_valid": bool(entry_levels.get("entry_structure_valid", False)),
            "entry_structure_status": entry_levels.get("entry_structure_status", "unavailable"),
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
                "Indicative BiQuote snapshot unavailable; actionable setup generation is blocked."
                if not biquote_quote.get("available") else
                "H1 candle close and indicative BiQuote mid differ beyond the sanity-check tolerance. This is not an independent-provider consensus test."
            ),
            "biquote_quote": biquote_quote,
            "biquote_source_independence": biquote_quote.get("source_independence", "unverified"),
            "biquote_independent_confirmation_eligible": False,
            "feed_consistency_method": "indicative_price_sanity_check_not_independent_confirmation",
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
            "validation_expected_fold_count": int(
                probability_metrics["validation_expected_fold_count"]
            ),
            "validation_complete": bool(probability_metrics["validation_complete"]),
            "validation_status": probability_metrics["validation_status"],
            "validation_fold_diagnostics": probability_metrics["validation_fold_diagnostics"],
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
            "economic_event_risk": event_risk,
            "economic_event_risk_reason": calendar_state.get("reason"),
            "liquidity_risk": liquidity_state["risk"],
            "liquidity_risk_reason": liquidity_state["reason"],
            "liquidity_session_status": liquidity_state["session_status"],
            "liquidity_holiday_name": liquidity_state["holiday_name"],
            "liquidity_risk_method": liquidity_state["method"],
            "dxy_available": dxy_available,
            "dxy_correlation": float(df['dxy_corr'].iloc[-1]) if dxy_available and not pd.isna(df['dxy_corr'].iloc[-1]) else None,
            "trend_direction": "Up" if current_trend == 1 else "Down" if current_trend == -1 else "Unknown",
            "estimated_zscore_half_life_hours": None,
            "recommended_position_size_pct": None,
            "model_weights": probability_metrics["model_weights"],
            "forecast_horizon_type": "trading_candles",
            "forecast_horizon_candles": periods_ahead,
            "forecast_horizon_expiry_utc": forecast_horizon_expiry_utc(
                candle_meta.get("last_candle_timestamp_utc"), periods_ahead
            ),
            "forecast_horizon_expiry_method": "standard_FX_24x5_New_York_session; bank_holidays_not_in_expiry_calendar",
            "forecast_horizon_requested_days": req.forecast_days,
            "atr_value": current_atr,
            "history": history,
            "market_structure": market_structure,
            "validation_pass": validation_pass,
            # Model validity is independent of whether the optional live quote
            # provider is available. Quote mismatch still blocks BUY/SELL.
            "forecast_valid": bool(validation_pass),
            "signal_eligible": bool(entry_candidate_gate),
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

        journal_record["forecast_data"] = copy.deepcopy(raw_response)
        journal_saved = save_journal_record(journal_record)
        raw_response["journal_saved"] = journal_saved
        raw_response["journal_warning"] = (
            None if journal_saved
            else "Forecast calculated, but durable journal persistence failed."
        )
        return {"status": "success", "data": adapt_for_flutter(raw_response)}

    except Exception as e:
        logger.exception("Short-term forecast failed")
        fallback_response = {
            "current_price": None, "forecast_days": req.forecast_days,
            "directional_lean": None, "lean_confidence": None,
            "lean_strength": None, "lean_validation_status": "unavailable",
            "lean_status": "model unavailable", "trade_ready": False,
            "execution_blockers": ["forecast_calculation_failed"],
            "daily_atr_14": None, "atr_entry_price": None,
            "atr_stop_loss": None, "atr_take_profit": None,
            "risk_level_status": "unavailable", "risk_level_reference_only": False,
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
            "distribution_implied_probability_up": {"status": "unavailable", "probability_up": None, "lower_bound": None, "upper_bound": None},
            "probability_distribution_gap": None,
            "return_distribution": {"status": "unavailable", "reason": "forecast_calculation_failed"},
            "short_term_fan_path": {"status": "unavailable", "reason": "forecast_calculation_failed", "path": []},
            "distribution_validation": {"status": "not_evaluable", "sample_count": 0},
            "distribution_quantile_price_levels": {},
            "probability_strength": "unavailable",
            "calibration_oof_sample_count": 0,
            "calibrated_validation_brier_score": None,
            "calibrated_validation_log_loss": None,
            "calibrated_validation_sample_count": 0,
            "macro_bias": "Unavailable", "whale_trap_detected": False,
            "event_risk": "UNKNOWN", "economic_event_risk": "UNKNOWN",
            "economic_event_risk_reason": "Economic calendar was unavailable.",
            "liquidity_risk": "UNKNOWN",
            "liquidity_risk_reason": "Forecast calculation failed; market liquidity could not be assessed.",
            "liquidity_session_status": "unknown", "liquidity_holiday_name": None,
            "liquidity_risk_method": "unavailable",
            "entry_structure_valid": False, "entry_structure_status": "unavailable",
            "dxy_available": False, "dxy_correlation": None,
            "trend_direction": "Unknown", "estimated_zscore_half_life_hours": None,
            "recommended_position_size_pct": None, "model_weights": {"xgb": 0.5, "rf": 0.5},
            "forecast_horizon_type": "trading_candles", "forecast_horizon_candles": req.forecast_days * 24,
            "forecast_horizon_expiry_utc": None,
            "forecast_horizon_expiry_method": "unavailable_calculation_failed",
            "forecast_horizon_requested_days": req.forecast_days, "atr_value": None,
            "history": [],
            "market_structure": {"status": "unavailable", "method": "OHLC_price_action_proxies", "forecast_role": "advisory_context_only_not_used_to_change_probability_or_signal"},
            "validation_pass": False,
            "forecast_valid": False,
            "response_state": "degraded",
            "error_code": "CALCULATION_ERROR", "diagnostic_error": str(e)[:240],
            "tp_sl_available": False, "tp_sl_status": "unavailable_calculation_error",
            "processing_time_ms": round((time.perf_counter() - request_started) * 1000.0, 1)
        }
        return short_term_api_response("degraded", fallback_response)


@app.get("/short_term_forecast/latest")
def get_latest_short_term_forecast():
    """Return the newest complete, durable short-term forecast snapshot."""
    if not _supabase_is_configured():
        raise HTTPException(status_code=503, detail="Durable forecast journal is not configured.")
    try:
        rows = _fetch_supabase_journal(limit=1, offset=0, order="timestamp.desc")
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Unable to read the durable forecast journal.") from exc
    if not rows:
        raise HTTPException(status_code=404, detail="No scheduled short-term forecast has been saved yet.")
    row = rows[0]
    payload = row.get("payload") or {}
    legacy_record = payload.get("legacy_record") if isinstance(payload, dict) else None
    snapshot = legacy_record.get("forecast_data") if isinstance(legacy_record, dict) else None
    if not isinstance(snapshot, dict):
        raise HTTPException(
            status_code=404,
            detail="The newest journal row predates complete forecast snapshots; waiting for the next scheduled run.",
        )
    data = copy.deepcopy(snapshot)
    data["forecast_timestamp_utc"] = row.get("timestamp") or legacy_record.get("timestamp")
    data["journal_saved"] = True
    data["journal_warning"] = None
    return short_term_api_response("success", data)


def _run_scheduled_short_term_forecast():
    try:
        result = get_short_term_forecast(ShortTermRequest(forecast_days=3))
        if not isinstance(result, dict) or result.get("status") != "success":
            logger.error("Scheduled short-term forecast returned a non-success response")
    except Exception:
        logger.exception("Scheduled short-term forecast crashed")
    finally:
        _SCHEDULED_FORECAST_LOCK.release()


@app.post("/short_term_forecast/trigger", status_code=202)
def trigger_scheduled_short_term_forecast(
    background_tasks: BackgroundTasks,
    authorization: str | None = Header(default=None),
):
    """Authenticated, non-blocking trigger used by the scheduled GitHub workflow."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(status_code=403, detail="A GitHub Actions OIDC bearer token is required.")
    _verify_scheduled_forecast_oidc_token(token.strip())
    if not _SCHEDULED_FORECAST_LOCK.acquire(blocking=False):
        return {"status": "already_running"}
    background_tasks.add_task(_run_scheduled_short_term_forecast)
    return {"status": "accepted", "forecast_days": 3}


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
def backtest(req: ATRBacktestRequest):
    """Replay saved directional leans using fixed daily-ATR levels and 72h exits."""
    records = get_journal_rows(limit=None)
    if not records:
        return {"status": "insufficient_data", "message": "No saved forecast journal records are available yet."}
    historical = pd.DataFrame()
    source_errors = []
    if TWELVE_DATA_KEY:
        try:
            url = f"https://api.twelvedata.com/time_series?symbol=EUR/USD&interval=1h&outputsize=5000&timezone=UTC&apikey={TWELVE_DATA_KEY}"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or "values" not in payload:
                raise ValueError(str(payload.get("message", "Twelve Data history unavailable"))[:180])
            historical = pd.DataFrame(payload["values"])
            historical["datetime"] = pd.to_datetime(historical["datetime"], utc=True, errors="coerce")
            historical = historical.set_index("datetime").rename(columns={
                "open": "Open", "high": "High", "low": "Low", "close": "Close"
            })
        except Exception as exc:
            source_errors.append(f"Twelve Data: {str(exc)[:160]}")
    if historical.empty:
        try:
            historical = yf.Ticker("EURUSD=X").history(period="180d", interval="1h", timeout=10)
            historical = historical.rename(columns={str(c): str(c).title() for c in historical.columns})
            historical.index = pd.to_datetime(historical.index, utc=True, errors="coerce")
        except Exception as exc:
            source_errors.append(f"Yahoo Finance: {str(exc)[:160]}")
    if historical.empty:
        return {"status": "unavailable", "message": "Historical H1 data is unavailable.", "source_errors": source_errors}
    def _optional_cost_env(name):
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return None
        value = float(raw)
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number of pips.")
        return value

    commission_pips = (req.commission_round_turn_pips if req.commission_round_turn_pips is not None
                       else _optional_cost_env("BACKTEST_COMMISSION_ROUND_TURN_PIPS"))
    buy_swap_pips = (req.buy_swap_pips_per_24h if req.buy_swap_pips_per_24h is not None
                     else _optional_cost_env("BACKTEST_BUY_SWAP_PIPS_PER_24H"))
    sell_swap_pips = (req.sell_swap_pips_per_24h if req.sell_swap_pips_per_24h is not None
                      else _optional_cost_env("BACKTEST_SELL_SWAP_PIPS_PER_24H"))
    result = backtest_atr_forecasts(
        records, historical, holding_hours=72, stop_atr=1.0, target_atr=1.5,
        commission_round_turn_pips=commission_pips,
        buy_swap_pips_per_24h=buy_swap_pips,
        sell_swap_pips_per_24h=sell_swap_pips,
    )
    result["historical_candle_source"] = "Twelve Data" if TWELVE_DATA_KEY and not source_errors else "Yahoo Finance EURUSD=X"
    result["request_forecast_days"] = req.forecast_days
    return {"status": "success", "schema_version": "1.0", "data": result}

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