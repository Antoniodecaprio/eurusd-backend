"""Offline same-origin ablation of V4.4 causal H1 feature groups.

Uses Yahoo Finance EURUSD=X H1 data as an independent research proxy. Results
must not be treated as production-provider evidence or used to promote a model.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yfinance as yf

from main import (
    _add_prior_swing_proximity_features,
    calculate_true_wilder_adx,
    calculate_true_wilder_atr,
    calculate_wilder_rsi,
    purged_walk_forward_folds,
    short_term_feature_columns,
)
from probability_engine import run_probability_engine
from short_term_features import FEATURE_COLUMNS, build_short_term_features

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("short_term_feature_ablation")


def _download_hourly() -> pd.DataFrame:
    frame = yf.download(
        "EURUSD=X", period="730d", interval="1h",
        auto_adjust=False, progress=False, threads=False,
    )
    if frame is None or frame.empty:
        raise RuntimeError("Yahoo Finance returned no EURUSD=X hourly history.")
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame.columns = [str(column).title() for column in frame.columns]
    required = ["Open", "High", "Low", "Close"]
    if any(column not in frame for column in required):
        raise RuntimeError("Yahoo Finance hourly response is missing OHLC columns.")
    frame = frame[required].copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame = frame[~frame.index.isna()].sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    valid = (
        frame[required].notna().all(axis=1)
        & (frame[required] > 0).all(axis=1)
        & (frame["High"] >= frame[["Open", "Close", "Low"]].max(axis=1))
        & (frame["Low"] <= frame[["Open", "Close", "High"]].min(axis=1))
    )
    frame = frame.loc[valid]
    # Yahoo candle timestamps mark the opening of the hour. Do not use a
    # currently-forming bar as either a feature origin or a live row.
    frame = frame.loc[frame.index < pd.Timestamp.now(tz="UTC").floor("h")]
    if len(frame) < 1500:
        raise RuntimeError(f"Only {len(frame)} valid completed H1 candles; need at least 1500.")
    # Match the production short-term training window instead of letting the
    # research source silently dominate through a much longer history.
    return frame.tail(2500).copy()


def _build_dataset(raw: pd.DataFrame):
    frame = raw.copy()
    frame["Clean_Close"] = frame["Close"].ewm(span=10, adjust=False).mean()
    frame["ret_1h"] = frame["Clean_Close"].pct_change(1)
    frame["ret_24h"] = frame["Clean_Close"].pct_change(24)
    frame["sma_50"] = frame["Clean_Close"].rolling(50).mean()
    frame["dist_sma"] = (frame["Clean_Close"] - frame["sma_50"]) / frame["sma_50"]
    frame["trend_direction"] = np.where(
        frame["sma_50"].notna(),
        np.where(frame["Clean_Close"] > frame["sma_50"], 1.0, -1.0),
        np.nan,
    )
    frame["std_50"] = frame["Clean_Close"].rolling(50).std()
    frame["z_score"] = (frame["Clean_Close"] - frame["sma_50"]) / (frame["std_50"] + 1e-9)
    frame["rsi"] = calculate_wilder_rsi(frame["Close"], period=14)
    frame["rsi_extreme_low"] = (frame["rsi"] <= 5).astype(float).where(frame["rsi"].notna(), np.nan)
    frame["rsi_extreme_high"] = (frame["rsi"] >= 95).astype(float).where(frame["rsi"].notna(), np.nan)
    frame["atr"] = calculate_true_wilder_atr(frame, window=14)
    frame["adx"], frame["plus_di"], frame["minus_di"], frame["adx_rising"] = calculate_true_wilder_adx(frame)
    frame["atr_pct"] = frame["atr"] / frame["Close"].replace(0, np.nan)
    frame["di_spread"] = (frame["plus_di"] - frame["minus_di"]) / 100.0
    ema12 = frame["Close"].ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = frame["Close"].ewm(span=26, adjust=False, min_periods=26).mean()
    frame["macd_pct"] = (ema12 - ema26) / frame["Close"].replace(0, np.nan)
    frame["realized_vol_24"] = np.log(frame["Close"]).diff().rolling(24, min_periods=24).std()
    frame["range_size"] = frame["High"] - frame["Low"]
    frame["range_mean"] = frame["range_size"].rolling(24, min_periods=24).mean()
    frame["range_spike"] = np.where(
        frame["range_mean"].notna(),
        (frame["range_size"] > frame["range_mean"] * 1.5).astype(float),
        np.nan,
    )
    frame["prev_high"] = frame["High"].shift(1)
    frame["prev_low"] = frame["Low"].shift(1)
    frame["bearish_sweep"] = np.where(
        frame["prev_high"].notna() & frame["range_spike"].notna(),
        np.where((frame["High"] > frame["prev_high"]) & (frame["Close"] < frame["prev_high"]) & (frame["range_spike"] == 1), -1.0, 0.0),
        np.nan,
    )
    frame["bullish_sweep"] = np.where(
        frame["prev_low"].notna() & frame["range_spike"].notna(),
        np.where((frame["Low"] < frame["prev_low"]) & (frame["Close"] > frame["prev_low"]) & (frame["range_spike"] == 1), 1.0, 0.0),
        np.nan,
    )
    frame["net_sweep"] = frame["bullish_sweep"] + frame["bearish_sweep"]
    frame = _add_prior_swing_proximity_features(frame, window=5)
    frame = build_short_term_features(frame)

    horizon = 72
    frame["target_end_time"] = frame.index.to_series().shift(-horizon)
    future_close = frame["Close"].shift(-horizon)
    frame["target"] = np.where(future_close.notna(), (future_close > frame["Close"]).astype(float), np.nan)
    frame["target_log_return"] = np.log(future_close / frame["Close"])
    frame = frame.replace([np.inf, -np.inf], np.nan)
    base_raw_features = short_term_feature_columns(False, [])
    extended_raw_features = base_raw_features + list(FEATURE_COLUMNS)
    # Materialize missingness indicators before splitting train/live so both
    # matrices share exactly the same column schema.
    for name in extended_raw_features:
        missing_name = f"{name}__missing"
        if frame[name].isna().any():
            frame[missing_name] = frame[name].isna().astype(float)
    train = frame.dropna(subset=["target"]).copy()
    base_features = base_raw_features + [
        f"{name}__missing" for name in base_raw_features
        if f"{name}__missing" in frame.columns
    ]
    extended_features = extended_raw_features + [
        f"{name}__missing" for name in extended_raw_features
        if f"{name}__missing" in frame.columns
    ]
    folds = purged_walk_forward_folds(train, n_folds=5, min_train=350, min_test=100)
    if len(folds) < 2:
        raise RuntimeError(f"Insufficient eligible purged folds: {len(folds)}")
    live = frame.iloc[-1:]
    return train, live, folds, base_features, extended_features


def _summarize(result: dict) -> dict:
    distribution = result.get("return_distribution") or {}
    validation = distribution.get("validation") or {}
    return {
        "probability_up": result.get("probability_up"),
        "validation_brier_score": result.get("validation_brier_score"),
        "baseline_brier_score": result.get("baseline_brier_score"),
        "brier_skill_score": result.get("brier_skill_score"),
        "validation_log_loss": result.get("validation_log_loss"),
        "baseline_log_loss": result.get("baseline_log_loss"),
        "validation_accuracy": result.get("validation_accuracy"),
        "validation_sample_count": result.get("validation_sample_count"),
        "validation_fold_count": result.get("validation_fold_count"),
        "validation_folds_bss_mean": result.get("validation_folds_bss_mean"),
        "validation_folds_bss_std": result.get("validation_folds_bss_std"),
        "magnitude_skill_score": result.get("magnitude_skill_score"),
        "signed_return_skill_score": result.get("signed_return_skill_score"),
        "distribution_pinball_skill": validation.get("mean_pinball_skill_score"),
        "distribution_90_coverage": validation.get("central_90_interval_coverage"),
        "probability_reliability": result.get("probability_reliability"),
    }


def main():
    raw = _download_hourly()
    train, live, folds, base_features, extended_features = _build_dataset(raw)
    logger.info(
        "Ablation data rows=%d folds=%d first=%s last=%s base_features=%d extended_features=%d",
        len(train), len(folds), train.index.min(), train.index.max(),
        len(base_features), len(extended_features),
    )
    baseline = run_probability_engine(
        train, base_features, live[base_features].copy(), folds
    )
    enhanced = run_probability_engine(
        train, extended_features, live[extended_features].copy(), folds
    )
    result = {
        "research_only": True,
        "provider": "Yahoo Finance EURUSD=X",
        "interval": "H1",
        "target": "EUR/USD close higher after 72 completed H1 candles",
        "data_rows": int(len(train)),
        "first_origin_utc": train.index.min().isoformat(),
        "last_origin_utc": train.index.max().isoformat(),
        "fold_count": int(len(folds)),
        "baseline_feature_count": len(base_features),
        "enhanced_feature_count": len(extended_features),
        "baseline": _summarize(baseline),
        "enhanced": _summarize(enhanced),
        "comparison": {
            "brier_skill_change": (
                enhanced.get("brier_skill_score") - baseline.get("brier_skill_score")
                if enhanced.get("brier_skill_score") is not None and baseline.get("brier_skill_score") is not None else None
            ),
            "log_loss_change": (
                enhanced.get("validation_log_loss") - baseline.get("validation_log_loss")
                if enhanced.get("validation_log_loss") is not None and baseline.get("validation_log_loss") is not None else None
            ),
            "fold_bss_changes": [
                float(new - old)
                for new, old in zip(
                    enhanced.get("validation_folds_bss", []),
                    baseline.get("validation_folds_bss", []),
                )
            ],
            "same_fold_origins": True,
            "promotion_allowed": False,
            "note": "Yahoo proxy results are a portability/ablation check only; production promotion requires the Twelve Data source and a later untouched holdout.",
        },
    }
    output = Path("artifacts/short_term_feature_ablation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
