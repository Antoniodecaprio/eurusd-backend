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
from fetch_eurusd_research_data import fetch_eurusd_h1
from short_term_features import FEATURE_COLUMNS, RESEARCH_FEATURE_COLUMNS, build_short_term_features

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("short_term_feature_ablation")


def _download_hourly(provider: str = "auto") -> tuple[pd.DataFrame, dict]:
    """Acquire completed H1 candles; prefer the same provider as the live model."""
    selected = provider
    if selected == "auto":
        selected = "twelve_data" if (
            os.getenv("TWELVE_DATA_KEY") or os.getenv("TWELVE_DATA_API_KEY")
        ) else "yahoo"

    if selected == "twelve_data":
        if not (os.getenv("TWELVE_DATA_KEY") or os.getenv("TWELVE_DATA_API_KEY")):
            raise RuntimeError("Twelve Data source requested but TWELVE_DATA_KEY is missing.")
        output = Path("artifacts/short_term_ablation_source_h1.csv")
        metadata = fetch_eurusd_h1(output=output, outputsize=2500)
        downloaded = pd.read_csv(output)
        if "timestamp" not in downloaded:
            raise RuntimeError("Twelve Data acquisition omitted its UTC timestamp field.")
        downloaded["timestamp"] = pd.to_datetime(
            downloaded["timestamp"], utc=True, errors="coerce"
        )
        frame = downloaded.set_index("timestamp").rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"}
        )
        frame = frame[["Open", "High", "Low", "Close"]]
        frame = frame.loc[frame.index < pd.Timestamp.now(tz="UTC").floor("h")]
        source_metadata = {
            **metadata,
            "source_match": True,
            "source_role": "same_provider_as_live_short_term_engine",
        }
    elif selected == "yahoo":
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
        source_metadata = {
            "provider": "Yahoo Finance EURUSD=X",
            "interval": "H1",
            "source_match": False,
            "source_role": "independent_research_proxy_only",
        }
    else:
        raise ValueError("provider must be auto, twelve_data, or yahoo")

    required = ["Open", "High", "Low", "Close"]
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    valid = (
        frame[required].notna().all(axis=1)
        & (frame[required] > 0).all(axis=1)
        & (frame["High"] >= frame[["Open", "Close", "Low"]].max(axis=1))
        & (frame["Low"] <= frame[["Open", "Close", "High"]].min(axis=1))
    )
    frame = frame.loc[valid].sort_index()
    # Both providers timestamp the start of the H1 candle; only completed bars
    # may become feature origins or live evaluation rows.
    frame = frame.loc[frame.index < pd.Timestamp.now(tz="UTC").floor("h")]
    if len(frame) < 1500:
        raise RuntimeError(f"Only {len(frame)} valid completed H1 candles; need at least 1500.")
    frame = frame.tail(2500).copy()
    source_metadata.update({
        "valid_completed_h1_candles": int(len(frame)),
        "first_candle_open_utc": frame.index.min().isoformat(),
        "last_candle_open_utc": frame.index.max().isoformat(),
        "source_gap_count": int((frame.index.to_series().diff() > pd.Timedelta(hours=1)).sum()),
        "research_history_window": "last 2500 valid completed H1 candles",
    })
    return frame, source_metadata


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

    horizon = 72  # completed H1 bars, not 72 wall-clock hours
    frame["target_end_time"] = frame.index.to_series().shift(-horizon)
    future_close = frame["Close"].shift(-horizon)
    frame["target"] = np.where(future_close.notna(), (future_close > frame["Close"]).astype(float), np.nan)
    frame["target_log_return"] = np.log(future_close / frame["Close"])
    frame = frame.replace([np.inf, -np.inf], np.nan)
    base_raw_features = short_term_feature_columns(False, [])
    extended_raw_features = base_raw_features + list(FEATURE_COLUMNS) + list(RESEARCH_FEATURE_COLUMNS)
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
    feature_groups = {
        "returns_volatility": FEATURE_COLUMNS[:7],
        "rolling_regression": FEATURE_COLUMNS[7:11],
        "candle_and_time": FEATURE_COLUMNS[11:],
        "combined_all_new": FEATURE_COLUMNS,
        "afml_fractional_entropy": [
            "fracdiff_log_price_04_z72", "sign_entropy_48",
            "sign_transition_rate_48",
        ],
        "ohlc_range_volatility": [
            "parkinson_vol_24", "garman_klass_vol_24",
            "rogers_satchell_vol_24", "downside_vol_24", "upside_vol_24",
        ],
        "trend_efficiency_and_autocorrelation": [
            "efficiency_ratio_24", "efficiency_ratio_72",
            "range_position_24", "range_position_72",
            "return_autocorr_24",
        ],
        "combined_research_candidates": RESEARCH_FEATURE_COLUMNS,
    }
    folds = purged_walk_forward_folds(train, n_folds=5, min_train=350, min_test=100)
    if len(folds) < 2:
        raise RuntimeError(f"Insufficient eligible purged folds: {len(folds)}")
    live = frame.iloc[-1:]
    return train, live, folds, base_features, feature_groups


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("auto", "twelve_data", "yahoo"), default="auto")
    args = parser.parse_args()
    raw, source_metadata = _download_hourly(args.provider)
    train, live, folds, base_features, feature_groups = _build_dataset(raw)
    logger.info(
        "Group ablation data rows=%d folds=%d first=%s last=%s base_features=%d",
        len(train), len(folds), train.index.min(), train.index.max(), len(base_features),
    )
    baseline = run_probability_engine(
        train, base_features, live[base_features].copy(), folds,
        include_validation_predictions=True,
    )
    baseline_summary = _summarize(baseline)
    results = {}
    comparisons = {}
    for group_name, group_columns in feature_groups.items():
        features = list(base_features) + list(group_columns)
        features.extend(
            f"{name}__missing" for name in group_columns
            if f"{name}__missing" in train.columns
        )
        logger.info("Running feature group %s with %d features", group_name, len(features))
        candidate = run_probability_engine(
            train, features, live[features].copy(), folds,
            include_validation_predictions=True,
        )
        summary = _summarize(candidate)
        results[group_name] = {
            "feature_count": len(features),
            "summary": summary,
        }
        base_bss = baseline_summary.get("brier_skill_score")
        candidate_bss = summary.get("brier_skill_score")
        base_logloss = baseline_summary.get("validation_log_loss")
        candidate_logloss = summary.get("validation_log_loss")
        comparisons[group_name] = {
            "brier_skill_change": candidate_bss - base_bss
            if candidate_bss is not None and base_bss is not None else None,
            "log_loss_change": candidate_logloss - base_logloss
            if candidate_logloss is not None and base_logloss is not None else None,
            "fold_bss_changes": [
                float(new - old)
                for new, old in zip(
                    candidate.get("validation_folds_bss", []),
                    baseline.get("validation_folds_bss", []),
                )
            ],
            "same_fold_origins": True,
            "promotion_allowed": False,
        }
    result = {
        "research_only": True,
        "provider": source_metadata.get("provider"),
        "source_metadata": source_metadata,
        "interval": "H1",
        "target": "EUR/USD close higher after 72 completed H1 bars",
        "data_rows": int(len(train)),
        "first_origin_utc": train.index.min().isoformat(),
        "last_origin_utc": train.index.max().isoformat(),
        "fold_count": int(len(folds)),
        "baseline_feature_count": len(base_features),
        "baseline": baseline_summary,
        "feature_groups": results,
        "comparisons_vs_baseline": comparisons,
        "governance": {
            "same_chronological_origins": True,
            "purged_72_bar_target_windows": True,
            "promotion_allowed": False,
            "note": "Candidate selection is research-only. Brier score must fall (Brier skill must rise), paired moving-block uncertainty must support improvement, log loss must not deteriorate, and gains must be consistent across folds. Even a passing Twelve Data screen is not sufficient for live promotion until a later locked holdout passes.",
        },
    }
    output = Path("artifacts/short_term_feature_group_ablation.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
