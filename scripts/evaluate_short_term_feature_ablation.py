"""Same-origin ablation of V4.4 causal H1 feature groups.

Uses Twelve Data EUR/USD H1 candles by default in CI so feature screening matches
the production feed. Yahoo Finance is retained only as an explicitly selected
independent research proxy. This experiment cannot promote a model by itself.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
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
    fetch_dxy_hourly_cached,
    fetch_rate_yield_history_cached,
    build_advanced_features_cached,
)
from probability_engine import run_probability_engine
from fetch_eurusd_research_data import fetch_eurusd_h1
from short_term_features import (
    FEATURE_COLUMNS, SCREENED_FEATURE_COLUMNS, RESEARCH_FEATURE_COLUMNS,
    build_short_term_features,
)
from macro_rates import build_rate_yield_feature_frame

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
    now_utc = pd.Timestamp.now(tz="UTC")
    frame = frame.loc[frame.index < now_utc.floor("h")]
    if len(frame) < 1500:
        raise RuntimeError(f"Only {len(frame)} valid completed H1 candles; need at least 1500.")
    frame = frame.tail(2500).copy()
    latest_candle_age_minutes = (
        now_utc - pd.Timestamp(frame.index[-1])
    ).total_seconds() / 60.0
    # Same freshness guard as validate_hourly_ohlc in the live short-term API.
    if not np.isfinite(latest_candle_age_minutes) or not 45.0 <= latest_candle_age_minutes <= 135.0:
        raise RuntimeError(
            "Latest completed H1 candle fails live freshness policy "
            f"({latest_candle_age_minutes:.1f} minutes old; expected 45-135)."
        )
    source_metadata.update({
        "valid_completed_h1_candles": int(len(frame)),
        "first_candle_open_utc": frame.index.min().isoformat(),
        "last_candle_open_utc": frame.index.max().isoformat(),
        "candle_age_minutes": round(float(latest_candle_age_minutes), 1),
        "source_gap_count": int((frame.index.to_series().diff() > pd.Timedelta(hours=1)).sum()),
        "research_history_window": "last 2500 valid completed H1 candles",
        "live_candle_freshness_policy_minutes": [45, 135],
    })
    return frame, source_metadata


def _build_dataset(raw: pd.DataFrame):
    """Reconstruct the live V4.4 feature-availability path on the acquired H1 sample."""
    frame = raw.copy()
    frame = frame[["Open", "High", "Low", "Close"]].rename(
        columns={"Close": "Close_EUR"}
    ).sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    frame.index.name = "datetime"

    # Match the live DXY as-of merge and freshness/coverage logic.
    dxy_frame, dxy_fetch_status = fetch_dxy_hourly_cached()
    dxy_available = False
    dxy_feature_available = False
    if not dxy_frame.empty:
        try:
            dxy_frame = dxy_frame[["Close"]].rename(
                columns={"Close": "Close_DXY"}
            ).sort_index()
            dxy_frame.index = pd.to_datetime(dxy_frame.index, utc=True, errors="coerce")
            dxy_frame = dxy_frame[~dxy_frame.index.isna()]
            dxy_frame = dxy_frame[~dxy_frame.index.duplicated(keep="last")]
            # Match main.py: both sides of the as-of merge use datetime as key.
            dxy_frame.index.name = "datetime"
            dxy_frame["Close_DXY"] = pd.to_numeric(
                dxy_frame["Close_DXY"], errors="coerce"
            )
            dxy_frame = dxy_frame[
                np.isfinite(dxy_frame["Close_DXY"]) & (dxy_frame["Close_DXY"] > 0)
            ]
            dxy_frame = dxy_frame.loc[
                dxy_frame.index < pd.Timestamp.now(tz="UTC").floor("h")
            ]
            left = frame.reset_index().sort_values("datetime")
            right = dxy_frame.reset_index().sort_values("datetime")
            merged = pd.merge_asof(
                left, right, on="datetime", direction="backward",
                tolerance=pd.Timedelta("2h"),
            )
            frame = merged.set_index("datetime")
            matched_count = int(frame["Close_DXY"].notna().sum())
            minimum_matches = max(100, int(len(frame) * 0.30))
            latest_dxy_time = frame["Close_DXY"].last_valid_index()
            latest_dxy_age = (
                frame.index[-1] - latest_dxy_time
                if latest_dxy_time is not None else pd.Timedelta.max
            )
            dxy_available = bool(
                matched_count >= minimum_matches
                and latest_dxy_age <= pd.Timedelta("2h")
            )
        except Exception as exc:
            logger.warning("Research DXY alignment failed; using EUR/USD-only parity: %s", exc)
            frame = frame.drop(columns=["Close_DXY"], errors="ignore")
            dxy_fetch_status = "alignment_failed"
            dxy_available = False

    frame["Close"] = frame["Close_EUR"]
    # Build EUR/USD return inputs before calculating the live DXY correlation.
    frame["Clean_Close"] = frame["Close"].ewm(span=10, adjust=False).mean()
    frame["ret_1h"] = frame["Clean_Close"].pct_change(1)
    frame["ret_24h"] = frame["Clean_Close"].pct_change(24)
    dxy_has_observations = (
        "Close_DXY" in frame and bool(frame["Close_DXY"].notna().any())
    )
    if dxy_has_observations:
        frame["Clean_DXY"] = frame["Close_DXY"].ewm(
            span=10, adjust=False, min_periods=10
        ).mean()
        frame["dxy_ret_1h"] = frame["Clean_DXY"].pct_change(
            periods=1, fill_method=None
        )
        frame["dxy_corr"] = frame["ret_1h"].rolling(
            window=24, min_periods=18
        ).corr(frame["dxy_ret_1h"]) if "ret_1h" in frame else np.nan
    else:
        frame["dxy_ret_1h"] = np.nan
        frame["dxy_corr"] = np.nan
    dxy_feature_available = bool(
        frame["dxy_ret_1h"].notna().sum() >= max(24, int(len(frame) * 0.05))
    )

    # Core causal technical, market-structure and research indicators mirror
    # main.py. Features unavailable during warm-up stay NaN.
    frame["sma_50"] = frame["Clean_Close"].rolling(50).mean()
    frame["dist_sma"] = (frame["Clean_Close"] - frame["sma_50"]) / frame["sma_50"]
    frame["trend_direction"] = np.where(
        frame["sma_50"].notna(),
        np.where(frame["Clean_Close"] > frame["sma_50"], 1.0, -1.0),
        np.nan,
    )
    frame["std_50"] = frame["Clean_Close"].rolling(50).std()
    frame["z_score"] = (
        frame["Clean_Close"] - frame["sma_50"]
    ) / (frame["std_50"] + 1e-9)
    frame["rsi"] = calculate_wilder_rsi(frame["Close"], period=14)
    frame["rsi_extreme_low"] = (
        (frame["rsi"] <= 5).astype(float).where(frame["rsi"].notna(), np.nan)
    )
    frame["rsi_extreme_high"] = (
        (frame["rsi"] >= 95).astype(float).where(frame["rsi"].notna(), np.nan)
    )
    frame["atr"] = calculate_true_wilder_atr(frame, window=14)
    frame["adx"], frame["plus_di"], frame["minus_di"], frame["adx_rising"] = (
        calculate_true_wilder_adx(frame)
    )
    frame["atr_pct"] = frame["atr"] / frame["Close"].replace(0, np.nan)
    frame["di_spread"] = (frame["plus_di"] - frame["minus_di"]) / 100.0
    ema12 = frame["Close"].ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = frame["Close"].ewm(span=26, adjust=False, min_periods=26).mean()
    frame["macd_pct"] = (ema12 - ema26) / frame["Close"].replace(0, np.nan)
    frame["realized_vol_24"] = (
        np.log(frame["Close"]).diff().rolling(24, min_periods=24).std()
    )
    frame["range_size"] = frame["High"] - frame["Low"]
    frame["range_mean"] = frame["range_size"].rolling(
        window=24, min_periods=24
    ).mean()
    frame["range_spike"] = np.where(
        frame["range_mean"].notna(),
        (frame["range_size"] > frame["range_mean"] * 1.5).astype(float),
        np.nan,
    )
    frame["prev_high"] = frame["High"].shift(1)
    frame["prev_low"] = frame["Low"].shift(1)
    frame["bearish_sweep"] = np.where(
        frame["prev_high"].notna() & frame["range_spike"].notna(),
        np.where(
            (frame["High"] > frame["prev_high"])
            & (frame["Close"] < frame["prev_high"])
            & (frame["range_spike"] == 1), -1.0, 0.0
        ),
        np.nan,
    )
    frame["bullish_sweep"] = np.where(
        frame["prev_low"].notna() & frame["range_spike"].notna(),
        np.where(
            (frame["Low"] < frame["prev_low"])
            & (frame["Close"] > frame["prev_low"])
            & (frame["range_spike"] == 1), 1.0, 0.0
        ),
        np.nan,
    )
    frame["net_sweep"] = frame["bullish_sweep"] + frame["bearish_sweep"]
    frame = _add_prior_swing_proximity_features(frame, window=5)
    frame = build_short_term_features(frame)

    # Recreate the live point-in-time policy-rate, yield and CPI feature join.
    if not os.getenv("FRED_API_KEY"):
        raise RuntimeError(
            "FRED_API_KEY is required to reproduce the live short-term macro feature path."
        )
    rate_history = fetch_rate_yield_history_cached(
        pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d-%H")
    )
    macro_features = []
    macro_feature_audit = []
    macro_cpi_vintage_mode = "unavailable"
    if rate_history:
        macro_frame = build_rate_yield_feature_frame(frame.index, rate_history)
        macro_cpi_vintage_mode = macro_frame.attrs.get(
            "taylor_cpi_vintage_mode", "unknown"
        )
        for column in macro_frame.columns:
            frame[column] = macro_frame[column]
        candidate_macro_features = [
            "policy_rate_differential_us_euro_pp",
            "policy_rate_differential_change_3m_pp",
            "yield_differential_10y_us_euro_pp",
            "inflation_differential_us_euro_pp",
            "ex_post_real_policy_rate_differential_us_euro_pp",
            "us_10y_minus_policy_rate_pp",
            "euro_10y_minus_policy_rate_pp",
            "taylor_rule_implied_rate_differential_us_euro_pp",
            "taylor_rule_stance_gap_differential_us_euro_pp",
        ]
        for column in candidate_macro_features:
            coverage = float(frame[column].notna().mean())
            latest_value = frame[column].iloc[-1]
            # Mirror main.py exactly: select on historical coverage;
            # a missing latest value remains an imputed value with a missingness flag.
            selected = bool(coverage >= 0.15 and frame[column].notna().any())
            macro_feature_audit.append({
                "feature": column,
                "coverage": coverage,
                "latest_value": (
                    float(latest_value)
                    if pd.notna(latest_value) and np.isfinite(float(latest_value))
                    else None
                ),
                "selected_for_model": selected,
            })
            if selected:
                macro_features.append(column)
    else:
        logger.warning("FRED rate/yield history unavailable; macro features omitted.")

    # Same initial-500-bar advanced-model calibration and recursive output as
    # the live endpoint. The function is causal after its historical calibration.
    advanced_feature_status = "unavailable"
    advanced_features = []
    advanced_diagnostics = {"status": "unavailable_optional", "models": {}}
    try:
        advanced_frame, advanced_diagnostics, advanced_cache_hit = (
            build_advanced_features_cached(frame[["Close"]])
        )
        for column in advanced_frame.columns:
            frame[column] = advanced_frame[column]
        advanced_features = list(advanced_frame.columns)
        advanced_feature_status = "available"
    except Exception as exc:
        logger.warning("Advanced market-model features unavailable in research mirror: %s", exc)
        advanced_diagnostics = {
            "status": "unavailable_optional", "reason": str(exc)[:180], "models": {}
        }

    # The production endpoint selects the same feature families and uses the
    # same minimum coverage rule before adding fold-local missingness indicators.
    screened_feature_names = [
        name for name in SCREENED_FEATURE_COLUMNS if name in features
    ]
    features = (
        short_term_feature_columns(dxy_feature_available, macro_features)
        + advanced_features
        + list(SCREENED_FEATURE_COLUMNS)
    )
    for name in features:
        if name not in frame.columns:
            frame[name] = np.nan
        frame[name] = pd.to_numeric(frame[name], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
    features = [
        name for name in features
        if int(frame[name].notna().sum()) >= max(25, int(len(frame) * 0.05))
    ]
    missingness_features = []
    for name in list(features):
        missing_name = f"{name}__missing"
        if frame[name].isna().any():
            frame[missing_name] = frame[name].isna().astype(float)
            missingness_features.append(missing_name)
    base_features = features + missingness_features

    # Preserve the fully constructed live-feature matrix so each app horizon
    # receives its own target labels and target-window purge.
    feature_frame = frame.copy()
    horizon = 72  # completed H1 bars, not 72 wall-clock hours
    frame["target_end_time"] = frame.index.to_series().shift(-horizon)
    future_close = frame["Close"].shift(-horizon)
    frame["target"] = np.where(
        future_close.notna(), (future_close > frame["Close"]).astype(float), np.nan
    )
    frame["target_log_return"] = np.log(future_close / frame["Close"])
    frame = frame.replace([np.inf, -np.inf], np.nan)

    extended_raw_features = (
        base_features + list(FEATURE_COLUMNS) + list(RESEARCH_FEATURE_COLUMNS)
    )
    for name in extended_raw_features:
        missing_name = f"{name}__missing"
        if name in frame and frame[name].isna().any() and missing_name not in frame:
            frame[missing_name] = frame[name].isna().astype(float)
    train = frame.dropna(subset=["target"]).copy()
    extended_features = extended_raw_features + [
        f"{name}__missing" for name in extended_raw_features
        if f"{name}__missing" in frame.columns
        and f"{name}__missing" not in base_features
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
        "trend_efficiency_and_autocorrelation": [
            "efficiency_ratio_24", "efficiency_ratio_72",
            "range_position_24", "range_position_72",
            "return_autocorr_24",
        ],
        "combined_research_candidates": RESEARCH_FEATURE_COLUMNS,
    }
    folds = purged_walk_forward_folds(
        train, n_folds=5, min_train=350, min_test=100
    )
    if len(folds) < 2:
        raise RuntimeError(f"Insufficient eligible purged folds: {len(folds)}")
    feature_metadata = {
        "feature_selection_rules_mirrored": True,
        "feature_scope": (
            "live_V4.4_core_plus_available_DXY_FRED_and_advanced_features"
            "_plus_research_candidates"
        ),
        "source_snapshot_note": (
            "Twelve Data EUR/USD, Yahoo DXY and FRED/ALFRED are fetched during this "
            "research run; they are provider-matched and use the live as-of/coverage "
            "rules, but are not a byte-identical snapshot of a prior production request."
        ),
        "core_features": list(features),
        "screened_feature_columns": list(screened_feature_names),
        "missingness_features": list(missingness_features),
        "dxy_fetch_status": dxy_fetch_status,
        "dxy_feature_available": bool(dxy_feature_available),
        "macro_feature_names": list(macro_features),
        "macro_feature_audit": macro_feature_audit,
        "macro_cpi_vintage_mode": macro_cpi_vintage_mode,
        "advanced_feature_status": advanced_feature_status,
        "advanced_feature_cache_hit": bool(advanced_cache_hit) if "advanced_cache_hit" in locals() else False,
        "advanced_feature_names": list(advanced_features),
        "advanced_feature_diagnostics": advanced_diagnostics,
        "source_coverage": {
            "dxy_features_selected": bool(dxy_feature_available),
            "macro_feature_count": int(len(macro_features)),
            "advanced_feature_count": int(len(advanced_features)),
            "macro_cpi_vintage_mode": macro_cpi_vintage_mode,
        },
        "feature_count_before_research_additions": int(len(base_features)),
        "research_candidate_columns": list(FEATURE_COLUMNS + RESEARCH_FEATURE_COLUMNS),
        "promotion_allowed": False,
    }
    live = frame.iloc[-1:]
    return train, live, folds, base_features, feature_groups, feature_metadata, feature_frame


def _build_horizon_dataset(feature_frame: pd.DataFrame, horizon_bars: int):
    """Create horizon-specific labels and purged chronological folds."""
    if horizon_bars not in (24, 48, 72, 120, 168):
        raise ValueError("Horizon must be one of 24, 48, 72, 120 or 168 H1 bars.")
    frame = feature_frame.copy()
    future_close = pd.to_numeric(frame["Close"], errors="coerce").shift(-horizon_bars)
    frame["target_end_time"] = frame.index.to_series().shift(-horizon_bars)
    frame["target"] = np.where(
        future_close.notna(),
        (future_close > pd.to_numeric(frame["Close"], errors="coerce")).astype(float),
        np.nan,
    )
    frame["target_log_return"] = np.log(
        future_close / pd.to_numeric(frame["Close"], errors="coerce")
    )
    frame = frame.replace([np.inf, -np.inf], np.nan)
    train = frame.dropna(subset=["target"]).copy()
    folds = purged_walk_forward_folds(
        train, n_folds=5, min_train=350, min_test=max(100, horizon_bars)
    )
    if len(folds) < 2:
        raise RuntimeError(
            f"Insufficient eligible purged folds for {horizon_bars} H1-bar horizon."
        )
    return train, folds


def _summarize_horizon_result(result: dict, train: pd.DataFrame, horizon_bars: int) -> dict:
    distribution = result.get("return_distribution") or {}
    validation = distribution.get("validation") or {}
    predictions = result.get("research_validation_predictions") or {}
    oos_probability = np.asarray(predictions.get("p_up", []), dtype=float)
    return {
        "horizon_days": int(horizon_bars // 24),
        "horizon_bars": int(horizon_bars),
        "training_rows": int(len(train)),
        "training_up_rate": float(train["target"].mean()),
        "validation_sample_count": int(result.get("validation_sample_count") or len(oos_probability)),
        "validation_fold_count": int(result.get("validation_fold_count") or 0),
        "validation_brier_score": result.get("validation_brier_score"),
        "prevalence_benchmark_brier": result.get("baseline_brier_score"),
        "brier_skill_score": result.get("brier_skill_score"),
        "validation_log_loss": result.get("validation_log_loss"),
        "prevalence_benchmark_log_loss": result.get("baseline_log_loss"),
        "validation_accuracy": result.get("validation_accuracy"),
        "oos_mean_probability_up": (
            float(np.mean(oos_probability)) if len(oos_probability) else None
        ),
        "oos_up_frequency": (
            float(np.mean(predictions.get("y_true", [])))
            if predictions.get("y_true") else None
        ),
        "fold_brier_skill_mean": result.get("validation_folds_bss_mean"),
        "fold_brier_skill_std": result.get("validation_folds_bss_std"),
        "probability_reliability": result.get("probability_reliability"),
        "distribution_pinball_skill": validation.get("mean_pinball_skill_score"),
        "distribution_q05_q95_coverage": validation.get("central_90_interval_coverage"),
        "meta_class_weight": result.get("meta_class_weight"),
        "base_class_weight": result.get("base_class_weight"),
        "beats_prevalence_benchmark": bool(
            (result.get("brier_skill_score") or 0.0) > 0.0
            and result.get("validation_log_loss", float("inf"))
            < result.get("baseline_log_loss", float("-inf"))
        ),
    }


def evaluate_horizon_matrix(feature_frame, features):
    """Compare balanced and natural-prior meta stacks at every app horizon."""
    matrix = {}
    for horizon_days in (1, 2, 3, 5, 7):
        horizon_bars = horizon_days * 24
        train, folds = _build_horizon_dataset(feature_frame, horizon_bars)
        live = feature_frame.iloc[-1:][features].copy()
        logger.info(
            "Evaluating horizon=%dd (%d H1 bars), train_rows=%d folds=%d",
            horizon_days, horizon_bars, len(train), len(folds),
        )
        balanced = run_probability_engine(
            train, features, live, folds, include_validation_predictions=True,
        )
        natural_meta = run_probability_engine(
            train, features, live, folds,
            include_validation_predictions=True, meta_class_weight=None,
        )
        balanced_summary = _summarize_horizon_result(
            balanced, train, horizon_bars
        )
        natural_summary = _summarize_horizon_result(
            natural_meta, train, horizon_bars
        )
        paired = _paired_block_bootstrap_improvement(
            balanced,
            natural_meta,
            block_length=horizon_bars,
            n_bootstrap=1500,
            familywise_alpha=0.05 / 5.0,
            seed=20261400 + horizon_days,
        )
        paired["natural_meta_beats_prevalence"] = natural_summary[
            "beats_prevalence_benchmark"
        ]
        paired["source_screen_pass"] = bool(
            paired.get("source_screen_pass")
            and natural_summary["beats_prevalence_benchmark"]
        )
        matrix[str(horizon_days)] = {
            "balanced_stack": balanced_summary,
            "natural_prior_meta_stack": natural_summary,
            "paired_natural_meta_vs_balanced": paired,
            "promotion_allowed": False,
            "target_definition": (
                f"EUR/USD completed H1 close higher after {horizon_bars} "
                "completed H1 bars"
            ),
            "purge_bars": int(horizon_bars),
            "outcome": (
                "natural_prior_model_improves_relative_to_balanced_but_still_fails_prevalence"
                if paired.get("source_screen_pass") is False
                and natural_summary["beats_prevalence_benchmark"] is False
                else "research_only_no_model_promotion"
            ),
        }
    return {
        "horizons_days": [1, 2, 3, 5, 7],
        "horizons_bars": [24, 48, 72, 120, 168],
        "comparison": "balanced_vs_natural_prior_meta_stack",
        "source_matched": True,
        "same_feature_snapshot": True,
        "each_horizon_has_independent_labels_and_purge": True,
        "locked_holdout_available": False,
        "promotion_allowed": False,
        "results": matrix,
    }


def _expected_calibration_error(y_true, probability_up, n_bins: int = 5) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probability_up, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = max(1, len(y))
    error = 0.0
    for index in range(n_bins):
        mask = (p >= edges[index]) & (
            (p < edges[index + 1]) if index < n_bins - 1 else (p <= edges[index + 1])
        )
        if mask.any():
            error += float(mask.sum()) / total * abs(
                float(y[mask].mean()) - float(p[mask].mean())
            )
    return float(error)


def _paired_block_bootstrap_improvement(
    baseline: dict, candidate: dict, *, block_length: int = 72,
    n_bootstrap: int = 1500, seed: int = 20261215, familywise_alpha: float = 0.05,
) -> dict:
    """Paired OOS Brier/log-loss improvement, resampling blocks within each fold."""
    old = baseline.get("research_validation_predictions") or {}
    new = candidate.get("research_validation_predictions") or {}
    y = np.asarray(old.get("y_true", []), dtype=int)
    old_p = np.asarray(old.get("p_up", []), dtype=float)
    new_y = np.asarray(new.get("y_true", []), dtype=int)
    new_p = np.asarray(new.get("p_up", []), dtype=float)
    fold_ids = np.asarray(old.get("fold_id", []), dtype=int)
    new_fold_ids = np.asarray(new.get("fold_id", []), dtype=int)
    if (len(y) < block_length * 2 or len(y) != len(old_p)
            or len(y) != len(new_y) or len(y) != len(new_p)
            or len(y) != len(fold_ids) or not np.array_equal(y, new_y)
            or not np.array_equal(fold_ids, new_fold_ids)):
        return {
            "status": "not_evaluable",
            "reason": "paired_oos_origins_mismatch_or_insufficient_for_block_bootstrap",
            "sample_count": int(len(y)),
        }
    valid = (
        np.isfinite(old_p) & np.isfinite(new_p)
        & np.isin(y, [0, 1])
    )
    y, old_p, new_p, fold_ids = (
        y[valid], np.clip(old_p[valid], 1e-6, 1 - 1e-6),
        np.clip(new_p[valid], 1e-6, 1 - 1e-6), fold_ids[valid],
    )
    fold_indices = [np.flatnonzero(fold_ids == fold) for fold in np.unique(fold_ids)]
    if len(fold_indices) < 2 or any(len(indices) < block_length for indices in fold_indices):
        return {
            "status": "not_evaluable",
            "reason": "one_or_more_validation_folds_too_short_for_72_bar_blocks",
            "sample_count": int(len(y)),
            "fold_count": int(len(fold_indices)),
        }

    # Positive values mean the candidate reduced the proper scoring loss.
    old_brier = np.square(y - old_p)
    new_brier = np.square(y - new_p)
    old_logloss = -(y * np.log(old_p) + (1 - y) * np.log(1 - old_p))
    new_logloss = -(y * np.log(new_p) + (1 - y) * np.log(1 - new_p))
    observed_brier_improvement = float(np.mean(old_brier - new_brier))
    observed_logloss_improvement = float(np.mean(old_logloss - new_logloss))
    old_ece = _expected_calibration_error(y, old_p)
    new_ece = _expected_calibration_error(y, new_p)
    calibration_ece_improvement = float(old_ece - new_ece)
    old_mean_probability_gap = abs(float(np.mean(old_p) - np.mean(y)))
    new_mean_probability_gap = abs(float(np.mean(new_p) - np.mean(y)))
    calibration_bias_improvement = float(old_mean_probability_gap - new_mean_probability_gap)
    fold_brier_improvements = [
        float(np.mean(old_brier[idx] - new_brier[idx])) for idx in fold_indices
    ]
    rng = np.random.default_rng(seed)
    boot_brier = np.empty(n_bootstrap, dtype=float)
    boot_logloss = np.empty(n_bootstrap, dtype=float)
    boot_ece_improvement = np.empty(n_bootstrap, dtype=float)
    boot_calibration_bias_improvement = np.empty(n_bootstrap, dtype=float)
    for replicate in range(n_bootstrap):
        sampled = []
        for indices in fold_indices:
            count = len(indices)
            starts = np.arange(0, count - block_length + 1)
            block_count = int(np.ceil(count / block_length))
            selected_starts = rng.choice(starts, size=block_count, replace=True)
            offsets = np.arange(block_length, dtype=int)
            local = (selected_starts[:, None] + offsets[None, :]).reshape(-1)[:count]
            sampled.extend(indices[local].tolist())
        sample_idx = np.asarray(sampled, dtype=int)
        boot_brier[replicate] = float(np.mean(
            old_brier[sample_idx] - new_brier[sample_idx]
        ))
        boot_logloss[replicate] = float(np.mean(
            old_logloss[sample_idx] - new_logloss[sample_idx]
        ))
        sample_y = y[sample_idx]
        sample_old_p = old_p[sample_idx]
        sample_new_p = new_p[sample_idx]
        boot_ece_improvement[replicate] = (
            _expected_calibration_error(sample_y, sample_old_p)
            - _expected_calibration_error(sample_y, sample_new_p)
        )
        boot_calibration_bias_improvement[replicate] = (
            abs(float(np.mean(sample_old_p) - np.mean(sample_y)))
            - abs(float(np.mean(sample_new_p) - np.mean(sample_y)))
        )

    alpha = min(0.25, max(1e-4, float(familywise_alpha)))
    brier_low, brier_high = np.quantile(
        boot_brier, [alpha / 2.0, 1.0 - alpha / 2.0]
    )
    logloss_low, logloss_high = np.quantile(
        boot_logloss, [alpha / 2.0, 1.0 - alpha / 2.0]
    )
    ece_low, ece_high = np.quantile(
        boot_ece_improvement, [alpha / 2.0, 1.0 - alpha / 2.0]
    )
    bias_low, bias_high = np.quantile(
        boot_calibration_bias_improvement, [alpha / 2.0, 1.0 - alpha / 2.0]
    )
    fold_win_rate = float(np.mean(np.asarray(fold_brier_improvements) > 0.0))
    return {
        "status": "evaluated",
        "comparison": "baseline_model_minus_candidate_model",
        "positive_value_means_candidate_is_better": True,
        "sample_count": int(len(y)),
        "fold_count": int(len(fold_indices)),
        "block_length_h1_bars": int(block_length),
        "bootstrap_replicates": int(n_bootstrap),
        "familywise_alpha": alpha,
        "brier_improvement": observed_brier_improvement,
        "brier_improvement_ci_low": float(brier_low),
        "brier_improvement_ci_high": float(brier_high),
        "probability_brier_improvement_positive": float(np.mean(boot_brier > 0.0)),
        "log_loss_improvement": observed_logloss_improvement,
        "log_loss_improvement_ci_low": float(logloss_low),
        "log_loss_improvement_ci_high": float(logloss_high),
        "probability_log_loss_improvement_positive": float(np.mean(boot_logloss > 0.0)),
        "baseline_expected_calibration_error_5_bins": old_ece,
        "candidate_expected_calibration_error_5_bins": new_ece,
        "calibration_ece_improvement": calibration_ece_improvement,
        "calibration_ece_improvement_ci_low": float(ece_low),
        "calibration_ece_improvement_ci_high": float(ece_high),
        "calibration_bias_improvement": calibration_bias_improvement,
        "calibration_bias_improvement_ci_low": float(bias_low),
        "calibration_bias_improvement_ci_high": float(bias_high),
        "fold_brier_improvements": fold_brier_improvements,
        "fold_brier_win_count": int(sum(value > 0.0 for value in fold_brier_improvements)),
        "fold_brier_win_rate": fold_win_rate,
        "source_screen_pass": bool(
            float(brier_low) > 0.0
            and float(logloss_low) > 0.0
            and float(ece_low) >= -0.005
            and float(bias_low) >= -0.005
            and fold_win_rate >= 0.80
        ),
        "promotion_allowed": False,
        "promotion_note": "A successful source screen still requires a later locked chronological holdout.",
    }


def _summarize(result: dict) -> dict:
    distribution = result.get("return_distribution") or {}
    validation = distribution.get("validation") or {}
    return {
        "probability_up": result.get("probability_up"),
        "meta_class_weight": result.get("meta_class_weight"),
        "base_class_weight": result.get("base_class_weight"),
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
    train, live, folds, base_features, feature_groups, feature_metadata, feature_frame = _build_dataset(raw)
    logger.info(
        "Group ablation data rows=%d folds=%d first=%s last=%s base_features=%d",
        len(train), len(folds), train.index.min(), train.index.max(), len(base_features),
    )
    baseline = run_probability_engine(
        train, base_features, live[base_features].copy(), folds,
        include_validation_predictions=True,
    )
    baseline_summary = _summarize(baseline)
    horizon_matrix = evaluate_horizon_matrix(feature_frame, base_features)
    # Challenge the balanced meta-stack with natural-prior logistic meta layers.
    # Base estimators are unchanged so this isolates the effect of balancing
    # class weights in the probability-combination layers.
    natural_meta_baseline = run_probability_engine(
        train, base_features, live[base_features].copy(), folds,
        include_validation_predictions=True, meta_class_weight=None,
    )
    natural_meta_summary = _summarize(natural_meta_baseline)
    natural_meta_comparison = _paired_block_bootstrap_improvement(
        baseline, natural_meta_baseline,
        familywise_alpha=0.05 / 4.0, seed=20261280,
    )
    natural_meta_comparison["brier_skill_change"] = (
        natural_meta_summary["brier_skill_score"] - baseline_summary["brier_skill_score"]
    )
    natural_meta_comparison["log_loss_change"] = (
        baseline_summary["validation_log_loss"] - natural_meta_summary["validation_log_loss"]
    )
    natural_meta_comparison["beats_prevalence_benchmark"] = bool(
        (natural_meta_summary.get("brier_skill_score") or 0.0) > 0.0
        and natural_meta_summary.get("validation_log_loss", float("inf"))
        < natural_meta_summary.get("baseline_log_loss", float("-inf"))
    )
    natural_meta_comparison["source_screen_pass"] = bool(
        natural_meta_comparison.get("source_screen_pass")
        and natural_meta_comparison["beats_prevalence_benchmark"]
    )

    natural_meta_feature_groups = {}
    natural_meta_feature_comparisons = {}
    for group_name in ("candle_and_time", "afml_fractional_entropy", "ohlc_range_volatility"):
        group_columns = feature_groups[group_name]
        features = list(base_features) + list(group_columns)
        features.extend(
            f"{name}__missing" for name in group_columns
            if f"{name}__missing" in train.columns
        )
        logger.info("Running natural-prior meta-stack challenger for %s", group_name)
        candidate = run_probability_engine(
            train, features, live[features].copy(), folds,
            include_validation_predictions=True, meta_class_weight=None,
        )
        summary = _summarize(candidate)
        paired = _paired_block_bootstrap_improvement(
            natural_meta_baseline, candidate,
            familywise_alpha=0.05 / 4.0,
            seed=20261290 + len(natural_meta_feature_groups),
        )
        beats_prevalence = bool(
            (summary.get("brier_skill_score") or 0.0) > 0.0
            and summary.get("validation_log_loss", float("inf"))
            < summary.get("baseline_log_loss", float("-inf"))
        )
        paired["beats_prevalence_benchmark"] = beats_prevalence
        paired["source_screen_pass"] = bool(
            paired.get("source_screen_pass") and beats_prevalence
        )
        paired["brier_skill_change_vs_natural_meta"] = (
            summary.get("brier_skill_score") - natural_meta_summary.get("brier_skill_score")
        )
        paired["log_loss_improvement_vs_natural_meta"] = (
            natural_meta_summary.get("validation_log_loss") - summary.get("validation_log_loss")
        )
        natural_meta_feature_groups[group_name] = {
            "feature_count": len(features),
            "summary": summary,
        }
        natural_meta_feature_comparisons[group_name] = paired

    # Remove class weighting from both the base logistic/tree estimators and
    # the meta logistic layers. This checks whether remaining probability
    # distortion originates inside the base learner bank.
    natural_base_meta_baseline = run_probability_engine(
        train, base_features, live[base_features].copy(), folds,
        include_validation_predictions=True,
        meta_class_weight=None, base_class_weight=None,
    )
    natural_base_meta_summary = _summarize(natural_base_meta_baseline)
    natural_base_meta_comparison = _paired_block_bootstrap_improvement(
        natural_meta_baseline, natural_base_meta_baseline,
        familywise_alpha=0.05 / 4.0, seed=20261380,
    )
    natural_base_meta_comparison["beats_prevalence_benchmark"] = bool(
        (natural_base_meta_summary.get("brier_skill_score") or 0.0) > 0.0
        and natural_base_meta_summary.get("validation_log_loss", float("inf"))
        < natural_base_meta_summary.get("baseline_log_loss", float("-inf"))
    )
    natural_base_meta_comparison["source_screen_pass"] = bool(
        natural_base_meta_comparison.get("source_screen_pass")
        and natural_base_meta_comparison["beats_prevalence_benchmark"]
    )

    natural_base_meta_feature_groups = {}
    natural_base_meta_feature_comparisons = {}
    for group_name in ("candle_and_time", "afml_fractional_entropy", "ohlc_range_volatility"):
        group_columns = feature_groups[group_name]
        features = list(base_features) + list(group_columns)
        features.extend(
            f"{name}__missing" for name in group_columns
            if f"{name}__missing" in train.columns
        )
        logger.info("Running natural base + meta-prior challenger for %s", group_name)
        candidate = run_probability_engine(
            train, features, live[features].copy(), folds,
            include_validation_predictions=True,
            meta_class_weight=None, base_class_weight=None,
        )
        summary = _summarize(candidate)
        paired = _paired_block_bootstrap_improvement(
            natural_base_meta_baseline, candidate,
            familywise_alpha=0.05 / 4.0,
            seed=20261390 + len(natural_base_meta_feature_groups),
        )
        beats_prevalence = bool(
            (summary.get("brier_skill_score") or 0.0) > 0.0
            and summary.get("validation_log_loss", float("inf"))
            < summary.get("baseline_log_loss", float("-inf"))
        )
        paired["beats_prevalence_benchmark"] = beats_prevalence
        paired["source_screen_pass"] = bool(
            paired.get("source_screen_pass") and beats_prevalence
        )
        paired["brier_skill_change_vs_unweighted_base_meta"] = (
            summary.get("brier_skill_score") - natural_base_meta_summary.get("brier_skill_score")
        )
        paired["log_loss_improvement_vs_unweighted_base_meta"] = (
            natural_base_meta_summary.get("validation_log_loss") - summary.get("validation_log_loss")
        )
        natural_base_meta_feature_groups[group_name] = {
            "feature_count": len(features),
            "summary": summary,
        }
        natural_base_meta_feature_comparisons[group_name] = paired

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
        paired = _paired_block_bootstrap_improvement(
            baseline, candidate,
            familywise_alpha=0.05 / max(1, len(feature_groups)),
            seed=20261215 + len(comparisons),
        )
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
            "paired_block_bootstrap": paired,
            "same_fold_origins": True,
            "promotion_allowed": False,
        }
    result = {
        "research_only": True,
        "provider": source_metadata.get("provider"),
        "source_metadata": source_metadata,
        "feature_metadata": feature_metadata,
        "horizon_matrix": horizon_matrix,
        "interval": "H1",
        "target": "EUR/USD close higher after 72 completed H1 bars",
        "data_rows": int(len(train)),
        "first_origin_utc": train.index.min().isoformat(),
        "last_origin_utc": train.index.max().isoformat(),
        "fold_count": int(len(folds)),
        "baseline_feature_count": len(base_features),
        "baseline": baseline_summary,
        "natural_prior_meta_stack": {
            "summary": natural_meta_summary,
            "comparison_vs_balanced_meta_stack": natural_meta_comparison,
            "feature_groups": natural_meta_feature_groups,
            "comparisons_vs_natural_prior_meta_stack": natural_meta_feature_comparisons,
        },
        "natural_prior_base_and_meta_stack": {
            "summary": natural_base_meta_summary,
            "comparison_vs_natural_meta_stack": natural_base_meta_comparison,
            "feature_groups": natural_base_meta_feature_groups,
            "comparisons_vs_natural_base_meta_stack": natural_base_meta_feature_comparisons,
        },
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
