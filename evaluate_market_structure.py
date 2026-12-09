"""Purged walk-forward ablation for OHLC-derived market-structure features.

Usage:
    python evaluate_market_structure.py candles.csv --horizon 6 --folds 5

CSV columns: timestamp, open, high, low, close; optional volume or tick_volume.
All features at row t use candles available through t only. The label uses close
at t+horizon. Training observations whose labels overlap the validation window
are purged. This is research tooling; it never changes production forecasts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from market_microstructure import analyze_market_structure


BASELINE_COLUMNS = [
    "return_1", "return_3", "return_6", "return_12", "realized_vol_24"
]
FEATURE_GROUPS = {
    "pressure": ["pressure_proxy", "pressure_available"],
    "liquidity_proximity": ["above_liquidity_atr", "below_liquidity_atr"],
    "sweep_rejection": ["bullish_sweep", "bearish_sweep"],
    "absorption_proxy": ["absorption_proxy", "absorption_available"],
}
CHALLENGER_COLUMNS = BASELINE_COLUMNS + [
    column for group in FEATURE_GROUPS.values() for column in group
]


def build_dataset(frame: pd.DataFrame, horizon: int = 6, lookback: int = 240):
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    required = {"open", "high", "low", "close"}
    normalized = {str(c).strip().lower(): c for c in frame.columns}
    if not required.issubset(normalized):
        raise ValueError("CSV must contain timestamp/index and OHLC columns")
    data = frame.rename(columns={
        normalized["open"]: "Open",
        normalized["high"]: "High",
        normalized["low"]: "Low",
        normalized["close"]: "Close",
    }).copy()
    if "volume" in normalized:
        data = data.rename(columns={normalized["volume"]: "Volume"})
    elif "tick_volume" in normalized:
        data = data.rename(columns={normalized["tick_volume"]: "tick_volume"})
    data = data.sort_index()
    for col in ["Open", "High", "Low", "Close"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["Open", "High", "Low", "Close"])
    data = data[(data[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    data = data[
        (data["High"] >= data[["Open", "Low", "Close"]].max(axis=1))
        & (data["Low"] <= data[["Open", "High", "Close"]].min(axis=1))
    ]
    data = data[~data.index.duplicated(keep="last")]

    close = data["Close"]
    log_close = np.log(close)
    features = pd.DataFrame(index=data.index)
    for lag in [1, 3, 6, 12]:
        features[f"return_{lag}"] = log_close.diff(lag)
    features["realized_vol_24"] = log_close.diff().rolling(24, min_periods=24).std()

    structure_rows = []
    for i in range(len(data)):
        start = max(0, i - lookback + 1)
        window = data.iloc[start:i + 1]
        result = analyze_market_structure(window)
        if result.get("status") != "available":
            structure_rows.append({
                "pressure_proxy": np.nan,
                "pressure_available": 0.0,
                "above_liquidity_atr": np.nan,
                "below_liquidity_atr": np.nan,
                "bullish_sweep": 0.0,
                "bearish_sweep": 0.0,
                "absorption_proxy": np.nan,
                "absorption_available": 0.0,
            })
            continue
        pressure = result.get("pressure") or {}
        zones = result.get("liquidity_zones") or {}
        above = (zones.get("above") or [])
        below = (zones.get("below") or [])
        atr = float(result["atr_14"])
        # For a predictive feature, only count a sweep confirmed on this
        # exact completed candle. Older events remain available in API context
        # but must not masquerade as a fresh event for multiple subsequent bars.
        sweeps = [
            item for item in (result.get("recent_sweeps") or [])
            if str(item.get("timestamp")) == str(result.get("as_of"))
        ]
        structure_rows.append({
            "pressure_proxy": pressure.get("signed_pressure_proxy"),
            "pressure_available": 1.0 if pressure else 0.0,
            "above_liquidity_atr": (
                float(above[0]["distance_pips"]) / (atr * 10000.0) if above else np.nan
            ),
            "below_liquidity_atr": (
                float(below[0]["distance_pips"]) / (atr * 10000.0) if below else np.nan
            ),
            "bullish_sweep": float(any(
                item.get("type") == "bullish_rejection_after_low_sweep" for item in sweeps
            )),
            "bearish_sweep": float(any(
                item.get("type") == "bearish_rejection_after_high_sweep" for item in sweeps
            )),
            "absorption_proxy": float(bool((result.get("absorption_proxy") or {}).get("detected"))),
            "absorption_available": 1.0,
        })
    structure = pd.DataFrame(structure_rows, index=data.index)
    features = pd.concat([features, structure], axis=1)

    future_close = close.shift(-horizon)
    future_return = np.log(future_close / close)
    labels = (future_return > 0).astype(float)
    valid = future_close.notna() & features[BASELINE_COLUMNS].notna().all(axis=1)
    return data.loc[valid], features.loc[valid], labels.loc[valid], future_return.loc[valid]


def _model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("logit", LogisticRegression(C=0.1, max_iter=2000, class_weight=None)),
    ])


def _metrics(y_true, probabilities):
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "observations": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "mean_predicted_up_probability": float(np.mean(probabilities)),
        "observed_up_rate": float(np.mean(y_true)),
    }


def _paired_block_bootstrap(y_true, baseline_probabilities, challenger_probabilities,
                            horizon=6, repetitions=1000, seed=42):
    """Paired moving-block bootstrap for OOS Brier/log-loss differences."""
    y = np.asarray(y_true, dtype=int)
    base = np.clip(np.asarray(baseline_probabilities, dtype=float), 1e-6, 1 - 1e-6)
    challenger = np.clip(np.asarray(challenger_probabilities, dtype=float), 1e-6, 1 - 1e-6)
    if not (len(y) == len(base) == len(challenger)) or len(y) < 20:
        return {"status": "insufficient_paired_oos_predictions"}
    block_length = min(max(int(horizon), 2), max(2, len(y) // 4))
    blocks_needed = int(np.ceil(len(y) / block_length))
    rng = np.random.default_rng(seed)
    brier_differences = np.empty(repetitions)
    logloss_differences = np.empty(repetitions)
    for repetition in range(repetitions):
        starts = rng.integers(0, len(y), size=blocks_needed)
        indices = np.concatenate([
            (start + np.arange(block_length)) % len(y) for start in starts
        ])[:len(y)]
        sample_y = y[indices]
        base_p = base[indices]
        challenger_p = challenger[indices]
        brier_differences[repetition] = (
            np.mean((challenger_p - sample_y) ** 2)
            - np.mean((base_p - sample_y) ** 2)
        )
        base_log = -(sample_y * np.log(base_p) + (1 - sample_y) * np.log(1 - base_p))
        challenger_log = -(
            sample_y * np.log(challenger_p) + (1 - sample_y) * np.log(1 - challenger_p)
        )
        logloss_differences[repetition] = np.mean(challenger_log - base_log)
    return {
        "status": "estimated",
        "method": "paired_circular_moving_block_bootstrap",
        "block_length_bars": int(block_length),
        "repetitions": int(repetitions),
        "brier_difference_95pct_interval": [
            float(np.quantile(brier_differences, 0.025)),
            float(np.quantile(brier_differences, 0.975)),
        ],
        "log_loss_difference_95pct_interval": [
            float(np.quantile(logloss_differences, 0.025)),
            float(np.quantile(logloss_differences, 0.975)),
        ],
        "interpretation": "Negative challenger-minus-baseline intervals favour the challenger. These are screening intervals, not a substitute for a sealed holdout or regime replication.",
    }


def purged_walk_forward(features, labels, horizon=6, folds=5, min_train=300, future_returns=None, current_prices=None):
    if folds < 2:
        raise ValueError("folds must be at least 2")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if len(features) != len(labels) or not features.index.equals(labels.index):
        raise ValueError("features and labels must have identical lengths and indexes")
    if future_returns is not None:
        if current_prices is None:
            raise ValueError("current_prices are required when future_returns are supplied")
        if (
            len(future_returns) != len(features)
            or len(current_prices) != len(features)
            or not future_returns.index.equals(features.index)
            or not current_prices.index.equals(features.index)
        ):
            raise ValueError("future_returns and current_prices must align exactly with features")
        if not np.isfinite(future_returns.to_numpy(dtype=float)).all():
            raise ValueError("future_returns must contain only finite values")
        price_values = current_prices.to_numpy(dtype=float)
        if not np.isfinite(price_values).all() or (price_values <= 0).any():
            raise ValueError("current_prices must contain finite positive values")
    n = len(features)
    first_validation = max(min_train + horizon, n // (folds + 1))
    if n - first_validation < folds * 20:
        raise ValueError("not enough observations for requested purged walk-forward folds")
    validation_blocks = np.array_split(np.arange(first_validation, n), folds)
    feature_sets = {"baseline": BASELINE_COLUMNS}
    feature_sets.update({
        f"baseline_plus_{name}": BASELINE_COLUMNS + columns
        for name, columns in FEATURE_GROUPS.items()
    })
    feature_sets["challenger"] = CHALLENGER_COLUMNS
    outputs = {name: [] for name in feature_sets}
    predictions = {name: [] for name in feature_sets}
    path_predictions = {name: [] for name in feature_sets}

    for fold_number, block in enumerate(validation_blocks, start=1):
        if len(block) == 0:
            continue
        validation_start = int(block[0])
        # Each label at row i matures at i+horizon. Purge all training labels
        # that would overlap the first validation observation.
        train_end = validation_start - horizon
        train_idx = np.arange(0, train_end)
        if len(train_idx) < min_train:
            continue
        test_idx = block
        y_train = labels.iloc[train_idx].astype(int)
        y_test = labels.iloc[test_idx].astype(int)
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            continue

        for name, columns in feature_sets.items():
            model = _model()
            model.fit(features.iloc[train_idx][columns], y_train)
            probabilities = model.predict_proba(features.iloc[test_idx][columns])[:, 1]
            fold_metrics = _metrics(y_test, probabilities)
            fold_metrics["fold"] = fold_number
            fold_metrics["train_observations"] = int(len(train_idx))
            fold_metrics["purge_bars"] = int(horizon)
            outputs[name].append(fold_metrics)
            predictions[name].extend(zip(test_idx.tolist(), y_test.tolist(), probabilities.tolist()))
            if future_returns is not None:
                regression = Pipeline([
                    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler()),
                    ("ridge", Ridge(alpha=10.0)),
                ])
                regression.fit(
                    features.iloc[train_idx][columns],
                    future_returns.iloc[train_idx].astype(float)
                )
                predicted_returns = regression.predict(features.iloc[test_idx][columns])
                actual_returns = future_returns.iloc[test_idx].to_numpy(dtype=float)
                path_predictions[name].extend(zip(
                    test_idx.tolist(), actual_returns.tolist(), predicted_returns.tolist(),
                    current_prices.iloc[test_idx].to_numpy(dtype=float).tolist()
                ))

    if not outputs["baseline"] or not outputs["challenger"]:
        raise ValueError("No valid folds: increase history or reduce folds/min_train")

    combined = {}
    for name in feature_sets:
        rows = sorted(predictions[name], key=lambda item: item[0])
        y_true = np.array([row[1] for row in rows], dtype=int)
        probs = np.array([row[2] for row in rows], dtype=float)
        combined[name] = {
            "pooled_out_of_sample": _metrics(y_true, probs),
            "folds": outputs[name],
        }
    baseline_rows = sorted(predictions["baseline"], key=lambda item: item[0])
    challenger_rows = sorted(predictions["challenger"], key=lambda item: item[0])
    group_ablation = {}
    for group_name in FEATURE_GROUPS:
        candidate_name = f"baseline_plus_{group_name}"
        candidate_rows = sorted(predictions[candidate_name], key=lambda item: item[0])
        if [row[0] for row in candidate_rows] != [row[0] for row in baseline_rows]:
            raise RuntimeError(f"Feature-group predictions are not paired: {group_name}")
        candidate_y = np.array([row[1] for row in candidate_rows], dtype=int)
        candidate_p = np.array([row[2] for row in candidate_rows], dtype=float)
        base_p = np.array([row[2] for row in baseline_rows], dtype=float)
        group_ablation[group_name] = {
            "candidate_model": candidate_name,
            "pooled_out_of_sample": combined[candidate_name]["pooled_out_of_sample"],
            "challenger_minus_baseline_brier": float(
                brier_score_loss(candidate_y, candidate_p) - brier_score_loss(candidate_y, base_p)
            ),
            "challenger_minus_baseline_log_loss": float(
                log_loss(candidate_y, candidate_p, labels=[0, 1])
                - log_loss(candidate_y, base_p, labels=[0, 1])
            ),
            "paired_uncertainty": _paired_block_bootstrap(
                candidate_y, base_p, candidate_p, horizon=horizon
            ),
        }
    if [row[0] for row in baseline_rows] != [row[0] for row in challenger_rows]:
        raise RuntimeError("Baseline/challenger OOS timestamps are not paired")
    paired_y = np.array([row[1] for row in baseline_rows], dtype=int)
    paired_baseline = np.array([row[2] for row in baseline_rows], dtype=float)
    paired_challenger = np.array([row[2] for row in challenger_rows], dtype=float)
    paired_uncertainty = _paired_block_bootstrap(
        paired_y, paired_baseline, paired_challenger, horizon=horizon
    )
    if future_returns is not None:
        path_metrics = {}
        for name, rows in path_predictions.items():
            rows = sorted(rows, key=lambda item: item[0])
            actual_returns = np.array([row[1] for row in rows], dtype=float)
            predicted_returns = np.array([row[2] for row in rows], dtype=float)
            current_spot = np.array([row[3] for row in rows], dtype=float)
            actual_future_price = current_spot * np.exp(actual_returns)
            predicted_future_price = current_spot * np.exp(predicted_returns)
            errors_pips = (predicted_future_price - actual_future_price) * 10000.0
            zero_return_price = current_spot
            zero_baseline_errors_pips = (zero_return_price - actual_future_price) * 10000.0
            path_metrics[name] = {
                "observations": int(len(rows)),
                "future_price_mae_pips": float(np.mean(np.abs(errors_pips))),
                "future_price_rmse_pips": float(np.sqrt(np.mean(errors_pips ** 2))),
                "directional_hit_rate": float(np.mean((predicted_returns > 0) == (actual_returns > 0))),
                "zero_return_baseline_mae_pips": float(np.mean(np.abs(zero_baseline_errors_pips))),
                "model": "ridge_regression_alpha_10",
            }
        combined["price_path_metrics"] = path_metrics
    combined["comparison"] = {
        "research_baseline_note": "Regularized lagged-return/volatility benchmark, not a replay of the live v4.4 production model.",
        "feature_group_ablation": group_ablation,
        "paired_uncertainty": paired_uncertainty,
        "challenger_minus_baseline_accuracy": (
            combined["challenger"]["pooled_out_of_sample"]["accuracy"]
            - combined["baseline"]["pooled_out_of_sample"]["accuracy"]
        ),
        "challenger_minus_baseline_balanced_accuracy": (
            combined["challenger"]["pooled_out_of_sample"]["balanced_accuracy"]
            - combined["baseline"]["pooled_out_of_sample"]["balanced_accuracy"]
        ),
        "challenger_minus_baseline_brier": (
            combined["challenger"]["pooled_out_of_sample"]["brier_score"]
            - combined["baseline"]["pooled_out_of_sample"]["brier_score"]
        ),
        "challenger_minus_baseline_log_loss": (
            combined["challenger"]["pooled_out_of_sample"]["log_loss"]
            - combined["baseline"]["pooled_out_of_sample"]["log_loss"]
        ),
        "interpretation": "Research comparison only; lower Brier/log loss and higher balanced accuracy are preferable. No live model promotion is performed.",
    }
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--horizon", type=int, default=6, help="Single horizon in bars (ignored when --horizons is supplied)")
    parser.add_argument("--horizons", type=str, default=None, help="Comma-separated horizons, e.g. 1,3,6,12,24")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--min-train", type=int, default=300)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    raw = pd.read_csv(args.csv)
    if "timestamp" in raw.columns:
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
        raw = raw.dropna(subset=["timestamp"]).set_index("timestamp")
    elif "datetime" in raw.columns:
        raw["datetime"] = pd.to_datetime(raw["datetime"], utc=True, errors="coerce")
        raw = raw.dropna(subset=["datetime"]).set_index("datetime")
    else:
        raise SystemExit("CSV needs a timestamp or datetime column")
    horizons = (
        sorted(set(int(value.strip()) for value in args.horizons.split(",") if value.strip()))
        if args.horizons else [args.horizon]
    )
    if not horizons or any(value < 1 for value in horizons):
        raise SystemExit("Horizons must be positive integers.")
    horizon_results = {}
    for horizon in horizons:
        valid_data, features, labels, future_returns = build_dataset(raw, horizon=horizon)
        horizon_results[str(horizon)] = {
            "dataset_observations": int(len(features)),
            "results": purged_walk_forward(
                features, labels, horizon=horizon, folds=args.folds,
                min_train=args.min_train, future_returns=future_returns,
                current_prices=valid_data["Close"]
            ),
        }
    result = {
        "method": "purged_expanding_walk_forward",
        "horizons_bars": horizons,
        "fold_count_requested": args.folds,
        "feature_sets": {
            "baseline": BASELINE_COLUMNS,
            "groups": FEATURE_GROUPS,
            "challenger": CHALLENGER_COLUMNS,
        },
        "horizon_results": horizon_results,
        "benchmark_scope": "regularized_lagged_return_volatility_research_benchmark_not_live_v4_4_model_replay",
        "promotion_status": "not_promoted_requires_independent_sealed_holdout_and_repeated_regime_validation",
    }
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
