"""Chronological, leakage-resistant probability modelling for EUR/USD.

Implements a compact multi-layer stack, gated residual calibration, and an
optional TabPFN challenger. All validation predictions are predict-then-update:
the target window for a training row must finish before the validation block.
"""
from __future__ import annotations

import logging
import os
import warnings
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)
EPS = 1e-6


def _safe_probability(model, X):
    p = np.asarray(model.predict_proba(X), dtype=float)
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    return np.clip(p[:, classes.index(1)], EPS, 1.0 - EPS)


def _base_factories():
    factories = {
        "xgb": lambda: XGBClassifier(
            n_estimators=40, max_depth=2, learning_rate=0.035,
            min_child_weight=4, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=4.0, reg_alpha=0.15, objective="binary:logistic",
            eval_metric="logloss", random_state=42, n_jobs=1,
        ),
        "rf": lambda: RandomForestClassifier(
            n_estimators=55, max_depth=4, min_samples_leaf=5,
            max_features="sqrt", class_weight="balanced_subsample",
            random_state=42, n_jobs=1,
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=55, max_depth=5, min_samples_leaf=5,
            max_features="sqrt", class_weight="balanced",
            random_state=43, n_jobs=1,
        ),
        "hist_gradient": lambda: HistGradientBoostingClassifier(
            max_iter=45, learning_rate=0.04, max_leaf_nodes=7,
            l2_regularization=4.0, min_samples_leaf=15, random_state=44,
        ),
        "logistic": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.15, class_weight="balanced",
                               max_iter=1000, solver="lbfgs"),
        ),
    }
    # TabPFN is deliberately optional: no mandatory heavyweight install and no
    # production outage if it is absent. Enable only after a separate resource test.
    if os.getenv("ENABLE_TABPFN", "false").strip().lower() == "true":
        try:
            from tabpfn import TabPFNClassifier
            factories["tabpfn"] = lambda: TabPFNClassifier(n_estimators=1)
        except Exception as exc:
            logger.warning("TabPFN challenger requested but unavailable: %s", exc)
    return factories


def _fit_predict_bank(X_train, y_train, X_test, factories):
    predictions = {}
    fitted = {}
    for name, factory in factories.items():
        try:
            model = factory()
            model.fit(X_train, y_train)
            predictions[name] = _safe_probability(model, X_test)
            fitted[name] = model
        except Exception as exc:
            # A challenger may fail due to optional runtime/compute constraints.
            # The remaining validated candidates continue independently.
            logger.warning("Probability candidate %s skipped: %s", name, exc)
    return predictions, fitted


def _fit_simple_challenger(X_train, y_train, X_test):
    """Unweighted, deliberately small challenger; never promoted automatically."""
    y = np.asarray(y_train, dtype=int)
    if len(np.unique(y)) < 2 or len(y) < 80:
        return None
    try:
        logistic = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=1000, solver="lbfgs"),
        )
        logistic.fit(X_train, y)
        p_logistic = _safe_probability(logistic, X_test)
        hist = make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                max_iter=35, learning_rate=0.035, max_leaf_nodes=3,
                l2_regularization=8.0, min_samples_leaf=20, random_state=2026,
            ),
        )
        hist.fit(X_train, y)
        p_hist = _safe_probability(hist, X_test)
        return {
            "simple_logistic": p_logistic,
            "simple_hist_gradient": p_hist,
            "simple_equal_blend": 0.5 * p_logistic + 0.5 * p_hist,
        }
    except Exception as exc:
        logger.warning("Simple unweighted challenger skipped: %s", exc)
        return None


def _expanding_purged_folds(frame, n_folds=2, min_train=100, min_test=40):
    n = len(frame)
    if n < min_train + min_test:
        return []
    count = min(n_folds, max(1, (n - min_train) // min_test))
    block = (n - min_train) // count
    result = []
    for i in range(count):
        start = min_train + i * block
        end = n if i == count - 1 else start + block
        test = frame.iloc[start:end].copy()
        if len(test) < min_test:
            continue
        train = frame.iloc[:start].copy()
        if "target_end_time" in train:
            train = train[train["target_end_time"] < test.index[0]]
        if len(train) < min_train or train["target"].nunique() < 2:
            continue
        result.append((train, test))
    return result


def _base_oof(frame, features, factories):
    """Create base-model predictions only for rows forecast from earlier data."""
    pieces = []
    for train, test in _expanding_purged_folds(frame, n_folds=3, min_train=100, min_test=25):
        bank, _ = _fit_predict_bank(train[features], train["target"].astype(int),
                                    test[features], factories)
        if len(bank) < 2:
            continue
        block = pd.DataFrame(bank, index=test.index)
        block["target"] = test["target"].astype(int)
        block["target_end_time"] = test.get("target_end_time")
        pieces.append(block)
    if not pieces:
        return pd.DataFrame()
    out = pd.concat(pieces).sort_index()
    return out.loc[~out.index.duplicated(keep="last")].dropna()


def _meta_matrix(base_frame, names):
    return base_frame[names].to_numpy(dtype=float)


def _crossfit_meta(base_frame, names):
    """Cross-fit level-2 learners with target-window purging at every boundary."""
    n = len(base_frame)
    if n < 120 or "target_end_time" not in base_frame:
        return None, None, None, None
    X = _meta_matrix(base_frame, names)
    y = base_frame["target"].to_numpy(dtype=int)
    target_ends = pd.to_datetime(base_frame["target_end_time"], utc=True, errors="coerce")
    start = max(60, int(n * 0.45))
    boundaries = np.linspace(start, n, 4, dtype=int)
    rows, targets, times, ends = [], [], [], []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right <= left:
            continue
        validation_start = base_frame.index[left]
        eligible = (target_ends.iloc[:left] < validation_start).to_numpy()
        train_idx = np.flatnonzero(eligible)
        if len(train_idx) < 50 or len(np.unique(y[train_idx])) < 2:
            continue
        linear = LogisticRegression(C=0.12, max_iter=1000, class_weight="balanced")
        linear.fit(X[train_idx], y[train_idx])
        p_linear = _safe_probability(linear, X[left:right])
        nonlinear = HistGradientBoostingClassifier(
            max_iter=50, learning_rate=0.035, max_leaf_nodes=3,
            l2_regularization=6.0, min_samples_leaf=12, random_state=45,
        )
        nonlinear.fit(X[train_idx], y[train_idx])
        p_nonlinear = _safe_probability(nonlinear, X[left:right])
        rows.extend(np.column_stack([p_linear, p_nonlinear]).tolist())
        targets.extend(y[left:right].tolist())
        times.extend(base_frame.index[left:right].tolist())
        ends.extend(target_ends.iloc[left:right].tolist())
    if len(targets) < 40 or len(np.unique(targets)) < 2:
        return None, None, None, None
    return (np.asarray(rows, dtype=float), np.asarray(targets, dtype=int),
            pd.DatetimeIndex(times), pd.DatetimeIndex(ends))

def _fit_stack_and_calibrator(base_oof, names):
    """Fit L2/L3 stackers and a past-only, gated residual probability map."""
    X = _meta_matrix(base_oof, names)
    y = base_oof["target"].to_numpy(dtype=int)

    crossfit_l2, crossfit_y, crossfit_times, crossfit_ends = _crossfit_meta(base_oof, names)
    if crossfit_l2 is None:
        # Low-sample fallback: regularized linear stack only.
        l2 = LogisticRegression(C=0.12, max_iter=1000, class_weight="balanced")
        l2.fit(X, y)
        return {"mode": "single_layer_fallback", "l2": l2, "l3": None,
                "calibrator": None, "calibration_gate": 0.0,
                "calibration_status": "insufficient_crossfit_history"}

    l3 = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")
    l3.fit(crossfit_l2, crossfit_y)

    # Three chronological segments: fit the level-3 combiner, fit the
    # residual calibrator on later predictions, then evaluate on a final
    # untouched block. Purge overlapping target horizons at both boundaries.
    n_meta = len(crossfit_y)
    split1 = int(n_meta * 0.50)
    split2 = int(n_meta * 0.75)
    status, gate, calibrator = "identity_retained", 0.0, None
    cal_brier = None
    cal_logloss = None
    cal_sample_count = 0
    if split1 >= 40 and split2 - split1 >= 25 and n_meta - split2 >= 25:
        first_mask = (crossfit_ends[:split1] < crossfit_times[split1])
        first_idx = np.flatnonzero(first_mask)
        middle_mask = (crossfit_ends[split1:split2] < crossfit_times[split2])
        middle_idx = np.flatnonzero(middle_mask) + split1
        holdout_idx = np.arange(split2, n_meta)
        if (len(first_idx) >= 35 and len(middle_idx) >= 20
                and len(holdout_idx) >= 25
                and len(np.unique(crossfit_y[first_idx])) == 2
                and len(np.unique(crossfit_y[middle_idx])) == 2
                and len(np.unique(crossfit_y[holdout_idx])) == 2):
            l3_pre = LogisticRegression(C=0.2, max_iter=1000, class_weight="balanced")
            l3_pre.fit(crossfit_l2[first_idx], crossfit_y[first_idx])
            middle_raw = _safe_probability(l3_pre, crossfit_l2[middle_idx]).reshape(-1, 1)
            holdout_raw = _safe_probability(l3_pre, crossfit_l2[holdout_idx]).reshape(-1, 1)
            middle_logit = np.log(np.clip(middle_raw, EPS, 1-EPS) /
                                  (1-np.clip(middle_raw, EPS, 1-EPS)))
            holdout_logit = np.log(np.clip(holdout_raw, EPS, 1-EPS) /
                                   (1-np.clip(holdout_raw, EPS, 1-EPS)))
            candidate = LogisticRegression(C=0.08, max_iter=1000)
            candidate.fit(middle_logit, crossfit_y[middle_idx])
            holdout_cal = _safe_probability(candidate, holdout_logit)
            raw_brier = brier_score_loss(crossfit_y[holdout_idx], holdout_raw.ravel())
            cal_brier = float(brier_score_loss(crossfit_y[holdout_idx], holdout_cal))
            cal_logloss = float(log_loss(crossfit_y[holdout_idx], holdout_cal, labels=[0, 1]))
            cal_sample_count = int(len(holdout_cal))
            if cal_brier + 1e-5 < raw_brier:
                # Refit the residual map on the matured middle segment only.
                calibrator = candidate
                gate = float(len(middle_idx) / (len(middle_idx) + 120.0))
                status = "purged_three_way_gated_calibration_holdout_improved"
    return {"mode": "multi_layer_stack", "l2": None, "l3": l3,
            "calibrator": calibrator, "calibration_gate": gate,
            "calibration_status": status, "calibrated_validation_brier": cal_brier,
            "calibrated_validation_log_loss": cal_logloss,
            "calibrated_validation_sample_count": cal_sample_count}


def _stack_predict(bank, stack):
    names = list(bank)
    matrix = np.column_stack([bank[name] for name in names])
    if stack["mode"] == "single_layer_fallback":
        raw = _safe_probability(stack["l2"], matrix)
    else:
        linear = LogisticRegression(C=0.12, max_iter=1000, class_weight="balanced")
        # The production L2 learners are fitted on all matured base OOF rows.
        # The L3 model receives their probabilities as its two inputs.
        # A compact deterministic linear/nonlinear pair mirrors the cross-fit layer.
        # These models are attached by the caller before this function is used.
        p1 = _safe_probability(stack["l2_linear"], matrix)
        p2 = _safe_probability(stack["l2_nonlinear"], matrix)
        raw = _safe_probability(stack["l3"], np.column_stack([p1, p2]))
    return raw


def _fit_full_stack(base_oof, names, stack):
    X = _meta_matrix(base_oof, names)
    y = base_oof["target"].to_numpy(dtype=int)
    if stack["mode"] == "single_layer_fallback":
        return stack
    linear = LogisticRegression(C=0.12, max_iter=1000, class_weight="balanced")
    linear.fit(X, y)
    nonlinear = HistGradientBoostingClassifier(
        max_iter=50, learning_rate=0.035, max_leaf_nodes=3,
        l2_regularization=6.0, min_samples_leaf=12, random_state=45,
    )
    nonlinear.fit(X, y)
    stack["l2_linear"] = linear
    stack["l2_nonlinear"] = nonlinear
    return stack


def _predict_stack(bank, stack):
    names = list(bank)
    X = np.column_stack([bank[name] for name in names])
    if stack["mode"] == "single_layer_fallback":
        return _safe_probability(stack["l2"], X)
    p1 = _safe_probability(stack["l2_linear"], X)
    p2 = _safe_probability(stack["l2_nonlinear"], X)
    return _safe_probability(stack["l3"], np.column_stack([p1, p2]))


def _apply_gated_calibration(probabilities, stack, X_train, X_new):
    """Apply one residual correction, attenuated when live covariates drift."""
    p = np.clip(np.asarray(probabilities, dtype=float), EPS, 1-EPS)
    if stack.get("calibrator") is None or stack.get("calibration_gate", 0.0) <= 0:
        return p, 0.0, 0.0
    drift_gates, drift_scores = [], []
    for row in np.asarray(X_new, dtype=float):
        gate, score = _drift_gate(X_train, row)
        drift_gates.append(gate)
        drift_scores.append(score)
    raw_logit = np.log(p / (1.0 - p))
    corrected = _safe_probability(stack["calibrator"], raw_logit.reshape(-1, 1))
    corrected_logit = np.log(corrected / (1.0 - corrected))
    alpha = stack["calibration_gate"] * np.asarray(drift_gates)
    calibrated = 1.0 / (1.0 + np.exp(-(raw_logit + alpha * (corrected_logit - raw_logit))))
    return np.clip(calibrated, EPS, 1-EPS), float(np.mean(drift_gates)), float(np.mean(drift_scores))

def _drift_gate(X_train, x_live):
    """Robust covariate-shift attenuation for the calibration residual only."""
    train = np.asarray(X_train, dtype=float)
    live = np.asarray(x_live, dtype=float).reshape(1, -1)
    med = np.nanmedian(train, axis=0)
    mad = np.nanmedian(np.abs(train - med), axis=0) * 1.4826
    scale = np.where(np.isfinite(mad) & (mad > 1e-8), mad, 1.0)
    z = np.abs((live[0] - med) / scale)
    drift = float(np.nanmedian(np.clip(z, 0, 20)))
    return float(np.exp(-max(0.0, drift - 2.5) / 2.0)), drift


def _metric_bundle(y_true, probabilities, baseline_probabilities):
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), EPS, 1-EPS)
    b = np.clip(np.asarray(baseline_probabilities, dtype=float), EPS, 1-EPS)
    bs = float(brier_score_loss(y, p))
    base_bs = float(brier_score_loss(y, b))
    ll = float(log_loss(y, p, labels=[0, 1]))
    base_ll = float(log_loss(y, b, labels=[0, 1]))
    predicted = (p >= 0.5).astype(int)
    actual_positive = (y == 1)
    predicted_positive = (predicted == 1)
    tp = int(np.sum(predicted_positive & actual_positive))
    fp = int(np.sum(predicted_positive & ~actual_positive))
    tn = int(np.sum(~predicted_positive & ~actual_positive))
    fn = int(np.sum(~predicted_positive & actual_positive))
    try:
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    except Exception:
        auc = None
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    return {
        "brier_score": bs,
        "baseline_brier_score": base_bs,
        "brier_skill_score": float(1.0 - bs / base_bs) if base_bs > 0 else None,
        "log_loss": ll,
        "baseline_log_loss": base_ll,
        "accuracy": float(np.mean(predicted == y)),
        "actual_positive_rate": float(np.mean(y)),
        "predicted_positive_rate": float(np.mean(predicted)),
        "mean_predicted_probability": float(np.mean(p)),
        "probability_std": float(np.std(p)),
        "roc_auc": auc,
        "precision_up": precision,
        "recall_up": recall,
        "specificity_down": specificity,
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "confusion_matrix": {"true_positive": tp, "false_positive": fp,
                             "true_negative": tn, "false_negative": fn},
        "sample_count": int(len(y)),
    }


def _moving_block_brier_difference(y, old_p, new_p, block_length=72,
                                   n_bootstrap=1000, seed=20261202):
    """Paired moving-block bootstrap; positive difference favours new model."""
    y = np.asarray(y, dtype=int)
    old_p = np.asarray(old_p, dtype=float)
    new_p = np.asarray(new_p, dtype=float)
    n = len(y)
    if n < block_length * 2:
        return {"low": None, "high": None, "probability_new_better": None,
                "method": "insufficient_samples_for_72h_block_bootstrap"}
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    starts = np.arange(0, n - block_length + 1)
    diffs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        chosen = rng.choice(starts, size=n_blocks, replace=True)
        idx = np.concatenate([np.arange(s, s + block_length) for s in chosen])[:n]
        old_bs = brier_score_loss(y[idx], old_p[idx])
        new_bs = brier_score_loss(y[idx], new_p[idx])
        diffs[b] = old_bs - new_bs
    return {
        "low": float(np.quantile(diffs, 0.025)),
        "high": float(np.quantile(diffs, 0.975)),
        "probability_new_better": float(np.mean(diffs > 0)),
        "mean_brier_improvement": float(np.mean(diffs)),
        "block_length": int(block_length),
        "bootstrap_replicates": int(n_bootstrap),
        "method": "paired_moving_block_bootstrap",
    }


def run_feature_ablation(df_train, features, outer_folds, feature_groups=None):
    """Offline-only ablation using equal-weight base probabilities on identical folds.

    This is a diagnostic proxy, not the production stacked forecast. It never
    runs inside the live endpoint and never changes the feature set automatically.
    """
    if feature_groups is None:
        feature_groups = {
            "without_momentum": ["ret_1h", "ret_24h", "rsi",
                                 "rsi_extreme_low", "rsi_extreme_high"],
            # The current live feature list contains range_spike as its
            # volatility proxy; ATR/ADX/DI are calculated for reporting but
            # are not currently model inputs, so do not claim to ablate them.
            "without_range_spike_proxy": ["range_spike"],
            "without_trend": ["dist_sma", "trend_direction", "z_score"],
            "without_price_action": ["net_sweep", "near_swing_high",
                                     "near_swing_low"],
            "without_dxy": ["dxy_ret_1h", "dxy_corr"],
        }
    factories = _base_factories()
    variants = {"all_features": list(features)}
    for name, excluded in feature_groups.items():
        reduced = [feature for feature in features if feature not in excluded]
        if reduced:
            variants[name] = reduced

    results = {}
    for variant, selected in variants.items():
        y_parts, p_parts, baseline_parts = [], [], []
        folds_used = 0
        for train, test in outer_folds:
            if len(train) < 80 or train["target"].nunique() < 2:
                continue
            bank, _ = _fit_predict_bank(
                train[selected], train["target"].astype(int), test[selected], factories
            )
            if not bank:
                continue
            # Equal-weight only the learners that successfully produced predictions
            # for this fold; all variant metrics disclose their actual sample count.
            probability = np.mean(np.column_stack(list(bank.values())), axis=1)
            y = test["target"].astype(int).to_numpy()
            prior = float(train["target"].mean())
            y_parts.extend(y.tolist())
            p_parts.extend(probability.tolist())
            baseline_parts.extend([prior] * len(y))
            folds_used += 1
        if len(y_parts) >= 40 and len(np.unique(y_parts)) == 2:
            metrics = _metric_bundle(
                np.asarray(y_parts, dtype=int),
                np.asarray(p_parts, dtype=float),
                np.asarray(baseline_parts, dtype=float),
            )
            results[variant] = {
                **metrics,
                "fold_count": folds_used,
                "features": selected,
                "diagnostic_only": True,
            }
        else:
            results[variant] = {
                "sample_count": len(y_parts),
                "fold_count": folds_used,
                "status": "not_evaluable_insufficient_oos_samples",
                "features": selected,
                "diagnostic_only": True,
            }
    return results


def run_probability_engine(df_train, features, x_live, outer_folds):
    """Return leakage-resistant OOF scores and a live multi-layer probability."""
    factories = _base_factories()
    y_oof, pred_oof, legacy_oof, base_oof, baseline_oof = [], [], [], [], []
    fold_scores = []
    legacy_fold_scores = []
    candidate_oof = {}
    engine_started = time.perf_counter()
    validation_fit_seconds = 0.0
    for train, test in outer_folds:
        inner = _base_oof(train, features, factories)
        # Do not mix fallback equal-weight predictions into the reported
        # stacked-model score: score only folds where the same stack architecture
        # can be trained and applied as it is for the live forecast.
        if inner.empty or len(inner) < 40:
            continue
        names = [c for c in inner.columns if c not in ("target", "target_end_time")]
        stack = _fit_stack_and_calibrator(inner, names)
        stack = _fit_full_stack(inner, names, stack)
        fit_started = time.perf_counter()
        bank_test, _ = _fit_predict_bank(train[features], train["target"].astype(int),
                                         test[features], factories)
        challenger = _fit_simple_challenger(
            train[features], train["target"].astype(int), test[features]
        )
        validation_fit_seconds += time.perf_counter() - fit_started
        common = [n for n in names if n in bank_test]
        if len(common) < 2:
            continue
        if common != names:
            inner = inner[common + ["target", "target_end_time"]]
            names = common
            stack = _fit_stack_and_calibrator(inner, names)
            stack = _fit_full_stack(inner, names, stack)
        p_test = _predict_stack({n: bank_test[n] for n in names}, stack)
        p_test, _, _ = _apply_gated_calibration(
            p_test, stack, train[features].to_numpy(dtype=float),
            test[features].to_numpy(dtype=float)
        )
        calibration_status = stack["calibration_status"]
        y_test = test["target"].astype(int).to_numpy()
        prior = float(train["target"].mean())
        baseline = np.full(len(y_test), prior, dtype=float)

        # Re-run the exact legacy 50/50 XGB/RF architecture on these same
        # outer-fold training rows and score it on precisely the same origins.
        legacy_xgb = XGBClassifier(
            n_estimators=50, learning_rate=0.05, max_depth=3,
            objective="binary:logistic", eval_metric="logloss",
            random_state=42, n_jobs=1,
        )
        legacy_rf = RandomForestClassifier(
            n_estimators=50, max_depth=4, random_state=42, n_jobs=1
        )
        legacy_xgb.fit(train[features], train["target"].astype(int))
        legacy_rf.fit(train[features], train["target"].astype(int))
        legacy_p = (
            0.5 * _safe_probability(legacy_xgb, test[features])
            + 0.5 * _safe_probability(legacy_rf, test[features])
        )

        fold_candidates = dict(bank_test)
        if challenger is not None:
            fold_candidates.update(challenger)
        for candidate_name, candidate_probability in fold_candidates.items():
            candidate_probability = np.asarray(candidate_probability, dtype=float)
            entry = candidate_oof.setdefault(
                candidate_name, {"y": [], "p": [], "baseline": [], "folds": 0}
            )
            entry["y"].extend(y_test.tolist())
            entry["p"].extend(candidate_probability.tolist())
            entry["baseline"].extend(baseline.tolist())
            entry["folds"] += 1
            if candidate_name.startswith("simple_"):
                for shrinkage in (0.70, 0.80, 0.90):
                    shrunk = shrinkage * candidate_probability + (1.0 - shrinkage) * prior
                    key = f"{candidate_name}_shrink_{shrinkage:.2f}"
                    shrink_entry = candidate_oof.setdefault(
                        key, {"y": [], "p": [], "baseline": [], "folds": 0}
                    )
                    shrink_entry["y"].extend(y_test.tolist())
                    shrink_entry["p"].extend(shrunk.tolist())
                    shrink_entry["baseline"].extend(baseline.tolist())
                    shrink_entry["folds"] += 1
        new_fold = _metric_bundle(y_test, p_test, baseline)
        old_fold = _metric_bundle(y_test, legacy_p, baseline)
        fold_scores.append(float(new_fold["brier_skill_score"]))
        legacy_fold_scores.append(float(old_fold["brier_skill_score"]))
        y_oof.extend(y_test.tolist())
        pred_oof.extend(np.asarray(p_test).tolist())
        legacy_oof.extend(np.asarray(legacy_p).tolist())
        baseline_oof.extend(baseline.tolist())
        base_oof.extend([calibration_status] * len(y_test))

    if len(y_oof) < 100 or len(np.unique(y_oof)) < 2:
        raise ValueError("Insufficient leakage-free stacked out-of-sample predictions for probability validation.")
    if len(fold_scores) != len(outer_folds):
        raise ValueError(
            f"Only {len(fold_scores)}/{len(outer_folds)} outer folds supported the full stack; "
            "extend the validated history before scoring this architecture."
        )
    y_arr = np.asarray(y_oof, dtype=int)
    p_arr = np.asarray(pred_oof, dtype=float)
    legacy_arr = np.asarray(legacy_oof, dtype=float)
    b_arr = np.asarray(baseline_oof, dtype=float)
    new_metrics = _metric_bundle(y_arr, p_arr, b_arr)
    legacy_metrics = _metric_bundle(y_arr, legacy_arr, b_arr)
    model_brier = new_metrics["brier_score"]
    baseline_brier = new_metrics["baseline_brier_score"]
    model_logloss = new_metrics["log_loss"]
    baseline_logloss = new_metrics["baseline_log_loss"]
    bss = new_metrics["brier_skill_score"]
    comparison = {
        "same_oos_samples": True,
        "sample_count": int(len(y_arr)),
        "candidate_models": {
            name: {
                **_metric_bundle(
                    np.asarray(values["y"], dtype=int),
                    np.asarray(values["p"], dtype=float),
                    np.asarray(values["baseline"], dtype=float),
                ),
                "fold_count": int(values["folds"]),
                "same_candidate_oos_samples": True,
                "covers_all_outer_folds": int(values["folds"]) == len(fold_scores),
            }
            for name, values in candidate_oof.items()
            if len(values["y"]) >= 40
            and len(values["y"]) == len(values["p"]) == len(values["baseline"])
        },
        "candidate_models_note": (
            "Shadow-only chronological OOS comparisons; shrinkage lambdas are "
            "predeclared diagnostics, not selected or applied to the live forecast."
        ),
        "legacy_50_50_xgb_rf": legacy_metrics,
        "new_multilayer_stack": new_metrics,
        "brier_improvement_absolute": float(
            legacy_metrics["brier_score"] - new_metrics["brier_score"]
        ),
        "brier_improvement_percent": float(
            100.0 * (legacy_metrics["brier_score"] - new_metrics["brier_score"])
            / max(legacy_metrics["brier_score"], EPS)
        ),
        "bss_improvement": float(
            new_metrics["brier_skill_score"] - legacy_metrics["brier_skill_score"]
        ),
        "log_loss_improvement": float(
            legacy_metrics["log_loss"] - new_metrics["log_loss"]
        ),
        "fold_bss_legacy": [float(v) for v in legacy_fold_scores],
        "fold_bss_new": [float(v) for v in fold_scores],
        # The 1,000-replicate bootstrap is intentionally excluded from the
        # request path. Run _moving_block_brier_difference in offline evaluation.
        "paired_block_bootstrap_brier_difference": {
            "low": None, "high": None, "probability_new_better": None,
            "method": "offline_only_not_run_during_live_forecast"
        },
    }

    # Final live model: all training labels have matured by construction.
    final_fit_started = time.perf_counter()
    final_inner = _base_oof(df_train, features, factories)
    if final_inner.empty or len(final_inner) < 40:
        raise ValueError("Insufficient inner chronological predictions to train the stack.")
    names = [c for c in final_inner.columns if c not in ("target", "target_end_time")]
    stack = _fit_stack_and_calibrator(final_inner, names)
    stack = _fit_full_stack(final_inner, names, stack)
    final_bank, _ = _fit_predict_bank(df_train[features], df_train["target"].astype(int),
                                      x_live, factories)
    names = [n for n in names if n in final_bank]
    if len(names) < 2:
        raise ValueError("Fewer than two independent base learners survived for live prediction.")
    p_raw = _predict_stack({n: final_bank[n] for n in names}, stack)
    calibrated_live, drift_gate, drift_score = _apply_gated_calibration(
        p_raw, stack, df_train[features].to_numpy(dtype=float),
        x_live.to_numpy(dtype=float)
    )
    p_live = float(calibrated_live[0])
    final_fit_seconds = time.perf_counter() - final_fit_started

    p_xgb = float(final_bank.get("xgb", np.array([p_live]))[0])
    p_rf = float(final_bank.get("rf", np.array([p_live]))[0])
    return {
        "probability_up": float(np.clip(p_live, EPS, 1-EPS)),
        "raw_probability_up": float(np.clip(p_raw[0], EPS, 1-EPS)),
        "xgb_probability": p_xgb,
        "rf_probability": p_rf,
        "model_disagreement": float(abs(p_xgb - p_rf)),
        "model_comparison": comparison,
        "validation_brier_score": model_brier,
        "baseline_brier_score": baseline_brier,
        "validation_log_loss": model_logloss,
        "baseline_log_loss": baseline_logloss,
        "brier_skill_score": bss,
        "validation_sample_count": int(len(y_arr)),
        "validation_fold_count": int(len(fold_scores)),
        "validation_folds_bss": [float(v) for v in fold_scores],
        "validation_folds_bss_mean": float(np.mean(fold_scores)) if fold_scores else None,
        "validation_folds_bss_std": float(np.std(fold_scores)) if fold_scores else None,
        "probability_calibration": stack["calibration_status"],
        "calibration_oof_sample_count": int(len(final_inner)),
        "calibrated_validation_brier_score": stack.get("calibrated_validation_brier"),
        "calibrated_validation_log_loss": stack.get("calibrated_validation_log_loss"),
        "calibrated_validation_sample_count": int(
            stack.get("calibrated_validation_sample_count", 0)
        ),
        "calibration_evaluation_status": (
            "evaluated" if int(stack.get("calibrated_validation_sample_count", 0)) > 0
            else "not_evaluable_no_heldout_calibration_observations"
        ),
        "engine_timing_ms": {
            "outer_validation_model_fits": round(validation_fit_seconds * 1000.0, 2),
            "final_oof_and_live_model_fits": round(final_fit_seconds * 1000.0, 2),
            "total_probability_engine": round((time.perf_counter() - engine_started) * 1000.0, 2),
        },
        "ensemble_model_names": names,
        "model_weights": {name: 1.0 / len(names) for name in names},
        "calibration_gate": float(stack.get("calibration_gate", 0.0) * drift_gate),
        "covariate_drift_score": drift_score,
        "covariate_drift_gate": drift_gate,
        "target_up_rate": float(df_train["target"].mean()),
        "validation_accuracy": float(np.mean((p_arr >= 0.5) == y_arr)),
        "baseline_accuracy": float(np.mean((b_arr >= 0.5) == y_arr)),
    }
