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
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from distribution_forecast import (
    fit_predict_quantiles, evaluate_quantiles, assess_distribution_quality,
    probability_up_from_quantiles,
)
from probability_diagnostics import probability_reliability_diagnostics

logger = logging.getLogger(__name__)
EPS = 1e-6


def _safe_probability(model, X):
    p = np.asarray(model.predict_proba(X), dtype=float)
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        return np.zeros(len(X), dtype=float)
    return np.clip(p[:, classes.index(1)], EPS, 1.0 - EPS)


def _base_factories(base_class_weight="balanced"):
    """Build the base learner bank with an explicit class-weight challenger."""
    factories = {
        "xgb": lambda: XGBClassifier(
            n_estimators=40, max_depth=2, learning_rate=0.035,
            min_child_weight=4, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=4.0, reg_alpha=0.15, objective="binary:logistic",
            eval_metric="logloss", random_state=42, n_jobs=1,
        ),
        "rf": lambda: RandomForestClassifier(
            n_estimators=55, max_depth=4, min_samples_leaf=5,
            max_features="sqrt", class_weight=("balanced_subsample" if base_class_weight == "balanced" else base_class_weight),
            random_state=42, n_jobs=1,
        ),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=55, max_depth=5, min_samples_leaf=5,
            max_features="sqrt", class_weight=base_class_weight,
            random_state=43, n_jobs=1,
        ),
        "hist_gradient": lambda: HistGradientBoostingClassifier(
            max_iter=45, learning_rate=0.04, max_leaf_nodes=7,
            l2_regularization=4.0, min_samples_leaf=15, random_state=44,
        ),
        "logistic": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.15, class_weight=base_class_weight,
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
        model_started = time.perf_counter()
        try:
            model = factory()
            if not hasattr(model, "named_steps"):
                model = make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                    model,
                )
            model.fit(X_train, y_train)
            predictions[name] = _safe_probability(model, X_test)
            fitted[name] = model
            logger.info(
                "Short-term base learner=%s fit_predict_seconds=%.3f train_rows=%d test_rows=%d",
                name, time.perf_counter() - model_started, len(X_train), len(X_test),
            )
        except Exception as exc:
            # A challenger may fail due to optional runtime/compute constraints.
            # The remaining validated candidates continue independently.
            logger.warning(
                "Probability candidate %s skipped after %.3fs: %s",
                name, time.perf_counter() - model_started, exc,
            )
    return predictions, fitted


def _fit_magnitude_decomposition(train, features):
    """Fit separate conditional move-size models for up and down outcomes."""
    target = train["target_log_return"].to_numpy(dtype=float)
    if not np.isfinite(target).all():
        raise ValueError("Magnitude training targets must be finite and matured.")
    models = {}
    diagnostics = {}
    for label, mask in (("up", target > 0), ("down", target <= 0)):
        y_pips = np.abs(target[mask]) * 10000.0
        if len(y_pips) == 0:
            # If a fold contains no observations for one sign, use the
            # unconditional training median and expose that limitation.
            y_pips = np.abs(target) * 10000.0
            mode = "unconditional_median_fallback_no_direction_samples"
        else:
            mode = "hist_gradient_boosting" if len(y_pips) >= 40 else "conditional_median_fallback"
        # Log-pip target stabilizes the heavy right tail of FX move sizes.
        transformed = np.log1p(y_pips)
        if mode == "hist_gradient_boosting":
            model = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                HistGradientBoostingRegressor(
                    max_iter=80, learning_rate=0.035, max_leaf_nodes=5,
                    l2_regularization=5.0, min_samples_leaf=20, random_state=46,
                ),
            )
            try:
                model.fit(train.loc[mask, features], transformed)
            except Exception as exc:
                # Explicit, measured conditional-median fallback; never substitute
                # an artificial zero or pretend the nonlinear model succeeded.
                model = float(np.median(y_pips))
                mode = "conditional_median_fallback"
                logger.warning("%s magnitude learner failed; using conditional median: %s", label, exc)
        else:
            model = float(np.median(y_pips))
        models[label] = model
        diagnostics[label] = {"status": mode, "training_samples": int(mask.sum())}
    return models, diagnostics


def _predict_magnitude_decomposition(models, X):
    predictions = {}
    for label in ("up", "down"):
        model = models[label]
        if isinstance(model, (float, int)):
            pips = np.full(len(X), float(model))
        else:
            pips = np.expm1(model.predict(X))
        predictions[label] = np.maximum(pips, 0.0) / 10000.0
    return predictions["up"], predictions["down"]


def _target_class_counts(values):
    counts = pd.Series(values).value_counts(dropna=False).sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def _minimum_class_support():
    """Return the configured minimum observations required for each target class."""
    raw = os.getenv("PROBABILITY_MIN_CLASS_SUPPORT", "5").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("PROBABILITY_MIN_CLASS_SUPPORT must be a positive integer.")
    if value < 1:
        raise ValueError("PROBABILITY_MIN_CLASS_SUPPORT must be a positive integer.")
    return value


def _class_support(values, minimum=None):
    """Return binary class counts and whether both meet the shared support gate."""
    minimum = _minimum_class_support() if minimum is None else int(minimum)
    arr = np.asarray(values, dtype=int)
    counts = {str(label): int(np.sum(arr == label)) for label in (0, 1)}
    return counts, bool(min(counts.values()) >= minimum)


def _smoothed_prior_fallback(y, reason, minimum, class_counts=None):
    """Build a labelled prevalence fallback; it is not a learned directional edge."""
    values = np.asarray(y, dtype=int)
    counts = class_counts or {str(label): int(np.sum(values == label)) for label in (0, 1)}
    prior = float((int(np.sum(values)) + 1.0) / (len(values) + 2.0))
    return {
        "mode": "constant_prior_fallback",
        "prior_probability": prior,
        "l2": None,
        "l3": None,
        "calibrator": None,
        "calibration_gate": 0.0,
        "calibration_status": (
            "single_class_inner_oof_prevalence_fallback"
            if reason == "single_class_inner_oof"
            else "minority_class_support_prevalence_fallback"
        ),
        "fallback_reason": reason,
        "fallback_sample_count": int(len(values)),
        "fallback_class_counts": counts,
        "minimum_class_support": int(minimum),
    }


def _expanding_purged_folds(frame, n_folds=2, min_train=100, min_test=40,
                            diagnostics=None, min_class_support=None):
    """Build expanding folds and retain explicit reasons for every excluded split."""
    minimum_support = (_minimum_class_support() if min_class_support is None
                       else int(min_class_support))
    if minimum_support < 1:
        raise ValueError("min_class_support must be a positive integer.")
    n = len(frame)
    if n < min_train + min_test:
        if diagnostics is not None:
            diagnostics.append({
                "status": "skipped",
                "reason": "insufficient_frame_rows",
                "frame_rows": int(n),
                "minimum_required_rows": int(min_train + min_test),
            })
        return []
    count = min(n_folds, max(1, (n - min_train) // min_test))
    block = (n - min_train) // count
    result = []
    for i in range(count):
        start = min_train + i * block
        end = n if i == count - 1 else start + block
        test = frame.iloc[start:end].copy()
        if len(test) < min_test:
            if diagnostics is not None:
                diagnostics.append({
                    "fold": int(i + 1), "status": "skipped",
                    "reason": "test_block_below_minimum",
                    "test_rows": int(len(test)),
                })
            continue
        train = frame.iloc[:start].copy()
        if "target_end_time" in train:
            train = train[train["target_end_time"] < test.index[0]]
        class_counts = _target_class_counts(train["target"])
        if len(train) < min_train:
            if diagnostics is not None:
                diagnostics.append({
                    "fold": int(i + 1), "status": "skipped",
                    "reason": "purged_train_below_minimum",
                    "train_rows_after_purge": int(len(train)),
                    "minimum_train_rows": int(min_train),
                    "train_class_counts": class_counts,
                })
            continue
        support_counts, support_ok = _class_support(
            train["target"], minimum=minimum_support
        )
        if not support_ok:
            if diagnostics is not None:
                diagnostics.append({
                    "fold": int(i + 1), "status": "skipped",
                    "reason": ("single_class_after_purge"
                               if train["target"].nunique() < 2
                               else "class_support_below_minimum"),
                    "train_rows_after_purge": int(len(train)),
                    "train_class_counts": support_counts,
                    "minimum_class_support": int(minimum_support),
                    "test_rows": int(len(test)),
                })
            continue
        if diagnostics is not None:
            diagnostics.append({
                "fold": int(i + 1), "status": "eligible",
                "train_rows_after_purge": int(len(train)),
                "train_class_counts": support_counts,
                "minimum_class_support": int(minimum_support),
                "test_rows": int(len(test)),
            })
        result.append((train, test))
    return result


def _base_oof(frame, features, factories):
    """Create past-only base predictions and retain diagnostics for purged inner folds."""
    pieces = []
    fold_builder_diagnostics = []
    inner_folds = _expanding_purged_folds(
        frame, n_folds=3, min_train=100, min_test=25,
        diagnostics=fold_builder_diagnostics,
    )
    learner_diagnostics = []
    for fold_number, (train, test) in enumerate(inner_folds, start=1):
        bank, _ = _fit_predict_bank(train[features], train["target"].astype(int),
                                    test[features], factories)
        if len(bank) < 2:
            learner_diagnostics.append({
                "fold": int(fold_number), "status": "skipped",
                "reason": "fewer_than_two_base_learners",
                "train_rows": int(len(train)), "test_rows": int(len(test)),
                "learner_names": list(bank),
            })
            continue
        block = pd.DataFrame(bank, index=test.index)
        block["target"] = test["target"].astype(int)
        block["target_end_time"] = test.get("target_end_time")
        pieces.append(block)
        learner_diagnostics.append({
            "fold": int(fold_number), "status": "eligible",
            "train_rows": int(len(train)), "test_rows": int(len(test)),
            "learner_names": list(bank),
            "train_class_counts": _target_class_counts(train["target"]),
        })
    if not pieces:
        out = pd.DataFrame()
    else:
        out = pd.concat(pieces).sort_index()
        out = out.loc[~out.index.duplicated(keep="last")].dropna()
    out.attrs["fold_builder_diagnostics"] = fold_builder_diagnostics
    out.attrs["learner_diagnostics"] = learner_diagnostics
    return out


def _validation_coverage(evaluated_count, expected_count):
    evaluated = int(evaluated_count)
    expected = int(expected_count)
    complete = expected > 0 and evaluated == expected
    return {
        "complete": bool(complete),
        "status": "complete" if complete else "partial",
        "evaluated_fold_count": evaluated,
        "expected_fold_count": expected,
    }


def _meta_matrix(base_frame, names):
    return base_frame[names].to_numpy(dtype=float)


def _crossfit_meta(base_frame, names, meta_class_weight="balanced",
                   min_class_support=None, diagnostics=None):
    """Cross-fit level-2 learners with target-window purging at every boundary.

    meta_class_weight may be None for a natural-prior probability challenger;
    weighted classification scores are not assumed to be calibrated probabilities.
    """
    minimum_support = (_minimum_class_support() if min_class_support is None
                       else int(min_class_support))
    if minimum_support < 1:
        raise ValueError("min_class_support must be a positive integer.")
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
        if len(train_idx) < 50:
            if diagnostics is not None:
                diagnostics.append({
                    "status": "skipped", "reason": "meta_train_below_minimum",
                    "train_rows": int(len(train_idx)),
                    "minimum_train_rows": 50,
                })
            continue
        train_counts, train_support_ok = _class_support(
            y[train_idx], minimum=minimum_support
        )
        if not train_support_ok:
            if diagnostics is not None:
                diagnostics.append({
                    "status": "skipped",
                    "reason": ("meta_single_class_after_purge"
                               if len(np.unique(y[train_idx])) < 2
                               else "meta_class_support_below_minimum"),
                    "train_rows": int(len(train_idx)),
                    "train_class_counts": train_counts,
                    "minimum_class_support": int(minimum_support),
                })
            continue
        linear = LogisticRegression(C=0.12, max_iter=1000, class_weight=meta_class_weight)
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
        if diagnostics is not None:
            diagnostics.append({
                "status": "eligible",
                "train_rows": int(len(train_idx)),
                "train_class_counts": train_counts,
                "minimum_class_support": int(minimum_support),
                "validation_rows": int(right - left),
            })
    target_counts, target_support_ok = _class_support(
        targets, minimum=minimum_support
    )
    if len(targets) < 40 or not target_support_ok:
        if diagnostics is not None:
            diagnostics.append({
                "status": "skipped",
                "reason": ("meta_oof_single_class"
                           if len(set(targets)) < 2
                           else "meta_oof_class_support_below_minimum"),
                "meta_oof_rows": int(len(targets)),
                "meta_oof_class_counts": target_counts,
                "minimum_class_support": int(minimum_support),
            })
        return None, None, None, None
    return (np.asarray(rows, dtype=float), np.asarray(targets, dtype=int),
            pd.DatetimeIndex(times), pd.DatetimeIndex(ends))

def _fit_stack_and_calibrator(base_oof, names, meta_class_weight="balanced"):
    """Fit L2/L3 stackers and a past-only, gated residual probability map."""
    X = _meta_matrix(base_oof, names)
    y = base_oof["target"].to_numpy(dtype=int)
    minimum_support = _minimum_class_support()
    base_counts, base_support_ok = _class_support(y, minimum=minimum_support)
    if not base_support_ok:
        reason = ("single_class_inner_oof" if len(np.unique(y)) < 2
                  else "inner_oof_class_support_below_minimum")
        logger.warning(
            "Using smoothed prevalence fallback reason=%s rows=%d class_counts=%s minimum_class_support=%d",
            reason, len(y), base_counts, minimum_support,
        )
        return _smoothed_prior_fallback(
            y, reason=reason, minimum=minimum_support, class_counts=base_counts
        )

    meta_diagnostics = []
    crossfit_l2, crossfit_y, crossfit_times, crossfit_ends = _crossfit_meta(
        base_oof, names, meta_class_weight=meta_class_weight,
        min_class_support=minimum_support, diagnostics=meta_diagnostics,
    )
    if crossfit_l2 is None:
        # Both classes meet the shared support gate in the eligible outer-training
        # OOF sample, so a regularized single-layer fallback is statistically
        # defined even when nested meta cross-fitting lacks sufficient history.
        l2 = LogisticRegression(C=0.12, max_iter=1000, class_weight=meta_class_weight)
        l2.fit(X, y)
        return {"mode": "single_layer_fallback", "l2": l2, "l3": None,
                "calibrator": None, "calibration_gate": 0.0,
                "calibration_status": "insufficient_crossfit_history",
                "minimum_class_support": int(minimum_support),
                "training_class_counts": base_counts,
                "meta_crossfit_diagnostics": meta_diagnostics}

    l3 = LogisticRegression(C=0.2, max_iter=1000, class_weight=meta_class_weight)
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
                and _class_support(crossfit_y[first_idx], minimum_support)[1]
                and _class_support(crossfit_y[middle_idx], minimum_support)[1]
                and _class_support(crossfit_y[holdout_idx], minimum_support)[1]):
            l3_pre = LogisticRegression(C=0.2, max_iter=1000, class_weight=meta_class_weight)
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
            "calibrated_validation_sample_count": cal_sample_count,
            "minimum_class_support": int(minimum_support),
            "training_class_counts": base_counts,
            "meta_crossfit_diagnostics": meta_diagnostics}


def _stack_predict(bank, stack):
    names = list(bank)
    matrix = np.column_stack([bank[name] for name in names])
    if stack["mode"] == "constant_prior_fallback":
        return np.full(matrix.shape[0], float(stack["prior_probability"]), dtype=float)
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


def _fit_full_stack(base_oof, names, stack, meta_class_weight="balanced"):
    X = _meta_matrix(base_oof, names)
    y = base_oof["target"].to_numpy(dtype=int)
    if stack["mode"] in ("constant_prior_fallback", "single_layer_fallback"):
        return stack
    linear = LogisticRegression(C=0.12, max_iter=1000, class_weight=meta_class_weight)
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
    if stack["mode"] == "constant_prior_fallback":
        return np.full(X.shape[0], float(stack["prior_probability"]), dtype=float)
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


def _simple_vote_fallback_is_eligible(stack_mode, simple_metrics, simple_fold_scores):
    """Allow a soft-vote fallback only with repeatable OOS improvement."""
    fold_scores = np.asarray(simple_fold_scores, dtype=float)
    fold_win_rate = float(np.mean(fold_scores > 0.0)) if fold_scores.size else 0.0
    return bool(
        stack_mode == "constant_prior_fallback"
        and simple_metrics.get("brier_skill_score") is not None
        and simple_metrics["brier_skill_score"] > 0.0
        and simple_metrics.get("log_loss") is not None
        and simple_metrics.get("baseline_log_loss") is not None
        and simple_metrics["log_loss"] < simple_metrics["baseline_log_loss"]
        and fold_win_rate >= 0.80
    )


def _metric_bundle(y_true, probabilities, baseline_probabilities, n_bins=10):
    """Return proper scores and diagnostics without fabricating unevaluable zeros."""
    y_raw = np.asarray(y_true, dtype=float).reshape(-1)
    p_raw = np.asarray(probabilities, dtype=float).reshape(-1)
    b_raw = np.asarray(baseline_probabilities, dtype=float).reshape(-1)
    if not (len(y_raw) == len(p_raw) == len(b_raw)):
        raise ValueError("Metric inputs must have identical lengths.")
    empty = {
        "status": "not_evaluable", "reason": "no_validation_observations",
        "sample_count": 0, "excluded_count": 0, "brier_score": None,
        "baseline_brier_score": None, "brier_skill_score": None,
        "log_loss": None, "baseline_log_loss": None, "accuracy": None,
        "precision": None, "recall": None, "roc_auc": None,
        "actual_up_rate": None, "predicted_up_rate": None,
        "mean_predicted_probability": None, "predicted_probability_std": None,
        "calibration_gap": None, "confusion_matrix": None, "calibration_bins": [],
    }
    if len(y_raw) == 0:
        return empty
    valid = np.isfinite(y_raw) & np.isfinite(p_raw) & np.isfinite(b_raw)
    excluded = int(len(y_raw) - valid.sum())
    if not valid.any():
        result = dict(empty)
        result["reason"] = "no_finite_aligned_observations"
        result["excluded_count"] = excluded
        return result
    y_float = y_raw[valid]
    if not np.isin(y_float, [0.0, 1.0]).all():
        raise ValueError("Binary evaluation labels must contain only 0 and 1.")
    y = y_float.astype(int)
    p = np.clip(p_raw[valid], EPS, 1.0 - EPS)
    b = np.clip(b_raw[valid], EPS, 1.0 - EPS)
    bs = float(brier_score_loss(y, p))
    base_bs = float(brier_score_loss(y, b))
    ll = float(log_loss(y, p, labels=[0, 1]))
    base_ll = float(log_loss(y, b, labels=[0, 1]))
    predicted = (p >= 0.5).astype(int)
    tn = int(np.sum((y == 0) & (predicted == 0)))
    fp = int(np.sum((y == 0) & (predicted == 1)))
    fn = int(np.sum((y == 1) & (predicted == 0)))
    tp = int(np.sum((y == 1) & (predicted == 1)))
    actual_rate, mean_p = float(np.mean(y)), float(np.mean(p))
    bins = []
    edges = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    for i in range(len(edges) - 1):
        lower, upper = float(edges[i]), float(edges[i + 1])
        mask = (p >= lower) & ((p <= upper) if i == len(edges) - 2 else (p < upper))
        if mask.any():
            bins.append({
                "lower": lower, "upper": upper, "count": int(mask.sum()),
                "mean_predicted_probability": float(np.mean(p[mask])),
                "observed_up_rate": float(np.mean(y[mask])),
            })
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None
    return {
        "status": "evaluated", "reason": None, "sample_count": int(len(y)),
        "excluded_count": excluded, "brier_score": bs,
        "baseline_brier_score": base_bs,
        "brier_skill_score": float(1.0 - bs / base_bs) if base_bs > 0 else None,
        "log_loss": ll, "baseline_log_loss": base_ll,
        "accuracy": float(np.mean(predicted == y)),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "roc_auc": auc, "actual_up_rate": actual_rate,
        "predicted_up_rate": float(np.mean(predicted)),
        "mean_predicted_probability": mean_p,
        "predicted_probability_std": float(np.std(p)),
        "calibration_gap": float(mean_p - actual_rate),
        "confusion_matrix": {
            "true_negative": tn, "false_positive": fp,
            "false_negative": fn, "true_positive": tp,
        },
        "calibration_bins": bins,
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

    # Draw the same moving-block bootstrap samples in one deterministic batch.
    # Vectorized squared-error means are algebraically identical to Brier scores,
    # while avoiding thousands of Python/sklearn calls per forecast request.
    chosen = rng.choice(starts, size=(n_bootstrap, n_blocks), replace=True)
    offsets = np.arange(block_length, dtype=int)
    indices = (chosen[:, :, None] + offsets[None, None, :]).reshape(
        n_bootstrap, n_blocks * block_length
    )[:, :n]
    actual = y[indices]
    old_errors = np.square(actual - old_p[indices])
    new_errors = np.square(actual - new_p[indices])
    diffs = np.mean(old_errors - new_errors, axis=1)
    return {
        "low": float(np.quantile(diffs, 0.025)),
        "high": float(np.quantile(diffs, 0.975)),
        "probability_new_better": float(np.mean(diffs > 0)),
        "mean_brier_improvement": float(np.mean(diffs)),
        "block_length": int(block_length),
        "bootstrap_replicates": int(n_bootstrap),
        "method": "paired_moving_block_bootstrap",
    }


def run_probability_engine(
    df_train, features, x_live, outer_folds, include_validation_predictions=False,
    meta_class_weight="balanced",
    base_class_weight="balanced",
):
    """Return leakage-resistant OOF scores and a live multi-layer probability.

    Research scripts may request the aligned OOF arrays for paired evaluation.
    They are omitted from the ordinary live API calculation.
    """
    factories = _base_factories(base_class_weight=base_class_weight)
    y_oof, pred_oof, legacy_oof, simple_oof, base_oof, baseline_oof = [], [], [], [], [], []
    validation_fold_ids = []
    magnitude_actual, magnitude_predicted, magnitude_baseline = [], [], []
    signed_return_actual, signed_return_predicted, signed_return_baseline = [], [], []
    magnitude_model_diagnostics = []
    distribution_actual = []
    distribution_forecasts = {str(q): [] for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    distribution_baselines = {str(q): [] for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    distribution_fold_diagnostics = []
    fold_scores = []
    legacy_fold_scores = []
    simple_fold_scores = []
    fold_estimator_modes = []
    fold_learner_sets = []
    fold_diagnostics = []
    base_live_probs = {}
    calibration_holdout_scores = []
    engine_started = time.perf_counter()
    for fold_number, (train, test) in enumerate(outer_folds, start=1):
        fold_started = time.perf_counter()
        inner = _base_oof(train, features, factories)
        inner_fold_builder_diagnostics = inner.attrs.get("fold_builder_diagnostics", [])
        inner_learner_diagnostics = inner.attrs.get("learner_diagnostics", [])
        inner_oof_rows = int(len(inner))
        logger.info(
            "Short-term probability stage outer_fold=%d inner_oof_seconds=%.3f "
            "train_rows=%d inner_oof_rows=%d inner_eligible_folds=%d",
            fold_number, time.perf_counter() - fold_started, len(train),
            inner_oof_rows, sum(1 for item in inner_learner_diagnostics
                               if item.get("status") == "eligible"),
        )
        fold_context = {
            "fold": int(fold_number),
            "outer_train_rows": int(len(train)),
            "outer_test_rows": int(len(test)),
            "outer_train_class_counts": _target_class_counts(train["target"]),
            "outer_test_class_counts": _target_class_counts(test["target"]),
            "inner_oof_rows": inner_oof_rows,
            "inner_fold_builder_diagnostics": inner_fold_builder_diagnostics,
            "inner_learner_diagnostics": inner_learner_diagnostics,
        }
        # Do not mix prevalence fallbacks into the stacked-model score. A
        # fold with insufficient inner OOF evidence remains explicitly unscored.
        if inner.empty or inner_oof_rows < 40:
            fold_diagnostics.append({
                **fold_context, "status": "skipped",
                "reason": "inner_oof_empty" if inner.empty else "inner_oof_below_40",
            })
            logger.warning(
                "Skipping outer fold %d: reason=%s inner_oof_rows=%d inner_fold_diagnostics=%s",
                fold_number, fold_diagnostics[-1]["reason"], inner_oof_rows,
                inner_fold_builder_diagnostics,
            )
            continue
        names = [c for c in inner.columns if c not in ("target", "target_end_time")]
        stack = _fit_stack_and_calibrator(inner, names, meta_class_weight=meta_class_weight)
        stack = _fit_full_stack(inner, names, stack, meta_class_weight=meta_class_weight)
        bank_test, _ = _fit_predict_bank(train[features], train["target"].astype(int),
                                         test[features], factories)
        common = [n for n in names if n in bank_test]
        if len(common) < 2:
            fold_diagnostics.append({
                **fold_context, "status": "skipped",
                "reason": "fewer_than_two_common_base_learners",
                "inner_learner_names": list(names),
                "outer_learner_names": list(bank_test),
            })
            logger.warning(
                "Skipping outer fold %d: fewer than two common base learners; inner=%s outer=%s",
                fold_number, names, list(bank_test),
            )
            continue
        if common != names:
            inner = inner[common + ["target", "target_end_time"]]
            names = common
            stack = _fit_stack_and_calibrator(inner, names, meta_class_weight=meta_class_weight)
            stack = _fit_full_stack(inner, names, stack, meta_class_weight=meta_class_weight)
        p_test = _predict_stack({n: bank_test[n] for n in names}, stack)
        # Equal-weight soft voting is retained as a transparent challenger to
        # the deeper stack. It is evaluated on exactly the same outer-fold rows.
        simple_p_test = np.mean(
            np.column_stack([bank_test[name] for name in names]), axis=1
        )
        p_test, _, _ = _apply_gated_calibration(
            p_test, stack, train[features].to_numpy(dtype=float),
            test[features].to_numpy(dtype=float)
        )
        fold_estimator_modes.append(stack["mode"])
        fold_learner_sets.append(tuple(names))
        fold_diagnostics.append({
            **fold_context, "status": "evaluated", "reason": None,
            "inner_learner_names": list(names),
            "outer_learner_names": list(bank_test),
            "estimator_mode": stack["mode"],
            "validation_samples": int(len(test)),
        })
        calibration_status = stack["calibration_status"]
        y_test = test["target"].astype(int).to_numpy()
        # Separate sign classification from absolute move-size regression.
        # Both use the same purged outer-fold origins and training information.
        if "target_log_return" not in train or "target_log_return" not in test:
            raise ValueError("Sign-magnitude decomposition requires target_log_return.")
        mag_test_signed = test["target_log_return"].to_numpy(dtype=float)
        if not np.isfinite(mag_test_signed).all():
            raise ValueError("Magnitude validation targets contain non-finite values.")
        try:
            distribution_fit = fit_predict_quantiles(train, features, test[features])
            distribution_actual.extend(mag_test_signed.tolist())
            for quantile_key in distribution_forecasts:
                distribution_forecasts[quantile_key].extend(
                    distribution_fit["quantiles"][quantile_key].tolist()
                )
                distribution_baselines[quantile_key].extend(
                    [distribution_fit["baseline"][quantile_key]] * len(mag_test_signed)
                )
            distribution_fold_diagnostics.append({
                "fold": int(fold_number), "status": "evaluated",
                "training_samples": distribution_fit["training_samples"],
                "validation_samples": int(len(mag_test_signed)),
            })
        except Exception as distribution_exc:
            distribution_fold_diagnostics.append({
                "fold": int(fold_number), "status": "unavailable",
                "reason": str(distribution_exc)[:180],
            })
            logger.warning("Quantile distribution challenger skipped for fold %d: %s",
                           fold_number, distribution_exc)
        magnitude_models, magnitude_diagnostics = _fit_magnitude_decomposition(train, features)
        up_mag, down_mag = _predict_magnitude_decomposition(magnitude_models, test[features])
        p_for_magnitude = np.asarray(p_test, dtype=float)
        expected_abs = p_for_magnitude * up_mag + (1.0-p_for_magnitude) * down_mag
        expected_signed = p_for_magnitude * up_mag - (1.0-p_for_magnitude) * down_mag
        abs_actual = np.abs(mag_test_signed)
        magnitude_actual.extend(abs_actual.tolist())
        magnitude_predicted.extend(expected_abs.tolist())
        magnitude_baseline.extend([float(np.median(np.abs(train["target_log_return"]))) ] * len(abs_actual))
        signed_return_actual.extend(mag_test_signed.tolist())
        signed_return_predicted.extend(expected_signed.tolist())
        signed_return_baseline.extend([float(train["target_log_return"].mean())] * len(mag_test_signed))
        magnitude_model_diagnostics.append(magnitude_diagnostics)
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

        new_fold = _metric_bundle(y_test, p_test, baseline)
        old_fold = _metric_bundle(y_test, legacy_p, baseline)
        simple_fold = _metric_bundle(y_test, simple_p_test, baseline)
        fold_scores.append(float(new_fold["brier_skill_score"]))
        legacy_fold_scores.append(float(old_fold["brier_skill_score"]))
        simple_fold_scores.append(float(simple_fold["brier_skill_score"]))
        y_oof.extend(y_test.tolist())
        pred_oof.extend(np.asarray(p_test).tolist())
        validation_fold_ids.extend([int(fold_number)] * len(y_test))
        legacy_oof.extend(np.asarray(legacy_p).tolist())
        simple_oof.extend(np.asarray(simple_p_test).tolist())
        baseline_oof.extend(baseline.tolist())
        base_oof.extend([calibration_status] * len(y_test))

    if len(y_oof) < 100 or len(np.unique(y_oof)) < 2:
        raise ValueError(
            "Insufficient leakage-free stacked out-of-sample predictions: "
            f"{len(y_oof)} rows across {len(fold_scores)}/{len(outer_folds)} eligible outer folds."
        )
    if len(fold_scores) < 2:
        skipped = [item for item in fold_diagnostics if item.get("status") == "skipped"]
        raise ValueError(
            "Fewer than two outer folds produced eligible stacked predictions; "
            f"eligible={len(fold_scores)}/{len(outer_folds)}; skipped={skipped[:3]}"
        )
    coverage = _validation_coverage(len(fold_scores), len(outer_folds))
    validation_complete = coverage["complete"]
    y_arr = np.asarray(y_oof, dtype=int)
    p_arr = np.asarray(pred_oof, dtype=float)
    legacy_arr = np.asarray(legacy_oof, dtype=float)
    simple_arr = np.asarray(simple_oof, dtype=float)
    b_arr = np.asarray(baseline_oof, dtype=float)
    new_metrics = _metric_bundle(y_arr, p_arr, b_arr)
    legacy_metrics = _metric_bundle(y_arr, legacy_arr, b_arr)
    simple_metrics = _metric_bundle(y_arr, simple_arr, b_arr)
    probability_reliability = probability_reliability_diagnostics(
        y_arr, p_arr, block_length=72, n_bootstrap=400
    )
    model_brier = new_metrics["brier_score"]
    baseline_brier = new_metrics["baseline_brier_score"]
    model_logloss = new_metrics["log_loss"]
    baseline_logloss = new_metrics["baseline_log_loss"]
    bss = new_metrics["brier_skill_score"]
    comparison = {
        "same_oos_samples": True,
        "sample_count": int(len(y_arr)),
        "validation_complete": bool(validation_complete),
        "validation_status": coverage["status"],
        "validation_expected_fold_count": coverage["expected_fold_count"],
        "validation_fold_count": coverage["evaluated_fold_count"],
        "validation_fold_diagnostics": fold_diagnostics,
        "legacy_50_50_xgb_rf": legacy_metrics,
        "simple_equal_weight_soft_vote": simple_metrics,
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
        "fold_bss_simple_soft_vote": [float(v) for v in simple_fold_scores],
        "fold_bss_new": [float(v) for v in fold_scores],
        "paired_block_bootstrap_brier_difference": _moving_block_brier_difference(
            y_arr, legacy_arr, p_arr, block_length=72, n_bootstrap=1000
        ),
    }

    distribution_validation = evaluate_quantiles(
        distribution_actual,
        {key: np.asarray(value, dtype=float) for key, value in distribution_forecasts.items()},
        {key: np.asarray(value, dtype=float) for key, value in distribution_baselines.items()},
    ) if distribution_actual else {"status": "not_evaluable", "sample_count": 0}
    distribution_validation["fold_diagnostics"] = distribution_fold_diagnostics
    distribution_quality = assess_distribution_quality(distribution_validation)
    comparison["return_distribution_challenger"] = distribution_validation

    # Final live model: all training labels have matured by construction.
    final_oof_started = time.perf_counter()
    final_inner = _base_oof(df_train, features, factories)
    logger.info(
        "Short-term probability stage final_inner_oof_seconds=%.3f rows=%d",
        time.perf_counter() - final_oof_started, len(df_train),
    )
    if final_inner.empty or len(final_inner) < 40:
        raise ValueError("Insufficient inner chronological predictions to train the stack.")
    names = [c for c in final_inner.columns if c not in ("target", "target_end_time")]
    stack = _fit_stack_and_calibrator(final_inner, names, meta_class_weight=meta_class_weight)
    stack = _fit_full_stack(final_inner, names, stack, meta_class_weight=meta_class_weight)
    final_bank, _ = _fit_predict_bank(df_train[features], df_train["target"].astype(int),
                                      x_live, factories)
    available_names = [n for n in names if n in final_bank]
    if not available_names:
        raise ValueError("No base learner survived live fitting; no model probability can be produced.")
    if available_names != names:
        # Refit the meta layers on the exact learner set available to the live
        # prediction. Never pass a narrower matrix to stackers fitted on a wider one.
        logger.warning("Live learner set differs from OOF set; rebuilding stack with %s", available_names)
        final_inner = final_inner[available_names + ["target", "target_end_time"]].dropna()
        if len(final_inner) < 40:
            raise ValueError("Insufficient aligned OOF rows after live learner fallback.")
        names = available_names
        stack = _fit_stack_and_calibrator(final_inner, names, meta_class_weight=meta_class_weight)
        stack = _fit_full_stack(final_inner, names, stack, meta_class_weight=meta_class_weight)
    else:
        names = available_names
    p_raw = _predict_stack({n: final_bank[n] for n in names}, stack)
    comparison["fold_estimator_modes"] = fold_estimator_modes
    comparison["fold_learner_sets"] = [list(x) for x in fold_learner_sets]
    comparison["live_estimator_mode"] = stack["mode"]
    comparison["live_learner_set"] = list(names)
    comparison["architecture_consistent"] = bool(
        all(mode == stack["mode"] for mode in fold_estimator_modes)
        and all(tuple(learners) == tuple(names) for learners in fold_learner_sets)
    )
    calibrated_live, drift_gate, drift_score = _apply_gated_calibration(
        p_raw, stack, df_train[features].to_numpy(dtype=float),
        x_live.to_numpy(dtype=float)
    )
    simple_live_names = [name for name in names if name in final_bank]
    if not simple_live_names:
        raise ValueError("No base learners remain available for the live soft-vote forecast.")
    simple_average_live = float(np.mean([final_bank[name][0] for name in simple_live_names]))
    # Do not default to a historical-prevalence point forecast merely because
    # the deep stack cannot be fitted. Permit the transparent soft vote only
    # when its own same-origin OOS evidence beats the fold-specific benchmark,
    # improves log loss, and is positive in most chronological folds.
    simple_fold_win_rate = (
        float(np.mean(np.asarray(simple_fold_scores, dtype=float) > 0.0))
        if simple_fold_scores else 0.0
    )
    simple_vote_fallback_eligible = bool(
        len(simple_live_names) == len(names)
        and _simple_vote_fallback_is_eligible(
            stack["mode"], simple_metrics, simple_fold_scores
        )
    )
    p_live = (
        simple_average_live if simple_vote_fallback_eligible
        else float(calibrated_live[0])
    )
    probability_estimator_mode = (
        "simple_equal_weight_soft_vote_fallback"
        if simple_vote_fallback_eligible else stack["mode"]
    )
    # Refit magnitude and quantile distribution challengers on all matured origins.
    magnitude_live_models, live_magnitude_diagnostics = _fit_magnitude_decomposition(df_train, features)
    try:
        live_distribution = fit_predict_quantiles(df_train, features, x_live[features])
        live_quantiles = {
            key: float(live_distribution["quantiles"][key][0])
            for key in live_distribution["quantiles"]
        }
        live_distribution_status = "available"
        live_distribution_reason = None
    except Exception as distribution_live_exc:
        # Distribution is an optional challenger. Its failure must not erase a
        # valid directional candidate from the core EUR/USD model.
        logger.warning("Live quantile distribution unavailable: %s", distribution_live_exc)
        live_distribution = {"method": "hist_gradient_boosting_quantile", "training_samples": 0}
        live_quantiles = {}
        live_distribution_status = "unavailable"
        live_distribution_reason = str(distribution_live_exc)[:180]
    distribution_probability = probability_up_from_quantiles(live_quantiles)
    probability_distribution_gap = (
        float(p_live) - float(distribution_probability["probability_up"])
        if distribution_probability.get("probability_up") is not None else None
    )
    live_up_mag, live_down_mag = _predict_magnitude_decomposition(magnitude_live_models, x_live[features])
    expected_abs_return = float(p_live*live_up_mag[0] + (1.0-p_live)*live_down_mag[0])
    expected_signed_return = float(p_live*live_up_mag[0] - (1.0-p_live)*live_down_mag[0])
    mag_y = np.asarray(magnitude_actual, dtype=float)
    mag_p = np.asarray(magnitude_predicted, dtype=float)
    mag_b = np.asarray(magnitude_baseline, dtype=float)
    magnitude_mae = float(mean_absolute_error(mag_y, mag_p))
    magnitude_baseline_mae = float(mean_absolute_error(mag_y, mag_b))
    magnitude_skill = float(1.0-magnitude_mae/magnitude_baseline_mae) if magnitude_baseline_mae > 0 else None
    signed_y = np.asarray(signed_return_actual, dtype=float)
    signed_p = np.asarray(signed_return_predicted, dtype=float)
    signed_b = np.asarray(signed_return_baseline, dtype=float)
    signed_return_mae = float(mean_absolute_error(signed_y, signed_p))
    signed_return_baseline_mae = float(mean_absolute_error(signed_y, signed_b))
    signed_return_skill = float(1.0-signed_return_mae/signed_return_baseline_mae) if signed_return_baseline_mae > 0 else None
    logger.info(
        "Short-term probability engine total_seconds=%.3f outer_folds=%d validation_rows=%d",
        time.perf_counter() - engine_started, len(outer_folds), len(y_arr),
    )

    p_xgb = float(final_bank["xgb"][0]) if "xgb" in final_bank else None
    p_rf = float(final_bank["rf"][0]) if "rf" in final_bank else None
    learner_disagreement = abs(p_xgb-p_rf) if p_xgb is not None and p_rf is not None else None
    result = {
        "probability_up": float(np.clip(p_live, EPS, 1-EPS)),
        "raw_probability_up": float(np.clip(p_raw[0], EPS, 1-EPS)),
        "meta_class_weight": meta_class_weight,
        "base_class_weight": base_class_weight,
        "simple_average_probability_up": float(np.clip(simple_average_live, EPS, 1-EPS)),
        "simple_average_model_names": list(simple_live_names),
        "simple_average_validation_brier_score": simple_metrics["brier_score"],
        "simple_average_validation_brier_skill_score": simple_metrics["brier_skill_score"],
        "simple_average_validation_log_loss": simple_metrics["log_loss"],
        "xgb_probability": p_xgb,
        "rf_probability": p_rf,
        "model_disagreement": learner_disagreement,
        "model_comparison": comparison,
        "probability_reliability": probability_reliability,
        "validation_brier_score": model_brier,
        "baseline_brier_score": baseline_brier,
        "validation_log_loss": model_logloss,
        "baseline_log_loss": baseline_logloss,
        "brier_skill_score": bss,
        "validation_sample_count": int(len(y_arr)),
        "validation_fold_count": int(len(fold_scores)),
        "validation_expected_fold_count": int(len(outer_folds)),
        "validation_complete": bool(validation_complete),
        "validation_status": coverage["status"],
        "validation_fold_diagnostics": fold_diagnostics,
        "validation_folds_bss": [float(v) for v in fold_scores],
        "validation_folds_bss_mean": float(np.mean(fold_scores)) if fold_scores else None,
        "validation_folds_bss_std": float(np.std(fold_scores)) if fold_scores else None,
        "probability_calibration": stack["calibration_status"],
        "probability_estimator_mode": probability_estimator_mode,
        "probability_is_fallback": stack["mode"] != "multi_layer_stack",
        "simple_average_fallback_eligible": simple_vote_fallback_eligible,
        "simple_average_fold_win_rate": simple_fold_win_rate,
        "calibration_oof_sample_count": int(len(final_inner)),
        "calibrated_validation_brier_score": stack.get("calibrated_validation_brier"),
        "calibrated_validation_log_loss": stack.get("calibrated_validation_log_loss"),
        "calibrated_validation_sample_count": int(
            stack.get("calibrated_validation_sample_count", 0)
        ),
        "ensemble_model_names": names,
        "model_weights": {name: 1.0 / len(names) for name in names},
        "calibration_gate": float(stack.get("calibration_gate", 0.0) * drift_gate),
        "covariate_drift_score": drift_score,
        "covariate_drift_gate": drift_gate,
        "target_up_rate": float(df_train["target"].mean()),
        "validation_accuracy": float(np.mean((p_arr >= 0.5) == y_arr)),
        "baseline_accuracy": float(np.mean((b_arr >= 0.5) == y_arr)),
        "expected_absolute_return": expected_abs_return,
        "expected_signed_return": expected_signed_return,
        "distribution_implied_probability_up": distribution_probability,
        "probability_distribution_gap": probability_distribution_gap,
        "return_distribution": {
            "status": live_distribution_status,
            "reason": live_distribution_reason,
            "method": live_distribution["method"],
            "target": "72h_log_return",
            "units": "log_return",
            "quantiles": live_quantiles,
            "training_samples": live_distribution["training_samples"],
            "validation": distribution_validation,
            "quality": distribution_quality,
        },
        "magnitude_validation_mae": magnitude_mae,
        "magnitude_baseline_mae": magnitude_baseline_mae,
        "magnitude_skill_score": magnitude_skill,
        "magnitude_validation_sample_count": int(len(mag_y)),
        "magnitude_model_diagnostics": magnitude_model_diagnostics,
        "live_magnitude_model_diagnostics": live_magnitude_diagnostics,
        "signed_return_validation_mae": signed_return_mae,
        "signed_return_baseline_mae": signed_return_baseline_mae,
        "signed_return_skill_score": signed_return_skill,
    }
    if include_validation_predictions:
        result["research_validation_predictions"] = {
            "y_true": y_arr.astype(int).tolist(),
            "p_up": p_arr.astype(float).tolist(),
            "baseline_probability": b_arr.astype(float).tolist(),
            "fold_id": validation_fold_ids,
        }
    return result
