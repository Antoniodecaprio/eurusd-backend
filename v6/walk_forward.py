"""Leakage-safe walk-forward comparison of EUR/USD distribution baselines."""
from __future__ import annotations

from math import erf, exp, log, sqrt
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .probabilistic_forecast import ForecastModelError, fit_ou
from .research_models import fit_msm, fit_tar_setar, fit_arima


def _cdf(z: float) -> float:
    return 0.5 * (1.0 + erf(z / sqrt(2.0)))


def _wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Wilson interval; descriptive only because forecast outcomes may be dependent."""
    if total <= 0:
        return None
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    radius = z * sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return [float(max(0.0, center - radius)), float(min(1.0, center + radius))]


def _reliability_bins(records: list[dict[str, float]], bins: int = 10) -> list[dict[str, Any]]:
    """Equal-width reliability bins for P(close > origin); empty bins omitted."""
    if not records:
        return []
    probabilities = np.clip(np.array([r["probability_above"] for r in records], dtype=float), 0.0, 1.0)
    outcomes = np.array([r["event"] for r in records], dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = []
    for i in range(bins):
        mask = (probabilities >= edges[i]) & (probabilities < edges[i + 1])
        if i == bins - 1:
            mask |= probabilities == 1.0
        count = int(mask.sum())
        if count == 0:
            continue
        observed = float(outcomes[mask].mean())
        result.append({
            "bin_lower": float(edges[i]),
            "bin_upper": float(edges[i + 1]),
            "n": count,
            "mean_predicted_probability": float(probabilities[mask].mean()),
            "observed_frequency": observed,
            "observed_frequency_wilson_95_ci": _wilson_interval(int(outcomes[mask].sum()), count),
        })
    return result


def _sequential_probability_shrinkage(
    records: list[dict[str,float]], *, min_history: int = 20,
    lambdas: tuple[float,...] = (0.0,0.1,0.25,0.5,0.75,1.0),
) -> dict[str,Any]:
    """Evaluate causal shrinkage; each lambda is selected from earlier OOS records only."""
    if len(records)<=min_history:
        return {"status":"insufficient_prior_oos_history","minimum_prior_origins":min_history,"evaluation_count":0}
    probabilities=np.asarray([r["probability_above"] for r in records],dtype=float)
    outcomes=np.asarray([r["event"] for r in records],dtype=float)
    baselines=np.asarray([r.get("baseline_probability_above_origin",np.nan) for r in records],dtype=float)
    if not np.isfinite(probabilities).all() or not np.isfinite(outcomes).all() or not np.isfinite(baselines).all():
        return {"status":"missing_or_nonfinite_inputs","evaluation_count":0}
    selected=[]; adjusted=[]; raw=[]; base=[]; chosen=[]
    grid=tuple(sorted(set(float(x) for x in lambdas)))
    if not grid or any(x<0 or x>1 for x in grid):
        raise ValueError("shrinkage_lambdas_must_be_between_zero_and_one")
    for i in range(min_history,len(records)):
        prior_p=probabilities[:i]
        prior_y=outcomes[:i]
        prior_b=baselines[:i]
        losses=[]
        for lam in grid:
            candidate=prior_b+lam*(prior_p-prior_b)
            losses.append(float(np.mean((candidate-prior_y)**2)))
        # Stable tie-breaking favours the more conservative (smaller) lambda.
        best=grid[int(np.argmin(losses))]
        current=float(baselines[i]+best*(probabilities[i]-baselines[i]))
        selected.append(current); adjusted.append(outcomes[i]); raw.append(probabilities[i]); base.append(baselines[i]); chosen.append(best)
    p=np.clip(np.asarray(selected),1e-9,1-1e-9)
    y=np.asarray(adjusted)
    raw_p=np.clip(np.asarray(raw),1e-9,1-1e-9)
    base_p=np.clip(np.asarray(base),1e-9,1-1e-9)
    brier=float(np.mean((p-y)**2))
    raw_brier=float(np.mean((raw_p-y)**2))
    baseline_brier=float(np.mean((base_p-y)**2))
    log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
    return {
        "status":"sequential_out_of_sample_diagnostic","evaluation_count":len(y),
        "warmup_origins":min_history,"lambda_grid":list(grid),
        "mean_selected_lambda":float(np.mean(chosen)),
        "selected_lambda_counts":{str(lam):int(np.count_nonzero(np.asarray(chosen)==lam)) for lam in grid},
        "brier_score":brier,"raw_model_brier_score_same_origins":raw_brier,
        "training_prevalence_brier_score_same_origins":baseline_brier,
        "brier_skill_vs_raw_model":float(1-brier/raw_brier) if raw_brier>0 else None,
        "brier_skill_vs_training_prevalence":float(1-brier/baseline_brier) if baseline_brier>0 else None,
        "log_loss":log_loss,
        "method":"per-origin lambda chosen by prior chronological out-of-sample forecast losses; no current/future outcomes enter lambda selection",
        "promotion_policy":"diagnostic_only; require positive skill in multiple chronological periods before using this shrinkage in live forecasts",
    }


def _metrics(records: list[dict[str, float]]) -> dict[str, Any]:
    if not records:
        return {"status": "insufficient_evaluable_forecasts", "n": 0}
    actual = np.array([r["actual"] for r in records])
    median = np.array([r["median"] for r in records])
    errors = median - actual
    price_errors_pips = np.array([r["median_price"] - r["actual_price"] for r in records]) * 10000.0
    mean_price_errors_pips = np.array([
        r.get("mean_price", r["median_price"]) - r["actual_price"] for r in records
    ]) * 10000.0
    result: dict[str, Any] = {
        "status": "evaluated",
        "n": int(len(records)),
        "mae_log": float(np.mean(np.abs(errors))),
        "rmse_log": float(np.sqrt(np.mean(errors ** 2))),
        "mae_pips": float(np.mean(np.abs(price_errors_pips))),
        "rmse_pips": float(np.sqrt(np.mean(price_errors_pips ** 2))),
        "median_price_mae_pips": float(np.mean(np.abs(price_errors_pips))),
        "median_price_rmse_pips": float(np.sqrt(np.mean(price_errors_pips ** 2))),
        "median_price_bias_pips": float(np.mean(price_errors_pips)),
        "mean_price_mae_pips": float(np.mean(np.abs(mean_price_errors_pips))),
        "mean_price_rmse_pips": float(np.sqrt(np.mean(mean_price_errors_pips ** 2))),
        "mean_price_bias_pips": float(np.mean(mean_price_errors_pips)),
        "point_estimate_note": (
            "Median price is the point forecast for absolute-error (MAE) evaluation; "
            "the predictive arithmetic mean is also scored for squared-error (RMSE) use."
        ),
    }
    for level in ("50", "90"):
        covered = np.array([r[f"covered_{level}"] for r in records], dtype=float)
        widths = np.array([r[f"width_{level}"] for r in records])
        widths_pips = np.array([r[f"width_{level}_pips"] for r in records])
        result[f"coverage_{level}"] = float(covered.mean())
        result[f"mean_width_{level}_log"] = float(widths.mean())
        result[f"mean_width_{level}_pips"] = float(widths_pips.mean())
    outcomes = np.array([r["event"] for r in records], dtype=float)
    probabilities = np.clip(np.array([r["probability_above"] for r in records]), 1e-9, 1 - 1e-9)
    result["brier_score_above_origin"] = float(np.mean((probabilities - outcomes) ** 2))
    result["log_loss_above_origin"] = float(-np.mean(
        outcomes * np.log(probabilities) + (1 - outcomes) * np.log(1 - probabilities)
    ))
    result["observed_probability_above_origin"] = float(outcomes.mean())
    result["mean_forecast_probability_above_origin"] = float(probabilities.mean())
    result["probability_above_origin_reliability_bins"] = _reliability_bins(records)
    result["sequential_probability_shrinkage"] = _sequential_probability_shrinkage(records)

    # Each origin's climatology is estimated strictly from its training prefix
    # using the same horizon-specific event definition. This is a fair,
    # point-in-time benchmark and avoids using test-fold prevalence.
    baseline_values = np.asarray(
        [r.get("baseline_probability_above_origin", np.nan) for r in records], dtype=float
    )
    if np.isfinite(baseline_values).all() and ((baseline_values >= 0) & (baseline_values <= 1)).all():
        baseline_values = np.clip(baseline_values, 1e-9, 1-1e-9)
        baseline_brier = float(np.mean((baseline_values-outcomes)**2))
        baseline_log_loss = float(-np.mean(
            outcomes*np.log(baseline_values)+(1-outcomes)*np.log(1-baseline_values)
        ))
        fallback_count=sum(
            r.get("baseline_probability_method")=="fixed_50_50_insufficient_training_history"
            for r in records
        )
        result["baseline"] = {
            "method":"origin_specific_training_prevalence_same_horizon",
            "fallback_50_50_count":int(fallback_count),
            "brier_score":baseline_brier,
            "log_loss":baseline_log_loss,
        }
        result["brier_skill_score_vs_training_prevalence"] = (
            float(1.0-result["brier_score_above_origin"]/baseline_brier)
            if baseline_brier > 0 else None
        )
        result["log_loss_skill_vs_training_prevalence"] = (
            float(1.0-result["log_loss_above_origin"]/baseline_log_loss)
            if baseline_log_loss > 0 else None
        )
    else:
        result["baseline"] = {"status":"unavailable","reason":"origin_specific_training_prevalence_missing"}
        result["brier_skill_score_vs_training_prevalence"] = None

    bins = result["probability_above_origin_reliability_bins"]
    n_total = len(records)
    if bins:
        ece = sum(
            b["n"]/n_total*abs(b["mean_predicted_probability"]-b["observed_frequency"])
            for b in bins
        )
        base_rate = float(outcomes.mean())
        reliability = sum(
            b["n"]/n_total*(b["mean_predicted_probability"]-b["observed_frequency"])**2
            for b in bins
        )
        resolution = sum(
            b["n"]/n_total*(b["observed_frequency"]-base_rate)**2
            for b in bins
        )
        result["calibration_diagnostics"] = {
            "expected_calibration_error_10_bins":float(ece),
            "brier_reliability_component_10_bins":float(reliability),
            "brier_resolution_component_10_bins":float(resolution),
            "brier_uncertainty_component":float(base_rate*(1-base_rate)),
            "decomposition_note":"Binned Murphy components are approximate and depend on binning; raw Brier score remains the primary proper score.",
            "calibration_status":"descriptive_out_of_sample_not_a_fitted_calibrator",
        }
    return result


def _ewma_variance(returns: np.ndarray, decay: float = 0.94) -> float:
    """One-step EWMA variance using training returns only."""
    values=np.asarray(returns,dtype=float)
    values=values[np.isfinite(values)]
    if len(values)<20 or not 0<decay<1:
        raise ForecastModelError("ewma_variance_insufficient_history_or_invalid_decay")
    centered=values-float(np.mean(values))
    variance=float(np.var(centered,ddof=1))
    for value in centered:
        variance=decay*variance+(1.0-decay)*float(value*value)
    if not np.isfinite(variance) or variance<=1e-14:
        raise ForecastModelError("ewma_variance_not_estimable")
    return variance


def _har_rv_forecast_24h(returns: np.ndarray) -> dict[str, Any]:
    """HAR-RV 24-hour variance challenger; all targets lie inside training history.

    Predicts next 24-hour realised variance from daily, weekly-average and
    monthly-average realised variance. The regression is fitted in log space
    on non-overlapping 24-return target blocks to reduce dependence.
    """
    values=np.asarray(returns,dtype=float)
    values=values[np.isfinite(values)]
    if len(values)<800:
        raise ForecastModelError("har_rv_requires_at_least_800_training_returns")
    squared=values*values
    x_rows=[]; y_rows=[]
    for target_start in range(528,len(values)-23,24):
        daily=float(np.sum(squared[target_start-24:target_start]))
        weekly=float(np.sum(squared[target_start-120:target_start])/5.0)
        monthly=float(np.sum(squared[target_start-528:target_start])/22.0)
        target=float(np.sum(squared[target_start:target_start+24]))
        if min(daily,weekly,monthly,target)>1e-14:
            x_rows.append([1.0,np.log(daily),np.log(weekly),np.log(monthly)])
            y_rows.append(np.log(target))
    if len(y_rows)<10:
        raise ForecastModelError("har_rv_requires_ten_non_overlapping_training_targets")
    design=np.asarray(x_rows,dtype=float)
    target=np.asarray(y_rows,dtype=float)
    coefficients,_,rank,_=np.linalg.lstsq(design,target,rcond=None)
    if rank<4 or not np.isfinite(coefficients).all():
        raise ForecastModelError("har_rv_regression_rank_deficient")
    daily=float(np.sum(squared[-24:]))
    weekly=float(np.sum(squared[-120:])/5.0)
    monthly=float(np.sum(squared[-528:])/22.0)
    predicted_log=float(np.dot([1.0,np.log(daily),np.log(weekly),np.log(monthly)],coefficients))
    # Bias correction is intentionally omitted: the forecast remains a
    # conditional median in log-RV space and is scored with QLIKE.
    predicted=float(np.exp(np.clip(predicted_log,-40.0,20.0)))
    if not np.isfinite(predicted) or predicted<=1e-14:
        raise ForecastModelError("har_rv_forecast_invalid")
    return {"forecast_realised_variance_24h":predicted,"training_targets":len(y_rows),"coefficients":coefficients.tolist()}


def _qlike(forecast_variance: float, realised_variance: float) -> float:
    """Scale-invariant QLIKE up to an additive constant."""
    if not np.isfinite([forecast_variance,realised_variance]).all() or min(forecast_variance,realised_variance)<=0:
        raise ForecastModelError("qlike_requires_positive_finite_variances")
    ratio=realised_variance/forecast_variance
    return float(np.log(forecast_variance)+ratio)


def _volatility_records_metrics(records: dict[str,list[dict[str,float]]]) -> dict[str,Any]:
    output={}
    baseline=records.get("rolling_sample_variance",[])
    baseline_scores=np.asarray([r["qlike"] for r in baseline],dtype=float)
    for name,rows in records.items():
        scores=np.asarray([r["qlike"] for r in rows],dtype=float)
        item={"status":"evaluated" if len(rows)>=20 else "provisional" if rows else "unavailable",
              "sample_count":len(rows),"mean_qlike":float(scores.mean()) if len(rows) else None,
              "median_qlike":float(np.median(scores)) if len(rows) else None,
              "mean_forecast_to_realised_variance_ratio":float(np.mean([r["forecast_variance"]/r["realised_variance"] for r in rows])) if rows else None}
        if name!="rolling_sample_variance" and len(rows)==len(baseline) and len(rows)>0:
            item["qlike_improvement_vs_rolling_sample_variance"]=float(baseline_scores.mean()-scores.mean())
        output[name]=item
    return {"models":output,"score":"QLIKE = log(forecast_variance) + realised_variance / forecast_variance; lower is better",
            "note":"Research-only variance comparison. Forecasts use training-prefix returns; realised variance uses the subsequent held-out horizon."}


def _distribution(model: str, train: np.ndarray, horizon: int) -> tuple[float, float, float]:
    """Return log median, log variance and P(future > origin) using training only."""
    returns = np.diff(train)
    if model == "ou":
        fitted = fit_ou(np.exp(train))
        phi, mu = fitted["phi"], fitted["theta_log"]
        variance = fitted["innovation_variance"] * (1 - phi ** (2 * horizon)) / (1 - phi ** 2)
        mean = mu + phi ** horizon * (train[-1] - mu)
    elif model == "random_walk":
        mean = float(train[-1])
        one_step_var = float(np.var(returns, ddof=1))
        variance = one_step_var * horizon
    elif model == "drift":
        drift = float(np.mean(returns))
        mean = float(train[-1] + horizon * drift)
        one_step_var = float(np.var(returns - drift, ddof=1))
        variance = one_step_var * horizon
    else:
        raise ValueError(f"Unknown model: {model}")
    if not np.isfinite(mean) or not np.isfinite(variance) or variance <= 1e-14:
        raise ForecastModelError("invalid_forecast_distribution")
    sd = sqrt(variance)
    probability = _cdf((mean - train[-1]) / sd)
    return mean, variance, probability


def walk_forward_validation(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    horizons: Sequence[int] | None = None,
    min_train: int = 300,
    max_origins: int = 400,
) -> dict[str, Any]:
    """Expanding-window point-estimate and distribution validation.

    Median price is evaluated as the MAE-optimal point estimate; predictive
    arithmetic mean price is separately evaluated for squared-error use. OU
    and random walk are also compared on identical origins where OU succeeds.
    Origins are horizon-spaced to reduce target overlap. All metrics remain
    descriptive until dependence-aware confidence intervals are added.
    """
    tf = timeframe.upper()
    defaults = {"M15": [1, 4, 16], "H1": [1, 4, 24], "H4": [1, 2, 6], "D1": [1, 5, 10]}
    if tf not in defaults:
        raise ValueError("timeframe must be M15, H1, H4 or D1")
    if candles is None or candles.empty or "close" not in candles:
        raise ForecastModelError("no_completed_candles")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ForecastModelError("timestamps_must_be_unique_datetime_index")
    prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(prices) & (prices > 0)
    prices = prices[valid]
    timestamps = frame.index[valid]
    if len(prices) <= min_train + 10:
        raise ForecastModelError("insufficient_history_for_walk_forward")
    logs = np.log(prices)
    selected = sorted(set(int(h) for h in (horizons or defaults[tf])))
    if not selected or any(h < 1 or h > 500 for h in selected):
        raise ForecastModelError("invalid_horizons")

    output = {}
    for horizon in selected:
        origins = list(range(min_train, len(logs) - horizon + 1, horizon))
        if len(origins) > max_origins:
            stride = int(np.ceil(len(origins) / max_origins))
            origins = origins[::stride]
        records = {name: [] for name in ("random_walk", "drift", "ou")}
        volatility_records = {name: [] for name in ("rolling_sample_variance","ewma_094")}
        if tf=="H1" and horizon==24:
            volatility_records["har_rv_24h"]=[]
        ou_rejections: dict[str, int] = {}
        common_ou_records: list[dict[str, float]] = []
        common_rw_records: list[dict[str, float]] = []
        for origin in origins:
            train = logs[:origin]
            origin_rows: dict[str, dict[str, float]] = {}
            actual = float(logs[origin + horizon - 1])
            # Volatility challengers: forecast with training prefix, score only
            # against the next untouched horizon's realised squared returns.
            train_returns=np.diff(train)
            future_returns=np.diff(np.r_[train[-1],logs[origin:origin+horizon]])
            realised_variance=float(np.sum(future_returns**2))
            try:
                rolling_var=float(np.var(train_returns,ddof=1))*horizon
                volatility_records["rolling_sample_variance"].append({
                    "qlike":_qlike(rolling_var,realised_variance),
                    "forecast_variance":rolling_var,"realised_variance":realised_variance,
                })
                ewma_var=_ewma_variance(train_returns)*horizon
                volatility_records["ewma_094"].append({
                    "qlike":_qlike(ewma_var,realised_variance),
                    "forecast_variance":ewma_var,"realised_variance":realised_variance,
                })
                if "har_rv_24h" in volatility_records:
                    har=_har_rv_forecast_24h(train_returns)
                    har_var=float(har["forecast_realised_variance_24h"])
                    volatility_records["har_rv_24h"].append({
                        "qlike":_qlike(har_var,realised_variance),
                        "forecast_variance":har_var,"realised_variance":realised_variance,
                    })
            except ForecastModelError:
                # A failed challenger remains absent; it never blocks the
                # baseline forecast comparison.
                pass
            # Point-in-time prevalence baseline: training-only h-step returns.
            training_horizon_returns = (
                logs[horizon:origin] - logs[:origin-horizon]
                if origin > horizon else np.asarray([], dtype=float)
            )
            baseline_has_history=len(training_horizon_returns)>=20
            baseline_probability = (
                float(np.mean(training_horizon_returns > 0)) if baseline_has_history else 0.5
            )
            baseline_probability_method=(
                "origin_specific_training_prevalence_same_horizon"
                if baseline_has_history else "fixed_50_50_insufficient_training_history"
            )
            for model in records:
                try:
                    mean, variance, probability = _distribution(model, train, horizon)
                    sd = sqrt(variance)
                    row = {"actual": actual, "median": mean,
                           "actual_price": exp(actual), "median_price": exp(mean),
                           "mean_price": exp(mean + 0.5 * variance),
                           "event": float(actual > train[-1]),
                           "probability_above": probability,
                           "baseline_probability_above_origin": baseline_probability,
                           "baseline_probability_method": baseline_probability_method}
                    for level, z in (("50", 0.6744897501960817), ("90", 1.6448536269514722)):
                        lo, hi = mean - z * sd, mean + z * sd
                        row[f"covered_{level}"] = float(lo <= actual <= hi)
                        row[f"width_{level}"] = hi - lo
                        row[f"width_{level}_pips"] = (exp(hi) - exp(lo)) * 10000.0
                    records[model].append(row)
                    origin_rows[model] = row
                except ForecastModelError as exc:
                    if model == "ou":
                        key = str(exc).split(":")[0]
                        ou_rejections[key] = ou_rejections.get(key, 0) + 1
            # Paired comparison prevents the OU model being compared with a
            # random-walk score measured on a different/easier set of origins.
            if "ou" in origin_rows and "random_walk" in origin_rows:
                common_ou_records.append(origin_rows["ou"])
                common_rw_records.append(origin_rows["random_walk"])
        model_metrics = {name: _metrics(rows) for name, rows in records.items()}
        drift_rw_common = {
            "drift": _metrics(records["drift"]),
            "random_walk": _metrics(records["random_walk"]),
        }
        ou_rw_common = {
            "ou": _metrics(common_ou_records),
            "random_walk": _metrics(common_rw_records),
        }

        def _relative_skill(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
            pairs = (
                ("mae_pips", "mae_skill"),
                ("rmse_pips", "rmse_skill"),
                ("brier_score_above_origin", "brier_skill"),
            )
            result: dict[str, Any] = {"comparison_sample_count": int(candidate.get("n", 0))}
            for metric, label in pairs:
                value, reference = candidate.get(metric), baseline.get(metric)
                result[label] = (
                    float(1.0 - value / reference)
                    if value is not None and reference is not None and reference > 0
                    else None
                )
            return result

        drift_rw_common["drift"]["skill_vs_random_walk"] = _relative_skill(
            drift_rw_common["drift"], drift_rw_common["random_walk"]
        )
        ou_rw_common["ou"]["skill_vs_random_walk"] = _relative_skill(
            ou_rw_common["ou"], ou_rw_common["random_walk"]
        )
        output[str(horizon)] = {
            "horizon_bars": horizon,
            "origins_attempted": len(origins),
            "models": model_metrics,
            "volatility_validation": _volatility_records_metrics(volatility_records),
            "drift_vs_random_walk_common_origins": drift_rw_common,
            "ou_rejections": ou_rejections,
            "ou_operational_availability": {
                "attempted_origins": int(len(origins)),
                "successful_forecasts": int(len(records["ou"])),
                "rejected_forecasts": int(sum(ou_rejections.values())),
                "availability_rate": (
                    float(len(records["ou"]) / len(origins)) if origins else None
                ),
                "rejection_reasons": ou_rejections,
            },
            "ou_vs_random_walk_common_origins": {
                "common_origin_count": int(len(common_ou_records)),
                "ou": ou_rw_common["ou"],
                "random_walk": ou_rw_common["random_walk"],
                "comparison_note": (
                    "Both models are scored on exactly the same origins where OU "
                    "produced a valid forecast; operational availability is reported separately."
                ),
            },
            "selection_note": (
                "Primary point-estimate objective is median-price MAE in pips; "
                "mean-price RMSE, bias, probability scores and interval performance "
                "remain visible. No winner is selected automatically."
            ),
        }

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "validation_method": "expanding_window_walk_forward",
        "training_window": "expanding; each origin uses observations strictly before its forecast target",
        "minimum_training_observations": min_train,
        "horizons": output,
        "data_points": int(len(logs)),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "limitations": [
            "Forecast origins are stepped by horizon to reduce overlapping targets.",
            "Results depend on the selected historical period and research-feed data quality.",
            "Coverage and scores are sample estimates; no confidence intervals or formal model-selection test are included.",
            "The OU acceptance gate may reject some origins; rejection counts are reported rather than imputed.",
            "A lower score alone is insufficient: interval coverage and width must be considered together.",
        ],
        "trading_enabled": False,
    }


def _msm_validation_metrics(records: list[dict[str, float]]) -> dict[str, Any]:
    """Score one model on common forecast origins; all prices are EUR/USD."""
    if not records:
        return {"status": "insufficient_evaluable_forecasts", "n": 0}
    actual = np.asarray([r["actual_log"] for r in records], dtype=float)
    predicted = np.asarray([r["median_log"] for r in records], dtype=float)
    errors = predicted - actual
    actual_price = np.exp(actual)
    predicted_price = np.exp(predicted)
    price_errors_pips = (predicted_price - actual_price) * 10000.0
    event = np.asarray([r["event_up"] for r in records], dtype=float)
    probability = np.clip(
        np.asarray([r["probability_up"] for r in records], dtype=float),
        1e-8, 1.0 - 1e-8,
    )
    directional = np.abs(probability - 0.5) >= 0.05
    result: dict[str, Any] = {
        "status": "evaluated",
        "n": int(len(records)),
        "mae_log": float(np.mean(np.abs(errors))),
        "rmse_log": float(np.sqrt(np.mean(errors ** 2))),
        "mae_pips": float(np.mean(np.abs(price_errors_pips))),
        "rmse_pips": float(np.sqrt(np.mean(price_errors_pips ** 2))),
        "bias_pips": float(np.mean(price_errors_pips)),
        "brier_score_up": float(np.mean((probability - event) ** 2)),
        "log_loss_up": float(-np.mean(
            event * np.log(probability) + (1.0 - event) * np.log(1.0 - probability)
        )),
        "observed_up_frequency": float(event.mean()),
        "mean_predicted_up_probability": float(probability.mean()),
        "directional_signal_threshold": "P(up) >= 0.55 or <= 0.45; otherwise neutral",
        "directional_signal_coverage": float(directional.mean()),
        "directional_accuracy_when_decisive": (
            float(np.mean((probability[directional] >= 0.5) == event[directional]))
            if np.any(directional) else None
        ),
    }
    for level in ("50", "90"):
        covered = np.asarray([r[f"covered_{level}"] for r in records], dtype=float)
        widths = np.asarray([r[f"width_{level}_pips"] for r in records], dtype=float)
        result[f"coverage_{level}"] = float(covered.mean())
        result[f"mean_interval_width_{level}_pips"] = float(widths.mean())

    # Reliability table: equal-width probability bins, with counts exposed.
    bins = []
    edges = np.linspace(0.0, 1.0, 6)
    for i in range(5):
        mask = (probability >= edges[i]) & (
            (probability < edges[i + 1]) if i < 4 else (probability <= edges[i + 1])
        )
        if np.any(mask):
            bins.append({
                "lower": float(edges[i]), "upper": float(edges[i + 1]),
                "n": int(mask.sum()),
                "mean_probability": float(probability[mask].mean()),
                "observed_frequency": float(event[mask].mean()),
            })
    result["calibration_bins"] = bins
    result["expected_calibration_error"] = float(sum(
        (item["n"] / len(records))
        * abs(item["mean_probability"] - item["observed_frequency"])
        for item in bins
    ))
    return result




def _tar_validation_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Score point, probability and distribution forecasts on one common sample."""
    if not records:
        return {"status": "insufficient_evaluable_forecasts", "n": 0}
    actual = np.asarray([r["actual_log"] for r in records], dtype=float)
    median = np.asarray([r["median_log"] for r in records], dtype=float)
    mean_log = np.asarray([r["mean_log"] for r in records], dtype=float)
    median_errors = median - actual
    mean_log_errors = mean_log - actual
    price_errors = (np.exp(median) - np.exp(actual)) * 10000.0
    event = np.asarray([r["event_up"] for r in records], dtype=float)
    probability = np.clip(np.asarray([r["probability_up"] for r in records]), 1e-8, 1 - 1e-8)
    historical_prevalence = np.clip(
        np.asarray([r["training_up_prevalence"] for r in records], dtype=float),
        1e-8, 1.0 - 1e-8,
    )
    prevalence_brier = float(np.mean((historical_prevalence - event) ** 2))
    result: dict[str, Any] = {
        "status": "evaluated",
        "n": int(len(records)),
        "mae_log": float(np.mean(np.abs(median_errors))),
        "rmse_log": float(np.sqrt(np.mean(mean_log_errors ** 2))),
        "mae_pips": float(np.mean(np.abs(price_errors))),
        "rmse_pips": float(np.sqrt(np.mean(price_errors ** 2))),
        "directional_accuracy": float(np.mean((probability >= 0.5) == event)),
        "brier_score": float(np.mean((probability - event) ** 2)),
        "historical_prevalence_brier_score": prevalence_brier,
        "brier_skill_vs_historical_prevalence": (
            float(1.0 - np.mean((probability - event) ** 2) / prevalence_brier)
            if prevalence_brier > 0.0 else None
        ),
        "historical_prevalence_log_loss": float(-np.mean(
            event * np.log(historical_prevalence)
            + (1.0-event) * np.log(1.0-historical_prevalence)
        )),
        "log_loss": float(-np.mean(event * np.log(probability) + (1-event) * np.log(1-probability))),
        "observed_up_frequency": float(event.mean()),
        "mean_probability_up": float(probability.mean()),
        "point_forecast_note": "Median log-price is used for MAE and median-price RMSE; conditional mean log-price is used for log-price RMSE. No arithmetic mean-price estimate is manufactured for Student-t log-price forecasts.",
    }
    for level in ("50", "90"):
        covered = np.asarray([r[f"covered_{level}"] for r in records], dtype=float)
        widths = np.asarray([r[f"width_{level}_pips"] for r in records], dtype=float)
        result[f"coverage_{level}"] = float(covered.mean())
        result[f"mean_width_{level}_pips"] = float(widths.mean())
    # Quantile loss is computed at 5/25/50/75/95% from forecast-origin quantiles.
    quantile_levels = (0.05, 0.25, 0.50, 0.75, 0.95)
    pinball = []
    for level, key in zip(quantile_levels, ("q05", "q25", "q50", "q75", "q95")):
        residual = actual - np.asarray([r["quantiles"][key] for r in records], dtype=float)
        pinball.append(float(np.mean(np.maximum(level * residual, (level - 1.0) * residual))))
    result["pinball_loss"] = {str(level): value for level, value in zip(quantile_levels, pinball)}
    result["mean_pinball_loss"] = float(np.mean(pinball))
    for level, alpha in (("50", 0.50), ("90", 0.10)):
        lower = np.asarray([r[f"lower_{level}_log"] for r in records], dtype=float)
        upper = np.asarray([r[f"upper_{level}_log"] for r in records], dtype=float)
        score = upper - lower
        score += (2.0 / alpha) * np.maximum(lower - actual, 0.0)
        score += (2.0 / alpha) * np.maximum(actual - upper, 0.0)
        result[f"interval_score_{level}"] = float(np.mean(score))
    return result


def _paired_block_bootstrap_ci(
    baseline_losses: np.ndarray,
    candidate_losses: np.ndarray,
    *,
    seed: int,
    replicates: int = 2000,
    minimum_block_length: int = 1,
) -> dict[str, Any]:
    """Circular moving-block CI for paired loss improvement (baseline - candidate)."""
    base = np.asarray(baseline_losses, dtype=float)
    candidate = np.asarray(candidate_losses, dtype=float)
    if base.shape != candidate.shape or base.ndim != 1:
        raise ValueError("paired_bootstrap_requires_equal_1d_arrays")
    n = len(base)
    if n < 8 or not np.all(np.isfinite(base)) or not np.all(np.isfinite(candidate)):
        return {"status": "insufficient_sample", "n": int(n), "ci_95": None}
    differences = base - candidate
    block = max(2, int(np.ceil(np.sqrt(n))), int(minimum_block_length))
    rng = np.random.default_rng(int(seed))
    samples = np.empty(int(replicates), dtype=float)
    blocks_needed = int(np.ceil(n / block))
    offsets = np.arange(block)
    for b in range(int(replicates)):
        starts = rng.integers(0, n, size=blocks_needed)
        indices = np.concatenate([(start + offsets) % n for start in starts])[:n]
        samples[b] = float(np.mean(differences[indices]))
    return {
        "status": "estimated",
        "n": int(n),
        "block_length": int(block),
        "replicates": int(replicates),
        "mean_loss_improvement": float(np.mean(differences)),
        "ci_95": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
        "interpretation": "Positive values favour the candidate; interval is a dependence-aware descriptive bootstrap, not a proof after model selection.",
    }


def walk_forward_tar_validation(
    candles: pd.DataFrame,
    timeframe: str = "H1",
    *,
    horizons: Sequence[int] | None = None,
    min_train: int = 600,
    max_origins: int = 40,
    origin_step_bars: int | None = None,
    random_seed: int = 2026,
    simulation_count: int = 20000,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    """Compare TAR/SETAR, random walk, MSM and ARIMA at identical rolling origins.

    Origins are horizon-spaced to avoid overlapping target outcomes. Every
    estimator sees only the price prefix strictly before its forecast origin.
    Failed model fits remain explicit and are never imputed. This is an
    opt-in research function: ARIMA and MSM are deliberately not run in live
    forecast requests.
    """
    tf = str(timeframe).upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise ValueError("timeframe_must_be_M15_H1_H4_or_D1")
    if candles is None or candles.empty or "close" not in candles:
        raise ValueError("no_completed_candles")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("timestamps_must_be_unique_datetime_index")
    if int(min_train) < 300 or int(max_origins) < 8 or int(max_origins) > 200:
        raise ValueError("invalid_tar_validation_limits")
    if int(simulation_count) < 1000 or int(simulation_count) > 500000:
        raise ValueError("invalid_tar_validation_simulation_count")
    if int(bootstrap_replicates) < 500 or int(bootstrap_replicates) > 20000:
        raise ValueError("invalid_tar_validation_bootstrap_count")
    raw_prices = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(raw_prices) & (raw_prices > 0)
    prices = raw_prices[valid]
    timestamps = frame.index[valid]
    if len(prices) <= int(min_train) + 10:
        raise ValueError("insufficient_history_for_tar_walk_forward")
    logs = np.log(prices)
    defaults = {"M15": [1, 4, 16], "H1": [1, 4, 24, 72], "H4": [1, 2, 6], "D1": [1, 5, 10]}
    selected = sorted(set(int(h) for h in (horizons or defaults[tf])))
    if not selected or any(h < 1 or h > 500 for h in selected):
        raise ValueError("invalid_tar_validation_horizons")
    if any(h >= int(min_train) for h in selected):
        raise ValueError("horizon_must_be_less_than_minimum_training_window")
    if len(logs) <= int(min_train) + max(selected) - 1:
        raise ValueError("insufficient_history_for_tar_walk_forward_horizon")

    results: dict[str, Any] = {}
    for horizon in selected:
        origin_step = int(horizon if origin_step_bars is None else origin_step_bars)
        if origin_step < 1 or origin_step > 500:
            raise ValueError("invalid_tar_validation_origin_step")
        origins = list(range(int(min_train), len(logs) - horizon + 1, origin_step))
        if len(origins) > int(max_origins):
            origins = [origins[i] for i in np.linspace(0, len(origins) - 1, int(max_origins), dtype=int)]
        names = ("tar_setar", "random_walk", "msm", "arima")
        records: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
        failures: dict[str, dict[str, int]] = {name: {} for name in names}
        audit: list[dict[str, Any]] = []
        threshold_history: list[float] = []
        coefficient_history: list[list[list[float]]] = []
        occupancy_history: list[list[float]] = []
        threshold_percentile_history: list[float] = []
        regime_observation_history: list[list[int]] = []
        volatility_regime_records: dict[str, dict[str, list[dict[str, Any]]]] = {
            name: {"low": [], "medium": [], "high": []} for name in names
        }

        for origin_number, origin in enumerate(origins):
            train_logs = logs[:origin]
            train_prices = prices[:origin]
            actual_log = float(logs[origin + horizon - 1])
            spot_log = float(train_logs[-1])
            actual_price = float(prices[origin + horizon - 1])
            event_up = float(actual_log > spot_log)
            historical_horizon_returns = train_logs[horizon:] - train_logs[:-horizon]
            training_up_prevalence = float(np.mean(historical_horizon_returns > 0.0))
            row_by_model: dict[str, dict[str, Any]] = {}

            # Ex-ante volatility class: compare current 24-bar realised volatility
            # with quantiles of historical 24-bar realised volatility in training only.
            train_returns = np.diff(train_logs)
            window = min(24, max(2, len(train_returns) // 10))
            rolling_vol = np.sqrt(pd.Series(train_returns).pow(2).rolling(window).mean().dropna().to_numpy())
            current_vol = float(np.sqrt(np.mean(train_returns[-window:] ** 2)))
            vol_q1, vol_q2 = np.quantile(rolling_vol, [1/3, 2/3])
            regime = "low" if current_vol <= vol_q1 else "medium" if current_vol <= vol_q2 else "high"

            def add_failure(model: str, exc: Exception) -> None:
                reason = f"{type(exc).__name__}:{str(exc).split(':')[0][:100]}"
                failures[model][reason] = failures[model].get(reason, 0) + 1

            try:
                forecast = fit_tar_setar(
                    train_prices, horizon, simulation_count=int(simulation_count),
                    random_seed=int(random_seed) + origin_number,
                )
                if forecast.get("status") != "available":
                    raise ValueError("tar_forecast_unavailable")
                diagnostics = forecast.get("diagnostics", {})
                qmap = forecast.get("quantiles_log_return")
                if not isinstance(qmap, dict) or not all(k in qmap for k in ("q05", "q25", "q50", "q75", "q95")):
                    raise ValueError("tar_forecast_missing_quantiles")
                tar_row = self_record = {
                    "origin_index": int(origin),
                    "training_prefix_observations": int(len(train_prices)),
                    "effective_model_input_observations": int(min(len(train_returns), 3000)),
                    "actual_log": actual_log,
                    "median_log": float(log(float(forecast["median"]))),
                    "mean_log": float(forecast["mean_log_price"]),
                    "variance_log": float(forecast["variance_log_price"]),
                    "probability_up": float(forecast["probability_up"]),
                    "event_up": event_up,
                    "training_up_prevalence": training_up_prevalence,
                    "quantiles": {key: float(spot_log + float(value)) for key, value in qmap.items()},
                    "threshold": float(diagnostics["threshold_lagged_return"]),
                    "coefficients": [[float(c["intercept"]), float(c["lag_coefficient"])] for c in diagnostics["regime_coefficients"]],
                    "occupancy": list(diagnostics["regime_occupancy"]),
                }
                for level, interval in (("50", forecast["interval_50"]), ("90", forecast["interval_90"])):
                    lower, upper = log(float(interval["lower"])), log(float(interval["upper"]))
                    tar_row[f"lower_{level}_log"] = lower
                    tar_row[f"upper_{level}_log"] = upper
                    tar_row[f"covered_{level}"] = float(lower <= actual_log <= upper)
                    tar_row[f"width_{level}_pips"] = (float(interval["upper"]) - float(interval["lower"])) * 10000.0
                records["tar_setar"].append(tar_row)
                row_by_model["tar_setar"] = tar_row
                threshold_history.append(tar_row["threshold"])
                threshold_percentile_history.append(float(diagnostics["threshold_percentile_in_training"]))
                coefficient_history.append(tar_row["coefficients"])
                occupancy_history.append(tar_row["occupancy"])
                regime_observation_history.append([int(v) for v in diagnostics["regime_observations"]])
            except Exception as exc:
                add_failure("tar_setar", exc)

            # Zero-drift random walk with a training-only Gaussian innovation variance.
            try:
                variance = float(np.var(train_returns, ddof=1) * horizon)
                if not np.isfinite(variance) or variance <= 1e-14:
                    raise ValueError("random_walk_invalid_variance")
                sd = sqrt(variance)
                zmap = {"q05": -1.6448536269514722, "q25": -0.6744897501960817,
                        "q50": 0.0, "q75": 0.6744897501960817, "q95": 1.6448536269514722}
                qmap = {key: spot_log + z * sd for key, z in zmap.items()}
                rw_row = {
                    "origin_index": int(origin), "training_prefix_observations": int(len(train_prices)),
                    "effective_model_input_observations": int(len(train_prices)),
                    "actual_log": actual_log, "median_log": spot_log, "mean_log": spot_log,
                    "variance_log": variance, "probability_up": 0.5, "event_up": event_up,
                    "training_up_prevalence": training_up_prevalence,
                    "quantiles": qmap,
                }
                for level, z in (("50", 0.6744897501960817), ("90", 1.6448536269514722)):
                    lower, upper = spot_log - z * sd, spot_log + z * sd
                    rw_row[f"lower_{level}_log"] = lower
                    rw_row[f"upper_{level}_log"] = upper
                    rw_row[f"covered_{level}"] = float(lower <= actual_log <= upper)
                    rw_row[f"width_{level}_pips"] = (exp(upper) - exp(lower)) * 10000.0
                records["random_walk"].append(rw_row)
                row_by_model["random_walk"] = rw_row
            except Exception as exc:
                add_failure("random_walk", exc)

            try:
                forecast = fit_msm(train_prices, horizon, random_seed=int(random_seed) + origin_number)
                if forecast.get("status") != "available" or not forecast.get("diagnostics", {}).get("converged"):
                    raise ValueError("msm_fit_not_converged")
                msm_row = {
                    "origin_index": int(origin),
                    "training_prefix_observations": int(len(train_prices)),
                    "effective_model_input_observations": int(min(len(train_returns), 2500)),
                    "actual_log": actual_log,
                    "median_log": log(float(forecast["median"])),
                    "mean_log": float(forecast["mean_log_price"]),
                    "variance_log": float(forecast["variance_log_price"]),
                    "probability_up": float(forecast["probability_up"]),
                    "event_up": event_up,
                    "training_up_prevalence": training_up_prevalence,
                    "quantiles": {},
                }
                for level, interval in (("50", forecast["interval_50"]), ("90", forecast["interval_90"])):
                    lower, upper = log(float(interval["lower"])), log(float(interval["upper"]))
                    msm_row[f"lower_{level}_log"] = lower
                    msm_row[f"upper_{level}_log"] = upper
                    msm_row[f"covered_{level}"] = float(lower <= actual_log <= upper)
                    msm_row[f"width_{level}_pips"] = (float(interval["upper"]) - float(interval["lower"])) * 10000.0
                # MSM has only 50/90 interval endpoints; normal interpolation is explicitly
                # an approximation for the quantile-loss diagnostic, not an empirical quantile.
                sd = sqrt(float(forecast["variance_log_price"]))
                for key, z in (("q05", -1.6448536269514722), ("q25", -0.6744897501960817),
                               ("q50", 0.0), ("q75", 0.6744897501960817), ("q95", 1.6448536269514722)):
                    msm_row["quantiles"][key] = msm_row["median_log"] + z * sd
                records["msm"].append(msm_row)
                row_by_model["msm"] = msm_row
            except Exception as exc:
                add_failure("msm", exc)

            try:
                forecast = fit_arima(train_prices, horizon)
                if forecast.get("status") != "available":
                    raise ValueError("arima_forecast_unavailable")
                arima_row = {
                    "origin_index": int(origin),
                    "training_prefix_observations": int(len(train_prices)),
                    "effective_model_input_observations": int(min(len(train_prices), 1800)),
                    "actual_log": actual_log,
                    "median_log": log(float(forecast["median"])),
                    "mean_log": float(forecast["mean_log_price"]),
                    "variance_log": float(forecast["variance_log_price"]),
                    "probability_up": float(forecast["probability_up"]),
                    "event_up": event_up,
                    "training_up_prevalence": training_up_prevalence,
                    "quantiles": {},
                }
                for level, interval in (("50", forecast["interval_50"]), ("90", forecast["interval_90"])):
                    lower, upper = log(float(interval["lower"])), log(float(interval["upper"]))
                    arima_row[f"lower_{level}_log"] = lower
                    arima_row[f"upper_{level}_log"] = upper
                    arima_row[f"covered_{level}"] = float(lower <= actual_log <= upper)
                    arima_row[f"width_{level}_pips"] = (float(interval["upper"]) - float(interval["lower"])) * 10000.0
                sd = sqrt(float(forecast["variance_log_price"]))
                for key, z in (("q05", -1.6448536269514722), ("q25", -0.6744897501960817),
                               ("q50", 0.0), ("q75", 0.6744897501960817), ("q95", 1.6448536269514722)):
                    arima_row["quantiles"][key] = arima_row["median_log"] + z * sd
                records["arima"].append(arima_row)
                row_by_model["arima"] = arima_row
            except Exception as exc:
                add_failure("arima", exc)

            for model_name, row in row_by_model.items():
                volatility_regime_records[model_name][regime].append(row)
            audit.append({
                "origin": timestamps[origin].isoformat(),
                "target": timestamps[origin + horizon - 1].isoformat(),
                "origin_index": int(origin),
                "training_observations": int(origin),
                "ex_ante_volatility_regime": regime,
                "successful_models": sorted(row_by_model),
                "model_forecasts": {
                    model: {
                        "median_log": float(row["median_log"]),
                        "probability_up": float(row["probability_up"]),
                        "training_prefix_observations": int(row["training_prefix_observations"]),
                        "effective_model_input_observations": int(row["effective_model_input_observations"]),
                        "training_up_prevalence": float(row["training_up_prevalence"]),
                    }
                    for model, row in row_by_model.items()
                },
            })

        model_metrics = {name: _tar_validation_metrics(rows) for name, rows in records.items()}
        # Common-origin paired comparisons: each challenger is compared only where
        # both it and the random-walk baseline produced valid distributions.
        comparisons: dict[str, Any] = {}
        row_maps = {
            model: {int(row["origin_index"]): row for row in model_rows}
            for model, model_rows in records.items()
        }
        for candidate in ("tar_setar", "msm", "arima"):
            common_indices = sorted(
                set(row_maps[candidate]).intersection(row_maps["random_walk"])
            )
            candidate_common = [row_maps[candidate][idx] for idx in common_indices]
            baseline_common = [row_maps["random_walk"][idx] for idx in common_indices]
            comparison: dict[str, Any] = {
                "common_origin_count": int(len(common_indices)),
                "candidate": _tar_validation_metrics(candidate_common),
                "random_walk": _tar_validation_metrics(baseline_common),
                "paired_loss_improvement": {},
            }
            paired_specs = (
                ("mae_pips", lambda row: abs((exp(row["median_log"]) - exp(row["actual_log"])) * 10000.0)),
                ("brier_score", lambda row: (row["probability_up"] - row["event_up"]) ** 2),
                ("interval_score_90", lambda row: (
                    (row["upper_90_log"] - row["lower_90_log"])
                    + 20.0 * max(row["lower_90_log"] - row["actual_log"], 0.0)
                    + 20.0 * max(row["actual_log"] - row["upper_90_log"], 0.0)
                )),
            )
            for metric, loss_fn in paired_specs:
                base_loss = np.asarray([loss_fn(row) for row in baseline_common], dtype=float)
                candidate_loss = np.asarray([loss_fn(row) for row in candidate_common], dtype=float)
                comparison["paired_loss_improvement"][metric] = _paired_block_bootstrap_ci(
                    base_loss, candidate_loss,
                    seed=int(random_seed) + horizon + (0 if candidate == "tar_setar" else 100 if candidate == "msm" else 200),
                    replicates=int(bootstrap_replicates),
                    minimum_block_length=int(np.ceil(horizon / origin_step)),
                )
            comparisons[candidate] = comparison
        for model_name in names:
            model_metrics[model_name]["failed_origins"] = int(len(origins) - len(records[model_name]))
            model_metrics[model_name]["failure_reasons"] = failures[model_name]
        # Three chronological evaluation segments expose whether pooled scores hide drift.
        chronological_segments: dict[str, Any] = {}
        segment_size = max(1, int(np.ceil(len(origins) / 3)))
        for segment_number in range(3):
            segment_origins = origins[
                segment_number * segment_size:min(len(origins), (segment_number + 1) * segment_size)
            ]
            if not segment_origins:
                continue
            segment_start, segment_end = int(segment_origins[0]), int(segment_origins[-1])
            segment_rows = {}
            for model_name in names:
                subset = [
                    row for row in records[model_name]
                    if segment_start <= int(row["origin_index"]) <= segment_end
                ]
                segment_rows[model_name] = _tar_validation_metrics(subset)
                segment_rows[model_name]["failed_origins"] = int(len(segment_origins) - len(subset))
            chronological_segments[f"period_{segment_number + 1}"] = {
                "first_origin": timestamps[segment_start].isoformat(),
                "last_origin": timestamps[segment_end].isoformat(),
                "origins_attempted": int(len(segment_origins)),
                "models": segment_rows,
            }

        # Regime-conditioned summaries are reported only where each model actually forecast.
        regime_metrics = {
            model: {regime: _tar_validation_metrics(rows) for regime, rows in groups.items()}
            for model, groups in volatility_regime_records.items()
        }
        stability = {
            "threshold": {
                "n_successful_origins": len(threshold_history),
                "mean": float(np.mean(threshold_history)) if threshold_history else None,
                "std": float(np.std(threshold_history, ddof=1)) if len(threshold_history) > 1 else None,
                "min": float(np.min(threshold_history)) if threshold_history else None,
                "max": float(np.max(threshold_history)) if threshold_history else None,
                "coefficient_of_variation": (
                    float(np.std(threshold_history, ddof=1) / abs(np.mean(threshold_history)))
                    if len(threshold_history) > 1 and abs(np.mean(threshold_history)) > 1e-15 else None
                ),
            },
            "threshold_percentile_in_training": {
                "n_successful_origins": len(threshold_percentile_history),
                "mean": float(np.mean(threshold_percentile_history)) if threshold_percentile_history else None,
                "std": float(np.std(threshold_percentile_history, ddof=1)) if len(threshold_percentile_history) > 1 else None,
                "min": float(np.min(threshold_percentile_history)) if threshold_percentile_history else None,
                "max": float(np.max(threshold_percentile_history)) if threshold_percentile_history else None,
            },
            "regime_observation_counts": {
                "n_successful_origins": len(regime_observation_history),
                "regime_1_mean": float(np.mean(np.asarray(regime_observation_history)[:, 0])) if regime_observation_history else None,
                "regime_2_mean": float(np.mean(np.asarray(regime_observation_history)[:, 1])) if regime_observation_history else None,
                "regime_1_min": int(np.min(np.asarray(regime_observation_history)[:, 0])) if regime_observation_history else None,
                "regime_2_min": int(np.min(np.asarray(regime_observation_history)[:, 1])) if regime_observation_history else None,
            },
            "regression_coefficients": {
                "n_successful_origins": len(coefficient_history),
                "regime_1_mean": np.mean(np.asarray(coefficient_history)[:, 0, :], axis=0).tolist() if coefficient_history else None,
                "regime_1_std": np.std(np.asarray(coefficient_history)[:, 0, :], axis=0, ddof=1).tolist() if len(coefficient_history) > 1 else None,
                "regime_2_mean": np.mean(np.asarray(coefficient_history)[:, 1, :], axis=0).tolist() if coefficient_history else None,
                "regime_2_std": np.std(np.asarray(coefficient_history)[:, 1, :], axis=0, ddof=1).tolist() if len(coefficient_history) > 1 else None,
            },
            "training_regime_occupancy": {
                "n_successful_origins": len(occupancy_history),
                "regime_1_mean": float(np.mean(np.asarray(occupancy_history)[:, 0])) if occupancy_history else None,
                "regime_2_mean": float(np.mean(np.asarray(occupancy_history)[:, 1])) if occupancy_history else None,
                "regime_1_min": float(np.min(np.asarray(occupancy_history)[:, 0])) if occupancy_history else None,
                "regime_2_min": float(np.min(np.asarray(occupancy_history)[:, 1])) if occupancy_history else None,
            },
        }
        results[str(horizon)] = {
            "horizon_bars": int(horizon),
            "origin_step_bars": int(origin_step),
            "target_overlap_possible": bool(origin_step < horizon),
            "origins_attempted": len(origins),
            "models": model_metrics,
            "paired_comparisons_vs_random_walk": comparisons,
            "performance_by_ex_ante_volatility_regime": regime_metrics,
            "chronological_period_metrics": chronological_segments,
            "tar_parameter_stability": stability,
            "origin_audit": audit,
            "failure_counts": failures,
            "limitations": [
                "MSM and ARIMA quantile losses use normal approximations from their reported mean and variance; TAR quantiles are empirical residual-bootstrap quantiles.",
                "Threshold-selection and fitted-parameter uncertainty are not included in TAR simulation.",
                "Intervals are uncalibrated model outputs; empirical coverage is reported, not guaranteed.",
                "Origin-spaced bootstrap intervals remain approximate under persistent market dependence.",
            ],
        }

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "validation_method": "identical_origin_expanding_window_horizon_spaced",
        "models": ["tar_setar", "random_walk", "msm", "arima"],
        "training_information": "Each model receives the identical expanding price prefix strictly before its forecast origin. Native model lookback caps remain unchanged and effective input sizes are recorded per forecast.",
        "native_model_lookback_policy": {
            "tar_setar": "up to 3000 one-bar returns",
            "random_walk": "full available training prefix",
            "msm": "up to 2500 one-bar returns",
            "arima": "up to 1800 log-price observations",
        },
        "minimum_training_observations": int(min_train),
        "max_origins": int(max_origins),
        "origin_step_bars": "horizon_spaced_by_default; configurable for block-bootstrap evaluation",
        "horizons": results,
        "data_points": int(len(logs)),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "trading_enabled": False,
        "promotion_policy": "No model is promoted from this descriptive report alone; require adequate samples, stability across chronological periods and paired loss evidence.",
    }


def walk_forward_msm_validation(
    candles: pd.DataFrame,
    timeframe: str = "H1",
    *,
    horizons: Sequence[int] | None = None,
    min_train: int = 500,
    max_origins: int = 40,
    n_starts: int = 8,
    random_seed: int = 2026,
    round_trip_cost_pips: float = 1.2,
) -> dict[str, Any]:
    """Leakage-safe expanding-window MSM vs random-walk validation.

    Forecast origins are horizon-spaced, so target observations do not overlap.
    Both models are scored on exactly the same successful MSM origins. The
    random-walk forecast is a zero-drift log-price martingale with variance
    estimated solely from the training prefix. No future observation is used
    for fitting, model selection, or probability calculation.
    """
    tf = str(timeframe).upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise ValueError("timeframe must be M15, H1, H4 or D1")
    if candles is None or candles.empty or "close" not in candles:
        raise ValueError("no_completed_candles")
    frame = candles.sort_index()
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("timestamps_must_be_unique_datetime_index")
    prices_all = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(prices_all) & (prices_all > 0)
    prices = prices_all[valid]
    timestamps = frame.index[valid]
    if min_train < 181 or len(prices) <= min_train + 2:
        raise ValueError("insufficient_history_for_msm_walk_forward")
    if max_origins < 1 or n_starts < 2 or n_starts > 20:
        raise ValueError("invalid_validation_limits")
    selected = sorted(set(int(h) for h in (horizons or [72])))
    if not selected or any(h < 1 or h > 500 for h in selected):
        raise ValueError("invalid_horizons")

    logs = np.log(prices)
    horizon_results: dict[str, Any] = {}
    for horizon in selected:
        origins = list(range(min_train, len(logs) - horizon + 1, horizon))
        if len(origins) > max_origins:
            stride = int(np.ceil(len(origins) / max_origins))
            origins = origins[::stride]
        msm_records: list[dict[str, float]] = []
        rw_records: list[dict[str, float]] = []
        rejections: dict[str, int] = {}
        origin_rows: list[dict[str, Any]] = []

        for origin_number, origin in enumerate(origins):
            train_logs = logs[:origin]
            train_prices = prices[:origin]
            actual_log = float(logs[origin + horizon - 1])
            spot_log = float(train_logs[-1])
            event_up = float(actual_log > spot_log)
            train_returns = np.diff(train_logs)
            rw_variance = float(np.var(train_returns, ddof=1) * horizon)
            if not np.isfinite(rw_variance) or rw_variance <= 1e-14:
                rejections["random_walk_invalid_variance"] = rejections.get(
                    "random_walk_invalid_variance", 0
                ) + 1
                continue
            rw_sd = sqrt(rw_variance)
            rw_record = {
                "actual_log": actual_log,
                "median_log": spot_log,
                "probability_up": _cdf(0.0),
                "event_up": event_up,
            }
            for level, z in (("50", 0.6744897501960817), ("90", 1.6448536269514722)):
                lo, hi = spot_log - z * rw_sd, spot_log + z * rw_sd
                rw_record[f"covered_{level}"] = float(lo <= actual_log <= hi)
                rw_record[f"width_{level}_pips"] = (exp(hi) - exp(lo)) * 10000.0

            try:
                forecast = fit_msm(
                    train_prices, horizon, n_starts=n_starts,
                    random_seed=random_seed + origin_number,
                )
                diag = forecast.get("diagnostics", {})
                if forecast.get("status") != "available" or not diag.get("converged"):
                    raise ValueError("msm_fit_not_converged")
                median_log = log(float(forecast["median"]))
                interval_50 = forecast["interval_50"]
                interval_90 = forecast["interval_90"]
                msm_record = {
                    "actual_log": actual_log,
                    "median_log": median_log,
                    "probability_up": float(forecast["probability_up"]),
                    "event_up": event_up,
                }
                for level, interval in (("50", interval_50), ("90", interval_90)):
                    lo, hi = log(float(interval["lower"])), log(float(interval["upper"]))
                    msm_record[f"covered_{level}"] = float(lo <= actual_log <= hi)
                    msm_record[f"width_{level}_pips"] = (
                        float(interval["upper"]) - float(interval["lower"])
                    ) * 10000.0
                msm_records.append(msm_record)
                rw_records.append(rw_record)
                origin_rows.append({
                    "origin": timestamps[origin].isoformat(),
                    "target": timestamps[origin + horizon - 1].isoformat(),
                    "actual_direction": "up" if event_up else "down_or_flat",
                    "msm_probability_up": msm_record["probability_up"],
                    "msm_median": float(forecast["median"]),
                    "random_walk_median": float(exp(spot_log)),
                    "msm_state_occupancy": diag.get("states"),
                })
            except Exception as exc:
                reason = str(exc).split(":")[0][:100] or type(exc).__name__
                rejections[reason] = rejections.get(reason, 0) + 1

        # Assess temporal stability without allowing the later segment to
        # influence earlier fits. Segments are based on chronological origins.
        segment_metrics = {}
        if origin_rows:
            segment_size = max(1, int(np.ceil(len(origin_rows) / 3)))
            for segment_id in range(3):
                start = segment_id * segment_size
                stop = min(len(origin_rows), (segment_id + 1) * segment_size)
                if start >= stop:
                    continue
                segment_metrics[f"chronological_segment_{segment_id + 1}"] = {
                    "origins": int(stop - start),
                    "msm": _msm_validation_metrics(msm_records[start:stop]),
                    "random_walk": _msm_validation_metrics(rw_records[start:stop]),
                }

        horizon_results[str(horizon)] = {
            "horizon_bars": horizon,
            "origins_attempted": len(origins),
            "common_successful_origins": len(msm_records),
            "msm_rejections": rejections,
            "msm": _msm_validation_metrics(msm_records),
            "random_walk_same_origins": _msm_validation_metrics(rw_records),
            "chronological_stability": segment_metrics,
            "origin_audit": origin_rows,
            "interpretation": (
                "Compare errors, Brier/log loss, directional accuracy, interval "
                "coverage and width together. A lower error score alone is not "
                "proof of superiority."
            ),
        }

    return {
        "symbol": "EUR/USD",
        "timeframe": tf,
        "validation_method": "expanding_window_horizon_spaced_rolling_origin",
        "training_window": "expanding; each fit sees only observations strictly before its origin",
        "minimum_training_observations": min_train,
        "horizons": horizon_results,
        "data_points": int(len(logs)),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "limitations": [
            "A random-walk log-price baseline is used; it is not an oracle benchmark.",
            "Forecast origins are horizon-spaced to reduce overlapping target outcomes.",
            "Chronological segment metrics are stability diagnostics, not independent samples.",
            "The normal random-walk intervals and MSM simulated mixture intervals have different distributional assumptions.",
            "Small samples cannot establish reliable calibration or statistical superiority.",
            "Results depend on the supplied candle source, spread conventions, gaps and historical period.",
        ],
        "trading_enabled": False,
    }



def generate_timestamped_path_archive(
    candles: pd.DataFrame,
    timeframe: str,
    *,
    horizon_bars: int = 24,
    simulations: int = 500,
    stride_bars: int | None = None,
    minimum_training_candles: int = 240,
    max_origins: int = 100,
    random_seed: int = 2026,
    round_trip_cost_pips: float = 1.2,
) -> dict[str, Any]:
    """Generate genuinely point-in-time timestamped path forecasts and score them.

    Candle indices are candle-open times. Each model fit sees only the expanding
    prefix through the origin candle. The origin is the close time of that
    completed candle. Future realised candle timestamps are used only to label
    forecast steps; their OHLC/close values are not used until scoring.
    """
    tf = str(timeframe).upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise ValueError("timeframe must be M15, H1, H4 or D1")
    if not isinstance(candles, pd.DataFrame) or not {"high", "low", "close"}.issubset(candles.columns):
        raise ForecastModelError("walk_forward_requires_high_low_close")
    if horizon_bars < 1 or simulations < 100 or minimum_training_candles < 120 or max_origins < 1:
        raise ForecastModelError("invalid_walk_forward_limits")
    stride = horizon_bars if stride_bars is None else stride_bars
    if stride < 1:
        raise ForecastModelError("stride_bars_must_be_positive")

    frame = candles.copy()
    frame.index = pd.to_datetime(frame.index, utc=True, errors="coerce")
    frame = frame.loc[frame.index.notna()].sort_index()
    if frame.index.has_duplicates:
        raise ForecastModelError("walk_forward_timestamps_must_be_unique")
    for column in ("high", "low", "close"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["high", "low", "close"])
    frame = frame.loc[
        (frame["close"] > 0) & (frame["high"] >= frame["low"])
        & (frame["high"] >= frame["close"]) & (frame["low"] <= frame["close"])
    ]
    if len(frame) < minimum_training_candles + horizon_bars:
        raise ForecastModelError("insufficient_candles_for_timestamped_walk_forward")

    # Import lazily to avoid coupling the analytical walk-forward module to the
    # FastAPI router during normal distribution-validation imports.
    from .forecast_path_api import simulate_adaptive_paths, _trade_barrier_distances
    from .forecast_products import (
        DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY,
        derive_trade_plan,
        evaluate_walk_forward_archive,
        score_ohlc_barrier_outcome,
        simulate_ohlc_excursions,
        summarise_simulated_paths,
    )
    from .probabilistic_forecast import BAR_MINUTES, fit_adaptive
    from .technical_context import build_technical_context

    delta = pd.Timedelta(minutes=BAR_MINUTES[tf])
    final_origin = len(frame) - horizon_bars - 1
    positions = list(range(minimum_training_candles - 1, final_origin + 1, stride))
    if len(positions) > max_origins:
        selection_stride = int(np.ceil(len(positions) / max_origins))
        positions = positions[::selection_stride]

    archive: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for position in positions:
        training = frame.iloc[: position + 1]
        future = frame.iloc[position + 1 : position + horizon_bars + 1]
        if len(future) != horizon_bars:
            continue
        reference = float(training["close"].iloc[-1])
        origin = training.index[-1] + delta
        target_times = [stamp + delta for stamp in future.index]
        training_logs=np.log(pd.to_numeric(training["close"],errors="coerce").to_numpy(dtype=float))
        training_horizon_returns=(
            training_logs[horizon_bars:]-training_logs[:-horizon_bars]
            if len(training_logs)>horizon_bars else np.asarray([],dtype=float)
        )
        baseline_has_history=len(training_horizon_returns)>=20
        baseline_probability_up=(
            float(np.mean(training_horizon_returns>0)) if baseline_has_history else 0.5
        )
        baseline_probability_method=(
            "origin_specific_training_prevalence_same_horizon"
            if baseline_has_history else "fixed_50_50_insufficient_training_history"
        )
        try:
            fit = fit_adaptive(training["close"].to_numpy(dtype=float))
            simulated = simulate_adaptive_paths(
                fit,
                reference_price=reference,
                steps=horizon_bars,
                simulations=simulations,
                seed=random_seed + position,
            )
            summary = summarise_simulated_paths(
                simulated,
                timestamps=target_times,
                reference_price=reference,
            )
            previous_prices = np.column_stack((np.full(simulations, reference), simulated[:, :-1]))
            for step, row in enumerate(summary["path"]):
                changes = simulated[:, step] - previous_prices[:, step]
                row["probability_next_bar_up"] = float(np.mean(changes > 0))
                row["probability_next_bar_down"] = float(np.mean(changes < 0))
                row["median_step_change_pips"] = float(np.median(changes) * 10000.0)

            technical = build_technical_context(training)
            atr_pips = float(technical["volatility"]["atr_14_pips"])
            stop_pips, target_pips, _entry_buffer_pips = _trade_barrier_distances(
                atr_pips, round_trip_cost_pips,
            )
            simulated_highs, simulated_lows = simulate_ohlc_excursions(
                simulated, training, reference_price=reference,
                seed=random_seed + position,
            )
            plans = {
                direction: derive_trade_plan(
                    simulated, timestamps=target_times, reference_price=reference,
                    direction=direction, entry_price=reference,
                    stop_pips=stop_pips, target_pips=target_pips,
                    round_trip_cost_pips=round_trip_cost_pips,
                    minimum_tp_before_sl_probability=DEFAULT_MINIMUM_TP_BEFORE_SL_PROBABILITY,
                    minimum_net_reward_risk=1.25,
                    high_paths=simulated_highs, low_paths=simulated_lows,
                )
                for direction in ("BUY", "SELL")
            }
            terminal = summary["path"][-1]
            recent = summary["path"][-max(2, int(np.ceil(horizon_bars * 0.25))):]
            persistence = float(np.mean([row["probability_next_bar_up"] for row in recent]))
            selected_plan = None
            if terminal["probability_up"] >= 0.55 and persistence >= 0.52 and plans["BUY"]["status"] == "candidate":
                selected_plan = plans["BUY"]
            elif terminal["probability_up"] <= 0.45 and persistence <= 0.48 and plans["SELL"]["status"] == "candidate":
                selected_plan = plans["SELL"]
            # Preserve why an origin did not produce a trade. This makes
            # HOLD/no-trade outcomes auditable instead of treating them as a
            # single unexplained class.
            candidate_diagnostics = {}
            for candidate_direction, candidate in plans.items():
                rule = candidate["decision_rule"]
                reasons = []
                if candidate["probability_tp_before_sl"] < rule["minimum_tp_before_sl_probability"]:
                    reasons.append("tp_probability_below_threshold")
                if candidate["net_reward_risk"] < rule["minimum_net_reward_risk"]:
                    reasons.append("net_reward_risk_below_threshold")
                if candidate["target_distance_pips"] - candidate["round_trip_cost_assumption_pips"] <= 0:
                    reasons.append("net_reward_non_positive")
                candidate_diagnostics[candidate_direction] = {
                    "status": candidate["status"],
                    "rejection_reasons": reasons,
                }
            terminal_up_gate = terminal["probability_up"] >= 0.55
            terminal_down_gate = terminal["probability_up"] <= 0.45
            persistence_buy_gate = persistence >= 0.52
            persistence_sell_gate = persistence <= 0.48
            realised_trade_outcome = None
            if selected_plan is not None:
                realised_trade_outcome = score_ohlc_barrier_outcome(
                    future,
                    entry_timestamp=origin,
                    direction=selected_plan["direction"],
                    entry_price=reference,
                    stop_pips=stop_pips,
                    target_pips=target_pips,
                    max_bars=horizon_bars,
                    include_entry_timestamp_candle=True,
                )
                realised_label = realised_trade_outcome["outcome"]
                if realised_label != "unresolved":
                    # Use the observed OHLC open for gap-through fills and the
                    # touched barrier for ordinary/ambiguous outcomes. This is
                    # still a candle-level approximation, not tick execution.
                    exit_price=realised_trade_outcome.get("realised_exit_price")
                    if exit_price is None:
                        raise ForecastModelError("resolved_barrier_outcome_missing_exit_price")
                    sign=1.0 if selected_plan["direction"]=="BUY" else -1.0
                    gross_pips=float((float(exit_price)-reference)*sign*10000.0)
                    realised_trade_outcome["gross_pips_at_exit"] = gross_pips
                    realised_trade_outcome["round_trip_cost_assumption_pips"] = float(round_trip_cost_pips)
                    realised_trade_outcome["net_pips_at_exit"] = float(gross_pips-round_trip_cost_pips)
                    # Retain the previous field names for existing API clients;
                    # their values now reflect the observed OHLC exit, including gaps.
                    realised_trade_outcome["gross_pips_at_barrier"] = gross_pips
                    realised_trade_outcome["net_pips_at_barrier"] = float(gross_pips-round_trip_cost_pips)
                    realised_trade_outcome["legacy_pnl_field_note"] = "Legacy barrier field names are retained; values now use observed OHLC gap exits where applicable."
                    realised_trade_outcome["net_r_multiple"] = float(
                        (gross_pips-round_trip_cost_pips)/(stop_pips+round_trip_cost_pips)
                    )
                    realised_trade_outcome["fill_assumption"] = (
                        "OHLC_open_for_gaps_and_barrier_price_for_intrabar_touches; spread_commission_and_additional_slippage_are_assumed_separately"
                    )
            archive.append({
                "forecast_origin": origin.isoformat(),
                "training_last_candle_open": training.index[-1].isoformat(),
                "training_candle_count": int(len(training)),
                "reference_price": reference,
                "baseline_probability_up":baseline_probability_up,
                "baseline_probability_method":baseline_probability_method,
                "selected_model": fit["model"],
                "forecast_path": summary["path"],
                "simulation_method": (
                    "empirical_moving_block_bootstrap"
                    if fit.get("innovation_residuals") is not None
                    and np.asarray(fit.get("innovation_residuals"), dtype=float).size >= 30
                    else "gaussian_innovation_fallback"
                ),
                "technical_context": technical,
                "trade_plan": {
                    "signal": selected_plan["direction"] if selected_plan else "HOLD",
                    "status": "provisional_research_candidate" if selected_plan else "no_trade",
                    "selected": selected_plan,
                    "candidates": plans,
                    "stop_distance_pips": stop_pips,
                    "target_distance_pips": target_pips,
                    "round_trip_cost_assumption_pips": round_trip_cost_pips,
                    "first_touch_method": "empirical_atr_normalised_simulated_ohlc_ranges",
                },
                "decision_diagnostics": {
                    "terminal_probability_up": float(terminal["probability_up"]),
                    "recent_probability_next_bar_up": persistence,
                    "terminal_buy_gate_passed": bool(terminal_up_gate),
                    "terminal_sell_gate_passed": bool(terminal_down_gate),
                    "persistence_buy_gate_passed": bool(persistence_buy_gate),
                    "persistence_sell_gate_passed": bool(persistence_sell_gate),
                    "candidate_diagnostics": candidate_diagnostics,
                    "selected_direction": selected_plan["direction"] if selected_plan else None,
                },
                "realised_trade_outcome": realised_trade_outcome,
            })
        except Exception as exc:
            rejected.append({
                "origin": origin.isoformat(),
                "reason": f"{type(exc).__name__}: {str(exc)}",
            })

    if not archive:
        detail = "; ".join(item["reason"] for item in rejected[:3])
        raise ForecastModelError(
            "no_timestamped_walk_forward_forecasts_generated"
            + (f": {detail}" if detail else "")
        )
    actual = frame["close"].copy()
    actual.index = actual.index + delta
    evaluation = evaluate_walk_forward_archive(archive, actual)
    trade_rows = [
        item for item in archive
        if item.get("trade_plan", {}).get("selected") is not None
        and item.get("realised_trade_outcome") is not None
    ]
    outcome_counts = {
        name: sum(item["realised_trade_outcome"]["outcome"] == name for item in trade_rows)
        for name in ("tp_first", "tp_gap", "sl_first", "sl_gap", "sl_first_conservative_ambiguous", "unresolved")
    }
    scored_trades = sum(outcome_counts[name] for name in (
        "tp_first", "tp_gap", "sl_first", "sl_gap", "sl_first_conservative_ambiguous"
    ))
    conservative_wins = outcome_counts["tp_first"] + outcome_counts["tp_gap"]
    resolved_rows = [
        item for item in trade_rows
        if item["realised_trade_outcome"]["outcome"] != "unresolved"
    ]

    def _net_performance(cost_pips: float) -> dict[str, Any]:
        pnl = []
        for item in resolved_rows:
            outcome = item["realised_trade_outcome"]["outcome"]
            gross = item["realised_trade_outcome"].get("gross_pips_at_exit")
            if gross is None:
                continue
            pnl.append(float(gross - cost_pips))
        values = np.asarray(pnl, dtype=float)
        gains = float(values[values > 0].sum()) if values.size else 0.0
        losses = float(-values[values < 0].sum()) if values.size else 0.0
        return {
            "round_trip_cost_pips": float(cost_pips),
            "resolved_trade_count": int(values.size),
            "total_net_pips_at_exit": float(values.sum()) if values.size else None,
            "total_net_pips_at_barrier": float(values.sum()) if values.size else None,  # legacy alias
            "average_net_pips_per_resolved_trade": float(values.mean()) if values.size else None,
            "net_win_rate": float(np.mean(values > 0)) if values.size else None,
            "profit_factor": float(gains / losses) if losses > 0 else None,
            "profit_factor_status": (
                "computed" if losses > 0 else "no_resolved_losses" if gains > 0 else "no_resolved_gains_or_losses"
            ),
            "average_net_r_multiple": (
                float(np.mean([
                    values[i] / (
                        item["trade_plan"]["stop_distance_pips"] + cost_pips
                    )
                    for i, item in enumerate(resolved_rows)
                ])) if values.size else None
            ),
        }

    sensitivity_costs = sorted(set([0.0, float(round_trip_cost_pips), 2.0, 3.0, 5.0]))
    candidate_rejections = {
        direction: {
            reason: int(sum(
                reason in item.get("decision_diagnostics", {}).get("candidate_diagnostics", {}).get(direction, {}).get("rejection_reasons", [])
                for item in archive
            ))
            for reason in (
                "tp_probability_below_threshold",
                "net_reward_risk_below_threshold",
                "net_reward_non_positive",
            )
        }
        for direction in ("BUY", "SELL")
    }
    direction_gate_counts = {
        "terminal_buy_gate_passed": int(sum(item["decision_diagnostics"]["terminal_buy_gate_passed"] for item in archive)),
        "terminal_sell_gate_passed": int(sum(item["decision_diagnostics"]["terminal_sell_gate_passed"] for item in archive)),
        "persistence_buy_gate_passed": int(sum(item["decision_diagnostics"]["persistence_buy_gate_passed"] for item in archive)),
        "persistence_sell_gate_passed": int(sum(item["decision_diagnostics"]["persistence_sell_gate_passed"] for item in archive)),
    }
    trade_evaluation = {
        "selected_trade_count": int(len(trade_rows)),
        "candidate_rejection_counts": candidate_rejections,
        "direction_gate_pass_counts": direction_gate_counts,
        "no_trade_count": int(len(archive) - len(trade_rows)),
        "outcome_counts": outcome_counts,
        "conservative_tp_first_rate": (
            float(conservative_wins / scored_trades) if scored_trades else None
        ),
        "ambiguous_rate": (
            float(outcome_counts["sl_first_conservative_ambiguous"] / scored_trades)
            if scored_trades else None
        ),
        "configured_cost_performance": _net_performance(float(round_trip_cost_pips)),
        "cost_sensitivity": [_net_performance(cost) for cost in sensitivity_costs],
        "cost_sensitivity_note": (
            "Sensitivity re-scores the same selected trades at alternative round-trip costs; "
            "it does not re-run candidate selection at each cost. Opening gaps use the observed "
            "OHLC open; intrabar touches use the barrier price. Broker spread, commission and "
            "slippage beyond the observed candle gap remain assumptions."
        ),
        "interpretation": (
            "Opening gaps are scored at the candle open; same-candle double touches with an "
            "open between barriers are treated conservatively as stop losses. Unresolved outcomes "
            "are excluded from resolved-trade P&L and reported separately."
        ),
    }
    return {
        "status": "provisional" if evaluation["matched_forecast_points"] < 30 else "evaluated",
        "timeframe": tf,
        "horizon_bars": int(horizon_bars),
        "stride_bars": int(stride),
        "simulations_per_origin": int(simulations),
        "forecast_count": int(len(archive)),
        "selected_model_counts": {
            model: int(sum(item.get("selected_model") == model for item in archive))
            for model in sorted({str(item.get("selected_model")) for item in archive})
        },
        "rejected_origins": rejected,
        "archive": archive,
        "evaluation": evaluation,
        "trade_evaluation": trade_evaluation,
        "method": "expanding_window_point_in_time_fit_frozen_timestamped_paths_then_exact_close_timestamp_scoring_and_ohlc_trade_outcomes",
        "trading_enabled": False,
        "limitations": [
            "Each fit uses only the completed-candle prefix at its forecast origin.",
            "Future OHLC values are used only for realised scoring after the forecasts are frozen.",
            "Overlapping origins are statistically dependent; horizon-spaced origins are the default.",
            "Trade outcomes are scored on historical OHLC ranges; same-candle double touches are treated conservatively as ambiguous.",
        ],
    }
