"""Dependency-light validation utilities for synthetic candles and V6 probabilities.

These functions score already-created forecasts and candles. They do not fit
models, tune thresholds on the test set, or select a preferred price source.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import ceil, isfinite, log, sqrt
from statistics import median
from typing import Iterable, Mapping, Sequence


class SyntheticValidationError(ValueError):
    """Invalid validation observations or forecast probabilities."""


def _nearest_rank(values: Sequence[float], probability: float) -> float:
    if not values:
        raise SyntheticValidationError("cannot calculate a quantile from no values")
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, ceil(probability * len(ordered)) - 1))]


def compare_candle_series(
    left: Iterable[Mapping[str, object]],
    right: Iterable[Mapping[str, object]],
    *,
    pip_size: float = 0.0001,
    tolerance_pips: float | None = None,
) -> dict[str, object]:
    """Compare two candle series on exact timestamps; never interpolate or merge."""
    if not isfinite(pip_size) or pip_size <= 0:
        raise SyntheticValidationError("pip_size must be finite and positive")
    if tolerance_pips is not None and (not isfinite(tolerance_pips) or tolerance_pips < 0):
        raise SyntheticValidationError("tolerance_pips must be finite and non-negative")

    def index(rows: Iterable[Mapping[str, object]]) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for row in rows:
            raw_stamp = str(row.get("time", "")).strip()
            if not raw_stamp:
                raise SyntheticValidationError("each candle requires a timestamp")
            try:
                parsed = datetime.fromisoformat(raw_stamp.replace("Z", "+00:00"))
                if parsed.tzinfo is None or parsed.utcoffset() is None:
                    raise ValueError("naive timestamp")
                stamp = parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
            except ValueError as exc:
                raise SyntheticValidationError(f"invalid timezone-aware candle timestamp: {raw_stamp}") from exc
            if stamp in result:
                raise SyntheticValidationError(f"duplicate candle timestamp: {stamp}")
            values: dict[str, float] = {}
            for field in ("open", "high", "low", "close"):
                try:
                    value = float(row[field])
                except (KeyError, TypeError, ValueError) as exc:
                    raise SyntheticValidationError(f"invalid {field} at {stamp}") from exc
                if not isfinite(value) or value <= 0:
                    raise SyntheticValidationError(f"non-finite or non-positive {field} at {stamp}")
                values[field] = value
            if values["high"] < max(values["open"], values["close"], values["low"]):
                raise SyntheticValidationError(f"invalid OHLC high at {stamp}")
            if values["low"] > min(values["open"], values["close"], values["high"]):
                raise SyntheticValidationError(f"invalid OHLC low at {stamp}")
            result[stamp] = values
        return result

    a, b = index(left), index(right)
    common = sorted(set(a).intersection(b))
    fields: dict[str, dict[str, float]] | None = {} if common else None
    for field in (("open", "high", "low", "close") if common else ()):
        errors = [(a[t][field] - b[t][field]) / pip_size for t in common]
        absolute = [abs(x) for x in errors]
        fields[field] = {
            "bias_pips": sum(errors) / len(errors),
            "mae_pips": sum(absolute) / len(absolute),
            "rmse_pips": sqrt(sum(x * x for x in errors) / len(errors)),
            "median_absolute_error_pips": median(absolute),
            "p90_absolute_error_pips": _nearest_rank(absolute, 0.9),
            "max_absolute_error_pips": max(absolute),
            "above_tolerance_count": (
                sum(x > tolerance_pips for x in absolute) if tolerance_pips is not None else 0
            ),
        }
    return {
        "status": "compared" if common else "no_exact_timestamp_matches",
        "matched_candles": len(common),
        "left_candles": len(a),
        "right_candles": len(b),
        "left_match_coverage": len(common) / len(a) if a else 0.0,
        "right_match_coverage": len(common) / len(b) if b else 0.0,
        "difference_convention": "left minus right",
        "tolerance_pips": tolerance_pips,
        "ohlc": fields,
    }


def score_directional_probabilities(
    probabilities: Sequence[float],
    outcomes: Sequence[int],
    *,
    bins: int = 10,
    epsilon: float = 1e-12,
    baseline_probability: float | None = None,
) -> dict[str, object]:
    """Return Brier score, log loss, climatology skill and reliability bins.

    Each outcome is 1 for up and 0 for not-up. Bins are equal-width and include
    p=1 in the final bin. This is a diagnostic summary, not a significance test.
    """
    if len(probabilities) != len(outcomes) or not probabilities:
        raise SyntheticValidationError("probabilities and outcomes must have equal non-zero length")
    if bins < 1 or not (0 < epsilon < 0.5):
        raise SyntheticValidationError("invalid bin count or log-loss epsilon")
    if baseline_probability is not None:
        baseline_probability = float(baseline_probability)
        if not isfinite(baseline_probability) or not 0 <= baseline_probability <= 1:
            raise SyntheticValidationError("baseline_probability must be finite and in [0, 1]")
    ps: list[float] = []
    ys: list[int] = []
    for p, y in zip(probabilities, outcomes):
        p = float(p)
        if not isfinite(p) or not 0 <= p <= 1:
            raise SyntheticValidationError("probabilities must be finite and in [0, 1]")
        if y not in (0, 1):
            raise SyntheticValidationError("outcomes must be binary 0/1")
        ps.append(p)
        ys.append(int(y))
    n = len(ps)
    prevalence = sum(ys) / n
    brier = sum((p - y) ** 2 for p, y in zip(ps, ys)) / n
    clipped = [min(1.0 - epsilon, max(epsilon, p)) for p in ps]
    logloss = -sum(
        y * log(p) + (1 - y) * log(1 - p)
        for p, y in zip(clipped, ys)
    ) / n
    # The test-set prevalence is known only after outcomes mature. It must not
    # be used as a real-time forecast baseline. Accept a baseline fixed at origin.
    baseline_brier = (
        sum((baseline_probability - y) ** 2 for y in ys) / n
        if baseline_probability is not None else None
    )
    skill = (
        1.0 - brier / baseline_brier
        if baseline_brier is not None and baseline_brier > 0 else None
    )
    calibration = []
    for i in range(bins):
        lower, upper = i / bins, (i + 1) / bins
        members = [
            (p, y) for p, y in zip(ps, ys)
            if (lower <= p < upper) or (i == bins - 1 and lower <= p <= upper)
        ]
        calibration.append({
            "bin_lower": lower, "bin_upper": upper, "count": len(members),
            "mean_predicted_probability": sum(p for p, _ in members) / len(members) if members else None,
            "observed_frequency": sum(y for _, y in members) / len(members) if members else None,
        })
    nonempty_bins = [row for row in calibration if row["count"] > 0]
    ece = sum(
        row["count"] / n
        * abs(row["mean_predicted_probability"] - row["observed_frequency"])
        for row in nonempty_bins
    )
    max_calibration_error = max(
        (abs(row["mean_predicted_probability"] - row["observed_frequency"])
         for row in nonempty_bins),
        default=None,
    )
    return {
        "observations": n,
        "up_prevalence": prevalence,
        "baseline_probability": baseline_probability,
        "brier_score": brier,
        "log_loss": logloss,
        "brier_skill_vs_baseline": skill,
        "brier_skill_vs_climatology": skill,
        "expected_calibration_error": ece,
        "max_calibration_error": max_calibration_error,
        "calibration_bins": calibration,
    }


def rolling_origin_splits(
    n_observations: int,
    *,
    minimum_training_size: int,
    horizon: int,
    step: int | None = None,
    label_horizon: int | None = None,
    purge_gap: int | None = None,
) -> list[dict[str, int]]:
    """Create expanding folds and purge training labels that reach the test origin.

    horizon is the test-block length. label_horizon is the number of future bars
    needed to resolve each training target. For an H-bar return target, a
    training row at t is usable at origin T only when t+H <= T. Training labels must mature strictly before the test origin, matching the
    V6 currency-forecast training cutoff, so H rows are purged.
    """
    if n_observations < 1 or minimum_training_size < 1 or horizon < 1:
        raise SyntheticValidationError("sample size, training size and horizon must be positive")
    target_horizon = horizon if label_horizon is None else label_horizon
    if target_horizon < 1:
        raise SyntheticValidationError("label_horizon must be positive")
    minimum_gap = target_horizon
    gap = minimum_gap if purge_gap is None else purge_gap
    if gap < minimum_gap:
        raise SyntheticValidationError("purge_gap cannot be smaller than label_horizon")
    stride = horizon if step is None else step
    if stride < 1:
        raise SyntheticValidationError("step must be positive")
    folds = []
    origin = minimum_training_size + gap
    # Every test target must also be fully matured inside the observed sample.
    # Last test row is test_end_exclusive - 1; its target endpoint must be < n.
    while origin + horizon + target_horizon - 1 < n_observations:
        train_end = origin - gap
        if train_end >= minimum_training_size:
            folds.append({
                "train_start": 0,
                "train_end_exclusive": train_end,
                "test_start": origin,
                "test_end_exclusive": origin + horizon,
                "purge_gap": gap,
                "label_horizon": target_horizon,
                "test_windows_overlap": stride < horizon,
                "training_label_endpoint_rule": "strictly_before_test_origin",
            })
        origin += stride
    return folds


def score_prediction_intervals(
    actual: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    nominal_coverage: float = 0.90,
) -> dict[str, float]:
    """Evaluate central prediction intervals using coverage, width and interval score."""
    if not actual or len(actual) != len(lower) or len(actual) != len(upper):
        raise SyntheticValidationError("actual, lower and upper must have equal non-zero length")
    if not (0 < nominal_coverage < 1):
        raise SyntheticValidationError("nominal_coverage must be between zero and one")
    ys, los, his = [], [], []
    for y, lo, hi in zip(actual, lower, upper):
        y, lo, hi = float(y), float(lo), float(hi)
        if not all(isfinite(x) for x in (y, lo, hi)) or lo > hi:
            raise SyntheticValidationError("interval values must be finite with lower <= upper")
        ys.append(y)
        los.append(lo)
        his.append(hi)
    alpha = 1.0 - nominal_coverage
    widths = [hi - lo for lo, hi in zip(los, his)]
    scores = [
        (hi - lo)
        + (2.0 / alpha) * (lo - y) if y < lo else
        (hi - lo)
        + (2.0 / alpha) * (y - hi) if y > hi else
        (hi - lo)
        for y, lo, hi in zip(ys, los, his)
    ]
    covered = [lo <= y <= hi for y, lo, hi in zip(ys, los, his)]
    return {
        "observations": float(len(ys)),
        "nominal_coverage": nominal_coverage,
        "empirical_coverage": sum(covered) / len(covered),
        "mean_interval_width": sum(widths) / len(widths),
        "mean_interval_score": sum(scores) / len(scores),
        "coverage_error": sum(covered) / len(covered) - nominal_coverage,
    }



def propagate_two_leg_log_return_variance(
    first_variance: float,
    second_variance: float,
    covariance: float,
    *,
    second_leg_sign: int,
) -> float:
    """Propagate component log-return variance through a product or ratio.

    If r_cross = r_1 + s*r_2, then Var(r_cross) =
    Var(r_1) + Var(r_2) + 2*s*Cov(r_1,r_2), where s=+1 for a product
    cross (EURGBP * GBPUSD) and s=-1 for a ratio cross (EURJPY / USDJPY).
    """
    values = (float(first_variance), float(second_variance), float(covariance))
    if not all(isfinite(x) for x in values):
        raise SyntheticValidationError("variance and covariance inputs must be finite")
    v1, v2, cov = values
    if v1 < 0 or v2 < 0:
        raise SyntheticValidationError("component variances must be non-negative")
    if second_leg_sign not in (-1, 1):
        raise SyntheticValidationError("second_leg_sign must be +1 or -1")
    covariance_bound = sqrt(v1 * v2)
    if abs(cov) > covariance_bound + 1e-12:
        raise SyntheticValidationError("covariance violates the two-variable PSD bound")
    result = v1 + v2 + 2.0 * second_leg_sign * cov
    if result < -1e-12:
        raise SyntheticValidationError("propagated variance is materially negative")
    return max(0.0, result)
