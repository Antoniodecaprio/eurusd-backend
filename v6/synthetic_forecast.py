"""Synthetic-currency forecast challenger, isolated from the main V6 forecast.

Uses certified synthetic route candles as additional features, but direct EUR/USD
candles remain the supervised target and independent comparison series. Baseline
and augmented models share exactly the same origins and training cutoffs.
"""
from __future__ import annotations

from math import isfinite, sqrt
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


class SyntheticForecastError(ValueError):
    """Synthetic forecast data are invalid or cannot be aligned causally."""


def _normalise_direct(candles: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    if candles is None or candles.empty:
        raise SyntheticForecastError("direct_eurusd_candles_unavailable")
    frame = candles.copy()
    frame.columns = [str(column[-1] if isinstance(column, tuple) else column).strip().lower()
                     for column in frame.columns]
    if "time" in frame.columns:
        frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
        frame = frame.dropna(subset=["time"]).set_index("time")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise SyntheticForecastError("direct_candles_require_datetime_index")
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.index, utc=True, errors="coerce"))
    frame = frame.loc[~frame.index.isna()].sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    required = {"open", "high", "low", "close"}
    if not required.issubset(frame.columns):
        raise SyntheticForecastError("direct_candles_missing_ohlc")
    for name in required:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    numeric = frame[list(required)].to_numpy(dtype=float)
    valid = np.isfinite(numeric).all(axis=1) & (numeric > 0).all(axis=1)
    frame = frame.loc[valid].copy()
    if frame.empty:
        raise SyntheticForecastError("direct_candles_have_no_valid_ohlc")
    envelope = (
        (frame["high"] >= frame[["open", "close", "low"]].max(axis=1))
        & (frame["low"] <= frame[["open", "close", "high"]].min(axis=1))
    )
    frame = frame.loc[envelope]
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise SyntheticForecastError("direct_candle_index_not_strictly_ordered")
    interval = {"M15": pd.Timedelta(minutes=15), "H1": pd.Timedelta(hours=1)}.get(
        timeframe.strip().upper()
    )
    if interval is None:
        raise SyntheticForecastError("unsupported_direct_candle_timeframe")
    # OHLC is known only after the candle has closed; do not make the candle's
    # closing features appear available at its opening timestamp.
    frame.index = frame.index + interval
    return frame


def _synthetic_route_frame(
    route: str, rows: Sequence[Mapping[str, Any]], timeframe: str
) -> pd.DataFrame:
    eligible = [
        dict(row) for row in rows
        if row.get("model_eligible") is True and row.get("complete") is True
    ]
    if not eligible:
        return pd.DataFrame(columns=["close", "spread_bps"])
    frame = pd.DataFrame(eligible)
    if "time" not in frame or "close" not in frame:
        raise SyntheticForecastError(f"synthetic_route_missing_time_or_close:{route}")
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    spread_col = (
        "relative_spread_bps_median"
        if "relative_spread_bps_median" in frame
        else "relative_spread_bps"
    )
    frame["spread_bps"] = pd.to_numeric(
        frame[spread_col] if spread_col in frame else np.nan,
        errors="coerce",
    )
    frame = frame.dropna(subset=["time", "close"])
    frame = frame[np.isfinite(frame["close"]) & (frame["close"] > 0)]
    frame = frame.sort_values("time").drop_duplicates("time", keep="last")
    frame = frame.set_index("time")[["close", "spread_bps"]]
    interval = {"M15": pd.Timedelta(minutes=15), "H1": pd.Timedelta(hours=1)}.get(
        timeframe.strip().upper()
    )
    if interval is None:
        raise SyntheticForecastError("unsupported_synthetic_candle_timeframe")
    frame.index = frame.index + interval
    return frame


def _make_features(
    direct: pd.DataFrame,
    synthetic_by_route: Mapping[str, Sequence[Mapping[str, Any]]],
    timeframe: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    close = direct["close"].astype(float)
    log_close = np.log(close)
    ret1 = log_close.diff()
    baseline = pd.DataFrame(index=direct.index)
    baseline["direct_return_1"] = ret1
    baseline["direct_momentum_4"] = log_close.diff(4)
    baseline["direct_momentum_12"] = log_close.diff(12)
    baseline["direct_momentum_24"] = log_close.diff(24)
    baseline["direct_realised_volatility_8"] = ret1.rolling(8, min_periods=8).std()
    baseline["direct_realised_volatility_24"] = ret1.rolling(24, min_periods=24).std()
    baseline["direct_range_fraction"] = (
        (direct["high"] - direct["low"]) / direct["close"]
    )

    route_prices: dict[str, pd.Series] = {}
    route_returns: dict[str, pd.Series] = {}
    route_momentum_4: dict[str, pd.Series] = {}
    route_momentum_12: dict[str, pd.Series] = {}
    route_spreads: dict[str, pd.Series] = {}
    route_counts: dict[str, int] = {}
    for route in ("GBP", "JPY", "CHF"):
        rows = synthetic_by_route.get(route) or []
        route_frame = _synthetic_route_frame(route, rows, timeframe)
        route_counts[route] = len(route_frame)
        if route_frame.empty:
            continue
        route_close = route_frame["close"].reindex(direct.index)
        route_log = np.log(route_close.where(route_close > 0))
        route_prices[route] = route_log
        route_returns[route] = route_log.diff(1)
        route_momentum_4[route] = route_log.diff(4)
        route_momentum_12[route] = route_log.diff(12)
        route_spreads[route] = route_frame["spread_bps"].reindex(direct.index)

    if len(route_prices) < 2:
        raise SyntheticForecastError("at_least_two_certified_synthetic_routes_required")

    def cross_route_median(
        values: Mapping[str, pd.Series],
        *,
        minimum_routes: int = 2,
    ) -> tuple[pd.Series, pd.Series]:
        frame = pd.DataFrame(values, index=direct.index)
        coverage = frame.notna().sum(axis=1)
        robust_centre = frame.median(axis=1, skipna=True).where(coverage >= minimum_routes)
        return robust_centre, coverage.astype(float)

    route_log_frame = pd.DataFrame(route_prices, index=direct.index)
    route_level_median, route_level_coverage = cross_route_median(route_prices)
    route_return_median, route_return_coverage = cross_route_median(route_returns)
    route_momentum_4_median, route_momentum_4_coverage = cross_route_median(route_momentum_4)
    route_momentum_12_median, route_momentum_12_coverage = cross_route_median(route_momentum_12)
    route_spread_median, route_spread_coverage = cross_route_median(route_spreads)

    # Cross-path disagreement is a robust log-price MAD. It is only computed
    # when at least two independently reconstructed paths are present at that
    # exact completed-bar timestamp. No forward-fill or interpolation occurs.
    route_log_dispersion = (
        route_log_frame.sub(route_level_median, axis=0)
        .abs()
        .median(axis=1, skipna=True)
        .where(route_level_coverage >= 2)
    )
    return_frame = pd.DataFrame(route_returns, index=direct.index)
    route_return_dispersion = (
        return_frame.sub(route_return_median, axis=0)
        .abs()
        .median(axis=1, skipna=True)
        .where(route_return_coverage >= 2)
    )

    augmented_parts: dict[str, pd.Series] = {
        "synthetic_route_return_1_median": route_return_median,
        "synthetic_route_return_1_dispersion": route_return_dispersion,
        "synthetic_route_momentum_4_median": route_momentum_4_median,
        "synthetic_route_momentum_12_median": route_momentum_12_median,
        "synthetic_route_spread_bps_median": route_spread_median,
        "synthetic_route_log_dispersion": route_log_dispersion,
        "synthetic_route_coverage": route_level_coverage,
        "synthetic_route_return_coverage": route_return_coverage,
        "synthetic_route_momentum_4_coverage": route_momentum_4_coverage,
        "synthetic_route_momentum_12_coverage": route_momentum_12_coverage,
        "synthetic_route_spread_coverage": route_spread_coverage,
    }
    augmented = pd.concat(
        [baseline, pd.DataFrame(augmented_parts, index=direct.index)],
        axis=1,
    )
    diagnostics = {
        "certified_route_counts": route_counts,
        "routes_used": sorted(route_prices),
        "source_independence_status": "not_verified_by_provider_labels",
        "alignment_policy": "exact_bucket_close_timestamp_no_forward_fill",
        "feature_aggregation": "rowwise_median_and_mad_minimum_two_routes",
    }
    return baseline, augmented, diagnostics


def _fit_probability(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> float:
    if len(y_train) == 0:
        raise SyntheticForecastError("empty_training_labels")
    prevalence = float(np.mean(y_train))
    if len(np.unique(y_train)) < 2:
        return float(np.clip(prevalence, 0.001, 0.999))
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.25, max_iter=500, solver="lbfgs"),
    )
    model.fit(x_train, y_train)
    return float(np.clip(model.predict_proba(x_test)[0, 1], 0.001, 0.999))


def _hac_mean_diagnostic(values: Sequence[float], maximum_lag: int = 5) -> dict[str, float | int | None]:
    """Newey-West HAC diagnostic for paired OOS loss differences.

    It is descriptive, not a promotion test; small samples and regime changes
    make asymptotic normal approximations fragile.
    """
    sample = np.asarray(values, dtype=float)
    n = int(sample.size)
    if n < 3 or not np.isfinite(sample).all():
        return {"mean": float(np.mean(sample)) if n else None, "hac_standard_error": None,
                "hac_z": None, "lag": 0, "n": n}
    demeaned = sample - float(np.mean(sample))
    lag = max(0, min(int(maximum_lag), n // 4))
    long_run_variance = float(np.dot(demeaned, demeaned) / n)
    for k in range(1, lag + 1):
        covariance = float(np.dot(demeaned[k:], demeaned[:-k]) / n)
        weight = 1.0 - k / (lag + 1.0)
        long_run_variance += 2.0 * weight * covariance
    standard_error = sqrt(max(long_run_variance, 0.0) / n)
    mean_value = float(np.mean(sample))
    return {
        "mean": mean_value,
        "hac_standard_error": standard_error,
        "hac_z": mean_value / standard_error if standard_error > 0 else None,
        "lag": lag,
        "n": n,
    }


def fit_synthetic_challenger(
    direct_candles: pd.DataFrame,
    synthetic_by_route: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    horizon_bars: int = 4,
    timeframe: str = "M15",
    minimum_training_size: int = 220,
    minimum_oos_origins: int = 20,
    maximum_oos_origins: int = 40,
) -> dict[str, Any]:
    """Compare direct-only and direct+synthetic probability models chronologically.

    The supervised target always comes from the direct EUR/USD holdout series.
    Both candidates share timestamps, labels, training cutoffs and validation
    origins. This is a research challenger and never changes main V6 forecasts.
    """
    tf = str(timeframe).strip().upper()
    horizon = int(horizon_bars)
    if tf not in {"M15", "H1"} or not 1 <= horizon <= 240:
        return {"status": "unavailable", "reason": "unsupported_timeframe_or_horizon"}
    if minimum_training_size < 40 or minimum_oos_origins < 3:
        raise ValueError("validation size controls are too small")
    direct = _normalise_direct(direct_candles, tf)
    baseline_features, augmented_features, data_diagnostics = _make_features(
        direct, synthetic_by_route, tf
    )
    log_close = np.log(direct["close"])
    target_return = log_close.shift(-horizon) - log_close
    # Preserve immature future outcomes as NaN; comparison with NaN alone
    # would otherwise become False and silently label the tail as "down".
    target_direction = (target_return > 0.0).where(target_return.notna()).astype(float)

    baseline_valid = baseline_features.replace([np.inf, -np.inf], np.nan).dropna()
    augmented_valid = augmented_features.replace([np.inf, -np.inf], np.nan).dropna()
    # Fair comparison requires the identical timestamp intersection.
    common_index = baseline_valid.index.intersection(augmented_valid.index).sort_values()
    if common_index.empty:
        return {"status": "warming", "reason": "no_exact_feature_intersection",
                "diagnostics": data_diagnostics}
    x_base_frame = baseline_valid.loc[common_index]
    x_aug_frame = augmented_valid.loc[common_index]
    y_values = target_direction.reindex(common_index).to_numpy(dtype=float)
    matured = np.isfinite(y_values)
    direct_positions = direct.index.get_indexer(common_index)
    if np.any(direct_positions < 0):
        raise SyntheticForecastError("feature_timestamp_not_in_direct_target_index")
    if int(matured.sum()) < minimum_training_size + minimum_oos_origins:
        return {
            "status": "warming",
            "reason": "insufficient_matured_direct_target_rows",
            "matured_rows": int(matured.sum()),
            "minimum_training_size": minimum_training_size,
            "minimum_oos_origins": minimum_oos_origins,
            "diagnostics": data_diagnostics,
            "promotion_authorized": False,
            "main_forecast_modified": False,
            "trading_enabled": False,
        }

    eligible = [
        index for index, position in enumerate(direct_positions)
        if matured[index] and position >= minimum_training_size
        and (position + horizon) < len(direct)
    ]
    origin_indices: list[int] = []
    last_origin = -10**12
    for index in eligible:
        position = int(direct_positions[index])
        if position - last_origin >= horizon:
            origin_indices.append(index)
            last_origin = position
    if len(origin_indices) > maximum_oos_origins:
        selection = np.linspace(
            0, len(origin_indices) - 1, maximum_oos_origins
        ).round().astype(int)
        origin_indices = [origin_indices[index] for index in np.unique(selection)]

    baseline_probabilities: list[float] = []
    augmented_probabilities: list[float] = []
    outcomes: list[int] = []
    origins: list[str] = []
    paired_brier_improvements: list[float] = []
    paired_logloss_improvements: list[float] = []
    for row_index in origin_indices:
        origin_position = int(direct_positions[row_index])
        # Match V6 currency model's strict matured-label rule:
        # train label endpoint t+H must be strictly before origin T.
        train_mask = matured & ((direct_positions + horizon) < origin_position)
        if int(train_mask.sum()) < minimum_training_size:
            continue
        y_train = y_values[train_mask].astype(int)
        y_test = int(y_values[row_index])
        base_probability = _fit_probability(
            x_base_frame.to_numpy(dtype=float)[train_mask],
            y_train,
            x_base_frame.iloc[row_index].to_numpy(dtype=float).reshape(1, -1),
        )
        augmented_probability = _fit_probability(
            x_aug_frame.to_numpy(dtype=float)[train_mask],
            y_train,
            x_aug_frame.iloc[row_index].to_numpy(dtype=float).reshape(1, -1),
        )
        baseline_probabilities.append(base_probability)
        augmented_probabilities.append(augmented_probability)
        outcomes.append(y_test)
        origins.append(common_index[row_index].isoformat())
        paired_brier_improvements.append(
            (base_probability - y_test) ** 2 - (augmented_probability - y_test) ** 2
        )
        base_p = float(np.clip(base_probability, 1e-12, 1 - 1e-12))
        synth_p = float(np.clip(augmented_probability, 1e-12, 1 - 1e-12))
        paired_logloss_improvements.append(
            -(y_test * np.log(base_p) + (1-y_test) * np.log(1-base_p))
            + (y_test * np.log(synth_p) + (1-y_test) * np.log(1-synth_p))
        )

    n_oos = len(outcomes)
    if n_oos:
        from .synthetic_validation import score_directional_probabilities
        base_scores = score_directional_probabilities(
            baseline_probabilities, outcomes, baseline_probability=0.5
        )
        augmented_scores = score_directional_probabilities(
            augmented_probabilities, outcomes, baseline_probability=0.5
        )
        brier_hac = _hac_mean_diagnostic(paired_brier_improvements)
        logloss_hac = _hac_mean_diagnostic(paired_logloss_improvements)
    else:
        base_scores = augmented_scores = None
        brier_hac = logloss_hac = None

    enough_oos = n_oos >= minimum_oos_origins
    current_probability = None
    current_origin = common_index[-1]
    now_utc = pd.Timestamp.now(tz="UTC")
    current_input_age_seconds = max(
        0.0, (now_utc - current_origin).total_seconds()
    )
    # Historical OOS scores remain valid research diagnostics when the latest
    # direct candle is stale, but no current probability should be emitted.
    # These limits are operational freshness thresholds, not market calendars.
    maximum_current_input_age_seconds = {
        "M15": 60.0 * 60.0,
        "H1": 4.0 * 60.0 * 60.0,
    }[tf]
    current_input_fresh = (
        current_input_age_seconds <= maximum_current_input_age_seconds
    )
    current_probability_status = (
        "stale_direct_input" if not current_input_fresh
        else "current_feature_alignment_unavailable"
    )
    if (
        enough_oos
        and current_input_fresh
        and current_origin == direct.index[-1]
        and int(matured.sum()) >= minimum_training_size
    ):
        current_position = int(direct.index.get_indexer([current_origin])[0])
        full_train = matured & ((direct_positions + horizon) < current_position)
        if int(full_train.sum()) >= minimum_training_size:
            current_probability = _fit_probability(
                x_aug_frame.to_numpy(dtype=float)[full_train],
                y_values[full_train].astype(int),
                x_aug_frame.iloc[-1].to_numpy(dtype=float).reshape(1, -1),
            )
            current_probability_status = "available_research_challenger_only"
    elif not enough_oos:
        current_probability_status = "insufficient_oos_origins"
    elif int(matured.sum()) < minimum_training_size:
        current_probability_status = "insufficient_matured_training"

    brier_improvement = (
        base_scores["brier_score"] - augmented_scores["brier_score"]
        if n_oos and base_scores and augmented_scores else None
    )
    logloss_improvement = (
        base_scores["log_loss"] - augmented_scores["log_loss"]
        if n_oos and base_scores and augmented_scores else None
    )
    return {
        "status": "research_challenger_evaluated" if enough_oos else "insufficient_oos_origins",
        "timeframe": tf,
        "horizon_bars": horizon,
        "direct_target": "future_direct_EURUSD_log_return_direction",
        "validation_origins": origins,
        "oos_origin_count": n_oos,
        "minimum_oos_origins": minimum_oos_origins,
        "baseline_direct_only": base_scores,
        "challenger_direct_plus_synthetic": augmented_scores,
        "paired_improvements": {
            "brier_improvement_positive_favours_synthetic": brier_improvement,
            "log_loss_improvement_positive_favours_synthetic": logloss_improvement,
            "brier_loss_difference_hac": brier_hac,
            "log_loss_difference_hac": logloss_hac,
        },
        "current_synthetic_challenger_probability_up": current_probability,
        "current_probability_status": current_probability_status,
        "current_probability_origin": current_origin.isoformat(),
        "current_input_age_seconds": current_input_age_seconds,
        "maximum_current_input_age_seconds": maximum_current_input_age_seconds,
        "current_input_fresh": current_input_fresh,
        "data_diagnostics": data_diagnostics,
        "interpretation": (
            "Paired chronological research comparison. New synthetic features are not "
            "promoted based on this single run; source independence, longer OOS history, "
            "regime stability and forecast calibration must also be established."
        ),
        "promotion_authorized": False,
        "main_forecast_modified": False,
        "trading_enabled": False,
    }
