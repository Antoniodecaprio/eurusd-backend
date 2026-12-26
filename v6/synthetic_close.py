"""Timestamp-exact synthetic EUR/USD close proxies from completed component bars.

This is intentionally not an OHLC candle builder. It constructs only cross-rate
close observations from exact common component bar timestamps. It does not
claim bid/ask, tradeability, intrabar highs/lows, independent source truth, or
model eligibility.
"""
from __future__ import annotations

from datetime import timedelta
from math import isfinite, log, sqrt
from statistics import median
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .synthetic_archive import persist_synthetic_close_series

ROUTES = {
    "GBP": {
        "pairs": ("EURGBP", "GBPUSD"),
        "formula": "EURGBP_close * GBPUSD_close",
        "operation": "multiply",
        "interval_seconds": {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400},
    },
    "JPY": {
        "pairs": ("EURJPY", "USDJPY"),
        "formula": "EURJPY_close / USDJPY_close",
        "operation": "divide",
        "interval_seconds": {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400},
    },
    "CHF": {
        "pairs": ("EURCHF", "USDCHF"),
        "formula": "EURCHF_close / USDCHF_close",
        "operation": "divide",
        "interval_seconds": {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400},
    },
}


class SyntheticCloseError(ValueError):
    """Invalid component pair history or synthetic close construction."""


def _clean_close(series: pd.Series, pair: str) -> pd.Series:
    if not isinstance(series, pd.Series) or series.empty:
        return pd.Series(dtype=float, name=pair)
    values = pd.to_numeric(series, errors="coerce").copy()
    values.index = pd.DatetimeIndex(pd.to_datetime(values.index, utc=True, errors="coerce"))
    values = values[~values.index.isna()]
    values = values[~values.index.duplicated(keep="last")].sort_index()
    values = values.where(np.isfinite(values) & (values > 0)).dropna()
    values.name = pair
    return values.astype(float)


def _family(metadata: Mapping[str, Any] | None) -> tuple[str, str]:
    if not metadata:
        return "unknown_archived_provider", "unknown"
    provider = str(metadata.get("provider") or metadata.get("source") or "unknown").strip()
    family = str(metadata.get("provider_family") or provider or "unknown").strip().lower()
    independence = str(metadata.get("independence_status") or "unknown")
    return family, independence


def _error_metrics(left: pd.Series, right: pd.Series, pip_size: float) -> dict[str, Any]:
    common = left.index.intersection(right.index).sort_values()
    if common.empty:
        return {"status": "no_exact_timestamp_matches", "matched_bars": 0}
    differences = (left.reindex(common).to_numpy() - right.reindex(common).to_numpy()) / pip_size
    absolute = np.abs(differences)
    return {
        "status": "compared",
        "matched_bars": int(len(common)),
        "bias_pips": float(np.mean(differences)),
        "mae_pips": float(np.mean(absolute)),
        "rmse_pips": float(np.sqrt(np.mean(differences ** 2))),
        "median_absolute_error_pips": float(np.median(absolute)),
        "p90_absolute_error_pips": float(np.quantile(absolute, 0.9)),
        "max_absolute_error_pips": float(np.max(absolute)),
    }


def build_synthetic_close_routes(
    histories: Mapping[str, pd.Series],
    pair_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    timeframe: str,
    direct_candles: pd.DataFrame | None = None,
    pip_size: float = 0.0001,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Build GBP, JPY and CHF close-only crosses using exact timestamp overlap.

    Component timestamps are assumed to refer to completed bar-open times,
    matching the V6 pair adapters. We retain both bar_open_time and an
    estimated bar_end_time. This does not prove when a delayed historical bar
    was actually received by V6.
    """
    tf = str(timeframe).strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise SyntheticCloseError(f"unsupported_timeframe:{tf}")
    if not isfinite(float(pip_size)) or pip_size <= 0:
        raise SyntheticCloseError("pip_size_must_be_positive")
    metadata_by_pair = pair_metadata or {}
    intervals = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
    interval = pd.Timedelta(seconds=intervals[tf])
    routes: dict[str, pd.DataFrame] = {}
    route_diagnostics: dict[str, Any] = {}
    direct_close = None

    if direct_candles is not None and not direct_candles.empty and "close" in direct_candles:
        direct_close = _clean_close(direct_candles["close"], "EURUSD_DIRECT")

    for route_name, spec in ROUTES.items():
        first_pair, second_pair = spec["pairs"]
        first = _clean_close(histories.get(first_pair), first_pair)
        second = _clean_close(histories.get(second_pair), second_pair)
        common = first.index.intersection(second.index).sort_values()
        if common.empty:
            route_diagnostics[route_name] = {
                "status": "missing_exact_pair_overlap",
                "component_pairs": [first_pair, second_pair],
                "first_pair_bars": int(len(first)),
                "second_pair_bars": int(len(second)),
                "matched_bars": 0,
            }
            continue

        a = first.reindex(common).to_numpy(dtype=float)
        b = second.reindex(common).to_numpy(dtype=float)
        close = a * b if spec["operation"] == "multiply" else a / b
        valid = np.isfinite(close) & (close > 0)
        common = common[valid]
        close = close[valid]
        if len(common) < 2:
            route_diagnostics[route_name] = {
                "status": "insufficient_exact_pair_overlap",
                "component_pairs": [first_pair, second_pair],
                "matched_bars": int(len(common)),
            }
            continue

        close_series = pd.Series(close, index=common, name=f"synthetic_eurusd_close_{route_name.lower()}")
        log_close = np.log(close_series)
        log_return = log_close.diff()
        available = common + interval
        first_family, first_independence = _family(metadata_by_pair.get(first_pair))
        second_family, second_independence = _family(metadata_by_pair.get(second_pair))
        same_family = first_family == second_family
        source_signature = f"{first_family}+{second_family}"
        direct_metrics = (
            _error_metrics(close_series, direct_close, pip_size)
            if direct_close is not None else {"status": "direct_eurusd_not_supplied", "matched_bars": 0}
        )
        rows = pd.DataFrame({
            "bar_open_time": common,
            "estimated_bar_end_time": available,
            "close_proxy": close_series.to_numpy(dtype=float),
            "log_close": log_close.to_numpy(dtype=float),
            "log_return": log_return.to_numpy(dtype=float),
            "component_pair_1": first_pair,
            "component_pair_2": second_pair,
            "component_source_family_1": first_family,
            "component_source_family_2": second_family,
            "source_signature": source_signature,
            "source_independence_status": (
                "shared_provider_family" if same_family
                else "different_provider_families_independence_unverified"
            ),
            "component_timestamp_semantics": "provider_bar_open_time_assumed",
            "receipt_timestamp_verified": False,
            "price_semantics": "synthetic_cross_of_completed_component_bar_closes",
            "has_bid_ask": False,
            "has_intrabar_ohlc": False,
            "model_eligible": False,
        }, index=common)
        routes[route_name] = rows
        route_diagnostics[route_name] = {
            "status": "available",
            "component_pairs": [first_pair, second_pair],
            "component_source_families": [first_family, second_family],
            "component_independence_metadata": [first_independence, second_independence],
            "source_signature": source_signature,
            "source_independence_status": (
                "shared_provider_family" if same_family
                else "different_provider_families_independence_unverified"
            ),
            "formula": spec["formula"],
            "matched_bars": int(len(rows)),
            "first_bar_open_time": common[0].isoformat(),
            "last_bar_open_time": common[-1].isoformat(),
            "estimated_latest_bar_end_time": available[-1].isoformat(),
            "direct_eurusd_close_comparison": direct_metrics,
            "price_semantics": "synthetic_cross_of_completed_component_bar_closes",
            "intrabar_ohlc_available": False,
            "bid_ask_available": False,
            "receipt_timing_verified": False,
            "model_eligible": False,
        }

    route_comparison: dict[str, Any] = {"status": "unavailable", "matched_bars": 0}
    if len(routes) >= 2:
        common_index = None
        for frame in routes.values():
            common_index = frame.index if common_index is None else common_index.intersection(frame.index)
        common_index = common_index.sort_values() if common_index is not None else pd.DatetimeIndex([])
        if len(common_index):
            aligned = pd.DataFrame({
                name: frame.loc[common_index, "close_proxy"]
                for name, frame in routes.items()
            })
            low = aligned.min(axis=1)
            high = aligned.max(axis=1)
            spread_pips = (high - low) / pip_size
            route_comparison = {
                "status": "compared_exact_timestamps",
                "matched_bars": int(len(common_index)),
                "mean_route_close_range_pips": float(spread_pips.mean()),
                "median_route_close_range_pips": float(spread_pips.median()),
                "p90_route_close_range_pips": float(spread_pips.quantile(0.9)),
                "max_route_close_range_pips": float(spread_pips.max()),
                "first_common_bar_open_time": common_index[0].isoformat(),
                "last_common_bar_open_time": common_index[-1].isoformat(),
                "source_independence_status": "not_established_by_route_diversity",
            }

    return routes, {
        "timeframe": tf,
        "routes": route_diagnostics,
        "route_comparison": route_comparison,
        "route_count_available": int(len(routes)),
        "price_semantics": "close_only_proxy_not_synthetic_ohlc",
        "estimated_bar_close_time": "bar_open_time_plus_nominal_timeframe",
        "receipt_timing_verified": False,
        "model_eligible": False,
        "limitations": [
            "component bars are aligned on exact timestamps; no forward fill or interpolation",
            "provider timestamps are assumed to be completed-bar open times",
            "bar end is estimated from nominal timeframe and is not provider receipt time",
            "no synthetic intrabar high, low, open or bid/ask is inferred",
            "route diversity does not establish provider or upstream source independence",
            "direct-price comparison is reconstruction consistency, not independent accuracy proof",
        ],
    }


def persist_new_synthetic_close_rows(
    routes: Mapping[str, pd.DataFrame],
    timeframe: str,
    *,
    lookback_revision_bars: int = 2,
    store: Any | None = None,
) -> dict[str, Any]:
    """Persist only a bounded revision overlap and new close-proxy rows per route."""
    from .synthetic_archive import persist_synthetic_close_series, load_synthetic_close_series

    result: dict[str, Any] = {}
    for route_name, frame in routes.items():
        if frame is None or frame.empty:
            result[route_name] = {"status": "no_rows"}
            continue
        existing = load_synthetic_close_series(
            route_name, timeframe, limit=1000, store=store
        )
        if existing:
            last_stamp = pd.to_datetime(existing[-1]["bar_open_time"], utc=True)
            start_position = max(0, int(frame.index.searchsorted(last_stamp)) - max(0, lookback_revision_bars))
            frame_to_save = frame.iloc[start_position:]
        else:
            frame_to_save = frame
        if frame_to_save.empty:
            result[route_name] = {"status": "up_to_date"}
            continue
        observations: list[dict[str, Any]] = []
        for bar_open, row in frame_to_save.iterrows():
            log_return_value = row.get("log_return")
            observations.append({
                "bar_open_time": pd.Timestamp(bar_open).isoformat().replace("+00:00", "Z"),
                "estimated_bar_end_time": pd.Timestamp(
                    row["estimated_bar_end_time"]
                ).isoformat().replace("+00:00", "Z"),
                "close_proxy": float(row["close_proxy"]),
                "log_close": float(row["log_close"]),
                "log_return": (
                    float(log_return_value)
                    if log_return_value is not None and np.isfinite(log_return_value)
                    else None
                ),
                "component_pair_1": str(row["component_pair_1"]),
                "component_pair_2": str(row["component_pair_2"]),
                "component_source_family_1": str(row["component_source_family_1"]),
                "component_source_family_2": str(row["component_source_family_2"]),
                "source_signature": str(row["source_signature"]),
                "source_independence_status": str(row["source_independence_status"]),
                "component_timestamp_semantics": str(row["component_timestamp_semantics"]),
                "receipt_timestamp_verified": False,
                "price_semantics": "synthetic_cross_of_completed_component_bar_closes",
                "has_bid_ask": False,
                "has_intrabar_ohlc": False,
                "model_eligible": False,
            })
        result[route_name] = persist_synthetic_close_series(
            route_name, timeframe, observations, store=store
        )
    return result
