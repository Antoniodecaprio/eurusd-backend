"""Certified BiQuote synthetic EUR/USD cross-candle provider.

This adapter exposes already-aggregated and coverage-certified route candles as
one data-provider fallback. It never constructs OHLC from closes, averages
routes, or treats route diversity as independent market evidence.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite
from typing import Any

import pandas as pd

from .synthetic_archive import load_synthetic_candles

ROUTES = ("GBP", "JPY", "CHF")
TIMEFRAME_SECONDS = {"H4": 14_400, "D1": 86_400}


class SyntheticProviderError(RuntimeError):
    """No certified synthetic cross-rate OHLC history is available."""


def _utc_stamp(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("synthetic_candle_timestamp_must_be_timezone_aware")
    return stamp.tz_convert("UTC")


def fetch_route_candles(
    timeframe: str,
    route: str,
    *,
    limit: int = 1200,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load one route's complete, certified H4 or UTC-calendar D1 OHLC."""
    tf = str(timeframe).strip().upper()
    selected_route = str(route).strip().upper()
    if tf not in TIMEFRAME_SECONDS:
        raise ValueError("synthetic_provider_supports_H4_and_D1_only")
    if selected_route not in ROUTES:
        raise ValueError("synthetic_provider_route_must_be_GBP_JPY_or_CHF")

    current = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
    bucket_seconds = TIMEFRAME_SECONDS[tf]
    rows = load_synthetic_candles(
        selected_route, tf, limit=max(1, min(int(limit), 5000)),
        model_eligible_only=True,
    )
    clean: dict[pd.Timestamp, dict[str, float]] = {}
    availability: list[pd.Timestamp] = []
    for row in rows:
        if row.get("complete") is not True or row.get("model_eligible") is not True:
            continue
        if row.get("forecast_feature_eligible") is False:
            continue
        try:
            stamp = _utc_stamp(row.get("time"))
            if int(stamp.timestamp()) % bucket_seconds:
                continue
            if stamp + pd.Timedelta(seconds=bucket_seconds) > current:
                continue
            values = {name: float(row[name]) for name in ("open", "high", "low", "close")}
            if not all(isfinite(value) and value > 0 for value in values.values()):
                continue
            if (
                values["high"] < max(values["open"], values["close"], values["low"])
                or values["low"] > min(values["open"], values["close"], values["high"])
            ):
                continue
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        clean[stamp] = values
        if row.get("available_at"):
            try:
                available_stamp = _utc_stamp(row["available_at"])
                if available_stamp <= current:
                    availability.append(available_stamp)
            except (TypeError, ValueError, OverflowError):
                pass

    if not clean:
        raise SyntheticProviderError(f"no_certified_{tf}_candles_for_{selected_route}_route")
    frame = pd.DataFrame.from_dict(clean, orient="index").sort_index()
    frame.index = pd.DatetimeIndex(frame.index)
    frame.index.name = "Datetime"
    frame.attrs.update({
        "source": f"BiQuote synthetic EUR/USD {selected_route} cross",
        "symbol": "EUR/USD",
        "provider_family": "biquote_synthetic_cross",
        "provider_source": "BiQuote SignalR bid/ask cross reconstruction",
        "synthetic_route": selected_route,
        "price_semantics": "synthetic_quote_mid",
        "price_component": "mid",
        "price_basis_note": "OHLC aggregated from reconstructed bid/ask cross midpoints",
        "bid_ask_available": True,
        "spread_measure": "ask_minus_bid",
        "source_independence_status": "not_verified_by_route_diversity",
        "route_independence_note": (
            "GBP, JPY and CHF routes share the same BiQuote upstream feed and are not "
            "independent provider confirmations."
        ),
        "history_completeness": "observed_window",
        "model_eligible": True,
        "model_eligible_observations": int(len(frame)),
        "source_fetched_at_utc": max(availability).isoformat() if availability else None,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "volume_semantics": "quote_update_count_not_traded_volume",
        "traded_volume_available": False,
        "centralized_traded_volume_available": False,
        "timestamp_convention": (
            "utc_calendar_day_open_not_verified_broker_session"
            if tf == "D1" else "UTC_aligned_4h_bucket_open"
        ),
        "daily_session_alignment": (
            "UTC_calendar_day_not_verified_broker_New_York_close"
            if tf == "D1" else None
        ),
    })
    return frame


def fetch_candles(
    timeframe: str,
    *,
    limit: int = 1200,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Select one route by freshness and history depth; never average routes."""
    tf = str(timeframe).strip().upper()
    candidates: list[tuple[str, pd.DataFrame]] = []
    errors: dict[str, str] = {}
    for route in ROUTES:
        try:
            candidates.append((
                route, fetch_route_candles(tf, route, limit=limit, now=now)
            ))
        except Exception as exc:
            errors[route] = type(exc).__name__
    if not candidates:
        detail = ",".join(f"{route}:{reason}" for route, reason in errors.items())
        raise SyntheticProviderError(
            f"no_certified_synthetic_{tf}_route_available:{detail}"
        )
    priority = {route: index for index, route in enumerate(ROUTES)}
    route, selected = max(
        candidates,
        key=lambda item: (item[1].index[-1], len(item[1]), -priority[item[0]]),
    )
    selected.attrs["route_selection"] = "freshest_latest_candle_then_longest_history"
    selected.attrs["available_routes"] = [name for name, _frame in candidates]
    selected.attrs["unavailable_routes"] = errors
    selected.attrs["source_role"] = "derived_market_data_fallback"
    selected.attrs["forecast_route_policy"] = (
        "one_certified_route_selected; no cross-route averaging or consensus"
    )
    return selected
