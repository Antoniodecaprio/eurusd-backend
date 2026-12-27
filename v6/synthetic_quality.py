"""Coverage and provenance certification for synthetic quote-derived candles.

A sufficient tick count alone is not completeness. Certification requires
verified receipt timestamps, an in-session bucket, bounded quote gaps, stable
source signatures, and bounded component age/skew. Thresholds are deliberately
configurable and should be recalibrated from each feed's observed coverage.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Any, Mapping
from zoneinfo import ZoneInfo

from .data_quality import _candle_in_fx_session
from .synthetic_fx import SyntheticFXError

_NEW_YORK = ZoneInfo("America/New_York")

DEFAULT_POLICIES: dict[str, dict[str, float | int]] = {
    "M15": {
        "minimum_unique_event_seconds": 12,
        "maximum_inter_observation_gap_seconds": 180,
        "maximum_boundary_gap_seconds": 120,
        "maximum_component_age_ms": 10_000,
        "maximum_component_skew_ms": 1_000,
        "maximum_component_receipt_skew_ms": 1_000,
        "maximum_observed_spread_pips": 5.0,
    },
    "H1": {
        "minimum_unique_event_seconds": 45,
        "maximum_inter_observation_gap_seconds": 300,
        "maximum_boundary_gap_seconds": 180,
        "maximum_component_age_ms": 10_000,
        "maximum_component_skew_ms": 1_000,
        "maximum_component_receipt_skew_ms": 1_000,
        "maximum_observed_spread_pips": 5.0,
    },
    "H4": {
        "minimum_unique_event_seconds": 120,
        "maximum_inter_observation_gap_seconds": 600,
        "maximum_boundary_gap_seconds": 300,
        "maximum_component_age_ms": 10_000,
        "maximum_component_skew_ms": 1_000,
        "maximum_component_receipt_skew_ms": 1_000,
        "maximum_observed_spread_pips": 5.0,
    },
    "D1": {
        "minimum_unique_event_seconds": 720,
        "maximum_inter_observation_gap_seconds": 1_800,
        "maximum_boundary_gap_seconds": 14_400,
        "maximum_component_age_ms": 10_000,
        "maximum_component_skew_ms": 1_000,
        "maximum_component_receipt_skew_ms": 1_000,
        "maximum_observed_spread_pips": 5.0,
    },
}


def _parse_stamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("timestamp_missing")
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp_must_be_timezone_aware")
    return parsed.astimezone(timezone.utc)


def certify_candle(
    candle: Mapping[str, Any],
    timeframe: str,
    *,
    policy: Mapping[str, float | int] | None = None,
) -> dict[str, Any]:
    """Return a quality-enriched candle without hiding the reason for rejection."""
    tf = str(timeframe).strip().upper()
    if tf not in DEFAULT_POLICIES:
        raise SyntheticFXError(f"unsupported certification timeframe: {tf}")
    limits = dict(DEFAULT_POLICIES[tf])
    if policy:
        limits.update(policy)
    start = _parse_stamp(candle.get("time"))
    delta_seconds = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}[tf]
    end = start + timedelta(seconds=delta_seconds)
    unique_count = int(candle.get("unique_event_seconds") or 0)
    observation_count = int(candle.get("observation_count") or 0)
    first_at = _parse_stamp(candle.get("first_quote_event_at")) if candle.get("first_quote_event_at") else None
    last_at = _parse_stamp(candle.get("last_quote_event_at")) if candle.get("last_quote_event_at") else None
    first_before_open = bool(first_at and first_at < start)
    last_at_or_after_close = bool(last_at and last_at >= end)
    first_gap = (
        (first_at - start).total_seconds()
        if first_at and not first_before_open else float("inf")
    )
    last_gap = (
        (end - last_at).total_seconds()
        if last_at and not last_at_or_after_close else float("inf")
    )
    def metric_or_inf(name: str) -> float:
        value = candle.get(name)
        if value is None:
            return float("inf")
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return float("inf")
        return parsed if isfinite(parsed) and parsed >= 0 else float("inf")

    max_gap = metric_or_inf("max_inter_observation_gap_seconds")
    max_age = metric_or_inf("max_component_age_ms")
    max_skew = metric_or_inf("max_component_skew_ms")
    max_receipt_skew = metric_or_inf("max_component_receipt_skew_ms")
    spread_high = metric_or_inf("spread_high")
    spread_close = metric_or_inf("spread_close")
    pip_size = float(candle.get("pip_size") or 0.0001)
    if not isfinite(pip_size) or pip_size <= 0:
        pip_size = float("inf")
    max_observed_spread_pips = max(spread_high, spread_close) / pip_size
    availability_flag = candle.get("availability_timestamps_verified")
    source_mix_flag = candle.get("source_mix_changed", False)
    availability_verified = availability_flag is True
    source_mix_changed = source_mix_flag is True
    source_signatures = list(candle.get("source_signatures") or [])
    reasons: list[str] = []

    if observation_count < 2 or unique_count < int(limits["minimum_unique_event_seconds"]):
        reasons.append("insufficient_unique_quote_event_seconds")
    if type(availability_flag) is not bool:
        reasons.append("availability_verification_flag_invalid")
    if type(source_mix_flag) is not bool:
        reasons.append("source_mix_flag_invalid")
    if not availability_verified:
        reasons.append("component_receipt_timestamps_unverified")
    if first_before_open:
        reasons.append("first_quote_before_bucket_open")
    if last_at_or_after_close:
        reasons.append("last_quote_at_or_after_bucket_close")
    if first_gap > float(limits["maximum_boundary_gap_seconds"]):
        reasons.append("first_quote_too_far_after_bucket_open")
    if last_gap > float(limits["maximum_boundary_gap_seconds"]):
        reasons.append("last_quote_too_far_before_bucket_close")
    if max_gap > float(limits["maximum_inter_observation_gap_seconds"]):
        reasons.append("inter_observation_gap_exceeds_limit")
    if max_age > float(limits["maximum_component_age_ms"]):
        reasons.append("component_quote_too_old")
    if max_skew > float(limits["maximum_component_skew_ms"]):
        reasons.append("component_timestamp_skew_exceeds_limit")
    if availability_verified:
        if not isfinite(max_receipt_skew):
            reasons.append("component_receipt_timestamp_skew_missing")
        elif max_receipt_skew > float(limits["maximum_component_receipt_skew_ms"]):
            reasons.append("component_receipt_timestamp_skew_exceeds_limit")
    if not isfinite(max_observed_spread_pips):
        reasons.append("synthetic_bid_ask_spread_missing_or_invalid")
    elif max_observed_spread_pips > float(limits["maximum_observed_spread_pips"]):
        reasons.append("synthetic_bid_ask_spread_exceeds_policy");
    if source_mix_changed:
        reasons.append("component_source_signature_changed_within_candle")
    if not source_signatures:
        reasons.append("component_source_lineage_missing")
    # The shared V6 session helper accepts pandas.Timestamp. Normalize here
    # instead of changing its public/internal caller contract.
    import pandas as pd
    start_in_session = _candle_in_fx_session(pd.Timestamp(start), tf)
    final_in_bucket = end - timedelta(microseconds=1)
    if tf == "D1":
        # A UTC-calendar D1 bucket includes the expected non-trading tail after
        # the New York 17:00 FX close. Certify the UTC weekday/holiday bucket
        # and observed quote coverage; do not falsely require trading at 23:59.
        end_in_session = None
        if not start_in_session:
            reasons.append("candle_bucket_open_outside_known_fx_session")
            reasons.append("candle_bucket_outside_known_fx_session")
    else:
        end_in_session = _candle_in_fx_session(pd.Timestamp(final_in_bucket), tf)
        if not start_in_session:
            reasons.append("candle_bucket_open_outside_known_fx_session")
        if not end_in_session:
            reasons.append("candle_bucket_close_outside_known_fx_session")
        if not (start_in_session and end_in_session):
            # Preserve the original coarse reason for existing consumers while
            # exposing the exact boundary violation above.
            reasons.append("candle_bucket_outside_known_fx_session")
        if start_in_session and not end_in_session:
            reasons.append("candle_bucket_crosses_fx_session_boundary")

    # A candle can be internally complete while its upstream market-data
    # source independence remains unknown. Keep that distinction explicit.
    model_eligible = not reasons
    result = dict(candle)
    result.update({
        "complete": model_eligible,
        "model_eligible": model_eligible,
        "quality_status": "coverage_certified" if model_eligible else "rejected",
        "quality_reasons": reasons,
        "certification_policy": {
            "timeframe": tf,
            **limits,
        },
        "coverage": {
            "unique_event_seconds": unique_count,
            "observation_count": observation_count,
            "first_quote_after_open_seconds": first_gap if isfinite(first_gap) else None,
            "last_quote_before_close_seconds": last_gap if isfinite(last_gap) else None,
            "max_inter_observation_gap_seconds": max_gap if isfinite(max_gap) else None,
            "max_component_age_ms": max_age if isfinite(max_age) else None,
            "max_component_skew_ms": max_skew if isfinite(max_skew) else None,
            "max_component_receipt_skew_ms": (
                max_receipt_skew if isfinite(max_receipt_skew) else None
            ),
            "maximum_observed_spread_pips": (
                max_observed_spread_pips if isfinite(max_observed_spread_pips) else None
            ),
            "bucket_start_in_fx_session": start_in_session,
            "bucket_end_in_fx_session": end_in_session,
            "entire_bucket_within_known_fx_session": (
                None if tf == "D1" else start_in_session and end_in_session
            ),
            "session_boundary_assessment": (
                "UTC daily bucket; expected non-trading tail is excluded from close-boundary test"
                if tf == "D1" else "full intraday bucket must remain inside known FX session"
            ),
        },
        "source_independence_status": "not_verified_by_route_diversity",
        "volume_semantics": "quote_update_count_not_traded_volume",
    })
    return result


def certify_candles(
    candles: list[Mapping[str, Any]],
    timeframe: str,
    *,
    policy: Mapping[str, float | int] | None = None,
) -> list[dict[str, Any]]:
    return [certify_candle(candle, timeframe, policy=policy) for candle in candles]
