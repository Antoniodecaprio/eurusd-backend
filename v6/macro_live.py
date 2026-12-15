"""Live, point-in-time macro context for the V6 research API.

Sources:
- ShowMyTrades public economic calendar for EUR/USD event consensus and schedule.
- BLS Public Data API v1 for headline/core CPI index observations.

This module reports context only. It does not translate a data surprise into
an EUR/USD direction or alter the production forecast path.
"""
from __future__ import annotations

import math
import os
import re
import threading
from html.parser import HTMLParser
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Any

import pandas as pd
import requests
from fastapi import APIRouter, Query

router = APIRouter()

CALENDAR_URL = "https://showmytrades.com/api/public/calendar/v1"
BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
BLS_CPI_SCHEDULE_URL = "https://blsmon1.bls.gov/schedule/news_release/cpi.htm"
BLS_CPI_SCHEDULE_FALLBACK_URL = "https://www.bls.gov/schedule/news_release/cpi.htm"
CALENDAR_TTL = timedelta(minutes=15)
FRED_CONTEXT_TTL = timedelta(hours=6)
FRED_CONTEXT_LOCK = threading.Lock()
BLS_TTL = timedelta(hours=12)
BLS_SCHEDULE_TTL = timedelta(hours=24)
HTTP_TIMEOUT_SECONDS = 15

BLS_SERIES = {
    "headline": "CUSR0000SA0",
    "core": "CUSR0000SA0L1E",
}
_CACHE: dict[str, tuple[datetime, Any]] = {}
_CACHE_LOCK = threading.Lock()


class MacroLiveError(RuntimeError):
    """A live macro source returned unusable data."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_utc(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _cache_get(key: str, ttl: timedelta) -> Any | None:
    now = _utc_now()
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item and item[0] > now:
            return item[1]
    return None


def _cache_set(key: str, ttl: timedelta, value: Any) -> None:
    with _CACHE_LOCK:
        _CACHE[key] = (_utc_now() + ttl, value)


def _calendar_coverage_verified(
    server_time: datetime | None,
    coverage_start: datetime | None,
    coverage_end: datetime | None,
    days: int,
) -> bool:
    """Verify provider coverage with a one-minute boundary tolerance.

    Some calendar responses truncate their requested end boundary by a few
    seconds. A small tolerance accommodates timestamp serialization while
    still rejecting materially short coverage windows.
    """
    tolerance = timedelta(minutes=1)
    return bool(
        server_time and coverage_start and coverage_end
        and coverage_start <= server_time <= coverage_end
        and coverage_end + tolerance >= server_time + timedelta(days=days)
    )


def _event_identity_time_mismatch(event_id: Any, event_time: datetime | None) -> bool:
    """Detect provider IDs whose encoded UTC timestamp conflicts with event time."""
    match = re.search(r"\.(\d{8})T(\d{4})$", str(event_id or ""))
    if not match or event_time is None:
        return False
    encoded = f"{match.group(1)}T{match.group(2)}"
    return event_time.astimezone(timezone.utc).strftime("%Y%m%dT%H%M") != encoded


def _fetch_calendar_uncached(days: int) -> dict[str, Any]:
    response = requests.get(
        CALENDAR_URL,
        params={
            "currency": "EUR,USD",
            "impact": "high,medium",
            "days": days,
            "format": "json",
        },
        headers={
            "Accept": "application/json",
            "User-Agent": "EURUSD-V6-Research/1.0 (economic calendar)",
        },
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
        raise MacroLiveError("calendar_response_missing_events")

    server_time = _parse_utc(payload.get("server_time_iso"))
    coverage_start = _parse_utc(payload.get("from"))
    coverage_end = _parse_utc(payload.get("to"))
    now = _utc_now()
    coverage_verified = _calendar_coverage_verified(
        server_time, coverage_start, coverage_end, days
    )

    events: list[dict[str, Any]] = []
    invalid_event_times = 0
    identity_time_mismatches = 0
    for raw in payload["events"]:
        if not isinstance(raw, dict):
            continue
        currency = str(raw.get("currency") or "").upper()
        if currency not in {"EUR", "USD"}:
            continue
        raw_time = raw.get("ts")
        event_time = None
        if raw_time not in (None, ""):
            try:
                event_time = datetime.fromtimestamp(float(raw_time), tz=timezone.utc)
            except (TypeError, ValueError, OverflowError, OSError):
                event_time = None
        if event_time is None:
            event_time = _parse_utc(raw.get("time") or raw.get("datetime") or raw.get("date"))
        if event_time is None:
            invalid_event_times += 1
        elif _event_identity_time_mismatch(raw.get("id"), event_time):
            identity_time_mismatches += 1
        events.append({
            "id": str(raw.get("id") or ""),
            "title": str(raw.get("title") or "Economic event"),
            "currency": currency,
            "impact": str(raw.get("impact") or "unknown").lower(),
            "datetime_utc": event_time.isoformat() if event_time else None,
            "period": str(raw.get("period") or "") or None,
            "forecast": str(raw.get("forecast") or ""),
            "previous": str(raw.get("previous") or ""),
            "actual": str(raw.get("actual") or ""),
            "status": str(raw.get("status") or "unknown"),
            "confidence": str(raw.get("confidence") or "unknown"),
            "forecast_updated_at": str(raw.get("forecast_updated_at") or "") or None,
            "moved_from_utc": str(raw.get("moved_from") or "") or None,
        })
    events.sort(key=lambda item: item["datetime_utc"] or "9999-12-31T23:59:59+00:00")
    return {
        "status": "available",
        "provider": "ShowMyTrades",
        "retrieved_at_utc": now.isoformat(),
        "server_time_utc": server_time.isoformat() if server_time else None,
        "coverage_start_utc": coverage_start.isoformat() if coverage_start else None,
        "coverage_end_utc": coverage_end.isoformat() if coverage_end else None,
        "coverage_verified": coverage_verified and invalid_event_times == 0 and identity_time_mismatches == 0,
        "requested_days": days,
        "provider_event_count": payload.get("count", len(events)),
        "event_count": len(events),
        "invalid_event_time_count": invalid_event_times,
        "calendar_identity_time_mismatch_count": identity_time_mismatches,
        "events": events,
        "attribution": {
            "text": "Economic calendar by ShowMyTrades",
            "url": "https://showmytrades.com/tools/economic-calendar",
        },
        "documentation": "https://showmytrades.com/docs/api/economic-calendar",
    }


def _fetch_calendar(days: int) -> dict[str, Any]:
    cached = _cache_get(f"calendar:{days}", CALENDAR_TTL)
    if cached is not None:
        return cached
    result = _fetch_calendar_uncached(days)
    _cache_set(f"calendar:{days}", CALENDAR_TTL, result)
    return result


def _parse_bls_results(payload: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(payload, dict) or payload.get("status") != "REQUEST_SUCCEEDED":
        raise MacroLiveError("bls_request_not_succeeded")
    results = payload.get("Results")
    if isinstance(results, dict):
        series_rows = results.get("series", [])
    elif isinstance(results, list) and results:
        series_rows = results[0].get("series", []) if isinstance(results[0], dict) else []
    else:
        series_rows = []
    parsed: dict[str, list[dict[str, Any]]] = {}
    for item in series_rows:
        if not isinstance(item, dict):
            continue
        series_id = str(item.get("seriesID") or "")
        if series_id not in BLS_SERIES.values():
            continue
        rows = []
        for row in item.get("data", []):
            if not isinstance(row, dict):
                continue
            period = str(row.get("period") or "")
            if not re.fullmatch(r"M(?:0[1-9]|1[0-2])", period):
                continue
            try:
                value = float(row.get("value"))
                year = int(row.get("year"))
                month = int(period[1:])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value) or value <= 0:
                continue
            rows.append({
                "year": year,
                "month": month,
                "period": f"{year:04d}-{month:02d}",
                "index": value,
                "latest": str(row.get("latest") or "").lower() == "true",
            })
        parsed[series_id] = sorted(rows, key=lambda x: (x["year"], x["month"]))
    for series_id in BLS_SERIES.values():
        if not parsed.get(series_id):
            raise MacroLiveError(f"bls_series_missing:{series_id}")
    return parsed


def _metric_from_index_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latest = rows[-1]
    previous = next(
        (row for row in reversed(rows[:-1])
         if (row["year"], row["month"]) ==
         ((latest["year"] - 1, 12) if latest["month"] == 1 else (latest["year"], latest["month"] - 1))),
        None,
    )
    year_ago = next(
        (row for row in reversed(rows[:-1])
         if (row["year"], row["month"]) == (latest["year"] - 1, latest["month"])),
        None,
    )
    mom = ((latest["index"] / previous["index"]) - 1.0) * 100.0 if previous else None
    yoy = ((latest["index"] / year_ago["index"]) - 1.0) * 100.0 if year_ago else None
    return {
        "latest_period": latest["period"],
        "index_value": latest["index"],
        "previous_month_index": previous["index"] if previous else None,
        "mom_percent": mom,
        "mom_percent_rounded_1dp": round(mom, 1) if mom is not None else None,
        "year_ago_index": year_ago["index"] if year_ago else None,
        "yoy_percent": yoy,
        "yoy_percent_rounded_1dp": round(yoy, 1) if yoy is not None else None,
        "method": "100 * (latest_index / comparator_index - 1)",
    }


class _BLSReleaseScheduleParser(HTMLParser):
    """Extract the official CPI release schedule table without extra dependencies."""
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None
            self._cell = None


def _parse_bls_release_schedule_html(html: str, *, retrieved_at: datetime | None = None, source_url: str = BLS_CPI_SCHEDULE_URL) -> dict[str, Any]:
    """Parse BLS reference-month release dates and convert Eastern time to UTC."""
    parser = _BLSReleaseScheduleParser()
    parser.feed(html)
    header_index = next((
        index for index, row in enumerate(parser.rows)
        if len(row) >= 3 and row[0].casefold() == "reference month"
        and row[1].casefold() == "release date" and row[2].casefold() == "release time"
    ), None)
    if header_index is None:
        raise MacroLiveError("bls_cpi_release_schedule_table_missing")
    zone = ZoneInfo("America/New_York")
    by_period: dict[str, dict[str, Any]] = {}
    for row in parser.rows[header_index + 1:]:
        if len(row) < 3:
            continue
        try:
            reference = datetime.strptime(row[0], "%B %Y")
            release_date = re.sub(r"(?<=\\b[A-Za-z]{3})\\.", "", row[1])
            local_date = datetime.strptime(release_date, "%b %d, %Y").date()
            release_time = datetime.strptime(row[2], "%I:%M %p").time()
            local_stamp = datetime.combine(local_date, release_time, tzinfo=zone)
        except ValueError:
            continue
        period = reference.strftime("%Y-%m")
        by_period[period] = {
            "reference_period": period,
            "release_timestamp_local": local_stamp.isoformat(),
            "release_timezone": "America/New_York",
            "release_timestamp_utc": local_stamp.astimezone(timezone.utc).isoformat(),
            "release_date_local": local_date.isoformat(),
            "release_time_local": release_time.strftime("%H:%M"),
            "source": "US Bureau of Labor Statistics CPI release schedule",
            "source_url": source_url,
        }
    if not by_period:
        raise MacroLiveError("bls_cpi_release_schedule_has_no_parseable_rows")
    retrieved = retrieved_at or _utc_now()
    return {
        "status": "available", "provider": "US Bureau of Labor Statistics",
        "retrieved_at_utc": retrieved.isoformat(), "timezone": "America/New_York",
        "source_url": source_url, "by_period": by_period,
    }


def _fetch_bls_release_schedule_uncached() -> dict[str, Any]:
    failures: list[str] = []
    headers = {
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.bls.gov/",
    }
    for url in (BLS_CPI_SCHEDULE_URL, BLS_CPI_SCHEDULE_FALLBACK_URL):
        try:
            response = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT_SECONDS)
            response.raise_for_status()
            result = _parse_bls_release_schedule_html(response.text, source_url=url)
            result["retrieval_attempts"] = len(failures) + 1
            return result
        except Exception as exc:
            failures.append(f"{url}:{type(exc).__name__}")
    raise MacroLiveError("bls_cpi_release_schedule_unavailable:" + ";".join(failures))


def _fetch_bls_release_schedule() -> dict[str, Any]:
    cached = _cache_get("bls:cpi-release-schedule", BLS_SCHEDULE_TTL)
    if cached is not None:
        return cached
    result = _fetch_bls_release_schedule_uncached()
    _cache_set("bls:cpi-release-schedule", BLS_SCHEDULE_TTL, result)
    return result


def _fetch_bls_uncached() -> dict[str, Any]:
    now = _utc_now()
    payload = {
        "seriesid": list(BLS_SERIES.values()),
        "startyear": str(now.year - 1),
        "endyear": str(now.year),
    }
    response = requests.post(
        BLS_URL,
        json=payload,
        headers={"Accept": "application/json"},
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    series = _parse_bls_results(response.json())
    headline = _metric_from_index_rows(series[BLS_SERIES["headline"]])
    core = _metric_from_index_rows(series[BLS_SERIES["core"]])
    period_match = headline["latest_period"] == core["latest_period"]
    return {
        "status": "available" if period_match else "partial",
        "provider": "US Bureau of Labor Statistics",
        "api": "BLS Public Data API v1",
        "retrieved_at_utc": now.isoformat(),
        "series": {
            "headline": BLS_SERIES["headline"],
            "core": BLS_SERIES["core"],
        },
        "headline": headline,
        "core": core,
        "periods_aligned": period_match,
        "revision_history": "not supplied by BLS Public Data API v1 response",
        "revision_policy": {
            "status": "known_policy_current_vintage_only",
            "series_adjustment": "seasonally_adjusted",
            "description": "BLS recalculates seasonal factors annually; seasonally adjusted CPI indexes may be revised for the previous five years.",
            "point_in_time_vintages_available": False,
            "first_release_snapshot_available": False,
            "source_url": "https://www.bls.gov/cpi/seasonal-adjustment/",
        },
        "data_vintage": {"type": "current_api_vintage", "retrieved_at_utc": now.isoformat(), "first_release_vintage_verified": False},
        "limitations": [
            "Monthly and annual rates are calculated from published index levels.",
            "The BLS API response provides current observations, not historical release-vintage snapshots.",
            "The official BLS release schedule is fetched separately; it does not provide original first-release actual values.",
            "Consensus differences remain descriptive unless a timezone-aware pre-release consensus vintage and first-release actual snapshot are both available.",
        ],
    }


def _fetch_bls() -> dict[str, Any]:
    cached = _cache_get("bls:cpi", BLS_TTL)
    if cached is not None:
        return cached
    result = _fetch_bls_uncached()
    _cache_set("bls:cpi", BLS_TTL, result)
    return result


def _number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)", str(value).replace(",", ""))
    if not match:
        return None
    try:
        number = float(match.group(0))
        return number if math.isfinite(number) else None
    except ValueError:
        return None


def _parse_explicit_timezone_utc(value: Any) -> datetime | None:
    """Parse provider timestamps only when an explicit timezone is present."""
    if value in (None, ""):
        return None
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            return None
        return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        return None


def _period_key(value: Any) -> str | None:
    match = re.search(r"(\d{4})[-/]?(\d{2})", str(value or ""))
    return f"{match.group(1)}-{match.group(2)}" if match else None


def _cpi_event_actual(event: dict[str, Any], bls: dict[str, Any]) -> dict[str, Any]:
    """Compare matching-period values without mislabelling unverified vintages as surprises."""
    currency = str(event.get("currency") or "").strip().upper()
    country_value = event.get("country") or event.get("country_name") or event.get("country_code")
    country = str(country_value or "").strip().casefold()
    accepted_us_country = {"", "us", "usa", "united states", "united states of america"}
    if currency != "USD" or country not in accepted_us_country:
        return {
            "status": "currency_or_country_mismatch", "event_currency": currency or None,
            "event_country": country_value, "official_source_country": "United States",
            "actual_percent": None, "observed_difference_percentage_points": None,
            "surprise_percentage_points": None, "reliable_surprise": False,
            "directional_fx_signal": "NOT_COMPUTED",
            "reason": "US BLS CPI observations may only reconcile with USD events explicitly attributable to the United States.",
        }

    title = event["title"].lower()
    is_core = "core" in title or "ex food" in title or "less food" in title
    metric = bls["core"] if is_core else bls["headline"]
    is_yoy = "yoy" in title or "year-over-year" in title or "year over year" in title
    measure = "yoy_percent" if is_yoy else "mom_percent"
    actual = metric.get(measure)
    event_period = _period_key(event.get("period"))
    data_period = metric.get("latest_period")
    forecast = _number(event.get("forecast"))
    matches = event_period is not None and event_period == data_period and actual is not None
    observed_difference = actual - forecast if matches and forecast is not None else None
    token = re.search(r"[-+]?(?:\\d+(?:\\.(\\d*))?|\\.(\\d+))", str(event.get("forecast") or ""))
    precision = len(token.group(1) if token and token.group(1) is not None else token.group(2) or "") if token else None
    schedule = bls.get("release_schedule") or {}
    release = (schedule.get("by_period") or {}).get(data_period or "") or {}
    release_timestamp = release.get("release_timestamp_utc")
    consensus_timestamp = event.get("forecast_updated_at")
    consensus_stamp = _parse_explicit_timezone_utc(consensus_timestamp)
    release_stamp = _parse_utc(release_timestamp)
    reasons: list[str] = []
    if not matches:
        reasons.append("official_period_not_matched")
    if not release_stamp:
        reasons.append("official_release_timestamp_unavailable")
    if forecast is None:
        reasons.append("consensus_value_missing")
    if not consensus_stamp:
        reasons.append("consensus_vintage_timestamp_missing_or_timezone_naive")
    elif release_stamp and consensus_stamp >= release_stamp:
        reasons.append("consensus_vintage_not_pre_release")
    if precision is None or precision < 2:
        reasons.append("consensus_precision_too_coarse")
    revision = bls.get("revision_policy") or {}
    if not revision.get("first_release_snapshot_available", False):
        reasons.append("official_first_release_vintage_unavailable")
    reliable = matches and not reasons
    return {
        "status": "reliable_matched_surprise" if reliable else (
            "awaiting_matching_official_period" if not matches else "matched_values_vintages_unverified"
        ),
        "measure": measure, "series_type": "core" if is_core else "headline",
        "period": event_period, "official_period": data_period,
        "actual_percent": actual if matches else None,
        "calendar_consensus_percent": forecast,
        "observed_difference_percentage_points": observed_difference,
        "surprise_percentage_points": observed_difference if reliable else None,
        "reliable_surprise": bool(reliable), "reliability_reasons": reasons,
        "official_release_timestamp_utc": release_timestamp,
        "official_release_timestamp_source": release.get("source_url"),
        "actual_data_vintage": (bls.get("data_vintage") or {}).get("type", "unknown"),
        "actual_data_retrieved_at_utc": (bls.get("data_vintage") or {}).get("retrieved_at_utc"),
        "actual_first_release_vintage_available": bool(revision.get("first_release_snapshot_available", False)),
        "consensus_vintage_timestamp": consensus_timestamp,
        "consensus_precision_decimals": precision,
        "directional_fx_signal": "NOT_COMPUTED",
        "interpretation": "A numerical difference is shown for research only. It is not a reliable release surprise until the original consensus vintage, release-time ordering, precision and first-release actual vintage are verified.",
    }

def build_macro_context(
    *,
    calendar: dict[str, Any] | None,
    bls: dict[str, Any] | None,
    retrieved_at_utc: datetime | None = None,
    days: int = 7,
) -> dict[str, Any]:
    """Assemble source-labelled macro context; missing sources remain explicit."""
    retrieved = retrieved_at_utc or _utc_now()
    calendar_ok = bool(calendar and calendar.get("status") == "available")
    bls_ok = bool(bls and bls.get("status") in {"available", "partial"})
    events = calendar.get("events", []) if calendar_ok else []
    now = _parse_utc(calendar.get("server_time_utc")) if calendar_ok else None
    coverage_verified = bool(calendar_ok and calendar.get("coverage_verified"))
    invalid_times = int(calendar.get("invalid_event_time_count") or 0) if calendar_ok else 0

    upcoming = []
    if now:
        end = now + timedelta(days=days)
        for event in events:
            stamp = _parse_utc(event.get("datetime_utc"))
            if stamp and now <= stamp <= end:
                upcoming.append(event)

    upcoming_high = [e for e in upcoming if e.get("impact") == "high"]
    upcoming_medium = [e for e in upcoming if e.get("impact") == "medium"]
    if not coverage_verified or invalid_times:
        event_risk = "UNKNOWN"
    elif upcoming_high:
        event_risk = "HIGH"
    elif upcoming_medium:
        event_risk = "MEDIUM"
    else:
        event_risk = "LOW"

    cpi_events = []
    if bls_ok and bls.get("periods_aligned"):
        for event in events:
            title = event.get("title", "").lower()
            if "consumer price index" in title or "cpi" in title:
                cpi_events.append({**event, "official_reconciliation": _cpi_event_actual(event, bls)})
    else:
        for event in events:
            title = event.get("title", "").lower()
            if "consumer price index" in title or "cpi" in title:
                cpi_events.append({
                    **event,
                    "official_reconciliation": {
                        "status": "official_cpi_data_unavailable_or_periods_unaligned",
                        "directional_fx_signal": "NOT_COMPUTED",
                    },
                })

    schedule = bls.get("release_schedule") if bls_ok else None
    release_by_period = (schedule or {}).get("by_period") or {}
    revision_policy = (bls or {}).get("revision_policy") or {}

    def attach_release(metric: dict[str, Any] | None) -> dict[str, Any] | None:
        if not metric:
            return None
        release = release_by_period.get(metric.get("latest_period", "")) or {}
        return {
            **metric,
            "release_timestamp_utc": release.get("release_timestamp_utc"),
            "release_timestamp_local": release.get("release_timestamp_local"),
            "release_timezone": release.get("release_timezone"),
            "release_timestamp_status": "verified_from_official_bls_schedule" if release else "awaiting_official_schedule_match",
            "release_schedule_source": release.get("source_url"),
        }

    headline = attach_release(bls.get("headline")) if bls_ok else None
    core = attach_release(bls.get("core")) if bls_ok else None
    latest_period = headline.get("latest_period") if headline else None
    latest_release = {
        "reference_period": latest_period,
        "release_timestamp_utc": headline.get("release_timestamp_utc") if headline else None,
        "release_timestamp_local": headline.get("release_timestamp_local") if headline else None,
        "release_timezone": headline.get("release_timezone") if headline else None,
        "release_timestamp_status": headline.get("release_timestamp_status") if headline else "awaiting_data",
        "release_schedule_source": headline.get("release_schedule_source") if headline else None,
        "actual": {
            "headline_mom_percent": headline.get("mom_percent") if headline else None,
            "headline_yoy_percent": headline.get("yoy_percent") if headline else None,
            "core_mom_percent": core.get("mom_percent") if core else None,
            "core_yoy_percent": core.get("yoy_percent") if core else None,
        },
        "actual_data_vintage": (bls.get("data_vintage") or {}).get("type", "unknown") if bls_ok else "unavailable",
        "actual_data_retrieved_at_utc": (bls.get("data_vintage") or {}).get("retrieved_at_utc") if bls_ok else None,
        "first_release_vintage_available": bool(revision_policy.get("first_release_snapshot_available", False)),
        "consensus": None,
        "reconciliation_status": "consensus_archive_not_available",
        "reliable_surprise": False,
        "reliability_reason": "No point-in-time consensus archive and original first-release actual snapshot are currently connected.",
    }
    return {
        "service": "eurusd-v6-live-macro",
        "status": "available" if calendar_ok or bls_ok else "unavailable",
        "retrieved_at_utc": retrieved.isoformat(),
        "horizon_days": days,
        "calendar": {
            "status": calendar.get("status") if calendar else "unavailable",
            "provider": calendar.get("provider") if calendar else "ShowMyTrades",
            "server_time_utc": calendar.get("server_time_utc") if calendar else None,
            "retrieved_at_utc": calendar.get("retrieved_at_utc") if calendar else None,
            "coverage_start_utc": calendar.get("coverage_start_utc") if calendar else None,
            "coverage_end_utc": calendar.get("coverage_end_utc") if calendar else None,
            "coverage_verified": coverage_verified,
            "event_risk": event_risk,
            "upcoming_high_impact_count": len(upcoming_high),
            "upcoming_medium_impact_count": len(upcoming_medium),
            "events": upcoming,
            "attribution": calendar.get("attribution") if calendar else None,
            "error": calendar.get("error") if calendar else "calendar_not_available",
        },
        "cpi": {
            "status": bls.get("status") if bls else "unavailable",
            "provider": bls.get("provider") if bls else "US Bureau of Labor Statistics",
            "api": bls.get("api") if bls else "BLS Public Data API v1",
            "retrieved_at_utc": bls.get("retrieved_at_utc") if bls else None,
            "periods_aligned": bls.get("periods_aligned") if bls else False,
            "headline": headline,
            "core": core,
            "latest_release": latest_release,
            "release_schedule": schedule or {"status": "unavailable"},
            "revision_policy": revision_policy,
            "calendar_reconciliation": cpi_events,
            "limitations": bls.get("limitations", []) if bls else ["Official CPI source unavailable."],
        },
        "other_macro_inputs": {
            "policy_rate_differential": "not_connected",
            "two_year_yield_differential": "not_connected",
            "euro_area_us_inflation_differential": "not_connected",
            "growth_differential": "not_connected",
            "broad_usd_context": "not_connected",
        },
        "forecast_integration": {
            "status": "context_only_not_used_in_forecast_path",
            "reason": "No validated point-in-time CPI event-reaction model is yet available for EUR/USD.",
        },
        "directional_fx_signal": "NOT_COMPUTED",
        "trading_enabled": False,
    }



FRED_CONTEXT_SERIES = {
    "us_headline_cpi": {"series_id": "CPIAUCSL", "label": "US CPI", "units": "index_1982_1984_100", "frequency": "monthly"},
    "euro_area_hicp": {"series_id": "CP0000EZ19M086NEST", "label": "Euro area HICP", "units": "index_2015_100", "frequency": "monthly"},
    "eur_usd_reference": {"series_id": "DEXUSEU", "label": "US dollars per euro", "units": "USD_per_EUR", "frequency": "daily"},
    "us_2y_treasury_yield": {"series_id": "DGS2", "label": "US 2-year Treasury yield", "units": "percent_per_annum", "frequency": "daily"},
    "us_10y_treasury_yield": {"series_id": "DGS10", "label": "US 10-year Treasury yield", "units": "percent_per_annum", "frequency": "daily"},
    "euro_area_10y_government_yield": {"series_id": "IRLTLT01EZM156N", "label": "Euro area 10-year government yield", "units": "percent_per_annum", "frequency": "monthly"},
    "us_3m_treasury_bill": {"series_id": "TB3MS", "label": "US 3-month Treasury bill rate", "units": "percent_per_annum", "frequency": "monthly"},
    "euro_area_3m_interbank_rate": {"series_id": "IR3TIB01EZM156N", "label": "Euro area 3-month interbank rate", "units": "percent_per_annum", "frequency": "monthly"},
    "us_effective_federal_funds_rate": {"series_id": "DFF", "label": "US effective federal funds rate", "units": "percent_per_annum", "frequency": "daily"},
    "broad_usd_trade_weighted_index": {"series_id": "DTWEXBGS", "label": "Broad US dollar trade-weighted index", "units": "index", "frequency": "daily"},
}


def _matched_monthly_spread(us: pd.Series | None, euro: pd.Series | None) -> dict[str, Any]:
    """Align comparable US/euro monthly yields without interpolating missing months."""
    if us is None or euro is None or us.empty or euro.empty:
        return {"status": "awaiting_matching_series", "spread_percentage_points": None}
    # Compare like with like: euro-area series are monthly observations
    # (monthly averages), while DGS10 is daily. Aggregate both to the
    # arithmetic mean for each calendar month instead of comparing a US
    # month-end close with a euro-area monthly average.
    us_monthly = us.resample("MS").mean().dropna()
    euro_monthly = euro.resample("MS").mean().dropna()
    aligned = pd.concat({"us": us_monthly, "euro_area": euro_monthly}, axis=1).dropna()
    if aligned.empty:
        return {"status": "awaiting_common_observation_month", "spread_percentage_points": None}
    latest = aligned.iloc[-1]
    month = aligned.index[-1]
    spread = aligned["us"] - aligned["euro_area"]
    available_at = (
        pd.DatetimeIndex(aligned.index)
        + pd.offsets.MonthBegin(1)
        + pd.Timedelta(days=14)
    )
    observations = [
        {
            "observation_month": pd.Timestamp(period).strftime("%Y-%m"),
            "available_at": (
                pd.Timestamp(available).tz_localize("UTC")
                if pd.Timestamp(available).tzinfo is None
                else pd.Timestamp(available).tz_convert("UTC")
            ).isoformat(),
            "spread_percentage_points": float(value),
        }
        for period, available, value in zip(aligned.index, available_at, spread.to_numpy(dtype=float))
    ]
    return {
        "status": "available_context_only",
        "latest_common_observation_month": month.strftime("%Y-%m"),
        "us_value_percent": float(latest["us"]),
        "euro_area_value_percent": float(latest["euro_area"]),
        "spread_percentage_points": float(latest["us"] - latest["euro_area"]),
        "formula": "US yield minus euro-area yield",
        "availability": "matched calendar-month averages; one-calendar-month lag plus 15-day buffer; not first-release vintage",
        "availability_rule": "observation_month_plus_one_calendar_month_plus_15_days",
        "aggregation": "arithmetic monthly mean for both source series",
        "observations": observations,
        "observation_count": int(len(observations)),
        "forecast_weight": 0.0,
    }


def _fetch_fred_context_uncached() -> dict[str, Any]:
    """Fetch validated, source-stamped FRED observations for Macro Context."""
    api_key = os.getenv("FRED_API_KEY", "").strip()
    retrieved = _utc_now()
    if not api_key:
        return {
            "status": "awaiting_credentials",
            "provider": "Federal Reserve Bank of St. Louis FRED",
            "retrieved_at_utc": retrieved.isoformat(),
            "reason": "FRED_API_KEY is not available to the V6 runtime.",
            "series": {},
        }
    try:
        from .research_models import _fred_observations
        output: dict[str, Any] = {}
        raw_series: dict[str, pd.Series] = {}
        failures: dict[str, str] = {}
        persistence_failures: dict[str, str] = {}
        persisted_snapshot_ids: dict[str, str] = {}
        snapshots_to_persist: dict[str, dict[str, Any]] = {}
        # Retrieve the independent FRED series concurrently. The previous
        # sequential loop could spend up to ~24 seconds per series on network
        # timeouts, delaying a currency forecast even though these are optional
        # slow-context features. Keep per-series validation and failure handling.
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def fetch_one_fred(name: str, definition: dict[str, Any]):
            try:
                return name, _fred_observations(
                    definition["series_id"], api_key, observation_start="2016-01-01"
                ), None
            except Exception as exc:
                return name, None, exc

        fetched: dict[str, tuple[pd.Series | None, Exception | None]] = {}
        with ThreadPoolExecutor(
            max_workers=min(10, len(FRED_CONTEXT_SERIES)),
            thread_name_prefix="fred-context",
        ) as executor:
            futures = [
                executor.submit(fetch_one_fred, name, definition)
                for name, definition in FRED_CONTEXT_SERIES.items()
            ]
            for future in as_completed(futures):
                name, observations, error = future.result()
                fetched[name] = (observations, error)

        for name, definition in FRED_CONTEXT_SERIES.items():
            try:
                observations, fetch_error = fetched.get(name, (None, RuntimeError("fred_fetch_missing")))
                if fetch_error is not None:
                    raise fetch_error
                if observations is None:
                    raise ValueError("fred_series_empty")
                raw_series[name] = observations.copy()
                tail = observations.tail(24)
                rows = [
                    {"observation_date": stamp.isoformat(), "value": float(value)}
                    for stamp, value in tail.items()
                ]
                if not rows:
                    raise ValueError("fred_series_empty")
                output[name] = {
                    **definition,
                    "status": "available",
                    "observation_count_returned": len(observations),
                    "latest_observation_date": rows[-1]["observation_date"],
                    "latest_value": rows[-1]["value"],
                    "observations": rows,
                }
                # Build immutable snapshots here, then persist them concurrently
                # below. Sequential Supabase writes were adding avoidable network
                # latency once the ten independent FRED fetches had completed.
                try:
                    from .intelligence.data_fabric import build_source_series_snapshot
                    full_rows = [
                        {"observed_at": stamp.isoformat(), "value": float(value)}
                        for stamp, value in observations.items()
                    ]
                    snapshots_to_persist[name] = build_source_series_snapshot(
                        f"FRED:{definition['series_id']}", full_rows,
                        provider="FRED", retrieved_at=retrieved.isoformat(),
                    )
                except Exception as persist_exc:
                    persistence_failures[name] = type(persist_exc).__name__
            except Exception as exc:
                failures[name] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                output[name] = {**definition, "status": "failed", "error": failures[name], "observations": []}

        if snapshots_to_persist:
            from .intelligence.store import IntelligenceStore

            def persist_one(name: str, snapshot: dict[str, Any]):
                try:
                    saved = IntelligenceStore().save_source_series_snapshot(snapshot)
                    return name, snapshot["snapshot_id"] if saved else None, None
                except Exception as exc:
                    return name, None, type(exc).__name__

            with ThreadPoolExecutor(
                max_workers=min(4, len(snapshots_to_persist)),
                thread_name_prefix="fred-snapshot",
            ) as executor:
                futures = [
                    executor.submit(persist_one, name, snapshot)
                    for name, snapshot in snapshots_to_persist.items()
                ]
                for future in as_completed(futures):
                    name, snapshot_id, error = future.result()
                    if snapshot_id:
                        persisted_snapshot_ids[name] = snapshot_id
                    else:
                        persistence_failures[name] = error or "supabase_insert_not_confirmed"

        derived_factors = {
            "us_minus_euro_10y_yield_spread": _matched_monthly_spread(raw_series.get("us_10y_treasury_yield"), raw_series.get("euro_area_10y_government_yield")),
            "us_minus_euro_3m_rate_spread": _matched_monthly_spread(raw_series.get("us_3m_treasury_bill"), raw_series.get("euro_area_3m_interbank_rate")),
        }
        return {
            "status": "available" if not failures else "degraded",
            "provider": "Federal Reserve Bank of St. Louis FRED",
            "derived_factors": derived_factors,
            "retrieved_at_utc": retrieved.isoformat(),
            "cache_ttl_seconds": 900,
            "series": output,
            "persistence": {
                "status": "persisted" if not persistence_failures else "partial_or_failed",
                "snapshot_ids": persisted_snapshot_ids,
                "series_ids": {
                    name: f"FRED:{FRED_CONTEXT_SERIES[name]['series_id']}"
                    for name in persisted_snapshot_ids
                },
                "failures": persistence_failures,
                "immutable_content_addressed": True,
                "stored_observations": "full_retrieved_series",
            },
            "failed_series": failures,
            "limitations": [
                "FRED observations are dated by observation period, not release timestamp.",
                "This response does not claim point-in-time revision vintages or CPI consensus-surprise semantics.",
                "Daily FX observations are not period-aligned with monthly CPI indices.",
            ],
            "attribution": {"text": "Federal Reserve Bank of St. Louis, FRED", "url": "https://fred.stlouisfed.org/"},
        }
    except Exception as exc:
        return {
            "status": "failed",
            "provider": "Federal Reserve Bank of St. Louis FRED",
            "retrieved_at_utc": retrieved.isoformat(),
            "error": type(exc).__name__,
            "series": {},
        }


def _fetch_fred_context() -> dict[str, Any]:
    """Return one cached FRED snapshot for all V6 consumers.

    A short single-flight lock prevents the macro endpoint and the currency
    research model from launching duplicate ten-series FRED retrievals.
    """
    cached = _cache_get("fred:macro_context", FRED_CONTEXT_TTL)
    if cached is not None:
        return cached
    with FRED_CONTEXT_LOCK:
        cached = _cache_get("fred:macro_context", FRED_CONTEXT_TTL)
        if cached is not None:
            return cached
        result = _fetch_fred_context_uncached()
        _cache_set("fred:macro_context", FRED_CONTEXT_TTL, result)
        return result


@router.get("/v6/macro-context")
def live_macro_context(days: int = Query(7, ge=1, le=14)):
    """Return source-stamped EUR/USD calendar and official CPI context."""
    retrieved = _utc_now()
    calendar: dict[str, Any] | None
    bls: dict[str, Any] | None
    try:
        calendar = _fetch_calendar(days)
    except Exception as exc:
        calendar = {"status": "unavailable", "provider": "ShowMyTrades", "error": f"{type(exc).__name__}"}
    try:
        bls = _fetch_bls()
    except Exception as exc:
        bls = {"status": "unavailable", "provider": "US Bureau of Labor Statistics", "error": f"{type(exc).__name__}"}
    try:
        release_schedule = _fetch_bls_release_schedule()
    except Exception as exc:
        release_schedule = {"status": "unavailable", "provider": "US Bureau of Labor Statistics", "error": type(exc).__name__, "source_url": BLS_CPI_SCHEDULE_URL}
    if bls and bls.get("status") in {"available", "partial"}:
        bls = {**bls, "release_schedule": release_schedule}
    result = build_macro_context(calendar=calendar, bls=bls, retrieved_at_utc=retrieved, days=days)
    fred = _fetch_fred_context()
    result["fred"] = fred
    result["source_health"] = {
        "calendar": "available" if calendar and calendar.get("status") == "available" else "unavailable",
        "official_cpi": "available" if bls and bls.get("status") == "available" else "partial_or_unavailable",
        "fred": fred.get("status", "unknown"),
    }
    return result
