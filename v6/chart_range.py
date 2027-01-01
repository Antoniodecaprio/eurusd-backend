"""Backend-owned, immutable likely-range forecasts for the V6 chart.

Ranges are calculated only from completed candles available at the recorded
origin. The source/route/history-mode/timeframe/origin key is immutable; later
chart requests may score a record but never replace its original quantiles.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import sqrt
import os
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np


PIP = 0.0001
HORIZONS = {"M15": 32, "H1": 24, "H4": 18, "D1": 10}
MIN_HISTORY = 150
MIN_INDEPENDENT_CALIBRATION = 20
MIN_CALIBRATION = 20
MAX_CALIBRATION = 140


def _stamp(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _market_open(value: datetime) -> bool:
    # Spot FX closes Friday 17:00 and reopens Sunday 17:00 New York time.
    # ZoneInfo keeps the boundary correct through US daylight-saving changes.
    local = value.astimezone(ZoneInfo("America/New_York"))
    weekday, hour = local.weekday(), local.hour
    return not (
        weekday == 5
        or (weekday == 4 and hour >= 17)
        or (weekday == 6 and hour < 17)
    )


def future_times(last: str, timeframe: str, count: int) -> list[str]:
    seconds = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}[timeframe]
    current = _stamp(last)
    output: list[str] = []
    while len(output) < count:
        current += timedelta(seconds=seconds)
        if timeframe == "D1":
            if current.weekday() < 5:
                output.append(_iso(current))
        elif _market_open(current):
            output.append(_iso(current))
    return output


def _profile(
    hours: np.ndarray,
    hourly_sum: np.ndarray,
    hourly_count: np.ndarray,
    total_sum: np.ndarray,
    total_count: np.ndarray,
    timeframe: str,
    end: int,
) -> np.ndarray:
    if timeframe == "D1":
        return np.ones(24, dtype=float)
    last = max(1, min(end, len(hours) - 1))
    first = max(1, last - 4000)
    total = total_sum[last + 1] - total_sum[first]
    count = total_count[last + 1] - total_count[first]
    factors = np.ones(24, dtype=float)
    if count <= 0 or total <= 0:
        return factors
    for hour in range(24):
        sum_sq = hourly_sum[hour, last + 1] - hourly_sum[hour, first]
        n = hourly_count[hour, last + 1] - hourly_count[hour, first]
        if n > 5 and sum_sq > 0:
            factors[hour] = sqrt((sum_sq / n) / (total / count))
    return factors


def _spread(
    returns: np.ndarray,
    hours: np.ndarray,
    times: list[datetime],
    index: int,
    horizon: int,
    profile: np.ndarray,
    timeframe: str,
) -> float:
    variance, weight = 0.0, 0.0
    for k in range(max(1, index - 60), index + 1):
        factor = max(float(profile[int(hours[k])]), 1e-12)
        variance = 0.94 * variance + 0.06 * (float(returns[k]) / factor) ** 2
        weight = 0.94 * weight + 0.06
    future = future_times(_iso(times[index]), timeframe, horizon)
    ahead = sum(float(profile[_stamp(item).hour]) ** 2 for item in future)
    return max(sqrt((variance / weight if weight else 0.0) * ahead), PIP / 10.0)


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    fraction = position - lower
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def calculate_likely_range(
    candles: list[dict[str, Any]], timeframe: str, *,
    horizon_bars: int | None = None, terminal_only: bool = False,
) -> dict[str, Any]:
    """Port of the former chart-side split-conformal, hour-profiled range."""
    tf = timeframe.upper()
    if tf not in HORIZONS:
        return {"status": "unsupported_timeframe", "points": []}
    rows = [row for row in candles if row.get("is_complete", row.get("complete", True)) is True]
    rows = sorted(rows, key=lambda row: str(row.get("time", "")))
    horizon = int(horizon_bars or HORIZONS[tf])
    minimum_history = MIN_HISTORY + MIN_INDEPENDENT_CALIBRATION * horizon
    if len(rows) < minimum_history:
        return {
            "status": "insufficient_history", "points": [],
            "completed_candles": len(rows),
            "minimum_history": minimum_history,
            "calibration_independence": "non_overlapping_horizon_windows",
        }
    try:
        closes = np.asarray([float(row["close"]) for row in rows], dtype=float)
        times = [_stamp(row["time"]) for row in rows]
    except (KeyError, TypeError, ValueError, OverflowError):
        return {"status": "invalid_history", "points": []}
    if not np.isfinite(closes).all() or np.any(closes <= 0):
        return {"status": "invalid_history", "points": []}
    if len(set(times)) != len(times):
        return {"status": "invalid_history", "points": []}

    n = len(rows)
    hours = np.asarray([item.hour for item in times], dtype=np.int16)
    returns = np.zeros(n, dtype=float)
    returns[1:] = np.diff(closes)
    squared = returns * returns
    total_sum = np.zeros(n + 1, dtype=float)
    total_count = np.zeros(n + 1, dtype=np.int32)
    total_sum[1:] = np.cumsum(squared * np.r_[0.0, np.ones(n - 1)])
    total_count[1:] = np.cumsum(np.r_[0, np.ones(n - 1, dtype=np.int32)])
    hourly_sum = np.zeros((24, n + 1), dtype=float)
    hourly_count = np.zeros((24, n + 1), dtype=np.int32)
    for hour in range(24):
        mask = (hours == hour) & (np.arange(n) > 0)
        hourly_sum[hour, 1:] = np.cumsum(squared * mask)
        hourly_count[hour, 1:] = np.cumsum(mask.astype(np.int32))

    def profile_at(end: int) -> np.ndarray:
        return _profile(hours, hourly_sum, hourly_count, total_sum, total_count, tf, end)

    def range_at(index: int, horizon: int, current_profile: np.ndarray) -> dict[str, float] | None:
        residuals: list[float] = []
        # Calibration windows are spaced by the full forecast horizon.
        # This avoids treating overlapping outcomes as independent evidence.
        step = max(1, horizon_bars or HORIZONS[tf])
        for origin in range(index - horizon, 40, -step):
            historical_profile = profile_at(origin)
            scale = _spread(returns, hours, times, origin, horizon, historical_profile, tf)
            residuals.append(float((closes[origin + horizon] - closes[origin]) / scale))
            if len(residuals) >= MAX_CALIBRATION:
                break
        if len(residuals) < MIN_CALIBRATION:
            return None
        scale = _spread(returns, hours, times, index, horizon, current_profile, tf)
        centre = float(closes[index])
        return {
            "lower90": centre + _quantile(residuals, 0.05) * scale,
            "lower50": centre + _quantile(residuals, 0.25) * scale,
            "median": centre,
            "upper50": centre + _quantile(residuals, 0.75) * scale,
            "upper90": centre + _quantile(residuals, 0.95) * scale,
        }

    current_profile = profile_at(n - 1)
    if terminal_only:
        # Research comparisons need only the end band, without calendar lookups.
        bounds = range_at(n - 1, horizon, current_profile)
        if bounds is None:
            return {"status": "collecting_calibration", "points": []}
        return {"status": "available", "terminal": bounds}
    points: list[dict[str, Any]] = []
    future = future_times(_iso(times[-1]), tf, horizon)
    for step in range(1, horizon + 1):
        bounds = range_at(n - 1, step, current_profile)
        if bounds is None:
            return {
                "status": "collecting_calibration",
                "points": [],
                "completed_candles": n,
                "minimum_prior_origins": MIN_CALIBRATION,
            }
        points.append({"time": future[step - 1], **bounds})
    vol_samples = []
    for end in range(24, n):
        window = returns[max(1, end - 23):end + 1]
        if len(window) >= 12:
            vol_samples.append(float(np.std(window) / PIP))
    current_vol = float(np.std(returns[max(1, n - 24):n]) / PIP)
    lower_threshold = float(np.quantile(vol_samples, 1/3)) if vol_samples else current_vol
    upper_threshold = float(np.quantile(vol_samples, 2/3)) if vol_samples else current_vol
    volatility_bucket = "low" if current_vol <= lower_threshold else "high" if current_vol >= upper_threshold else "medium"
    # Session labels use local exchange-centre clocks, so London/New York
    # daylight-saving transitions are handled instead of fixed UTC offsets.
    london = times[-1].astimezone(ZoneInfo("Europe/London"))
    new_york = times[-1].astimezone(ZoneInfo("America/New_York"))
    tokyo = times[-1].astimezone(ZoneInfo("Asia/Tokyo"))
    london_open = 8 <= london.hour < 17
    new_york_open = 8 <= new_york.hour < 17
    tokyo_open = 9 <= tokyo.hour < 18
    session = (
        "London-New_York_overlap" if london_open and new_york_open else
        "London" if london_open else
        "New_York" if new_york_open else
        "Asia" if tokyo_open else
        "Rollover_off_hours"
    )
    return {
        "status": "available",
        "timeframe": tf,
        "horizon_bars": horizon,
        "origin_candle_open_utc": _iso(times[-1]),
        "origin_price": float(closes[-1]),
        "points": points,
        "terminal": points[-1],
        "volatility_metric_pips": current_vol,
        "volatility_thresholds_pips": {"low_upper": lower_threshold, "medium_upper": upper_threshold},
        "volatility_bucket": volatility_bucket,
        "session_bucket": session,
        "session_bucket_timezone": "Europe/London+America/New_York+Asia/Tokyo_DST_aware",
        "calendar": _news_context(times[-1]),
        "algorithm": "hour_of_day_profiled_non_overlapping_conformal_no_drift_v2",
        "range_type": "no_drift",
        "centre_method": "current_completed_candle_close",
        "uses_future_candles": False,
        "trading_enabled": False,
    }


def _news_context(origin: datetime) -> dict[str, Any]:
    try:
        from .macro_live import _fetch_calendar
        calendar = _fetch_calendar(14)
        start = origin.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        coverage_start = _stamp(calendar.get("coverage_start_utc")) if calendar.get("coverage_start_utc") else None
        coverage_end = _stamp(calendar.get("coverage_end_utc")) if calendar.get("coverage_end_utc") else None
        verified = bool(calendar.get("coverage_verified") and coverage_start and coverage_end and coverage_start <= start and coverage_end >= end)
        if not verified:
            return {"status": "unknown", "event_count": None, "reason": "calendar_coverage_not_verified_for_forecast_day"}
        events = [
            item for item in calendar.get("events", [])
            if item.get("datetime_utc") and
            start <= _stamp(item["datetime_utc"]) < end and
            str(item.get("currency", "")).upper() in {"EUR", "USD"} and
            str(item.get("impact", "")).lower() in {"high", "medium"}
        ]
        return {
            "status": "yes" if events else "no",
            "event_count": len(events),
            "events": [{"title": item.get("title"), "currency": item.get("currency"), "impact": item.get("impact"), "datetime_utc": item.get("datetime_utc")} for item in events[:20]],
            "calendar_provider": calendar.get("provider"),
            "coverage_verified": True,
            "scope": "EUR/USD medium- and high-impact calendar events",
        }
    except Exception as exc:
        return {"status": "unknown", "event_count": None, "reason": f"calendar_unavailable:{type(exc).__name__}"}


def _supabase_config() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("chart_range_supabase_configuration_required")
    return url, key


class ChartRangeStore:
    def __init__(self):
        self.remote = _supabase_config()

    def _request(self, method: str, table: str, **kwargs):
        import requests
        url, key = self.remote
        headers = {"apikey": key, "Authorization": f"Bearer {key}", **kwargs.pop("headers", {})}
        response = requests.request(method, f"{url}/rest/v1/{table}", headers=headers, timeout=20, **kwargs)
        response.raise_for_status()
        return response.json() if response.content else None

    @staticmethod
    def _with_outcome(forecast: dict[str, Any]) -> dict[str, Any]:
        saved = forecast.get("chart_range_outcomes") or {}
        if isinstance(saved, list):
            saved = saved[0] if saved else {}
        if not isinstance(saved, dict):
            saved = {}
        return {
            **forecast,
            "outcome": saved.get("outcome"),
            "scored_at": saved.get("scored_at"),
            "interval_score_50_pips": saved.get("interval_score_50_pips"),
            "interval_score_90_pips": saved.get("interval_score_90_pips"),
        }

    def get(self, key: dict[str, str]) -> dict[str, Any] | None:
        params = {
            "select": "*,chart_range_outcomes(*)",
            **{name: f"eq.{value}" for name, value in key.items()},
            "limit": "1",
        }
        rows = self._request("GET", "chart_range_forecasts", params=params)
        return self._with_outcome(rows[0]) if rows else None

    def insert_if_absent(self, record: dict[str, Any]) -> dict[str, Any]:
        import requests
        url, key = self.remote
        response = requests.post(
            f"{url}/rest/v1/chart_range_forecasts",
            params={"on_conflict": "provider,route,history_mode,timeframe,origin_candle_open_utc"},
            headers={
                "apikey": key, "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=ignore-duplicates,return=representation",
            },
            json=record, timeout=20,
        )
        response.raise_for_status()
        rows = response.json()
        if rows:
            return rows[0]
        key_fields = {
            "provider": record["provider"], "route": record["route"],
            "history_mode": record["history_mode"], "timeframe": record["timeframe"],
            "origin_candle_open_utc": record["origin_candle_open_utc"],
        }
        existing = self.get(key_fields)
        if not existing:
            raise RuntimeError("chart_range_immutable_insert_not_confirmed")
        return existing

    def pending(self, key: dict[str, str], latest_time: str) -> list[dict[str, Any]]:
        return [
            row for row in self.history(key)
            if not row.get("outcome")
            and row.get("origin_candle_open_utc")
            and _stamp(row["origin_candle_open_utc"]) <= _stamp(latest_time)
        ]

    def score(self, record_id: str, outcome: dict[str, Any]) -> dict[str, Any]:
        """Append one immutable outcome row; never PATCH a forecast vintage."""
        import requests
        url, key = self.remote
        row = {
            "forecast_id": record_id,
            "scored_at": _iso(datetime.now(timezone.utc)),
            "outcome": outcome,
            "interval_score_50_pips": outcome.get("interval_score_50_pips"),
            "interval_score_90_pips": outcome.get("interval_score_90_pips"),
        }
        response = requests.post(
            f"{url}/rest/v1/chart_range_outcomes",
            params={"on_conflict": "forecast_id"},
            headers={
                "apikey": key, "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=ignore-duplicates,return=representation",
            },
            json=row, timeout=20,
        )
        response.raise_for_status()
        rows = response.json() if response.content else []
        if rows:
            return rows[0]
        existing = self._request(
            "GET", "chart_range_outcomes",
            params={"select": "*", "forecast_id": f"eq.{record_id}", "limit": "1"},
        ) or []
        if not existing:
            raise RuntimeError("chart_range_outcome_insert_not_confirmed")
        return existing[0]

    def history(self, key: dict[str, str], limit: int = 1000) -> list[dict[str, Any]]:
        params = {
            "select": "*,chart_range_outcomes(*)",
            **{name: f"eq.{value}" for name, value in key.items()},
            "order": "origin_candle_open_utc.desc",
            "limit": str(min(1000, max(1, limit))),
        }
        forecasts = self._request("GET", "chart_range_forecasts", params=params) or []
        return [self._with_outcome(row) for row in forecasts]


def _independent(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored = [row for row in records if (row.get("outcome") or {}).get("status") == "scored"]
    scored.sort(key=lambda row: str(row.get("origin_candle_open_utc", "")))
    selected: list[dict[str, Any]] = []
    last_target: datetime | None = None
    for row in scored:
        outcome = row.get("outcome") or {}
        try:
            origin = _stamp(row["origin_candle_open_utc"])
            target = _stamp(outcome.get("target_candle_open_utc") or row["target_candle_open_utc"])
        except (KeyError, TypeError, ValueError):
            continue
        if last_target is None or origin >= last_target:
            selected.append(row)
            last_target = target
    return selected


def _interval_score(lower: float, upper: float, actual: float, alpha: float) -> float:
    """Gneiting-Raftery interval score in pips for a central (1-alpha) band."""
    width = max(0.0, upper - lower) / PIP
    penalty = max(lower - actual, 0.0) + max(actual - upper, 0.0)
    return float(width + (2.0 / alpha) * penalty / PIP)


def _summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [row for row in records if (row.get("outcome") or {}).get("status") == "scored"]
    independent = _independent(records)

    def metric(rows: list[dict[str, Any]], key: str):
        values = [
            float((row.get("outcome") or {}).get(key))
            for row in rows
            if (row.get("outcome") or {}).get(key) is not None
            and np.isfinite(float((row.get("outcome") or {}).get(key)))
        ]
        return float(np.mean(values)) if values else None

    def coverage(key: str):
        values = [
            bool((row.get("outcome") or {}).get(key))
            for row in independent
            if (row.get("outcome") or {}).get(key) is not None
        ]
        return float(np.mean(values)) if values else None

    worst = sorted(
        scored,
        key=lambda row: float((row.get("outcome") or {}).get("interval_score_90_pips") or 0),
        reverse=True,
    )[:5]
    n_ind = len(independent)
    return {
        "status": "provisional" if n_ind < 30 else "evaluated",
        "range_type": "no_drift",
        "centre_method": "current_completed_candle_close",
        "forecasts_scored": len(scored),
        "forecasts_independent": n_ind,
        "overlapping_forecasts": max(0, len(scored) - n_ind),
        "independence_rule": "Greedy chronological selection using the actual target candle recorded at settlement.",
        "coverage_50": coverage("covered_50"),
        "coverage_90": coverage("covered_90"),
        "mean_interval_score_50_pips": metric(independent, "interval_score_50_pips"),
        "mean_interval_score_90_pips": metric(independent, "interval_score_90_pips"),
        "worst_misses": [{
            "issued_at": row.get("issued_at"),
            "target_candle_open_utc": (row.get("outcome") or {}).get("target_candle_open_utc") or row.get("target_candle_open_utc"),
            "origin_price": row.get("origin_price"),
            "actual_price": (row.get("outcome") or {}).get("actual_price"),
            "interval_score_90_pips": (row.get("outcome") or {}).get("interval_score_90_pips"),
            "outside_90": not bool((row.get("outcome") or {}).get("covered_90")),
        } for row in worst],
        "minimum_independent_outcomes": 30,
    }


def _monthly_review(records: list[dict[str, Any]]) -> dict[str, Any]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)
    recent = [row for row in records if _stamp(row["issued_at"]) >= cutoff]
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in recent:
        groups.setdefault("volatility:" + str(row.get("volatility_bucket") or "unknown"), []).append(row)
        groups.setdefault("session:" + str(row.get("session_bucket") or "unknown"), []).append(row)
        groups.setdefault("news:" + str(row.get("news_day_status") or "unknown"), []).append(row)
    output = []
    for name, rows in sorted(groups.items()):
        summary = _summary(rows)
        proposal = None
        if summary["status"] == "provisional":
            proposal = "Collect at least 30 independent scored outcomes before considering a range or model change."
        elif summary["coverage_90"] is not None and summary["coverage_90"] < 0.85:
            proposal = "Review widening the 90% range calibration for this slice; proposal only."
        elif summary["coverage_90"] is not None and summary["coverage_90"] > 0.97:
            proposal = "Review whether the 90% range is unnecessarily wide for this slice; proposal only."
        output.append({"segment": name, **summary, "proposal": proposal, "automatic_changes_applied": False})
    return {
        "status": "provisional" if len(_independent(recent)) < 30 else "reviewable",
        "window_days": 30,
        "window_start": _iso(cutoff),
        "window_end": _iso(datetime.now(timezone.utc)),
        "segments": output,
        "automatic_changes_applied": False,
        "minimum_independent_outcomes": 30,
    }


def saved_range_summary(
    *, provider: str, route: str, history_mode: str, timeframe: str,
    store: ChartRangeStore | None = None,
) -> dict[str, Any]:
    """Read saved forecast/outcome records only; chart requests never issue or settle."""
    instance = store or ChartRangeStore()
    key = {
        "provider": provider, "route": route, "history_mode": history_mode,
        "timeframe": timeframe,
    }
    history = instance.history(key)
    latest = history[0] if history else None
    if latest is None:
        return {
            "status": "warming",
            "range_type": "no_drift",
            "points": [],
            "track_record": _summary([]),
            "monthly_review": _monthly_review([]),
            "forecasting_trigger": "scheduled_closed_candle_job_only",
        }
    return {
        "status": "available",
        "range_type": "no_drift",
        "origin_candle_open_utc": latest.get("origin_candle_open_utc"),
        "target_candle_open_utc": latest.get("target_candle_open_utc"),
        "horizon_bars": latest.get("horizon_bars"),
        "points": latest.get("range_points") or [],
        "range_record_id": latest.get("id"),
        "record_immutable": True,
        "track_record": _summary(history),
        "monthly_review": _monthly_review(history),
        "forecasting_trigger": "scheduled_closed_candle_job_only",
        "trading_enabled": False,
    }


def journal_and_score(
    candles: list[dict[str, Any]], *, provider: str, route: str, history_mode: str,
    timeframe: str, store: ChartRangeStore | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Settle eligible vintages safely, and issue only from a fresh source candle."""
    instance = store or ChartRangeStore()
    key = {
        "provider": provider, "route": route, "history_mode": history_mode,
        "timeframe": timeframe,
    }
    completed = [
        row for row in candles
        if row.get("is_complete", row.get("complete", True)) is True
        and row.get("model_eligible", True) is True
        and row.get("forecast_feature_eligible", True) is True
    ]
    completed.sort(key=lambda row: str(row.get("time", "")))
    if not completed:
        return {
            "status": "warming", "points": [],
            "track_record": _summary([]), "monthly_review": _monthly_review([]),
            "reason": "no_forecast_eligible_completed_candles",
            "scored_now": 0, "skipped_for_gaps": 0,
        }

    timeframe_key = timeframe.upper()
    seconds = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}[timeframe_key]
    time_keys = [_iso(_stamp(row["time"])) for row in completed]
    row_by_time = dict(zip(time_keys, completed))
    latest_time = time_keys[-1]
    latest_close_time = _stamp(latest_time) + timedelta(seconds=seconds)
    checked_at = _stamp(now_utc or datetime.now(timezone.utc))

    # Settle records before applying source freshness. A stale feed may still
    # contain the exact target candles for older vintages.
    scored_now = 0
    skipped_for_gaps = 0
    for record in instance.pending(key, latest_time):
        try:
            origin_key = _iso(_stamp(record["origin_candle_open_utc"]))
            horizon = int(record.get("horizon_bars") or HORIZONS[timeframe_key])
            expected_times = future_times(origin_key, timeframe_key, horizon)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not expected_times:
            continue

        expected_target = expected_times[-1]
        # The target is not mature until its expected candle is present in
        # source time. Do not use positional list offsets as a substitute.
        if expected_target > latest_time:
            continue

        # Market closures are excluded by future_times (New York DST-aware FX
        # sessions). Every expected open candle must still exist in the
        # eligible source history; otherwise the target window has a data gap.
        missing_expected = [stamp for stamp in expected_times if stamp not in row_by_time]
        if missing_expected:
            skipped_for_gaps += 1
            continue

        target_row = row_by_time[expected_target]
        actual = float(target_row["close"])
        lower50, upper50 = float(record["lower50"]), float(record["upper50"])
        lower90, upper90 = float(record["lower90"]), float(record["upper90"])
        outcome = {
            "status": "scored",
            "target_candle_open_utc": expected_target,
            "actual_price": actual,
            "covered_50": lower50 <= actual <= upper50,
            "covered_90": lower90 <= actual <= upper90,
            "interval_score_50_pips": _interval_score(lower50, upper50, actual, 0.50),
            "interval_score_90_pips": _interval_score(lower90, upper90, actual, 0.10),
            "settlement_policy": "exact_expected_source_candles_with_normal_fx_weekend_closures_only",
            "horizon_bars": horizon,
        }
        instance.score(str(record["id"]), outcome)
        scored_now += 1

    history = instance.history(key)
    source_age = checked_at - latest_close_time
    if source_age > timedelta(hours=2):
        return {
            "status": "warming",
            "range_type": "no_drift",
            "points": [],
            "reason": "stale_source_candles",
            "latest_candle_open_utc": latest_time,
            "latest_candle_close_utc": _iso(latest_close_time),
            "source_age_seconds": max(0.0, source_age.total_seconds()),
            "scored_now": scored_now,
            "skipped_for_gaps": skipped_for_gaps,
            "track_record": _summary(history),
            "monthly_review": _monthly_review(history),
            "forecasting_trigger": "scheduled_closed_candle_job_only",
            "trading_enabled": False,
        }

    origin = latest_time
    record_key = {**key, "origin_candle_open_utc": origin}
    existing = instance.get(record_key)
    if existing:
        forecast = existing
    else:
        calculated = calculate_likely_range(completed, timeframe)
        if calculated.get("status") != "available":
            return {
                "status": calculated.get("status", "warming"),
                "range_type": "no_drift",
                "points": [],
                "reason": calculated.get("reason"),
                "minimum_prior_origins": calculated.get("minimum_prior_origins", MIN_CALIBRATION),
                "minimum_history": calculated.get("minimum_history"),
                "completed_candles": len(completed),
                "scored_now": scored_now,
                "skipped_for_gaps": skipped_for_gaps,
                "track_record": _summary(history),
                "monthly_review": _monthly_review(history),
            }
        terminal = calculated["terminal"]
        record = {
            **key,
            "origin_candle_open_utc": origin,
            "issued_at": _iso(checked_at),
            "target_candle_open_utc": terminal["time"],
            "horizon_bars": calculated["horizon_bars"],
            "origin_price": calculated["origin_price"],
            "median": terminal["median"],
            "lower50": terminal["lower50"], "upper50": terminal["upper50"],
            "lower90": terminal["lower90"], "upper90": terminal["upper90"],
            "range_points": calculated["points"],
            "volatility_metric_pips": calculated["volatility_metric_pips"],
            "volatility_bucket": calculated["volatility_bucket"],
            "volatility_thresholds_pips": calculated["volatility_thresholds_pips"],
            "session_bucket": calculated["session_bucket"],
            "session_bucket_timezone": calculated["session_bucket_timezone"],
            "news_day_status": calculated["calendar"].get("status", "unknown"),
            "news_event_count": calculated["calendar"].get("event_count"),
            "news_context": calculated["calendar"],
            "algorithm": calculated["algorithm"],
        }
        forecast = instance.insert_if_absent(record)

    history = instance.history(key)
    return {
        "status": "available",
        "range_type": "no_drift",
        "origin_candle_open_utc": forecast.get("origin_candle_open_utc"),
        "target_candle_open_utc": forecast.get("target_candle_open_utc"),
        "horizon_bars": forecast.get("horizon_bars"),
        "points": forecast.get("range_points") or [],
        "range_record_id": forecast.get("id"),
        "record_immutable": True,
        "scored_now": scored_now,
        "skipped_for_gaps": skipped_for_gaps,
        "track_record": _summary(history),
        "monthly_review": _monthly_review(history),
        "forecasting_trigger": "scheduled_closed_candle_job_only",
        "trading_enabled": False,
    }
