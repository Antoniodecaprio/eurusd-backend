"""Immutable append-only archive for raw BiQuote ticks and synthetic FX candles.

Uses the existing v6_source_series_snapshots table through IntelligenceStore;
no schema migration or additional database dependency is required.
"""
from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite
from hashlib import sha256
import json
from typing import Any, Iterable

from .intelligence.store import IntelligenceStore
from .synthetic_fx import FXQuote

RAW_TICK_SERIES_PREFIX = "BIQUOTE_TICK:"
SYNTHETIC_CANDLE_SERIES_PREFIX = "SYNTHETIC_EURUSD:"
SYNTHETIC_COMPONENT_HISTORY_SERIES_PREFIX = "SYNTHETIC_EURUSD_COMPONENT_HISTORY:"
SYNTHETIC_CLOSE_SERIES_PREFIX = "SYNTHETIC_EURUSD_CLOSE:"


def _utc_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("archive timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _content_snapshot(
    series_id: str,
    provider: str,
    observations: list[dict[str, Any]],
    *,
    retrieved_at: datetime | None = None,
) -> dict[str, Any]:
    if not observations:
        raise ValueError("synthetic archive refuses empty observation batches")
    captured = _utc_iso(retrieved_at or datetime.now(timezone.utc))
    identity = {
        "series_id": series_id,
        "provider": provider,
        "observations": observations,
    }
    digest = sha256(json.dumps(
        identity, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()
    times = [
        str(
            row.get("observed_at")
            or row.get("time")
            or row.get("bar_open_time")
        )
        for row in observations
        if row.get("observed_at") or row.get("time") or row.get("bar_open_time")
    ]
    return {
        "snapshot_id": digest,
        "series_id": series_id,
        "provider": provider,
        "retrieved_at": captured,
        "observation_count": len(observations),
        "first_observation_at": min(times) if times else None,
        "last_observation_at": max(times) if times else None,
        "observations": observations,
        "schema_version": "1.0",
    }


def quote_to_record(quote: FXQuote) -> dict[str, Any]:
    return {
        "observed_at": _utc_iso(quote.timestamp),
        "available_at": _utc_iso(quote.available_at),
        "base": quote.base,
        "quote": quote.quote,
        "bid": float(quote.bid),
        "ask": float(quote.ask),
        "mid": (float(quote.bid) + float(quote.ask)) / 2.0,
        "source": quote.source,
        "availability_timestamp_verified": quote.available_at is not None,
        "price_semantics": "provider_bid_ask_quote",
    }


def persist_tick_quotes(
    symbol: str,
    quotes: Iterable[FXQuote],
    *,
    provider: str = "BiQuote",
    store: IntelligenceStore | None = None,
) -> dict[str, Any]:
    pair = str(symbol).strip().upper()
    quote_list = list(quotes)
    if pair != "ALL":
        expected = pair
        if len(expected) != 6 or any(
            item.base + item.quote != expected
            and item.quote + item.base != expected
            for item in quote_list
        ):
            raise ValueError("tick batch contains a quote outside the requested symbol")
    records = [quote_to_record(item) for item in quote_list]
    snapshot = _content_snapshot(
        f"{RAW_TICK_SERIES_PREFIX}{pair}", provider, records
    )
    target = store or IntelligenceStore(request_timeout=8.0)
    saved = bool(target.save_source_series_snapshot(snapshot))
    return {
        "status": "saved_or_existing" if saved else "not_confirmed",
        "snapshot_id": snapshot["snapshot_id"],
        "series_id": snapshot["series_id"],
        "series_kind": series_kind,
        "rows": len(records),
        "provider": provider,
    }


def persist_synthetic_candles(
    route_name: str,
    timeframe: str,
    candles: Iterable[dict[str, Any]],
    *,
    provider: str = "synthetic_fx_engine_v1",
    series_kind: str = "biquote",
    store: IntelligenceStore | None = None,
) -> dict[str, Any]:
    route = str(route_name).strip().upper()
    tf = str(timeframe).strip().upper()
    if route not in {"GBP", "JPY", "CHF", "DIRECT"} or tf not in {"M15", "H1", "H4", "D1"}:
        raise ValueError("unsupported synthetic or direct reference route/timeframe")
    prefixes = {
        "biquote": SYNTHETIC_CANDLE_SERIES_PREFIX,
        "component_history": SYNTHETIC_COMPONENT_HISTORY_SERIES_PREFIX,
    }
    if series_kind not in prefixes:
        raise ValueError("series_kind must be biquote or component_history")
    records = [dict(row) for row in candles]
    bucket_seconds = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}[tf]
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    for row in records:
        raw_time = str(row.get("time") or "").strip()
        if not raw_time:
            raise ValueError("synthetic candle requires a bucket timestamp")
        try:
            parsed_time = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
            if parsed_time.tzinfo is None or parsed_time.utcoffset() is None:
                raise ValueError("naive timestamp")
        except ValueError as exc:
            raise ValueError("synthetic candle timestamp must be ISO-8601 with timezone") from exc
        parsed_time = parsed_time.astimezone(timezone.utc)
        offset_seconds = (parsed_time - epoch).total_seconds()
        if abs(offset_seconds % bucket_seconds) > 1e-6:
            raise ValueError(
                f"synthetic candle time is not aligned to its {tf} UTC bucket"
            )
        row["time"] = _utc_iso(parsed_time)

        complete = row.get("complete", False)
        model_eligible = row.get("model_eligible", False)
        if not isinstance(complete, bool):
            raise ValueError("synthetic candle complete flag must be boolean")
        if not isinstance(model_eligible, bool):
            raise ValueError("synthetic candle model_eligible flag must be boolean")
        row["complete"] = complete
        row["model_eligible"] = model_eligible
        row.setdefault("source_independence_status", "not_verified")

        present_ohlc = [
            field for field in ("open", "high", "low", "close")
            if field in row
        ]
        values: dict[str, float] = {}
        for field in present_ohlc:
            try:
                value = float(row[field])
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"synthetic candle {field} must be numeric") from exc
            if not isfinite(value) or value <= 0:
                raise ValueError(
                    f"synthetic candle {field} must be finite and positive"
                )
            values[field] = value
        if len(present_ohlc) == 4:
            if values["high"] < max(values["open"], values["close"], values["low"]):
                raise ValueError("synthetic candle high violates OHLC bounds")
            if values["low"] > min(values["open"], values["close"], values["high"]):
                raise ValueError("synthetic candle low violates OHLC bounds")
            for field, value in values.items():
                row[field] = value
        elif complete or model_eligible:
            raise ValueError("complete or model-eligible candle requires full OHLC")

        if model_eligible and not complete:
            raise ValueError("incomplete synthetic candle cannot be model-eligible")
        if model_eligible and row.get("forecast_feature_eligible") is False:
            raise ValueError("forecast-ineligible candle cannot be model-eligible")
        if route == "DIRECT":
            row["price_semantics"] = "direct_biquote_eurusd_bid_ask_tick_mid_ohlc"
            row["source_independence_status"] = "unknown_biquote_upstream_lineage"
            row["model_eligible"] = False
            row["forecast_feature_eligible"] = False
    snapshot = _content_snapshot(
        f"{prefixes[series_kind]}{route}:{tf}", provider, records
    )
    target = store or IntelligenceStore(request_timeout=8.0)
    saved = bool(target.save_source_series_snapshot(snapshot))
    return {
        "status": "saved_or_existing" if saved else "not_confirmed",
        "snapshot_id": snapshot["snapshot_id"],
        "series_id": snapshot["series_id"],
        "rows": len(records),
        "model_eligible_rows": sum(row.get("model_eligible") is True for row in records),
    }


def _load_series_snapshots(
    series_id: str,
    *,
    limit: int = 50,
    store: IntelligenceStore | None = None,
) -> list[dict[str, Any]]:
    target = store or IntelligenceStore(request_timeout=8.0)
    requested = max(1, min(int(limit), 5000))
    page_size = 100
    loaded: list[dict[str, Any]] = []
    offset = 0
    while len(loaded) < requested:
        page = target.recent_source_series_by_id(
            series_id,
            limit=min(page_size, requested - len(loaded)),
            include_observations=True,
            offset=offset,
        )
        if not page:
            break
        loaded.extend(
            snapshot for snapshot in page
            if isinstance(snapshot.get("observations"), list)
        )
        offset += len(page)
        if len(page) < page_size:
            break
    return loaded[:requested]


def load_tick_archive_watermarks(
    *,
    limit: int = 100,
    store: IntelligenceStore | None = None,
) -> dict[str, datetime]:
    """Return latest per-pair event timestamps from recent combined raw batches."""
    snapshots = _load_series_snapshots(
        f"{RAW_TICK_SERIES_PREFIX}ALL",
        limit=max(1, min(int(limit), 100)),
        store=store,
    )
    latest: dict[str, datetime] = {}
    for snapshot in snapshots:
        for row in snapshot.get("observations") or []:
            try:
                symbol = str(row["base"]).upper() + str(row["quote"]).upper()
                if len(symbol) != 6:
                    continue
                stamp = datetime.fromisoformat(
                    str(row["observed_at"]).replace("Z", "+00:00")
                ).astimezone(timezone.utc)
            except (KeyError, TypeError, ValueError):
                continue
            if stamp > latest.get(symbol, datetime.min.replace(tzinfo=timezone.utc)):
                latest[symbol] = stamp
    return latest




def persist_synthetic_close_series(
    route_name: str,
    timeframe: str,
    observations: Iterable[dict[str, Any]],
    *,
    provider: str = "synthetic_fx_close_proxy_v1",
    store: IntelligenceStore | None = None,
) -> dict[str, Any]:
    """Persist close-only derived cross series without misrepresenting OHLC."""
    route = str(route_name).strip().upper()
    tf = str(timeframe).strip().upper()
    if route not in {"GBP", "JPY", "CHF"} or tf not in {"M15", "H1", "H4", "D1"}:
        raise ValueError("unsupported synthetic close route or timeframe")
    rows = [dict(row) for row in observations]
    for row in rows:
        if not row.get("bar_open_time") or row.get("close_proxy") is None:
            raise ValueError("synthetic close row requires bar_open_time and close_proxy")
        row["model_eligible"] = False
        row["price_semantics"] = "synthetic_cross_of_completed_component_bar_closes"
        row["has_intrabar_ohlc"] = False
        row["has_bid_ask"] = False
        row.setdefault("receipt_timing_verified", False)
    snapshot = _content_snapshot(
        f"{SYNTHETIC_CLOSE_SERIES_PREFIX}{route}:{tf}", provider, rows
    )
    target = store or IntelligenceStore(request_timeout=8.0)
    saved = bool(target.save_source_series_snapshot(snapshot))
    return {
        "status": "saved_or_existing" if saved else "not_confirmed",
        "snapshot_id": snapshot["snapshot_id"],
        "series_id": snapshot["series_id"],
        "rows": len(rows),
        "model_eligible_rows": 0,
    }


def load_synthetic_close_series(
    route_name: str,
    timeframe: str,
    *,
    limit: int = 3000,
    store: IntelligenceStore | None = None,
) -> list[dict[str, Any]]:
    """Load latest revision per bar-open timestamp from close-proxy snapshots."""
    route = str(route_name).strip().upper()
    tf = str(timeframe).strip().upper()
    series_id = f"{SYNTHETIC_CLOSE_SERIES_PREFIX}{route}:{tf}"
    snapshots = _load_series_snapshots(series_id, limit=100, store=store)
    by_time: dict[str, dict[str, Any]] = {}
    for snapshot in reversed(snapshots):
        for row in snapshot.get("observations") or []:
            stamp = str(row.get("bar_open_time") or "")
            if stamp:
                candidate = dict(row)
                candidate["archive_snapshot_id"] = snapshot.get("snapshot_id")
                by_time[stamp] = candidate
    rows = [by_time[key] for key in sorted(by_time)]
    requested = max(1, min(int(limit), 10000))
    return rows[-requested:]


def load_tick_quotes(
    symbol: str,
    *,
    limit: int = 50,
    store: IntelligenceStore | None = None,
) -> list[FXQuote]:
    pair = str(symbol).strip().upper()
    series_ids = (
        f"{RAW_TICK_SERIES_PREFIX}ALL",
        f"{RAW_TICK_SERIES_PREFIX}{pair}",
    )
    snapshots = []
    for series_id in series_ids:
        snapshots.extend(_load_series_snapshots(series_id, limit=limit, store=store))
    latest_by_identity: dict[tuple[str, str | None], FXQuote] = {}
    for snapshot in sorted(snapshots, key=lambda item: item.get("retrieved_at") or ""):
        for row in snapshot.get("observations") or []:
            try:
                base = str(row["base"]).upper()
                quote_ccy = str(row["quote"]).upper()
                if base + quote_ccy != pair and quote_ccy + base != pair:
                    continue
                timestamp = datetime.fromisoformat(
                    str(row["observed_at"]).replace("Z", "+00:00")
                )
                available = (
                    datetime.fromisoformat(str(row["available_at"]).replace("Z", "+00:00"))
                    if row.get("available_at") else None
                )
                quote = FXQuote(
                    base, quote_ccy,
                    float(row["bid"]), float(row["ask"]),
                    timestamp.astimezone(timezone.utc),
                    str(row.get("source") or snapshot.get("provider") or "archive:source_unreported"),
                    available.astimezone(timezone.utc) if available else None,
                )
            except (KeyError, TypeError, ValueError):
                continue
            key = (_utc_iso(quote.timestamp) or "", _utc_iso(quote.available_at))
            latest_by_identity[key] = quote
    return sorted(
        latest_by_identity.values(),
        key=lambda quote: (quote.timestamp, quote.available_at or quote.timestamp),
    )


def load_synthetic_candles(
    route_name: str,
    timeframe: str,
    *,
    limit: int = 50,
    model_eligible_only: bool = False,
    series_kind: str = "biquote",
    store: IntelligenceStore | None = None,
) -> list[dict[str, Any]]:
    """Load the newest candle revisions without allowing quality downgrades.

    A candle may have many immutable snapshots for the same bucket. A later
    partial or unverified revision must not replace an earlier coverage-certified
    candle. The requested limit is a candle limit, not a snapshot limit, so page
    through the archive until enough usable buckets have been found or the
    bounded snapshot scan is exhausted.
    """
    route = str(route_name).strip().upper()
    tf = str(timeframe).strip().upper()
    prefixes = {
        "biquote": SYNTHETIC_CANDLE_SERIES_PREFIX,
        "component_history": SYNTHETIC_COMPONENT_HISTORY_SERIES_PREFIX,
    }
    if series_kind not in prefixes:
        raise ValueError("series_kind must be biquote or component_history")
    series_id = f"{prefixes[series_kind]}{route}:{tf}"
    requested = max(1, min(int(limit), 5000))
    page_size = 100
    max_snapshots = 5000
    target = store or IntelligenceStore(request_timeout=8.0)
    by_time: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {}
    offset = 0

    def revision_rank(row: dict[str, Any], snapshot: dict[str, Any]) -> tuple[Any, ...]:
        return (
            row.get("complete") is True,
            row.get("model_eligible") is True,
            row.get("availability_timestamps_verified") is True,
            row.get("quality_status") in {
                "coverage_certified",
                "coverage_certified_reference_only",
            },
            str(snapshot.get("retrieved_at") or ""),
            str(snapshot.get("snapshot_id") or ""),
        )

    while offset < max_snapshots:
        page = target.recent_source_series_by_id(
            series_id,
            limit=min(page_size, max_snapshots - offset),
            include_observations=True,
            offset=offset,
        )
        if not page:
            break
        for snapshot in page:
            for row in snapshot.get("observations") or []:
                stamp = str(row.get("time") or "")
                if not stamp:
                    continue
                candidate = dict(row)
                candidate["archive_snapshot_id"] = snapshot.get("snapshot_id")
                candidate["archive_provider"] = snapshot.get("provider")
                rank = revision_rank(candidate, snapshot)
                existing = by_time.get(stamp)
                # Prefer a certified version over a later rejected/partial
                # revision. Among equally qualified versions, use the latest
                # immutable snapshot.
                if existing is None or rank > existing[0]:
                    by_time[stamp] = (rank, candidate)

        offset += len(page)
        current_rows = [item[1] for item in by_time.values()]
        usable_count = sum(
            row.get("model_eligible") is True
            if model_eligible_only
            else row.get("complete") is True
            for row in current_rows
        )
        if usable_count >= requested:
            break
        if len(page) < page_size:
            break

    rows = [by_time[key][1] for key in sorted(by_time)]
    if model_eligible_only:
        rows = [row for row in rows if row.get("model_eligible") is True]
    return rows[-requested:]
