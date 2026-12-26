"""Canonical, provenance-aware data snapshots for the V6 intelligence fabric."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class DataSnapshot:
    snapshot_id: str
    symbol: str
    timeframe: str
    provider: str
    provider_family: str
    upstream_sources: tuple[str, ...]
    independence_status: str
    retrieved_at: str
    observation_count: int
    first_observation_at: str | None
    last_observation_at: str | None
    quality: dict[str, Any]
    observations: tuple[dict[str, Any], ...]
    schema_version: str = "1.0"


def _provider_lineage(provider: str, metadata: dict[str, Any]) -> tuple[str, tuple[str, ...], str]:
    """Resolve only evidenced lineage; unknown provenance is never called independent."""
    explicit = metadata.get("upstream_sources") or metadata.get("source_lineage") or []
    upstream = tuple(sorted({str(x).strip().lower() for x in explicit if str(x).strip()}))
    name = provider.strip().lower()
    if upstream:
        family = upstream[0] if len(upstream) == 1 else "shared:" + ",".join(upstream)
        return family, upstream, "derived"
    if "twelve data" in name:
        return "twelve_data", (), "provider_declared"
    if "yahoo" in name:
        return "yahoo_finance", (), "provider_declared"
    if "oanda" in name:
        return "oanda_v20", (), "provider_declared"
    if "alpha vantage" in name:
        return "alpha_vantage", (), "provider_declared"
    if "dukascopy" in name:
        return "dukascopy", (), "provider_declared"
    if "biquote" in name:
        return "unknown_biquote_lineage", (), "unknown"
    return "unknown:" + (name or "unspecified"), (), "unknown"


def build_data_snapshot(frame: pd.DataFrame, metadata: dict[str, Any], *,
                        symbol: str = "EUR/USD", timeframe: str = "H1") -> DataSnapshot:
    if frame is None or frame.empty:
        raise ValueError("intelligence_snapshot_requires_observations")
    ordered = frame.sort_index()
    provider = str(metadata.get("source") or ordered.attrs.get("source") or "unknown")
    family, upstream, independence = _provider_lineage(provider, metadata)
    rows = []
    for timestamp, row in ordered.iterrows():
        stamp = pd.Timestamp(timestamp)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        else:
            stamp = stamp.tz_convert("UTC")
        item = {"time": stamp.isoformat()}
        for key in ("open", "high", "low", "close", "volume"):
            if key in row and pd.notna(row[key]):
                item[key] = float(row[key])
        rows.append(item)
    retrieved = str(metadata.get("retrieved_at_utc") or datetime.now(timezone.utc).isoformat())
    quality = metadata.get("quality") or {}
    identity = {
        "symbol": symbol, "timeframe": timeframe.upper(), "provider": provider,
        "provider_family": family, "observations": rows,
    }
    digest = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return DataSnapshot(
        snapshot_id=digest, symbol=symbol, timeframe=timeframe.upper(),
        provider=provider, provider_family=family, upstream_sources=upstream,
        independence_status=independence, retrieved_at=retrieved,
        observation_count=len(rows), first_observation_at=rows[0]["time"],
        last_observation_at=rows[-1]["time"], quality=quality,
        observations=tuple(rows),
    )


def snapshot_payload(snapshot: DataSnapshot) -> dict[str, Any]:
    payload = asdict(snapshot)
    payload["upstream_sources"] = list(snapshot.upstream_sources)
    payload["observations"] = list(snapshot.observations)
    return payload



def build_source_series_snapshot(series_id: str, observations: list[dict[str, Any]], *,
                                 provider: str = "FRED", retrieved_at: str | None = None) -> dict[str, Any]:
    """Create an immutable content-addressed snapshot of an auxiliary source series."""
    cleaned = []
    for row in observations:
        stamp = pd.Timestamp(row["observed_at"])
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        else:
            stamp = stamp.tz_convert("UTC")
        value = float(row["value"])
        if not pd.notna(value):
            continue
        cleaned.append({"observed_at": stamp.isoformat(), "value": value})
    if not cleaned:
        raise ValueError("source_series_snapshot_empty")
    identity = {"series_id": series_id, "provider": provider, "observations": cleaned}
    digest = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return {
        "snapshot_id": digest, "series_id": series_id, "provider": provider,
        "retrieved_at": retrieved_at or datetime.now(timezone.utc).isoformat(),
        "observation_count": len(cleaned),
        "first_observation_at": cleaned[0]["observed_at"],
        "last_observation_at": cleaned[-1]["observed_at"],
        "observations": cleaned, "schema_version": "1.0",
    }



def build_provider_data_snapshots(evidence: dict[str, Any]) -> dict[str, DataSnapshot]:
    """Convert complete provider-comparison observations into immutable snapshots."""
    result = {}
    full = evidence.get("_source_snapshots") or {}
    providers = evidence.get("providers") or {}
    for provider, rows in full.items():
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        if "candle_open_utc" not in frame:
            continue
        frame["candle_open_utc"] = pd.to_datetime(frame["candle_open_utc"], utc=True)
        frame = frame.set_index("candle_open_utc")[["open", "high", "low", "close"]]
        provider_detail = providers.get(provider) or {}
        # Snapshot provenance must use that provider's original fetch time,
        # not the current comparison-request time. A cached frame must retain
        # its source age when persisted to the intelligence fabric.
        source_fetched_at = (
            provider_detail.get("source_fetched_at_utc")
            or rows[-1].get("retrieved_at_utc")
            or evidence.get("retrieved_at_utc")
        )
        quality = dict(provider_detail.get("quality") or {})
        quality.update({
            "freshness_status": provider_detail.get("freshness_status"),
            "cache_status": provider_detail.get("cache_status"),
            "cache_age_seconds": provider_detail.get("cache_age_seconds"),
            "stale_cache_fallback": bool(provider_detail.get("stale_cache_fallback")),
            # Persist the source's declared price basis and activity semantics
            # alongside the observations. In particular, never lose the fact
            # that BiQuote tickVolume is quote updates, not traded volume, or
            # that Dukascopy midpoint candles were formed from same-time ticks.
            "provider_data_semantics": dict(provider_detail.get("data_semantics") or {}),
        })
        metadata = {
            "source": provider,
            "retrieved_at_utc": source_fetched_at,
            "quality": quality,
        }
        result[provider] = build_data_snapshot(
            frame, metadata, symbol=str(evidence.get("symbol", "EUR/USD")),
            timeframe=str(evidence.get("timeframe", "H1")),
        )
    return result
