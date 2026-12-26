"""Causality-safe FX cross-rate reconstruction and synthetic candle aggregation.

Prices are reconstructed from timestamped bid/ask quotes. This module deliberately
does not infer executable quotes from OHLC bars: component quotes must be
synchronized first, then synthetic observations are aggregated into candles.
All timestamps are timezone-aware UTC datetimes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Iterable, Mapping, Sequence


class SyntheticFXError(ValueError):
    """Raised when an FX quote, route, or synchronization window is invalid."""


@dataclass(frozen=True)
class FXQuote:
    base: str
    quote: str
    bid: float
    ask: float
    timestamp: datetime
    source: str = "unknown"

    def __post_init__(self) -> None:
        base, quote = self.base.upper().strip(), self.quote.upper().strip()
        if not base or not quote or base == quote:
            raise SyntheticFXError("FX quote requires two distinct currency codes")
        if not (isfinite(self.bid) and isfinite(self.ask) and 0 < self.bid <= self.ask):
            raise SyntheticFXError("FX quote must have finite positive bid <= ask")
        _require_utc(self.timestamp)
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "quote", quote)


@dataclass(frozen=True)
class SyntheticQuote:
    base: str
    quote: str
    bid: float
    ask: float
    timestamp: datetime
    component_timestamps: tuple[datetime, ...]
    component_sources: tuple[str, ...]
    route: tuple[str, ...]
    component_skew_ms: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


def _require_utc(value: datetime) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise SyntheticFXError("timestamps must be timezone-aware")
    if value.utcoffset() != timedelta(0):
        raise SyntheticFXError("timestamps must be normalized to UTC")


def _oriented_bid_ask(quote: FXQuote, source: str, target: str) -> tuple[float, float]:
    """Return executable conversion bid/ask for source -> target."""
    if quote.base == source and quote.quote == target:
        return quote.bid, quote.ask
    if quote.base == target and quote.quote == source:
        # Inverting a quote reverses the sides: bid=1/ask, ask=1/bid.
        return 1.0 / quote.ask, 1.0 / quote.bid
    raise SyntheticFXError(f"quote {quote.base}/{quote.quote} cannot convert {source}->{target}")


def _latest_not_after(
    quotes: Sequence[FXQuote], source: str, target: str, as_of: datetime
) -> FXQuote | None:
    candidates = [
        item for item in quotes
        if ((item.base == source and item.quote == target)
            or (item.base == target and item.quote == source))
        and item.timestamp <= as_of
    ]
    return max(candidates, key=lambda item: item.timestamp) if candidates else None


def reconstruct_cross(
    route: Sequence[str],
    quotes: Iterable[FXQuote],
    *,
    as_of: datetime,
    max_component_age: timedelta = timedelta(seconds=2),
    max_component_skew: timedelta = timedelta(milliseconds=500),
) -> SyntheticQuote:
    """Reconstruct a cross along a currency route using only quotes known at as_of.

    Example routes: EUR->GBP->USD, EUR->JPY->USD, EUR->CHF->USD.
    The oldest component determines the effective observation timestamp. This
    avoids assigning a synthetic quote a timestamp later than all its inputs.
    """
    _require_utc(as_of)
    if max_component_age < timedelta(0) or max_component_skew < timedelta(0):
        raise SyntheticFXError("age and skew limits must be non-negative")
    nodes = tuple(str(node).upper().strip() for node in route)
    if len(nodes) < 2 or any(not node for node in nodes) or len(set(nodes)) != len(nodes):
        raise SyntheticFXError("route must contain at least two distinct currency codes")
    available = tuple(quotes)
    selected: list[FXQuote] = []
    bid, ask = 1.0, 1.0
    for source, target in zip(nodes, nodes[1:]):
        item = _latest_not_after(available, source, target, as_of)
        if item is None:
            raise SyntheticFXError(f"missing non-future quote for {source}/{target}")
        age = as_of - item.timestamp
        if age > max_component_age:
            raise SyntheticFXError(f"stale component quote for {source}/{target}")
        leg_bid, leg_ask = _oriented_bid_ask(item, source, target)
        bid *= leg_bid
        ask *= leg_ask
        selected.append(item)
    stamps = tuple(item.timestamp for item in selected)
    skew = max(stamps) - min(stamps)
    if skew > max_component_skew:
        raise SyntheticFXError("component quote timestamps exceed synchronization skew")
    if not (isfinite(bid) and isfinite(ask) and 0 < bid <= ask):
        raise SyntheticFXError("reconstructed cross is not a valid bid/ask quote")
    return SyntheticQuote(
        base=nodes[0],
        quote=nodes[-1],
        bid=bid,
        ask=ask,
        timestamp=min(stamps),
        component_timestamps=stamps,
        component_sources=tuple(item.source for item in selected),
        route=nodes,
        component_skew_ms=skew.total_seconds() * 1000.0,
    )


def reconstruct_standard_routes(
    quotes: Iterable[FXQuote],
    *,
    as_of: datetime,
    max_component_age: timedelta = timedelta(seconds=2),
    max_component_skew: timedelta = timedelta(milliseconds=500),
) -> dict[str, SyntheticQuote]:
    """Attempt the initial GBP, JPY and CHF routes independently.

    A failed route is omitted; callers should retain its failure reason separately
    if they need a detailed diagnostic report.
    """
    routes = {
        "GBP": ("EUR", "GBP", "USD"),
        "JPY": ("EUR", "JPY", "USD"),
        "CHF": ("EUR", "CHF", "USD"),
    }
    quote_list = tuple(quotes)
    results: dict[str, SyntheticQuote] = {}
    for name, route in routes.items():
        try:
            results[name] = reconstruct_cross(
                route, quote_list, as_of=as_of,
                max_component_age=max_component_age,
                max_component_skew=max_component_skew,
            )
        except SyntheticFXError:
            continue
    return results


def _bucket_start(timestamp: datetime, timeframe: str) -> datetime:
    _require_utc(timestamp)
    durations = {"M15": 900, "H1": 3600, "H4": 14400}
    seconds = durations.get(timeframe.upper())
    if seconds is None:
        raise SyntheticFXError(f"unsupported synthetic timeframe: {timeframe}")
    epoch = int(timestamp.timestamp())
    return datetime.fromtimestamp(epoch - epoch % seconds, tz=timezone.utc)


def aggregate_synthetic_candles(
    observations: Iterable[SyntheticQuote],
    *,
    timeframe: str,
    minimum_observations: int = 2,
) -> list[dict[str, object]]:
    """Aggregate one route's synchronized synthetic quotes into midpoint OHLC.

    Bid and ask OHLC are retained separately. Incomplete buckets are not
    silently forward-filled; callers must decide session/completeness policy.
    """
    if minimum_observations < 1:
        raise SyntheticFXError("minimum_observations must be at least one")
    ordered = sorted(observations, key=lambda item: item.timestamp)
    buckets: dict[datetime, list[SyntheticQuote]] = {}
    seen: set[datetime] = set()
    for item in ordered:
        if item.timestamp in seen:
            raise SyntheticFXError("duplicate synthetic observation timestamp")
        seen.add(item.timestamp)
        buckets.setdefault(_bucket_start(item.timestamp, timeframe), []).append(item)
    candles: list[dict[str, object]] = []
    for start, rows in sorted(buckets.items()):
        if len(rows) < minimum_observations:
            continue
        mids = [row.mid for row in rows]
        bids = [row.bid for row in rows]
        asks = [row.ask for row in rows]
        candles.append({
            "time": start.isoformat().replace("+00:00", "Z"),
            "open": mids[0],
            "high": max(mids),
            "low": min(mids),
            "close": mids[-1],
            "bid_open": bids[0],
            "bid_high": max(bids),
            "bid_low": min(bids),
            "bid_close": bids[-1],
            "ask_open": asks[0],
            "ask_high": max(asks),
            "ask_low": min(asks),
            "ask_close": asks[-1],
            "spread_open": asks[0] - bids[0],
            "spread_high": max(a - b for a, b in zip(asks, bids)),
            "spread_low": min(a - b for a, b in zip(asks, bids)),
            "spread_close": asks[-1] - bids[-1],
            "observation_count": len(rows),
            "max_component_skew_ms": max(row.component_skew_ms for row in rows),
            "route": list(rows[0].route),
            "component_sources": list(rows[0].component_sources),
            "complete": False,
            "completeness_note": "quote-count threshold met; session coverage not yet certified",
        })
    return candles
