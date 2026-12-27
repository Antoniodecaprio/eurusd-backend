"""Causal FX cross-rate reconstruction from timestamped executable bid/ask quotes.

The core is provider-independent. It never derives executable quotes from OHLC
extremes and never labels an asynchronous quote bundle with a time before all
of its components were observable.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite, log
from statistics import median
from typing import Iterable, Sequence


class SyntheticFXError(ValueError):
    """Invalid quote, route, timing or candle input."""


@dataclass(frozen=True)
class FXQuote:
    base: str
    quote: str
    bid: float
    ask: float
    timestamp: datetime
    source: str
    available_at: datetime | None = None

    def __post_init__(self) -> None:
        base, quote = self.base.upper().strip(), self.quote.upper().strip()
        if not base or not quote or base == quote:
            raise SyntheticFXError("FX quote requires two distinct currency codes")
        if not (isfinite(self.bid) and isfinite(self.ask) and 0 < self.bid <= self.ask):
            raise SyntheticFXError("FX quote must have finite positive bid <= ask")
        if not str(self.source).strip() or str(self.source).strip().lower() in {"unknown", "none", "null"}:
            raise SyntheticFXError("quote source must be explicitly identified")
        _require_utc(self.timestamp)
        if self.available_at is not None:
            _require_utc(self.available_at)
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "quote", quote)
        object.__setattr__(self, "source", str(self.source).strip())

    @property
    def knowledge_time(self) -> datetime:
        """Local receipt/availability time; event time is a fallback proxy only."""
        return self.available_at if self.available_at is not None else self.timestamp


    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


class FXQuoteBook:
    """Reusable event-time index for historical FX quote reconstruction.

    Construction is O(N log N). A lookup starts with O(log N) binary search;
    it may scan older event-time groups when the latest event group was not
    yet received at the requested as-of time. Reuse the same book across replay
    timestamps rather than rebuilding it for each query.
    """

    def __init__(self, quotes: Iterable[FXQuote]) -> None:
        grouped: dict[tuple[str, str], list[FXQuote]] = {}
        for quote in quotes:
            if not isinstance(quote, FXQuote):
                raise SyntheticFXError("FXQuoteBook accepts FXQuote objects only")
            key = tuple(sorted((quote.base, quote.quote)))
            grouped.setdefault(key, []).append(quote)
        self._quotes: dict[tuple[str, str], tuple[FXQuote, ...]] = {}
        self._event_times: dict[tuple[str, str], tuple[datetime, ...]] = {}
        for key, rows in grouped.items():
            ordered = tuple(sorted(
                rows,
                key=lambda item: (
                    item.timestamp, item.knowledge_time,
                    item.source, item.bid, item.ask,
                ),
            ))
            self._quotes[key] = ordered
            self._event_times[key] = tuple(item.timestamp for item in ordered)

    def __len__(self) -> int:
        return sum(len(rows) for rows in self._quotes.values())

    def latest(
        self, base: str, quote: str, *, as_of: datetime
    ) -> FXQuote | None:
        """Find the latest market event quote actually available by as_of."""
        _require_utc(as_of)
        key = tuple(sorted((base.upper(), quote.upper())))
        rows = self._quotes.get(key, ())
        times = self._event_times.get(key, ())
        position = bisect_right(times, as_of) - 1
        while position >= 0:
            event_time = times[position]
            first = position
            while first > 0 and times[first - 1] == event_time:
                first -= 1
            eligible = [
                item for item in rows[first:position + 1]
                if item.knowledge_time <= as_of
            ]
            if eligible:
                # SignalR feeds may emit several legitimate quote changes within
                # one source timestamp second. When receipt times are verified,
                # the last quote actually received is the current quote state.
                verified = [item for item in eligible if item.available_at is not None]
                candidates = verified if verified else eligible
                # Source identity is part of the quote state. Do not select
                # between different upstream sources merely because one
                # arrived a little later inside the same source timestamp.
                source_ids = {item.source for item in candidates}
                if len(source_ids) > 1:
                    raise SyntheticFXError(
                        f"ambiguous same-time sources for {base}/{quote}"
                    )
                latest_knowledge = max(item.knowledge_time for item in candidates)
                latest = [item for item in candidates if item.knowledge_time == latest_knowledge]
                identities = {(item.source, item.bid, item.ask) for item in latest}
                if len(identities) > 1:
                    raise SyntheticFXError(
                        f"ambiguous same-time quote revisions for {base}/{quote}"
                    )
                return latest[-1]
            position = first - 1
        return None


    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid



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
    component_receipt_skew_ms: float | None
    max_component_age_ms: float
    available_at: datetime
    availability_timestamps_verified: bool

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def log_mid(self) -> float:
        return log(self.mid)

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @property
    def relative_spread_bps(self) -> float:
        return 10_000.0 * self.spread / self.mid


def _require_utc(value: datetime) -> None:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise SyntheticFXError("timestamps must be timezone-aware")
    if value.utcoffset() != timedelta(0):
        raise SyntheticFXError("timestamps must be normalized to UTC")


def _oriented_bid_ask(quote: FXQuote, source: str, target: str) -> tuple[float, float]:
    """Executable conversion bounds for source -> target.

    Direct A/B: bid(A->B)=bid(A/B), ask(A->B)=ask(A/B).
    Inverse B/A: bid(B->A)=1/ask(A/B), ask(B->A)=1/bid(A/B).
    """
    if quote.base == source and quote.quote == target:
        return quote.bid, quote.ask
    if quote.base == target and quote.quote == source:
        return 1.0 / quote.ask, 1.0 / quote.bid
    raise SyntheticFXError(f"quote {quote.base}/{quote.quote} cannot convert {source}->{target}")




def reconstruct_cross(
    route: Sequence[str],
    quotes: Iterable[FXQuote] | FXQuoteBook,
    *,
    as_of: datetime,
    max_component_age: timedelta = timedelta(seconds=2),
    max_component_skew: timedelta = timedelta(milliseconds=500),
    max_component_receipt_skew: timedelta = timedelta(seconds=1),
) -> SyntheticQuote:
    """Reconstruct one cross using only component quotes available by as_of.

    The synthetic event timestamp is the latest component timestamp. At that
    instant every selected component quote is already observable. Labelling the
    bundle with its oldest component would introduce look-ahead leakage whenever
    another leg had a newer timestamp.
    """
    _require_utc(as_of)
    if (
        max_component_age < timedelta(0)
        or max_component_skew < timedelta(0)
        or max_component_receipt_skew < timedelta(0)
    ):
        raise SyntheticFXError("age and skew limits must be non-negative")
    nodes = tuple(str(n).upper().strip() for n in route)
    if len(nodes) < 2 or any(not n for n in nodes) or len(set(nodes)) != len(nodes):
        raise SyntheticFXError("route must contain at least two distinct currency codes")
    book = quotes if isinstance(quotes, FXQuoteBook) else FXQuoteBook(quotes)
    selected: list[FXQuote] = []
    bid = ask = 1.0
    for source, target in zip(nodes, nodes[1:]):
        q = book.latest(source, target, as_of=as_of)
        if q is None:
            raise SyntheticFXError(f"missing non-future quote for {source}/{target}")
        if as_of - q.timestamp > max_component_age:
            raise SyntheticFXError(f"stale component quote for {source}/{target}")
        leg_bid, leg_ask = _oriented_bid_ask(q, source, target)
        bid *= leg_bid
        ask *= leg_ask
        selected.append(q)

    stamps = tuple(q.timestamp for q in selected)
    event_time = max(stamps)
    skew = event_time - min(stamps)
    if skew > max_component_skew:
        raise SyntheticFXError("component quote timestamps exceed synchronization skew")
    max_age = max((as_of - stamp).total_seconds() * 1000.0 for stamp in stamps)
    receipt_times = [q.available_at for q in selected if q.available_at is not None]
    receipt_skew_ms: float | None = None
    if len(receipt_times) == len(selected):
        receipt_skew = max(receipt_times) - min(receipt_times)
        receipt_skew_ms = receipt_skew.total_seconds() * 1000.0
        if receipt_skew > max_component_receipt_skew:
            raise SyntheticFXError(
                "component quote receipt timestamps exceed synchronization skew"
            )
    if not (isfinite(bid) and isfinite(ask) and 0 < bid <= ask):
        raise SyntheticFXError("reconstructed cross is not a valid bid/ask quote")
    return SyntheticQuote(
        base=nodes[0], quote=nodes[-1], bid=bid, ask=ask,
        timestamp=event_time, component_timestamps=stamps,
        component_sources=tuple(q.source for q in selected),
        route=nodes, component_skew_ms=skew.total_seconds() * 1000.0,
        component_receipt_skew_ms=receipt_skew_ms,
        max_component_age_ms=max_age,
        available_at=max(q.knowledge_time for q in selected),
        availability_timestamps_verified=all(q.available_at is not None for q in selected),
    )


STANDARD_ROUTES = {
    "GBP": ("EUR", "GBP", "USD"),
    "JPY": ("EUR", "JPY", "USD"),
    "CHF": ("EUR", "CHF", "USD"),
}


def reconstruct_standard_routes(
    quotes: Iterable[FXQuote] | FXQuoteBook,
    *,
    as_of: datetime,
    max_component_age: timedelta = timedelta(seconds=2),
    max_component_skew: timedelta = timedelta(milliseconds=500),
    max_component_receipt_skew: timedelta = timedelta(seconds=1),
) -> dict[str, SyntheticQuote]:
    """Attempt standard routes independently; unavailable routes are omitted."""
    book = quotes if isinstance(quotes, FXQuoteBook) else FXQuoteBook(quotes)
    result: dict[str, SyntheticQuote] = {}
    for name, route in STANDARD_ROUTES.items():
        try:
            result[name] = reconstruct_cross(
                route, book, as_of=as_of,
                max_component_age=max_component_age,
                max_component_skew=max_component_skew,
                max_component_receipt_skew=max_component_receipt_skew,
            )
        except SyntheticFXError:
            continue
    return result


def route_agreement(
    routes: dict[str, SyntheticQuote],
    pip_size: float = 0.0001,
    max_route_skew: timedelta = timedelta(milliseconds=500),
    max_component_receipt_skew: timedelta = timedelta(seconds=1),
) -> dict[str, object]:
    """Compare synchronized same-pair routes without implying executable arbitrage.

    Interval overlap is descriptive only. Synthetic legs from indicative or
    non-firm provider data do not establish that a trade can be executed.
    """
    if not isfinite(pip_size) or pip_size <= 0:
        raise SyntheticFXError("pip_size must be finite and positive")
    if max_route_skew < timedelta(0) or max_component_receipt_skew < timedelta(0):
        raise SyntheticFXError("route skew limits must be non-negative")
    if not routes:
        return {"route_count": 0, "status": "unavailable"}
    values = list(routes.values())
    pairs = {(q.base, q.quote) for q in values}
    if len(pairs) != 1:
        raise SyntheticFXError("route comparison requires the same reconstructed currency pair")
    route_times = [q.timestamp for q in values]
    route_skew = max(route_times) - min(route_times)
    if route_skew > max_route_skew:
        raise SyntheticFXError("route timestamps exceed cross-route synchronization skew")
    availability_times = [q.available_at for q in values]
    availability_skew = max(availability_times) - min(availability_times)
    if availability_skew > max_route_skew:
        raise SyntheticFXError("route availability times exceed cross-route synchronization skew")
    verified_receipt_skews = [
        q.component_receipt_skew_ms
        for q in values
        if q.availability_timestamps_verified
        and q.component_receipt_skew_ms is not None
    ]
    maximum_receipt_skew_ms = (
        max(verified_receipt_skews) if verified_receipt_skews else None
    )
    if (
        maximum_receipt_skew_ms is not None
        and maximum_receipt_skew_ms > max_component_receipt_skew.total_seconds() * 1000.0
    ):
        raise SyntheticFXError("component receipt-time skew exceeds route comparison limit")
    mids = [q.mid for q in values]
    log_mids = [q.log_mid for q in values]
    centre = median(log_mids)
    deviations_pips = [
        abs(value - centre) * median(mids) / pip_size for value in log_mids
    ]
    bids = [q.bid for q in values]
    asks = [q.ask for q in values]
    overlap_bid, overlap_ask = max(bids), min(asks)
    overlap = overlap_bid <= overlap_ask
    signatures = sorted({"+".join(q.component_sources) for q in values})
    return {
        "route_count": len(values),
        "route_timestamp_skew_ms": route_skew.total_seconds() * 1000.0,
        "route_availability_skew_ms": availability_skew.total_seconds() * 1000.0,
        "maximum_component_receipt_skew_ms": maximum_receipt_skew_ms,
        "availability_timestamps_verified": all(
            q.availability_timestamps_verified for q in values
        ),
        "route_mid_median": median(mids),
        "route_mid_range_pips": (max(mids) - min(mids)) / pip_size,
        "route_log_mid_mad_pips": median(deviations_pips),
        "max_route_deviation_from_log_median_pips": max(deviations_pips),
        "bid_ask_intervals_overlap": overlap,
        "overlap_bid": overlap_bid if overlap else None,
        "overlap_ask": overlap_ask if overlap else None,
        "route_spread_median_pips": median([q.spread for q in values]) / pip_size,
        "source_signatures": signatures,
        "distinct_source_signature_count": len(signatures),
        "source_independence_status": "not_verified_from_quote_labels",
        "status": "single_route_no_cross_check" if len(values) == 1 else (
            "routes_with_overlapping_quote_intervals" if overlap else
            "routes_with_disjoint_quote_intervals"
        ),
    }



def _bucket_start(timestamp: datetime, timeframe: str) -> datetime:
    _require_utc(timestamp)
    seconds = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}.get(timeframe.upper())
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
    """Aggregate quote paths into OHLC and within-candle volatility diagnostics.

    Realized variance uses observed quote-to-quote log returns. Parkinson,
    Garman-Klass and Rogers-Satchell are range estimators with diffusion and
    sampling assumptions; they are diagnostics, not annualized forecasts.
    """
    if minimum_observations < 2:
        raise SyntheticFXError("minimum_observations must be at least two")
    # Market OHLC must follow source event-time order. Local receipt time is
    # retained for causal availability checks and as a tie-breaker only; sorting
    # primarily by receipt would turn delayed/out-of-order delivery into a
    # different candle path and distort open, close and realised variance.
    ordered = sorted(
        observations,
        key=lambda q: (q.timestamp, q.available_at or q.timestamp),
    )
    buckets: dict[datetime, list[SyntheticQuote]] = {}
    seen: set[tuple[datetime, datetime | None]] = set()
    event_seen: dict[datetime, list[SyntheticQuote]] = {}
    for q in ordered:
        _require_utc(q.timestamp)
        _require_utc(q.available_at)
        if not (isfinite(q.bid) and isfinite(q.ask) and 0 < q.bid <= q.ask):
            raise SyntheticFXError("invalid synthetic quote supplied to candle aggregator")
        identity = (q.timestamp, q.available_at if q.availability_timestamps_verified else None)
        if identity in seen:
            raise SyntheticFXError("duplicate synthetic observation identity")
        same_event = event_seen.setdefault(q.timestamp, [])
        if same_event and not (
            q.availability_timestamps_verified
            and all(item.availability_timestamps_verified for item in same_event)
            and q.available_at not in {item.available_at for item in same_event}
        ):
            raise SyntheticFXError(
                "multiple same-second observations require distinct verified receipt timestamps"
            )
        seen.add(identity)
        same_event.append(q)
        buckets.setdefault(_bucket_start(q.timestamp, timeframe), []).append(q)

    candles: list[dict[str, object]] = []
    for start, rows in sorted(buckets.items()):
        if len(rows) < minimum_observations:
            continue
        mids = [q.mid for q in rows]
        bids, asks = [q.bid for q in rows], [q.ask for q in rows]
        o, h, l, c = mids[0], max(mids), min(mids), mids[-1]
        log_hl, log_co = log(h / l), log(c / o)
        parkinson = log_hl ** 2 / (4.0 * log(2.0))
        gk = 0.5 * log_hl ** 2 - (2.0 * log(2.0) - 1.0) * log_co ** 2
        rs = log(h / c) * log(h / o) + log(l / c) * log(l / o)
        returns = [log(mids[i] / mids[i - 1]) for i in range(1, len(mids))]
        realized_variance = sum(r * r for r in returns)
        bipower = (
            (3.141592653589793 / 2.0)
            * sum(abs(returns[i]) * abs(returns[i - 1]) for i in range(1, len(returns)))
        ) if len(returns) >= 2 else None
        route_signatures = {q.route for q in rows}
        if len(route_signatures) != 1:
            raise SyntheticFXError(
                "one candle aggregation call must contain observations from exactly one route"
            )
        source_signatures = sorted({"+".join(q.component_sources) for q in rows})
        unique_event_times = sorted({q.timestamp for q in rows})
        max_inter_gap = max(
            ((unique_event_times[index] - unique_event_times[index - 1]).total_seconds()
             for index in range(1, len(unique_event_times))),
            default=0.0,
        )
        candles.append({
            "time": start.isoformat().replace("+00:00", "Z"),
            "open": o, "high": h, "low": l, "close": c,
            "bid_open": bids[0], "bid_high": max(bids), "bid_low": min(bids), "bid_close": bids[-1],
            "ask_open": asks[0], "ask_high": max(asks), "ask_low": min(asks), "ask_close": asks[-1],
            "spread_open": asks[0] - bids[0],
            "spread_high": max(a - b for a, b in zip(asks, bids)),
            "spread_low": min(a - b for a, b in zip(asks, bids)),
            "spread_close": asks[-1] - bids[-1],
            "relative_spread_bps_median": median([
                10_000.0 * (a - b) / ((a + b) / 2.0) for a, b in zip(asks, bids)
            ]),
            "log_return": log(c / o),
            "realized_variance_observed_path": realized_variance,
            "realized_bipower_variation_observed_path": bipower,
            "range_variance_parkinson": parkinson,
            "range_variance_garman_klass": gk,
            "range_variance_rogers_satchell": rs,
            "observation_count": len(rows),
            "unique_event_seconds": len(unique_event_times),
            "same_second_update_count": len(rows) - len(unique_event_times),
            "first_quote_event_at": unique_event_times[0].isoformat().replace("+00:00", "Z"),
            "last_quote_event_at": unique_event_times[-1].isoformat().replace("+00:00", "Z"),
            "max_inter_observation_gap_seconds": max_inter_gap,
            "max_component_skew_ms": max(q.component_skew_ms for q in rows),
            "max_component_age_ms": max(q.max_component_age_ms for q in rows),
            "max_component_receipt_skew_ms": max(
                (q.component_receipt_skew_ms or 0.0) for q in rows
            ) if all(q.component_receipt_skew_ms is not None for q in rows) else None,
            "available_at": max(q.available_at for q in rows).isoformat().replace("+00:00", "Z"),
            "availability_timestamps_verified": all(
                q.availability_timestamps_verified for q in rows
            ),
            "route": list(rows[0].route),
            "source_signatures": source_signatures,
            "source_mix_changed": len(source_signatures) > 1,
            "price_semantics": "synthetic_quote_mid",
            "complete": False,
            "model_eligible": False,
            "quality_status": "coverage_not_certified",
            "completeness_note": (
                "minimum quote count met only; session coverage, inter-observation gaps, "
                "source continuity and receipt-time availability must be certified before modelling"
            ),
        })
    return candles


def reconstruct_standard_routes_with_diagnostics(
    quotes: Iterable[FXQuote] | FXQuoteBook,
    *,
    as_of: datetime,
    max_component_age: timedelta = timedelta(seconds=2),
    max_component_skew: timedelta = timedelta(milliseconds=500),
    max_component_receipt_skew: timedelta = timedelta(seconds=1),
) -> dict[str, object]:
    """Return valid routes and explicit failure reasons instead of hiding gaps."""
    book = quotes if isinstance(quotes, FXQuoteBook) else FXQuoteBook(quotes)
    valid: dict[str, SyntheticQuote] = {}
    failures: dict[str, str] = {}
    for name, route in STANDARD_ROUTES.items():
        try:
            valid[name] = reconstruct_cross(
                route, book, as_of=as_of,
                max_component_age=max_component_age,
                max_component_skew=max_component_skew,
                max_component_receipt_skew=max_component_receipt_skew,
            )
        except SyntheticFXError as exc:
            failures[name] = str(exc)
    agreement: dict[str, object]
    try:
        agreement = route_agreement(valid) if valid else {"route_count": 0, "status": "unavailable"}
    except SyntheticFXError as exc:
        agreement = {"route_count": len(valid), "status": "not_comparable", "reason": str(exc)}
    return {"routes": valid, "failures": failures, "agreement": agreement}
