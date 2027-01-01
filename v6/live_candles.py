"""Bounded, source-isolated forming-candle aggregation for live price events.

This module deliberately does not connect to a provider, persist candles, or
feed forecasting models. Provider adapters submit validated observations here;
the caller owns provenance, session classification, and official-bar
reconciliation.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from math import isfinite
from threading import RLock
from typing import Any

TIMEFRAME_SECONDS = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
MAX_RECENT_COMPLETED = 8
MAX_DEDUPE_KEYS = 4096


def _utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        value = datetime.fromisoformat(text)
    if value.tzinfo is None:
        raise ValueError("event timestamp must include a timezone")
    return value.astimezone(timezone.utc)


def _bucket_start(event_time: datetime, seconds: int) -> datetime:
    epoch = int(event_time.timestamp())
    return datetime.fromtimestamp(epoch - epoch % seconds, tz=timezone.utc)


@dataclass
class Candle:
    source: str
    symbol: str
    timeframe: str
    time: str
    open: float
    high: float
    low: float
    close: float
    observation_count: int
    first_event_at: str
    last_event_at: str
    status: str = "forming"
    price_basis: str = "provider_price"

    def update(self, price: float, event_time: datetime) -> None:
        self.high = max(self.high, price)
        self.low = min(self.low, price)
        self.close = price
        self.observation_count += 1
        self.last_event_at = event_time.isoformat().replace("+00:00", "Z")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class SourceCandleBook:
    """Thread-safe bounded candle state for exactly one source and symbol."""

    def __init__(
        self,
        source: str,
        symbol: str = "EUR/USD",
        *,
        timeframes: dict[str, int] | None = None,
        max_completed: int = MAX_RECENT_COMPLETED,
        max_dedupe_keys: int = MAX_DEDUPE_KEYS,
    ) -> None:
        self.source = str(source).strip().lower()
        self.symbol = str(symbol).strip().upper()
        if not self.source or not self.symbol:
            raise ValueError("source and symbol are required")
        self.timeframes = dict(timeframes or TIMEFRAME_SECONDS)
        if not self.timeframes or any(
            key not in TIMEFRAME_SECONDS or int(seconds) <= 0
            for key, seconds in self.timeframes.items()
        ):
            raise ValueError("unsupported timeframe configuration")
        self.max_completed = max(1, int(max_completed))
        self.max_dedupe_keys = max(32, int(max_dedupe_keys))
        self._lock = RLock()
        self._forming: dict[str, Candle] = {}
        self._completed: dict[str, deque[Candle]] = {
            key: deque(maxlen=self.max_completed) for key in self.timeframes
        }
        self._seen: set[tuple[str, str]] = set()
        self._seen_order: deque[tuple[str, str]] = deque()
        self._last_event: dict[str, datetime] = {}
        self._last_received_at: str | None = None
        self._accepted = 0
        self._rejected = 0
        self._duplicates = 0

    def ingest(
        self,
        *,
        price: float,
        event_time: datetime | str,
        received_at: datetime | str | None = None,
        event_id: str | None = None,
        price_basis: str = "provider_price",
    ) -> dict[str, Any]:
        """Apply one price observation to all configured forming timeframes.

        Older event timestamps are rejected per timeframe. Distinct prices at
        the same timestamp are retained in arrival order because some feeds
        have second-level timestamps and no sequence number.
        """
        try:
            value = float(price)
            stamp = _utc(event_time)
            received = _utc(received_at) if received_at is not None else datetime.now(timezone.utc)
            if not isfinite(value) or value <= 0:
                raise ValueError("price must be finite and positive")
            if not str(price_basis).strip():
                raise ValueError("price_basis is required")
        except (TypeError, ValueError, OverflowError) as exc:
            with self._lock:
                self._rejected += 1
            return {"accepted": False, "reason": f"invalid_observation:{type(exc).__name__}"}

        identity = (stamp.isoformat(), str(event_id) if event_id else format(value, ".12g"))
        with self._lock:
            if identity in self._seen:
                self._duplicates += 1
                return {"accepted": False, "duplicate": True, "reason": "duplicate_observation"}

            # Reject globally out-of-order events before changing any timeframe.
            # This prevents a delayed older tick from becoming the close of a
            # still-forming higher-timeframe candle. Equal timestamps remain valid.
            latest_seen = max(self._last_event.values(), default=None)
            if latest_seen is not None and stamp < latest_seen:
                self._rejected += 1
                return {"accepted": False, "reason": "out_of_order_event"}

            # Reject an event if it predates a currently forming bucket.
            applicable = []
            for timeframe, seconds in self.timeframes.items():
                bucket = _bucket_start(stamp, seconds)
                current = self._forming.get(timeframe)
                if current is not None:
                    current_start = _utc(current.time)
                    if bucket < current_start:
                        continue
                applicable.append((timeframe, seconds, bucket))
            if not applicable:
                self._rejected += 1
                return {"accepted": False, "reason": "out_of_order_event"}

            for timeframe, seconds, bucket in applicable:
                current = self._forming.get(timeframe)
                bucket_text = bucket.isoformat().replace("+00:00", "Z")
                if current is None:
                    self._forming[timeframe] = Candle(
                        source=self.source,
                        symbol=self.symbol,
                        timeframe=timeframe,
                        time=bucket_text,
                        open=value,
                        high=value,
                        low=value,
                        close=value,
                        observation_count=1,
                        first_event_at=stamp.isoformat().replace("+00:00", "Z"),
                        last_event_at=stamp.isoformat().replace("+00:00", "Z"),
                        price_basis=str(price_basis),
                    )
                elif bucket > _utc(current.time):
                    current.status = "provisional"
                    self._completed[timeframe].append(current)
                    self._forming[timeframe] = Candle(
                        source=self.source,
                        symbol=self.symbol,
                        timeframe=timeframe,
                        time=bucket_text,
                        open=value,
                        high=value,
                        low=value,
                        close=value,
                        observation_count=1,
                        first_event_at=stamp.isoformat().replace("+00:00", "Z"),
                        last_event_at=stamp.isoformat().replace("+00:00", "Z"),
                        price_basis=str(price_basis),
                    )
                else:
                    current.update(value, stamp)

            self._seen.add(identity)
            self._seen_order.append(identity)
            while len(self._seen_order) > self.max_dedupe_keys:
                self._seen.discard(self._seen_order.popleft())
            self._last_event = {
                tf: stamp for tf, _, _ in applicable
            }
            self._last_received_at = received.isoformat().replace("+00:00", "Z")
            self._accepted += 1
            return {
                "accepted": True,
                "updated_timeframes": [tf for tf, _, _ in applicable],
                "event_time": stamp.isoformat().replace("+00:00", "Z"),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "source": self.source,
                "symbol": self.symbol,
                "status": "available" if self._accepted else "warming",
                "forming": {
                    timeframe: candle.as_dict()
                    for timeframe, candle in self._forming.items()
                },
                "provisional_recent": {
                    timeframe: [candle.as_dict() for candle in candles]
                    for timeframe, candles in self._completed.items()
                },
                "last_event_at": {
                    timeframe: stamp.isoformat().replace("+00:00", "Z")
                    for timeframe, stamp in self._last_event.items()
                },
                "last_received_at": self._last_received_at,
                "counters": {
                    "accepted": self._accepted,
                    "rejected": self._rejected,
                    "duplicates": self._duplicates,
                    "forming_timeframes": len(self._forming),
                },
                "persistence": "none",
                "forecast_eligible": False,
            }
