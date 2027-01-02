"""Live EUR/USD price stream and display-only forming candles.

One shared server-side connection is opened while at least one client is
watching. Forming candles are memory-only, source-isolated and never forecast
inputs. Reconnects and long event gaps start a new, explicitly partial segment.
"""
from __future__ import annotations

import hmac
import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, Header, HTTPException

from .data_quality import _fx_session_status

logger = logging.getLogger("eurusd_v6.live_twelvedata")

URL = "wss://ws.twelvedata.com/v1/quotes/price"
SYMBOL = "EUR/USD"
TIMEFRAME_SECONDS = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
IDLE_SECONDS = 180
HEARTBEAT_SECONDS = 10
FRESH_SECONDS = 60
SILENT_SECONDS = 120
PARTIAL_AFTER_SECONDS = 60
router = APIRouter()


def _iso(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


class LiveFeed:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._last_request = 0.0
        self._price: float | None = None
        self._event_time = 0.0
        self._candles: dict[str, dict[str, Any]] = {}
        self._state = "idle"
        self._stream_generation = 0
        self._last_price_generation = 0
        self._pending_gap = False
        self._gap_count = 0
        self._last_gap_at_utc: str | None = None

    def _flag_gap_locked(self, gap_at: float | None = None) -> None:
        if not self._pending_gap:
            self._pending_gap = True
            self._gap_count += 1
            self._last_gap_at_utc = _iso(gap_at) if gap_at is not None else datetime.now(
                timezone.utc
            ).isoformat()
        for candle in self._candles.values():
            candle["partial"] = True
            candle["interrupted"] = True

    def handle(self, message: str | bytes) -> bool:
        """Apply a valid provider event; return True only for an accepted price."""
        try:
            body = json.loads(message)
            if not isinstance(body, dict):
                return False
            if body.get("event") == "subscribe-status":
                success = body.get("success")
                success_has_symbol = (
                    not isinstance(success, list)
                    or any(
                        isinstance(item, dict) and item.get("symbol") == SYMBOL
                        for item in success
                    )
                )
                ok = body.get("status") == "ok" and not body.get("fails") and success_has_symbol
                with self._lock:
                    self._state = "subscribed" if ok else "subscription_refused"
                return False
            if body.get("event") != "price" or body.get("symbol") != SYMBOL:
                return False
            price, stamp = float(body["price"]), float(body["timestamp"])
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return False

        if not (math.isfinite(price) and price > 0 and math.isfinite(stamp) and stamp > 0):
            return False
        try:
            datetime.fromtimestamp(stamp, timezone.utc)
        except (OverflowError, OSError, ValueError):
            return False

        with self._lock:
            if stamp < self._event_time:
                return False

            # Long gaps can occur without a socket close (e.g. a quiet interval).
            previous_event_time = self._event_time
            if previous_event_time > 0 and stamp - previous_event_time > FRESH_SECONDS:
                self._flag_gap_locked(stamp)

            after_gap = self._pending_gap
            self._price = price
            self._event_time = stamp
            self._last_price_generation = self._stream_generation
            self._state = "subscribed"

            for timeframe, seconds in TIMEFRAME_SECONDS.items():
                start = stamp - stamp % seconds
                candle = self._candles.get(timeframe)
                if candle is not None and candle["start"] != start:
                    # A bucket is only considered complete when the last
                    # observation was close enough to its boundary. Otherwise
                    # preserve the fact that its final segment was unobserved.
                    old_end = candle["start"] + seconds
                    if stamp - old_end >= 0 and previous_event_time < old_end - FRESH_SECONDS:
                        candle["partial"] = True
                        candle["interrupted"] = True

                if after_gap or candle is None or candle["start"] != start:
                    previous_partial = None
                    if candle is not None and candle["start"] != start and candle.get("interrupted"):
                        previous_partial = {
                            "time": _iso(candle["start"]),
                            "partial_since": _iso(candle["since"]),
                            "continuity": "interrupted_before_close",
                        }
                    late_join = stamp - start > PARTIAL_AFTER_SECONDS
                    self._candles[timeframe] = {
                        "start": start,
                        "since": stamp,
                        "open": price,
                        "high": price,
                        "low": price,
                        "close": price,
                        "partial": after_gap or late_join,
                        "after_gap": after_gap,
                        "previous_partial": previous_partial,
                    }
                else:
                    candle["high"] = max(candle["high"], price)
                    candle["low"] = min(candle["low"], price)
                    candle["close"] = price

            self._pending_gap = False
            return True

    def mark_disconnected(self) -> None:
        """Mark an observed stream interruption without fabricating prices."""
        with self._lock:
            self._flag_gap_locked()
            self._state = "reconnecting"

    def mark_connection_opened(self) -> None:
        """Start a new stream generation; an old quote is not live on this socket."""
        with self._lock:
            self._stream_generation += 1
            self._state = "subscribing"

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        session = _fx_session_status(pd.Timestamp(now, unit="s", tz="UTC"))
        with self._lock:
            age = None if self._price is None else max(0.0, now - self._event_time)
            price_on_current_connection = (
                self._stream_generation > 0
                and self._last_price_generation == self._stream_generation
            )
            fresh = (
                age is not None
                and age <= FRESH_SECONDS
                and price_on_current_connection
                and self._state == "subscribed"
            )
            candles: dict[str, dict[str, Any]] = {}
            for timeframe, candle in self._candles.items():
                row = {
                    "time": _iso(candle["start"]),
                    **{key: candle[key] for key in ("open", "high", "low", "close")},
                }
                if candle.get("partial"):
                    row["partial_since"] = _iso(candle["since"])
                    row["continuity"] = (
                        "interrupted_before_close"
                        if candle.get("interrupted")
                        else "after_reconnect"
                        if candle.get("after_gap")
                        else "late_join"
                    )
                if candle.get("previous_partial"):
                    row["previous_partial"] = dict(candle["previous_partial"])
                candles[timeframe] = row

            return {
                "provider": "Twelve Data",
                "provider_family": "twelve_data",
                "symbol": SYMBOL,
                "connection": self._state,
                "stream_generation": self._stream_generation,
                "stream_gap_count": self._gap_count,
                "last_stream_gap_at_utc": self._last_gap_at_utc,
                "price_received_on_connection": price_on_current_connection,
                "market_session_status": session,
                "price": self._price,
                "event_time_utc": None if self._price is None else _iso(self._event_time),
                "age_seconds": age,
                "fresh": fresh,
                "candles": candles,
                "display_only": True,
            }

    def touch(self) -> None:
        """Record an active viewer and start the shared connection if needed."""
        with self._lock:
            self._last_request = time.monotonic()
            if self._state == "dependency_missing":
                return
            if self._thread is not None and self._thread.is_alive():
                return
            key = os.getenv("TWELVE_DATA_KEY", "").strip()
            if not key:
                self._state = "not_configured"
                return
            self._state = "connecting"
            self._thread = threading.Thread(
                target=self._run,
                args=(key,),
                daemon=True,
                name="twelvedata-live",
            )
            self._thread.start()

    def _wanted(self) -> bool:
        with self._lock:
            return time.monotonic() - self._last_request < IDLE_SECONDS

    def _silent(self, seconds: float) -> bool:
        """Detect a silent feed during the normal FX session."""
        return (
            seconds > SILENT_SECONDS
            and _fx_session_status(pd.Timestamp.now(tz="UTC")) == "open"
        )

    def _run(self, key: str) -> None:
        try:
            import websocket
        except ImportError:
            with self._lock:
                self._state = "dependency_missing"
            logger.error("Twelve Data live feed unavailable: websocket-client dependency is missing")
            return

        delay = 2
        while self._wanted():
            socket = None
            try:
                # websocket-client supports the documented X-TD-APIKEY header.
                # Keep credentials out of URLs and application logs.
                socket = websocket.create_connection(
                    URL,
                    header=[f"X-TD-APIKEY: {key}"],
                    timeout=2,
                )
                self.mark_connection_opened()
                socket.send(json.dumps({
                    "action": "subscribe",
                    "params": {"symbols": SYMBOL},
                }))
                beat = heard = time.monotonic()

                while self._wanted():
                    if self._silent(time.monotonic() - heard):
                        raise ConnectionError("price_stream_silent")
                    if time.monotonic() - beat >= HEARTBEAT_SECONDS:
                        socket.send(json.dumps({"action": "heartbeat"}))
                        beat = time.monotonic()
                    try:
                        message = socket.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    if not message:
                        raise ConnectionError("websocket_closed")
                    if self.handle(message):
                        heard = time.monotonic()
                    delay = 2
            except Exception as exc:
                logger.warning(
                    "Twelve Data live connection failed: %s",
                    type(exc).__name__,
                )
                self.mark_disconnected()
                time.sleep(delay)
                delay = min(delay * 2, 60)
            finally:
                if socket is not None:
                    try:
                        socket.close()
                    except Exception:
                        logger.debug("Twelve Data socket close failed")

        with self._lock:
            self._state = "idle"
            self._candles = {}
            self._pending_gap = False


FEED = LiveFeed()


def _assert_live_access(token: str | None) -> None:
    """Require the Cloudflare-to-backend shared secret on this live endpoint."""
    expected = os.getenv("V6_SYNTHETIC_API_KEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="live_market_data_access_not_configured",
        )
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="live_market_data_access_denied")


@router.get("/v6/live/twelvedata")
def live_twelvedata(
    x_v6_synthetic_key: str | None = Header(None),
) -> dict[str, Any]:
    _assert_live_access(x_v6_synthetic_key)
    FEED.touch()
    return FEED.snapshot()
