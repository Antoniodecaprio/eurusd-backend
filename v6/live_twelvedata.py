"""Live EUR/USD prices from Twelve Data's WebSocket, shaped into forming candles.

One shared connection, opened only while somebody is looking and closed when
idle. Display only: nothing here is written to history or read by a forecast.
Forming candles hold the prices seen since the connection opened; the chart
replaces them with the provider's own candles on its next reload.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter

from .data_quality import _fx_session_status

logger = logging.getLogger("eurusd_v6.live_twelvedata")

URL = "wss://ws.twelvedata.com/v1/quotes/price"
SYMBOL = "EUR/USD"
TIMEFRAME_SECONDS = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
IDLE_SECONDS = 180
HEARTBEAT_SECONDS = 10
FRESH_SECONDS = 60
SILENT_SECONDS = 120
# A candle whose first price came later than this after its start is partial.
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
        self._candles: dict[str, dict[str, float]] = {}
        self._state = "idle"

    def handle(self, message: str) -> None:
        """Apply one provider message. Malformed or out-of-order prices are ignored."""
        try:
            body = json.loads(message)
            if body.get("event") == "subscribe-status":
                ok = body.get("status") == "ok" and not body.get("fails")
                with self._lock:
                    self._state = "subscribed" if ok else "subscription_refused"
                return
            if body.get("event") != "price" or body.get("symbol") != SYMBOL:
                return
            price, stamp = float(body["price"]), float(body["timestamp"])
        except (ValueError, TypeError, KeyError, AttributeError):
            return
        if not (math.isfinite(price) and price > 0 and math.isfinite(stamp) and stamp > 0):
            return
        with self._lock:
            if stamp < self._event_time:
                return
            self._price, self._event_time, self._state = price, stamp, "subscribed"
            for timeframe, seconds in TIMEFRAME_SECONDS.items():
                start = stamp - stamp % seconds
                candle = self._candles.get(timeframe)
                if candle is None or candle["start"] != start:
                    self._candles[timeframe] = {
                        "start": start, "since": stamp, "open": price, "high": price, "low": price, "close": price,
                    }
                else:
                    candle["high"] = max(candle["high"], price)
                    candle["low"] = min(candle["low"], price)
                    candle["close"] = price

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        session = _fx_session_status(pd.Timestamp(now, unit="s", tz="UTC"))
        with self._lock:
            age = None if self._price is None else max(0.0, now - self._event_time)
            return {
                "provider": "Twelve Data", "provider_family": "twelve_data", "symbol": SYMBOL,
                "connection": self._state,
                "market_session_status": session,
                "price": self._price,
                "event_time_utc": None if self._price is None else _iso(self._event_time),
                "age_seconds": age,
                "fresh": age is not None and age <= FRESH_SECONDS,
                "candles": {
                    timeframe: {
                        "time": _iso(c["start"]),
                        **{k: c[k] for k in ("open", "high", "low", "close")},
                        **({"partial_since": _iso(c["since"])}
                           if c["since"] - c["start"] > PARTIAL_AFTER_SECONDS else {}),
                    }
                    for timeframe, c in self._candles.items()
                },
                "display_only": True,
            }

    def touch(self) -> None:
        """Record interest and start the connection thread if it is not running."""
        with self._lock:
            self._last_request = time.monotonic()
            if self._thread is not None and self._thread.is_alive():
                return
            key = os.getenv("TWELVE_DATA_KEY", "").strip()
            if not key:
                self._state = "not_configured"
                return
            self._state = "connecting"
            self._thread = threading.Thread(target=self._run, args=(key,), daemon=True, name="twelvedata-live")
            self._thread.start()

    def _wanted(self) -> bool:
        with self._lock:
            return time.monotonic() - self._last_request < IDLE_SECONDS

    def _silent(self, seconds: float) -> bool:
        """True when an open market has sent no new price for too long."""
        return seconds > SILENT_SECONDS and _fx_session_status(pd.Timestamp.now(tz="UTC")) == "open"

    def _run(self, key: str) -> None:
        import websocket

        delay = 2
        while self._wanted():
            socket = None
            try:
                # The key goes in a header so it never appears in a logged URL.
                socket = websocket.create_connection(URL, header=[f"X-TD-APIKEY: {key}"], timeout=2)
                socket.send(json.dumps({"action": "subscribe", "params": {"symbols": SYMBOL}}))
                beat = heard = time.monotonic()
                while self._wanted():
                    if self._silent(time.monotonic() - heard):
                        raise ConnectionError("silent")
                    if time.monotonic() - beat >= HEARTBEAT_SECONDS:
                        socket.send(json.dumps({"action": "heartbeat"}))
                        beat = time.monotonic()
                    try:
                        message = socket.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    if not message:
                        raise ConnectionError("closed")
                    before = self._event_time
                    self.handle(message)
                    if self._event_time != before:
                        heard = time.monotonic()
                    delay = 2
            except Exception as exc:
                logger.warning("Twelve Data live connection failed: %s", type(exc).__name__)
                with self._lock:
                    self._state = "reconnecting"
                time.sleep(delay)
                delay = min(delay * 2, 60)
            finally:
                if socket is not None:
                    socket.close()
        with self._lock:
            self._state = "idle"
            self._candles = {}


FEED = LiveFeed()


@router.get("/v6/live/twelvedata")
def live_twelvedata() -> dict[str, Any]:
    FEED.touch()
    return FEED.snapshot()
