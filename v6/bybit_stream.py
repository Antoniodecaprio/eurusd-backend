"""Single-connection Bybit public Kline stream for the V6 chart.

The service retains only a few newest candles per timeframe in process memory.
Historical candles continue to come from the REST adapter; forming candles are
never written to the historical archive. Bybit's explicit confirm flag is the
only stream-side close signal used here.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime, timezone
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any
import json
import logging
import os

LOGGER = logging.getLogger("eurusd_v6.bybit_stream")
WS_URL = "wss://stream.bybit.com/v5/public/linear"
SYMBOL = "EURUSDUSDT"
INTERVALS = {
    "M1": ("1", 60),
    "M5": ("5", 300),
    "M15": ("15", 900),
    "H1": ("60", 3600),
    "H4": ("240", 14400),
    "D1": ("D", 86400),
}
INTERVAL_TO_TIMEFRAME = {value[0]: key for key, value in INTERVALS.items()}
MAX_CANDLES_PER_TIMEFRAME = 3
STREAM_STALE_AFTER_SECONDS = 90
MAX_EVENT_AGE_SECONDS = 90
MAX_EVENT_FUTURE_SKEW_SECONDS = 5


def parse_kline_message(
    payload: dict[str, Any],
    *,
    received_at: datetime | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Validate Bybit public Kline events and return normalized candle updates."""
    if not isinstance(payload, dict):
        return []
    topic = str(payload.get("topic") or "")
    prefix = f"kline."
    suffix = f".{SYMBOL}"
    if not topic.startswith(prefix) or not topic.endswith(suffix):
        return []
    interval = topic[len(prefix):-len(suffix)]
    timeframe = INTERVAL_TO_TIMEFRAME.get(interval)
    if timeframe is None:
        return []
    rows = payload.get("data")
    if not isinstance(rows, list):
        return []
    now = received_at or datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("received_at_must_be_timezone_aware")
    now = now.astimezone(timezone.utc)
    output: list[tuple[str, dict[str, Any]]] = []
    bucket_seconds = INTERVALS[timeframe][1]

    for row in rows:
        if not isinstance(row, dict) or str(row.get("interval")) != interval:
            continue
        if not isinstance(row.get("confirm"), bool):
            continue
        try:
            start_ms = int(row["start"])
            end_ms = int(row["end"])
            values = {
                name: float(row[name])
                for name in ("open", "high", "low", "close")
            }
            volume = float(row.get("volume", 0.0))
            turnover = float(row.get("turnover", 0.0))
            event_timestamp_ms = int(row.get("timestamp") or payload.get("ts") or 0)
            server_timestamp_ms = int(payload.get("ts") or 0)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if start_ms < 0 or end_ms < start_ms:
            continue
        if start_ms % (bucket_seconds * 1000) != 0:
            continue
        if start_ms > int(now.timestamp() * 1000) + 1000:
            continue
        if event_timestamp_ms <= 0 or server_timestamp_ms <= 0:
            continue
        event_age_seconds = now.timestamp() - event_timestamp_ms / 1000.0
        if (
            event_age_seconds > MAX_EVENT_AGE_SECONDS
            or event_age_seconds < -MAX_EVENT_FUTURE_SKEW_SECONDS
        ):
            continue
        prices = list(values.values())
        if (
            not all(isfinite(value) and value > 0 for value in prices)
            or not isfinite(volume) or volume < 0
            or not isfinite(turnover) or turnover < 0
            or values["high"] < max(values["open"], values["close"], values["low"])
            or values["low"] > min(values["open"], values["close"], values["high"])
        ):
            continue
        start = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
        end = datetime.fromtimestamp((end_ms + 1) / 1000.0, tz=timezone.utc)
        confirm = row["confirm"]
        output.append((timeframe, {
            "time": start.isoformat(),
            "start_ms": start_ms,
            "end_ms": end_ms,
            **values,
            "volume": volume,
            "turnover": turnover,
            "is_forming": not confirm,
            "is_complete": confirm,
            "confirm": confirm,
            "event_timestamp_ms": event_timestamp_ms,
            "server_timestamp_ms": server_timestamp_ms,
            "source_event_age_seconds_at_receipt": round(max(0.0, event_age_seconds), 3),
            "received_at_utc": now.isoformat(),
            "provider": "Bybit",
            "provider_family": "bybit_linear",
            "provider_instrument": SYMBOL,
            "instrument_type": "USDT-settled FX perpetual derivative",
            "volume_semantics": "Bybit linear perpetual contract base-asset volume; not OTC spot FX volume",
        }))
    return output


class BybitKlineStreamService:
    """A bounded, reconnecting stream consumer; no historical candle retention."""

    def __init__(self, *, enabled: bool | None = None) -> None:
        self.enabled = (
            os.getenv("V6_BYBIT_KLINE_STREAM_ENABLED", "1").strip().lower()
            not in {"0", "false", "no", "off"}
        ) if enabled is None else bool(enabled)
        self._lock = Lock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._socket: Any = None
        self._candles: dict[str, OrderedDict[int, dict[str, Any]]] = {
            timeframe: OrderedDict() for timeframe in INTERVALS
        }
        self._state: dict[str, Any] = {
            "enabled": self.enabled,
            "status": "disabled" if not self.enabled else "not_started",
            "connected": False,
            "subscription_state": "not_subscribed",
            "provider": "Bybit public linear Kline WebSocket",
            "symbol": SYMBOL,
            "connection_attempts": 0,
            "successful_connections": 0,
            "reconnect_count": 0,
            "messages_received": 0,
            "candles_received": 0,
            "invalid_candles_rejected": 0,
            "last_connect_at_utc": None,
            "last_message_at_utc": None,
            "last_candle_event_at_utc": None,
            "first_kline_event_at_utc_by_timeframe": {},
            "last_kline_event_at_utc_by_timeframe": {},
            "last_error": None,
            "subscribed_topics": [
                f"kline.{interval}.{SYMBOL}" for interval, _seconds in INTERVALS.values()
            ],
        }

    def start(self) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = Thread(
                target=self._run,
                name="v6-bybit-kline-stream",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._lock:
            socket = self._socket
            thread = self._thread
        try:
            if socket is not None:
                socket.close()
        except Exception:
            pass
        if thread is not None:
            thread.join(timeout=max(0.1, timeout))

    def _update(self, **values: Any) -> None:
        with self._lock:
            self._state.update(values)

    def ingest(self, payload: dict[str, Any], *, received_at: datetime | None = None) -> int:
        updates = parse_kline_message(payload, received_at=received_at)
        accepted = 0
        for timeframe, candle in updates:
            start_ms = int(candle["start_ms"])
            first_event = False
            with self._lock:
                history = self._candles[timeframe]
                previous = history.get(start_ms)
                # Do not let a delayed open-candle update downgrade a confirmed bar.
                if previous and previous.get("is_complete") and not candle["is_complete"]:
                    continue
                # Drop strictly older source events for the same candle.
                if previous and int(candle["event_timestamp_ms"]) < int(previous.get("event_timestamp_ms", 0)):
                    continue
                history[start_ms] = candle
                history.move_to_end(start_ms)
                while len(history) > MAX_CANDLES_PER_TIMEFRAME:
                    history.popitem(last=False)
                self._state["candles_received"] += 1
                self._state["last_candle_event_at_utc"] = candle["received_at_utc"]
                first_by_tf = self._state["first_kline_event_at_utc_by_timeframe"]
                last_by_tf = self._state["last_kline_event_at_utc_by_timeframe"]
                if timeframe not in first_by_tf:
                    first_by_tf[timeframe] = candle["received_at_utc"]
                    first_event = True
                last_by_tf[timeframe] = candle["received_at_utc"]
            if first_event:
                LOGGER.info(
                    "Bybit Kline first candle event received timeframe=%s confirmed=%s event_age_s=%s",
                    timeframe,
                    candle["is_complete"],
                    candle.get("source_event_age_seconds_at_receipt"),
                )
            accepted += 1
        if updates and not accepted:
            self._update(invalid_candles_rejected=self._state.get("invalid_candles_rejected", 0) + len(updates))
        return accepted

    def snapshot(
        self,
        timeframe: str,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        tf = str(timeframe).strip().upper()
        if tf not in INTERVALS:
            raise ValueError(f"Unsupported Bybit stream timeframe: {timeframe}")
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None or current.utcoffset() is None:
            raise ValueError("snapshot_clock_must_be_timezone_aware")
        current = current.astimezone(timezone.utc)
        with self._lock:
            rows = [dict(row) for row in self._candles[tf].values()]
            state = dict(self._state)
        latest = rows[-1] if rows else None
        received_age = source_event_age = None
        if latest:
            try:
                stamp = datetime.fromisoformat(latest["received_at_utc"].replace("Z", "+00:00"))
                received_age = max(0.0, (current - stamp).total_seconds())
                source_event_age = max(
                    0.0,
                    current.timestamp() - int(latest["event_timestamp_ms"]) / 1000.0,
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                pass
        connected = bool(state.get("connected"))
        stream_fresh = bool(
            latest
            and received_age is not None
            and source_event_age is not None
            and received_age <= STREAM_STALE_AFTER_SECONDS
            and source_event_age <= MAX_EVENT_AGE_SECONDS
        )
        return {
            "enabled": self.enabled,
            "status": "fresh" if stream_fresh else "stale" if latest else state.get("status"),
            "connected": connected,
            "stream_fresh": stream_fresh,
            "timeframe": tf,
            "provider": "Bybit",
            "provider_family": "bybit_linear",
            "provider_instrument": SYMBOL,
            "candles": rows,
            "latest_candle": latest,
            "forming_candle": next((row for row in reversed(rows) if row.get("is_forming")), None),
            "latest_event_received_age_seconds": received_age,
            "latest_source_event_age_seconds": source_event_age,
            "last_message_at_utc": state.get("last_message_at_utc"),
            "last_error": state.get("last_error"),
            "state": state,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._state)
            result["timeframes_with_data"] = [
                tf for tf, rows in self._candles.items() if rows
            ]
            result["retained_candle_count"] = sum(len(rows) for rows in self._candles.values())
        return result

    def _run(self) -> None:
        try:
            import websocket
        except ImportError:
            self._update(status="dependency_missing", last_error="websocket_client_dependency_missing")
            LOGGER.error("Bybit Kline WebSocket unavailable: websocket-client dependency missing")
            return

        topics = [f"kline.{interval}.{SYMBOL}" for interval, _seconds in INTERVALS.values()]
        backoff = 1.0
        while not self._stop.is_set():
            socket = None
            try:
                self._update(
                    status="connecting",
                    connected=False,
                    subscription_state="connecting",
                    connection_attempts=self._state.get("connection_attempts", 0) + 1,
                )
                socket = websocket.create_connection(
                    WS_URL,
                    timeout=5,
                    enable_multithread=True,
                    origin="https://www.bybit.com",
                )
                socket.settimeout(5)
                with self._lock:
                    self._socket = socket
                socket.send(json.dumps({"op": "subscribe", "args": topics}))
                LOGGER.info("Bybit Kline WebSocket connected; subscription requested topics=%s", len(topics))
                self._update(
                    status="connected",
                    connected=True,
                    subscription_state="subscribe_sent",
                    successful_connections=self._state.get("successful_connections", 0) + 1,
                    last_connect_at_utc=datetime.now(timezone.utc).isoformat(),
                    reconnect_count=max(0, self._state.get("successful_connections", 0)),
                    last_error=None,
                )
                backoff = 1.0
                last_ping = monotonic()
                while not self._stop.is_set():
                    if monotonic() - last_ping >= 20.0:
                        socket.send(json.dumps({"op": "ping"}))
                        last_ping = monotonic()
                    try:
                        raw = socket.recv()
                    except websocket.WebSocketTimeoutException:
                        continue
                    if not raw:
                        raise ConnectionError("bybit_websocket_closed")
                    message = json.loads(raw)
                    if isinstance(message, dict):
                        self._update(
                            last_message_at_utc=datetime.now(timezone.utc).isoformat(),
                            messages_received=self._state.get("messages_received", 0) + 1,
                        )
                        if message.get("op") == "subscribe" and message.get("success") is True:
                            acknowledged_at = datetime.now(timezone.utc).isoformat()
                            self._update(
                                subscription_state="subscribed",
                                last_subscribe_ack_at_utc=acknowledged_at,
                            )
                            LOGGER.info("Bybit Kline WebSocket subscription acknowledged topics=%s", len(topics))
                        elif message.get("op") == "subscribe" and message.get("success") is False:
                            raise ConnectionError(f"bybit_subscription_rejected:{str(message.get('ret_msg', 'unknown'))[:100]}")
                        elif message.get("op") == "ping":
                            socket.send(json.dumps({"op": "pong"}))
                        else:
                            self.ingest(message)
            except Exception as exc:
                if not self._stop.is_set():
                    self._update(
                        status="reconnecting",
                        connected=False,
                        subscription_state="not_subscribed",
                        last_error=f"{type(exc).__name__}:{str(exc)[:160]}",
                    )
                    LOGGER.warning("Bybit Kline WebSocket disconnected: %s", type(exc).__name__)
            finally:
                with self._lock:
                    self._socket = None
                try:
                    if socket is not None:
                        socket.close()
                except Exception:
                    pass
            if not self._stop.is_set():
                self._stop.wait(backoff)
                backoff = min(30.0, backoff * 2.0)

        self._update(status="stopped", connected=False, subscription_state="not_subscribed")


_SERVICE: BybitKlineStreamService | None = None
_SERVICE_LOCK = Lock()


def get_bybit_stream_service() -> BybitKlineStreamService:
    global _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is None:
            _SERVICE = BybitKlineStreamService()
        return _SERVICE


def start_bybit_stream() -> None:
    get_bybit_stream_service().start()


def stop_bybit_stream() -> None:
    service = get_bybit_stream_service()
    service.stop()
