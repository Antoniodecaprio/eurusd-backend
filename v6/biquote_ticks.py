"""BiQuote FX bid/ask tick adapter.

REST history is a rolling recent window without receipt timestamps. SignalR
updates are timestamped locally on receipt. Neither is treated as a consolidated
exchange tape or evidence of upstream source independence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Any, Callable, Iterable
from time import monotonic, perf_counter
from urllib.parse import urlencode

import requests

from .synthetic_fx import FXQuote, SyntheticFXError

BASE_URL = "https://biquote.io"
TICK_HUB = "https://biquote.io/hubs/tick"
DEFAULT_HISTORY_COUNT = 1000
MAX_HISTORY_COUNT = 1000
COMPONENT_SYMBOLS = ("EURGBP", "GBPUSD", "EURJPY", "USDJPY", "EURCHF", "USDCHF")
DIRECT_SYMBOLS = ("EURUSD",)
DEFAULT_SYMBOLS = COMPONENT_SYMBOLS + DIRECT_SYMBOLS
LOGGER = logging.getLogger("eurusd_v6.biquote_ticks")


class BiQuoteError(RuntimeError):
    """BiQuote did not return a usable FX tick or stream event."""


def _parse_utc(value: Any) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise BiQuoteError("biquote_tick_timestamp_missing")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise BiQuoteError("biquote_tick_timestamp_invalid") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise BiQuoteError("biquote_tick_timestamp_must_be_timezone_aware")
    return parsed.astimezone(timezone.utc)


def parse_tick(symbol: str, payload: dict[str, Any], *, available_at: datetime | None = None) -> FXQuote:
    """Parse one tick using bid/ask, never last, volume or reported midpoint."""
    if not isinstance(payload, dict):
        raise BiQuoteError("biquote_tick_payload_invalid")
    pair = str(symbol or payload.get("symbol") or "").strip().upper()
    if len(pair) != 6 or not pair.isalpha():
        raise BiQuoteError("biquote_tick_symbol_invalid")
    payload_pair = str(payload.get("symbol") or "").strip().upper()
    if payload_pair and payload_pair != pair:
        raise BiQuoteError("biquote_tick_symbol_mismatch")
    if isinstance(payload.get("bid"), bool) or isinstance(payload.get("ask"), bool):
        raise BiQuoteError("biquote_tick_bid_ask_boolean_invalid")
    try:
        bid, ask = float(payload["bid"]), float(payload["ask"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BiQuoteError("biquote_tick_bid_ask_missing") from exc
    timestamp = _parse_utc(payload.get("timestamp"))
    source_raw = payload.get("source")
    source = (
        f"BiQuote:{' '.join(str(source_raw).split())[:100]}"
        if source_raw and str(source_raw).strip()
        else "BiQuote:source_unreported"
    )
    try:
        return FXQuote(
            base=pair[:3], quote=pair[3:], bid=bid, ask=ask,
            timestamp=timestamp, source=source, available_at=available_at,
        )
    except SyntheticFXError as exc:
        raise BiQuoteError(f"biquote_tick_invalid:{str(exc)}") from exc


def _history_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = payload.get("ticks") or payload.get("items") or payload.get("data") or payload.get("history")
    else:
        rows = None
    if not isinstance(rows, list):
        raise BiQuoteError("biquote_history_response_not_a_tick_list")
    return [row for row in rows if isinstance(row, dict)]


def parse_history(
    symbol: str,
    payload: Any,
    *,
    now: datetime | None = None,
    maximum_future_skew: timedelta = timedelta(0),
) -> tuple[list[FXQuote], dict[str, Any]]:
    """Parse rolling history, rejecting future timestamps and collapsing same-second rows.

    Old observations remain valid historical context but have no verified local
    receipt time. Future-dated REST ticks are rejected because they can poison
    the latest-quote watermark and make later genuine events appear out of order.
    """
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or current.utcoffset() != timedelta(0):
        raise ValueError("history validation time must be UTC-aware")
    if maximum_future_skew < timedelta(0):
        raise ValueError("maximum_future_skew must be non-negative")
    rows = _history_rows(payload)
    parsed: list[tuple[int, FXQuote]] = []
    rejected = 0
    future_dated = 0
    for index, row in enumerate(rows):
        try:
            quote = parse_tick(symbol, row)
            if quote.timestamp > current + maximum_future_skew:
                future_dated += 1
                rejected += 1
                continue
            parsed.append((index, quote))
        except BiQuoteError:
            rejected += 1
    latest_by_second: dict[datetime, tuple[int, FXQuote]] = {}
    collisions = 0
    for index, quote in parsed:
        if quote.timestamp in latest_by_second:
            collisions += 1
        latest_by_second[quote.timestamp] = (index, quote)
    ordered = [
        item[1] for item in sorted(
            latest_by_second.values(), key=lambda item: (item[1].timestamp, item[0])
        )
    ]
    if not ordered:
        raise BiQuoteError(f"biquote_history_no_valid_ticks:{symbol}")
    return ordered, {
        "provider": "BiQuote",
        "provider_family": "biquote",
        "symbol": symbol.upper(),
        "requested_rows": len(rows),
        "valid_rows_before_same_second_collapse": len(parsed),
        "observations": len(ordered),
        "same_second_collisions_collapsed": collisions,
        "rejected_rows": rejected,
        "future_dated_rows_rejected": future_dated,
        "history_validation_at_utc": current.isoformat(),
        "maximum_future_skew_seconds": maximum_future_skew.total_seconds(),
        "first_timestamp": ordered[0].timestamp.isoformat(),
        "last_timestamp": ordered[-1].timestamp.isoformat(),
        "source_signatures": sorted({item.source for item in ordered}),
        "availability_timestamps_verified": False,
        "history_scope": "provider_recent_tick_window_max_1000_not_full_archive",
        "source_independence_status": "upstream_lineage_not_verified",
    }


def fetch_history(
    symbol: str,
    *,
    count: int = DEFAULT_HISTORY_COUNT,
    timeout: tuple[float, float] = (3.0, 12.0),
    session: requests.Session | None = None,
) -> tuple[list[FXQuote], dict[str, Any]]:
    pair = str(symbol).strip().upper()
    if pair not in DEFAULT_SYMBOLS:
        raise ValueError(f"unsupported synthetic component pair: {pair}")
    limit = max(1, min(int(count), MAX_HISTORY_COUNT))
    client = session or requests
    response = client.get(
        f"{BASE_URL}/api/{pair}/history",
        params={"count": limit},
        timeout=timeout,
    )
    response.raise_for_status()
    quotes, metadata = parse_history(pair, response.json())
    metadata["http_status"] = int(response.status_code)
    metadata["retrieved_at_utc"] = datetime.now(timezone.utc).isoformat()
    return quotes, metadata


def decode_signalr_frames(raw: str | bytes) -> list[dict[str, Any]]:
    """Decode SignalR JSON protocol records separated by U+001E."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    frames = []
    for item in str(raw).split("\x1e"):
        item = item.strip()
        if item:
            try:
                value = json.loads(item)
            except json.JSONDecodeError as exc:
                raise BiQuoteError("biquote_signalr_invalid_json_frame") from exc
            if isinstance(value, dict):
                frames.append(value)
    return frames


@dataclass
class BiQuoteSignalRConnection:
    websocket: Any
    symbols: tuple[str, ...]
    last_message_monotonic: float = field(default_factory=monotonic, init=False)
    last_client_ping_monotonic: float = field(default_factory=monotonic, init=False)
    last_message_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc), init=False)
    last_client_ping_at_utc: datetime | None = field(default=None, init=False)
    last_server_ping_at_utc: datetime | None = field(default=None, init=False)
    messages_received: int = field(default=0, init=False)
    client_ping_count: int = field(default=0, init=False)
    server_ping_count: int = field(default=0, init=False)
    subscription_ack_received: bool = field(default=False, init=False)
    subscription_ack_at_utc: datetime | None = field(default=None, init=False)
    subscription_ack_error: str | None = field(default=None, init=False)
    socket_open_duration_ms: float = field(default=0.0, init=False)
    negotiate_duration_ms: float = field(default=0.0, init=False)
    websocket_transport_open_duration_ms: float = field(default=0.0, init=False)
    signalr_handshake_duration_ms: float = field(default=0.0, init=False)
    subscription_send_duration_ms: float = field(default=0.0, init=False)
    last_client_ping_send_duration_ms: float = field(default=0.0, init=False)
    last_server_ping_interval_seconds: float | None = field(default=None, init=False)
    _last_server_ping_monotonic: float | None = field(default=None, init=False)
    pending_frames: list[dict[str, Any]] = field(default_factory=list, init=False)
    subscription_request_sent_at_utc: datetime | None = field(default=None, init=False)

    @classmethod
    def open(
        cls,
        symbols: Iterable[str] = DEFAULT_SYMBOLS,
        *,
        timeout: float = 10.0,
        session: requests.Session | None = None,
        websocket_factory: Callable[..., Any] | None = None,
    ) -> "BiQuoteSignalRConnection":
        open_started = monotonic()
        pairs = tuple(dict.fromkeys(str(item).strip().upper() for item in symbols))
        if not pairs or any(pair not in DEFAULT_SYMBOLS for pair in pairs):
            raise ValueError("SignalR subscription contains unsupported component pairs")
        client = session or requests
        negotiate_started = monotonic()
        response = client.post(
            f"{TICK_HUB}/negotiate",
            params={"negotiateVersion": "1"},
            timeout=(3.0, timeout),
        )
        response.raise_for_status()
        details = response.json()
        negotiate_duration_ms = round((monotonic() - negotiate_started) * 1000.0, 2)
        if not isinstance(details, dict):
            raise BiQuoteError("biquote_signalr_negotiate_response_invalid")
        token = details.get("connectionToken") or details.get("connectionId")
        if not token:
            raise BiQuoteError("biquote_signalr_negotiate_missing_connection_token")
        if websocket_factory is None:
            try:
                import websocket
            except ImportError as exc:
                raise BiQuoteError("websocket_client_dependency_missing") from exc
            websocket_factory = websocket.create_connection
        ws_url = "wss://biquote.io/hubs/tick?" + urlencode({"id": token})
        transport_started = monotonic()
        ws = websocket_factory(
            ws_url, timeout=timeout,
            header=["Origin: https://biquote.io"],
            enable_multithread=True,
        )
        websocket_transport_duration_ms = round(
            (monotonic() - transport_started) * 1000.0, 2
        )
        try:
            protocol_started = monotonic()
            ws.send(json.dumps({"protocol": "json", "version": 1}) + "\x1e")
            hello_raw = ws.recv()
            hello_received_at = datetime.now(timezone.utc)
            hello = decode_signalr_frames(hello_raw)
            signalr_handshake_duration_ms = round(
                (monotonic() - protocol_started) * 1000.0, 2
            )
            if not hello or hello[0].get("error") or hello[0] != {}:
                raise BiQuoteError("biquote_signalr_handshake_rejected")
            # A ping can arrive in the same WebSocket read as the handshake
            # response. Preserve these transport frames instead of dropping
            # them; unexpected application messages before Subscribe are not
            # treated as subscribed market ticks.
            pending_frames = [
                frame for frame in hello[1:]
                if frame.get("type") in {6, 7}
            ]
            subscribe_started = monotonic()
            ws.send(json.dumps({
                "type": 1,
                "target": "Subscribe",
                "arguments": [list(pairs)],
                "invocationId": "synthetic-fx-v1",
            }) + "\x1e")
            subscription_send_duration_ms = round(
                (monotonic() - subscribe_started) * 1000.0, 2
            )
            connection = cls(websocket=ws, symbols=pairs)
            connection.socket_open_duration_ms = round(
                (monotonic() - open_started) * 1000.0, 2
            )
            connection.negotiate_duration_ms = negotiate_duration_ms
            connection.websocket_transport_open_duration_ms = websocket_transport_duration_ms
            connection.signalr_handshake_duration_ms = signalr_handshake_duration_ms
            connection.subscription_send_duration_ms = subscription_send_duration_ms
            connection.subscription_request_sent_at_utc = datetime.now(timezone.utc)
            connection.pending_frames = pending_frames
            if pending_frames:
                connection.last_message_at_utc = hello_received_at
                connection.last_message_monotonic = monotonic()
                connection.messages_received = 1
            return connection
        except Exception:
            try:
                ws.close()
            except Exception:
                pass
            raise

    def ping(self) -> None:
        """Send a SignalR JSON-protocol client keep-alive (message type 6)."""
        # SignalR JSON messages require the actual U+001E record separator.
        started = perf_counter()
        self.websocket.send(json.dumps({"type": 6}) + "\x1e")
        self.last_client_ping_send_duration_ms = round(
            (perf_counter() - started) * 1000.0, 3
        )
        self.last_client_ping_monotonic = monotonic()
        self.last_client_ping_at_utc = datetime.now(timezone.utc)
        self.client_ping_count += 1

    def receive(self, timeout: float = 2.0) -> list[tuple[str, dict[str, Any]]]:
        """Read one message; normal socket idle timeouts return an empty list."""
        if self.pending_frames:
            frames = self.pending_frames
            self.pending_frames = []
        else:
            try:
                self.websocket.settimeout(timeout)
                raw = self.websocket.recv()
                self.last_message_monotonic = monotonic()
                self.last_message_at_utc = datetime.now(timezone.utc)
                self.messages_received += 1
            except Exception as exc:
                try:
                    import websocket
                    is_timeout = isinstance(exc, websocket.WebSocketTimeoutException)
                except ImportError:
                    is_timeout = False
                if is_timeout or isinstance(exc, TimeoutError):
                    return []
                raise
            frames = decode_signalr_frames(raw)
        result = []
        for frame in frames:
            message_type = frame.get("type")
            if message_type == 6:
                now_mono = monotonic()
                if self._last_server_ping_monotonic is not None:
                    self.last_server_ping_interval_seconds = round(
                        now_mono - self._last_server_ping_monotonic, 3
                    )
                self._last_server_ping_monotonic = now_mono
                self.server_ping_count += 1
                self.last_server_ping_at_utc = self.last_message_at_utc
                continue
            if message_type == 3:
                if str(frame.get("invocationId") or "") == "synthetic-fx-v1":
                    self.subscription_ack_received = not bool(frame.get("error"))
                    self.subscription_ack_at_utc = self.last_message_at_utc
                    if frame.get("error"):
                        self.subscription_ack_error = (
                            " ".join(str(frame.get("error")).split())[:160]
                        )
                        raise BiQuoteError(
                            f"biquote_signalr_subscription_rejected:{self.subscription_ack_error}"
                        )
                continue
            if message_type == 7:
                detail = " ".join(str(frame.get("error") or "server closed SignalR connection").split())[:160]
                raise BiQuoteError(f"biquote_signalr_server_closed:{detail}")
            if message_type != 1 or frame.get("target") != "ReceiveTick":
                continue
            args = frame.get("arguments")
            if isinstance(args, list) and args and isinstance(args[0], dict):
                payload = args[0]
                symbol = str(payload.get("symbol") or "").strip().upper()
                if symbol in self.symbols:
                    result.append((symbol, payload))
        return result

    def close(self) -> None:
        try:
            self.websocket.close()
        except Exception:
            pass
