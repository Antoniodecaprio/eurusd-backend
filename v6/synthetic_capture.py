"""Bounded background capture of direct and synthetic EUR/USD quote paths.

One SignalR connection subscribes to the six cross legs plus direct EURUSD.
Direct quotes remain separate from reconstructed route observations. Raw ticks
and completed quote-derived candles are persisted through
the existing immutable V6 source-series archive. This service is research-only.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from math import isfinite, log
from statistics import median
import logging
import os
from threading import Event, RLock, Thread
from time import monotonic, perf_counter
from typing import Any

from .biquote_ticks import (
    DEFAULT_SYMBOLS,
    BiQuoteError,
    BiQuoteSignalRConnection,
    fetch_history,
    parse_tick,
)
from .synthetic_fx import (
    FXQuote,
    FXQuoteBook,
    SyntheticFXError,
    SyntheticQuote,
    aggregate_synthetic_candles,
    reconstruct_cross,
)
from .synthetic_quality import certify_candles

LOGGER = logging.getLogger("eurusd_v6.synthetic_capture")
TIMEFRAMES = {"M15": 900, "H1": 3600, "H4": 14400, "D1": 86400}
MAX_QUOTES_PER_SYMBOL = 1500
MAX_RAW_BUFFER_PER_SYMBOL = 250
MAX_OPEN_BUCKETS_PER_ROUTE = 16
DIRECT_TICK_MAX_EVENT_AGE_SECONDS = 10.0
RAW_ARCHIVE_SERIES = tuple(
    [f"BIQUOTE_TICK:{symbol}" for symbol in DEFAULT_SYMBOLS]
    + ["BIQUOTE_TICK:ALL"]
)
ROUTE_COMPONENTS = {
    "GBP": frozenset({"EURGBP", "GBPUSD"}),
    "JPY": frozenset({"EURJPY", "USDJPY"}),
    "CHF": frozenset({"EURCHF", "USDCHF"}),
}
ROUTE_PATHS = {
    "GBP": ("EUR", "GBP", "USD"),
    "JPY": ("EUR", "JPY", "USD"),
    "CHF": ("EUR", "CHF", "USD"),
}


def _bucket_start(timestamp: datetime, seconds: int) -> datetime:
    epoch = int(timestamp.timestamp())
    return datetime.fromtimestamp(epoch - epoch % seconds, tz=timezone.utc)


def _fetch_history_timed(symbol: str) -> tuple[list[FXQuote], dict[str, Any], dict[str, Any], str | None]:
    """Measure one history request inside its worker, excluding executor queue wait."""
    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    try:
        quotes, metadata = fetch_history(symbol, count=1000)
        completed_at = datetime.now(timezone.utc)
        timing = {
            "request_started_at_utc": started_at.isoformat(),
            "request_completed_at_utc": completed_at.isoformat(),
            "request_duration_ms": round((perf_counter() - started) * 1000.0, 2),
        }
        return quotes, metadata, timing, None
    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        timing = {
            "request_started_at_utc": started_at.isoformat(),
            "request_completed_at_utc": completed_at.isoformat(),
            "request_duration_ms": round((perf_counter() - started) * 1000.0, 2),
        }
        return [], {}, timing, f"{type(exc).__name__}:{str(exc)[:120]}"


class SyntheticCaptureService:
    def __init__(self, *, enabled: bool | None = None) -> None:
        self.enabled = (
            os.getenv("V6_SYNTHETIC_STREAM_ENABLED", "1").strip().lower()
            not in {"0", "false", "no", "off"}
        ) if enabled is None else bool(enabled)
        self._lock = RLock()
        self._stop = Event()
        self._thread: Thread | None = None
        self._connection: BiQuoteSignalRConnection | None = None
        self._latest: dict[str, FXQuote] = {}
        self._history: dict[str, list[FXQuote]] = {symbol: [] for symbol in DEFAULT_SYMBOLS}
        # Raw audit archive is sampled to one latest quote per pair/event
        # second. The live route/candle path below still uses every update.
        self._raw_buffer: dict[str, list[FXQuote]] = {symbol: [] for symbol in DEFAULT_SYMBOLS}
        self._last_raw_archive_event: dict[str, datetime | None] = {
            symbol: None for symbol in DEFAULT_SYMBOLS
        }
        self._raw_flush_retry_at: dict[str, float] = {
            symbol: 0.0 for symbol in DEFAULT_SYMBOLS
        }
        self._last_raw_cleanup_monotonic = 0.0
        self._route_buckets: dict[tuple[str, str, datetime], list[Any]] = {}
        self._route_seen: dict[str, set[tuple[datetime, datetime]]] = {
            name: set() for name in ("GBP", "JPY", "CHF", "DIRECT")
        }
        self._finalized: set[tuple[str, str, datetime]] = set()
        self._finalizing: set[tuple[str, str, datetime]] = set()
        self._archive_retry_at: dict[tuple[str, str, datetime], float] = {}
        self._last_flush_monotonic = monotonic()
        self._last_metrics_log_monotonic = 0.0
        self._state: dict[str, Any] = {
            "status": "disabled" if not self.enabled else "initializing",
            "enabled": self.enabled,
            "provider": "BiQuote public SignalR and recent-history REST",
        "direct_reference_symbol": "EURUSD",
        "direct_reference_role": "separate direct bid/ask tick candle path; never used to construct synthetic cross routes",
            "symbols": list(DEFAULT_SYMBOLS),
            "connected": False,
            "socket_connected": False,
            "subscription_state": "not_connected",
            "connection_attempts": 0,
            "successful_socket_connections": 0,
            "reconnect_count": 0,
            "last_connection_open_duration_ms": None,
            "last_negotiate_duration_ms": None,
            "last_websocket_transport_open_duration_ms": None,
            "last_signalr_handshake_duration_ms": None,
            "last_subscription_send_duration_ms": None,
            "last_connection_opened_at_utc": None,
            "last_subscription_request_at_utc": None,
            "last_subscription_ack_wait_ms": None,
            "time_to_first_tick_after_subscribe_ms": None,
            "first_tick_after_subscribe_at_utc": None,
            "first_tick_event_age_at_receipt_seconds": None,
            "first_tick_was_fresh_at_receipt": None,
            "time_to_first_fresh_tick_after_subscribe_ms": None,
            "first_fresh_tick_after_subscribe_at_utc": None,
            "last_client_ping_send_duration_ms": None,
            "last_server_ping_interval_seconds": None,
            "subscription_ack_received": False,
            "subscription_ack_at_utc": None,
            "subscription_ack_error": None,
            "last_history_seed_started_at_utc": None,
            "last_history_seed_completed_at_utc": None,
            "last_history_seed_duration_ms": None,
            "last_socket_message_at_utc": None,
            "last_client_ping_at_utc": None,
            "last_server_ping_at_utc": None,
            "client_ping_count": 0,
            "server_ping_count": 0,
            "socket_messages_received": 0,
            "last_tick_event_to_receipt_offset_ms_by_symbol": {},
            "last_tick_event_to_receipt_offset_note": "Source timestamps may have one-second resolution and provider clock offset; this is not a measured one-way network RTT.",
            "last_connected_at": None,
            "last_tick_received_at": None,
            "last_tick_by_symbol": {},
            "ticks_received": 0,
            "ticks_received_by_symbol": {symbol: 0 for symbol in DEFAULT_SYMBOLS},
            "ticks_rejected": 0,
            "future_dated_ticks_rejected": 0,
            "out_of_order_ticks": 0,
            "route_observations": {"GBP": 0, "JPY": 0, "CHF": 0, "DIRECT": 0},
            "historical_route_observations": {"GBP": 0, "JPY": 0, "CHF": 0, "DIRECT": 0},
            "live_route_observations": {"GBP": 0, "JPY": 0, "CHF": 0, "DIRECT": 0},
            "route_rejection_counts": {"GBP": {}, "JPY": {}, "CHF": {}, "DIRECT": {}},
            "direct_route_late_observations_rejected": 0,
            "direct_route_duplicate_observations_rejected": 0,
            "direct_route_stale_observations_rejected": 0,
            "last_direct_route_stale_event_at_utc": None,
            "late_route_observations_rejected": {"GBP": 0, "JPY": 0, "CHF": 0, "DIRECT": 0},
            "candle_buckets_finalized_count": 0,
            "candle_buckets_without_candidate_count": 0,
            "candle_buckets_coverage_rejected_count": 0,
            "candle_buckets_archive_failure_count": 0,
            "last_candle_finalization": {},
            "last_route_rejections": {},
            "raw_tick_snapshots_saved_or_confirmed": 0,
            "synthetic_candle_snapshots_saved_or_confirmed": 0,
            "raw_archive_buffer_overflow_events": 0,
            "raw_archive_buffer_dropped_quotes": 0,
            "live_history_evicted_quotes": 0,
            "last_error": None,
            "history_seed": {},
            "last_route_diagnostics": {},
            "last_candle_quality": {},
            "trading_enabled": False,
            "forecast_model_integration": "not_a_standalone_model; certified H4/D1 OHLC market-data fallback only",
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
                name="v6-synthetic-fx-capture",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        with self._lock:
            connection = self._connection
        if connection:
            connection.close()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=max(0.1, timeout))

    def live_market_snapshot(
        self,
        *,
        maximum_live_age_seconds: float = 10.0,
        pip_size: float = 0.0001,
    ) -> dict[str, Any]:
        """Build a bounded live EUR/USD and currency-strength snapshot from captured ticks.

        Historical REST seed quotes are never represented as live. Currency
        strength is a short-window, cross-sectional return proxy from the
        available subscribed component pairs, not a probability or an
        independent-provider consensus.
        """
        now = datetime.now(timezone.utc)
        maximum_age = max(1.0, min(30.0, float(maximum_live_age_seconds)))
        pip = float(pip_size)
        if not isfinite(pip) or pip <= 0:
            raise ValueError("pip_size_must_be_finite_and_positive")

        with self._lock:
            latest = dict(self._latest)
            histories = {
                symbol: list(rows)
                for symbol, rows in self._history.items()
            }

        def ages(quote: FXQuote) -> tuple[float, float | None]:
            event_age = max(0.0, (now - quote.timestamp).total_seconds())
            receipt_age = (
                max(0.0, (now - quote.available_at).total_seconds())
                if quote.available_at is not None else None
            )
            return event_age, receipt_age

        def quote_record(symbol: str, quote: FXQuote | None) -> dict[str, Any]:
            if quote is None:
                return {"status": "unavailable", "reason": "no_observation"}
            event_age, receipt_age = ages(quote)
            live_fresh = bool(
                quote.available_at is not None
                and event_age <= maximum_age
                and receipt_age is not None
                and receipt_age <= maximum_age
            )
            return {
                "status": "fresh" if live_fresh else "stale_or_unverified",
                "symbol": symbol,
                "base": quote.base,
                "quote": quote.quote,
                "bid": float(quote.bid),
                "ask": float(quote.ask),
                "mid": float(quote.mid),
                "spread": float(quote.spread),
                "spread_bps": float(10000.0 * quote.spread / quote.mid),
                "spread_pips": float(quote.spread / pip) if symbol == "EURUSD" else None,
                "event_timestamp_utc": quote.timestamp.isoformat(),
                "received_at_utc": quote.available_at.isoformat() if quote.available_at else None,
                "event_age_seconds": round(event_age, 3),
                "receipt_age_seconds": round(receipt_age, 3) if receipt_age is not None else None,
                "fresh_for_live_analysis": live_fresh,
                "source": quote.source,
                "provider_family": "biquote",
            }

        direct = latest.get("EURUSD")
        direct_record = quote_record("EURUSD", direct)
        pip_changes: dict[str, Any] = {}
        for horizon_seconds in (60, 300, 900):
            label = f"{horizon_seconds // 60}m"
            if direct is None or not direct_record["fresh_for_live_analysis"]:
                pip_changes[label] = {
                    "status": "unavailable",
                    "reason": "current_direct_eurusd_quote_not_fresh",
                }
                continue
            target = now - timedelta(seconds=horizon_seconds)
            candidates = [
                item for item in histories.get("EURUSD", [])
                if item.timestamp <= target
                and item.timestamp <= now
                and (item.available_at is None or item.available_at <= now)
            ]
            if not candidates:
                pip_changes[label] = {
                    "status": "unavailable",
                    "reason": "no_historical_direct_quote_before_horizon",
                }
                continue
            reference = max(
                candidates,
                key=lambda item: (item.timestamp, item.available_at or item.timestamp),
            )
            reference_gap = max(0.0, (target - reference.timestamp).total_seconds())
            maximum_reference_gap = max(30.0, horizon_seconds * 0.25)
            if reference_gap > maximum_reference_gap:
                pip_changes[label] = {
                    "status": "unavailable",
                    "reason": "historical_reference_too_far_from_requested_horizon",
                    "reference_gap_seconds": round(reference_gap, 3),
                }
                continue
            change_pips = (direct.mid - reference.mid) / pip
            pip_changes[label] = {
                "status": "available",
                "change_pips": round(float(change_pips), 2),
                "reference_mid": float(reference.mid),
                "current_mid": float(direct.mid),
                "reference_event_timestamp_utc": reference.timestamp.isoformat(),
                "current_event_timestamp_utc": direct.timestamp.isoformat(),
                "horizon_seconds": horizon_seconds,
                "method": "direct BiQuote EURUSD midpoint difference; not broker executable P/L",
            }

        # Short-window strength uses only subscribed FX crosses. Each pair must
        # have both a fresh current tick and a nearby prior tick at the same
        # lookback boundary. Missing components are left out and counted.
        strength_horizons: dict[str, Any] = {}
        strength_pairs = {
            "EUR": {"EURGBP": 1.0, "EURJPY": 1.0, "EURCHF": 1.0},
            "USD": {"USDJPY": 1.0, "USDCHF": 1.0, "GBPUSD": -1.0},
        }
        for horizon_seconds in (60, 300, 900):
            label = f"{horizon_seconds // 60}m"
            component_returns: dict[str, dict[str, float]] = {"EUR": {}, "USD": {}}
            component_times: dict[str, dict[str, str]] = {"EUR": {}, "USD": {}}
            target = now - timedelta(seconds=horizon_seconds)
            maximum_reference_gap = max(30.0, horizon_seconds * 0.25)
            for currency, pair_signs in strength_pairs.items():
                for symbol, sign in pair_signs.items():
                    current_quote = latest.get(symbol)
                    current_record = quote_record(symbol, current_quote)
                    if current_quote is None or not current_record["fresh_for_live_analysis"]:
                        continue
                    prior = [
                        item for item in histories.get(symbol, [])
                        if item.timestamp <= target
                        and item.timestamp <= now
                        and (item.available_at is None or item.available_at <= now)
                    ]
                    if not prior:
                        continue
                    reference = max(
                        prior,
                        key=lambda item: (item.timestamp, item.available_at or item.timestamp),
                    )
                    if (target - reference.timestamp).total_seconds() > maximum_reference_gap:
                        continue
                    raw_return_bps = 10000.0 * log(current_quote.mid / reference.mid)
                    component_returns[currency][symbol] = float(sign * raw_return_bps)
                    component_times[currency][symbol] = current_quote.timestamp.isoformat()

            currency_values = {}
            for currency in ("EUR", "USD"):
                values = sorted(component_returns[currency].values())
                count = len(values)
                currency_values[currency] = {
                    "status": "available" if count >= 2 else "insufficient_coverage",
                    "strength_change_bps": (
                        float(median(values)) if count >= 2 else None
                    ),
                    "coverage": count,
                    "required_minimum": 2,
                    "components": component_returns[currency],
                    "latest_component_event_times_utc": component_times[currency],
                }
            eur_value = currency_values["EUR"]["strength_change_bps"]
            usd_value = currency_values["USD"]["strength_change_bps"]
            relative = (
                float(eur_value - usd_value)
                if eur_value is not None and usd_value is not None else None
            )
            strength_horizons[label] = {
                "status": "available" if relative is not None else "insufficient_coverage",
                "eur": currency_values["EUR"],
                "usd": currency_values["USD"],
                "relative_eur_minus_usd_change_bps": relative,
                "directional_pressure": (
                    "bullish_eur_usd" if relative is not None and relative > 0.0 else
                    "bearish_eur_usd" if relative is not None and relative < 0.0 else
                    "neutral" if relative is not None and relative == 0.0 else
                    "unavailable"
                ),
                "interpretation": (
                    "Short-window cross-sectional return proxy; not a calibrated probability."
                ),
            }

        components = {
            symbol: quote_record(symbol, latest.get(symbol))
            for symbol in DEFAULT_SYMBOLS
        }
        route_quotes: dict[str, Any] = {}
        quote_book = FXQuoteBook([
            quote for quote in latest.values()
            if quote.available_at is not None
            and ages(quote)[0] <= maximum_age
            and ages(quote)[1] is not None
            and ages(quote)[1] <= maximum_age
        ])
        for route, nodes in {
            "GBP": ("EUR", "GBP", "USD"),
            "JPY": ("EUR", "JPY", "USD"),
            "CHF": ("EUR", "CHF", "USD"),
        }.items():
            try:
                reconstructed = reconstruct_cross(
                    nodes,
                    quote_book,
                    as_of=now,
                    max_component_age=timedelta(seconds=maximum_age),
                    max_component_skew=timedelta(seconds=2),
                    max_component_receipt_skew=timedelta(seconds=3),
                )
                route_quotes[route] = {
                    "status": "available",
                    "provider_family": "biquote",
                    "route": route,
                    "price_basis": "biquote_component_cross_mid_with_bid_ask_ohlc",
                    "bid": float(reconstructed.bid),
                    "ask": float(reconstructed.ask),
                    "mid": float(reconstructed.mid),
                    "spread_pips": float(reconstructed.spread / pip),
                    "event_timestamp_utc": reconstructed.timestamp.isoformat(),
                    "available_at_utc": reconstructed.available_at.isoformat(),
                    "component_skew_ms": reconstructed.component_skew_ms,
                    "component_receipt_skew_ms": reconstructed.component_receipt_skew_ms,
                    "maximum_component_age_ms": reconstructed.max_component_age_ms,
                    "component_sources": list(reconstructed.component_sources),
                    "source_independence_status": "not_independent_same_biquote_upstream",
                    "model_eligible": False,
                }
            except SyntheticFXError as exc:
                route_quotes[route] = {
                    "status": "unavailable",
                    "reason": str(exc)[:160],
                    "model_eligible": False,
                }

        direct_fresh = bool(direct_record.get("fresh_for_live_analysis"))
        fresh_component_count = sum(
            1 for row in components.values()
            if row.get("fresh_for_live_analysis")
        )
        return {
            "status": "live" if direct_fresh else "stale_or_unavailable",
            "symbol": "EUR/USD",
            "as_of_utc": now.isoformat(),
            "provider": "BiQuote SignalR",
            "provider_family": "biquote",
            "maximum_live_age_seconds": maximum_age,
            "direct_eurusd": direct_record,
            "pip_changes": pip_changes,
            "currency_strength": strength_horizons,
            "component_quotes": components,
            "synthetic_routes": route_quotes,
            "fresh_component_quote_count": fresh_component_count,
            "component_quote_count": len(DEFAULT_SYMBOLS),
            "source_independence": (
                "Direct EURUSD and all synthetic routes originate from the same BiQuote feed; "
                "route agreement is a consistency diagnostic, not independent confirmation."
            ),
            "limitations": [
                "BiQuote quote data is an indicative/provider feed, not the user's broker Bid/Ask.",
                "Pip changes use direct EURUSD bid/ask midpoint and are not realized trade P/L.",
                "Currency strength is a short-window cross-sectional proxy, not a forecast probability.",
                "Currency basket coverage is incomplete: only subscribed EUR and USD crosses are used.",
                "Missing or stale components are not forward-filled or interpolated.",
                "Live quote snapshots are held in memory and are not persisted as one row per tick.",
            ],
            "trading_enabled": False,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            result = dict(self._state)
            now = datetime.now(timezone.utc)
            # Event freshness is based on the newest known source quote, whether
            # it came from the short REST history seed or a live stream receipt.
            # Receipt freshness stays None for historical records.
            last_ticks: dict[str, dict[str, Any]] = {}
            for symbol in DEFAULT_SYMBOLS:
                quote = self._latest.get(symbol)
                if quote is None:
                    continue
                last_ticks[symbol] = {
                    "event_timestamp": quote.timestamp.isoformat(),
                    "available_at": (
                        quote.available_at.isoformat()
                        if quote.available_at is not None else None
                    ),
                    "source": quote.source,
                    "observation_origin": (
                        "live_receipt" if quote.available_at is not None
                        else "recent_history_seed"
                    ),
                }
            result["last_tick_by_symbol"] = last_ticks
            result["last_tick_age_seconds_by_symbol"] = {
                symbol: (
                    max(0.0, (now - datetime.fromisoformat(
                        last_ticks[symbol]["event_timestamp"].replace("Z", "+00:00")
                    ).astimezone(timezone.utc)).total_seconds())
                    if symbol in last_ticks and last_ticks[symbol].get("event_timestamp")
                    else None
                )
                for symbol in DEFAULT_SYMBOLS
            }
            result["last_tick_receipt_age_seconds_by_symbol"] = {
                symbol: (
                    max(0.0, (now - datetime.fromisoformat(
                        last_ticks[symbol]["available_at"].replace("Z", "+00:00")
                    ).astimezone(timezone.utc)).total_seconds())
                    if symbol in last_ticks and last_ticks[symbol].get("available_at")
                    else None
                )
                for symbol in DEFAULT_SYMBOLS
            }
            event_ages = result["last_tick_age_seconds_by_symbol"]
            receipt_ages = result["last_tick_receipt_age_seconds_by_symbol"]
            observed_symbols = [symbol for symbol, age in event_ages.items() if age is not None]
            # A recent REST history timestamp is not a live receipt. A live
            # symbol is fresh only when BOTH its source event and local receipt
            # are recent; this avoids labelling replayed weekend ticks "live".
            fresh_live_symbols = [
                symbol for symbol in observed_symbols
                if last_ticks[symbol].get("observation_origin") == "live_receipt"
                and event_ages[symbol] is not None and event_ages[symbol] <= 120.0
                and receipt_ages[symbol] is not None and receipt_ages[symbol] <= 120.0
            ]
            stale_symbols = [
                symbol for symbol in observed_symbols
                if event_ages[symbol] is not None and event_ages[symbol] > 120.0
            ]
            unverified_recent_history_symbols = [
                symbol for symbol in observed_symbols
                if last_ticks[symbol].get("observation_origin") == "recent_history_seed"
                and event_ages[symbol] is not None and event_ages[symbol] <= 120.0
            ]
            missing_count = len(DEFAULT_SYMBOLS) - len(observed_symbols)
            result["fresh_quote_symbols_count"] = len(fresh_live_symbols)
            result["fresh_live_quote_symbols"] = fresh_live_symbols
            result["stale_quote_symbols_count"] = len(stale_symbols)
            result["stale_quote_symbols"] = stale_symbols
            result["unverified_recent_history_symbols"] = unverified_recent_history_symbols
            result["unverified_recent_history_symbols_count"] = len(unverified_recent_history_symbols)
            result["missing_quote_symbols_count"] = missing_count
            # The state flag is set only after the WebSocket handshake and is
            # reset on disconnect. The object reference can be temporarily
            # absent while status is being inspected during a reconnect.
            result["socket_connected"] = bool(self._state["connected"])
            result["connected_semantics"] = (
                "WebSocket handshake completed; this alone does not prove that the subscription is delivering fresh ticks."
            )
            connection = self._connection
            if connection is not None:
                result["last_socket_message_at_utc"] = connection.last_message_at_utc.isoformat()
                result["last_server_message_age_seconds"] = max(
                    0.0, (now - connection.last_message_at_utc).total_seconds()
                )
                result["last_client_ping_at_utc"] = (
                    connection.last_client_ping_at_utc.isoformat()
                    if connection.last_client_ping_at_utc else None
                )
                result["last_server_ping_at_utc"] = (
                    connection.last_server_ping_at_utc.isoformat()
                    if connection.last_server_ping_at_utc else None
                )
                result["client_ping_count"] = connection.client_ping_count
                result["server_ping_count"] = connection.server_ping_count
                result["socket_messages_received"] = connection.messages_received
                result["last_client_ping_send_duration_ms"] = getattr(
                    connection, "last_client_ping_send_duration_ms", None
                )
                result["last_server_ping_interval_seconds"] = getattr(
                    connection, "last_server_ping_interval_seconds", None
                )
                result["last_connection_open_duration_ms"] = connection.socket_open_duration_ms
                result["last_negotiate_duration_ms"] = getattr(
                    connection, "negotiate_duration_ms", None
                )
                result["last_websocket_transport_open_duration_ms"] = getattr(
                    connection, "websocket_transport_open_duration_ms", None
                )
                result["last_signalr_handshake_duration_ms"] = getattr(
                    connection, "signalr_handshake_duration_ms", None
                )
                result["last_subscription_send_duration_ms"] = getattr(
                    connection, "subscription_send_duration_ms", None
                )
                result["last_subscription_request_at_utc"] = (
                    connection.subscription_request_sent_at_utc.isoformat()
                    if connection.subscription_request_sent_at_utc else None
                )
            if not result["socket_connected"]:
                result["live_data_status"] = "disconnected"
            elif len(fresh_live_symbols) == 0:
                if stale_symbols:
                    result["live_data_status"] = "connected_but_no_fresh_live_quotes"
                elif unverified_recent_history_symbols:
                    result["live_data_status"] = "connected_with_unverified_history_only"
                else:
                    result["live_data_status"] = "connected_no_quotes_seen"
            elif len(fresh_live_symbols) < len(DEFAULT_SYMBOLS):
                result["live_data_status"] = "receiving_partial_fresh_live_quotes"
            else:
                result["live_data_status"] = "receiving_fresh_live_quotes_all_symbols"
            result["route_observations"] = dict(self._state["route_observations"])
            result["historical_route_observations"] = dict(
                self._state["historical_route_observations"]
            )
            result["live_route_observations"] = dict(
                self._state["live_route_observations"]
            )
            result["ticks_received_by_symbol"] = dict(
                self._state["ticks_received_by_symbol"]
            )
            result["route_rejection_counts"] = {
                route: dict(counts)
                for route, counts in self._state["route_rejection_counts"].items()
            }
            result["last_route_rejections"] = dict(self._state["last_route_rejections"])
            result["history_seed"] = dict(self._state["history_seed"])
            result["last_route_diagnostics"] = dict(self._state["last_route_diagnostics"])
            result["last_candle_quality"] = dict(self._state["last_candle_quality"])
            result["thread_alive"] = bool(self._thread and self._thread.is_alive())
            result["open_bucket_count"] = len(self._route_buckets)
            result["pending_raw_tick_count"] = sum(len(items) for items in self._raw_buffer.values())
            result["open_bucket_keys"] = [
                {"route": route, "timeframe": tf, "start": start.isoformat()}
                for route, tf, start in self._route_buckets
            ]
            return result

    def _update_state(self, **updates: Any) -> None:
        with self._lock:
            self._state.update(updates)

    def _archive_ticks(self, symbol: str, ticks: list[FXQuote]) -> bool:
        if not ticks:
            return True
        try:
            from .synthetic_archive import persist_tick_quotes
            result = persist_tick_quotes(symbol, ticks, provider="BiQuote")
            saved = result.get("status") == "saved_or_existing"
            if saved:
                with self._lock:
                    self._state["raw_tick_snapshots_saved_or_confirmed"] += 1
            else:
                self._update_state(last_archive_error="raw_ticks:not_confirmed")
            return bool(saved)
        except Exception as exc:
            self._update_state(last_archive_error=f"raw_ticks:{type(exc).__name__}")
            LOGGER.warning("Synthetic raw tick archive failed for %s: %s", symbol, type(exc).__name__)
            return False

    def _archive_candles(
        self, route: str, timeframe: str, candles: list[dict[str, Any]]
    ) -> bool:
        if not candles:
            return True
        try:
            from .synthetic_archive import persist_synthetic_candles
            provider = (
                "biquote_direct_eurusd_tick_mid_v1"
                if route == "DIRECT" else "biquote_component_cross_mid_v1"
            )
            result = persist_synthetic_candles(
                route, timeframe, candles, provider=provider
            )
            saved = result.get("status") == "saved_or_existing"
            with self._lock:
                if saved:
                    self._state["synthetic_candle_snapshots_saved_or_confirmed"] += 1
                self._state["last_candle_quality"][f"{route}:{timeframe}"] = {
                    "rows": len(candles),
                    "model_eligible_rows": result.get("model_eligible_rows", 0),
                    "last_time": candles[-1].get("time"),
                    "archive_status": result.get("status"),
                }
            return bool(saved)
        except Exception as exc:
            self._update_state(last_archive_error=f"synthetic_candles:{type(exc).__name__}")
            LOGGER.warning(
                "Synthetic candle archive failed route=%s timeframe=%s error=%s",
                route, timeframe, type(exc).__name__,
            )
            return False

    def _cleanup_raw_archive(self, *, force: bool = False) -> None:
        """Bound raw tick retention; synthetic candle snapshots are retained."""
        retention_hours = max(
            1.0,
            min(72.0, float(os.getenv("V6_SYNTHETIC_RAW_RETENTION_HOURS", "24"))),
        )
        now_mono = monotonic()
        if not force and now_mono - self._last_raw_cleanup_monotonic < 6 * 3600:
            return
        # Record the attempt before the network call so a storage outage does
        # not cause a cleanup query on every two-second stream loop.
        self._last_raw_cleanup_monotonic = now_mono
        try:
            from .intelligence.store import IntelligenceStore

            cutoff = datetime.now(timezone.utc) - timedelta(hours=retention_hours)
            store = IntelligenceStore(request_timeout=8.0)
            store.delete_source_series_snapshots_before(
                list(RAW_ARCHIVE_SERIES),
                cutoff.isoformat().replace("+00:00", "Z"),
            )
            self._last_raw_cleanup_monotonic = now_mono
            self._update_state(
                raw_archive_retention_hours=retention_hours,
                last_raw_archive_cleanup_at=datetime.now(timezone.utc).isoformat(),
                raw_archive_cleanup_status="success",
            )
        except Exception as exc:
            self._update_state(
                raw_archive_retention_hours=retention_hours,
                raw_archive_cleanup_status=f"failed:{type(exc).__name__}",
            )
            LOGGER.warning("Raw synthetic tick archive cleanup failed: %s", type(exc).__name__)

    def _load_raw_archive_watermarks(self) -> None:
        """Restore per-pair durable event watermarks after process restart."""
        try:
            from .synthetic_archive import load_tick_archive_watermarks
            watermarks = load_tick_archive_watermarks(limit=100)
            with self._lock:
                for symbol, stamp in watermarks.items():
                    if symbol not in self._last_raw_archive_event:
                        continue
                    previous = self._last_raw_archive_event[symbol]
                    if previous is None or stamp > previous:
                        self._last_raw_archive_event[symbol] = stamp
            self._update_state(
                raw_archive_watermarks_loaded=len(watermarks),
                raw_archive_watermarks_status="available",
            )
        except Exception as exc:
            self._update_state(
                raw_archive_watermarks_loaded=0,
                raw_archive_watermarks_status=f"unavailable:{type(exc).__name__}",
            )
            LOGGER.warning("Raw archive watermark load failed: %s", type(exc).__name__)

    def _seed_history(self) -> None:
        self._load_raw_archive_watermarks()
        histories: dict[str, list[FXQuote]] = {}
        errors: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="biquote-history") as pool:
            futures = {
                pool.submit(_fetch_history_timed, symbol): symbol
                for symbol in DEFAULT_SYMBOLS
            }
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    quotes, meta, timing, fetch_error = future.result()
                    if fetch_error:
                        errors[symbol] = fetch_error
                        with self._lock:
                            self._state["history_seed"][symbol] = {
                                "status": "unavailable",
                                "error": fetch_error,
                                **timing,
                            }
                        continue
                    histories[symbol] = quotes
                    # Raw pair histories are appended below in one bounded
                    # combined batch, reducing Supabase write amplification.
                    with self._lock:
                        self._state["history_seed"][symbol] = {
                            "status": "available",
                            "observations": len(quotes),
                            "first_timestamp": meta.get("first_timestamp"),
                            "last_timestamp": meta.get("last_timestamp"),
                            "same_second_collisions_collapsed": meta.get("same_second_collisions_collapsed"),
                            "availability_timestamps_verified": False,
                            "scope": meta.get("history_scope"),
                            "source_signatures": meta.get("source_signatures"),
                            **timing,
                        }
                except Exception as exc:
                    errors[symbol] = f"{type(exc).__name__}:{str(exc)[:120]}"
                    with self._lock:
                        self._state["history_seed"][symbol] = {
                            "status": "unavailable",
                            "error": errors[symbol],
                        }
        all_quotes = [quote for rows in histories.values() for quote in rows]
        archive_seed_quotes: list[FXQuote] = []
        for symbol, rows in histories.items():
            if not rows:
                continue
            with self._lock:
                previous = self._latest.get(symbol)
                newest_history = rows[-1]
                previous_archive_event = self._last_raw_archive_event[symbol]
                archive_seed_quotes.extend(
                    quote for quote in rows
                    if previous_archive_event is None
                    or quote.timestamp > previous_archive_event
                )
                # A REST reconnect seed must never overwrite a newer quote that
                # this process already received live.
                if previous is None or newest_history.timestamp > previous.timestamp:
                    self._latest[symbol] = newest_history
                elif (
                    newest_history.timestamp == previous.timestamp
                    and previous.available_at is None
                    and newest_history.available_at is not None
                ):
                    self._latest[symbol] = newest_history
                combined = self._history[symbol] + rows
                unique = {}
                for item in combined:
                    key = (item.timestamp, item.available_at)
                    unique[key] = item
                self._history[symbol] = sorted(
                    unique.values(),
                    key=lambda item: (item.timestamp, item.available_at or item.timestamp),
                )[-MAX_QUOTES_PER_SYMBOL:]
                # The REST seed is already included in the combined history
                # archive; prevent a later same-second live update being
                # archived as a second raw sample for that source second.
        if archive_seed_quotes:
            archive_seed_quotes.sort(
                key=lambda quote: (quote.base + quote.quote, quote.timestamp)
            )
            all_seed_batches_saved = True
            for start in range(0, len(archive_seed_quotes), 500):
                batch = archive_seed_quotes[start:start + 500]
                if not self._archive_ticks("ALL", batch):
                    all_seed_batches_saved = False
            if all_seed_batches_saved:
                latest_by_symbol: dict[str, datetime] = {}
                for quote in archive_seed_quotes:
                    symbol = quote.base + quote.quote
                    latest_by_symbol[symbol] = max(
                        latest_by_symbol.get(symbol, quote.timestamp),
                        quote.timestamp,
                    )
                with self._lock:
                    for symbol, stamp in latest_by_symbol.items():
                        previous = self._last_raw_archive_event[symbol]
                        if previous is None or stamp > previous:
                            self._last_raw_archive_event[symbol] = stamp
        if all_quotes:
            self._replay_history(all_quotes)
        self._update_state(
            history_seed_status="partial" if errors else "available",
            history_seed_errors=errors,
            history_seed_observations=len(all_quotes),
        )
        LOGGER.info(
            "Synthetic FX history seed status=%s observations=%d symbols=%s",
            "partial" if errors else "available",
            len(all_quotes),
            {
                symbol: int(self._state["history_seed"].get(symbol, {}).get("observations", 0))
                for symbol in DEFAULT_SYMBOLS
            },
        )

    def _replay_history(self, quotes: list[FXQuote]) -> None:
        """Replay each route only on timestamps belonging to its component legs.

        REST records have event timestamps but no verified local receipt times.
        They are useful for initial structural candles, but certification keeps
        them ineligible for forecast model inputs.
        """
        book = FXQuoteBook(quotes)
        route_symbols = {
            "GBP": ("EURGBP", "GBPUSD"),
            "JPY": ("EURJPY", "USDJPY"),
            "CHF": ("EURCHF", "USDCHF"),
        }
        route_paths: dict[str, list[Any]] = {name: [] for name in route_symbols}
        for route, symbols in route_symbols.items():
            route_times = sorted({
                quote.timestamp
                for quote in quotes
                if quote.base + quote.quote in symbols
                or quote.quote + quote.base in symbols
            })
            observations = route_paths[route]
            for event_time in route_times:
                try:
                    observation = reconstruct_cross(
                        ("EUR", "GBP", "USD") if route == "GBP" else
                        ("EUR", "JPY", "USD") if route == "JPY" else
                        ("EUR", "CHF", "USD"),
                        book,
                        as_of=event_time,
                        max_component_age=timedelta(seconds=20),
                        max_component_skew=timedelta(seconds=1),
                    )
                except SyntheticFXError:
                    continue
                if observation is None or observation.availability_timestamps_verified:
                    continue
                if observations and observation.timestamp <= observations[-1].timestamp:
                    continue
                observations.append(observation)

        for route, observations in route_paths.items():
            if not observations:
                continue
            for timeframe in TIMEFRAMES:
                try:
                    candles = aggregate_synthetic_candles(
                        observations, timeframe=timeframe, minimum_observations=2
                    )
                    certified = certify_candles(candles, timeframe)
                    self._archive_candles(route, timeframe, certified)
                except SyntheticFXError as exc:
                    LOGGER.debug("Historical synthetic replay skipped: %s", str(exc))
        with self._lock:
            for route, observations in route_paths.items():
                self._state["route_observations"][route] += len(observations)
                self._state["historical_route_observations"][route] += len(observations)

    def _accept_live_tick(self, symbol: str, payload: dict[str, Any]) -> None:
        received_at = datetime.now(timezone.utc)
        try:
            quote = parse_tick(symbol, payload, available_at=received_at)
            # Provider timestamps have one-second resolution. Even a small
            # positive lead over local receipt time can create a future candle
            # or poison the latest-event watermark. Preserve only the failure
            # diagnostic; do not admit the quote to raw, latest or candle state.
            if quote.timestamp > received_at:
                raise BiQuoteError("biquote_tick_timestamp_in_future_of_local_receipt")
        except Exception as exc:
            with self._lock:
                self._state["ticks_rejected"] += 1
                if "timestamp_in_future" in str(exc):
                    self._state["future_dated_ticks_rejected"] += 1
                self._state["last_error"] = f"tick_parse:{type(exc).__name__}"
            return
        with self._lock:
            self._state["ticks_received"] += 1
            self._state["ticks_received_by_symbol"][symbol] += 1
            self._state["last_tick_received_at"] = received_at.isoformat()
            event_to_receipt_offset_ms = (
                received_at - quote.timestamp
            ).total_seconds() * 1000.0
            self._state.setdefault(
                "last_tick_event_to_receipt_offset_ms_by_symbol", {}
            )[symbol] = round(event_to_receipt_offset_ms, 3)
            self._state["subscription_state"] = "receiving_ticks"
            event_age_seconds = max(
                0.0, (received_at - quote.timestamp).total_seconds()
            )
            if self._state.get("time_to_first_tick_after_subscribe_ms") is None:
                sent_at = self._state.get("last_subscription_request_at_utc")
                if sent_at:
                    try:
                        sent_at_dt = datetime.fromisoformat(sent_at.replace("Z", "+00:00"))
                        self._state["time_to_first_tick_after_subscribe_ms"] = round(
                            max(0.0, (received_at - sent_at_dt).total_seconds()) * 1000.0,
                            2,
                        )
                        self._state["first_tick_after_subscribe_at_utc"] = received_at.isoformat()
                        self._state["first_tick_event_age_at_receipt_seconds"] = round(
                            event_age_seconds, 3
                        )
                        self._state["first_tick_was_fresh_at_receipt"] = (
                            event_age_seconds <= 120.0
                        )
                    except ValueError:
                        pass
            if (
                event_age_seconds <= 120.0
                and self._state.get("time_to_first_fresh_tick_after_subscribe_ms") is None
            ):
                sent_at = self._state.get("last_subscription_request_at_utc")
                if sent_at:
                    try:
                        sent_at_dt = datetime.fromisoformat(sent_at.replace("Z", "+00:00"))
                        self._state["time_to_first_fresh_tick_after_subscribe_ms"] = round(
                            max(0.0, (received_at - sent_at_dt).total_seconds()) * 1000.0,
                            2,
                        )
                        self._state["first_fresh_tick_after_subscribe_at_utc"] = received_at.isoformat()
                    except ValueError:
                        pass
            raw_buffer = self._raw_buffer[symbol]
            same_second_index = next(
                (index for index in range(len(raw_buffer) - 1, -1, -1)
                 if raw_buffer[index].timestamp == quote.timestamp),
                None,
            )
            if same_second_index is not None:
                if quote.knowledge_time > raw_buffer[same_second_index].knowledge_time:
                    raw_buffer[same_second_index] = quote
            else:
                last_archived_event = self._last_raw_archive_event[symbol]
                if last_archived_event is None or quote.timestamp > last_archived_event:
                    raw_buffer.append(quote)
            if len(raw_buffer) > MAX_RAW_BUFFER_PER_SYMBOL:
                dropped = len(raw_buffer) - MAX_RAW_BUFFER_PER_SYMBOL
                self._state["raw_archive_buffer_overflow_events"] += 1
                self._state["raw_archive_buffer_dropped_quotes"] += dropped
                raw_buffer[:] = raw_buffer[-MAX_RAW_BUFFER_PER_SYMBOL:]
            existing = self._latest.get(symbol)
            out_of_order = bool(existing and (
                quote.timestamp < existing.timestamp
                or (
                    quote.timestamp == existing.timestamp
                    and quote.knowledge_time <= existing.knowledge_time
                )
            ))
            if out_of_order:
                self._state["out_of_order_ticks"] += 1
            else:
                self._latest[symbol] = quote
                self._state["last_tick_by_symbol"][symbol] = {
                    "event_timestamp": quote.timestamp.isoformat(),
                    "available_at": received_at.isoformat(),
                    "source": quote.source,
                    "bid": quote.bid,
                    "ask": quote.ask,
                }
                self._history[symbol].append(quote)
                if len(self._history[symbol]) > MAX_QUOTES_PER_SYMBOL:
                    dropped = len(self._history[symbol]) - MAX_QUOTES_PER_SYMBOL
                    self._state["live_history_evicted_quotes"] += dropped
                    self._history[symbol] = self._history[symbol][-MAX_QUOTES_PER_SYMBOL:]
            latest = dict(self._latest)


        if symbol == "EURUSD":
            # Direct BiQuote EUR/USD is its own reference path. It is not a
            # component of EUR/GBP, EUR/JPY or EUR/CHF reconstruction. A
            # stale replay remains in the raw audit buffer but is not allowed
            # to create a new live candle for an old event-time bucket.
            event_age_seconds = max(
                0.0, (received_at - quote.timestamp).total_seconds()
            )
            if event_age_seconds > DIRECT_TICK_MAX_EVENT_AGE_SECONDS:
                with self._lock:
                    self._state["direct_route_stale_observations_rejected"] += 1
                    self._state["last_direct_route_stale_event_at_utc"] = (
                        quote.timestamp.isoformat()
                    )
                return
            event_age_ms = event_age_seconds * 1000.0
            direct = SyntheticQuote(
                base="EUR",
                quote="USD",
                bid=quote.bid,
                ask=quote.ask,
                timestamp=quote.timestamp,
                component_timestamps=(quote.timestamp,),
                component_sources=(quote.source,),
                route=("EUR", "USD"),
                component_skew_ms=0.0,
                component_receipt_skew_ms=0.0,
                max_component_age_ms=event_age_ms,
                available_at=received_at,
                availability_timestamps_verified=True,
            )
            self._store_route_observation("DIRECT", direct)
            return

        # An out-of-order component tick is retained in the raw audit buffer
        # above, but it must not replace the newest pair state or create a
        # cross-route observation from stale component state.
        if out_of_order:
            return

        route_name = next(
            (
                name for name, component_symbols in ROUTE_COMPONENTS.items()
                if symbol in component_symbols
            ),
            None,
        )
        if route_name is None:
            return

        book = FXQuoteBook(latest.values())
        try:
            synthetic = reconstruct_cross(
                ROUTE_PATHS[route_name],
                book,
                as_of=received_at,
                max_component_age=timedelta(seconds=10),
                max_component_skew=timedelta(seconds=1),
                max_component_receipt_skew=timedelta(seconds=1),
            )
        except SyntheticFXError as exc:
            reason = str(exc)
            with self._lock:
                counts = self._state["route_rejection_counts"][route_name]
                counts[reason] = counts.get(reason, 0) + 1
                self._state["last_route_rejections"][route_name] = {
                    "reason": reason,
                    "event_time": quote.timestamp.isoformat(),
                    "received_at": received_at.isoformat(),
                }
            return

        # Historical REST seed has no local receipt timestamps. It may
        # initialise state, but it cannot enter a live-certified path until
        # both component legs have been observed by this process.
        if not synthetic.availability_timestamps_verified:
            reason = "component_receipt_timestamps_unverified"
            with self._lock:
                counts = self._state["route_rejection_counts"][route_name]
                counts[reason] = counts.get(reason, 0) + 1
                self._state["last_route_rejections"][route_name] = {
                    "reason": reason,
                    "event_time": quote.timestamp.isoformat(),
                    "received_at": received_at.isoformat(),
                }
            return

        self._store_route_observation(route_name, synthetic)


    def _store_route_observation(
        self, route_name: str, observation: SyntheticQuote
    ) -> bool:
        """Deduplicate a direct or reconstructed quote and add it to open buckets."""
        identity = (observation.timestamp, observation.available_at)
        with self._lock:
            if identity in self._route_seen[route_name]:
                if route_name == "DIRECT":
                    self._state["direct_route_duplicate_observations_rejected"] += 1
                return False
            if self._route_seen[route_name]:
                newest = max(
                    self._route_seen[route_name],
                    key=lambda item: item[1],
                )
                if observation.available_at <= newest[1]:
                    if route_name == "DIRECT":
                        self._state["direct_route_duplicate_observations_rejected"] += 1
                    return False

            accepted_timeframes = []
            late_timeframes = []
            for timeframe, seconds in TIMEFRAMES.items():
                start = _bucket_start(observation.timestamp, seconds)
                key = (route_name, timeframe, start)
                if key in self._finalized or key in self._finalizing:
                    late_timeframes.append(timeframe)
                    self._state["late_route_observations_rejected"][route_name] += 1
                    continue
                bucket = self._route_buckets.get(key)
                if bucket is None:
                    # Bound active memory per route. Do not silently evict an
                    # unfinished candle when an event-time clock jumps.
                    route_open = sum(1 for item in self._route_buckets if item[0] == route_name)
                    if route_open >= MAX_OPEN_BUCKETS_PER_ROUTE:
                        late_timeframes.append(timeframe)
                        continue
                    bucket = self._route_buckets.setdefault(key, [])
                bucket.append(observation)
                accepted_timeframes.append(timeframe)

            self._route_seen[route_name].add(identity)
            if len(self._route_seen[route_name]) > 4000:
                self._route_seen[route_name] = set(sorted(
                    self._route_seen[route_name], key=lambda item: item[1]
                )[-2000:])
            if accepted_timeframes:
                self._state["route_observations"][route_name] += 1
                self._state["live_route_observations"][route_name] += 1
            if route_name == "DIRECT":
                if late_timeframes:
                    self._state["direct_route_late_observations_rejected"] += 1
                self._state["direct_route_last_accepted_timeframes"] = accepted_timeframes
            self._state["last_route_diagnostics"][route_name] = {
                "event_timestamp": observation.timestamp.isoformat(),
                "available_at": observation.available_at.isoformat(),
                "bid": observation.bid,
                "ask": observation.ask,
                "mid": observation.mid,
                "spread": observation.spread,
                "component_skew_ms": observation.component_skew_ms,
                "component_receipt_skew_ms": observation.component_receipt_skew_ms,
                "max_component_age_ms": observation.max_component_age_ms,
                "availability_timestamps_verified": observation.availability_timestamps_verified,
                "source_signature": list(observation.component_sources),
                "accepted_timeframes": accepted_timeframes,
                "late_timeframes_rejected": late_timeframes,
            }
            return bool(accepted_timeframes)

    def _finalize_due_buckets(self, now: datetime) -> None:
        grace = max(5.0, min(180.0, float(os.getenv("V6_SYNTHETIC_BUCKET_GRACE_SECONDS", "60"))))
        now_mono = monotonic()
        due = []
        with self._lock:
            for key, observations in list(self._route_buckets.items()):
                route, timeframe, start = key
                end = start + timedelta(seconds=TIMEFRAMES[timeframe])
                retry_at = self._archive_retry_at.get(key, 0.0)
                if (
                    now >= end + timedelta(seconds=grace)
                    and now_mono >= retry_at
                    and key not in self._finalized
                    and key not in self._finalizing
                ):
                    due.append((key, observations))
                    self._route_buckets.pop(key, None)
                    self._finalizing.add(key)
            if len(self._finalized) > 2000:
                self._finalized = set(sorted(
                    self._finalized, key=lambda key: key[2]
                )[-1000:])
        for key, observations in due:
            route, timeframe, _start = key
            candidate_count = 0
            certified_count = 0
            rejected_count = 0
            no_candidate = False
            try:
                raw = aggregate_synthetic_candles(
                    observations, timeframe=timeframe, minimum_observations=2
                )
                candidate_count = len(raw)
                if not raw:
                    no_candidate = True
                    certified = []
                    saved = True  # finalise the empty bucket, but record why no candle exists
                else:
                    certified = certify_candles(raw, timeframe)
                    certified_count = sum(row.get("complete") is True for row in certified)
                    rejected_count = len(certified) - certified_count
                if route == "DIRECT":
                    # Coverage certification is not source-independence or
                    # forecast validation. Keep this direct provider reference
                    # available for comparison, but outside model inputs.
                    for candle in certified:
                        candle["price_semantics"] = "direct_biquote_eurusd_bid_ask_tick_mid_ohlc"
                        candle["source_independence_status"] = "unknown_biquote_upstream_lineage"
                        candle["model_eligible"] = False
                        candle["forecast_feature_eligible"] = False
                        reasons = list(candle.get("quality_reasons") or [])
                        reasons.append("direct_provider_reference_not_forecast_promoted")
                        candle["quality_reasons"] = reasons
                        candle["quality_status"] = (
                            "coverage_certified_reference_only"
                            if candle.get("complete") else "rejected"
                        )
                if not no_candidate:
                    saved = self._archive_candles(route, timeframe, certified)
            except Exception as exc:
                LOGGER.warning(
                    "Synthetic candle finalization failed route=%s timeframe=%s error=%s",
                    route, timeframe, type(exc).__name__,
                )
                saved = False

            with self._lock:
                self._finalizing.discard(key)
                if saved:
                    self._finalized.add(key)
                    self._archive_retry_at.pop(key, None)
                    self._state["candle_buckets_finalized_count"] += 1
                    if no_candidate:
                        self._state["candle_buckets_without_candidate_count"] += 1
                    self._state["candle_buckets_coverage_rejected_count"] += rejected_count
                    self._state["last_candle_finalization"][f"{route}:{timeframe}"] = {
                        "time": _start.isoformat(),
                        "input_observations": len(observations),
                        "candidate_candles": candidate_count,
                        "coverage_certified_candles": certified_count,
                        "coverage_rejected_candles": rejected_count,
                        "no_candidate": no_candidate,
                        "archive_status": "not_required_no_candidate" if no_candidate else "saved_or_existing",
                    }
                else:
                    self._state["candle_buckets_archive_failure_count"] += 1
                    # Do not discard a completed candle on transient storage
                    # failure. Retain observations and retry after a bounded delay.
                    self._route_buckets.setdefault(key, []).extend(observations)
                    self._archive_retry_at[key] = monotonic() + 60.0
                    self._state["last_candle_archive_retry_at"] = datetime.now(
                        timezone.utc
                    ).isoformat()
                    self._state["last_candle_finalization"][f"{route}:{timeframe}"] = {
                        "time": _start.isoformat(),
                        "input_observations": len(observations),
                        "candidate_candles": candidate_count,
                        "coverage_certified_candles": certified_count,
                        "coverage_rejected_candles": rejected_count,
                        "no_candidate": no_candidate,
                        "archive_status": "retry_pending",
                    }
    def _flush_raw_buffers(self, force: bool = False) -> None:
        now_mono = monotonic()
        with self._lock:
            elapsed = now_mono - self._last_flush_monotonic
            due = {
                symbol: list(buffer)
                for symbol, buffer in self._raw_buffer.items()
                if buffer
                and (force or len(buffer) >= 200 or elapsed >= 300.0)
                and now_mono >= self._raw_flush_retry_at[symbol]
            }
            if elapsed >= 300.0:
                self._last_flush_monotonic = now_mono
            for symbol in due:
                self._raw_buffer[symbol].clear()

        combined = [quote for ticks in due.values() for quote in ticks]
        failed: list[FXQuote] = []
        for start in range(0, len(combined), 500):
            batch = combined[start:start + 500]
            if not self._archive_ticks("ALL", batch):
                failed.extend(batch)

        failed_symbols = {quote.base + quote.quote for quote in failed}
        with self._lock:
            for symbol, ticks in due.items():
                if symbol not in failed_symbols:
                    self._raw_flush_retry_at[symbol] = 0.0
            for quote in combined:
                if quote in failed:
                    continue
                symbol = quote.base + quote.quote
                previous = self._last_raw_archive_event.get(symbol)
                if previous is None or quote.timestamp > previous:
                    self._last_raw_archive_event[symbol] = quote.timestamp
            for quote in failed:
                symbol = quote.base + quote.quote
                if symbol not in self._raw_buffer:
                    continue
                buffer = self._raw_buffer[symbol]
                same_index = next(
                    (i for i in range(len(buffer) - 1, -1, -1)
                     if buffer[i].timestamp == quote.timestamp),
                    None,
                )
                if same_index is None:
                    buffer.append(quote)
                elif quote.knowledge_time > buffer[same_index].knowledge_time:
                    buffer[same_index] = quote
                if len(buffer) > MAX_RAW_BUFFER_PER_SYMBOL:
                    dropped = len(buffer) - MAX_RAW_BUFFER_PER_SYMBOL
                    self._state["raw_archive_buffer_overflow_events"] += 1
                    self._state["raw_archive_buffer_dropped_quotes"] += dropped
                    self._raw_buffer[symbol] = buffer[-MAX_RAW_BUFFER_PER_SYMBOL:]
                self._raw_flush_retry_at[symbol] = monotonic() + 60.0

    def _run(self) -> None:
        if not self.enabled:
            return
        backoff = 5.0
        while not self._stop.is_set():
            connection = None
            try:
                seed_started_at = datetime.now(timezone.utc)
                seed_started_mono = monotonic()
                with self._lock:
                    self._state["connection_attempts"] += 1
                    if self._state["connection_attempts"] > 1:
                        self._state["reconnect_count"] += 1
                self._update_state(
                    status="seeding_recent_history",
                    connected=False,
                    socket_connected=False,
                    subscription_state="not_connected",
                    last_error=None,
                    last_history_seed_started_at_utc=seed_started_at.isoformat(),
                )
                self._cleanup_raw_archive()
                self._seed_history()
                seed_completed_at = datetime.now(timezone.utc)
                self._update_state(
                    last_history_seed_completed_at_utc=seed_completed_at.isoformat(),
                    last_history_seed_duration_ms=round(
                        (monotonic() - seed_started_mono) * 1000.0, 2
                    ),
                )
                if self._stop.is_set():
                    break
                connection = BiQuoteSignalRConnection.open(DEFAULT_SYMBOLS, timeout=15.0)
                with self._lock:
                    self._connection = connection
                    self._state["status"] = "streaming"
                    self._state["connected"] = True
                    self._state["socket_connected"] = True
                    self._state["subscription_state"] = "subscribe_request_sent_unconfirmed"
                    self._state["successful_socket_connections"] += 1
                    self._state["last_connected_at"] = datetime.now(timezone.utc).isoformat()
                    self._state["last_connection_open_duration_ms"] = connection.socket_open_duration_ms
                    self._state["last_negotiate_duration_ms"] = connection.negotiate_duration_ms
                    self._state["last_websocket_transport_open_duration_ms"] = (
                        connection.websocket_transport_open_duration_ms
                    )
                    self._state["last_signalr_handshake_duration_ms"] = (
                        connection.signalr_handshake_duration_ms
                    )
                    self._state["last_subscription_send_duration_ms"] = (
                        connection.subscription_send_duration_ms
                    )
                    self._state["last_subscription_ack_wait_ms"] = None
                    self._state["time_to_first_tick_after_subscribe_ms"] = None
                    self._state["first_tick_after_subscribe_at_utc"] = None
                    self._state["first_tick_event_age_at_receipt_seconds"] = None
                    self._state["first_tick_was_fresh_at_receipt"] = None
                    self._state["time_to_first_fresh_tick_after_subscribe_ms"] = None
                    self._state["first_fresh_tick_after_subscribe_at_utc"] = None
                    self._state["last_connection_opened_at_utc"] = self._state["last_connected_at"]
                    self._state["last_subscription_request_at_utc"] = (
                        connection.subscription_request_sent_at_utc.isoformat()
                        if connection.subscription_request_sent_at_utc else None
                    )
                    self._state["last_error"] = None
                LOGGER.info(
                    "BiQuote synthetic FX stream connected symbols=%s",
                    ",".join(DEFAULT_SYMBOLS),
                )
                backoff = 5.0
                while not self._stop.is_set():
                    events = connection.receive(timeout=2.0)
                    if monotonic() - connection.last_client_ping_monotonic >= 15.0:
                        connection.ping()
                    self._update_state(
                        last_socket_message_at_utc=connection.last_message_at_utc.isoformat(),
                        last_client_ping_at_utc=(
                            connection.last_client_ping_at_utc.isoformat()
                            if connection.last_client_ping_at_utc else None
                        ),
                        last_server_ping_at_utc=(
                            connection.last_server_ping_at_utc.isoformat()
                            if connection.last_server_ping_at_utc else None
                        ),
                        client_ping_count=connection.client_ping_count,
                        server_ping_count=connection.server_ping_count,
                        socket_messages_received=connection.messages_received,
                        last_client_ping_send_duration_ms=getattr(
                            connection, "last_client_ping_send_duration_ms", None
                        ),
                        last_server_ping_interval_seconds=getattr(
                            connection, "last_server_ping_interval_seconds", None
                        ),
                        subscription_ack_received=connection.subscription_ack_received,
                        subscription_ack_at_utc=(
                            connection.subscription_ack_at_utc.isoformat()
                            if connection.subscription_ack_at_utc else None
                        ),
                        subscription_ack_error=connection.subscription_ack_error,
                    )
                    if connection.subscription_ack_received:
                        with self._lock:
                            if self._state["subscription_state"] == "subscribe_request_sent_unconfirmed":
                                self._state["subscription_state"] = "subscription_acknowledged_waiting_for_ticks"
                            sent_at = connection.subscription_request_sent_at_utc
                            if sent_at and connection.subscription_ack_at_utc:
                                self._state["last_subscription_ack_wait_ms"] = round(
                                    max(
                                        0.0,
                                        (
                                            connection.subscription_ack_at_utc - sent_at
                                        ).total_seconds(),
                                    ) * 1000.0,
                                    2,
                                )
                    if monotonic() - connection.last_message_monotonic > 60.0:
                        raise BiQuoteError("biquote_signalr_heartbeat_missing")
                    for symbol, payload in events:
                        self._accept_live_tick(symbol, payload)
                    now = datetime.now(timezone.utc)
                    self._finalize_due_buckets(now)
                    self._flush_raw_buffers()
                    self._cleanup_raw_archive()
                    if monotonic() - self._last_metrics_log_monotonic >= 60.0:
                        state = self.status()
                        LOGGER.info(
                            "Synthetic FX capture heartbeat connected=%s ticks=%d rejected=%d "
                            "out_of_order=%d ticks_by_symbol=%s quote_origins=%s "
                            "event_age_seconds=%s receipt_age_seconds=%s "
                            "live_data_status=%s fresh_symbols=%d stale_symbols=%d "
                            "missing_symbols=%d "
                            "history_fetch_ms_by_symbol=%s "
                            "history_seed_state_by_symbol=%s "
                            "live_routes=%s historical_routes=%s "
                            "route_rejections=%s raw_snapshots=%d candle_snapshots=%d "
                            "archive_dropped=%d open_buckets=%d "
                            "subscription_ack=%s ack_wait_ms=%s first_tick_ms=%s "
                            "first_fresh_tick_ms=%s first_tick_event_age_s=%s first_tick_was_fresh=%s "
                            "negotiate_ms=%s ws_open_ms=%s signalr_handshake_ms=%s "
                            "subscribe_send_ms=%s ping_send_ms=%s server_ping_interval_s=%s",
                            state["connected"],
                            state["ticks_received"],
                            state["ticks_rejected"],
                            state["out_of_order_ticks"],
                            state["ticks_received_by_symbol"],
                            {
                                symbol: quote.get("observation_origin")
                                for symbol, quote in state["last_tick_by_symbol"].items()
                            },
                            state["last_tick_age_seconds_by_symbol"],
                            state["last_tick_receipt_age_seconds_by_symbol"],
                            state["live_data_status"],
                            state["fresh_quote_symbols_count"],
                            state["stale_quote_symbols_count"],
                            state["missing_quote_symbols_count"],
                            {
                                symbol: detail.get("request_duration_ms")
                                for symbol, detail in state.get("history_seed", {}).items()
                            },
                            {
                                symbol: {
                                    "status": detail.get("status"),
                                    "observations": detail.get("observations"),
                                    "error": detail.get("error"),
                                }
                                for symbol, detail in state.get("history_seed", {}).items()
                            },
                            state["live_route_observations"],
                            state["historical_route_observations"],
                            state["route_rejection_counts"],
                            state["raw_tick_snapshots_saved_or_confirmed"],
                            state["synthetic_candle_snapshots_saved_or_confirmed"],
                            state["raw_archive_buffer_dropped_quotes"],
                            state["open_bucket_count"],
                            state.get("subscription_ack_received"),
                            state.get("last_subscription_ack_wait_ms"),
                            state.get("time_to_first_tick_after_subscribe_ms"),
                            state.get("time_to_first_fresh_tick_after_subscribe_ms"),
                            state.get("first_tick_event_age_at_receipt_seconds"),
                            state.get("first_tick_was_fresh_at_receipt"),
                            state.get("last_negotiate_duration_ms"),
                            state.get("last_websocket_transport_open_duration_ms"),
                            state.get("last_signalr_handshake_duration_ms"),
                            state.get("last_subscription_send_duration_ms"),
                            state.get("last_client_ping_send_duration_ms"),
                            state.get("last_server_ping_interval_seconds"),
                        )
                        self._last_metrics_log_monotonic = monotonic()
            except Exception as exc:
                self._update_state(
                    status="reconnecting",
                    connected=False,
                    last_error=f"{type(exc).__name__}:{str(exc)[:160]}",
                    last_disconnect_at=datetime.now(timezone.utc).isoformat(),
                    retry_in_seconds=backoff,
                )
                LOGGER.warning(
                    "BiQuote synthetic stream disconnected type=%s reason=%s "
                    "subscription_state=%s ack=%s socket_messages=%s retry_seconds=%.1f",
                    type(exc).__name__,
                    " ".join(str(exc).split())[:140],
                    self._state.get("subscription_state"),
                    self._state.get("subscription_ack_received"),
                    self._state.get("socket_messages_received"),
                    backoff,
                )
            finally:
                if connection:
                    connection.close()
                with self._lock:
                    if self._connection is connection:
                        self._connection = None
                    self._state["connected"] = False
                    self._state["socket_connected"] = False
                    if self._state.get("subscription_state") == "subscribe_request_sent_unconfirmed":
                        self._state["subscription_state"] = "socket_disconnected_before_tick_confirmation"
                    elif self._state.get("subscription_state") == "receiving_ticks":
                        self._state["subscription_state"] = "socket_disconnected_after_tick_delivery"
            self._flush_raw_buffers(force=True)
            if not self._stop.is_set():
                self._stop.wait(backoff)
                backoff = min(120.0, backoff * 2.0)
        self._update_state(status="stopped", connected=False)

    def snapshot(self) -> dict[str, Any]:
        return self.status()


_CAPTURE: SyntheticCaptureService | None = None
_CAPTURE_LOCK = RLock()


def get_capture_service() -> SyntheticCaptureService:
    global _CAPTURE
    with _CAPTURE_LOCK:
        if _CAPTURE is None:
            _CAPTURE = SyntheticCaptureService()
        return _CAPTURE


def start_capture_service() -> None:
    get_capture_service().start()


def stop_capture_service() -> None:
    with _CAPTURE_LOCK:
        service = _CAPTURE
    if service:
        service.stop()
