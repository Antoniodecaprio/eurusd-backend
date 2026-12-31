"""Read-only API for synthetic FX capture, archive review and forecast challenges."""
from __future__ import annotations

from datetime import datetime, timezone
from math import isfinite

from fastapi import APIRouter, Header, HTTPException, Query
import hmac
import os
import pandas as pd

from .runtime_guard import HEAVY, HeavyGateRejected
from .market_cache import fetch_timeframe
from .synthetic_archive import load_synthetic_candles, persist_synthetic_candles
from .synthetic_forecast import fit_synthetic_challenger
from .synthetic_validation import compare_candle_series

router = APIRouter()


def _assert_synthetic_research_access(token: str | None) -> None:
    """Keep licensed derived quote data behind an app-to-backend secret."""
    expected = os.getenv("V6_SYNTHETIC_API_KEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="synthetic_research_access_not_configured",
        )
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="synthetic_research_access_denied")


def _safe_capture_status(state: dict) -> dict:
    """Remove quote prices from unauthenticated status telemetry."""
    result = dict(state)
    result["last_tick_by_symbol"] = {
        symbol: {
            key: value.get(key)
            for key in ("event_timestamp", "available_at", "source")
        }
        for symbol, value in (state.get("last_tick_by_symbol") or {}).items()
    }
    result["last_tick_age_seconds_by_symbol"] = dict(
        state.get("last_tick_age_seconds_by_symbol") or {}
    )
    result["last_tick_receipt_age_seconds_by_symbol"] = dict(
        state.get("last_tick_receipt_age_seconds_by_symbol") or {}
    )
    # Safe transport/ping/ingestion telemetry; price values remain removed.
    for key in (
        "socket_connected", "connected_semantics", "subscription_state",
        "connection_attempts", "successful_socket_connections", "reconnect_count",
        "last_connection_open_duration_ms", "last_negotiate_duration_ms",
        "last_websocket_transport_open_duration_ms",
        "last_signalr_handshake_duration_ms", "last_subscription_send_duration_ms",
        "last_connection_opened_at_utc", "last_subscription_request_at_utc",
        "last_subscription_ack_wait_ms", "time_to_first_tick_after_subscribe_ms",
        "first_tick_after_subscribe_at_utc", "first_tick_event_age_at_receipt_seconds",
        "first_tick_was_fresh_at_receipt", "time_to_first_fresh_tick_after_subscribe_ms",
        "first_fresh_tick_after_subscribe_at_utc", "last_client_ping_send_duration_ms",
        "last_server_ping_interval_seconds", "subscription_ack_received",
        "subscription_ack_at_utc", "subscription_ack_error",
        "last_history_seed_started_at_utc",
        "last_history_seed_completed_at_utc", "last_history_seed_duration_ms",
        "last_socket_message_at_utc", "last_client_ping_at_utc",
        "last_server_ping_at_utc", "client_ping_count", "server_ping_count",
        "socket_messages_received", "last_tick_event_to_receipt_offset_ms_by_symbol",
        "last_tick_event_to_receipt_offset_note", "fresh_live_quote_symbols",
        "unverified_recent_history_symbols",
        "unverified_recent_history_symbols_count", "stale_quote_symbols",
        "late_route_observations_rejected", "candle_buckets_finalized_count",
        "candle_buckets_without_candidate_count",
        "candle_buckets_coverage_rejected_count",
        "candle_buckets_archive_failure_count", "last_candle_finalization",
    ):
        result[key] = state.get(key)
    result["fresh_quote_symbols_count"] = state.get("fresh_quote_symbols_count", 0)
    result["stale_quote_symbols_count"] = state.get("stale_quote_symbols_count", 0)
    result["missing_quote_symbols_count"] = state.get("missing_quote_symbols_count", 0)
    result["live_data_status"] = state.get("live_data_status", "unknown")
    result["last_route_diagnostics"] = {
        route: {
            key: value.get(key)
            for key in (
                "event_timestamp", "available_at", "component_skew_ms",
                "component_receipt_skew_ms", "max_component_age_ms",
                "availability_timestamps_verified",
                "source_signature",
            )
        }
        for route, value in (state.get("last_route_diagnostics") or {}).items()
    }
    return result


def _direct_candle_records(frame: pd.DataFrame) -> list[dict]:
    if frame is None or frame.empty:
        return []
    data = frame.copy()
    data.columns = [
        str(column[-1] if isinstance(column, tuple) else column).strip().lower()
        for column in data.columns
    ]
    records = []
    for stamp, row in data.iterrows():
        ts = pd.Timestamp(stamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        try:
            record = {
                "time": ts.isoformat().replace("+00:00", "Z"),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
            # Synthetic BiQuote route candles carry parallel cross bid/ask
            # OHLC and spread OHLC. Preserve them all the way to the chart;
            # never infer missing ask values from BID or midpoint candles.
            for field in (
                "bid_open", "bid_high", "bid_low", "bid_close",
                "ask_open", "ask_high", "ask_low", "ask_close",
            ):
                try:
                    value = float(row[field])
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if isfinite(value) and value > 0:
                    record[field] = value
            for field in ("spread_open", "spread_high", "spread_low", "spread_close"):
                try:
                    value = float(row[field])
                except (KeyError, TypeError, ValueError, OverflowError):
                    continue
                if isfinite(value) and value >= 0:
                    record[field] = value
            for field in (
                "observation_count", "unique_event_seconds",
                "same_second_update_count", "max_inter_observation_gap_seconds",
                "model_eligible", "forecast_feature_eligible", "quality_status",
                "quality_reasons", "source_signatures", "source_independence_status",
                "availability_timestamps_verified", "first_quote_event_at",
                "last_quote_event_at", "available_at", "price_semantics",
            ):
                if field in row:
                    record[field] = row[field]
            records.append(record)
        except (KeyError, TypeError, ValueError):
            continue
    return records


def _validated_timeframe(value: str) -> str:
    timeframe = value.strip().upper()
    if timeframe not in {"M15", "H1"}:
        raise HTTPException(status_code=400, detail="Synthetic research supports M15 and H1.")
    return timeframe


def _validated_route(value: str) -> str:
    route = value.strip().upper()
    if route not in {"GBP", "JPY", "CHF", "DIRECT"}:
        raise HTTPException(status_code=400, detail="Route must be GBP, JPY, CHF or DIRECT.")
    return route


@router.get("/v6/synthetic-fx/status")
def synthetic_fx_status():
    from .synthetic_capture import get_capture_service
    return {
        "status": "available",
        "capture": _safe_capture_status(get_capture_service().status()),
        "architecture": {
            "routes": {
                "GBP": "EUR/GBP × GBP/USD",
                "JPY": "EUR/JPY ÷ USD/JPY",
                "CHF": "EUR/CHF ÷ USD/CHF",
            "DIRECT": "BiQuote EUR/USD direct bid/ask tick midpoint path; reference-only",
            },
            "timeframes": ["M15", "H1", "H4", "D1"],
            "direct_reference_candles": "DIRECT route; direct EURUSD ticks; reference-only until independently validated",
            "source": "BiQuote public SignalR bid/ask stream plus recent tick-history seed",
            "source_independence": "not verified by route diversity",
            "forecast_integration": "not a standalone model; certified H4/D1 OHLC market-data fallback only",
            "trading_enabled": False,
        },
    }


@router.get("/v6/synthetic-fx/live")
def synthetic_fx_live(
    x_v6_synthetic_key: str | None = Header(None),
):
    """Expose fresh quote-level pip and currency-strength diagnostics to the app."""
    _assert_synthetic_research_access(x_v6_synthetic_key)
    from .synthetic_capture import get_capture_service
    try:
        return get_capture_service().live_market_snapshot()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"live_currency_snapshot_unavailable:{type(exc).__name__}",
        ) from exc


@router.get("/v6/synthetic-fx/candles")
def synthetic_fx_candles(
    route: str = Query("GBP"),
    timeframe: str = Query("M15"),
    limit: int = Query(500, ge=1, le=2000),
    model_eligible_only: bool = Query(False),
    x_v6_synthetic_key: str | None = Header(None),
):
    _assert_synthetic_research_access(x_v6_synthetic_key)
    selected_route = _validated_route(route)
    tf = timeframe.strip().upper()
    if tf not in {"M15", "H1", "H4", "D1"}:
        raise HTTPException(status_code=400, detail="Use M15, H1, H4 or D1.")
    try:
        rows = load_synthetic_candles(
            selected_route, tf, limit=limit,
            model_eligible_only=model_eligible_only,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"synthetic_archive_unavailable:{type(exc).__name__}",
        ) from exc
    return {
        "status": "available" if rows else "warming",
        "route": selected_route,
        "timeframe": tf,
        "observations_returned": min(len(rows), limit),
        "total_loaded_from_recent_snapshots": len(rows),
        "model_eligible_only": model_eligible_only,
        "candles": rows[-limit:],
        "price_semantics": (
            "direct_biquote_eurusd_bid_ask_tick_mid_ohlc_not_transaction_volume"
            if selected_route == "DIRECT"
            else "synthetic_quote_mid_ohlc_not_transaction_volume"
        ),
        "source_independence_status": (
            "unknown_biquote_upstream_lineage"
            if selected_route == "DIRECT"
            else "not_verified_by_route_diversity"
        ),
        "forecast_feature_eligible_observations": sum(
            row.get("forecast_feature_eligible") is True for row in rows
        ),
        "session_boundary": (
            "UTC calendar day; not verified against every broker's New York-close D1 candle"
            if tf == "D1" else "UTC-aligned fixed interval subject to quote-coverage certification"
        ),
        "trading_enabled": False,
    }


@router.get("/v6/synthetic-fx/chart-analysis")
def synthetic_fx_chart_analysis(
    route: str = Query("GBP"),
    timeframe: str = Query("H1"),
    limit: int = Query(5000, ge=1, le=5000),
    provider: str = "currency_derived",
    history_mode: str = "biquote",
    x_v6_synthetic_key: str | None = Header(None),
):
    """Return chart candles from exactly one user-selected V6 source."""
    _assert_synthetic_research_access(x_v6_synthetic_key)
    selected_provider = provider.strip().lower()
    tf = timeframe.strip().upper()
    supported = {
        "currency_derived": {"M15", "H1", "H4", "D1"},
        "twelve_data": {"M15", "H1", "H4", "D1"},
        "dukascopy": {"M15", "H1", "H4", "D1"},
    }
    if selected_provider not in supported:
        raise HTTPException(status_code=400, detail="provider must be currency_derived, twelve_data or dukascopy")
    if tf not in supported[selected_provider]:
        raise HTTPException(
            status_code=400,
            detail=f"{selected_provider} chart supports {', '.join(sorted(supported[selected_provider]))}",
        )

    retrieved_at = datetime.now(timezone.utc).isoformat()
    completed_candles: list[dict] = []
    quality: dict = {}
    source_semantics: dict = {}
    provider_name = ""
    provider_family = ""
    provider_instrument = "EUR/USD"
    instrument_type = "EUR/USD completed OHLC"
    source_fetched_at = None
    cache_status = None
    cache_age = None
    selected_route = None
    formula = None

    if selected_provider == "currency_derived":
        selected_route = route.strip().upper()
        history_mode = str(history_mode or "biquote").strip().lower()
        route_formulas = {
            "GBP": "EUR/GBP × GBP/USD",
            "JPY": "EUR/JPY ÷ USD/JPY",
            "CHF": "EUR/CHF ÷ USD/CHF",
        }
        if selected_route not in route_formulas:
            raise HTTPException(status_code=400, detail="Currency-derived routes are GBP, JPY or CHF.")
        if history_mode not in {"biquote", "component_history"}:
            raise HTTPException(
                status_code=400,
                detail="currency_derived history_mode must be biquote or component_history",
            )
        formula = route_formulas[selected_route]
        quality = {
            "requested_candle_count": limit,
            "completed_candle_count": 0,
            "model_eligible_candle_count": 0,
            "forecast_feature_eligible_candle_count": 0,
            "history_completeness": "warming",
        }

        if history_mode == "biquote":
            # This is the live-compatible series: only synchronized component
            # BiQuote bid/ask observations are admitted to this archive.
            # A short archive stays short; it is never replaced by Dukascopy.
            try:
                archived_rows = load_synthetic_candles(
                    selected_route,
                    tf,
                    limit=limit,
                    model_eligible_only=False,
                    series_kind="biquote",
                )
            except Exception as exc:
                archived_rows = []
                quality["archive_error"] = type(exc).__name__
            completed_candles = [
                {
                    **row,
                    "is_complete": True,
                    "is_forming": False,
                }
                for row in archived_rows
                if row.get("complete") is True
            ][-limit:]
            provider_name = "Currency-derived cross-rate (BiQuote synchronized components)"
            provider_family = "currency_derived_biquote"
            provider_instrument = f"EUR/USD via {selected_route}"
            instrument_type = "synthetic cross-rate midpoint OHLC with parallel bid/ask OHLC"
            source_provider = "BiQuote component bid/ask observations"
            source_independence_status = "shared_biquote_upstream_across_gbp_jpy_chf_routes"
            source_semantics = {
                "price": (
                    f"EUR/USD cross-rate reconstructed from synchronized BiQuote component bid/ask "
                    f"quotes using {formula}; the plotted OHLC is the synthetic midpoint path."
                ),
                "route": selected_route,
                "route_formula": formula,
                "component_source": "BiQuote component-pair bid/ask quote observations captured by the V6 synthetic FX engine.",
                "price_basis": "biquote_component_cross_mid_with_bid_ask_ohlc",
                "high_low_semantics": "Observed synchronized synthetic cross-quote path; not derived by combining component candle extrema.",
                "bid_ask_semantics": "Parallel synthetic cross BID and ASK OHLC are preserved from the same synchronized component observations; they are synthetic cross quotes, not a direct broker EUR/USD quote.",
                "volume": "No consolidated spot-FX traded volume is available.",
                "source_independence": "GBP, JPY and CHF routes use the same BiQuote upstream; route agreement is not independent confirmation.",
                "live_compatibility": "Compatible with live BiQuote synthetic route quotes for this route and price basis only.",
                "forecast_eligibility": "Use only rows explicitly certified model_eligible and forecast_feature_eligible by the archive.",
            }
            model_count = sum(row.get("model_eligible") is True for row in completed_candles)
            feature_count = sum(row.get("forecast_feature_eligible") is True for row in completed_candles)
            quality.update({
                "archived_candle_count": len(archived_rows),
                "completed_candle_count": len(completed_candles),
                "incomplete_candles_excluded": len(archived_rows) - len(completed_candles),
                "model_eligible_candle_count": model_count,
                "forecast_feature_eligible_candle_count": feature_count,
                "history_depth_source": "biquote_component_quote_archive",
                "history_completeness": (
                    "requested_depth_returned" if len(completed_candles) >= limit
                    else "partial_biquote_archive"
                ),
                "archive_snapshot_ids": sorted({
                    str(row.get("archive_snapshot_id"))
                    for row in completed_candles
                    if row.get("archive_snapshot_id")
                }),
            })
            source_fetched_at = None
            cache_status = "immutable_biquote_candle_archive"
            cache_age = None

        else:
            # This is a different, explicitly selected historical construction:
            # each component leg is fetched from Dukascopy as BID OHLC and then
            # converted into a conservative cross-rate envelope. It is stored
            # under a different immutable series ID from the BiQuote tick-built
            # candles. It has no synchronized bid/ask or live-tick compatibility.
            component_archive_error = None
            try:
                from .dukascopy_data import fetch_currency_derived_candles

                raw = fetch_currency_derived_candles(
                    selected_route,
                    tf,
                    limit=limit,
                )
                records = _direct_candle_records(raw)
                completed_candles = []
                for record in records[-limit:]:
                    completed_candles.append({
                        **record,
                        "is_complete": True,
                        "is_forming": False,
                        "complete": True,
                        "model_eligible": False,
                        "forecast_feature_eligible": False,
                        "price_semantics": "dukascopy_component_bid_ohlc_derived_envelope",
                        "source_independence_status": "shared_dukascopy_upstream_not_independent",
                        "history_quality": "historical_component_ohlc_reference_only",
                    })
                source_fetched_at = raw.attrs.get("source_fetched_at_utc")
                cache_status = raw.attrs.get("cache_status", "unknown")
                cache_age = raw.attrs.get("cache_age_seconds")
                try:
                    persistence = persist_synthetic_candles(
                        selected_route,
                        tf,
                        completed_candles,
                        provider="dukascopy_component_cross_history_v1",
                        series_kind="component_history",
                    ) if completed_candles else {"status": "empty", "snapshot_id": None}
                except Exception as persist_exc:
                    # A successful component-history fetch remains displayable
                    # if the immutable archive is temporarily unavailable.
                    persistence = {
                        "status": "not_confirmed",
                        "snapshot_id": None,
                        "error": type(persist_exc).__name__,
                    }
                quality.update({
                    "completed_candle_count": len(completed_candles),
                    "component_candle_counts": raw.attrs.get("component_candle_counts"),
                    "matched_component_candle_count": raw.attrs.get("matched_component_candle_count"),
                    "lookback_days": raw.attrs.get("lookback_days"),
                    "history_depth_source": "separate_dukascopy_component_bid_ohlc_archive",
                    "history_completeness": raw.attrs.get("history_completeness", "provider_response"),
                    "model_eligible_candle_count": 0,
                    "forecast_feature_eligible_candle_count": 0,
                    "forecast_eligible": False,
                    "archive_snapshot_id": persistence.get("snapshot_id"),
                    "archive_status": persistence.get("status"),
                    "archive_error": persistence.get("error"),
                })
            except Exception as exc:
                component_archive_error = type(exc).__name__
                # A previous component-history snapshot may be served only for
                # this same explicitly selected mode. It is never substituted
                # with BiQuote or direct EUR/USD Dukascopy candles.
                try:
                    archived_rows = load_synthetic_candles(
                        selected_route,
                        tf,
                        limit=limit,
                        model_eligible_only=False,
                        series_kind="component_history",
                    )
                except Exception:
                    archived_rows = []
                completed_candles = [
                    {
                        **row,
                        "is_complete": True,
                        "is_forming": False,
                    }
                    for row in archived_rows
                    if row.get("complete") is True
                ][-limit:]
                if not completed_candles:
                    raise HTTPException(
                        status_code=503,
                        detail=f"currency_derived_component_history_unavailable:{component_archive_error}",
                    ) from exc
                quality.update({
                    "completed_candle_count": len(completed_candles),
                    "history_depth_source": "same_mode_component_history_archive",
                    "history_completeness": "previous_component_history_snapshot",
                    "model_eligible_candle_count": 0,
                    "forecast_feature_eligible_candle_count": 0,
                    "forecast_eligible": False,
                    "source_fetch_error": component_archive_error,
                    "archive_snapshot_ids": sorted({
                        str(row.get("archive_snapshot_id"))
                        for row in completed_candles
                        if row.get("archive_snapshot_id")
                    }),
                })
                source_fetched_at = None
                cache_status = "same_mode_component_archive"
                cache_age = None

            provider_name = "Currency-derived historical cross (Dukascopy component BID OHLC)"
            provider_family = "currency_derived_dukascopy_components"
            provider_instrument = f"EUR/USD via {selected_route}"
            instrument_type = "historical component-derived EUR/USD BID OHLC envelope"
            source_provider = "Dukascopy component-pair BID OHLC (explicitly selected cross reconstruction)"
            source_independence_status = "shared_dukascopy_upstream_not_independent_from_direct_dukascopy"
            source_semantics = {
                "price": (
                    f"Historical EUR/USD cross-rate reconstructed from aligned Dukascopy component BID OHLC bars: {formula}. "
                    "This is not the native Dukascopy EUR/USD candle series."
                ),
                "route": selected_route,
                "route_formula": formula,
                "component_source": "Dukascopy historical BID OHLC component pairs.",
                "price_basis": "dukascopy_component_bid_ohlc_derived_envelope_not_tick_midpoint",
                "high_low_semantics": "Conservative component-bar envelope; not synchronized tick-level cross extrema.",
                "bid_ask_semantics": "Component BID OHLC only. No ASK history is inferred or fabricated.",
                "volume": "No consolidated spot-FX traded volume is available.",
                "source_independence": "This derived route shares the Dukascopy component feed with direct Dukascopy; it is not an independent provider confirmation.",
                "live_compatibility": "Not compatible with BiQuote live quotes. Live candle updates are disabled for this history mode.",
                "forecast_eligibility": "Historical chart/reference data only; zero model-eligible observations.",
            }
            quality["requested_candle_count"] = limit
            quality.setdefault("completed_candle_count", len(completed_candles))
            quality.setdefault("history_completeness", "provider_response")

        quality["requested_candle_count"] = limit
        quality.setdefault("completed_candle_count", len(completed_candles))
        quality.setdefault("model_eligible_candle_count", 0)
        quality.setdefault("forecast_feature_eligible_candle_count", 0)
        quality.setdefault("history_completeness", (
            "requested_depth_returned" if len(completed_candles) >= limit else "partial"
        ))
        if not completed_candles:
            # A valid empty response is warming, not a silent provider switch.
            quality["history_completeness"] = "warming"

    else:
        try:
            if selected_provider == "twelve_data":
                from .twelvedata import fetch_candles as fetch_twelve_data_candles
                source_tf = "H1" if tf == "H4" else tf
                outputsize = min(5000, limit * (4 if tf == "H4" else 1) + 8)
                raw = fetch_twelve_data_candles(
                    source_tf, outputsize=outputsize, allow_stale=False,
                )
                if tf == "H4":
                    from .data_quality import resample_completed
                    raw = resample_completed(raw, "H1", "H4", now=pd.Timestamp.now(tz="UTC"))
                provider_name = "Twelve Data"
                provider_family = "twelve_data"
                source_semantics = {
                    "price": "Provider-supplied EUR/USD OHLC candles from Twelve Data.",
                    "price_basis": "provider OHLC; not executable broker bid/ask",
                    "volume": "Spot FX traded volume is not supplied; any activity field is not centralized traded volume.",
                    "session_boundary": "Provider candle boundaries; provider-defined daily session convention.",
                }
            else:
                from .dukascopy_data import fetch_historical_candles
                raw = fetch_historical_candles(tf, limit=limit)
                provider_name = "Dukascopy"
                provider_family = "dukascopy"
                source_semantics = {
                    "price": "Provider-supplied EUR/USD historical BID OHLC candles from Dukascopy.",
                    "price_basis": "dukascopy_bid_ohlc_not_midpoint_or_executable_ask",
                    "volume": "Provider activity is not treated as consolidated spot-FX traded volume.",
                    "history": "Deep historical OHLC retrieval sized to the requested chart candle count.",
                }
            source_fetched_at = raw.attrs.get("source_fetched_at_utc") or raw.attrs.get("retrieved_at_utc")
            cache_status = raw.attrs.get("cache_status", "unknown")
            cache_age = raw.attrs.get("cache_age_seconds")
            records = _direct_candle_records(raw)
            for record in records:
                record["is_complete"] = True
                record["is_forming"] = False
                if selected_provider == "dukascopy":
                    record["price_side"] = "bid"
            completed_candles = records[-limit:]
            quality = {
                "completed_candle_count": len(completed_candles),
                "requested_candle_count": limit,
                "source_timeframe": tf,
                "cache_status": cache_status,
                "cache_age_seconds": cache_age,
                "history_completeness": raw.attrs.get("history_completeness", "provider_response"),
                "lookback_days": raw.attrs.get("lookback_days"),
                "traded_volume_available": raw.attrs.get("traded_volume_available", False),
                "price_side": "bid" if selected_provider == "dukascopy" else None,
            }
            source_provider = provider_name
            source_independence_status = "provider_specific_not_compared"
        except Exception as exc:
            logger_name = type(exc).__name__
            raise HTTPException(
                status_code=503,
                detail=f"{selected_provider}_chart_data_unavailable:{logger_name}:{' '.join(str(exc).split())[:180]}",
            ) from exc

    latest = completed_candles[-1] if completed_candles else None
    payload = {
        "status": "available" if completed_candles else "warming",
        "provider": provider_name,
        "provider_family": provider_family,
        "provider_instrument": provider_instrument,
        "instrument_type": instrument_type,
        "timeframe": tf,
        "candles": completed_candles,
        "candle_count": len(completed_candles),
        "completed_candle_count": len(completed_candles),
        "latest_candle": latest,
        "latest_completed_candle": latest,
        "latest_candle_time": latest.get("time") if latest else None,
        "oldest_candle_time": completed_candles[0].get("time") if completed_candles else None,
        "forming_candle": None,
        "latest_candle_is_forming": False,
        "retrieved_at_utc": retrieved_at,
        "source_fetched_at_utc": source_fetched_at,
        "source_cache_status": cache_status or ("immutable_archive_snapshot" if provider_family == "currency_derived_cross_rate" else "unknown"),
        "source_cache_age_seconds": cache_age,
        "source_semantics": source_semantics,
        "quality": quality,
        "trading_enabled": False,
    }
    from .chart_analysis import analyse_chart_candles
    result = analyse_chart_candles(payload)
    result.update({
        "provider": provider_name,
        "provider_family": provider_family,
        "provider_selection": selected_provider,
        "history_mode": history_mode if selected_provider == "currency_derived" else None,
        "route": selected_route,
        "route_formula": formula,
        "latest_candle_time": latest.get("time") if latest else None,
        "oldest_candle_time": completed_candles[0].get("time") if completed_candles else None,
        "source_provider": source_provider,
        "source_independence_status": source_independence_status,
        "price_basis": source_semantics.get("price_basis"),
        "archived_candle_count": quality.get("archived_candle_count", len(completed_candles)),
        "model_eligible_candle_count": quality.get("model_eligible_candle_count", 0),
        "trading_enabled": False,
        "execution_mode": "disabled",
    })
    result.setdefault("data", {}).update({
        "provider": provider_name,
        "provider_family": provider_family,
        "provider_selection": selected_provider,
        "history_mode": history_mode if selected_provider == "currency_derived" else None,
        "route": selected_route,
        "route_formula": formula,
        "source_provider": source_provider,
        "source_independence_status": source_independence_status,
        "price_basis": source_semantics.get("price_basis"),
    })

    # The likely range is a server-owned immutable forecast vintage. Its
    # database key keeps providers, synthetic routes, and history constructions
    # isolated even when their timestamps happen to match.
    try:
        from .chart_range import journal_and_score

        range_route = selected_route or "DIRECT"
        range_mode = history_mode if selected_provider == "currency_derived" else "native"
        result["chart_range_forecast"] = journal_and_score(
            completed_candles,
            provider=selected_provider,
            route=range_route,
            history_mode=range_mode,
            timeframe=tf,
        )
    except Exception as range_exc:
        # A track-record store outage should remain visible, but must not make
        # otherwise valid chart history unavailable.
        result["chart_range_forecast"] = {
            "status": "journal_unavailable",
            "reason": type(range_exc).__name__,
            "points": [],
            "record_immutable": True,
            "trading_enabled": False,
        }
    return result


@router.get("/v6/synthetic-fx/compare")
def synthetic_fx_compare(
    route: str = Query("GBP"),
    timeframe: str = Query("M15"),
    limit: int = Query(1000, ge=1, le=2000),
    x_v6_synthetic_key: str | None = Header(None),
):
    _assert_synthetic_research_access(x_v6_synthetic_key)
    selected_route = _validated_route(route)
    tf = _validated_timeframe(timeframe)
    try:
        direct_frame, direct_metadata = fetch_timeframe(tf, minimum_candles=100)
        synthetic_rows = load_synthetic_candles(
            selected_route, tf, limit=limit, model_eligible_only=False
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"synthetic_comparison_data_unavailable:{type(exc).__name__}",
        ) from exc
    direct_rows = _direct_candle_records(direct_frame)[-limit:]
    synthetic_rows = synthetic_rows[-limit:]
    comparison = compare_candle_series(synthetic_rows, direct_rows)
    eligible = sum(row.get("model_eligible") is True for row in synthetic_rows)
    return {
        "status": comparison["status"] if synthetic_rows and direct_rows else "warming",
        "route": selected_route,
        "timeframe": tf,
        "synthetic_provider": (
            "BiQuote direct EUR/USD bid/ask tick midpoint reconstruction"
            if selected_route == "DIRECT"
            else "BiQuote component-pair cross reconstruction"
        ),
        "direct_provider": direct_metadata.get("source") or direct_metadata.get("provider") or "direct_market_data_adapter",
        "synthetic_observations": len(synthetic_rows),
        "direct_observations": len(direct_rows),
        "synthetic_price_semantics": (
            "direct_biquote_eurusd_bid_ask_tick_mid_ohlc"
            if selected_route == "DIRECT"
            else "synthetic_cross_rate_mid_ohlc"
        ),
        "synthetic_model_eligible_observations": eligible,
        "comparison": comparison,
        "interpretation": (
            "Exact timestamp comparison only. Disagreement measures feed/path differences; "
            "it does not by itself identify which series is the true market price."
        ),
        "source_independence_status": "not_verified_by_route_diversity",
        "trading_enabled": False,
    }


@router.get("/v6/synthetic-fx/challenger")
def synthetic_fx_challenger(
    timeframe: str = Query("M15"),
    horizon_bars: int = Query(4, ge=1, le=240),
    direct_limit: int = Query(2000, ge=300, le=5000),
    x_v6_synthetic_key: str | None = Header(None),
):
    _assert_synthetic_research_access(x_v6_synthetic_key)
    tf = _validated_timeframe(timeframe)
    try:
        direct_frame, direct_metadata = fetch_timeframe(
            tf, minimum_candles=min(300, direct_limit)
        )
        if direct_frame is not None and not direct_frame.empty:
            direct_frame = direct_frame.tail(direct_limit)
        route_rows = {
            route: load_synthetic_candles(
                route, tf, limit=min(2000, direct_limit), model_eligible_only=True
            )
            for route in ("GBP", "JPY", "CHF")
        }
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"synthetic_challenger_data_unavailable:{type(exc).__name__}",
        ) from exc
    try:
        with HEAVY.reserve("synthetic-fx-probability-challenger", 55.0):
            result = fit_synthetic_challenger(
                direct_frame,
                route_rows,
                horizon_bars=horizon_bars,
                timeframe=tf,
            )
    except HeavyGateRejected as exc:
        raise HTTPException(
            status_code=503,
            detail="synthetic_challenger_deferred_by_memory_gate",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"synthetic_challenger_failed:{type(exc).__name__}",
        ) from exc
    result["direct_target_provider"] = (
        direct_metadata.get("source") or direct_metadata.get("provider") or "direct_market_data_adapter"
    )
    result["route_model_eligible_counts"] = {
        route: sum(row.get("model_eligible") is True for row in rows)
        for route, rows in route_rows.items()
    }
    result["main_forecast_modified"] = False
    result["promotion_authorized"] = False
    result["trading_enabled"] = False
    return result
