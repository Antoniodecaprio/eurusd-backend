"""Dukascopy historical EUR/USD midpoint candles aggregated from bid/ask ticks.

The source provides historical bid/ask ticks. We form each midpoint observation
at the same tick timestamp, then aggregate the midpoint path into M15/H1 OHLC.
This avoids the invalid shortcut of averaging BID and ASK candle highs/lows,
whose extrema need not have occurred at the same instant.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite
from threading import Lock
from time import monotonic
from typing import Any

import pandas as pd

_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_CACHE_LOCK = Lock()
_CACHE_TTL = {"M15": 300.0, "H1": 900.0}
_LOOKBACK_DAYS = {"M15": 7, "H1": 7}
_RULES = {"M15": "15min", "H1": "1h"}
_INTERVALS = {"M15": pd.Timedelta(minutes=15), "H1": pd.Timedelta(hours=1)}


class DukascopyError(RuntimeError):
    """Dukascopy historical retrieval failed or returned invalid data."""


def _field(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _is_http_403(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    message = str(exc).lower()
    return status == 403 or "403 client error" in message or "http 403" in message


def _duka_session(duka: Any) -> Any:
    """Apply the chart Origin/Referer headers on every prepared HTTP request."""
    session = duka.create_session(retries=1)
    original_send = session.send

    def send_with_chart_headers(request: Any, **kwargs: Any) -> Any:
        request.headers.update({
            "Origin": "https://chart.dukascopy.com",
            "Referer": "https://chart.dukascopy.com",
        })
        kwargs.setdefault("timeout", (2.0, 5.0))
        return original_send(request, **kwargs)

    session.send = send_with_chart_headers
    return session


def _fetch_tick_chunk(
    duka: Any,
    instrument: Any,
    start: datetime,
    end: datetime,
) -> tuple[list[Any], int]:
    """Fetch one bounded day of ticks; try the second documented feed version on 403."""
    last_error: Exception | None = None
    for version in (2, 1):
        try:
            ticks = duka.fetch_ticks(
                instrument=instrument,
                start=start,
                end=end,
                version=version,
                create_session=lambda: _duka_session(duka),
            )
            return list(ticks), version
        except Exception as exc:
            last_error = exc
            if not _is_http_403(exc):
                break
    if last_error is not None:
        raise last_error
    raise DukascopyError("Dukascopy returned no tick result")


def _ticks_to_frame(ticks: list[Any]) -> pd.DataFrame:
    rows = []
    for item in ticks:
        timestamp = _field(item, "timestamp")
        if timestamp is None:
            continue
        try:
            bid = float(_field(item, "bid"))
            ask = float(_field(item, "ask"))
            if not (isfinite(bid) and isfinite(ask) and 0 < bid <= ask):
                continue
            stamp = pd.to_datetime(timestamp, utc=True, errors="raise")
            rows.append({
                "time": stamp,
                "mid": (bid + ask) / 2.0,
                "spread": ask - bid,
            })
        except (TypeError, ValueError, OverflowError):
            continue
    if not rows:
        return pd.DataFrame(columns=["mid", "spread"], index=pd.DatetimeIndex([], tz="UTC"))
    frame = pd.DataFrame(rows).set_index("time").sort_index(kind="stable")
    frame = frame.loc[~frame.reset_index().duplicated(
        subset=["time", "mid", "spread"], keep="last"
    ).to_numpy()]
    return frame


def _aggregate_midpoint_ticks(
    ticks: list[Any],
    timeframe: str,
    *,
    now: datetime,
) -> pd.DataFrame:
    """Aggregate actual same-timestamp midpoint ticks into closed OHLC buckets."""
    frame = _ticks_to_frame(ticks)
    if frame.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "MedianSpread", "QuoteUpdates"])
    rule = _RULES[timeframe]
    grouped = frame["mid"].resample(rule, label="left", closed="left").ohlc()
    spread = frame["spread"].resample(rule, label="left", closed="left").median()
    count = frame["mid"].resample(rule, label="left", closed="left").count()
    grouped["MedianSpread"] = spread
    grouped["QuoteUpdates"] = count.astype("int64")
    complete_before = pd.Timestamp(now).tz_convert("UTC") if pd.Timestamp(now).tzinfo else pd.Timestamp(now, tz="UTC")
    grouped = grouped.loc[grouped.index + _INTERVALS[timeframe] <= complete_before]
    grouped = grouped.dropna(subset=["open", "high", "low", "close"])
    grouped = grouped.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close"
    })
    if grouped.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "MedianSpread", "QuoteUpdates"])
    envelope = (
        (grouped["High"] >= grouped[["Open", "Close", "Low"]].max(axis=1))
        & (grouped["Low"] <= grouped[["Open", "Close", "High"]].min(axis=1))
    )
    return grouped.loc[envelope].copy()


def fetch_candles(timeframe: str) -> pd.DataFrame:
    """Fetch recent completed midpoint candles from bounded UTC-day tick chunks."""
    tf = str(timeframe).strip().upper()
    if tf not in _RULES:
        raise ValueError(f"Unsupported Dukascopy timeframe: {timeframe}")
    now = datetime.now(timezone.utc)
    now_mono = monotonic()
    with _CACHE_LOCK:
        cached = _CACHE.get(tf)
        if cached and now_mono - cached[0] < _CACHE_TTL[tf]:
            result = cached[1].copy(deep=True)
            result.attrs = dict(cached[1].attrs)
            result.attrs["cache_status"] = "hit"
            result.attrs["cache_age_seconds"] = round(now_mono - cached[0], 2)
            return result

    try:
        import dukascopy_python as duka
        from dukascopy_python.instruments import I_EUR_USD

        end = now
        start = (now - timedelta(days=_LOOKBACK_DAYS[tf])).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        daily_frames: list[pd.DataFrame] = []
        errors: list[str] = []
        empty_chunk_dates: list[str] = []
        versions: set[int] = set()
        tick_count = 0
        chunks_requested = 0
        # Bound one provider-evidence call independently of the outer request
        # deadline; a timed-out worker must not continue fetching the full
        # lookback for tens of seconds in the background.
        fetch_deadline = monotonic() + 20.0
        current = start
        while current < end:
            if monotonic() >= fetch_deadline:
                errors.append("provider_fetch_deadline_reached")
                break
            # UTC-midnight boundaries ensure timeframe buckets never straddle
            # adjacent chunks; each day's ticks can be released after OHLC aggregation.
            next_midnight = current.replace(
                hour=0, minute=0, second=0, microsecond=0
            ) + timedelta(days=1)
            chunk_end = min(next_midnight, end)
            chunks_requested += 1
            try:
                ticks, version = _fetch_tick_chunk(
                    duka, I_EUR_USD, current, chunk_end
                )
                versions.add(version)
                tick_count += len(ticks)
                if ticks:
                    daily = _aggregate_midpoint_ticks(
                        ticks, tf, now=chunk_end
                    )
                    if not daily.empty:
                        daily_frames.append(daily)
                    else:
                        empty_chunk_dates.append(current.date().isoformat())
                else:
                    empty_chunk_dates.append(current.date().isoformat())
                # Drop references to each raw tick batch before requesting the next day.
                del ticks
            except Exception as exc:
                errors.append(
                    f"{current.date()}:{type(exc).__name__}:{' '.join(str(exc).split())[:120]}"
                )
                if _is_http_403(exc):
                    break
            current = chunk_end

        if daily_frames:
            frame = pd.concat(daily_frames).sort_index()
            frame = frame.loc[~frame.index.duplicated(keep="last")]
        else:
            frame = pd.DataFrame(columns=[
                "Open", "High", "Low", "Close", "MedianSpread", "QuoteUpdates"
            ])
        if frame.empty:
            detail = "; ".join(errors[:3]) or "no valid timestamped bid/ask ticks"
            raise DukascopyError(
                f"Dukascopy {tf} returned no completed midpoint candles: {detail}"
            )

        frame.attrs.update({
            "source": "Dukascopy historical bid/ask ticks",
            "provider_family": "dukascopy",
            "symbol": "EUR/USD",
            "price_component": "midpoint_from_same_timestamp_bid_ask_ticks",
            "bid_ask_available": True,
            "spread_measure": "median ask_minus_bid from tick observations per candle",
            "historical_only": True,
            "realtime_stream": False,
            "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
            "provider_timeframe": tf,
            "lookback_days": _LOOKBACK_DAYS[tf],
            "tick_count": tick_count,
            "matched_completed_midpoint_candles": int(len(frame)),
            "daily_chunks_requested": chunks_requested,
            "empty_chunk_dates": empty_chunk_dates,
            "data_feed_versions_used": sorted(versions),
            "partial_day_chunk_failures": errors,
            "history_completeness": "partial" if errors else "complete_for_requested_lookback",
            "activity_measure_column": "QuoteUpdates",
            "activity_measure_semantics": "historical_quote_update_count",
            "activity_measure_definition": "Number of Dukascopy bid/ask tick observations in each candle; not traded volume.",
            "traded_volume_available": False,
            "centralized_traded_volume_available": False,
        })
    except DukascopyError:
        raise
    except Exception as exc:
        raise DukascopyError(
            f"Dukascopy {tf} tick retrieval failed: {type(exc).__name__}: {' '.join(str(exc).split())[:180]}"
        ) from exc

    with _CACHE_LOCK:
        _CACHE[tf] = (monotonic(), frame.copy(deep=True))
    return frame

def reset_cache_for_tests() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


# Deep chart history uses Dukascopy's native historical OHLC endpoint. This is
# intentionally separate from the short-window tick-midpoint adapter above:
# provider BID candles retain their exact OHLC semantics and are not relabelled
# as synchronized midpoint ticks.
_HISTORY_CACHE: dict[tuple[str, str, int], tuple[float, pd.DataFrame]] = {}
_HISTORY_CACHE_LOCK = Lock()
_HISTORY_CACHE_TTL = 600.0
_TIME_UNIT_NAMES = {"M15": ("MINUTE", 15), "H1": ("HOUR", 1), "H4": ("HOUR", 4), "D1": ("DAY", 1)}
_HISTORY_INTERVALS = {"M15": pd.Timedelta(minutes=15), "H1": pd.Timedelta(hours=1), "H4": pd.Timedelta(hours=4), "D1": pd.Timedelta(days=1)}


def _resolve_native_instrument(instrument: str) -> tuple[Any, bool]:
    """Resolve a human pair to the package's canonical instrument identifier."""
    pair = str(instrument).strip().upper().replace("-", "/")
    provider_code = pair.replace("/", "-")
    constant_name = "I_" + pair.replace("/", "_")
    try:
        import importlib
        instruments = importlib.import_module("dukascopy_python.instruments")
        constant = getattr(instruments, constant_name, None)
        if constant is not None:
            return constant, True
        catalogue = getattr(instruments, "INSTRUMENT_CODE_TO_DATA", {})
        if isinstance(catalogue, dict):
            for code, metadata in catalogue.items():
                if not isinstance(metadata, dict):
                    continue
                name = str(metadata.get("name", "")).upper()
                normalized_code = str(metadata.get("code", "")).upper()
                if name == pair or normalized_code == provider_code:
                    return code, True
    except Exception:
        pass
    # The provider code is EUR-USD. Validate only when the package catalogue
    # exposes a matching canonical instrument key.
    return provider_code, False

def _fetch_native_bid_candles(
    duka: Any,
    instrument: str,
    timeframe: str,
    *,
    limit: int,
    start: datetime,
    end: datetime,
) -> pd.DataFrame:
    unit_name, interval = _TIME_UNIT_NAMES[timeframe]
    time_unit = getattr(duka.TimeUnit, unit_name)
    instrument_value, validate_instrument = _resolve_native_instrument(instrument)
    candles = duka.fetch_candles(
        instrument=instrument_value,
        interval=interval,
        time_unit=time_unit,
        offer_side=duka.OfferSide.BID,
        start=start,
        end=end,
        version=1,
        validate_instrument_name=validate_instrument,
        create_session=lambda: _duka_session(duka),
    )
    rows = []
    for item in candles:
        stamp = _field(item, "timestamp")
        try:
            timestamp = pd.to_datetime(stamp, utc=True, errors="raise")
            values = {
                name: float(_field(item, name))
                for name in ("open", "high", "low", "close")
            }
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(isfinite(value) and value > 0 for value in values.values()):
            continue
        if values["high"] < max(values["open"], values["close"], values["low"]):
            continue
        if values["low"] > min(values["open"], values["close"], values["high"]):
            continue
        rows.append({"time": timestamp, **values})
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"],
                            index=pd.DatetimeIndex([], tz="UTC"))
    frame = pd.DataFrame(rows).set_index("time").sort_index()
    frame = frame.loc[~frame.index.duplicated(keep="last")]
    interval_delta = _HISTORY_INTERVALS[timeframe]
    # Never expose the current unfinished provider candle as completed history.
    frame = frame.loc[frame.index + interval_delta <= pd.Timestamp(end)]
    frame = frame.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close"
    })
    return frame.tail(limit)


def _history_window(timeframe: str, limit: int, now: datetime) -> tuple[datetime, datetime]:
    interval_minutes = {"M15": 15, "H1": 60, "H4": 240, "D1": 1440}[timeframe]
    # FX is a five-day market. Add a 45% calendar allowance for weekends,
    # holidays and provider gaps, plus a small boundary buffer.
    calendar_days = max(14, int((limit * interval_minutes / 1440.0) * 1.45) + 7)
    calendar_days = min(calendar_days, 8000)
    end = now
    start = (end - timedelta(days=calendar_days)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return start, end


def fetch_historical_candles(timeframe: str, *, limit: int = 5000) -> pd.DataFrame:
    """Fetch deep Dukascopy BID OHLC history sized to the requested candle count."""
    tf = str(timeframe).strip().upper()
    if tf not in _TIME_UNIT_NAMES:
        raise ValueError(f"Unsupported Dukascopy timeframe: {timeframe}")
    requested = max(1, min(int(limit), 5000))
    key = ("EUR/USD", tf, requested)
    now_mono = monotonic()
    with _HISTORY_CACHE_LOCK:
        cached = _HISTORY_CACHE.get(key)
        if cached and now_mono - cached[0] < _HISTORY_CACHE_TTL:
            result = cached[1].copy(deep=True)
            result.attrs = dict(cached[1].attrs)
            result.attrs["cache_status"] = "hit"
            result.attrs["cache_age_seconds"] = round(now_mono - cached[0], 2)
            return result

    try:
        import dukascopy_python as duka
        now = datetime.now(timezone.utc)
        start, end = _history_window(tf, requested, now)
        frame = _fetch_native_bid_candles(
            duka, "EUR/USD", tf, limit=requested, start=start, end=end,
        )
        if frame.empty:
            raise DukascopyError("Dukascopy native BID OHLC returned no completed candles")
        frame.attrs.update({
            "source": "Dukascopy native historical BID OHLC",
            "provider_family": "dukascopy",
            "symbol": "EUR/USD",
            "price_component": "provider_bid_ohlc",
            "price_basis": "dukascopy_bid_ohlc_not_midpoint_or_executable_ask",
            "historical_only": True,
            "realtime_stream": False,
            "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
            "provider_timeframe": tf,
            "requested_candle_count": requested,
            "returned_candle_count": int(len(frame)),
            "lookback_days": int((end - start).total_seconds() / 86400),
            "history_completeness": (
                "requested_depth_returned" if len(frame) >= requested
                else "provider_history_shorter_than_requested_depth"
            ),
            "traded_volume_available": False,
            "activity_measure_semantics": "not_requested",
        })
    except DukascopyError:
        raise
    except Exception as exc:
        raise DukascopyError(
            f"Dukascopy native OHLC retrieval failed: {type(exc).__name__}: {' '.join(str(exc).split())[:180]}"
        ) from exc

    with _HISTORY_CACHE_LOCK:
        _HISTORY_CACHE[key] = (monotonic(), frame.copy(deep=True))
    return frame


def fetch_currency_derived_candles(
    route: str,
    timeframe: str,
    *,
    limit: int = 5000,
) -> pd.DataFrame:
    """Build a historical cross-rate envelope from aligned Dukascopy component BID bars.

    Open/close use aligned component opens/closes. High/low are conservative
    interval envelopes, not synchronized tick-level cross extrema. These bars
    are chart/reference data and are not promoted to executable or forecast-
    certified observations.
    """
    selected_route = str(route).strip().upper()
    tf = str(timeframe).strip().upper()
    routes = {
        "GBP": ("EUR/GBP", "GBP/USD", "multiply"),
        "JPY": ("EUR/JPY", "USD/JPY", "divide"),
        "CHF": ("EUR/CHF", "USD/CHF", "divide"),
    }
    if selected_route not in routes:
        raise ValueError("Currency-derived routes are GBP, JPY or CHF")
    if tf not in _TIME_UNIT_NAMES:
        raise ValueError(f"Unsupported Dukascopy-derived timeframe: {timeframe}")
    requested = max(1, min(int(limit), 5000))
    key = (selected_route, tf, requested)
    now_mono = monotonic()
    with _HISTORY_CACHE_LOCK:
        cached = _HISTORY_CACHE.get(("derived:" + selected_route, tf, requested))
        if cached and now_mono - cached[0] < _HISTORY_CACHE_TTL:
            result = cached[1].copy(deep=True)
            result.attrs = dict(cached[1].attrs)
            result.attrs["cache_status"] = "hit"
            result.attrs["cache_age_seconds"] = round(now_mono - cached[0], 2)
            return result

    try:
        import dukascopy_python as duka
        now = datetime.now(timezone.utc)
        start, end = _history_window(tf, requested, now)
        first_pair, second_pair, operation = routes[selected_route]
        first = _fetch_native_bid_candles(
            duka, first_pair, tf, limit=requested, start=start, end=end,
        )
        second = _fetch_native_bid_candles(
            duka, second_pair, tf, limit=requested, start=start, end=end,
        )
        if first.empty or second.empty:
            raise DukascopyError("Dukascopy component history is empty")
        common = first.join(second, how="inner", lsuffix="_first", rsuffix="_second")
        if common.empty:
            raise DukascopyError("Dukascopy component bars have no matching timestamps")
        a_open, a_high, a_low, a_close = (
            common["Open_first"], common["High_first"],
            common["Low_first"], common["Close_first"],
        )
        b_open, b_high, b_low, b_close = (
            common["Open_second"], common["High_second"],
            common["Low_second"], common["Close_second"],
        )
        if operation == "multiply":
            derived = pd.DataFrame({
                "Open": a_open * b_open,
                "High": a_high * b_high,
                "Low": a_low * b_low,
                "Close": a_close * b_close,
            }, index=common.index)
        else:
            derived = pd.DataFrame({
                "Open": a_open / b_open,
                "High": a_high / b_low,
                "Low": a_low / b_high,
                "Close": a_close / b_close,
            }, index=common.index)
        derived = derived.replace([float("inf"), float("-inf")], pd.NA).dropna()
        derived = derived.loc[
            (derived["Low"] > 0)
            & (derived["High"] >= derived[["Open", "Close", "Low"]].max(axis=1))
            & (derived["Low"] <= derived[["Open", "Close", "High"]].min(axis=1))
        ].tail(requested)
        if derived.empty:
            raise DukascopyError("Dukascopy component cross produced no valid OHLC bars")
        derived.attrs.update({
            "source": "Dukascopy component BID OHLC cross-rate",
            "provider_family": "currency_derived_dukascopy",
            "symbol": "EUR/USD",
            "route": selected_route,
            "component_pairs": [first_pair, second_pair],
            "route_formula": (
                "EUR/GBP × GBP/USD" if selected_route == "GBP"
                else "EUR/JPY ÷ USD/JPY" if selected_route == "JPY"
                else "EUR/CHF ÷ USD/CHF"
            ),
            "price_component": "aligned_component_bid_ohlc_conservative_envelope",
            "price_basis": "dukascopy_component_bid_ohlc_derived_envelope_not_tick_midpoint",
            "high_low_semantics": "conservative component-bar envelope; not synchronized tick extrema",
            "source_fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "cache_status": "miss",
            "cache_age_seconds": 0.0,
            "provider_timeframe": tf,
            "requested_candle_count": requested,
            "returned_candle_count": int(len(derived)),
            "component_candle_counts": {
                first_pair: int(len(first)), second_pair: int(len(second)),
            },
            "matched_component_candle_count": int(len(common)),
            "lookback_days": int((end - start).total_seconds() / 86400),
            "history_completeness": (
                "requested_depth_returned" if len(derived) >= requested
                else "provider_history_shorter_than_requested_depth"
            ),
            "traded_volume_available": False,
            "model_eligible": False,
            "forecast_eligible": False,
        })
    except DukascopyError:
        raise
    except Exception as exc:
        raise DukascopyError(
            f"Dukascopy component cross retrieval failed: {type(exc).__name__}: {' '.join(str(exc).split())[:180]}"
        ) from exc

    with _HISTORY_CACHE_LOCK:
        _HISTORY_CACHE[("derived:" + selected_route, tf, requested)] = (
            monotonic(), derived.copy(deep=True)
        )
    return derived


def reset_history_cache_for_tests() -> None:
    with _HISTORY_CACHE_LOCK:
        _HISTORY_CACHE.clear()
