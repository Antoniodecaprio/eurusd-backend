"""Scheduled H1 likely-range journal for the two approved source constructions.

The job deliberately reads only BiQuote-derived GBP cross candles and Twelve
Data native EUR/USD candles. It never requests or records Dukascopy component
history, and it never performs data work when a user opens the chart.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from .chart_range import journal_and_score


def _biquote_gbp_rows(limit: int = 5000) -> list[dict[str, Any]]:
    from .synthetic_archive import load_synthetic_candles

    archived = load_synthetic_candles(
        "GBP",
        "H1",
        limit=limit,
        model_eligible_only=True,
        series_kind="biquote",
    )
    rows = []
    for row in archived:
        if (
            row.get("complete") is not True
            or row.get("model_eligible") is not True
            or row.get("forecast_feature_eligible") is not True
        ):
            continue
        rows.append({
            **row,
            "time": row.get("time"),
            "is_complete": True,
            "model_eligible": True,
            "forecast_feature_eligible": True,
        })
    return rows[-limit:]


def _twelve_data_h1_rows(outputsize: int = 5000) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import os
    if not os.getenv("TWELVE_DATA_KEY", "").strip():
        return [], {"status": "not_configured", "provider": "Twelve Data"}

    # Use the adapter's shared cache and coalescing lock directly. Do not route
    # through the general fallback chain: a Dukascopy/Yahoo candle must never
    # be mislabelled as a Twelve Data forecast source.
    from .twelvedata import fetch_candles

    frame = fetch_candles("H1", outputsize=outputsize, fresh=False, allow_stale=False)
    if str(frame.attrs.get("source") or "") != "Twelve Data":
        return [], {
            "status": "source_mismatch",
            "provider": frame.attrs.get("source"),
            "cache_status": frame.attrs.get("cache_status"),
        }

    now = datetime.now(timezone.utc)
    rows = []
    for stamp, row in frame.iterrows():
        candle_open = stamp.to_pydatetime()
        candle_open = candle_open.replace(tzinfo=timezone.utc) if candle_open.tzinfo is None else candle_open.astimezone(timezone.utc)
        # Twelve Data timestamps are H1 candle opens. Exclude the forming bar.
        if candle_open + timedelta(hours=1) > now:
            continue
        rows.append({
            "time": candle_open.isoformat(),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "is_complete": True,
            "model_eligible": True,
            "forecast_feature_eligible": True,
        })
    return rows[-outputsize:], {
        "status": "available" if rows else "warming",
        "provider": "Twelve Data",
        "cache_status": frame.attrs.get("cache_status"),
        "cache_age_seconds": frame.attrs.get("cache_age_seconds"),
        "source_fetched_at_utc": frame.attrs.get("source_fetched_at_utc"),
        "candle_count": len(rows),
    }


def run_scheduled_chart_range_cycle() -> dict[str, Any]:
    """Issue/settle one latest closed H1 vintage for each approved source."""
    from .chart_range import ChartRangeStore

    store = ChartRangeStore()
    results: dict[str, Any] = {}

    try:
        biquote = _biquote_gbp_rows(1000)
        results["currency_derived_biquote_gbp_h1"] = journal_and_score(
            biquote,
            provider="currency_derived",
            route="GBP",
            history_mode="biquote",
            timeframe="H1",
            store=store,
        )
    except Exception as exc:
        results["currency_derived_biquote_gbp_h1"] = {
            "status": "failed",
            "reason": type(exc).__name__,
        }

    try:
        twelve_rows, metadata = _twelve_data_h1_rows(1000)
        if metadata.get("status") in {"not_configured", "source_mismatch"}:
            results["twelve_data_h1"] = {
                "status": metadata["status"],
                "metadata": metadata,
                "forecasts_issued": 0,
            }
        else:
            results["twelve_data_h1"] = {
                **journal_and_score(
                    twelve_rows,
                    provider="twelve_data",
                    route="DIRECT",
                    history_mode="native",
                    timeframe="H1",
                    store=store,
                ),
                "source_metadata": metadata,
            }
    except Exception as exc:
        results["twelve_data_h1"] = {
            "status": "failed",
            "reason": type(exc).__name__,
        }

    statuses = [item.get("status") for item in results.values()]
    failed = any(value == "failed" for value in statuses)
    complete = all(value in {"available", "warming"} for value in statuses)
    return {
        "status": "failed" if failed else "complete" if complete else "partial",
        "scheduled_only": True,
        "sources": results,
        "component_history_recorded": False,
        "twelve_data_fetches_max": 1,
        "trading_enabled": False,
    }
