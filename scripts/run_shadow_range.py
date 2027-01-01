"""Scheduled research runner for the H1 shadow range model.

Stores one forecast per new completed candle, before its outcome exists, and
later scores exactly what was stored. The historical comparison is only printed.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import requests

from v6.chart_range import _iso, _stamp
from v6.chart_range_job import _biquote_gbp_rows, _twelve_data_h1_rows
from v6.shadow_range import (
    HORIZONS, backtest, completed_rows, live_forecast, model_predictions, settle,
)

MAX_SOURCE_AGE = timedelta(hours=2)


def load_twelve_data() -> list[dict[str, Any]]:
    # Excludes the forming candle and refuses any non-Twelve Data fallback.
    rows, metadata = _twelve_data_h1_rows(5000)
    if not rows:
        raise RuntimeError(f"twelve_data_{metadata.get('status')}")
    return rows


def load_gbp_derived() -> list[dict[str, Any]]:
    return _biquote_gbp_rows(5000)


def _request(method: str, table: str, **kwargs):
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("SUPABASE_URL_and_service_role_key_required")
    headers = {"apikey": key, "Authorization": f"Bearer {key}", **kwargs.pop("headers", {})}
    response = requests.request(
        method, f"{url}/rest/v1/{table}", headers=headers, timeout=45, **kwargs,
    )
    response.raise_for_status()
    return response.json() if response.content else []


def _insert_once(table: str, row: dict[str, Any], conflict: str) -> None:
    _request(
        "POST", table, params={"on_conflict": conflict}, json=row,
        headers={"Content-Type": "application/json",
                 "Prefer": "resolution=ignore-duplicates,return=minimal"},
    )


def run_source(source: str, candles: list[dict[str, Any]], now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    rows = completed_rows(candles)
    if not rows:
        return {
            "source": source,
            "status": "unavailable",
            "reason": "no_forecast_eligible_completed_candles",
        }
    fresh = now - (_stamp(rows[-1]["time"]) + timedelta(hours=1)) <= MAX_SOURCE_AGE
    report: dict[str, Any] = {
        "source": source, "status": "stale_source" if not fresh else "warming",
        "candles": len(rows), "fresh": fresh, "horizons": {},
    }
    issued = []
    for horizon in HORIZONS:
        predictions = model_predictions(rows, horizon)
        pending = _request("GET", "shadow_range_forecasts", params={
            "select": "*,shadow_range_outcomes(forecast_id)",
            "source": f"eq.{source}", "horizon_bars": f"eq.{horizon}",
            "order": "origin_candle_open_utc.desc", "limit": "1000",
        })
        settled = 0
        for record in pending:
            if record.get("shadow_range_outcomes"):
                continue
            outcome = settle(record, rows)
            if outcome:
                _insert_once("shadow_range_outcomes", {
                    "forecast_id": record["id"], "scored_at": _iso(now), "outcome": outcome,
                }, "forecast_id")
                settled += 1
        forecast = live_forecast(rows, predictions, horizon) if fresh else None
        if forecast:
            _insert_once(
                "shadow_range_forecasts",
                {**forecast, "source": source, "issued_at": _iso(now)},
                "source,horizon_bars,origin_candle_open_utc",
            )
        issued.append(bool(forecast))
        report["horizons"][str(horizon)] = {
            "issued_or_existing": bool(forecast), "settled": settled,
            # Use non-overlapping H-origin spacing for honest coverage summaries.
            "historical_comparison": backtest(rows, predictions, horizon, every=horizon),
        }
    if fresh and all(issued):
        report["status"] = "complete"
    return report


def main() -> None:
    results, failures = [], []
    for source, loader in (("gbp_derived", load_gbp_derived), ("twelve_data", load_twelve_data)):
        try:
            results.append(run_source(source, loader()))
        except Exception as exc:
            # Type only: provider and database messages can embed request details.
            failures.append({"source": source, "error": type(exc).__name__})
    source_statuses = [item.get("status") for item in results]
    incomplete = any(status != "complete" for status in source_statuses)
    overall = (
        "failed" if failures and not results
        else "partial" if failures or incomplete
        else "complete"
    )
    print(json.dumps({
        "status": overall,
        "results": results, "failures": failures, "shadow_only": True,
    }, allow_nan=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
