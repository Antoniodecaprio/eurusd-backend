"""Scheduled research runner for the H1 shadow range model."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests

from v6.shadow_range import HORIZONS, walk_forward_shadow


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        raise RuntimeError("source_returned_no_candles")
    data = frame.copy()
    data.columns = [str(c).strip().lower() for c in data.columns]
    if "time" not in data.columns:
        if isinstance(data.index, pd.DatetimeIndex):
            data["time"] = data.index
        else:
            raise RuntimeError("source_missing_candle_time")
    required = {"time", "high", "low", "close"}
    if not required.issubset(data.columns):
        raise RuntimeError("source_missing_ohlc_columns")
    data["time"] = pd.to_datetime(data["time"], utc=True, errors="coerce")
    for col in ("high", "low", "close"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["time", "high", "low", "close"])
    data = data.sort_values("time").drop_duplicates("time", keep="last")
    return [
        {"time": row.time.isoformat(), "high": float(row.high),
         "low": float(row.low), "close": float(row.close), "is_complete": True}
        for row in data.itertuples(index=False)
    ]


def load_twelve_data() -> list[dict[str, Any]]:
    from v6.twelvedata import fetch_candles
    return _records(fetch_candles("H1"))


def load_gbp_derived() -> list[dict[str, Any]]:
    from v6.synthetic_archive import load_synthetic_candles
    rows = load_synthetic_candles(
        "GBP", "H1", limit=5000, model_eligible_only=True, series_kind="biquote"
    )
    return _records(pd.DataFrame(rows))


def _supabase() -> tuple[str, str]:
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError("SUPABASE_URL_and_service_role_key_required")
    return url, key


def _post_rows(table: str, rows: list[dict[str, Any]], conflict: str) -> int:
    if not rows:
        return 0
    url, key = _supabase()
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=ignore-duplicates,return=minimal",
    }
    for start in range(0, len(rows), 100):
        response = requests.post(
            f"{url}/rest/v1/{table}",
            params={"on_conflict": conflict},
            headers=headers,
            json=rows[start:start + 100],
            timeout=45,
        )
        response.raise_for_status()
    return len(rows)


def run_source(source: str, candles: list[dict[str, Any]]) -> dict[str, Any]:
    issued_at = datetime.now(timezone.utc).isoformat()
    summaries = {}
    for horizon in HORIZONS:
        result = walk_forward_shadow(candles, horizon)
        summaries[str(horizon)] = {
            "status": result.get("status"),
            "calibration_count": result.get("calibration_count"),
            "evaluation": result.get("evaluation"),
        }
        if result.get("status") == "insufficient_history" or not result.get("vintages"):
            continue
        forecast_rows, outcome_rows = [], []
        for vintage in result["vintages"]:
            origin = str(vintage["origin_candle_open_utc"])
            if (vintage.get("calibration_count", 0) < 30 or vintage.get("baseline_calibration_count", 0) < 30):
                continue
            forecast_rows.append({
                "source": source,
                "timeframe": "H1",
                "horizon_bars": horizon,
                "origin_candle_open_utc": origin,
                "computed_at": issued_at,
                "algorithm": "shadow_ridge_parkinson_logrv_v1",
                "forecast": vintage,
            })
            if vintage.get("outcome_matured") and "model_interval_score_90" in vintage and "baseline_interval_score_90" in vintage:
                outcome_rows.append({
                    "source": source,
                    "timeframe": "H1",
                    "horizon_bars": horizon,
                    "origin_candle_open_utc": origin,
                    "scored_at": issued_at,
                    "actual_log_variance": vintage["actual_log_variance"],
                    "model_interval_score_50": vintage.get("model_interval_score_50"),
                    "model_interval_score_90": vintage.get("model_interval_score_90"),
                    "model_covered_50": vintage.get("model_covered_50"),
                    "model_covered_90": vintage.get("model_covered_90"),
                    "baseline_interval_score_50": vintage.get("baseline_interval_score_50"),
                    "baseline_interval_score_90": vintage.get("baseline_interval_score_90"),
                    "baseline_covered_50": vintage.get("baseline_covered_50"),
                    "baseline_covered_90": vintage.get("baseline_covered_90"),
                })
        _post_rows(
            "shadow_range_forecasts", forecast_rows,
            "source,timeframe,horizon_bars,origin_candle_open_utc",
        )
        _post_rows(
            "shadow_range_outcomes", outcome_rows,
            "source,timeframe,horizon_bars,origin_candle_open_utc",
        )
    return {"source": source, "candles": len(candles), "horizons": summaries}


def main() -> None:
    results = []
    failures = []
    for source, loader in (
        ("gbp_derived", load_gbp_derived),
        ("twelve_data", load_twelve_data),
    ):
        try:
            results.append(run_source(source, loader()))
        except Exception as exc:
            failures.append({"source": source, "error": f"{type(exc).__name__}:{str(exc)[:180]}"})
    print(json.dumps({
        "status": "partial" if failures and results else "failed" if failures else "complete",
        "results": results,
        "failures": failures,
        "shadow_only": True,
        "user_visible_output_changed": False,
    }, allow_nan=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
