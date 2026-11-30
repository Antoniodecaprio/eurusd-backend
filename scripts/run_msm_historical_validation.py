"""Run the MSM 72-hour historical EUR/USD walk-forward study."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yfinance as yf

from v6.data_quality import normalise_candles
from v6.walk_forward import walk_forward_msm_validation

SOURCE = "Yahoo Finance (yfinance), EURUSD=X"
CACHE_PATH = Path("cache/eurusd_h1.csv")
LOOKBACK_DAYS = 730
OVERLAP_DAYS = 7


def load_market_history() -> tuple[pd.DataFrame, dict]:
    """Load cached validated H1 bars and fetch only the recent overlap.

    GitHub Actions restores this CSV from its Actions cache. The first run
    downloads the full available 730-day window; later runs refresh only the
    last seven days, merge/deduplicate, and retain the rolling 730-day window.
    """
    now = pd.Timestamp.now(tz="UTC")
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cached = pd.DataFrame()
    cache_hit = CACHE_PATH.exists()
    if cache_hit:
        cached = pd.read_csv(CACHE_PATH, index_col=0, parse_dates=True)
        cached.index = pd.to_datetime(cached.index, utc=True)
        cached = cached.sort_index()
        print(f"Loaded {len(cached)} cached H1 candles; refreshing {OVERLAP_DAYS}-day overlap.")

    if cached.empty:
        raw = yf.Ticker("EURUSD=X").history(
            period="730d", interval="60m", auto_adjust=False,
            actions=False, raise_errors=True,
        )
    else:
        start = cached.index.max() - pd.Timedelta(days=OVERLAP_DAYS)
        raw = yf.Ticker("EURUSD=X").history(
            start=start.to_pydatetime(),
            end=(now + pd.Timedelta(hours=1)).to_pydatetime(),
            interval="60m", auto_adjust=False, actions=False,
            raise_errors=True,
        )

    if raw is None or raw.empty:
        if cached.empty:
            raise RuntimeError("Yahoo Finance returned no H1 history")
        print("Incremental refresh returned no rows; using the validated cache.")
        merged = cached
        raw_rows = 0
    else:
        fresh, _ = normalise_candles(
            raw, "H1", SOURCE, now=now, minimum_candles=1
        )
        merged = pd.concat([cached, fresh]).sort_index()
        merged = merged.loc[~merged.index.duplicated(keep="last")]
        raw_rows = int(len(raw))

    cutoff = now - pd.Timedelta(days=LOOKBACK_DAYS)
    merged = merged.loc[merged.index >= cutoff]
    candles, quality = normalise_candles(
        merged, "H1", SOURCE, now=now, minimum_candles=700
    )
    if len(candles) < 700 or not quality.ready:
        raise RuntimeError(
            f"Historical data failed quality gate: {len(candles)} candles; "
            f"reasons={quality.reasons}"
        )

    # Persist only clean, completed OHLC bars; the Actions cache stores this
    # file between workflow executions.
    candles.to_csv(CACHE_PATH, index_label="timestamp")
    info = {
        "source": SOURCE,
        "cache_hit": cache_hit,
        "raw_rows_fetched_this_run": raw_rows,
        "completed_rows": int(len(candles)),
        "first": candles.index[0].isoformat(),
        "last": candles.index[-1].isoformat(),
        "quality": quality.as_dict(),
    }
    return candles, info


def main() -> int:
    print("Loading EURUSD=X H1 history (cache-first, incremental refresh)...")
    candles, data_info = load_market_history()
    print(json.dumps(data_info, indent=2, default=str))

    report = walk_forward_msm_validation(
        candles, timeframe="H1", horizons=[72], min_train=500,
        max_origins=20, n_starts=4, random_seed=20261130,
    )
    report["data_source"] = SOURCE
    report["data_quality"] = data_info["quality"]
    report["data_refresh"] = data_info
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["study_configuration"] = {
        "target_horizon": "72 H1 bars (approximately 3 trading days)",
        "max_origins": 20,
        "msm_initializations_per_origin": 4,
        "training": "expanding window; no future observations",
        "comparison": "random walk on identical successful MSM origins",
        "data_cache": "GitHub Actions cache; 7-day overlap refresh; rolling 730-day window",
    }

    Path("msm_historical_validation.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    h = report["horizons"]["72"]
    msm, rw = h["msm"], h["random_walk_same_origins"]
    lines = [
        "# MSM historical EUR/USD validation", "",
        f"- Data: {SOURCE}",
        f"- Period: {report['first_timestamp']} to {report['last_timestamp']}",
        f"- Completed H1 candles: {report['data_points']}",
        f"- Cache hit: {data_info['cache_hit']}",
        f"- New raw rows fetched: {data_info['raw_rows_fetched_this_run']}",
        f"- Origins attempted: {h['origins_attempted']}",
        f"- Common successful origins: {h['common_successful_origins']}",
        f"- MSM rejection counts: {json.dumps(h['msm_rejections'], sort_keys=True)}",
        "", "| Metric | MSM | Random walk (same origins) |",
        "|---|---:|---:|",
    ]
    metric_keys = [
        ("MAE (pips)", "mae_pips"),
        ("RMSE (pips)", "rmse_pips"),
        ("Directional accuracy when decisive", "directional_accuracy_when_decisive"),
        ("Decisive signal coverage", "directional_signal_coverage"),
        ("Brier score (up)", "brier_score_up"),
        ("Log loss (up)", "log_loss_up"),
        ("50% interval coverage", "coverage_50"),
        ("90% interval coverage", "coverage_90"),
        ("Mean 90% interval width (pips)", "mean_interval_width_90_pips"),
        ("Expected calibration error", "expected_calibration_error"),
    ]
    for label, key in metric_keys:
        a, b = msm.get(key), rw.get(key)
        lines.append(f"| {label} | {a if a is not None else 'n/a'} | {b if b is not None else 'n/a'} |")
    lines += [
        "", "## Chronological stability", "",
        "| Segment | n | MSM MAE pips | RW MAE pips | MSM Brier | RW Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, segment in h["chronological_stability"].items():
        a, b = segment["msm"], segment["random_walk"]
        lines.append(
            f"| {name} | {a.get('n', 0)} | {a.get('mae_pips', 'n/a')} | "
            f"{b.get('mae_pips', 'n/a')} | {a.get('brier_score_up', 'n/a')} | "
            f"{b.get('brier_score_up', 'n/a')} |"
        )
    lines += [
        "", "## Interpretation guardrails", "",
        "- Lower MAE/RMSE and Brier/log loss are better; interval coverage must be assessed with interval width.",
        "- A directional accuracy estimate with low signal coverage is not a general directional hit rate.",
        "- Small effective sample sizes and serial dependence limit confidence; this is not proof of trading profitability.",
        "- Yahoo Finance is a research feed, not broker-executable pricing.",
        "- MSM remains a research candidate; no automatic model promotion or live trading is enabled.",
        "", "Full forecast-origin audit and all metrics are in the JSON artifact.",
    ]
    markdown = "\\n".join(lines) + "\\n"
    Path("msm_historical_validation.md").write_text(markdown, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"MSM HISTORICAL VALIDATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
