"""Run the MSM 72-hour historical EUR/USD walk-forward study."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

# Ensure the repository root is importable when this file is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import yfinance as yf

from v6.data_quality import normalise_candles
from v6.walk_forward import walk_forward_msm_validation


def main() -> int:
    print("Downloading up to 730 days of EURUSD=X H1 candles from Yahoo Finance...")
    raw = yf.Ticker("EURUSD=X").history(
        period="730d", interval="60m", auto_adjust=False,
        actions=False, raise_errors=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no H1 history")
    raw.attrs["source"] = "Yahoo Finance (yfinance), EURUSD=X"
    candles, quality = normalise_candles(
        raw, "H1", raw.attrs["source"],
        minimum_candles=700,
        now=pd.Timestamp.now(tz="UTC"),
    )
    if len(candles) < 700:
        raise RuntimeError(f"Only {len(candles)} completed H1 candles after quality checks")
    print(json.dumps({
        "source": raw.attrs["source"],
        "raw_rows": int(len(raw)),
        "completed_rows": int(len(candles)),
        "first": candles.index[0].isoformat(),
        "last": candles.index[-1].isoformat(),
        "quality": quality.as_dict(),
    }, indent=2, default=str))

    report = walk_forward_msm_validation(
        candles,
        timeframe="H1",
        horizons=[72],
        min_train=500,
        max_origins=20,
        n_starts=4,
        random_seed=20261130,
    )
    report["data_source"] = raw.attrs["source"]
    report["data_quality"] = quality.as_dict()
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["study_configuration"] = {
        "target_horizon": "72 H1 bars (approximately 3 trading days)",
        "max_origins": 20,
        "msm_initializations_per_origin": 4,
        "training": "expanding window; no future observations",
        "comparison": "random walk on identical successful MSM origins",
    }

    Path("msm_historical_validation.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    h = report["horizons"]["72"]
    msm, rw = h["msm"], h["random_walk_same_origins"]
    lines = [
        "# MSM historical EUR/USD validation",
        "",
        f"- Data: {report['data_source']}",
        f"- Period: {report['first_timestamp']} to {report['last_timestamp']}",
        f"- Completed H1 candles: {report['data_points']}",
        f"- Origins attempted: {h['origins_attempted']}",
        f"- Common successful origins: {h['common_successful_origins']}",
        f"- MSM rejection counts: {json.dumps(h['msm_rejections'], sort_keys=True)}",
        "",
        "| Metric | MSM | Random walk (same origins) |",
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
        "",
        "## Chronological stability",
        "",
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
        "",
        "## Interpretation guardrails",
        "",
        "- Lower MAE/RMSE and Brier/log loss are better; interval coverage must be assessed with interval width.",
        "- A directional accuracy estimate with low signal coverage is not a general directional hit rate.",
        "- Small effective sample sizes and serial dependence limit confidence; this is not proof of trading profitability.",
        "- Yahoo Finance is a research feed, not broker-executable pricing.",
        "- MSM remains a research candidate; no automatic model promotion or live trading is enabled.",
        "",
        "Full forecast-origin audit and all metrics are in the JSON artifact.",
    ]
    markdown = "\n".join(lines) + "\n"
    Path("msm_historical_validation.md").write_text(markdown, encoding="utf-8")
    summary_path = Path(__import__("os").environ.get("GITHUB_STEP_SUMMARY", ""))
    if str(summary_path):
        with summary_path.open("a", encoding="utf-8") as stream:
            stream.write(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"MSM HISTORICAL VALIDATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
