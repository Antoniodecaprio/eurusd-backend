"""Point-in-time one-year inflation-expectations challenger evaluation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from io import BytesIO, StringIO
import json
import math
import os
from pathlib import Path
from typing import Any
import sys

# Running `python scripts/<name>.py` puts scripts/ rather than the repository
# root on sys.path. Make root modules importable in both CLI and pytest modes.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests

from fred_fetch import fetch_fred_series
from inflation_expectations import (
    ECB_P12M_URL,
    PHILLY_INFLATION_URL,
    PHILLY_RELEASE_DATES_URL,
    _ecb_report_release_date,
    ecb_round_from_p12m_target,
    parse_philly_release_dates,
)
from macro_data import (
    SERIES_IDS,
    _latest_vintage,
    _release_frame,
    spot_month_availability_dates,
)

FRED_VINTAGE_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_TIMEOUT = (3.05, 20.0)


def _get(url: str) -> requests.Response:
    response = requests.get(url, timeout=20)
    response.raise_for_status()
    return response


def fetch_fred_spot_vintages(api_key: str) -> pd.DataFrame:
    """Fetch paginated DEXUSEU ALFRED vintages; errors never print the API key."""
    if not api_key or not api_key.strip():
        raise ValueError("FRED_API_KEY is required for the historical evaluation.")
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 1000
    while True:
        try:
            response = requests.get(
                FRED_VINTAGE_URL,
                params={
                    "series_id": SERIES_IDS["spot"],
                    "api_key": api_key,
                    "file_type": "json",
                    "output_type": 1,
                    "realtime_start": "1776-07-04",
                    "realtime_end": "9999-12-31",
                    "sort_order": "asc",
                    "limit": page_size,
                    "offset": offset,
                },
                timeout=FRED_TIMEOUT,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            reason = f"HTTP {status}" if status is not None else type(exc).__name__
            raise RuntimeError(
                f"FRED ALFRED vintage request failed for {SERIES_IDS['spot']} ({reason})."
            ) from None

        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
            raise ValueError("FRED returned an invalid DEXUSEU vintage response.")
        page = payload["observations"]
        rows.extend(page)
        count = int(payload.get("count", len(rows)))
        if not page or len(rows) >= count:
            break
        offset += len(page)
        if offset > 100000:
            raise ValueError("FRED vintage pagination exceeded the 100,000-row safety limit.")

    frame = pd.DataFrame(rows).rename(columns={"observation_date": "date"})
    required = {"date", "realtime_start", "realtime_end", "value"}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError("FRED returned no usable DEXUSEU ALFRED vintage observations.")
    return frame[["date", "realtime_start", "realtime_end", "value"]]


def load_philly_history() -> tuple[dict[str, dict], dict[str, date]]:
    workbook = _get(PHILLY_INFLATION_URL)
    calendar = _get(PHILLY_RELEASE_DATES_URL)
    observations = pd.read_excel(
        BytesIO(workbook.content), sheet_name=0, engine="openpyxl"
    )
    release_dates = parse_philly_release_dates(calendar.text)
    required = {"YEAR", "QUARTER", "INFCPI1YR"}
    if not required.issubset(observations.columns):
        missing = ", ".join(sorted(required - set(observations.columns)))
        raise ValueError(f"Philadelphia SPF workbook missing columns: {missing}")

    result: dict[str, dict] = {}
    for _, row in observations.iterrows():
        try:
            year, quarter = int(float(row["YEAR"])), int(float(row["QUARTER"]))
            value = float(row["INFCPI1YR"])
        except (TypeError, ValueError, OverflowError):
            continue
        round_id = f"{year}Q{quarter}"
        release_date = release_dates.get(round_id)
        if quarter in (1, 2, 3, 4) and release_date is not None and math.isfinite(value):
            if -100.0 < value < 100.0:
                result[round_id] = {
                    "value_pct": value,
                    "release_date": release_date,
                    "aggregation": "median of respondents",
                }
    return result, release_dates


def load_ecb_history() -> dict[str, dict]:
    response = _get(ECB_P12M_URL)
    frame = pd.read_csv(StringIO(response.text))
    required = {"TIME_PERIOD", "OBS_VALUE"}
    if not required.issubset(frame.columns):
        raise ValueError("ECB SPF P12M response omitted TIME_PERIOD or OBS_VALUE.")

    result: dict[str, dict] = {}
    for _, row in frame.iterrows():
        try:
            target_period = str(row["TIME_PERIOD"])
            value = float(row["OBS_VALUE"])
            round_id = ecb_round_from_p12m_target(target_period)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value) and -100.0 < value < 100.0:
            result.setdefault(round_id, {
                "value_pct": value,
                "target_period": target_period,
                "aggregation": "average of respondents' point forecasts",
            })
    return result


def fetch_ecb_release_dates(
    round_ids: list[str], max_workers: int = 8
) -> tuple[dict[str, date], list[str]]:
    if not round_ids:
        return {}, []
    release_dates: dict[str, date] = {}
    failures: list[str] = []
    with ThreadPoolExecutor(
        max_workers=min(max_workers, len(round_ids)),
        thread_name_prefix="ecb-spf-release",
    ) as executor:
        futures = {
            executor.submit(_ecb_report_release_date, round_id): round_id
            for round_id in round_ids
        }
        for future in as_completed(futures):
            round_id = futures[future]
            try:
                release_date, _ = future.result()
                release_dates[round_id] = release_date
            except Exception:
                failures.append(round_id)
    return release_dates, sorted(failures)


def build_paired_forecasts(
    *,
    philly: dict[str, dict],
    ecb: dict[str, dict],
    ecb_release_dates: dict[str, date],
    spot_releases: pd.DataFrame,
    current_spot: pd.Series,
    as_of_date: date,
    minimum_monthly_observations: int = 10,
) -> tuple[list[dict], dict[str, int]]:
    """Use ALFRED-origin FX levels and only survey rounds already public."""
    spot_frame = _release_frame(spot_releases, SERIES_IDS["spot"])
    availability = spot_month_availability_dates(spot_releases)

    daily = pd.Series(current_spot).dropna().copy()
    daily.index = pd.to_datetime(daily.index).tz_localize(None)
    daily = pd.to_numeric(daily, errors="coerce").dropna()
    period_index = daily.index.to_period("M")
    monthly_group = daily.groupby(period_index)
    monthly_counts = monthly_group.size()
    monthly_means = monthly_group.mean().sort_index()
    observed_periods = set(monthly_counts.index)
    # Match the production macro evaluator: the next month must have begun,
    # and the target month must have adequate daily coverage before scoring.
    completed_periods = [
        period for period in monthly_means.index
        if period + 1 in observed_periods
        and int(monthly_counts.loc[period]) >= minimum_monthly_observations
    ]
    monthly_current = monthly_means.loc[completed_periods]

    rows: list[dict] = []
    skipped = {
        "missing_ecb_release_date": 0,
        "future_survey_round": 0,
        "no_completed_origin_month": 0,
        "insufficient_origin_daily_observations": 0,
        "future_or_missing_target_month": 0,
    }
    for round_id in sorted(set(philly) & set(ecb)):
        if round_id not in ecb_release_dates:
            skipped["missing_ecb_release_date"] += 1
            continue
        available_date = max(philly[round_id]["release_date"], ecb_release_dates[round_id])
        if available_date > as_of_date:
            skipped["future_survey_round"] += 1
            continue

        release_ts = pd.Timestamp(available_date)
        completed = availability[availability <= release_ts]
        if completed.empty:
            skipped["no_completed_origin_month"] += 1
            continue
        origin_month_end = pd.Timestamp(completed.index.max())
        origin_period = origin_month_end.to_period("M")
        target_period = origin_period + 12
        if origin_period not in monthly_current.index or target_period not in monthly_current.index:
            skipped["future_or_missing_target_month"] += 1
            continue

        vintage = _latest_vintage(spot_frame, release_ts)
        origin_rows = vintage[vintage["date"].dt.to_period("M") == origin_period]
        if len(origin_rows) < minimum_monthly_observations:
            skipped["insufficient_origin_daily_observations"] += 1
            continue
        origin_spot = float(origin_rows["value"].mean())
        actual_spot = float(monthly_current.loc[target_period])
        if not all(math.isfinite(x) and x > 0 for x in (origin_spot, actual_spot)):
            continue

        us_pct, euro_pct = float(philly[round_id]["value_pct"]), float(ecb[round_id]["value_pct"])
        if us_pct <= -100.0 or euro_pct <= -100.0:
            continue
        inflation_drift = math.log1p(us_pct / 100.0) - math.log1p(euro_pct / 100.0)
        rows.append({
            "survey_round": round_id,
            "available_date": available_date.isoformat(),
            "origin_month": str(origin_period),
            "target_month": str(target_period),
            "origin_spot": origin_spot,
            "actual_spot": actual_spot,
            "us_inflation_expectation_pct": us_pct,
            "euro_inflation_expectation_pct": euro_pct,
            "inflation_log_drift": inflation_drift,
            "random_walk_log_forecast": math.log(origin_spot),
            "survey_ppp_log_forecast": math.log(origin_spot) + inflation_drift,
            "actual_log_spot": math.log(actual_spot),
        })
    rows.sort(key=lambda row: (row["origin_month"], row["survey_round"]))
    return rows, skipped


def score_rows(
    rows: list[dict], block_length: int = 4, replicates: int = 5000, seed: int = 20261213
) -> dict:
    if not rows:
        return {"status": "insufficient_origins", "sample_count": 0}
    actual = np.asarray([row["actual_log_spot"] for row in rows], dtype=float)
    origin = np.log(np.asarray([row["origin_spot"] for row in rows], dtype=float))
    baseline = origin
    candidate = np.asarray([row["survey_ppp_log_forecast"] for row in rows], dtype=float)

    def metric(prediction: np.ndarray) -> dict:
        error = prediction - actual
        move = prediction - origin
        actual_move = actual - origin
        called = np.abs(move) > 1e-12
        return {
            "sample_count": len(error),
            "mae_log_bps": float(np.mean(np.abs(error)) * 10000.0),
            "rmse_log_bps": float(np.sqrt(np.mean(error ** 2)) * 10000.0),
            "mean_error_log_bps": float(np.mean(error) * 10000.0),
            "directional_call_count": int(called.sum()),
            "directional_hit_rate": (
                float(np.mean(np.sign(move[called]) == np.sign(actual_move[called])))
                if called.any() else None
            ),
        }

    base_score, candidate_score = metric(baseline), metric(candidate)
    base_abs = np.abs(baseline - actual)
    candidate_abs = np.abs(candidate - actual)
    skill = (
        1.0 - candidate_score["mae_log_bps"] / base_score["mae_log_bps"]
        if base_score["mae_log_bps"] > 0 else None
    )
    bootstrap = {"status": "insufficient_effective_blocks", "lower_95": None, "upper_95": None}
    n = len(rows)
    if n >= 2 * block_length and float(np.mean(base_abs)) > 0:
        rng = np.random.default_rng(seed)
        blocks = int(math.ceil(n / block_length))
        skills = np.empty(replicates, dtype=float)
        block_offsets = np.arange(block_length)
        for i in range(replicates):
            starts = rng.integers(0, n, size=blocks)
            idx = np.concatenate([(start + block_offsets) % n for start in starts])[:n]
            base_mae = float(np.mean(base_abs[idx]))
            skills[i] = 1.0 - float(np.mean(candidate_abs[idx])) / base_mae if base_mae else np.nan
        skills = skills[np.isfinite(skills)]
        if len(skills):
            bootstrap = {
                "status": "estimated",
                "lower_95": float(np.quantile(skills, 0.025)),
                "upper_95": float(np.quantile(skills, 0.975)),
                "block_length_quarters": block_length,
                "approximate_non_overlapping_blocks": n / block_length,
                "replicates": int(len(skills)),
            }

    return {
        "status": "scored",
        "sample_count": n,
        "baseline_random_walk": base_score,
        "survey_expectations_ppp": candidate_score,
        "mae_skill_vs_random_walk": skill,
        "block_bootstrap_skill_95": bootstrap,
    }


def non_overlapping_subset(rows: list[dict], spacing_months: int = 12) -> list[dict]:
    selected: list[dict] = []
    last_origin: pd.Period | None = None
    for row in sorted(rows, key=lambda item: item["origin_month"]):
        origin = pd.Period(row["origin_month"], freq="M")
        if last_origin is None or origin >= last_origin + spacing_months:
            selected.append(row)
            last_origin = origin
    return selected


def run_evaluation() -> dict:
    api_key = os.getenv("FRED_API_KEY", "").strip()
    if not api_key:
        raise ValueError("FRED_API_KEY environment variable is required.")
    as_of = datetime.now(timezone.utc).date()
    philly, philly_calendar = load_philly_history()
    ecb = load_ecb_history()
    common_rounds = sorted(set(philly) & set(ecb))
    ecb_releases, ecb_release_failures = fetch_ecb_release_dates(common_rounds)

    vintages = fetch_fred_spot_vintages(api_key)
    current = fetch_fred_series(SERIES_IDS["spot"], api_key, "1999-01-01")
    rows, skipped = build_paired_forecasts(
        philly=philly,
        ecb=ecb,
        ecb_release_dates=ecb_releases,
        spot_releases=vintages,
        current_spot=current,
        as_of_date=as_of,
    )

    quarterly = score_rows(rows)
    nonoverlap_rows = non_overlapping_subset(rows)
    nonoverlap = score_rows(nonoverlap_rows, block_length=1, seed=20261214)
    regimes = {}
    for name, start, end in (
        ("pre_2008", "1999-01", "2007-12"),
        ("2008_to_2019", "2008-01", "2019-12"),
        ("2020_onward", "2020-01", "2026-12"),
    ):
        subset = [row for row in rows if start <= row["origin_month"] <= end]
        regimes[name] = score_rows(subset, block_length=1, replicates=1000)

    skill = quarterly.get("mae_skill_vs_random_walk")
    bootstrap = quarterly.get("block_bootstrap_skill_95", {})
    lower = bootstrap.get("lower_95") if bootstrap.get("status") == "estimated" else None
    nonoverlap_skill = nonoverlap.get("mae_skill_vs_random_walk")
    preliminary_gain = bool(
        len(rows) >= 40
        and skill is not None and skill > 0
        and lower is not None and lower > 0
        and len(nonoverlap_rows) >= 20
        and nonoverlap_skill is not None and nonoverlap_skill > 0
    )

    report = {
        "run_metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "as_of_date": as_of.isoformat(),
            "data_provider": [
                "Federal Reserve Bank of Philadelphia Survey of Professional Forecasters",
                "European Central Bank Survey of Professional Forecasters",
                "FRED/ALFRED DEXUSEU",
            ],
            "no_synthetic_data": True,
            "forecast_horizon": "12 monthly observations from the last fully published FX origin month",
            "spot_vintage_policy": (
                "Origin spot is reconstructed from DEXUSEU ALFRED vintages valid when both "
                "survey rounds were public. Monthly FX averages are usable only after all "
                "daily observations for that month had first been published. Current FRED "
                "history supplies realized target outcomes only."
            ),
            "forecast_rule": (
                "log(EURUSD_t+12) = log(EURUSD_origin) + log(1 + US SPF inflation) "
                "- log(1 + euro-area SPF inflation)"
            ),
            "baseline": "Random walk: future EUR/USD log level equals origin log level.",
            "model_selection": "Fixed rule; no parameter fitting or selection on evaluation outcomes.",
            "comparability_warning": (
                "The US input is a median annual-average four-quarter CPI expectation; the "
                "euro-area input is an average of individual point forecasts for a rolling "
                "12-month HICP target month. They share annual percent units but differ in "
                "aggregation and horizon; treat the spread as an experimental proxy."
            ),
        },
        "source_coverage": {
            "philly_survey_rounds": len(philly),
            "philly_release_calendar_rounds": len(philly_calendar),
            "ecb_survey_rounds": len(ecb),
            "common_survey_rounds": len(common_rounds),
            "ecb_release_dates_found": len(ecb_releases),
            "ecb_release_date_failures": ecb_release_failures,
        },
        "evaluation": {
            "status": "scored" if len(rows) >= 20 else "insufficient_origins",
            "sample_count": len(rows),
            "first_survey_round": rows[0]["survey_round"] if rows else None,
            "last_survey_round": rows[-1]["survey_round"] if rows else None,
            "skipped_origins": skipped,
            "quarterly_overlapping_origins": quarterly,
            "non_overlapping_12m_origins": {
                "sample_count": len(nonoverlap_rows),
                "metrics": nonoverlap,
            },
            "regime_scores": regimes,
        },
        "promotion_assessment": {
            "research_only": True,
            "production_forecast_input": False,
            "preliminary_gain_under_strict_rule": preliminary_gain,
            "decision": "revisit_on_untouched_holdout" if preliminary_gain else "no_promotion",
            "rule": (
                "No production promotion from this experiment alone. A candidate must beat "
                "random walk on the overlapping-origin test with a positive lower 95% "
                "four-quarter block-bootstrap bound, also beat it on the non-overlapping "
                "12-month subset, and then pass a separate untouched holdout."
            ),
        },
        "origins": rows,
    }
    output = Path(os.getenv(
        "INFLATION_EXPECTATIONS_OUTPUT",
        "inflation_expectations_evaluation.json",
    ))
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    report = run_evaluation()
    evaluation = report["evaluation"]
    full = evaluation["quarterly_overlapping_origins"]
    nonoverlap = evaluation["non_overlapping_12m_origins"]["metrics"]
    print(json.dumps({
        "sample_count": evaluation["sample_count"],
        "non_overlapping_sample_count": evaluation["non_overlapping_12m_origins"]["sample_count"],
        "mae_skill_vs_random_walk": full.get("mae_skill_vs_random_walk"),
        "block_bootstrap_skill_95": full.get("block_bootstrap_skill_95"),
        "non_overlapping_skill_vs_random_walk": nonoverlap.get("mae_skill_vs_random_walk"),
        "promotion_assessment": report["promotion_assessment"],
    }, indent=2))
