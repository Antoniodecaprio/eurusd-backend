"""Point-in-time reconstruction of monthly EUR/USD macro observations.

FRED/ALFRED release rows carry both the observation date and the date from
which a vintage became available. Each historical origin is reconstructed
using only releases whose realtime_start is on or before that origin.
"""
from __future__ import annotations


import math

import numpy as np
import pandas as pd


SERIES = {
    "spot": "DEXUSEU",
    "us_cpi": "CPIAUCNS",
    "ez_cpi": "CP0000EZ19M086NEST",
}


def normalize_release_frame(frame: pd.DataFrame, series_name: str) -> pd.DataFrame:
    """Validate Fred.get_series_all_releases() output."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError(f"{series_name}: ALFRED releases must be a DataFrame.")
    required = {"date", "realtime_start", "value"}
    if not required.issubset(frame.columns):
        raise ValueError(
            f"{series_name}: release data must include {sorted(required)}."
        )

    result = frame.loc[:, ["date", "realtime_start", "value"]].copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce", utc=True).dt.tz_convert(None)
    result["realtime_start"] = pd.to_datetime(
        result["realtime_start"], errors="coerce", utc=True
    ).dt.tz_convert(None)
    result["value"] = pd.to_numeric(result["value"], errors="coerce")
    result = result.dropna(subset=["date", "realtime_start", "value"])
    result = result.loc[np.isfinite(result["value"]) & (result["value"] > 0)]
    result = result.drop_duplicates(["date", "realtime_start"], keep="last")
    result = result.sort_values(["date", "realtime_start"]).reset_index(drop=True)
    if result.empty:
        raise ValueError(f"{series_name}: no valid positive release observations.")
    return result


def _as_of_snapshot(
    releases: pd.DataFrame, as_of: pd.Timestamp
) -> pd.DataFrame:
    available = releases.loc[
        (releases["realtime_start"] <= as_of) & (releases["date"] <= as_of)
    ].copy()
    if available.empty:
        return available
    available = available.sort_values(["date", "realtime_start"])
    return available.drop_duplicates("date", keep="last")


def _monthly_spot_snapshot(
    releases: pd.DataFrame, as_of: pd.Timestamp
) -> pd.DataFrame:
    snapshot = _as_of_snapshot(releases, as_of)
    if snapshot.empty:
        raise ValueError("No EUR/USD spot observations were available at this origin.")
    snapshot["month_ord"] = (
        snapshot["date"].dt.year * 12 + snapshot["date"].dt.month
    )
    monthly = (
        snapshot.sort_values("date")
        .groupby("month_ord", as_index=False)
        .tail(1)
        .sort_values("month_ord")
        .copy()
    )
    monthly["month_end"] = (
        pd.PeriodIndex(
            year=monthly["date"].dt.year,
            month=monthly["date"].dt.month,
            freq="M",
        ).to_timestamp(how="end").normalize()
    )
    # Never include a partially observed current calendar month.
    monthly = monthly.loc[monthly["month_end"] <= as_of].copy()
    return monthly.rename(
        columns={"date": "spot_observation_date", "value": "spot"}
    )[["month_ord", "month_end", "spot_observation_date", "spot"]]


def _monthly_cpi_snapshot(
    releases: pd.DataFrame, as_of: pd.Timestamp, prefix: str
) -> pd.DataFrame:
    snapshot = _as_of_snapshot(releases, as_of)
    if snapshot.empty:
        raise ValueError(f"No {prefix} CPI observations were available at this origin.")
    snapshot["month_ord"] = snapshot["date"].dt.year * 12 + snapshot["date"].dt.month
    monthly = (
        snapshot.sort_values(["month_ord", "date"])
        .groupby("month_ord", as_index=False)
        .tail(1)
        .sort_values("month_ord")
        .copy()
    )
    reference_date = f"{prefix}_cpi_reference_date"
    release_date = f"{prefix}_cpi_release_date"
    raw_name = f"{prefix}_cpi_raw"
    normalized_name = f"{prefix}_cpi"
    monthly = monthly.rename(
        columns={
            "date": reference_date,
            "realtime_start": release_date,
            "value": raw_name,
        }
    )
    # The US CPI and euro-area HICP have different published index base
    # periods. Rebase both to their own 2000 calendar-year average (=100)
    # using only the vintage available at this forecast origin. All 12 base
    # months must be present; no extrapolation is allowed.
    base_rows = monthly.loc[monthly[reference_date].dt.year == 2000, raw_name]
    if len(base_rows) != 12:
        raise ValueError(
            f"{prefix} CPI does not have all 12 observations for common base year 2000."
        )
    base_value = float(base_rows.mean())
    if not math.isfinite(base_value) or base_value <= 0:
        raise ValueError(f"{prefix} CPI common-base value is invalid.")
    monthly[normalized_name] = monthly[raw_name] / base_value * 100.0
    monthly[f"{prefix}_cpi_base_value_2000"] = base_value
    return monthly[
        [
            "month_ord",
            reference_date,
            release_date,
            raw_name,
            normalized_name,
            f"{prefix}_cpi_base_value_2000",
        ]
    ]


def build_macro_vintage_frame(
    releases: dict[str, pd.DataFrame], as_of_date
) -> pd.DataFrame:
    """Build monthly macro history using the latest vintage known at as_of_date.

    CPI reference periods are aligned backward to each spot month. This means
    a CPI observation is usable only after its ALFRED realtime_start date, and
    revisions published after the historical forecast origin are excluded.
    """
    missing = set(SERIES) - set(releases)
    if missing:
        raise ValueError(f"Missing release series: {sorted(missing)}")

    as_of = pd.Timestamp(as_of_date)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_convert("UTC").tz_localize(None)
    as_of = as_of.normalize()

    normalized = {
        name: normalize_release_frame(releases[name], name) for name in SERIES
    }
    spot = _monthly_spot_snapshot(normalized["spot"], as_of)
    us = _monthly_cpi_snapshot(normalized["us_cpi"], as_of, "us")
    ez = _monthly_cpi_snapshot(normalized["ez_cpi"], as_of, "ez")

    if spot.empty:
        raise ValueError("No completed monthly EUR/USD observations are available.")

    frame = spot.sort_values("month_ord")
    frame = pd.merge_asof(
        frame,
        us.sort_values("month_ord"),
        on="month_ord",
        direction="backward",
        allow_exact_matches=True,
    )
    frame = pd.merge_asof(
        frame,
        ez.sort_values("month_ord"),
        on="month_ord",
        direction="backward",
        allow_exact_matches=True,
    )
    required_values = ["spot", "us_cpi", "ez_cpi"]
    frame[required_values] = frame[required_values].apply(
        pd.to_numeric, errors="coerce"
    )
    frame = frame.dropna(subset=required_values).copy()
    levels = frame[required_values].to_numpy(dtype=float)
    if not np.isfinite(levels).all() or (levels <= 0).any():
        raise ValueError("Macro levels must be finite and positive.")

    periods = pd.PeriodIndex(
        year=frame["month_end"].dt.year,
        month=frame["month_end"].dt.month,
        freq="M",
    )
    month_ord = periods.year * 12 + periods.month
    if len(month_ord) > 1 and not np.all(np.diff(month_ord) == 1):
        raise ValueError("Monthly macro history contains missing calendar months.")

    frame["s"] = np.log(frame["spot"])
    frame["p_us"] = np.log(frame["us_cpi"])
    frame["p_ez"] = np.log(frame["ez_cpi"])
    # DEXUSEU is USD per EUR: q = log(S) + log(P_EUR) - log(P_US).
    frame["q"] = frame["s"] + frame["p_ez"] - frame["p_us"]
    frame = frame.set_index("month_end").drop(columns=["month_ord"])
    frame.index.name = "month_end"
    frame.attrs["as_of_date"] = as_of.date().isoformat()
    frame.attrs["vintage_method"] = (
        "ALFRED latest release available on or before each forecast origin"
    )
    frame.attrs["cpi_common_base_year"] = 2000
    frame.attrs["cpi_base_method"] = (
        "US CPI and euro-area HICP independently rebased to 2000 annual mean = 100"
    )
    return frame


def fetch_all_macro_releases(fred) -> dict[str, pd.DataFrame]:
    """Download the full release histories required by the macro engine."""
    result = {}
    for name, series_id in SERIES.items():
        raw = fred.get_series_all_releases(series_id)
        result[name] = normalize_release_frame(raw, name)
    return result

def latest_available_spot_release(
    releases: pd.DataFrame, as_of_date
) -> dict:
    """Return the latest daily EUR/USD spot value known at an as-of date."""
    as_of = pd.Timestamp(as_of_date)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_convert("UTC").tz_localize(None)
    as_of = as_of.normalize()
    normalized = normalize_release_frame(releases, "spot")
    snapshot = _as_of_snapshot(normalized, as_of)
    if snapshot.empty:
        raise ValueError("No EUR/USD spot quote was available at this time.")
    latest = snapshot.sort_values(["date", "realtime_start"]).iloc[-1]
    return {
        "spot": float(latest["value"]),
        "observation_date": latest["date"].date().isoformat(),
        "release_date": latest["realtime_start"].date().isoformat(),
    }
