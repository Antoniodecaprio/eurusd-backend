"""Point-in-time reconstruction of monthly EUR/USD macro observations.

FRED/ALFRED release rows carry both the observation date and the date from
which a vintage became available. Each historical origin is reconstructed
using only releases whose realtime_start is on or before that origin.
"""
from __future__ import annotations


import math

import numpy as np
import pandas as pd
import requests


SERIES = {
    "spot": "DEXUSEU",
    "us_cpi": "CPIAUCNS",
}
EUROSTAT_HICP_DATASET = "prc_hicp_fpd"
EUROSTAT_HICP_PARAMS = {
    "lang": "en",
    "freq": "M",
    "unit": "I15",
    "release": "FIN",
    "geo": "EA",
    "coicop18": "TOTAL",
}
COMMON_BASE_YEAR = 1996
EUROSTAT_RELEASE_LAG_DAYS = 35
MAX_CPI_REFERENCE_AGE_MONTHS = 4



def _parse_eurostat_jsonstat(payload: dict, dataset_id: str) -> pd.DataFrame:
    """Decode a filtered one-series Eurostat JSON-stat response."""
    dimensions = payload.get("id", [])
    sizes = payload.get("size", [])
    values = payload.get("value", [])
    if not dimensions or not sizes or "time" not in dimensions:
        raise ValueError(f"{dataset_id}: missing JSON-stat dimensions.")
    if len(dimensions) != len(sizes):
        raise ValueError(f"{dataset_id}: dimension-size mismatch.")
    if math.prod(sizes) == 0 or not values:
        raise ValueError(f"{dataset_id}: no data returned.")

    time_position = dimensions.index("time")
    if any(size != 1 for i, size in enumerate(sizes) if i != time_position):
        raise ValueError(f"{dataset_id}: filters did not reduce the response to one time series.")
    time_category = (
        payload.get("dimension", {})
        .get("time", {})
        .get("category", {})
    )
    time_index = time_category.get("index", {})
    if not time_index:
        raise ValueError(f"{dataset_id}: time categories are missing.")
    time_codes = [None] * sizes[time_position]
    for code, index in time_index.items():
        index = int(index)
        if index < 0 or index >= len(time_codes):
            raise ValueError(f"{dataset_id}: invalid time category index.")
        time_codes[index] = str(code)
    if any(code is None for code in time_codes):
        raise ValueError(f"{dataset_id}: incomplete time category map.")

    if isinstance(values, dict):
        value_items = sorted(
            ((int(index), value) for index, value in values.items()),
            key=lambda item: item[0],
        )
    elif isinstance(values, list):
        value_items = list(enumerate(values))
    else:
        raise ValueError(f"{dataset_id}: unsupported JSON-stat value encoding.")

    total_cells = math.prod(sizes)
    if any(index < 0 or index >= total_cells for index, _ in value_items):
        raise ValueError(f"{dataset_id}: observation index outside dimensions.")

    stride = math.prod(sizes[time_position + 1:])
    rows = []
    for flat_index, raw_value in value_items:
        if raw_value is None:
            continue
        period_index = (flat_index // stride) % sizes[time_position]
        period = pd.Period(time_codes[period_index], freq="M")
        value = float(raw_value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{dataset_id}: invalid HICP index value.")
        reference_date = period.to_timestamp(how="start")
        month_end = (reference_date + pd.offsets.MonthEnd(0)).normalize()
        # Dataset stores first-published values, not the exact release date.
        # Use a conservative 35-calendar-day availability proxy to avoid
        # exposing a monthly HICP observation too early in historical replay.
        release_proxy = month_end + pd.Timedelta(days=EUROSTAT_RELEASE_LAG_DAYS)
        rows.append({
            "date": reference_date,
            "realtime_start": release_proxy,
            "value": value,
        })

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"{dataset_id}: no non-missing HICP observations.")
    frame = frame.drop_duplicates("date", keep="last").sort_values("date")
    expected_periods = pd.period_range(
        frame["date"].min(), frame["date"].max(), freq="M"
    )
    actual_periods = pd.PeriodIndex(frame["date"], freq="M")
    if not actual_periods.equals(expected_periods):
        missing = expected_periods.difference(actual_periods)
        raise ValueError(
            f"{dataset_id}: internal monthly HICP gaps: "
            f"{[str(period) for period in missing[:12]]}"
        )
    return frame.reset_index(drop=True)


def fetch_eurostat_hicp_releases(
    session=requests, timeout: int = 90
) -> pd.DataFrame:
    """Fetch first-published euro-area HICP with a conservative release proxy."""
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/"
        f"statistics/1.0/data/{EUROSTAT_HICP_DATASET}"
    )
    response = session.get(url, params=EUROSTAT_HICP_PARAMS, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    return _parse_eurostat_jsonstat(payload, EUROSTAT_HICP_DATASET)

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
    month_starts = pd.to_datetime(
        {
            "year": monthly["date"].dt.year,
            "month": monthly["date"].dt.month,
            "day": 1,
        }
    )
    monthly["month_end"] = (
        month_starts + pd.offsets.MonthEnd(0)
    ).dt.normalize()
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
    # Rebase both price indices to their own 1996 calendar-year average (=100)
    # using only values available at this forecast origin. This removes their
    # published index reference-year differences without changing inflation.
    base_rows = monthly.loc[monthly[reference_date].dt.year == COMMON_BASE_YEAR, raw_name]
    if len(base_rows) != 12:
        raise ValueError(
            f"{prefix} CPI does not have all 12 observations for common base year {COMMON_BASE_YEAR}."
        )
    base_value = float(base_rows.mean())
    if not math.isfinite(base_value) or base_value <= 0:
        raise ValueError(f"{prefix} CPI common-base value is invalid.")
    monthly[normalized_name] = monthly[raw_name] / base_value * 100.0
    monthly[f"{prefix}_cpi_base_value_1996"] = base_value
    return monthly[
        [
            "month_ord",
            reference_date,
            release_date,
            raw_name,
            normalized_name,
            f"{prefix}_cpi_base_value_1996",
        ]
    ]


def build_macro_vintage_frame(
    releases: dict[str, pd.DataFrame], as_of_date
) -> pd.DataFrame:
    """Build monthly macro history using the latest vintage known at as_of_date.

    CPI reference periods are aligned backward to each spot month. US CPI uses
    ALFRED release vintages; Euro-area HICP uses first-published Eurostat values
    and a conservative 35-day publication availability proxy.
    """
    required_releases = set(SERIES) | {"ez_cpi"}
    missing = required_releases - set(releases)
    if missing:
        raise ValueError(f"Missing release series: {sorted(missing)}")

    as_of = pd.Timestamp(as_of_date)
    if as_of.tzinfo is not None:
        as_of = as_of.tz_convert("UTC").tz_localize(None)
    as_of = as_of.normalize()

    normalized = {
        name: normalize_release_frame(releases[name], name)
        for name in required_releases
    }
    spot = _monthly_spot_snapshot(normalized["spot"], as_of)
    us = _monthly_cpi_snapshot(normalized["us_cpi"], as_of, "us")
    ez = _monthly_cpi_snapshot(normalized["ez_cpi"], as_of, "ez")

    if spot.empty:
        raise ValueError("No completed monthly EUR/USD observations are available.")

    # Both national price indices must refer to the same calendar month.
    # At a historical origin the release calendars differ, so first intersect
    # the available months and then carry the latest common pair backward.
    cpi_pair = us.merge(
        ez,
        on="month_ord",
        how="inner",
        validate="one_to_one",
    ).sort_values("month_ord")
    if cpi_pair.empty:
        raise ValueError("No common US/euro-area CPI reference months are available.")
    latest_cpi_reference = pd.Timestamp(
        cpi_pair.iloc[-1]["us_cpi_reference_date"]
    )
    cpi_reference_age_months = (
        (as_of.year - latest_cpi_reference.year) * 12
        + as_of.month - latest_cpi_reference.month
    )
    if cpi_reference_age_months < 0 or cpi_reference_age_months > MAX_CPI_REFERENCE_AGE_MONTHS:
        raise ValueError(
            "Latest common CPI reference month is stale or future-dated "
            f"({cpi_reference_age_months} months old)."
        )
    paired_periods = pd.PeriodIndex(cpi_pair["us_cpi_reference_date"], freq="M")
    expected_paired = pd.period_range(
        paired_periods.min(), paired_periods.max(), freq="M"
    )
    if not paired_periods.equals(expected_paired):
        raise ValueError("Common US/euro-area CPI history contains missing months.")

    frame = pd.merge_asof(
        spot.sort_values("month_ord"),
        cpi_pair,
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

    periods = frame["month_end"].dt.to_period("M")
    month_ord = periods.dt.year * 12 + periods.dt.month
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
        "DEXUSEU and US CPI: ALFRED release vintages; euro-area HICP: " 
        "Eurostat first-published values with a conservative 35-day release-date proxy"
    )
    frame.attrs["cpi_common_base_year"] = COMMON_BASE_YEAR
    frame.attrs["cpi_base_method"] = (
        "US CPI and euro-area HICP independently rebased to 1996 annual mean = 100"
    )
    frame.attrs["eurostat_hicp_dataset"] = EUROSTAT_HICP_DATASET
    frame.attrs["eurostat_release_lag_days"] = EUROSTAT_RELEASE_LAG_DAYS
    frame.attrs["cpi_reference_month"] = latest_cpi_reference.strftime("%Y-%m")
    frame.attrs["cpi_reference_age_months"] = int(cpi_reference_age_months)
    return frame


def fetch_all_macro_releases(fred) -> dict[str, pd.DataFrame]:
    """Download the full release histories required by the macro engine."""
    result = {}
    for name, series_id in SERIES.items():
        raw = fred.get_series_all_releases(series_id)
        result[name] = normalize_release_frame(raw, name)
    result["ez_cpi"] = fetch_eurostat_hicp_releases()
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
