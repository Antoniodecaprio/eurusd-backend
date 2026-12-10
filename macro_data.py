"""Point-in-time macro data reconstruction from ALFRED releases."""
from __future__ import annotations
from typing import Mapping
import numpy as np
import pandas as pd

SERIES_IDS = {"spot": "DEXUSEU", "us_cpi": "CPIAUCSL", "ez_cpi": "CP0000EZCCM086NEST"}

def _release_frame(value: pd.DataFrame, series_id: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(f"{series_id} releases must be a pandas DataFrame.")
    frame = value.copy()
    aliases = {str(c).strip().lower(): c for c in frame.columns}
    date_col = aliases.get("date") or aliases.get("observation_date")
    release_col = aliases.get("realtime_start") or aliases.get("release_date")
    end_col = aliases.get("realtime_end")
    value_col = aliases.get("value")
    if date_col is None or release_col is None or value_col is None:
        raise ValueError(f"{series_id} requires date, realtime_start and value.")
    rename = {date_col: "date", release_col: "realtime_start", value_col: "value"}
    if end_col is not None:
        rename[end_col] = "realtime_end"
    frame = frame.rename(columns=rename)
    keep = ["date", "realtime_start", "value"]
    if "realtime_end" in frame.columns:
        keep.append("realtime_end")
    frame = frame[keep]
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.tz_localize(None)
    frame["realtime_start"] = pd.to_datetime(frame["realtime_start"], errors="coerce").dt.tz_localize(None)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    if "realtime_end" in frame.columns:
        # FRED uses 9999-12-31 for an open-ended current vintage. That date is
        # outside pandas' nanosecond timestamp range, so normalize it to max.
        end_text = frame["realtime_end"].astype(str).str.strip()
        end_text = end_text.mask(end_text.eq("9999-12-31"), "2262-04-11")
        frame["realtime_end"] = pd.to_datetime(end_text, errors="coerce").dt.tz_localize(None)
        if frame["realtime_end"].isna().any():
            raise ValueError(f"{series_id} contains invalid realtime_end values.")
        if (frame["realtime_end"] < frame["realtime_start"]).any():
            raise ValueError(f"{series_id} contains reversed real-time validity windows.")
    frame = frame.dropna(subset=["date", "realtime_start", "value"])
    frame = frame[np.isfinite(frame["value"].to_numpy(dtype=float))]
    frame = frame[frame["value"] > 0]
    return frame.sort_values(["date", "realtime_start"], kind="stable")

def _latest_vintage(frame: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    if "realtime_end" in frame.columns:
        available = frame[
            (frame["realtime_start"] <= as_of) &
            (frame["realtime_end"] >= as_of)
        ]
    else:
        # Backward-compatible path for local fixtures predating realtime_end.
        available = frame[frame["realtime_start"] <= as_of]
    if available.empty:
        return available
    return available.drop_duplicates(subset=["date"], keep="last").sort_values("date")

def spot_month_availability_dates(spot_releases: pd.DataFrame) -> pd.Series:
    """Return when each DEXUSEU reference month became fully observable.

    For every daily observation, use its first recorded realtime_start, then
    take the latest such date within the calendar month. This avoids treating
    a partial monthly FX average as complete when FRED publishes the final
    daily observations after month-end.
    """
    frame = _release_frame(spot_releases, SERIES_IDS["spot"])
    if frame.empty:
        raise ValueError("DEXUSEU has no usable observations for availability checks.")
    first_publication = (
        frame.sort_values(["date", "realtime_start"], kind="stable")
        .drop_duplicates(subset=["date"], keep="first")
        .copy()
    )
    first_publication["month"] = first_publication["date"].dt.to_period("M")
    availability = first_publication.groupby("month")["realtime_start"].max()
    availability.index = availability.index.to_timestamp("M")
    availability.name = "available_at"
    return availability.sort_index()


def _monthly_aggregate(series: pd.Series, method: str) -> pd.Series:
    if series.empty:
        return series
    grouped = series.groupby(series.index.to_period("M"))
    result = grouped.mean() if method == "mean" else grouped.last()
    result.index = result.index.to_timestamp("M")
    return result

def rebase_cpi_indices(us_cpi: pd.Series, euro_cpi: pd.Series, base_month: str = "2015-01") -> tuple[pd.Series, pd.Series]:
    """Rebase both CPI indices to 100 in the same reference month."""
    period = pd.Period(base_month, freq="M")
    def base_value(series: pd.Series, name: str) -> float:
        values = pd.Series(series).copy()
        values.index = pd.to_datetime(values.index).to_period("M")
        match = values[values.index == period].dropna()
        if match.empty or not np.isfinite(float(match.iloc[-1])) or float(match.iloc[-1]) <= 0:
            raise ValueError(f"{name} has no positive observation for common CPI base month {base_month}.")
        return float(match.iloc[-1])
    us_base = base_value(us_cpi, "US CPI")
    euro_base = base_value(euro_cpi, "Euro-area HICP")
    return pd.Series(us_cpi, dtype=float) / us_base * 100.0, pd.Series(euro_cpi, dtype=float) / euro_base * 100.0


def monthly_gap_diagnostics(series: Mapping[str, pd.Series], start: str = "1999-01-31") -> dict:
    """Describe source-level monthly gaps without filling or rejecting observations."""
    normalized = {}
    for name, values in series.items():
        item = pd.Series(values).copy()
        item.index = pd.to_datetime(item.index).to_period("M").to_timestamp("M")
        normalized[name] = item.dropna()
    if not normalized or all(item.empty for item in normalized.values()):
        return {"status": "unavailable", "missing_months_by_source": {}, "note": "No monthly observations available."}
    # Anchor expected months to observed FX spot; CPI series may extend beyond
    # the latest completed FX month and must not create false trailing gaps.
    if "spot" in normalized and not normalized["spot"].empty:
        last = normalized["spot"].index.max()
    else:
        last = max(item.index.max() for item in normalized.values() if not item.empty)
    expected = pd.period_range(pd.Timestamp(start).to_period("M"), last.to_period("M"), freq="M")
    missing = {}
    counts = {}
    for name, item in normalized.items():
        observed = set(item.index.to_period("M"))
        absent = [str(period) for period in expected if period not in observed]
        missing[name] = absent
        counts[name] = int(len(item))
    any_missing = any(missing.values())
    return {
        "status": "gaps_detected" if any_missing else "continuous",
        "expected_month_count": int(len(expected)),
        "source_observation_counts": counts,
        "missing_month_count_by_source": {name: len(values) for name, values in missing.items()},
        "missing_months_by_source": missing,
        "policy": "Missing months are reported and omitted from aligned calculations; no interpolation or forward-fill is applied.",
    }

def build_macro_vintage_frame(releases: Mapping[str, pd.DataFrame], as_of_date=None) -> pd.DataFrame:
    """Select only revisions released by as_of_date and align lagged CPI to spot months."""
    if not isinstance(releases, Mapping):
        raise TypeError("releases must map FRED series IDs to DataFrames.")
    if as_of_date is None:
        as_of = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    else:
        as_of = pd.Timestamp(as_of_date)
        if as_of.tzinfo is not None:
            as_of = as_of.tz_convert("UTC").tz_localize(None)
        as_of = as_of.normalize()
    missing = [sid for sid in SERIES_IDS.values() if sid not in releases]
    if missing:
        raise ValueError(f"Missing required FRED release series: {missing}")
    vintages = {key: _latest_vintage(_release_frame(releases[sid], sid), as_of)
                for key, sid in SERIES_IDS.items()}
    if any(vintages[key].empty for key in SERIES_IDS):
        raise ValueError("No usable macro releases at requested origin.")
    spot = _monthly_aggregate(vintages["spot"].set_index("date")["value"], "mean")
    us = _monthly_aggregate(vintages["us_cpi"].set_index("date")["value"], "last")
    ez = _monthly_aggregate(vintages["ez_cpi"].set_index("date")["value"], "last")
    us.index = us.index + pd.offsets.MonthEnd(1)
    ez.index = ez.index + pd.offsets.MonthEnd(1)
    # Normalize CPI independently of the FX spot join: a missing DEXUSEU
    # observation in the reference month must not change the CPI scale.
    # January-2015 CPI is aligned to February-2015 by the lag convention.
    cpi_base_available = (
        pd.Period("2015-02", freq="M") in us.index.to_period("M")
        and pd.Period("2015-02", freq="M") in ez.index.to_period("M")
    )
    if cpi_base_available:
        us, ez = rebase_cpi_indices(us, ez, "2015-02")
        cpi_base_month = "2015-01"
    else:
        cpi_base_month = None

    frame = pd.concat([spot.rename("spot"), us.rename("us_cpi"), ez.rename("ez_cpi")], axis=1)
    frame = frame.sort_index().dropna()
    frame = frame[frame.index <= as_of]
    if frame.empty:
        raise ValueError("No aligned spot and lagged CPI observations at this origin.")
    values = frame[["spot", "us_cpi", "ez_cpi"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Aligned spot and CPI values must be finite and positive.")
    # Pre-base historical origins retain the native index scale. Rebasing is
    # a constant offset and does not change relative movements or forecasts.
    frame.attrs["cpi_base_month"] = cpi_base_month
    frame["q"] = np.log(frame["spot"]) + np.log(frame["ez_cpi"]) - np.log(frame["us_cpi"])
    frame.index.name = "observation_month"
    return frame
