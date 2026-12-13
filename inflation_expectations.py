"""Research-only retrieval of forward-looking inflation expectations.

US: Philadelphia Fed SPF one-year CPI inflation (median of respondents),
annual-average inflation over the four quarters after the survey quarter.
Euro area: ECB SPF rolling 12-month HICP point-forecast average.

The horizons and aggregation statistics are not identical. This module only
publishes sourced context; it never feeds the production forecast. Promotion
requires a separate, point-in-time walk-forward accuracy test.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from functools import lru_cache
from io import BytesIO, StringIO
import math
import re

import pandas as pd
import requests


PHILLY_INFLATION_URL = (
    "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/"
    "survey-of-professional-forecasters/historical-data/Inflation.xlsx"
    "?hash=0E7FC9E86818CF8A1C512953603AA6D8&sc_lang=en"
)
PHILLY_RELEASE_DATES_URL = (
    "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/"
    "survey-of-professional-forecasters/spf-release-dates.txt"
)
ECB_P12M_URL = (
    "https://data-api.ecb.europa.eu/service/data/SPF/"
    "M.U2.HICP.POINT.P12M.Q.AVG?format=csvdata"
)
ECB_RELEASE_DATES_URL = (
    "https://www.ecb.europa.eu/stats/prices/indic/forecast/shared/files/"
    "SPF_rounds_dates.pdf"
)
ECB_REPORT_BASE = (
    "https://www.ecb.europa.eu/stats/ecb_surveys/"
    "survey_of_professional_forecasters/html/"
)
REQUEST_TIMEOUT_SECONDS = 20


def _get(url: str) -> requests.Response:
    response = requests.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response


def _parse_us_date(value: str) -> date:
    cleaned = value.strip().rstrip("*")
    for fmt in ("%m/%d/%y", "%m/%d/%Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized Philadelphia Fed release date: {value!r}")


def parse_philly_release_dates(text: str) -> dict[str, date]:
    """Parse the official SPF calendar into YYYYQn -> public release date."""
    release_dates: dict[str, date] = {}
    current_year: int | None = None
    pattern = re.compile(
        r"^\s*(?:(?P<year>\d{4})\s+)?Q(?P<quarter>[1-4])\s+"
        r"(?P<deadline>\d{1,2}/\d{1,2}/\d{2,4})\*{0,3}\s+"
        r"(?P<release>\d{1,2}/\d{1,2}/\d{2,4})\*{0,3}"
    )
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        if match.group("year"):
            current_year = int(match.group("year"))
        if current_year is None:
            continue
        quarter = int(match.group("quarter"))
        release_dates[f"{current_year}Q{quarter}"] = _parse_us_date(
            match.group("release")
        )
    return release_dates


def select_latest_philly_expectation(
    observations: pd.DataFrame,
    release_dates: dict[str, date],
    as_of_date: date,
) -> dict:
    """Select the latest actually published one-year CPI expectation."""
    required = {"YEAR", "QUARTER", "INFCPI1YR"}
    if not required.issubset(observations.columns):
        missing = ", ".join(sorted(required - set(observations.columns)))
        raise ValueError(f"Philadelphia SPF workbook is missing columns: {missing}")

    candidates: list[tuple[date, int, int, float]] = []
    for _, row in observations.iterrows():
        try:
            year = int(float(row["YEAR"]))
            quarter = int(float(row["QUARTER"]))
            value = float(row["INFCPI1YR"])
        except (TypeError, ValueError, OverflowError):
            continue
        if quarter not in (1, 2, 3, 4) or not math.isfinite(value):
            continue
        release_date = release_dates.get(f"{year}Q{quarter}")
        if release_date is None or release_date > as_of_date:
            continue
        candidates.append((release_date, year, quarter, value))

    if not candidates:
        raise ValueError(
            "No Philadelphia SPF one-year CPI expectation has a verified "
            "public release date on or before the requested as-of date."
        )

    release_date, year, quarter, value = max(candidates)
    return {
        "available": True,
        "value_pct": float(value),
        "value_decimal": float(value) / 100.0,
        "unit": "percent per annum",
        "survey_round": f"{year}Q{quarter}",
        "release_date": release_date.isoformat(),
        "aggregation": "median of respondents",
        "horizon_definition": (
            "Annual-average CPI inflation over the four quarters following "
            "the survey quarter."
        ),
        "source": "Federal Reserve Bank of Philadelphia Survey of Professional Forecasters",
        "source_url": PHILLY_INFLATION_URL,
        "release_calendar_url": PHILLY_RELEASE_DATES_URL,
    }


def ecb_round_from_p12m_target(target_period: str) -> str:
    """Map ECB P12M target month to survey quarter (12 months after cycle start)."""
    try:
        target = pd.Period(str(target_period), freq="M")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ECB P12M target period: {target_period!r}") from exc
    survey_month = target - 9
    return f"{survey_month.year}Q{survey_month.quarter}"


def parse_ecb_release_dates(document_text: str) -> dict[str, date]:
    """Parse the ECB's official historical SPF publication-date register.

    The register contains one row per survey round, including an explicit
    'not published' state. Its date convention is DD/MM/YYYY.
    """
    pattern = re.compile(
        r"(?P<round>\d{4}Q[1-4])\s+"
        r"(?P<sent>\d{2}/\d{2}/\d{4})\s+"
        r"(?P<deadline>\d{2}/\d{2}/\d{4})\s+"
        r"(?P<release>not\s+published|\d{2}/\d{2}/\d{4})",
        flags=re.IGNORECASE,
    )
    result: dict[str, date] = {}
    for match in pattern.finditer(document_text):
        raw_release = match.group("release").strip()
        if raw_release.lower().replace(" ", "") == "notpublished":
            continue
        result[match.group("round")] = datetime.strptime(
            raw_release, "%d/%m/%Y"
        ).date()
    return result


def validate_ecb_release_calendar(release_dates: dict[str, date]) -> dict[str, date]:
    """Reject truncated/incomplete calendar downloads instead of guessing dates."""
    if len(release_dates) < 50:
        raise ValueError(
            "ECB SPF release-date register yielded too few published rounds; "
            "refusing to infer historical release dates."
        )
    return release_dates


@lru_cache(maxsize=1)
def fetch_ecb_release_calendar() -> dict[str, date]:
    """Download and parse official ECB SPF publication dates once per process."""
    from pypdf import PdfReader

    response = _get(ECB_RELEASE_DATES_URL)
    reader = PdfReader(BytesIO(response.content))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return validate_ecb_release_calendar(parse_ecb_release_dates(text))


def _ecb_report_release_date(round_id: str) -> tuple[date, str]:
    if not re.fullmatch(r"\d{4}Q[1-4]", round_id):
        raise ValueError(f"Invalid ECB SPF round: {round_id!r}")
    report_url = f"{ECB_REPORT_BASE}ecb.spf{round_id.lower()}.en.html"
    html = _get(report_url).text
    patterns = (
        r'<meta[^>]+property="article:published_time"[^>]+content="([^"]+)"',
        r'<meta[^>]+content="([^"]+)"[^>]+property="article:published_time"',
        r'"datePublished"\s*:\s*"([^"]+)"',
    )
    for pattern in patterns:
        match = re.search(pattern, html, flags=re.IGNORECASE)
        if match:
            parsed = pd.to_datetime(match.group(1), errors="coerce", utc=True)
            if not pd.isna(parsed):
                return parsed.date(), report_url
    raise ValueError(f"ECB SPF release date metadata was not found for {round_id}.")


def fetch_latest_ecb_expectation(as_of_date: date) -> dict:
    """Fetch latest ECB P12M HICP consensus using the official round publication date."""
    response = _get(ECB_P12M_URL)
    frame = pd.read_csv(StringIO(response.text))
    required = {"TIME_PERIOD", "OBS_VALUE"}
    if not required.issubset(frame.columns):
        raise ValueError("ECB SPF P12M response is missing TIME_PERIOD or OBS_VALUE.")

    frame = frame.copy()
    frame["target_period"] = frame["TIME_PERIOD"].astype(str)
    frame["value_pct"] = pd.to_numeric(frame["OBS_VALUE"], errors="coerce")
    frame = frame.dropna(subset=["value_pct"]).sort_values("target_period", ascending=False)

    for _, row in frame.iterrows():
        target_period = str(row["target_period"])
        round_id = ecb_round_from_p12m_target(target_period)
        release_date = fetch_ecb_release_calendar().get(round_id)
        if release_date is None or release_date > as_of_date:
            continue
        value = float(row["value_pct"])
        if not math.isfinite(value):
            continue
        return {
            "available": True,
            "value_pct": value,
            "value_decimal": value / 100.0,
            "unit": "percent per annum",
            "survey_round": round_id,
            "release_date": release_date.isoformat(),
            "target_period": target_period,
            "aggregation": "average of respondents' point forecasts",
            "horizon_definition": (
                "HICP point forecast for the target period ending 12 months "
                "after the ECB survey cycle begins."
            ),
            "source": "European Central Bank Survey of Professional Forecasters",
            "source_url": ECB_P12M_URL,
            "release_calendar_url": ECB_RELEASE_DATES_URL,
        }
    raise ValueError(
        "No ECB SPF P12M observation has a verified report release date "
        "on or before the requested as-of date."
    )


@lru_cache(maxsize=1)
def fetch_current_expectations(cache_buster: str) -> dict:
    """Return current survey snapshots; cache_buster is an API-supplied UTC hour."""
    as_of_date = datetime.now(timezone.utc).date()
    sources: dict[str, dict] = {}

    try:
        workbook_response = _get(PHILLY_INFLATION_URL)
        calendar_response = _get(PHILLY_RELEASE_DATES_URL)
        observations = pd.read_excel(
            BytesIO(workbook_response.content),
            sheet_name=0,
            engine="openpyxl",
        )
        release_dates = parse_philly_release_dates(calendar_response.text)
        sources["us_philly_spf"] = select_latest_philly_expectation(
            observations, release_dates, as_of_date
        )
    except Exception as exc:
        sources["us_philly_spf"] = {
            "available": False,
            "error": str(exc)[:240],
            "source": "Federal Reserve Bank of Philadelphia SPF",
            "source_url": PHILLY_INFLATION_URL,
        }

    try:
        sources["euro_ecb_spf"] = fetch_latest_ecb_expectation(as_of_date)
    except Exception as exc:
        sources["euro_ecb_spf"] = {
            "available": False,
            "error": str(exc)[:240],
            "source": "European Central Bank SPF",
            "source_url": ECB_P12M_URL,
        }

    us = sources["us_philly_spf"]
    euro = sources["euro_ecb_spf"]
    comparison_available = us.get("available") is True and euro.get("available") is True
    gap = (
        float(us["value_pct"]) - float(euro["value_pct"])
        if comparison_available else None
    )
    status = "available" if comparison_available else (
        "partial" if any(item.get("available") for item in sources.values())
        else "unavailable"
    )
    return {
        "status": status,
        "research_only": True,
        "production_forecast_input": False,
        "as_of_date": as_of_date.isoformat(),
        "sources": sources,
        "indicative_gap_pp": gap,
        "comparability": {
            "same_unit": True,
            "same_aggregation": False,
            "same_horizon_definition": False,
            "warning": (
                "Do not interpret the cross-survey gap as a directly comparable "
                "inflation differential: the US series is a median annual-average "
                "four-quarter forecast, while the euro-area series is an average "
                "of point forecasts for a target month. This research panel is not "
                "used by the live forecast."
            ),
        },
        "validation": {
            "status": "not_yet_tested",
            "promotion_rule": (
                "Keep outside production until point-in-time walk-forward evaluation "
                "shows stable out-of-sample improvement against a random-walk baseline."
            ),
        },
    }
