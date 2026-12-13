from datetime import date

import pandas as pd
import pytest

from inflation_expectations import (
    ecb_round_from_p12m_target,
    parse_ecb_release_dates,
    validate_ecb_release_calendar,
    parse_philly_release_dates,
    select_latest_philly_expectation,
)


def test_philly_release_calendar_parses_year_and_continuation_quarters():
    calendar = """
2026 Q1             3/2/26**            3/6/26**
     Q2             5/12/26             5/15/26
     Q3             8/11/26             8/14/26
     Q4             11/11/26            11/16/26
"""
    releases = parse_philly_release_dates(calendar)
    assert releases["2026Q1"] == date(2026, 3, 6)
    assert releases["2026Q4"] == date(2026, 11, 16)


def test_philly_selection_never_uses_a_survey_before_public_release():
    observations = pd.DataFrame({
        "YEAR": [2026, 2026],
        "QUARTER": [3, 4],
        "INFCPI1YR": [2.4303, 2.4361],
    })
    releases = {
        "2026Q3": date(2026, 8, 14),
        "2026Q4": date(2026, 11, 16),
    }

    before_q4 = select_latest_philly_expectation(
        observations, releases, date(2026, 10, 1)
    )
    after_q4 = select_latest_philly_expectation(
        observations, releases, date(2026, 12, 13)
    )
    assert before_q4["survey_round"] == "2026Q3"
    assert before_q4["value_pct"] == pytest.approx(2.4303)
    assert after_q4["survey_round"] == "2026Q4"
    assert after_q4["value_pct"] == pytest.approx(2.4361)
    assert after_q4["aggregation"] == "median of respondents"


def test_philly_selection_fails_closed_when_nothing_was_released():
    observations = pd.DataFrame({
        "YEAR": [2027],
        "QUARTER": [1],
        "INFCPI1YR": [2.1],
    })
    with pytest.raises(ValueError, match="No Philadelphia SPF"):
        select_latest_philly_expectation(observations, {}, date(2026, 12, 13))


def test_ecb_p12m_target_period_maps_to_correct_survey_round():
    assert ecb_round_from_p12m_target("2027-09") == "2026Q4"
    assert ecb_round_from_p12m_target("2027-06") == "2026Q3"


def test_ecb_p12m_rejects_invalid_target_period():
    with pytest.raises(ValueError, match="Invalid ECB P12M"):
        ecb_round_from_p12m_target("not-a-month")



def test_ecb_release_register_parses_historical_rounds_and_skips_unpublished():
    text = """
European Central Bank Survey of Professional Forecasters (SPF)
SPF round Questionnaire sent out Deadline to reply Results published
1999Q1 05/02/1999 12/02/1999 not published
1999Q4 27/10/1999 03/11/1999 09/12/1999
2000Q1 02/02/2000 09/02/2000 09/03/2000
2026Q4 02/10/2026 07/10/2026 30/10/2026
"""
    result = parse_ecb_release_dates(text)
    assert "1999Q1" not in result
    assert result["1999Q4"] == date(1999, 12, 9)
    assert result["2000Q1"] == date(2000, 3, 9)
    assert result["2026Q4"] == date(2026, 10, 30)


def test_ecb_release_register_fails_closed_on_truncated_document():
    partial = parse_ecb_release_dates(
        "1999Q4 27/10/1999 03/11/1999 09/12/1999"
    )
    with pytest.raises(ValueError, match="too few published rounds"):
        validate_ecb_release_calendar(partial)
