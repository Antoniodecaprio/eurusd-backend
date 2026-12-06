"""Regression tests for calendar boundaries in the EUR/USD H1 audit.

These tests verify timestamp arithmetic only; they do not define market holidays.
"""
import pandas as pd

from audit_eurusd_h1 import audit_frame


def _frame(timestamps):
    index = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    return pd.DataFrame(
        {
            "Open": [1.08] * len(index),
            "High": [1.09] * len(index),
            "Low": [1.07] * len(index),
            "Close": [1.085] * len(index),
        },
        index=index,
    )


def test_leap_day_is_a_real_calendar_day_not_a_365_day_rollover():
    report = audit_frame(_frame([
        "2024-02-29T10:00:00Z",
        "2024-02-29T12:00:00Z",
    ]))
    assert report["unresolved_session_gap_count"] == 1
    assert report["missing_expected_session_hours"] == 1


def test_year_boundary_uses_elapsed_utc_hours():
    report = audit_frame(_frame([
        "2023-12-29T14:00:00Z",
        "2024-01-01T14:00:00Z",
    ]))
    # This is a long interval across a weekend, not a one-hour or 365-day wrap.
    assert report["long_closure_count"] == 1
    assert report["unresolved_session_gap_count"] == 0


def test_spring_dst_transition_does_not_create_a_missing_utc_hour():
    report = audit_frame(_frame([
        "2024-03-10T06:00:00Z",
        "2024-03-10T07:00:00Z",
    ]))
    assert report["unresolved_session_gap_count"] == 0
    assert report["missing_expected_session_hours"] == 0


def test_fall_dst_transition_does_not_duplicate_a_utc_hour():
    report = audit_frame(_frame([
        "2024-11-03T05:00:00Z",
        "2024-11-03T06:00:00Z",
    ]))
    assert report["unresolved_session_gap_count"] == 0
    assert report["missing_expected_session_hours"] == 0


def test_leap_year_rollover_does_not_change_hourly_interval_length():
    before = pd.Timestamp("2024-02-29T23:00:00Z")
    after = pd.Timestamp("2024-03-01T00:00:00Z")
    assert (after - before).total_seconds() == 3600
