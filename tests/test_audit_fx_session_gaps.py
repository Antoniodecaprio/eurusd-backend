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


def test_sunday_reopen_is_not_a_missing_fx_candle_in_winter():
    # Sunday 20:00 UTC is 15:00 New York; the market reopens at 17:00
    # New York (22:00 UTC in winter).
    report = audit_frame(_frame(["2024-01-07T20:00:00Z", "2024-01-07T22:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 0
    assert report["missing_expected_session_hours"] == 0


def test_sunday_reopen_is_dst_aware():
    # On this date New York is on daylight time: 17:00 EDT is 21:00 UTC.
    report = audit_frame(_frame(["2024-03-10T20:00:00Z", "2024-03-10T21:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 0
    assert report["missing_expected_session_hours"] == 0


def test_missing_weekday_candle_remains_a_training_blocker():
    report = audit_frame(_frame(["2024-01-09T10:00:00Z", "2024-01-09T12:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 1
    assert report["missing_expected_session_hours"] == 1


def test_weekend_closure_does_not_hide_missing_sunday_reopen_candle():
    # Friday 16:00 New York to Monday 18:00 New York skips the Sunday 17:00
    # reopen candle, which must be counted even though elapsed time >24h.
    report = audit_frame(_frame(["2024-01-05T21:00:00Z", "2024-01-08T23:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 1
    assert report["missing_expected_session_hours"] >= 1
