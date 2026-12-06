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


def test_sunday_reopen_is_not_a_missing_provider_candle_in_winter():
    report = audit_frame(_frame(["2024-01-07T20:00:00Z", "2024-01-07T22:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 0
    assert report["missing_expected_session_hours"] == 0


def test_sunday_reopen_is_not_a_missing_provider_candle_during_dst():
    report = audit_frame(_frame(["2024-03-10T20:00:00Z", "2024-03-10T21:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 0
    assert report["missing_expected_session_hours"] == 0


def test_missing_weekday_candle_remains_a_training_blocker():
    report = audit_frame(_frame(["2024-01-09T10:00:00Z", "2024-01-09T12:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 1
    assert report["missing_expected_session_hours"] == 1


def test_long_weekend_closure_is_not_inferred_to_contain_missing_bars():
    # Sunday reopen timing is not stable in this provider's historical series.
    # A long weekend interval is therefore reported separately, not guessed.
    report = audit_frame(_frame(["2024-01-05T21:00:00Z", "2024-01-08T23:00:00Z"]))
    assert report["unresolved_session_gap_count"] == 0
    assert report["missing_expected_session_hours"] == 0
