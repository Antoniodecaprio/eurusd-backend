import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_eurusd_h1 import audit_frame


def test_audit_distinguishes_weekend_closure_from_intraday_gap():
    index = pd.to_datetime([
        "2026-01-02 18:00:00Z",
        "2026-01-02 20:00:00Z",  # one missing intraday candle
        "2026-01-04 22:00:00Z",  # weekend closure, not counted as missing hours
        "2026-01-04 23:00:00Z",
    ])
    frame = pd.DataFrame({
        "Open": [1.08, 1.081, 1.082, 1.083],
        "High": [1.081, 1.082, 1.083, 1.084],
        "Low": [1.079, 1.080, 1.081, 1.082],
        "Close": [1.0805, 1.0815, 1.0825, 1.0835],
    }, index=index)
    report = audit_frame(frame)
    assert report["status"] == "warning"
    assert report["estimated_missing_intraday_hours"] == 1
    assert report["long_closure_count"] == 1
    assert report["max_long_closure_hours"] > 24


def test_audit_flags_duplicate_and_invalid_ohlc_rows():
    index = pd.to_datetime([
        "2026-01-01 00:00:00Z",
        "2026-01-01 00:00:00Z",
    ])
    frame = pd.DataFrame({
        "Open": [1.08, 1.08],
        "High": [1.07, 1.081],
        "Low": [1.079, 1.079],
        "Close": [1.081, 1.080],
    }, index=index)
    report = audit_frame(frame)
    assert report["status"] == "failed"
    assert report["duplicate_timestamp_rows"] == 2
    assert report["invalid_ohlc_geometry_rows"] >= 1


def test_audit_rejects_infinite_ohlc_prices():
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
    frame = pd.DataFrame({
        "Open": [1.08, 1.08],
        "High": [1.081, float("inf")],
        "Low": [1.079, 1.079],
        "Close": [1.0805, 1.0805],
    }, index=index)
    report = audit_frame(frame)
    assert report["status"] == "failed"
    assert report["nonfinite_ohlc_rows"] == 1
    assert any("non-finite" in error for error in report["errors"])
