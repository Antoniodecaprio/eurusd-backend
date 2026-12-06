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


import hashlib
import json


def _write_audited_csv(tmp_path, *, gap=False):
    index = pd.date_range("2026-01-01", periods=4, freq="h", tz="UTC")
    if gap:
        index = index.delete(2)
    frame = pd.DataFrame({
        "datetime": index,
        "Open": [1.08] * len(index),
        "High": [1.081] * len(index),
        "Low": [1.079] * len(index),
        "Close": [1.0805] * len(index),
    })
    path = tmp_path / "history.csv"
    frame.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "source_label": "Twelve Data",
        "source_endpoint": "https://api.twelvedata.com/time_series",
        "symbol": "EUR/USD",
        "timeframe": "H1",
        "rows": len(frame),
        "start_utc": index[0].isoformat(),
        "end_utc": index[-1].isoformat(),
        "completed_candles_only": True,
        "independence_verified": False,
        "csv_sha256": digest,
    }
    path.with_suffix(".csv.manifest.json").write_text(json.dumps(manifest))
    return path


def test_audit_csv_requires_matching_acquisition_manifest(tmp_path):
    from audit_eurusd_h1 import audit_csv

    path = _write_audited_csv(tmp_path)
    report = audit_csv(str(path))
    assert report["manifest"]["status"] == "verified"
    assert report["training_ready"] is True
    assert report["manifest"]["independence_verified"] is False
    manifest_path = path.with_suffix(".csv.manifest.json")
    assert report["manifest"]["manifest_sha256"] == hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()


def test_audit_csv_fails_closed_without_manifest_or_on_hash_mismatch(tmp_path):
    from audit_eurusd_h1 import audit_csv

    path = _write_audited_csv(tmp_path)
    path.with_suffix(".csv.manifest.json").unlink()
    missing = audit_csv(str(path))
    assert missing["status"] == "failed"
    assert missing["training_ready"] is False

    path = _write_audited_csv(tmp_path)
    path.with_suffix(".csv.manifest.json").write_text(
        json.dumps({"csv_sha256": "0" * 64})
    )
    mismatch = audit_csv(str(path))
    assert mismatch["status"] == "failed"
    assert "csv_sha256" in mismatch["manifest"]["failed_checks"]


def test_audit_csv_blocks_training_on_intraday_gaps(tmp_path):
    from audit_eurusd_h1 import audit_csv

    path = _write_audited_csv(tmp_path, gap=True)
    report = audit_csv(str(path))
    assert report["status"] == "warning"
    assert report["training_ready"] is True
    assert report["usable_for_research"] is True
    assert "unresolved_intraday_gaps" not in report["training_blockers"]


def test_audit_csv_rejects_non_object_manifest(tmp_path):
    from audit_eurusd_h1 import audit_csv

    path = _write_audited_csv(tmp_path)
    path.with_suffix(".csv.manifest.json").write_text("[]")
    report = audit_csv(str(path))
    assert report["status"] == "failed"
    assert report["training_ready"] is False
    assert any("JSON object" in error for error in report["errors"])


def test_audit_csv_reports_fractional_hour_timestamp_gaps_as_warning(tmp_path):
    from audit_eurusd_h1 import audit_csv

    path = _write_audited_csv(tmp_path)
    frame = pd.read_csv(path)
    frame.loc[2, "datetime"] = "2026-01-01T02:15:00+00:00"
    frame.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = path.with_suffix(".csv.manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["csv_sha256"] = digest
    manifest["end_utc"] = "2026-01-01T03:00:00+00:00"
    manifest_path.write_text(json.dumps(manifest))
    report = audit_csv(str(path))
    assert report["manifest"]["status"] == "verified", report["manifest"]
    assert report["short_gap_count"] == 1
    assert report["training_ready"] is True
    assert report["usable_for_research"] is True
    assert report["non_hour_aligned_timestamps"] == 1


def test_audit_csv_sorts_unsorted_input_for_analysis(tmp_path):
    from audit_eurusd_h1 import audit_csv

    path = _write_audited_csv(tmp_path)
    frame = pd.read_csv(path).iloc[[0, 2, 1, 3]]
    frame.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = path.with_suffix(".csv.manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["csv_sha256"] = digest
    manifest_path.write_text(json.dumps(manifest))
    report = audit_csv(str(path))
    assert report["input_was_sorted"] is False
    assert report["training_ready"] is True
    assert report["rows_unique_sorted"] == 4
    assert report["usable_for_research"] is True
    assert any("not sorted" in warning for warning in report["warnings"])


def test_audit_csv_reports_non_hour_aligned_candles_without_blocking(tmp_path):
    from audit_eurusd_h1 import audit_csv

    path = _write_audited_csv(tmp_path)
    frame = pd.read_csv(path)
    frame.loc[2, "datetime"] = "2026-01-01T02:15:00+00:00"
    frame.to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path = path.with_suffix(".csv.manifest.json")
    manifest = json.loads(manifest_path.read_text())
    manifest["csv_sha256"] = digest
    manifest["end_utc"] = "2026-01-01T03:00:00+00:00"
    manifest_path.write_text(json.dumps(manifest))
    report = audit_csv(str(path))
    assert report["non_hour_aligned_timestamps"] == 1
    assert report["training_ready"] is True
    assert report["usable_for_research"] is True
    assert report["non_hour_aligned_timestamps"] == 1
