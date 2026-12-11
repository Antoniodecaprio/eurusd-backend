import pandas as pd
import pytest

from forecast_scoring import score_matured_forecasts


def _records():
    origins = pd.date_range("2026-01-01", periods=40, freq="3D", tz="UTC")
    return [
        {
            "forecast_id": f"f{i}",
            "forecast_origin_utc": origin.isoformat(),
            "target_time_utc": (origin + pd.Timedelta(hours=72)).isoformat(),
            "realized_time_utc": (origin + pd.Timedelta(hours=90)).isoformat(),
            "horizon_candles": 72,
            "origin_price": 1.10,
            "target_price": 1.11 if i % 2 else 1.09,
            "probability_up": 0.9 if i % 2 else 0.1,
        }
        for i, origin in enumerate(origins)
    ]


def test_scores_only_forecasts_that_have_matured():
    records = _records()
    result = score_matured_forecasts(
        records, as_of_utc="2026-03-01T00:00:00Z", min_prior_outcomes=5
    )
    assert result["status"] == "scored"
    assert result["sample_count"] < len(records)
    assert result["matured_only"] is True


def test_prequential_baseline_uses_only_prior_outcomes():
    result = score_matured_forecasts(
        _records(), as_of_utc="2026-06-01T00:00:00Z", min_prior_outcomes=5
    )
    assert result["baseline_warmup_forecasts"] == 5
    assert result["candidate"]["brier_score"] < result["baseline"]["brier_score"]
    assert result["brier_skill_score_vs_prequential_baseline"] > 0


def test_rejects_duplicate_forecast_ids():
    records = _records()
    records.append(dict(records[0]))
    with pytest.raises(ValueError, match="unique"):
        score_matured_forecasts(records, as_of_utc="2027-01-01T00:00:00Z")


def test_rejects_probability_outside_unit_interval():
    records = _records()
    records[0]["probability_up"] = 1.2
    with pytest.raises(ValueError, match="between 0 and 1"):
        score_matured_forecasts(records, as_of_utc="2027-01-01T00:00:00Z")


def test_reports_insufficient_when_no_forecast_has_matured():
    result = score_matured_forecasts(
        _records(), as_of_utc="2025-12-31T00:00:00Z"
    )
    assert result["status"] == "insufficient_data"
    assert result["reason"] == "no_matured_forecasts"


def test_same_maturity_cohort_does_not_leak_outcomes_into_peer_baselines():
    origin = pd.Timestamp("2026-01-01T00:00:00Z")
    records = [
        {
            "forecast_id": "same-a",
            "forecast_origin_utc": origin.isoformat(),
            "target_time_utc": (origin + pd.Timedelta(hours=72)).isoformat(),
            "realized_time_utc": (origin + pd.Timedelta(hours=90)).isoformat(),
            "horizon_candles": 72,
            "origin_price": 1.10,
            "target_price": 1.11,
            "probability_up": 0.8,
        },
        {
            "forecast_id": "same-b",
            "forecast_origin_utc": origin.isoformat(),
            "target_time_utc": (origin + pd.Timedelta(hours=72)).isoformat(),
            "realized_time_utc": (origin + pd.Timedelta(hours=90)).isoformat(),
            "horizon_candles": 72,
            "origin_price": 1.10,
            "target_price": 1.09,
            "probability_up": 0.2,
        },
    ]
    result = score_matured_forecasts(
        records, as_of_utc="2026-01-10T00:00:00Z", min_prior_outcomes=1
    )
    # Neither forecast may use the other's outcome as a prior observation.
    assert result["baseline_warmup_forecasts"] == 2


def test_scoring_waits_for_realized_candle_timestamp_not_nominal_elapsed_target():
    origin = pd.Timestamp("2026-01-01T00:00:00Z")
    record = {
        "forecast_id": "weekend-delayed",
        "forecast_origin_utc": origin.isoformat(),
        "target_time_utc": (origin + pd.Timedelta(hours=72)).isoformat(),
        "realized_time_utc": (origin + pd.Timedelta(hours=96)).isoformat(),
        "horizon_candles": 72,
        "origin_price": 1.10,
        "target_price": 1.11,
        "probability_up": 0.8,
    }
    before_realization = score_matured_forecasts(
        [record], as_of_utc=(origin + pd.Timedelta(hours=80)).isoformat()
    )
    assert before_realization["status"] == "insufficient_data"
    after_realization = score_matured_forecasts(
        [record], as_of_utc=(origin + pd.Timedelta(hours=97)).isoformat()
    )
    assert after_realization["status"] == "scored"
    assert after_realization["horizon_candles"] == [72]
