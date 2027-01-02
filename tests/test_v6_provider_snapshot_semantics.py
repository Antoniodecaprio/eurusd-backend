from dataclasses import asdict

import pandas as pd

from v6.intelligence.data_fabric import build_data_snapshot, build_provider_data_snapshots, snapshot_payload


def test_provider_snapshot_preserves_price_basis_and_activity_semantics():
    evidence = {
        "symbol": "EUR/USD",
        "timeframe": "M15",
        "retrieved_at_utc": "2026-12-27T10:00:00Z",
        "_source_snapshots": {
            "BiQuote": [{
                "candle_open_utc": "2026-12-27T09:30:00+00:00",
                "open": 1.17, "high": 1.171, "low": 1.169, "close": 1.1705,
                "retrieved_at_utc": "2026-12-27T10:00:00Z",
            }]
        },
        "providers": {
            "BiQuote": {
                "source_fetched_at_utc": "2026-12-27T10:00:00Z",
                "freshness_status": "fresh",
                "cache_status": "miss",
                "cache_age_seconds": 0,
                "quality": {"ready": True, "candle_count": 1},
                "data_semantics": {
                    "provider_family": "biquote",
                    "price_component": "provider_midpoint_ohlc",
                    "bid_ask_available": False,
                    "activity_measure_column": "QuoteUpdates",
                    "activity_measure_semantics": "quote_update_count",
                    "traded_volume_available": False,
                },
            }
        },
    }
    snapshots = build_provider_data_snapshots(evidence)
    snapshot = snapshots["BiQuote"]
    assert snapshot.provider_family == "unknown_biquote_lineage"
    assert snapshot.independence_status == "unknown"
    semantics = snapshot.quality["provider_data_semantics"]
    assert semantics["price_component"] == "provider_midpoint_ohlc"
    assert semantics["activity_measure_semantics"] == "quote_update_count"
    assert semantics["traded_volume_available"] is False
    assert snapshot.retrieved_at == "2026-12-27T10:00:00Z"



def test_provider_snapshot_fast_path_preserves_legacy_identity_and_payload():
    evidence = {
        "symbol": "EUR/USD",
        "timeframe": "H1",
        "retrieved_at_utc": "2026-12-27T10:00:00Z",
        "_source_snapshots": {
            "Twelve Data": [
                {
                    "candle_open_utc": "2026-12-27T08:00:00+00:00",
                    "open": 1.1700, "high": 1.1710, "low": 1.1690, "close": 1.1705,
                    "retrieved_at_utc": "2026-12-27T10:00:00Z",
                },
                {
                    "candle_open_utc": "2026-12-27T09:00:00+00:00",
                    "open": 1.1705, "high": 1.1720, "low": 1.1700, "close": 1.1715,
                    "retrieved_at_utc": "2026-12-27T10:00:00Z",
                },
            ]
        },
        "providers": {
            "Twelve Data": {
                "source_fetched_at_utc": "2026-12-27T10:00:00Z",
                "freshness_status": "fresh",
                "cache_status": "miss",
                "cache_age_seconds": 0,
                "quality": {"ready": True, "candle_count": 2},
                "data_semantics": {"price_component": "bid"},
            }
        },
    }
    snapshot = build_provider_data_snapshots(evidence)["Twelve Data"]

    provider_detail = evidence["providers"]["Twelve Data"]
    quality = dict(provider_detail["quality"])
    quality.update({
        "freshness_status": provider_detail.get("freshness_status"),
        "cache_status": provider_detail.get("cache_status"),
        "cache_age_seconds": provider_detail.get("cache_age_seconds"),
        "stale_cache_fallback": False,
        "provider_data_semantics": {"price_component": "bid"},
    })
    legacy_frame = pd.DataFrame(
        [
            {"open": row["open"], "high": row["high"], "low": row["low"], "close": row["close"]}
            for row in evidence["_source_snapshots"]["Twelve Data"]
        ],
        index=pd.to_datetime([
            row["candle_open_utc"] for row in evidence["_source_snapshots"]["Twelve Data"]
        ], utc=True),
    )
    legacy_snapshot = build_data_snapshot(
        legacy_frame,
        {
            "source": "Twelve Data",
            "retrieved_at_utc": "2026-12-27T10:00:00Z",
            "quality": quality,
        },
        symbol="EUR/USD",
        timeframe="H1",
    )
    assert snapshot.snapshot_id == legacy_snapshot.snapshot_id
    assert snapshot.observations == legacy_snapshot.observations
    expected_payload = asdict(snapshot)
    expected_payload["upstream_sources"] = list(snapshot.upstream_sources)
    expected_payload["observations"] = list(snapshot.observations)
    assert snapshot_payload(snapshot) == expected_payload
