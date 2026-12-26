import pandas as pd

from v6.intelligence.data_fabric import build_provider_data_snapshots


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
