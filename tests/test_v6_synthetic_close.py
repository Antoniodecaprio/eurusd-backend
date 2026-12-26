import unittest
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from v6.synthetic_close import (
    SyntheticCloseError,
    build_synthetic_close_routes,
    persist_new_synthetic_close_rows,
)


class FakeStore:
    def __init__(self):
        self.snapshots = {}

    def save_source_series_snapshot(self, snapshot):
        self.snapshots[snapshot["snapshot_id"]] = dict(snapshot)
        return True

    def recent_source_series_by_id(
        self, series_id, limit=50, include_observations=False, offset=0
    ):
        rows = [
            row for row in self.snapshots.values()
            if row["series_id"] == series_id
        ]
        rows = sorted(rows, key=lambda item: item["retrieved_at"], reverse=True)
        return rows[offset:offset + limit]


class SyntheticCloseTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range(
            "2026-12-01T10:00:00Z", periods=8, freq="15min"
        )
        self.histories = {
            "EURGBP": pd.Series(
                [0.8550 + i * 0.0001 for i in range(8)],
                index=self.index,
            ),
            "GBPUSD": pd.Series(
                [1.2700 + i * 0.0001 for i in range(8)],
                index=self.index,
            ),
            "EURJPY": pd.Series(
                [160.0 + i * 0.01 for i in range(8)],
                index=self.index,
            ),
            "USDJPY": pd.Series(
                [147.0 + i * 0.01 for i in range(8)],
                index=self.index,
            ),
            "EURCHF": pd.Series(
                [0.9500 + i * 0.0001 for i in range(8)],
                index=self.index,
            ),
            "USDCHF": pd.Series(
                [0.8800 + i * 0.0001 for i in range(8)],
                index=self.index,
            ),
        }
        self.metadata = {
            pair: {
                "provider": "BiQuote",
                "provider_family": "biquote",
                "provider_source": "Broker 1",
                "independence_status": "unverified",
            }
            for pair in self.histories
        }

    def test_cross_rate_formulas_and_timestamp_alignment(self):
        routes, diagnostic = build_synthetic_close_routes(
            self.histories, self.metadata, timeframe="M15"
        )
        self.assertEqual(set(routes), {"GBP", "JPY", "CHF"})
        first = routes["GBP"].iloc[0]
        self.assertAlmostEqual(
            first["close_proxy"],
            self.histories["EURGBP"].iloc[0] * self.histories["GBPUSD"].iloc[0],
        )
        jpy = routes["JPY"].iloc[0]
        self.assertAlmostEqual(
            jpy["close_proxy"],
            self.histories["EURJPY"].iloc[0] / self.histories["USDJPY"].iloc[0],
        )
        chf = routes["CHF"].iloc[0]
        self.assertAlmostEqual(
            chf["close_proxy"],
            self.histories["EURCHF"].iloc[0] / self.histories["USDCHF"].iloc[0],
        )
        self.assertEqual(diagnostic["route_count_available"], 3)
        self.assertEqual(routes["GBP"].iloc[0]["component_pair_1"], "EURGBP")
        self.assertFalse(bool(routes["GBP"].iloc[0]["model_eligible"]))

    def test_no_forward_fill_or_interpolation_on_mismatched_pair_timestamps(self):
        histories = dict(self.histories)
        histories["GBPUSD"] = histories["GBPUSD"].drop(self.index[3])
        routes, diagnostic = build_synthetic_close_routes(
            histories, self.metadata, timeframe="M15"
        )
        self.assertNotIn(self.index[3], routes["GBP"].index)
        self.assertEqual(len(routes["GBP"]), 7)
        self.assertEqual(routes["GBP"].loc[self.index[2], "close_proxy"],
                         self.histories["EURGBP"].loc[self.index[2]]
                         * self.histories["GBPUSD"].loc[self.index[2]])
        self.assertEqual(
            diagnostic["routes"]["GBP"]["matched_bars"], 7
        )

    def test_source_lineage_is_reported_without_claiming_independence(self):
        routes, diagnostic = build_synthetic_close_routes(
            self.histories, self.metadata, timeframe="H1"
        )
        self.assertEqual(
            diagnostic["routes"]["GBP"]["source_independence_status"],
            "shared_provider_family",
        )
        self.assertEqual(
            diagnostic["route_comparison"]["source_independence_status"],
            "not_established_by_route_diversity",
        )
        self.assertEqual(routes["GBP"].iloc[0]["source_signature"], "biquote+biquote")

    def test_different_provider_families_are_not_proof_of_independence(self):
        metadata = dict(self.metadata)
        metadata["GBPUSD"] = {
            "provider": "Twelve Data",
            "provider_family": "twelve_data",
            "independence_status": "not_verified",
        }
        _, diagnostic = build_synthetic_close_routes(
            self.histories, metadata, timeframe="H1"
        )
        self.assertEqual(
            diagnostic["routes"]["GBP"]["source_independence_status"],
            "different_provider_families_independence_unverified",
        )

    def test_direct_comparison_uses_exact_common_timestamps(self):
        direct_close = (
            self.histories["EURGBP"] * self.histories["GBPUSD"]
        ).rename("close")
        direct = pd.DataFrame({"close": direct_close}, index=self.index)
        routes, diagnostic = build_synthetic_close_routes(
            self.histories,
            self.metadata,
            timeframe="M15",
            direct_candles=direct,
        )
        metrics = diagnostic["routes"]["GBP"]["direct_eurusd_close_comparison"]
        self.assertEqual(metrics["status"], "compared")
        self.assertEqual(metrics["matched_bars"], 8)
        self.assertAlmostEqual(metrics["mae_pips"], 0.0)
        self.assertEqual(routes["GBP"].index[0], self.index[0])

    def test_outputs_are_close_proxies_not_fake_ohlc_or_bid_ask(self):
        routes, diagnostic = build_synthetic_close_routes(
            self.histories, self.metadata, timeframe="M15"
        )
        row = routes["GBP"].iloc[0]
        self.assertIn("close_proxy", row)
        self.assertNotIn("open", routes["GBP"].columns)
        self.assertNotIn("high", routes["GBP"].columns)
        self.assertNotIn("low", routes["GBP"].columns)
        self.assertFalse(bool(row["has_bid_ask"]))
        self.assertFalse(bool(row["has_intrabar_ohlc"]))
        self.assertFalse(bool(row["model_eligible"]))
        self.assertFalse(diagnostic["model_eligible"])

    def test_invalid_timeframe_rejected(self):
        with self.assertRaisesRegex(SyntheticCloseError, "unsupported_timeframe"):
            build_synthetic_close_routes(
                self.histories, self.metadata, timeframe="M5"
            )

    def test_incremental_persistence_is_idempotent_and_preserves_history(self):
        store = FakeStore()
        routes, _ = build_synthetic_close_routes(
            self.histories, self.metadata, timeframe="M15"
        )
        first = persist_new_synthetic_close_rows(routes, "M15", store=store)
        self.assertEqual(first["GBP"]["rows"], 8)
        count_after_first = len(store.snapshots)
        second = persist_new_synthetic_close_rows(routes, "M15", store=store)
        self.assertEqual(second["GBP"]["rows"], 2)
        count_after_second = len(store.snapshots)
        third = persist_new_synthetic_close_rows(routes, "M15", store=store)
        self.assertEqual(third["GBP"]["rows"], 2)
        self.assertEqual(len(store.snapshots), count_after_second)
        self.assertGreater(count_after_second, count_after_first)


if __name__ == "__main__":
    unittest.main()
