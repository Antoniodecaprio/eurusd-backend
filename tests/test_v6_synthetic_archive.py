import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from v6.synthetic_archive import (
    load_synthetic_candles,
    persist_synthetic_candles,
    persist_tick_quotes,
    load_tick_quotes,
    load_tick_archive_watermarks,
)
from v6.synthetic_fx import FXQuote


class FakeStore:
    def __init__(self):
        self.rows = {}

    def save_source_series_snapshot(self, snapshot):
        self.rows[snapshot["snapshot_id"]] = dict(snapshot)
        return True

    def recent_source_series_by_id(self, series_id, limit=50, include_observations=False, offset=0):
        rows = [row for row in self.rows.values() if row["series_id"] == series_id]
        return sorted(rows, key=lambda row: row["retrieved_at"], reverse=True)[offset:offset + limit]

    def get_source_series_snapshot(self, snapshot_id):
        return self.rows.get(snapshot_id)


    def delete_source_series_snapshots_before(self, series_ids, cutoff_utc):
        self.deleted = (list(series_ids), cutoff_utc)
        return True



class SyntheticArchiveTests(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()


    def test_raw_archive_retention_deletes_only_declared_raw_series(self):
        store = self.store
        result = store.delete_source_series_snapshots_before(
            ["BIQUOTE_TICK:ALL", "BIQUOTE_TICK:EURGBP"],
            "2026-12-25T12:00:00Z",
        )
        self.assertTrue(result)
        self.assertEqual(
            store.deleted,
            (["BIQUOTE_TICK:ALL", "BIQUOTE_TICK:EURGBP"], "2026-12-25T12:00:00Z"),
        )

    def test_raw_tick_snapshot_preserves_bid_ask_and_availability(self):
        stamp = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        quote = FXQuote("EUR", "GBP", .855, .8552, stamp, "BiQuote:ScoreCM.com", stamp)
        result = persist_tick_quotes("EURGBP", [quote], store=self.store)
        self.assertEqual(result["status"], "saved_or_existing")
        snapshot = next(iter(self.store.rows.values()))
        row = snapshot["observations"][0]
        self.assertEqual(row["bid"], .855)
        self.assertEqual(row["ask"], .8552)
        self.assertTrue(row["availability_timestamp_verified"])


    def test_combined_tick_batch_is_partitioned_by_pair_on_load(self):
        stamp = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        eur_gbp = FXQuote("EUR", "GBP", .855, .8552, stamp, "BiQuote:ScoreCM.com", stamp)
        gbp_usd = FXQuote("GBP", "USD", 1.27, 1.2702, stamp, "BiQuote:ScoreCM.com", stamp)
        result = persist_tick_quotes("ALL", [eur_gbp, gbp_usd], store=self.store)
        self.assertEqual(result["status"], "saved_or_existing")
        self.assertEqual(len(load_tick_quotes("EURGBP", store=self.store)), 1)
        self.assertEqual(len(load_tick_quotes("GBPUSD", store=self.store)), 1)
        self.assertEqual(load_tick_quotes("EURJPY", store=self.store), [])


    def test_combined_archive_watermarks_track_latest_event_per_pair(self):
        stamp = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        quotes = [
            FXQuote("EUR", "GBP", .855, .8552, stamp, "BiQuote:ScoreCM.com", stamp),
            FXQuote("GBP", "USD", 1.27, 1.2702, stamp + timedelta(seconds=2),
                    "BiQuote:ScoreCM.com", stamp + timedelta(seconds=2)),
        ]
        persist_tick_quotes("ALL", quotes, store=self.store)
        watermarks = load_tick_archive_watermarks(store=self.store)
        self.assertEqual(watermarks["EURGBP"], stamp)
        self.assertEqual(watermarks["GBPUSD"], stamp + timedelta(seconds=2))


    def test_direct_biquote_candle_archive_is_reference_only(self):
        store = FakeStore()
        rows = [{
            "time": "2026-12-21T10:00:00Z",
            "open": 1.08, "high": 1.081, "low": 1.079, "close": 1.0805,
            "model_eligible": False,
            "complete": True,
            "price_semantics": "direct_biquote_eurusd_bid_ask_tick_mid_ohlc",
            "source_independence_status": "unknown_biquote_upstream_lineage",
        }]
        result = persist_synthetic_candles("DIRECT", "M15", rows, store=store)
        self.assertEqual(result["status"], "saved_or_existing")
        self.assertEqual(result["model_eligible_rows"], 0)
        archived_snapshot = next(
            row for row in store.rows.values()
            if row["series_id"] == "SYNTHETIC_EURUSD:DIRECT:M15"
        )
        archived = archived_snapshot["observations"][0]
        self.assertFalse(archived["model_eligible"])
        self.assertEqual(
            archived["price_semantics"],
            "direct_biquote_eurusd_bid_ask_tick_mid_ohlc",
        )

    def test_candle_archive_is_content_addressed_and_keeps_ineligible_rows(self):
        candle = {"time": "2026-12-26T12:00:00Z", "open": 1.08, "high": 1.081,
                  "low": 1.079, "close": 1.0805, "model_eligible": False, "complete": False}
        one = persist_synthetic_candles("GBP", "M15", [candle], store=self.store)
        two = persist_synthetic_candles("GBP", "M15", [candle], store=self.store)
        self.assertEqual(one["snapshot_id"], two["snapshot_id"])
        self.assertEqual(len(self.store.rows), 1)
        loaded = load_synthetic_candles("GBP", "M15", store=self.store)
        self.assertEqual(len(loaded), 1)
        self.assertFalse(loaded[0]["model_eligible"])
        self.assertEqual(load_synthetic_candles(
            "GBP", "M15", store=self.store, model_eligible_only=True
        ), [])


    def test_archive_paginates_beyond_one_hundred_snapshots(self):
        for index in range(125):
            candle = {
                "time": (
                    datetime(2026, 12, 21, tzinfo=timezone.utc)
                    + timedelta(minutes=index * 15)
                ).isoformat().replace("+00:00", "Z"),
                "open": 1.08, "high": 1.081, "low": 1.079, "close": 1.0805,
                "model_eligible": False, "complete": False,
            }
            persist_synthetic_candles("CHF", "M15", [candle], store=self.store)
        loaded = load_synthetic_candles("CHF", "M15", limit=125, store=self.store)
        self.assertEqual(len(loaded), 125)
        limited = load_synthetic_candles("CHF", "M15", limit=40, store=self.store)
        self.assertEqual(len(limited), 40)
        self.assertEqual(limited[0]["time"], loaded[-40]["time"])


    def test_archive_pagination_loads_more_than_one_hundred_candle_snapshots(self):
        for index in range(125):
            minute = index % 60
            hour = index // 60
            candle = {
                "time": (
                    datetime(2026, 12, 21, tzinfo=timezone.utc)
                    + timedelta(minutes=index * 15)
                ).isoformat().replace("+00:00", "Z"),
                "open": 1.08, "high": 1.081, "low": 1.079, "close": 1.0805,
                "model_eligible": False, "complete": False,
            }
            persist_synthetic_candles("CHF", "M15", [candle], store=self.store)
        loaded = load_synthetic_candles("CHF", "M15", limit=125, store=self.store)
        self.assertEqual(len(loaded), 125)
        limited = load_synthetic_candles("CHF", "M15", limit=40, store=self.store)
        self.assertEqual(len(limited), 40)
        self.assertEqual(limited[0]["time"], loaded[-40]["time"])

    def test_d1_synthetic_candle_archive_accepts_utc_daily_buckets(self):
        candle = {
            "time": "2026-12-21T00:00:00Z",
            "open": 1.0800, "high": 1.0810, "low": 1.0790, "close": 1.0805,
            "complete": True, "model_eligible": True,
            "forecast_feature_eligible": True,
        }
        saved = persist_synthetic_candles("GBP", "D1", [candle], store=self.store)
        self.assertEqual(saved["status"], "saved_or_existing")
        loaded = load_synthetic_candles("GBP", "D1", limit=10, store=self.store)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["time"], "2026-12-21T00:00:00Z")
        self.assertTrue(loaded[0]["model_eligible"])


    def test_latest_revision_replaces_partial_same_bucket(self):
        partial = {"time": "2026-12-21T10:00:00Z", "close": 1.08,
                   "model_eligible": False, "complete": False}
        complete = {"time": "2026-12-21T10:00:00Z",
                    "open": 1.0800, "high": 1.0810,
                    "low": 1.0790, "close": 1.0802,
                    "model_eligible": True, "complete": True}
        persist_synthetic_candles("JPY", "H1", [partial], store=self.store)
        persist_synthetic_candles("JPY", "H1", [complete], store=self.store)
        loaded = load_synthetic_candles("JPY", "H1", store=self.store)
        self.assertEqual(len(loaded), 1)
        self.assertAlmostEqual(loaded[0]["close"], 1.0802)
        self.assertTrue(loaded[0]["model_eligible"])

    def test_later_uncertified_revision_cannot_downgrade_certified_bucket(self):
        stamp = "2026-12-21T10:00:00Z"
        certified = {
            "time": stamp, "open": 1.0800, "high": 1.0810,
            "low": 1.0790, "close": 1.0802,
            "complete": True, "model_eligible": True,
            "availability_timestamps_verified": True,
            "quality_status": "coverage_certified",
        }
        saved = persist_synthetic_candles("GBP", "H1", [certified], store=self.store)
        self.store.rows[saved["snapshot_id"]]["retrieved_at"] = "2026-12-21T10:01:00+00:00"
        later_partial = {
            "time": stamp, "open": 1.0800, "high": 1.0820,
            "low": 1.0780, "close": 1.0815,
            "complete": False, "model_eligible": False,
            "availability_timestamps_verified": False,
            "quality_status": "rejected",
            "quality_reasons": ["component_receipt_timestamps_unverified"],
        }
        partial_saved = persist_synthetic_candles(
            "GBP", "H1", [later_partial], store=self.store
        )
        self.store.rows[partial_saved["snapshot_id"]]["retrieved_at"] = "2026-12-21T10:02:00+00:00"

        loaded = load_synthetic_candles("GBP", "H1", limit=1, store=self.store)
        self.assertEqual(len(loaded), 1)
        self.assertTrue(loaded[0]["complete"])
        self.assertTrue(loaded[0]["model_eligible"])
        self.assertAlmostEqual(loaded[0]["close"], 1.0802)

    def test_loader_pages_past_more_than_one_hundred_partial_revisions_to_find_certified_candle(self):
        stamp = "2026-12-21T10:00:00Z"
        certified = {
            "time": stamp, "open": 1.0800, "high": 1.0810,
            "low": 1.0790, "close": 1.0802,
            "complete": True, "model_eligible": True,
            "availability_timestamps_verified": True,
            "quality_status": "coverage_certified",
        }
        saved = persist_synthetic_candles("JPY", "H1", [certified], store=self.store)
        self.store.rows[saved["snapshot_id"]]["retrieved_at"] = "2026-12-21T00:00:00+00:00"

        for index in range(110):
            close = 1.0801 + index * 0.000001
            partial = {
                "time": stamp, "open": 1.0800,
                "high": close + 0.0001, "low": 1.0790, "close": close,
                "complete": False, "model_eligible": False,
                "availability_timestamps_verified": False,
                "quality_status": "rejected",
            }
            saved_partial = persist_synthetic_candles(
                "JPY", "H1", [partial], store=self.store
            )
            retrieved = datetime(2026, 12, 21, 1, 0, tzinfo=timezone.utc) + timedelta(seconds=index)
            self.store.rows[saved_partial["snapshot_id"]]["retrieved_at"] = (
                retrieved.isoformat()
            )

        loaded = load_synthetic_candles("JPY", "H1", limit=1, store=self.store)
        self.assertEqual(len(loaded), 1)
        self.assertTrue(loaded[0]["complete"])
        self.assertAlmostEqual(loaded[0]["close"], 1.0802)


    def test_series_snapshot_lookup_uses_quoted_postgrest_in_value(self):
        from v6.intelligence.store import IntelligenceStore

        store = IntelligenceStore.__new__(IntelligenceStore)
        with patch.object(store, "_request", return_value=[]) as request:
            store.recent_source_series_by_id(
                "SYNTHETIC_EURUSD:GBP:H1",
                limit=100,
                include_observations=True,
                offset=0,
            )
        params = request.call_args.kwargs["params"]
        self.assertEqual(params["series_id"], 'in.("SYNTHETIC_EURUSD:GBP:H1")')
        self.assertEqual(params["select"], "*")
        self.assertEqual(params["limit"], "100")
        self.assertEqual(params["offset"], "0")


def test_component_history_candles_use_a_distinct_immutable_series_namespace():
    from unittest.mock import Mock
    from v6.synthetic_archive import persist_synthetic_candles

    store = Mock()
    store.save_source_series_snapshot.return_value = True
    candle = {
        "time": "2026-12-30T08:00:00Z",
        "open": 1.08, "high": 1.081, "low": 1.079, "close": 1.0805,
        "complete": True,
        "model_eligible": False,
        "forecast_feature_eligible": False,
        "price_semantics": "dukascopy_component_bid_ohlc_derived_envelope",
        "source_independence_status": "shared_dukascopy_upstream_not_independent",
    }
    result = persist_synthetic_candles(
        "GBP", "H1", [candle],
        provider="dukascopy_component_cross_history_v1",
        series_kind="component_history",
        store=store,
    )
    snapshot = store.save_source_series_snapshot.call_args.args[0]
    assert snapshot["series_id"] == "SYNTHETIC_EURUSD_COMPONENT_HISTORY:GBP:H1"
    assert result["series_kind"] == "component_history"
    assert result["model_eligible_rows"] == 0


if __name__ == "__main__":
    unittest.main()
