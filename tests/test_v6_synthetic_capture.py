import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from v6.synthetic_capture import SyntheticCaptureService, _bucket_start, _fetch_history_timed
from v6.synthetic_fx import FXQuote, SyntheticQuote


class SyntheticCaptureTests(unittest.TestCase):
    def test_live_component_tick_only_updates_its_own_route(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        event = now.replace(microsecond=0)
        seed_time = event - timedelta(seconds=1)
        receipt = now - timedelta(milliseconds=200)
        service._latest = {
            "EURGBP": FXQuote("EUR", "GBP", .8550, .8552, seed_time, "BiQuote:ScoreCM.com", receipt),
            "GBPUSD": FXQuote("GBP", "USD", 1.2700, 1.2702, seed_time, "BiQuote:ScoreCM.com", receipt),
            "EURJPY": FXQuote("EUR", "JPY", 160.0, 160.02, seed_time, "BiQuote:ScoreCM.com", receipt),
            "USDJPY": FXQuote("USD", "JPY", 147.0, 147.02, seed_time, "BiQuote:ScoreCM.com", receipt),
            "EURCHF": FXQuote("EUR", "CHF", .95, .9502, seed_time, "BiQuote:ScoreCM.com", receipt),
            "USDCHF": FXQuote("USD", "CHF", .88, .8802, seed_time, "BiQuote:ScoreCM.com", receipt),
        }
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP",
            "bid": .8551,
            "ask": .8553,
            "timestamp": event.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        status = service.status()
        self.assertEqual(status["route_observations"]["GBP"], 1)
        self.assertEqual(status["live_route_observations"]["GBP"], 1)
        self.assertEqual(status["historical_route_observations"]["GBP"], 0)
        self.assertEqual(status["ticks_received_by_symbol"]["EURGBP"], 1)
        self.assertEqual(status["route_observations"]["JPY"], 0)
        self.assertEqual(status["route_observations"]["CHF"], 0)
        self.assertGreater(status["open_bucket_count"], 0)



    def test_raw_archive_buffer_keeps_latest_quote_per_pair_and_event_second(self):
        service = SyntheticCaptureService(enabled=False)
        stamp = datetime.now(timezone.utc).replace(microsecond=0)
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP", "bid": .8550, "ask": .8552,
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP", "bid": .8551, "ask": .8553,
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        archive_buffer = service._raw_buffer["EURGBP"]
        self.assertEqual(len(archive_buffer), 1)
        self.assertAlmostEqual(archive_buffer[0].bid, .8551)
        # The raw audit buffer is sampled; live route aggregation still receives
        # every distinct quote update when the other leg is available.


    def test_one_second_future_live_tick_is_rejected_before_latest_or_direct_candle(self):
        service = SyntheticCaptureService(enabled=False)
        future = datetime.now(timezone.utc) + timedelta(seconds=1)
        service._accept_live_tick("EURUSD", {
            "symbol": "EURUSD", "bid": 1.0800, "ask": 1.0802,
            "timestamp": future.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertEqual(state["ticks_rejected"], 1)
        self.assertEqual(state["future_dated_ticks_rejected"], 1)
        self.assertNotIn("EURUSD", service._latest)
        self.assertEqual(len(service._raw_buffer["EURUSD"]), 0)
        self.assertEqual(state["route_observations"]["DIRECT"], 0)

    def test_future_dated_live_quote_is_rejected_before_latest_state(self):
        service = SyntheticCaptureService(enabled=False)
        future = datetime.now(timezone.utc) + timedelta(seconds=20)
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP",
            "bid": .855,
            "ask": .8552,
            "timestamp": future.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        self.assertNotIn("EURGBP", service._latest)
        self.assertEqual(service.status()["ticks_rejected"], 1)


    def test_capture_records_rejection_reason_for_receipt_skew(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        event = now.replace(microsecond=0)
        seed_event = event - timedelta(seconds=1)
        delayed_receipt = now - timedelta(seconds=2)
        service._latest["GBPUSD"] = FXQuote(
            "GBP", "USD", 1.2700, 1.2702,
            seed_event, "BiQuote:ScoreCM.com", delayed_receipt,
        )
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP",
            "bid": .8550,
            "ask": .8552,
            "timestamp": event.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertEqual(state["route_observations"]["GBP"], 0)
        self.assertIn("GBP", state["last_route_rejections"])
        self.assertIn(
            "receipt timestamps",
            state["last_route_rejections"]["GBP"]["reason"],
        )
        self.assertGreater(
            state["route_rejection_counts"]["GBP"][
                state["last_route_rejections"]["GBP"]["reason"]
            ],
            0,
        )


    def test_direct_eurusd_live_tick_is_stored_without_creating_synthetic_route(self):
        service = SyntheticCaptureService(enabled=False)
        stamp = datetime.now(timezone.utc).replace(microsecond=0)
        service._accept_live_tick("EURUSD", {
            "symbol": "EURUSD",
            "bid": 1.0800,
            "ask": 1.0802,
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertEqual(state["ticks_received_by_symbol"]["EURUSD"], 1)
        self.assertIn("EURUSD", state["last_tick_by_symbol"])
        self.assertEqual(
            state["route_observations"],
            {"GBP": 0, "JPY": 0, "CHF": 0, "DIRECT": 1},
        )
        self.assertEqual(state["live_route_observations"]["DIRECT"], 1)
        self.assertEqual(state["open_bucket_count"], 4)
        self.assertEqual(
            sorted(key[1] for key in service._route_buckets if key[0] == "DIRECT"),
            ["D1", "H1", "H4", "M15"],
        )
        direct_quote = next(
            iter(service._route_buckets[("DIRECT", "M15", next(
                key[2] for key in service._route_buckets if key[0] == "DIRECT" and key[1] == "M15"
            ))])
        )
        self.assertEqual(direct_quote.route, ("EUR", "USD"))
        self.assertEqual(direct_quote.component_sources, ("BiQuote:ScoreCM.com",))
        self.assertEqual(len(service._raw_buffer["EURUSD"]), 1)




    def test_direct_midpoint_tick_candle_is_coverage_certified_but_not_forecast_eligible(self):
        from v6.synthetic_fx import SyntheticQuote

        service = SyntheticCaptureService(enabled=False)
        start = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        observations = []
        for index in range(12):
            offset = 30 + round(index * 840 / 11)
            event = start + timedelta(seconds=offset)
            available = event + timedelta(milliseconds=50)
            bid = 1.0800 + index * 0.00001
            observations.append(SyntheticQuote(
                base="EUR",
                quote="USD",
                bid=bid,
                ask=bid + 0.0002,
                timestamp=event,
                component_timestamps=(event,),
                component_sources=("BiQuote:ScoreCM.com",),
                route=("EUR", "USD"),
                component_skew_ms=0.0,
                component_receipt_skew_ms=0.0,
                max_component_age_ms=50.0,
                available_at=available,
                availability_timestamps_verified=True,
            ))
        key = ("DIRECT", "M15", start)
        service._route_buckets[key] = observations
        archived = {}
        service._archive_candles = lambda route, tf, rows: archived.setdefault(
            (route, tf), []
        ).extend(rows) is None or True
        service._finalize_due_buckets(start + timedelta(seconds=900 + 61))
        self.assertIn(("DIRECT", "M15"), archived)
        candle = archived[("DIRECT", "M15")][0]
        self.assertTrue(candle["complete"], candle["quality_reasons"])
        self.assertFalse(candle["model_eligible"])
        self.assertFalse(candle["forecast_feature_eligible"])
        self.assertEqual(candle["quality_status"], "coverage_certified_reference_only")
        self.assertIn(
            "direct_provider_reference_not_forecast_promoted",
            candle["quality_reasons"],
        )
        self.assertEqual(
            candle["price_semantics"],
            "direct_biquote_eurusd_bid_ask_tick_mid_ohlc",
        )
        self.assertAlmostEqual(candle["open"], observations[0].mid)
        self.assertAlmostEqual(candle["close"], observations[-1].mid)


    def test_stale_direct_stream_replay_is_archived_but_not_added_to_live_candles(self):
        service = SyntheticCaptureService(enabled=False)
        stamp = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(seconds=30)
        service._accept_live_tick("EURUSD", {
            "symbol": "EURUSD", "bid": 1.0800, "ask": 1.0802,
            "timestamp": stamp.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertEqual(state["ticks_received_by_symbol"]["EURUSD"], 1)
        self.assertEqual(state["direct_route_stale_observations_rejected"], 1)
        self.assertEqual(state["route_observations"]["DIRECT"], 0)
        self.assertEqual(
            [key for key in service._route_buckets if key[0] == "DIRECT"], []
        )
        self.assertEqual(len(service._raw_buffer["EURUSD"]), 1)


    def test_finalizing_bucket_cannot_be_reopened_during_archive_write(self):
        service = SyntheticCaptureService(enabled=False)
        start = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        observation = SyntheticQuote(
            base="EUR", quote="USD", bid=1.0800, ask=1.0802,
            timestamp=start + timedelta(seconds=10),
            component_timestamps=(start + timedelta(seconds=10),),
            component_sources=("BiQuote:ScoreCM.com",),
            route=("EUR", "USD"), component_skew_ms=0.0,
            component_receipt_skew_ms=0.0, max_component_age_ms=50.0,
            available_at=start + timedelta(seconds=10, milliseconds=50),
            availability_timestamps_verified=True,
        )
        key = ("DIRECT", "M15", start)
        second_observation = SyntheticQuote(
            base="EUR", quote="USD", bid=1.0801, ask=1.0803,
            timestamp=start + timedelta(seconds=20),
            component_timestamps=(start + timedelta(seconds=20),),
            component_sources=("BiQuote:ScoreCM.com",),
            route=("EUR", "USD"), component_skew_ms=0.0,
            component_receipt_skew_ms=0.0, max_component_age_ms=50.0,
            available_at=start + timedelta(seconds=20, milliseconds=50),
            availability_timestamps_verified=True,
        )
        service._route_buckets[key] = [observation, second_observation]

        def archive_during_write(route, timeframe, _candles):
            late = SyntheticQuote(
                base="EUR", quote="USD", bid=1.0801, ask=1.0803,
                timestamp=start + timedelta(seconds=30),
                component_timestamps=(start + timedelta(seconds=30),),
                component_sources=("BiQuote:ScoreCM.com",),
                route=("EUR", "USD"), component_skew_ms=0.0,
                component_receipt_skew_ms=0.0, max_component_age_ms=50.0,
                available_at=start + timedelta(minutes=16, seconds=1),
                availability_timestamps_verified=True,
            )
            service._store_route_observation("DIRECT", late)
            self.assertEqual((route, timeframe), ("DIRECT", "M15"))
            return True

        service._archive_candles = archive_during_write
        service._finalize_due_buckets(start + timedelta(minutes=16, seconds=1))
        self.assertIn(key, service._finalized)
        self.assertNotIn(key, service._route_buckets)
        self.assertEqual(service._state["late_route_observations_rejected"]["DIRECT"], 1)
        self.assertEqual(
            service._state["last_candle_finalization"]["DIRECT:M15"]["archive_status"],
            "saved_or_existing",
        )

    def test_sparse_finalized_bucket_is_counted_without_creating_fake_candle(self):
        service = SyntheticCaptureService(enabled=False)
        start = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        observation = SyntheticQuote(
            base="EUR", quote="USD", bid=1.0800, ask=1.0802,
            timestamp=start + timedelta(seconds=10),
            component_timestamps=(start + timedelta(seconds=10),),
            component_sources=("BiQuote:ScoreCM.com",),
            route=("EUR", "USD"), component_skew_ms=0.0,
            component_receipt_skew_ms=0.0, max_component_age_ms=50.0,
            available_at=start + timedelta(seconds=10, milliseconds=50),
            availability_timestamps_verified=True,
        )
        key = ("DIRECT", "M15", start)
        service._route_buckets[key] = [observation]
        service._archive_candles = lambda *_args: self.fail(
            "a bucket with fewer than two observations must not be archived as OHLC"
        )
        service._finalize_due_buckets(start + timedelta(minutes=16, seconds=1))
        self.assertIn(key, service._finalized)
        self.assertEqual(service._state["candle_buckets_without_candidate_count"], 1)
        self.assertEqual(
            service._state["last_candle_finalization"]["DIRECT:M15"]["candidate_candles"],
            0,
        )

    def test_direct_tick_after_finalized_bucket_is_not_reopened(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc).replace(microsecond=0)
        old_event = now - timedelta(seconds=2)
        old_bucket = _bucket_start(old_event, 900)
        service._finalized.add(("DIRECT", "M15", old_bucket))
        service._accept_live_tick("EURUSD", {
            "symbol": "EURUSD", "bid": 1.0800, "ask": 1.0802,
            "timestamp": old_event.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertEqual(state["direct_route_late_observations_rejected"], 1)
        self.assertNotIn(("DIRECT", "M15", old_bucket), service._route_buckets)
        # Current H1/H4 buckets may still accept this observation only when
        # their corresponding event-time buckets have not already finalized.
        self.assertEqual(state["route_observations"]["DIRECT"], 1)

    def test_out_of_order_live_tick_does_not_replace_newer_quote(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        newest = now.replace(microsecond=0)
        old = newest - timedelta(seconds=5)
        receipt = now - timedelta(seconds=1)
        service._latest["EURGBP"] = FXQuote(
            "EUR", "GBP", .8552, .8554, newest, "BiQuote:ScoreCM.com", receipt
        )
        service._state["last_tick_by_symbol"]["EURGBP"] = {
            "event_timestamp": newest.isoformat(),
            "available_at": receipt.isoformat(),
            "source": "BiQuote:ScoreCM.com",
            "bid": .8552,
            "ask": .8554,
        }
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP", "bid": .8540, "ask": .8542,
            "timestamp": old.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        self.assertEqual(service._latest["EURGBP"].timestamp, newest)
        self.assertEqual(service.status()["out_of_order_ticks"], 1)
        self.assertEqual(
            datetime.fromisoformat(
                service.status()["last_tick_by_symbol"]["EURGBP"]["event_timestamp"]
            ),
            newest,
        )


    def test_historical_replay_uses_route_specific_event_times(self):
        from v6.synthetic_capture import SyntheticCaptureService
        from v6.synthetic_fx import FXQuote

        base = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
        quotes = []
        values = {
            "GBP": (
                ("EUR", "GBP", .855, .856),
                ("GBP", "USD", 1.270, 1.271),
                (0, 15, 30),
            ),
            "JPY": (
                ("EUR", "JPY", 160.0, 160.1),
                ("USD", "JPY", 147.0, 147.1),
                (2, 17, 32),
            ),
            "CHF": (
                ("EUR", "CHF", .95, .951),
                ("USD", "CHF", .88, .881),
                (4, 19, 34),
            ),
        }
        for route, (leg_a, leg_b, offsets) in values.items():
            for offset, multiplier in zip(offsets, (1.0, 1.0001, 1.0002)):
                stamp = base + timedelta(seconds=offset)
                quotes.append(FXQuote(
                    leg_a[0], leg_a[1], leg_a[2] * multiplier,
                    leg_a[3] * multiplier, stamp, "BiQuote:ScoreCM.com",
                ))
                quotes.append(FXQuote(
                    leg_b[0], leg_b[1], leg_b[2] * multiplier,
                    leg_b[3] * multiplier, stamp, "BiQuote:ScoreCM.com",
                ))
        service = SyntheticCaptureService(enabled=False)
        archived = {}
        service._archive_candles = lambda route, timeframe, rows: archived.setdefault(
            (route, timeframe), []
        ).extend(rows)
        service._replay_history(quotes)
        for route in ("GBP", "JPY", "CHF"):
            self.assertEqual(service.status()["route_observations"][route], 3)
            self.assertEqual(service.status()["historical_route_observations"][route], 3)
            self.assertEqual(service.status()["live_route_observations"][route], 0)
            self.assertTrue(archived[(route, "M15")])
            self.assertEqual(archived[(route, "M15")][0]["observation_count"], 3)



    def test_raw_archive_overflow_is_counted_when_memory_buffer_is_capped(self):
        service = SyntheticCaptureService(enabled=False)
        start = datetime.now(timezone.utc).replace(microsecond=0)
        service._raw_buffer["EURGBP"] = [
            FXQuote(
                "EUR", "GBP", .855, .8552,
                start - timedelta(seconds=index + 1),
                "BiQuote:ScoreCM.com",
                start - timedelta(seconds=index + 1),
            )
            for index in range(250)
        ]
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP",
            "bid": .8551,
            "ask": .8553,
            "timestamp": start.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertEqual(len(service._raw_buffer["EURGBP"]), 250)
        self.assertEqual(state["raw_archive_buffer_overflow_events"], 1)
        self.assertEqual(state["raw_archive_buffer_dropped_quotes"], 1)

    def test_raw_tick_batch_is_requeued_after_archive_failure(self):
        service = SyntheticCaptureService(enabled=False)
        stamp = datetime(2026, 12, 26, 12, 0, tzinfo=timezone.utc)
        quote = FXQuote("EUR", "GBP", .855, .8552, stamp, "BiQuote:ScoreCM.com", stamp)
        service._raw_buffer["EURGBP"].append(quote)
        attempts = {"count": 0}
        service._archive_ticks = lambda *_args: attempts.update(count=attempts["count"] + 1) or False
        service._flush_raw_buffers(force=True)
        self.assertEqual(len(service._raw_buffer["EURGBP"]), 1)
        self.assertIsNone(service._last_raw_archive_event["EURGBP"])
        self.assertEqual(attempts["count"], 1)

        service._flush_raw_buffers(force=False)
        self.assertEqual(attempts["count"], 1)

        service._raw_flush_retry_at["EURGBP"] = 0.0
        service._archive_ticks = lambda *_args: True
        service._flush_raw_buffers(force=True)
        self.assertEqual(service._raw_buffer["EURGBP"], [])
        self.assertEqual(service._last_raw_archive_event["EURGBP"], stamp)

    def test_completed_candle_bucket_is_retained_after_archive_failure(self):
        from v6.synthetic_fx import reconstruct_cross

        service = SyntheticCaptureService(enabled=False)
        start = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
        observations = [
            reconstruct_cross(
                ("EUR", "GBP", "USD"),
                [
                    FXQuote("EUR", "GBP", .855 + i*.0001, .8552 + i*.0001,
                            start + timedelta(seconds=i*30), "BiQuote:ScoreCM.com",
                            start + timedelta(seconds=i*30)),
                    FXQuote("GBP", "USD", 1.27, 1.2702,
                            start + timedelta(seconds=i*30), "BiQuote:ScoreCM.com",
                            start + timedelta(seconds=i*30)),
                ],
                as_of=start + timedelta(seconds=i*30),
                max_component_age=timedelta(seconds=1),
                max_component_skew=timedelta(0),
            )
            for i in range(2)
        ]
        key = ("GBP", "M15", start)
        service._route_buckets[key] = observations
        service._archive_candles = lambda *_args: False
        service._finalize_due_buckets(start + timedelta(minutes=16))
        self.assertIn(key, service._route_buckets)
        self.assertNotIn(key, service._finalized)
        self.assertGreater(service._archive_retry_at[key], 0)

        service._archive_retry_at[key] = 0
        service._archive_candles = lambda *_args: True
        service._finalize_due_buckets(start + timedelta(minutes=17))
        self.assertNotIn(key, service._route_buckets)
        self.assertIn(key, service._finalized)
        self.assertNotIn(key, service._archive_retry_at)


    def test_connected_socket_without_recent_quotes_is_not_reported_as_fresh(self):
        service = SyntheticCaptureService(enabled=False)
        service._state["connected"] = True
        service._latest.clear()
        self.assertEqual(service.status()["live_data_status"], "connected_no_quotes_seen")

        old = datetime.now(timezone.utc) - timedelta(seconds=180)
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP",
            "bid": .855,
            "ask": .8552,
            "timestamp": old.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertIn("EURGBP", state["last_tick_by_symbol"])
        self.assertEqual(state["live_data_status"], "connected_but_no_fresh_live_quotes")
        self.assertEqual(state["fresh_quote_symbols_count"], 0)
        self.assertGreater(state["last_tick_age_seconds_by_symbol"]["EURGBP"], 120)


    def test_first_delivered_stale_tick_does_not_satisfy_first_fresh_tick_metric(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        service._state["last_subscription_request_at_utc"] = (
            now - timedelta(milliseconds=20)
        ).isoformat()
        old_event = now - timedelta(hours=50)
        service._accept_live_tick("EURUSD", {
            "symbol": "EURUSD",
            "bid": 1.0800,
            "ask": 1.0802,
            "timestamp": old_event.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertGreaterEqual(state["time_to_first_tick_after_subscribe_ms"], 0)
        self.assertFalse(state["first_tick_was_fresh_at_receipt"])
        self.assertGreater(state["first_tick_event_age_at_receipt_seconds"], 120)
        self.assertIsNone(state["time_to_first_fresh_tick_after_subscribe_ms"])

    def test_recent_receipt_of_stale_provider_tick_is_not_marked_fresh(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        old_event = now - timedelta(hours=48)
        recent_receipt = now - timedelta(seconds=1)
        service._state["connected"] = True
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP",
            "bid": .855,
            "ask": .8552,
            "timestamp": old_event.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        state = service.status()
        self.assertIn("EURGBP", state["last_tick_by_symbol"])
        self.assertEqual(
            state["live_data_status"],
            "connected_but_no_fresh_live_quotes",
        )
        self.assertEqual(state["fresh_quote_symbols_count"], 0)
        self.assertGreater(state["last_tick_age_seconds_by_symbol"]["EURGBP"], 120)
        self.assertLess(state["last_tick_receipt_age_seconds_by_symbol"]["EURGBP"], 5)

    def test_recent_quote_event_is_reported_separately_from_socket_status(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        service._state["connected"] = True
        service._latest["EURGBP"] = FXQuote(
            "EUR", "GBP", .855, .8552, now,
            "BiQuote:ScoreCM.com", now,
        )
        state = service.status()
        self.assertEqual(state["live_data_status"], "receiving_partial_fresh_live_quotes")
        self.assertEqual(state["fresh_quote_symbols_count"], 1)
        self.assertEqual(state["missing_quote_symbols_count"], 6)
        self.assertLess(state["last_tick_age_seconds_by_symbol"]["EURGBP"], 5)


    def test_recent_history_seed_is_reported_as_stale_not_missing_or_live(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        old_event = now - timedelta(hours=48)
        for symbol, base, quote, bid in (
            ("EURGBP", "EUR", "GBP", .855),
            ("GBPUSD", "GBP", "USD", 1.27),
            ("EURJPY", "EUR", "JPY", 160.0),
            ("USDJPY", "USD", "JPY", 147.0),
            ("EURCHF", "EUR", "CHF", .95),
            ("USDCHF", "USD", "CHF", .88),
            ("EURUSD", "EUR", "USD", 1.08),
        ):
            service._latest[symbol] = FXQuote(
                base, quote, bid, bid + .0002, old_event, "BiQuote:ScoreCM.com"
            )
        service._state["connected"] = True
        state = service.status()
        self.assertEqual(state["fresh_quote_symbols_count"], 0)
        self.assertEqual(state["stale_quote_symbols_count"], 7)
        self.assertEqual(state["missing_quote_symbols_count"], 0)
        self.assertEqual(state["live_data_status"], "connected_but_no_fresh_live_quotes")
        self.assertEqual(state["fresh_quote_symbols_count"], 0)
        self.assertTrue(all(
            item["observation_origin"] == "recent_history_seed"
            for item in state["last_tick_by_symbol"].values()
        ))
        self.assertTrue(all(
            value is None
            for value in state["last_tick_receipt_age_seconds_by_symbol"].values()
        ))


    def test_recent_rest_history_is_not_counted_as_fresh_live_quotes(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        for symbol, base, quote, bid in (
            ("EURGBP", "EUR", "GBP", .855),
            ("GBPUSD", "GBP", "USD", 1.27),
            ("EURJPY", "EUR", "JPY", 160.0),
            ("USDJPY", "USD", "JPY", 147.0),
            ("EURCHF", "EUR", "CHF", .95),
            ("USDCHF", "USD", "CHF", .88),
            ("EURUSD", "EUR", "USD", 1.08),
        ):
            service._latest[symbol] = FXQuote(
                base, quote, bid, bid + .0002, now, "BiQuote:ScoreCM.com"
            )
        service._state["connected"] = True
        service._connection = type("FakeConnection", (), {
            "last_message_at_utc": now,
            "last_client_ping_at_utc": now,
            "last_server_ping_at_utc": now,
            "client_ping_count": 1,
            "server_ping_count": 1,
            "messages_received": 2,
            "socket_open_duration_ms": 150.0,
            "subscription_request_sent_at_utc": now,
        })()
        state = service.status()
        self.assertEqual(state["live_data_status"], "connected_with_unverified_history_only")
        self.assertEqual(state["fresh_quote_symbols_count"], 0)
        self.assertEqual(state["unverified_recent_history_symbols_count"], 7)
        self.assertTrue(state["socket_connected"])
        self.assertEqual(state["client_ping_count"], 1)
        self.assertEqual(state["server_ping_count"], 1)
        self.assertEqual(state["socket_messages_received"], 2)
        self.assertEqual(state["last_connection_open_duration_ms"], 150.0)
        self.assertEqual(state["subscription_state"], "not_connected")
        self.assertIsNone(state["time_to_first_tick_after_subscribe_ms"])


    def test_history_fetch_timing_is_measured_inside_worker(self):
        stamp = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
        quote = FXQuote("EUR", "GBP", .855, .8552, stamp, "BiQuote:ScoreCM.com")
        with patch("v6.synthetic_capture.fetch_history", return_value=(
            [quote], {"history_scope": "recent_1000", "first_timestamp": stamp.isoformat()}
        )):
            quotes, meta, timing, error = _fetch_history_timed("EURGBP")
        self.assertIsNone(error)
        self.assertEqual(quotes, [quote])
        self.assertEqual(meta["history_scope"], "recent_1000")
        self.assertGreaterEqual(timing["request_duration_ms"], 0)
        self.assertIn("request_started_at_utc", timing)
        self.assertIn("request_completed_at_utc", timing)

    def test_live_market_snapshot_reports_direct_pips_and_timestamped_currency_strength(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc).replace(microsecond=0)
        event_now = now - timedelta(seconds=1)
        receipt_now = now - timedelta(milliseconds=500)
        symbols = {
            "EURGBP": ("EUR", "GBP", 0.8550, 0.00008, 1.0),
            "EURJPY": ("EUR", "JPY", 160.0, 0.0100, 1.0),
            "EURCHF": ("EUR", "CHF", 0.9500, 0.00010, 1.0),
            "USDJPY": ("USD", "JPY", 147.0, 0.0060, 1.0),
            "USDCHF": ("USD", "CHF", 0.8800, 0.00004, 1.0),
            "GBPUSD": ("GBP", "USD", 1.2700, -0.00006, -1.0),
            "EURUSD": ("EUR", "USD", 1.0800, 0.00030, 1.0),
        }
        for symbol, (base, quote, mid_now, delta, sign) in symbols.items():
            history = []
            for horizon in (900, 300, 60):
                stamp = event_now - timedelta(seconds=horizon + 5)
                reference_mid = mid_now - (delta if symbol == "EURUSD" else sign * delta)
                spread = 0.00002 if quote not in {"JPY"} else 0.02
                history.append(FXQuote(
                    base, quote, reference_mid - spread / 2,
                    reference_mid + spread / 2, stamp,
                    "BiQuote:ScoreCM.com", stamp + timedelta(milliseconds=100),
                ))
            spread_now = 0.00002 if quote not in {"JPY"} else 0.02
            current = FXQuote(
                base, quote, mid_now - spread_now / 2,
                mid_now + spread_now / 2, event_now,
                "BiQuote:ScoreCM.com", receipt_now,
            )
            history.append(current)
            service._history[symbol] = history
            service._latest[symbol] = current

        result = service.live_market_snapshot()
        self.assertEqual(result["status"], "live")
        self.assertEqual(result["direct_eurusd"]["status"], "fresh")
        for horizon in ("1m", "5m", "15m"):
            self.assertEqual(result["pip_changes"][horizon]["status"], "available")
            self.assertEqual(result["currency_strength"][horizon]["status"], "available")
            self.assertGreaterEqual(result["currency_strength"][horizon]["eur"]["coverage"], 2)
            self.assertGreaterEqual(result["currency_strength"][horizon]["usd"]["coverage"], 2)
        self.assertEqual(result["synthetic_routes"]["GBP"]["status"], "available")
        self.assertFalse(result["trading_enabled"])
        self.assertIn("not_independent", result["synthetic_routes"]["GBP"]["source_independence_status"])
        self.assertIn("not persisted", result["limitations"][-1])

    def test_live_market_snapshot_fails_closed_on_stale_or_unverified_direct_quote(self):
        service = SyntheticCaptureService(enabled=False)
        old = datetime.now(timezone.utc) - timedelta(minutes=2)
        service._latest["EURUSD"] = FXQuote(
            "EUR", "USD", 1.0800, 1.0802, old,
            "BiQuote:ScoreCM.com", None,
        )
        service._history["EURUSD"] = [service._latest["EURUSD"]]
        result = service.live_market_snapshot()
        self.assertEqual(result["status"], "stale_or_unavailable")
        self.assertFalse(result["direct_eurusd"]["fresh_for_live_analysis"])
        self.assertEqual(result["pip_changes"]["1m"]["status"], "unavailable")

    def test_disabled_service_does_not_start_thread(self):
        service = SyntheticCaptureService(enabled=False)
        service.start()
        state = service.status()
        self.assertFalse(state["enabled"])
        self.assertFalse(state["thread_alive"])
        self.assertEqual(state["status"], "disabled")


if __name__ == "__main__":
    unittest.main()
