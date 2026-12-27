import unittest
from datetime import datetime, timedelta, timezone

from v6.synthetic_fx import (
    FXQuote,
    FXQuoteBook,
    SyntheticFXError,
    aggregate_synthetic_candles,
    reconstruct_cross,
    reconstruct_standard_routes,
    reconstruct_standard_routes_with_diagnostics,
    route_agreement,
)


UTC = timezone.utc


class SyntheticFXTests(unittest.TestCase):
    def setUp(self):
        self.t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)

    def q(self, base, quote, bid, ask, seconds=0, source="feed-a", available_seconds=None):
        available_at = (
            None if available_seconds is None
            else self.t0 + timedelta(seconds=available_seconds)
        )
        return FXQuote(
            base, quote, bid, ask, self.t0 + timedelta(seconds=seconds),
            source, available_at,
        )

    def test_gbp_route_preserves_executable_bid_ask_and_uses_latest_event_time(self):
        quotes = [
            self.q("EUR", "GBP", 0.85500, 0.85510),
            self.q("GBP", "USD", 1.27000, 1.27010, 0.1),
        ]
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"), quotes, as_of=self.t0 + timedelta(seconds=0.2),
            max_component_age=timedelta(seconds=1),
            max_component_skew=timedelta(seconds=0.2),
        )
        self.assertAlmostEqual(result.bid, 0.85500 * 1.27000)
        self.assertAlmostEqual(result.ask, 0.85510 * 1.27010)
        self.assertLess(result.bid, result.mid)
        self.assertLess(result.mid, result.ask)
        # Crucial causality property: both component observations exist by this timestamp.
        self.assertEqual(result.timestamp, self.t0 + timedelta(seconds=0.1))
        self.assertAlmostEqual(result.component_skew_ms, 100.0)
        self.assertAlmostEqual(result.max_component_age_ms, 200.0)

    def test_inverse_leg_reverses_bid_ask_sides(self):
        quotes = [
            self.q("EUR", "JPY", 160.00, 160.02),
            self.q("USD", "JPY", 147.00, 147.02),
        ]
        result = reconstruct_cross(
            ("EUR", "JPY", "USD"), quotes, as_of=self.t0,
            max_component_age=timedelta(seconds=1),
            max_component_skew=timedelta(seconds=0),
        )
        self.assertAlmostEqual(result.bid, 160.00 / 147.02)
        self.assertAlmostEqual(result.ask, 160.02 / 147.00)

    def test_no_component_quote_after_asof_is_used(self):
        quotes = [
            self.q("EUR", "GBP", 0.855, 0.856, seconds=1),
            self.q("GBP", "USD", 1.27, 1.28),
        ]
        with self.assertRaisesRegex(SyntheticFXError, "non-future"):
            reconstruct_cross(("EUR", "GBP", "USD"), quotes, as_of=self.t0)

    def test_synthetic_timestamp_never_precedes_newest_component(self):
        quotes = [
            self.q("EUR", "GBP", .855, .856, seconds=0),
            self.q("GBP", "USD", 1.27, 1.28, seconds=.25),
        ]
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"), quotes,
            as_of=self.t0 + timedelta(seconds=.25),
            max_component_age=timedelta(seconds=1),
            max_component_skew=timedelta(seconds=.5),
        )
        self.assertGreaterEqual(result.timestamp, max(q.timestamp for q in quotes))
        self.assertLessEqual(result.timestamp, self.t0 + timedelta(seconds=.25))


    def test_late_received_quote_is_not_used_before_its_availability_time(self):
        quotes = [
            self.q("EUR", "GBP", .855, .856, available_seconds=1.0),
            self.q("GBP", "USD", 1.27, 1.28, available_seconds=0.0),
        ]
        with self.assertRaisesRegex(SyntheticFXError, "missing non-future"):
            reconstruct_cross(
                ("EUR", "GBP", "USD"), quotes,
                as_of=self.t0 + timedelta(seconds=0.5),
                max_component_age=timedelta(seconds=2),
                max_component_skew=timedelta(seconds=1),
            )
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"), quotes,
            as_of=self.t0 + timedelta(seconds=1.0),
            max_component_age=timedelta(seconds=2),
            max_component_skew=timedelta(seconds=1),
        )
        self.assertEqual(result.available_at, self.t0 + timedelta(seconds=1))
        self.assertTrue(result.availability_timestamps_verified)

    def test_event_time_fallback_is_marked_unverified_for_historical_replay(self):
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856), self.q("GBP", "USD", 1.27, 1.28)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        self.assertEqual(result.available_at, self.t0)
        self.assertFalse(result.availability_timestamps_verified)

    def test_route_agreement_rejects_asynchronous_availability_times(self):
        first = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856, available_seconds=0),
             self.q("GBP", "USD", 1.27, 1.28, available_seconds=0)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        second = reconstruct_cross(
            ("EUR", "JPY", "USD"),
            [self.q("EUR", "JPY", 160, 160.1, available_seconds=1),
             self.q("USD", "JPY", 147, 147.1, available_seconds=1)],
            as_of=self.t0 + timedelta(seconds=1), max_component_age=timedelta(seconds=2),
            max_component_skew=timedelta(0),
        )
        with self.assertRaisesRegex(SyntheticFXError, "availability times"):
            route_agreement({"GBP": first, "JPY": second})



    def test_component_receipt_skew_rejects_same_event_second_arriving_far_apart(self):
        quotes = [
            self.q("EUR", "GBP", .855, .856, seconds=0, available_seconds=0.0),
            self.q("GBP", "USD", 1.27, 1.28, seconds=0, available_seconds=2.0),
        ]
        with self.assertRaisesRegex(SyntheticFXError, "receipt timestamps"):
            reconstruct_cross(
                ("EUR", "GBP", "USD"), quotes,
                as_of=self.t0 + timedelta(seconds=2.1),
                max_component_age=timedelta(seconds=3),
                max_component_skew=timedelta(0),
                max_component_receipt_skew=timedelta(seconds=1),
            )

    def test_component_receipt_skew_is_recorded_when_within_limit(self):
        quotes = [
            self.q("EUR", "GBP", .855, .856, seconds=0, available_seconds=0.1),
            self.q("GBP", "USD", 1.27, 1.28, seconds=0, available_seconds=.6),
        ]
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"), quotes,
            as_of=self.t0 + timedelta(seconds=1),
            max_component_age=timedelta(seconds=2),
            max_component_skew=timedelta(0),
            max_component_receipt_skew=timedelta(seconds=1),
        )
        self.assertAlmostEqual(result.component_receipt_skew_ms, 500.0)
        self.assertTrue(result.availability_timestamps_verified)

    def test_component_receipt_skew_is_unverified_when_any_receipt_is_missing(self):
        quotes = [
            self.q("EUR", "GBP", .855, .856, available_seconds=.1),
            self.q("GBP", "USD", 1.27, 1.28),
        ]
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"), quotes,
            as_of=self.t0 + timedelta(seconds=1),
            max_component_age=timedelta(seconds=2),
            max_component_skew=timedelta(0),
        )
        self.assertIsNone(result.component_receipt_skew_ms)
        self.assertFalse(result.availability_timestamps_verified)

    def test_same_second_verified_tick_updates_select_latest_receipt(self):
        quotes = [
            self.q("EUR", "GBP", .8550, .8552, seconds=0, source="ScoreCM.com", available_seconds=.05),
            self.q("EUR", "GBP", .8551, .8553, seconds=0, source="ScoreCM.com", available_seconds=.15),
            self.q("GBP", "USD", 1.2700, 1.2702, seconds=0, source="ScoreCM.com", available_seconds=.10),
        ]
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"), FXQuoteBook(quotes),
            as_of=self.t0 + timedelta(seconds=.2),
            max_component_age=timedelta(seconds=1),
            max_component_skew=timedelta(seconds=0),
        )
        self.assertAlmostEqual(result.bid, .8551 * 1.2700)
        self.assertEqual(result.available_at, self.t0 + timedelta(seconds=.15))
        self.assertTrue(result.availability_timestamps_verified)

    def test_same_event_timestamp_updates_can_form_distinct_candle_observations(self):
        quotes = [
            self.q("EUR", "GBP", .8550, .8552, source="ScoreCM.com", available_seconds=.05),
            self.q("EUR", "GBP", .8551, .8553, source="ScoreCM.com", available_seconds=.15),
            self.q("GBP", "USD", 1.2700, 1.2702, source="ScoreCM.com", available_seconds=.05),
            self.q("GBP", "USD", 1.2701, 1.2703, source="ScoreCM.com", available_seconds=.15),
        ]
        book = FXQuoteBook(quotes)
        first = reconstruct_cross(
            ("EUR", "GBP", "USD"), book,
            as_of=self.t0 + timedelta(seconds=.1),
            max_component_age=timedelta(seconds=1),
            max_component_skew=timedelta(0),
        )
        second = reconstruct_cross(
            ("EUR", "GBP", "USD"), book,
            as_of=self.t0 + timedelta(seconds=.2),
            max_component_age=timedelta(seconds=1),
            max_component_skew=timedelta(0),
        )
        candles = aggregate_synthetic_candles(
            [first, second], timeframe="M15", minimum_observations=2
        )
        self.assertEqual(len(candles), 1)
        self.assertEqual(candles[0]["observation_count"], 2)
        self.assertEqual(candles[0]["unique_event_seconds"], 1)
        self.assertEqual(candles[0]["same_second_update_count"], 1)

    def test_stale_component_is_rejected(self):
        quotes = [
            self.q("EUR", "GBP", 0.855, 0.856),
            self.q("GBP", "USD", 1.27, 1.28, seconds=-10),
        ]
        with self.assertRaisesRegex(SyntheticFXError, "stale"):
            reconstruct_cross(
                ("EUR", "GBP", "USD"), quotes, as_of=self.t0,
                max_component_age=timedelta(seconds=2),
            )


    def test_indexed_quote_book_matches_direct_reconstruction(self):
        quotes = [
            self.q("EUR", "GBP", .8549, .8551, seconds=-1),
            self.q("EUR", "GBP", .8550, .8552, seconds=0),
            self.q("GBP", "USD", 1.2700, 1.2702, seconds=0),
        ]
        book = FXQuoteBook(quotes)
        direct = reconstruct_cross(
            ("EUR", "GBP", "USD"), quotes,
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        indexed = reconstruct_cross(
            ("EUR", "GBP", "USD"), book,
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        self.assertEqual(len(book), len(quotes))
        self.assertEqual(indexed, direct)

    def test_indexed_lookup_falls_back_to_latest_quote_already_received(self):
        quotes = [
            self.q("EUR", "GBP", .8549, .8551, seconds=-1, available_seconds=-1),
            self.q("EUR", "GBP", .8550, .8552, seconds=0, available_seconds=1),
            self.q("GBP", "USD", 1.2700, 1.2702, seconds=0, available_seconds=0),
        ]
        result = reconstruct_cross(
            ("EUR", "GBP", "USD"), FXQuoteBook(quotes),
            as_of=self.t0 + timedelta(seconds=.5),
            max_component_age=timedelta(seconds=2),
            max_component_skew=timedelta(seconds=1),
        )
        self.assertEqual(result.component_timestamps[0], self.t0 - timedelta(seconds=1))
        self.assertEqual(result.available_at, self.t0)

    def test_excessive_interleg_skew_is_rejected(self):
        quotes = [
            self.q("EUR", "GBP", 0.855, 0.856),
            self.q("GBP", "USD", 1.27, 1.28, seconds=1),
        ]
        with self.assertRaisesRegex(SyntheticFXError, "skew"):
            reconstruct_cross(
                ("EUR", "GBP", "USD"), quotes, as_of=self.t0 + timedelta(seconds=1),
                max_component_age=timedelta(seconds=2),
                max_component_skew=timedelta(milliseconds=500),
            )

    def test_same_time_different_sources_are_rejected_as_ambiguous(self):
        quotes = [
            self.q("EUR", "GBP", .855, .856, source="provider-a"),
            self.q("EUR", "GBP", .854, .857, source="provider-b"),
            self.q("GBP", "USD", 1.27, 1.28),
        ]
        with self.assertRaisesRegex(SyntheticFXError, "ambiguous"):
            reconstruct_cross(("EUR", "GBP", "USD"), quotes, as_of=self.t0)


    def test_unknown_provider_provenance_is_rejected(self):
        with self.assertRaisesRegex(SyntheticFXError, "explicitly identified"):
            FXQuote(
                "EUR", "GBP", .855, .856, self.t0,
                source="unknown",
            )

    def test_crossed_or_nonpositive_quote_is_rejected(self):
        with self.assertRaises(SyntheticFXError):
            self.q("EUR", "GBP", 0.86, 0.85)
        with self.assertRaises(SyntheticFXError):
            self.q("EUR", "GBP", 0, 0.85)

    def test_currency_path_must_not_repeat_nodes(self):
        with self.assertRaises(SyntheticFXError):
            reconstruct_cross(
                ("EUR", "GBP", "EUR", "USD"), [self.q("EUR", "GBP", .85, .86)],
                as_of=self.t0,
            )

    def test_standard_routes_are_independently_available(self):
        quotes = [
            self.q("EUR", "GBP", .855, .856),
            self.q("GBP", "USD", 1.27, 1.271),
            self.q("EUR", "JPY", 160, 160.1),
            self.q("USD", "JPY", 147, 147.1),
        ]
        routes = reconstruct_standard_routes(
            quotes, as_of=self.t0, max_component_skew=timedelta(0)
        )
        self.assertEqual(set(routes), {"GBP", "JPY"})
        self.assertEqual(routes["GBP"].route, ("EUR", "GBP", "USD"))


    def test_route_diagnostics_explain_unavailable_currency_legs(self):
        result = reconstruct_standard_routes_with_diagnostics(
            [self.q("EUR", "GBP", .855, .856)],
            as_of=self.t0,
        )
        self.assertIn("GBP", result["failures"])
        self.assertIn("JPY", result["failures"])
        self.assertIn("CHF", result["failures"])
        self.assertEqual(result["routes"], {})

    def test_route_agreement_reports_intersection_without_blending_prices(self):
        q1 = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .8550, .8552), self.q("GBP", "USD", 1.2700, 1.2702)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        q2 = reconstruct_cross(
            ("EUR", "JPY", "USD"),
            [self.q("EUR", "JPY", 160.0, 160.1), self.q("USD", "JPY", 147.0, 147.1)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        result = route_agreement({"GBP": q1, "JPY": q2})
        self.assertEqual(result["route_count"], 2)
        self.assertIn("bid_ask_intervals_overlap", result)
        self.assertIn("source_independence_status", result)
        self.assertNotIn("executable_intersection_exists", result)
        self.assertIn(result["status"], {
            "routes_with_overlapping_quote_intervals",
            "routes_with_disjoint_quote_intervals",
        })
        self.assertNotIn("consensus_price", result)


    def test_route_agreement_rejects_asynchronous_paths(self):
        q1 = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856), self.q("GBP", "USD", 1.27, 1.28)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        q2 = reconstruct_cross(
            ("EUR", "JPY", "USD"),
            [self.q("EUR", "JPY", 160, 160.1, seconds=2),
             self.q("USD", "JPY", 147, 147.1, seconds=2)],
            as_of=self.t0 + timedelta(seconds=2), max_component_skew=timedelta(0),
        )
        with self.assertRaisesRegex(SyntheticFXError, "cross-route synchronization"):
            route_agreement({"GBP": q1, "JPY": q2})


    def test_route_agreement_applies_component_receipt_skew_limit(self):
        gbp = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [
                self.q("EUR", "GBP", .855, .856, available_seconds=0),
                self.q("GBP", "USD", 1.27, 1.28, available_seconds=1.5),
            ],
            as_of=self.t0 + timedelta(seconds=2),
            max_component_age=timedelta(seconds=3),
            max_component_skew=timedelta(0),
            max_component_receipt_skew=timedelta(seconds=2),
        )
        jpy = reconstruct_cross(
            ("EUR", "JPY", "USD"),
            [
                self.q("EUR", "JPY", 160, 160.1, available_seconds=0),
                self.q("USD", "JPY", 147, 147.1, available_seconds=0),
            ],
            as_of=self.t0 + timedelta(seconds=2),
            max_component_age=timedelta(seconds=3),
            max_component_skew=timedelta(0),
        )
        with self.assertRaisesRegex(SyntheticFXError, "component receipt-time skew"):
            route_agreement(
                {"GBP": gbp, "JPY": jpy},
                max_route_skew=timedelta(seconds=3),
                max_component_receipt_skew=timedelta(seconds=1),
            )

    def test_candle_aggregation_uses_observed_path_and_adds_volatility_metrics(self):
        leg_a = [
            self.q("EUR", "GBP", .8550, .8551, seconds=0),
            self.q("EUR", "GBP", .8552, .8553, seconds=15),
            self.q("EUR", "GBP", .8551, .8552, seconds=30),
        ]
        leg_b = [
            self.q("GBP", "USD", 1.2700, 1.2701, seconds=0),
            self.q("GBP", "USD", 1.2701, 1.2702, seconds=15),
            self.q("GBP", "USD", 1.2700, 1.2701, seconds=30),
        ]
        observations = [
            reconstruct_cross(
                ("EUR", "GBP", "USD"), [a, b],
                as_of=a.timestamp, max_component_skew=timedelta(0),
            )
            for a, b in zip(leg_a, leg_b)
        ]
        candles = aggregate_synthetic_candles(
            observations, timeframe="M15", minimum_observations=2
        )
        self.assertEqual(len(candles), 1)
        candle = candles[0]
        self.assertEqual(candle["observation_count"], 3)
        self.assertAlmostEqual(candle["open"], observations[0].mid)
        self.assertAlmostEqual(candle["close"], observations[-1].mid)
        self.assertAlmostEqual(candle["high"], max(x.mid for x in observations))
        self.assertAlmostEqual(candle["low"], min(x.mid for x in observations))
        self.assertGreaterEqual(candle["realized_variance_observed_path"], 0)
        self.assertGreaterEqual(candle["range_variance_parkinson"], 0)
        self.assertIn("range_variance_garman_klass", candle)
        self.assertIn("range_variance_rogers_satchell", candle)
        self.assertFalse(candle["complete"])
        self.assertFalse(candle["model_eligible"])
        self.assertEqual(candle["quality_status"], "coverage_not_certified")
        self.assertEqual(candle["price_semantics"], "synthetic_quote_mid")


    def test_candle_open_and_close_follow_market_event_time_not_arrival_order(self):
        base = self.t0
        event_quotes = []
        for offset, factor, receipt_offset in (
            (0, 1.0, 40),
            (15, 1.001, 45),
            (30, 1.002, 35),
        ):
            event = base + timedelta(seconds=offset)
            received = base + timedelta(seconds=receipt_offset)
            legs = [
                FXQuote("EUR", "GBP", .8550 * factor, .8552 * factor,
                        event, "feed-a", received),
                FXQuote("GBP", "USD", 1.2700, 1.2702,
                        event, "feed-a", received),
            ]
            event_quotes.append(reconstruct_cross(
                ("EUR", "GBP", "USD"),
                legs,
                as_of=received,
                max_component_age=timedelta(seconds=60),
                max_component_skew=timedelta(0),
                max_component_receipt_skew=timedelta(0),
            ))
        # Arrival order is event+30, event+0, event+15. Each observation
        # still arrives after its source event timestamp.
        arrivals = [event_quotes[2], event_quotes[0], event_quotes[1]]
        candles = aggregate_synthetic_candles(
            arrivals, timeframe="M15", minimum_observations=2
        )
        self.assertEqual(len(candles), 1)
        self.assertAlmostEqual(candles[0]["open"], event_quotes[0].mid)
        self.assertAlmostEqual(candles[0]["close"], event_quotes[2].mid)
        self.assertEqual(
            candles[0]["first_quote_event_at"],
            base.isoformat().replace("+00:00", "Z"),
        )
        self.assertEqual(
            candles[0]["last_quote_event_at"],
            (base + timedelta(seconds=30)).isoformat().replace("+00:00", "Z"),
        )

    def test_single_observation_does_not_create_candle(self):
        quote = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856), self.q("GBP", "USD", 1.27, 1.28)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        self.assertEqual(
            aggregate_synthetic_candles([quote], timeframe="M15", minimum_observations=2),
            [],
        )

    def test_duplicate_synthetic_timestamps_are_rejected(self):
        quote = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856), self.q("GBP", "USD", 1.27, 1.28)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        with self.assertRaisesRegex(SyntheticFXError, "duplicate"):
            aggregate_synthetic_candles([quote, quote], timeframe="M15")


    def test_candle_aggregation_rejects_mixed_routes(self):
        gbp = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856), self.q("GBP", "USD", 1.27, 1.28)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        # Shift the second route by one second to avoid the duplicate-time guard;
        # the route-integrity guard should reject the mixed OHLC series.
        jpy = reconstruct_cross(
            ("EUR", "JPY", "USD"),
            [self.q("EUR", "JPY", 160, 160.1, seconds=1),
             self.q("USD", "JPY", 147, 147.1, seconds=1)],
            as_of=self.t0 + timedelta(seconds=1), max_component_skew=timedelta(0),
        )
        with self.assertRaisesRegex(SyntheticFXError, "exactly one route"):
            aggregate_synthetic_candles([gbp, jpy], timeframe="M15", minimum_observations=2)

    def test_unsupported_timeframe_is_rejected(self):
        quote = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856), self.q("GBP", "USD", 1.27, 1.28)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        with self.assertRaisesRegex(SyntheticFXError, "unsupported"):
            aggregate_synthetic_candles([quote], timeframe="W1", minimum_observations=2)

    def test_d1_bucket_uses_utc_calendar_day_open(self):
        first = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [
                self.q("EUR", "GBP", .8550, .8552, seconds=60),
                self.q("GBP", "USD", 1.2700, 1.2702, seconds=60),
            ],
            as_of=self.t0 + timedelta(seconds=60),
            max_component_skew=timedelta(0),
        )
        second = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [
                self.q("EUR", "GBP", .8551, .8553, seconds=120),
                self.q("GBP", "USD", 1.2701, 1.2703, seconds=120),
            ],
            as_of=self.t0 + timedelta(seconds=120),
            max_component_skew=timedelta(0),
        )
        candles = aggregate_synthetic_candles(
            [first, second], timeframe="D1", minimum_observations=2
        )
        self.assertEqual(len(candles), 1)
        expected = self.t0.replace(hour=0, minute=0, second=0, microsecond=0)
        self.assertEqual(
            candles[0]["time"],
            expected.isoformat().replace("+00:00", "Z"),
        )


if __name__ == "__main__":
    unittest.main()
