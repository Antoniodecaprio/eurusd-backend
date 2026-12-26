import unittest
from datetime import datetime, timedelta, timezone

from v6.synthetic_fx import (
    FXQuote,
    SyntheticFXError,
    aggregate_synthetic_candles,
    reconstruct_cross,
    reconstruct_standard_routes,
)


UTC = timezone.utc


class SyntheticFXTests(unittest.TestCase):
    def setUp(self):
        self.t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC)

    def q(self, base, quote, bid, ask, seconds=0, source="feed-a"):
        return FXQuote(base, quote, bid, ask, self.t0 + timedelta(seconds=seconds), source)

    def test_gbp_route_preserves_executable_bid_ask(self):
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
        self.assertEqual(result.timestamp, self.t0)
        self.assertAlmostEqual(result.component_skew_ms, 100.0)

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

    def test_future_quote_is_never_used(self):
        quotes = [
            self.q("EUR", "GBP", 0.855, 0.856, seconds=1),
            self.q("GBP", "USD", 1.27, 1.28),
        ]
        with self.assertRaisesRegex(SyntheticFXError, "non-future"):
            reconstruct_cross(("EUR", "GBP", "USD"), quotes, as_of=self.t0)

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

    def test_candle_aggregation_uses_observed_path_not_component_ohlc_extremes(self):
        quotes = [
            self.q("EUR", "GBP", .8550, .8551, seconds=0),
            self.q("EUR", "GBP", .8552, .8553, seconds=15),
        ]
        gbp = [
            self.q("GBP", "USD", 1.2700, 1.2701, seconds=0),
            self.q("GBP", "USD", 1.2701, 1.2702, seconds=15),
        ]
        observations = [
            reconstruct_cross(
                ("EUR", "GBP", "USD"), [quotes[0], gbp[0]],
                as_of=self.t0, max_component_skew=timedelta(0),
            ),
            reconstruct_cross(
                ("EUR", "GBP", "USD"), [quotes[1], gbp[1]],
                as_of=self.t0 + timedelta(seconds=15),
                max_component_age=timedelta(seconds=1),
                max_component_skew=timedelta(0),
            ),
        ]
        candles = aggregate_synthetic_candles(
            observations, timeframe="M15", minimum_observations=2
        )
        self.assertEqual(len(candles), 1)
        candle = candles[0]
        self.assertEqual(candle["observation_count"], 2)
        self.assertAlmostEqual(candle["open"], observations[0].mid)
        self.assertAlmostEqual(candle["close"], observations[1].mid)
        self.assertAlmostEqual(candle["high"], max(x.mid for x in observations))
        self.assertAlmostEqual(candle["low"], min(x.mid for x in observations))
        self.assertFalse(candle["complete"])

    def test_single_observation_does_not_create_default_candle(self):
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
            aggregate_synthetic_candles(
                [quote, quote], timeframe="M15", minimum_observations=1
            )

    def test_unsupported_timeframe_is_rejected(self):
        quote = reconstruct_cross(
            ("EUR", "GBP", "USD"),
            [self.q("EUR", "GBP", .855, .856), self.q("GBP", "USD", 1.27, 1.28)],
            as_of=self.t0, max_component_skew=timedelta(0),
        )
        with self.assertRaisesRegex(SyntheticFXError, "unsupported"):
            aggregate_synthetic_candles([quote], timeframe="D1", minimum_observations=1)


if __name__ == "__main__":
    unittest.main()
