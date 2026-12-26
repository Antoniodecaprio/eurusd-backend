import unittest
from datetime import datetime, timedelta, timezone

from v6.synthetic_capture import SyntheticCaptureService
from v6.synthetic_fx import FXQuote


class SyntheticCaptureTests(unittest.TestCase):
    def test_live_component_tick_only_updates_its_own_route(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        event = now.replace(microsecond=0)
        seed_time = event - timedelta(seconds=1)
        receipt = now - timedelta(seconds=2)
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

    def test_out_of_order_live_tick_does_not_replace_newer_quote(self):
        service = SyntheticCaptureService(enabled=False)
        now = datetime.now(timezone.utc)
        newest = now.replace(microsecond=0)
        old = newest - timedelta(seconds=5)
        receipt = now - timedelta(seconds=1)
        service._latest["EURGBP"] = FXQuote(
            "EUR", "GBP", .8552, .8554, newest, "BiQuote:ScoreCM.com", receipt
        )
        service._accept_live_tick("EURGBP", {
            "symbol": "EURGBP", "bid": .8540, "ask": .8542,
            "timestamp": old.isoformat().replace("+00:00", "Z"),
            "source": "ScoreCM.com",
        })
        self.assertEqual(service._latest["EURGBP"].timestamp, newest)
        self.assertEqual(service.status()["out_of_order_ticks"], 1)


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
            self.assertTrue(archived[(route, "M15")])
            self.assertEqual(archived[(route, "M15")][0]["observation_count"], 3)

    def test_disabled_service_does_not_start_thread(self):
        service = SyntheticCaptureService(enabled=False)
        service.start()
        state = service.status()
        self.assertFalse(state["enabled"])
        self.assertFalse(state["thread_alive"])
        self.assertEqual(state["status"], "disabled")


if __name__ == "__main__":
    unittest.main()
