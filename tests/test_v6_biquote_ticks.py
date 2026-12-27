import unittest
from datetime import datetime, timezone

from v6.biquote_ticks import (
    BiQuoteError,
    BiQuoteSignalRConnection,
    decode_signalr_frames,
    parse_history,
    parse_tick,
)


class BiQuoteTickTests(unittest.TestCase):
    def test_parse_tick_preserves_bid_ask_source_and_receipt_time(self):
        receipt = datetime(2026, 12, 26, 12, 0, 1, tzinfo=timezone.utc)
        quote = parse_tick("EURGBP", {
            "symbol": "EURGBP", "bid": 0.8550, "ask": 0.8552,
            "timestamp": "2026-12-26T12:00:00Z", "source": "ScoreCM.com",
            "last": 0, "volume": 0,
        }, available_at=receipt)
        self.assertEqual(quote.base, "EUR")
        self.assertEqual(quote.quote, "GBP")
        self.assertAlmostEqual(quote.mid, 0.8551)
        self.assertEqual(quote.source, "BiQuote:ScoreCM.com")
        self.assertEqual(quote.available_at, receipt)

    def test_parse_tick_rejects_payload_symbol_mismatch(self):
        with self.assertRaisesRegex(BiQuoteError, "symbol_mismatch"):
            parse_tick("EURGBP", {
                "symbol": "GBPUSD", "bid": 1.27, "ask": 1.2702,
                "timestamp": "2026-12-26T12:00:00Z",
            })

    def test_parse_tick_marks_missing_upstream_source_as_unverified_label(self):
        quote = parse_tick("GBPUSD", {
            "bid": 1.27, "ask": 1.2702,
            "timestamp": "2026-12-26T12:00:00Z",
        })
        self.assertEqual(quote.source, "BiQuote:source_unreported")
        self.assertIsNone(quote.available_at)

    def test_rejects_invalid_bid_ask_and_naive_timestamp(self):
        with self.assertRaises(BiQuoteError):
            parse_tick("EURGBP", {
                "bid": 0.856, "ask": 0.855,
                "timestamp": "2026-12-26T12:00:00Z",
            })
        with self.assertRaises(BiQuoteError):
            parse_tick("EURGBP", {
                "bid": 0.855, "ask": 0.856,
                "timestamp": "2026-12-26T12:00:00",
            })

    def test_history_collapses_same_second_and_marks_receipt_time_unverified(self):
        quotes, metadata = parse_history("EURGBP", [
            {"bid": .8550, "ask": .8552, "timestamp": "2026-12-26T12:00:00Z", "source": "A"},
            {"bid": .8551, "ask": .8553, "timestamp": "2026-12-26T12:00:00Z", "source": "A"},
            {"bid": .8552, "ask": .8554, "timestamp": "2026-12-01T11:59:59Z", "source": "A"},
        ])
        self.assertEqual(len(quotes), 2)
        self.assertAlmostEqual(quotes[-1].bid, .8551)
        self.assertIsNone(quotes[-1].available_at)
        self.assertEqual(metadata["same_second_collisions_collapsed"], 1)
        self.assertFalse(metadata["availability_timestamps_verified"])
        self.assertEqual(metadata["history_scope"], "provider_recent_tick_window_max_1000_not_full_archive")



    def test_history_rejects_future_dated_ticks_before_latest_watermark(self):
        now = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
        quotes, metadata = parse_history(
            "EURGBP",
            [
                {"bid": .855, "ask": .8552, "timestamp": "2026-12-27T09:59:59Z", "source": "A"},
                {"bid": .999, "ask": .9992, "timestamp": "2026-12-27T10:00:10Z", "source": "A"},
            ],
            now=now,
        )
        self.assertEqual(len(quotes), 1)
        self.assertAlmostEqual(quotes[0].bid, .855)
        self.assertEqual(metadata["future_dated_rows_rejected"], 1)
        self.assertEqual(metadata["rejected_rows"], 1)


    def test_history_rejects_even_small_future_timestamp_skew(self):
        now = datetime(2026, 12, 27, 10, 0, tzinfo=timezone.utc)
        quotes, metadata = parse_history(
            "EURGBP",
            [
                {"bid": .855, "ask": .8552,
                 "timestamp": "2026-12-27T09:59:59Z", "source": "A"},
                {"bid": .856, "ask": .8562,
                 "timestamp": "2026-12-27T10:00:01Z", "source": "A"},
            ],
            now=now,
        )
        self.assertEqual(len(quotes), 1)
        self.assertEqual(metadata["future_dated_rows_rejected"], 1)
        self.assertAlmostEqual(quotes[0].bid, .855)

    def test_boolean_bid_ask_values_are_rejected(self):
        with self.assertRaisesRegex(BiQuoteError, "boolean_invalid"):
            parse_tick("EURGBP", {
                "bid": True, "ask": .856,
                "timestamp": "2026-12-26T12:00:00Z",
            })

    def test_signalr_client_ping_uses_json_protocol_type_six(self):
        class FakeWebSocket:
            def __init__(self):
                self.sent = []

            def send(self, payload):
                self.sent.append(payload)

        socket = FakeWebSocket()
        connection = BiQuoteSignalRConnection(socket, ("EURGBP",))
        connection.ping()
        self.assertEqual(socket.sent, ['{"type": 6}\x1e'])
        self.assertEqual(connection.client_ping_count, 1)
        self.assertIsNotNone(connection.last_client_ping_at_utc)
        self.assertGreater(connection.last_client_ping_monotonic, 0)




    def test_open_requires_signalr_empty_handshake_response_and_measures_each_stage(self):
        class FakeResponse:
            def raise_for_status(self):
                return None
            def json(self):
                return {"connectionToken": "test-connection-token"}

        class FakeSession:
            def post(self, *_args, **_kwargs):
                return FakeResponse()

        class FakeWebSocket:
            def __init__(self):
                self.sent = []
                self.closed = False
            def send(self, value):
                self.sent.append(value)
            def recv(self):
                return "{}\x1e"
            def settimeout(self, _timeout):
                return None
            def close(self):
                self.closed = True

        socket = FakeWebSocket()
        connection = BiQuoteSignalRConnection.open(
            ("EURGBP",),
            timeout=1.0,
            session=FakeSession(),
            websocket_factory=lambda *_args, **_kwargs: socket,
        )
        self.assertEqual(socket.sent[0], '{"protocol": "json", "version": 1}\x1e')
        self.assertIn('"target": "Subscribe"', socket.sent[1])
        for field in (
            "negotiate_duration_ms",
            "websocket_transport_open_duration_ms",
            "signalr_handshake_duration_ms",
            "subscription_send_duration_ms",
            "socket_open_duration_ms",
        ):
            self.assertGreaterEqual(getattr(connection, field), 0.0)
        self.assertIsNotNone(connection.subscription_request_sent_at_utc)

    def test_open_rejects_nonempty_first_signalr_handshake_frame(self):
        class FakeResponse:
            def raise_for_status(self):
                return None
            def json(self):
                return {"connectionToken": "test-connection-token"}

        class FakeSession:
            def post(self, *_args, **_kwargs):
                return FakeResponse()

        class FakeWebSocket:
            def __init__(self):
                self.closed = False
            def send(self, _value):
                return None
            def recv(self):
                return '{"type":6}\x1e'
            def close(self):
                self.closed = True

        socket = FakeWebSocket()
        with self.assertRaisesRegex(BiQuoteError, "handshake_rejected"):
            BiQuoteSignalRConnection.open(
                ("EURGBP",),
                timeout=1.0,
                session=FakeSession(),
                websocket_factory=lambda *_args, **_kwargs: socket,
            )
        self.assertTrue(socket.closed)

    def test_client_ping_measures_local_send_duration_not_network_rtt(self):
        class FakeWebSocket:
            def send(self, _value):
                return None
        connection = BiQuoteSignalRConnection(FakeWebSocket(), ("EURGBP",))
        connection.ping()
        self.assertGreaterEqual(connection.last_client_ping_send_duration_ms, 0.0)
        self.assertEqual(connection.client_ping_count, 1)

    def test_signalr_subscribe_invocation_ack_is_recorded(self):
        class FakeWebSocket:
            def settimeout(self, _timeout):
                return None
            def recv(self):
                return '{"type":3,"invocationId":"synthetic-fx-v1"}\x1e'

        connection = BiQuoteSignalRConnection(FakeWebSocket(), ("EURGBP",))
        events = connection.receive(timeout=0.1)
        self.assertEqual(events, [])
        self.assertTrue(connection.subscription_ack_received)
        self.assertIsNotNone(connection.subscription_ack_at_utc)
        self.assertIsNone(connection.subscription_ack_error)

    def test_signalr_subscribe_invocation_error_is_not_treated_as_ack(self):
        class FakeWebSocket:
            def settimeout(self, _timeout):
                return None
            def recv(self):
                return '{"type":3,"invocationId":"synthetic-fx-v1","error":"subscribe denied"}\x1e'

        connection = BiQuoteSignalRConnection(FakeWebSocket(), ("EURGBP",))
        with self.assertRaisesRegex(BiQuoteError, "subscription_rejected:subscribe denied"):
            connection.receive(timeout=0.1)
        self.assertFalse(connection.subscription_ack_received)
        self.assertEqual(connection.subscription_ack_error, "subscribe denied")

    def test_signalr_server_close_frame_raises_connection_error(self):
        class FakeWebSocket:
            def settimeout(self, _timeout):
                return None
            def recv(self):
                return '{"type":7,"error":"server maintenance"}\x1e'

        connection = BiQuoteSignalRConnection(FakeWebSocket(), ("EURGBP",))
        with self.assertRaisesRegex(BiQuoteError, "server_closed:server maintenance"):
            connection.receive(timeout=0.1)

    def test_signalr_frames_decode_and_ignore_other_messages(self):
        frames = decode_signalr_frames(
            '{"type":1,"target":"ReceiveTick","arguments":[{"symbol":"EURGBP"}]}\x1e'
            '{"type":6}\x1e'
        )
        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0]["target"], "ReceiveTick")
        self.assertEqual(frames[1]["type"], 6)


if __name__ == "__main__":
    unittest.main()
