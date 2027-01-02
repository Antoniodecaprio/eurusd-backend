import json
from datetime import datetime, timezone

from v6.live_twelvedata import LiveFeed


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def price(value, when):
    return json.dumps({"event": "price", "symbol": "EUR/USD", "price": value, "timestamp": when})


def test_candles_are_exact_and_roll_over():
    feed = LiveFeed()
    for value, when in [(1.0500, "2027-01-04T10:00:03"), (1.0508, "2027-01-04T10:00:07"),
                        (1.0495, "2027-01-04T10:00:12"), (1.0503, "2027-01-04T10:14:59")]:
        feed.handle(price(value, at(when)))
    m15 = feed.snapshot(at("2027-01-04T10:15:00"))["candles"]["M15"]
    assert (m15["open"], m15["high"], m15["low"], m15["close"]) == (1.0500, 1.0508, 1.0495, 1.0503)
    feed.handle(price(1.0510, at("2027-01-04T10:15:00")))
    candles = feed.snapshot(at("2027-01-04T10:15:01"))["candles"]
    assert candles["M15"]["open"] == 1.0510 and candles["M15"]["time"].startswith("2027-01-04T10:15:00")
    assert candles["H1"]["low"] == 1.0495 and candles["H1"]["close"] == 1.0510


def test_late_and_bad_messages_change_nothing():
    feed = LiveFeed()
    feed.handle(price(1.05, at("2027-01-04T10:00:10")))
    for message in [price(1.09, at("2027-01-04T10:00:05")), price(-1, at("2027-01-04T10:00:20")),
                    price("nan", at("2027-01-04T10:00:20")), "not json", "[]", "{}"]:
        feed.handle(message)
    assert feed.snapshot(at("2027-01-04T10:00:30"))["price"] == 1.05


def test_weekend_prices_are_shown_but_named_closed_and_age():
    feed = LiveFeed()
    feed.handle(price(1.05419, at("2027-01-02T05:00:00")))
    shot = feed.snapshot(at("2027-01-02T05:05:00"))
    assert shot["market_session_status"] == "closed_weekend"
    assert shot["price"] == 1.05419 and shot["fresh"] is False


def test_refused_subscription_is_reported():
    feed = LiveFeed()
    feed.handle(json.dumps({"event": "subscribe-status", "status": "error", "fails": [{"symbol": "EUR/USD"}]}))
    assert feed.snapshot()["connection"] == "subscription_refused"


def test_without_a_key_no_connection_is_started(monkeypatch):
    monkeypatch.delenv("TWELVE_DATA_KEY", raising=False)
    feed = LiveFeed()
    feed.touch()
    assert feed.snapshot()["connection"] == "not_configured"


def test_candle_started_part_way_is_marked_partial():
    feed = LiveFeed()
    start = 1_798_999_200  # exactly on an hour
    feed.handle(json.dumps({"event": "price", "symbol": "EUR/USD", "price": 1.05, "timestamp": start + 600}))
    assert "partial_since" in feed.snapshot(now=start + 601)["candles"]["H1"]
    feed.handle(json.dumps({"event": "price", "symbol": "EUR/USD", "price": 1.06, "timestamp": start + 3601}))
    assert "partial_since" not in feed.snapshot(now=start + 3602)["candles"]["H1"]
