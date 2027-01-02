import json
from datetime import datetime, timezone

from v6.live_twelvedata import LiveFeed


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


def price(value, when):
    return json.dumps({"event": "price", "symbol": "EUR/USD", "price": value, "timestamp": when})


def test_candles_are_exact_and_roll_over():
    feed = LiveFeed()
    for value, when in [(1.0500, "2027-01-04T10:14:03"), (1.0508, "2027-01-04T10:14:07"),
                        (1.0495, "2027-01-04T10:14:12"), (1.0503, "2027-01-04T10:14:59")]:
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
                    price("nan", at("2027-01-04T10:00:20")), price(1.05, 1e300),
                    "not json", "[]", "{}"]:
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
    updated = feed.snapshot(now=start + 3602)["candles"]["H1"]
    assert "partial_since" in updated
    assert updated["continuity"] == "after_reconnect"


def test_same_second_distinct_prices_are_retained_as_one_event_second():
    feed = LiveFeed()
    stamp = at("2027-01-04T10:00:10")
    assert feed.handle(price(1.0500, stamp)) is True
    assert feed.handle(price(1.0510, stamp)) is True
    candle = feed.snapshot(now=stamp + 1)["candles"]["M15"]
    assert (candle["open"], candle["high"], candle["low"], candle["close"]) == (
        1.0500, 1.0510, 1.0500, 1.0510
    )


def test_reconnect_starts_a_new_partial_candle_segment():
    feed = LiveFeed()
    feed.mark_connection_opened()
    feed.handle(price(1.0500, at("2027-01-04T10:02:00")))
    feed.handle(price(1.0520, at("2027-01-04T10:03:00")))
    feed.mark_disconnected()
    feed.mark_connection_opened()
    feed.handle(price(1.0510, at("2027-01-04T10:04:00")))

    shot = feed.snapshot(now=at("2027-01-04T10:04:01"))
    candle = shot["candles"]["M15"]
    assert (candle["open"], candle["high"], candle["low"], candle["close"]) == (
        1.0510, 1.0510, 1.0510, 1.0510
    )
    assert candle["partial_since"] == "2027-01-04T10:04:00+00:00"
    assert candle["continuity"] == "after_reconnect"
    assert shot["stream_gap_count"] == 1
    assert shot["price_received_on_connection"] is True


def test_long_event_gap_without_socket_close_resets_current_candle():
    feed = LiveFeed()
    feed.mark_connection_opened()
    feed.handle(price(1.0500, at("2027-01-04T10:02:00")))
    feed.handle(price(1.0520, at("2027-01-04T10:05:00")))
    candle = feed.snapshot(now=at("2027-01-04T10:05:01"))["candles"]["M15"]
    assert (candle["open"], candle["high"], candle["low"], candle["close"]) == (
        1.0520, 1.0520, 1.0520, 1.0520
    )
    assert candle["continuity"] == "after_reconnect"
    assert candle["partial_since"] == "2027-01-04T10:05:00+00:00"


def test_previous_connection_price_is_not_fresh_after_reconnect():
    feed = LiveFeed()
    stamp = at("2027-01-04T10:00:10")
    feed.mark_connection_opened()
    feed.handle(price(1.05, stamp))
    assert feed.snapshot(now=stamp + 1)["fresh"] is True

    feed.mark_disconnected()
    feed.mark_connection_opened()
    shot = feed.snapshot(now=stamp + 2)
    assert shot["fresh"] is False
    assert shot["price_received_on_connection"] is False
    feed.handle(price(1.0501, stamp + 3))
    assert feed.snapshot(now=stamp + 4)["fresh"] is True


def test_live_endpoint_requires_worker_shared_secret(monkeypatch):
    import pytest
    from fastapi import HTTPException
    from v6.live_twelvedata import _assert_live_access

    monkeypatch.setenv("V6_SYNTHETIC_API_KEY", "test-secret")
    with pytest.raises(HTTPException) as missing:
        _assert_live_access(None)
    assert missing.value.status_code == 401
    with pytest.raises(HTTPException) as wrong:
        _assert_live_access("wrong")
    assert wrong.value.status_code == 401
    _assert_live_access("test-secret")


def test_live_endpoint_fails_closed_when_shared_secret_is_missing(monkeypatch):
    import pytest
    from fastapi import HTTPException
    from v6.live_twelvedata import _assert_live_access

    monkeypatch.delenv("V6_SYNTHETIC_API_KEY", raising=False)
    with pytest.raises(HTTPException) as missing:
        _assert_live_access("anything")
    assert missing.value.status_code == 503


def test_prior_candle_is_marked_partial_when_reconnect_crosses_its_boundary():
    feed = LiveFeed()
    feed.mark_connection_opened()
    feed.handle(price(1.0500, at("2027-01-04T10:13:00")))
    feed.mark_disconnected()
    feed.mark_connection_opened()
    feed.handle(price(1.0505, at("2027-01-04T10:15:01")))

    m15 = feed.snapshot(now=at("2027-01-04T10:15:02"))["candles"]["M15"]
    assert m15["previous_partial"] == {
        "time": "2027-01-04T10:00:00+00:00",
        "partial_since": "2027-01-04T10:13:00+00:00",
        "continuity": "interrupted_before_close",
    }
