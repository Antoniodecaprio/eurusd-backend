from datetime import datetime, timezone

from v6.live_candles import SourceCandleBook


def test_tick_updates_all_forming_timeframes_without_closing_candle():
    book = SourceCandleBook("twelve_data")
    first = book.ingest(price=1.08420, event_time="2027-01-04T01:00:03Z")
    second = book.ingest(price=1.08435, event_time="2027-01-04T01:00:19Z")
    third = book.ingest(price=1.08415, event_time="2027-01-04T01:00:25Z")

    assert first["accepted"] and second["accepted"] and third["accepted"]
    forming = book.snapshot()["forming"]
    assert set(forming) == {"M15", "H1", "H4", "D1"}
    for candle in forming.values():
        assert candle["open"] == 1.08420
        assert candle["high"] == 1.08435
        assert candle["low"] == 1.08415
        assert candle["close"] == 1.08415
        assert candle["observation_count"] == 3
        assert candle["status"] == "forming"


def test_new_bucket_moves_previous_candle_to_provisional_only():
    book = SourceCandleBook("twelve_data")
    book.ingest(price=1.08, event_time="2027-01-04T01:14:59Z")
    book.ingest(price=1.09, event_time="2027-01-04T01:15:00Z")
    state = book.snapshot()

    assert state["forming"]["M15"]["time"] == "2027-01-04T01:15:00Z"
    previous = state["provisional_recent"]["M15"][-1]
    assert previous["time"] == "2027-01-04T01:00:00Z"
    assert previous["status"] == "provisional"
    assert state["persistence"] == "none"
    assert state["forecast_eligible"] is False


def test_same_second_distinct_prices_are_not_dropped_as_duplicates():
    book = SourceCandleBook("twelve_data")
    a = book.ingest(price=1.08, event_time="2027-01-04T01:00:01Z")
    b = book.ingest(price=1.081, event_time="2027-01-04T01:00:01Z")
    assert a["accepted"] and b["accepted"]
    candle = book.snapshot()["forming"]["M15"]
    assert candle["open"] == 1.08
    assert candle["close"] == 1.081
    assert candle["observation_count"] == 2


def test_exact_duplicate_is_ignored_and_counted():
    book = SourceCandleBook("twelve_data")
    book.ingest(price=1.08, event_time="2027-01-04T01:00:01Z")
    duplicate = book.ingest(price=1.08, event_time="2027-01-04T01:00:01Z")
    assert duplicate["duplicate"] is True
    assert book.snapshot()["counters"]["duplicates"] == 1
    assert book.snapshot()["forming"]["H1"]["observation_count"] == 1


def test_out_of_order_event_cannot_rewrite_newer_candle():
    book = SourceCandleBook("twelve_data")
    book.ingest(price=1.08, event_time="2027-01-04T02:00:01Z")
    late = book.ingest(price=1.07, event_time="2027-01-04T01:59:59Z")
    assert late["accepted"] is False
    assert late["reason"] == "out_of_order_event"
    assert book.snapshot()["forming"]["H1"]["close"] == 1.08


def test_source_books_are_isolated():
    td = SourceCandleBook("twelve_data")
    derived = SourceCandleBook("currency_derived")
    td.ingest(price=1.08, event_time="2027-01-04T01:00:01Z")
    derived.ingest(price=1.09, event_time="2027-01-04T01:00:01Z")
    assert td.snapshot()["forming"]["H1"]["close"] == 1.08
    assert derived.snapshot()["forming"]["H1"]["close"] == 1.09


def test_rejects_naive_timestamp_and_non_positive_price():
    book = SourceCandleBook("twelve_data")
    naive = book.ingest(price=1.08, event_time=datetime(2027, 1, 4, tzinfo=timezone.utc).replace(tzinfo=None))
    invalid = book.ingest(price=0, event_time="2027-01-04T01:00:01Z")
    assert not naive["accepted"]
    assert not invalid["accepted"]
    assert book.snapshot()["counters"]["rejected"] == 2


def test_older_tick_within_same_h1_bucket_cannot_rewind_close():
    book = SourceCandleBook("twelve_data")
    book.ingest(price=1.08, event_time="2027-01-04T01:14:59Z")
    late = book.ingest(price=1.07, event_time="2027-01-04T01:00:01Z")
    assert late["accepted"] is False
    assert late["reason"] == "out_of_order_event"
    assert book.snapshot()["forming"]["H1"]["close"] == 1.08
