import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


UTC = datetime.timezone.utc


def _setup(now=None, candle_age_minutes=60):
    now = now or datetime.datetime.now(UTC)
    created = now - datetime.timedelta(minutes=10)
    candle = now - datetime.timedelta(minutes=candle_age_minutes)
    return {
        "signal": "BUY",
        "forecast_days": 3,
        "created_at": created.isoformat(),
        "candle_timestamp_utc": candle.isoformat(),
    }


def test_entry_setup_freshness_accepts_recent_valid_setup():
    now = datetime.datetime.now(UTC)
    assert main.is_entry_setup_fresh(_setup(now), now_utc=now)


def test_entry_setup_freshness_rejects_expired_setup():
    now = datetime.datetime.now(UTC)
    setup = _setup(now)
    setup["created_at"] = (now - datetime.timedelta(days=3)).isoformat()
    assert not main.is_entry_setup_fresh(setup, now_utc=now)


def test_entry_setup_freshness_rejects_missing_or_stale_candle_timestamp():
    now = datetime.datetime.now(UTC)
    missing = _setup(now)
    missing.pop("candle_timestamp_utc")
    stale = _setup(now, candle_age_minutes=136)
    assert not main.is_entry_setup_fresh(missing, now_utc=now)
    assert not main.is_entry_setup_fresh(stale, now_utc=now)


def test_entry_setup_freshness_rejects_future_candle_and_naive_creation_time():
    now = datetime.datetime.now(UTC)
    future = _setup(now, candle_age_minutes=-1)
    naive = _setup(now)
    naive["created_at"] = now.replace(tzinfo=None).isoformat()
    assert not main.is_entry_setup_fresh(future, now_utc=now)
    assert not main.is_entry_setup_fresh(naive, now_utc=now)


def test_entry_setup_freshness_rejects_invalid_signal_and_horizon():
    now = datetime.datetime.now(UTC)
    invalid_signal = _setup(now)
    invalid_signal["signal"] = "HOLD"
    invalid_horizon = _setup(now)
    invalid_horizon["forecast_days"] = 0
    assert not main.is_entry_setup_fresh(invalid_signal, now_utc=now)
    assert not main.is_entry_setup_fresh(invalid_horizon, now_utc=now)
