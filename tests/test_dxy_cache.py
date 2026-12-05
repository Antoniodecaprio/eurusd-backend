import pandas as pd

import main


class FakeTicker:
    calls = 0
    frame = None
    fail = False

    def __init__(self, symbol):
        assert symbol == "DX-Y.NYB"

    def history(self, **kwargs):
        type(self).calls += 1
        if type(self).fail:
            raise RuntimeError("provider unavailable")
        return type(self).frame.copy()


def _frame():
    return pd.DataFrame(
        {"Close": [100.0, 100.5]},
        index=pd.date_range("2026-12-01", periods=2, freq="h", tz="UTC"),
    )


def _reset(monkeypatch):
    FakeTicker.calls = 0
    FakeTicker.frame = _frame()
    FakeTicker.fail = False
    monkeypatch.setattr(main.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(main, "_DXY_CACHE_FRAME", None)
    monkeypatch.setattr(main, "_DXY_CACHE_TIME", 0.0)
    monkeypatch.setattr(main, "_DXY_FAILURE_UNTIL", 0.0)


def test_dxy_cache_reuses_successful_history(monkeypatch):
    _reset(monkeypatch)
    first, status1 = main.fetch_dxy_hourly_cached()
    second, status2 = main.fetch_dxy_hourly_cached()
    assert status1 == "fresh"
    assert status2 == "cached"
    assert FakeTicker.calls == 1
    first.iloc[0, 0] = -1
    assert second.iloc[0, 0] == 100.0


def test_dxy_cache_cools_down_after_provider_failure(monkeypatch):
    _reset(monkeypatch)
    FakeTicker.fail = True
    first, status1 = main.fetch_dxy_hourly_cached()
    second, status2 = main.fetch_dxy_hourly_cached()
    assert first.empty and second.empty
    assert status1 == "unavailable"
    assert status2 == "cooldown_unavailable"
    assert FakeTicker.calls == 1


def test_dxy_cache_does_not_hold_lock_during_provider_call(monkeypatch):
    _reset(monkeypatch)
    observed = {"acquired": False}

    class LockCheckingTicker(FakeTicker):
        def history(self, **kwargs):
            observed["acquired"] = main._DXY_CACHE_LOCK.acquire(blocking=False)
            if observed["acquired"]:
                main._DXY_CACHE_LOCK.release()
            return super().history(**kwargs)

    monkeypatch.setattr(main.yf, "Ticker", LockCheckingTicker)
    frame, status = main.fetch_dxy_hourly_cached()
    assert status == "fresh"
    assert not frame.empty
    assert observed["acquired"] is True
