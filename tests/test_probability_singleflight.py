import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

import main


def _reset_probability_state():
    with main._PROBABILITY_CACHE_LOCK:
        main._PROBABILITY_CACHE.clear()
        main._PROBABILITY_INFLIGHT.clear()


def test_identical_concurrent_probability_requests_share_one_fit(monkeypatch):
    _reset_probability_state()
    monkeypatch.setattr(main, "_probability_cache_key", lambda *args: "same-input")
    calls = []
    started = threading.Event()
    release = threading.Event()

    def fake_engine(*args):
        calls.append(1)
        started.set()
        assert release.wait(timeout=5)
        return {"probability_up": 0.61}

    monkeypatch.setattr(main, "run_probability_engine", fake_engine)
    args = (pd.DataFrame(), ["x"], pd.DataFrame(), [], 3)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(main.run_probability_engine_cached, *args)
        assert started.wait(timeout=2)
        second = pool.submit(main.run_probability_engine_cached, *args)
        time.sleep(0.05)
        release.set()
        first_result = first.result(timeout=5)
        second_result = second.result(timeout=5)

    assert len(calls) == 1
    assert first_result[0] == second_result[0] == {"probability_up": 0.61}
    assert sorted([first_result[1], second_result[1]]) == [False, True]
    _reset_probability_state()


def test_failed_inflight_fit_is_propagated_and_can_be_retried(monkeypatch):
    _reset_probability_state()
    monkeypatch.setattr(main, "_probability_cache_key", lambda *args: "failing-input")
    calls = []

    def failing_engine(*args):
        calls.append(1)
        raise ValueError("validation gate rejected the run")

    monkeypatch.setattr(main, "run_probability_engine", failing_engine)
    args = (pd.DataFrame(), ["x"], pd.DataFrame(), [], 3)

    with pytest.raises(ValueError, match="validation gate rejected"):
        main.run_probability_engine_cached(*args)
    with pytest.raises(ValueError, match="validation gate rejected"):
        main.run_probability_engine_cached(*args)

    assert len(calls) == 2
    assert "failing-input" not in main._PROBABILITY_INFLIGHT
    assert "failing-input" not in main._PROBABILITY_CACHE
    _reset_probability_state()
