import contextlib
import subprocess

import pytest

import v6_app
from v6 import currency_refresh_job as job


def test_summary_drops_the_large_forecast_body():
    summary = job.summarize({
        "status": "refreshed", "paths": list(range(1000)),
        "diagnostics": {"reason": "ok", "candidate_validation": {"big": 1}},
    })
    assert summary == {"status": "refreshed", "diagnostics": {"reason": "ok"}}


def test_run_isolated_reads_the_child_result(monkeypatch):
    def fake_run(args, **kwargs):
        assert args[1:] == ["-m", "v6.currency_refresh_job", "H1", "72"]
        assert kwargs["env"]["MALLOC_ARENA_MAX"]
        stdout = "noise\n" + job.RESULT_MARKER + '{"status": "unchanged"}\n'
        return subprocess.CompletedProcess(args, 0, stdout=stdout)

    monkeypatch.setattr(job.subprocess, "run", fake_run)
    assert job.run_isolated("H1", 72) == {"status": "unchanged"}


def test_killed_child_raises(monkeypatch):
    monkeypatch.setattr(
        job.subprocess, "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, -9, stdout=""),
    )
    with pytest.raises(RuntimeError, match="exited_-9"):
        job.run_isolated()


def test_real_child_reports_failure_without_secret(monkeypatch):
    monkeypatch.delenv("V6_CURRENCY_REFRESH_SECRET", raising=False)
    result = job.run_isolated("H1", 72)
    assert result == {"status": "refresh_failed", "reason": "refresh_error:HTTPException"}


def test_scheduler_uses_the_child_process(monkeypatch):
    calls = []
    # The memory gate reads this test process's size, which depends on test order.
    monkeypatch.setattr(v6_app.HEAVY, "reserve", lambda *a: contextlib.nullcontext())
    monkeypatch.setenv("V6_CURRENCY_REFRESH_SECRET", "test-secret")
    monkeypatch.delenv("V6_CURRENCY_REFRESH_ISOLATED", raising=False)
    monkeypatch.setattr(job, "run_isolated", lambda *a: calls.append(a) or {"status": "unchanged"})
    v6_app._currency_forecast_scheduler(_sleep=lambda _: None, _max_loops=1)
    assert calls == [("H1", 72)]
