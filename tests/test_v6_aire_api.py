"""Security and integration tests for the scheduled AIRE reflection endpoint."""
import pytest
from fastapi import HTTPException

from v6.aire import api


def test_reflection_endpoint_fails_closed_without_server_secret(monkeypatch):
    monkeypatch.delenv("V6_ARENA_CRON_SECRET", raising=False)

    with pytest.raises(HTTPException) as exc:
        api.trigger_daily_reflection(cron_secret="any-token")

    assert exc.value.status_code == 503
    assert exc.value.detail == "aire_reflection_secret_not_configured"


def test_reflection_endpoint_rejects_invalid_token_before_database_access(monkeypatch):
    monkeypatch.setenv("V6_ARENA_CRON_SECRET", "expected-secret")

    with pytest.raises(HTTPException) as exc:
        api.trigger_daily_reflection(cron_secret="wrong-secret")

    assert exc.value.status_code == 401
    assert exc.value.detail == "invalid_aire_reflection_secret"


def test_reflection_endpoint_reads_arena_history_and_runs_reflection(monkeypatch):
    monkeypatch.setenv("V6_ARENA_CRON_SECRET", "expected-secret")
    records = [{"id": "forecast-1", "outcome": {"status": "scored"}}]

    class FakeArenaStore:
        def history(self, *, since, limit):
            assert limit == 500
            assert since.tzinfo is not None
            return records

    captured = {}

    def fake_reflection(received, *, now):
        captured["records"] = received
        captured["now"] = now
        return {"status": "recorded", "report": {"report_id": "test-report"}}

    monkeypatch.setattr("v6.forecast_arena.ArenaStore", FakeArenaStore)
    monkeypatch.setattr("v6.aire.service.run_daily_reflection", fake_reflection)

    result = api.trigger_daily_reflection(cron_secret="expected-secret")

    assert result["status"] == "recorded"
    assert result["report"]["report_id"] == "test-report"
    assert captured["records"] == records
    assert captured["now"].tzinfo is not None


def test_reflection_endpoint_returns_degraded_when_arena_store_fails(monkeypatch):
    monkeypatch.setenv("V6_ARENA_CRON_SECRET", "expected-secret")

    class BrokenArenaStore:
        def history(self, **kwargs):
            raise RuntimeError("database unavailable")

    monkeypatch.setattr("v6.forecast_arena.ArenaStore", BrokenArenaStore)

    with pytest.raises(HTTPException) as exc:
        api.trigger_daily_reflection(cron_secret="expected-secret")

    assert exc.value.status_code == 503
    assert exc.value.detail == "aire_reflection_failed:RuntimeError"
