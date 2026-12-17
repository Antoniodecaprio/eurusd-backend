import requests

import main


class FailedResponse:
    def raise_for_status(self):
        raise requests.HTTPError("simulated Supabase write failure")


class SuccessfulResponse:
    def raise_for_status(self):
        return None


def test_supabase_write_failure_returns_false_without_csv_fallback(monkeypatch):
    monkeypatch.setattr(main, "SUPABASE_URL", "https://unit-test.supabase.co")
    monkeypatch.setattr(main, "SUPABASE_KEY", "unit-test-key")
    monkeypatch.setattr(main.requests, "post", lambda *args, **kwargs: FailedResponse())

    def forbidden_csv_fallback(_record):
        raise AssertionError("Ephemeral CSV fallback must not run")

    monkeypatch.setattr(main, "log_forecast_to_csv", forbidden_csv_fallback)
    saved = main.save_journal_record({
        "timestamp": "2026-01-01T00:00:00Z",
        "spot": 1.1,
        "prob_up": 0.51,
    })
    assert saved is False


def test_supabase_write_success_returns_true(monkeypatch):
    monkeypatch.setattr(main, "SUPABASE_URL", "https://unit-test.supabase.co")
    monkeypatch.setattr(main, "SUPABASE_KEY", "unit-test-key")
    monkeypatch.setattr(main.requests, "post", lambda *args, **kwargs: SuccessfulResponse())
    monkeypatch.setattr(
        main, "log_forecast_to_csv",
        lambda _record: (_ for _ in ()).throw(AssertionError("CSV fallback must not run")),
    )
    assert main.save_journal_record({
        "timestamp": "2026-01-01T00:00:00Z",
        "spot": 1.1,
        "prob_up": 0.51,
    }) is True


def test_unconfigured_journal_does_not_write_to_local_csv(monkeypatch):
    monkeypatch.setattr(main, "SUPABASE_URL", "")
    monkeypatch.setattr(main, "SUPABASE_KEY", "")
    monkeypatch.setattr(
        main, "log_forecast_to_csv",
        lambda _record: (_ for _ in ()).throw(AssertionError("CSV fallback must not run")),
    )
    assert main.save_journal_record({"timestamp": "2026-01-01T00:00:00Z"}) is False
