"""Run the production V4.4 short-term calculation on a GitHub-hosted Linux runner.

This is a validation-only execution path. It deliberately suppresses the API's
journal, local signal-state and Telegram side effects. It does not publish to
Supabase or alter the Render service.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

OUTPUT = Path("artifacts/v44_forecast_snapshot.json")


def main() -> int:
    missing = [
        name for name in ("FRED_API_KEY", "TWELVE_DATA_KEY")
        if not os.getenv(name)
    ]
    if missing:
        print("Missing required GitHub Actions secrets: " + ", ".join(missing), file=sys.stderr)
        return 2

    # Executing a script from scripts/ places that directory, not the repository\n    # root, first on sys.path. Add the root so the production module resolves.\n    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n    import main as app\n
    # The forecast calculation is unchanged. Replace only persistence,
    # alerting and mutable signal-state helpers for this isolated runner.
    app.save_journal_record = lambda record: None
    app.log_forecast_to_csv = lambda record: None
    app.load_active_entry_setup = lambda: None
    app.save_active_entry_setup = lambda setup: None
    app.get_last_signal = lambda: "HOLD"
    app.update_last_signal = lambda signal: None
    app.send_telegram_alert = lambda message: False
    app.ENABLE_TELEGRAM_ALERTS = False

    # The HOLD path may remove the active setup file. Point it at a fresh,
    # runner-local path rather than any persisted application state.
    app.ENTRY_STATE_FILE = str(Path(tempfile.gettempdir()) / "v44-runner-no-entry-state.json")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    started = dt.datetime.now(dt.timezone.utc)
    try:
        response = app.get_short_term_forecast(app.ShortTermRequest())
        data = response.get("data") if isinstance(response, dict) else None
        if not isinstance(data, dict):
            raise RuntimeError("Forecast function returned no structured data object.")

        result = {
            "runner": "github-hosted-ubuntu",
            "execution_mode": "validation_only_no_persistence_no_alerts",
            "started_at_utc": started.isoformat(),
            "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_commit": os.getenv("GITHUB_SHA"),
            "api_envelope_status": response.get("status"),
            "forecast": response,
        }
        OUTPUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

        required_checks = {
            "api_envelope_status_success": response.get("status") == "success",
            "forecast_validation_pass": data.get("validation_pass") is True,
            "forecast_valid": data.get("forecast_valid") is True,
            "live_candle_timestamp_present": bool(data.get("candle_timestamp_utc")),
            "live_candle_age_present": data.get("candle_age_minutes") is not None,
            "five_validation_folds": int(data.get("validation_fold_count") or 0) >= 5,
            "not_probability_fallback": data.get("probability_is_fallback") is False,
        }
        result["acceptance_checks"] = required_checks
        OUTPUT.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

        for name, passed in required_checks.items():
            print(f"{'PASS' if passed else 'FAIL'} {name}")
        print(f"Snapshot artifact written: {OUTPUT}")
        return 0 if all(required_checks.values()) else 1
    except Exception:
        failure = {
            "runner": "github-hosted-ubuntu",
            "execution_mode": "validation_only_no_persistence_no_alerts",
            "started_at_utc": started.isoformat(),
            "failed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_commit": os.getenv("GITHUB_SHA"),
            "error": traceback.format_exc(),
        }
        OUTPUT.write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print(failure["error"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
